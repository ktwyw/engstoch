# %% [markdown]
# # Solutions · 02 — Monte Carlo Estimation and Confidence Coverage
#
# Worked solutions to the exercises in [Chapter 02](../notebooks/02_monte_carlo_estimation.ipynb). Attempt each problem independently before consulting the verified derivations and simulations below.

# %%
from engstoch import montecarlo as mc
from engstoch import output as oa
from engstoch import special as sf

# %% [markdown]
# ## Exercise 1
#
# **Problem restatement.** Estimate $\pi$ from $n = 10^6$ uniform points in $[0, 1)^2$ with a $99\%$ confidence interval, and compute the sample size and runtime in hours at $10^8$ points per second required for a $99\%$ confidence half-width $h = 5 \times 10^{-6}$.

# %%
n_pi = 1_000_000
pts = R(1).random((n_pi, 2))
indicator_4 = 4.0 * ((pts[:, 0] ** 2 + pts[:, 1] ** 2) <= 1.0).astype(float)
res_pi = mc.mean_ci(indicator_4, level=0.99, method="t")

exact_sd = 4.0 * math.sqrt((math.pi / 4.0) * (1.0 - math.pi / 4.0))
hw_target = 5.0e-6
n_six_digits = mc.sample_size(res_pi["std_dev"], hw_target, level=0.99)
hours_required = n_six_digits / (1.0e8 * 3600.0)

assert res_pi["ci"][0] <= math.pi <= res_pi["ci"][1]
assert abs(res_pi["std_dev"] - exact_sd) < 0.01
assert 7.0e11 < n_six_digits < 7.5e11

table(
    [
        ("n = 10^6 run (99% CI)", res_pi["estimate"], res_pi["std_error"], res_pi["ci"][0], res_pi["ci"][1]),
        ("Analytical reference", math.pi, exact_sd / math.sqrt(n_pi), math.pi, math.pi),
    ],
    columns=["Case", "Estimate", "Std error", "99% CI low", "99% CI high"],
    fmt="%.6g",
)
print(f"Required sample size for h = 5e-6 at 99%: n = {n_six_digits:,} ({hours_required:.2f} hours at 10^8 pts/s)")

# %% [markdown]
# **Interpretation.** Each scaled Bernoulli draw $Y_i \in \{0, 4\}$ has standard deviation $\sigma = 4 \sqrt{(\pi / 4)(1 - \pi / 4)} \approx 1.642$. Because $z_{0.995} \approx 2.576$, achieving $h = 5 \times 10^{-6}$ demands $n = \lceil (z_{0.995} \sigma / h)^2 \rceil \approx 7.16 \times 10^{11}$ samples, or nearly $2.0$ hours at $10^8$ draws per second. Crude hit-or-miss Monte Carlo is inefficient in two dimensions compared with deterministic quadrature, reserving Monte Carlo for high-dimensional or path-dependent expectations.

# %% [markdown]
# ## Exercise 2
#
# **Problem restatement.** For $Y \sim \operatorname{Lognormal}(0, 1.5)$ (true mean $e^{1.125}$ ) at $n = 1000$, compare empirical $95\%$ coverage over $500$ replications of the Student $t$ interval and a percentile bootstrap interval ( $2000$ resamples per replication).

# %%
truth_ln = math.exp(0.5 * 1.5**2)
n_ln, n_reps_ln, n_boot = 1000, 500, 2000

means_ln = np.empty(n_reps_ln)
ses_ln = np.empty(n_reps_ln)
t_low, t_high = np.empty(n_reps_ln), np.empty(n_reps_ln)
b_low, b_high = np.empty(n_reps_ln), np.empty(n_reps_ln)

for k in range(n_reps_ln):
    x_ln = R(100 + k).lognormal(0.0, 1.5, n_ln)
    ci_t = mc.mean_ci(x_ln, level=0.95, method="t")
    means_ln[k] = ci_t["estimate"]
    ses_ln[k] = ci_t["std_error"]
    t_low[k], t_high[k] = ci_t["ci"]

    idx_boot = R(9000 + k).integers(0, n_ln, size=(n_boot, n_ln))
    boot_means = x_ln[idx_boot].mean(axis=1)
    b_low[k], b_high[k] = np.quantile(boot_means, [0.025, 0.975])

cov_t_res = oa.coverage(t_low, t_high, truth_ln)
cov_b_res = oa.coverage(b_low, b_high, truth_ln)

# Verify that misses occur predominantly when sample mean and SE are both underestimated (upper endpoint < truth)
upper_misses_t = int(np.sum(t_high < truth_ln))
lower_misses_t = int(np.sum(t_low > truth_ln))
assert upper_misses_t > 3 * lower_misses_t
assert 0.85 < cov_t_res["coverage"] < 0.945
assert 0.85 < cov_b_res["coverage"] < 0.945

table(
    [
        ("Student-t interval", cov_t_res["coverage"], cov_t_res["std_error"], upper_misses_t, lower_misses_t),
        ("Percentile bootstrap (B=2000)", cov_b_res["coverage"], cov_b_res["std_error"], int(np.sum(b_high < truth_ln)), int(np.sum(b_low > truth_ln))),
    ],
    columns=["Interval procedure", "Empirical coverage", "Coverage SE", "Upper-tail misses (hi < mu)", "Lower-tail misses (lo > mu)"],
    fmt="%.4g",
)

# %% [markdown]
# **Interpretation.** Neither the Student $t$ interval nor the percentile bootstrap achieves the nominal $95\%$ coverage at $n = 1000$: almost every non-covering interval misses from *below* ( $U < \mu$ ). A $\operatorname{Lognormal}(0, 1.5)$ variate has skewness $(e^{\sigma^2} + 2)\sqrt{e^{\sigma^2} - 1} \approx 33.5$; when a finite sample of $1000$ draws lacks extreme right-tail observations, both $\hat{\mu}_n$ and $s_n$ fall well below their population values, and bootstrap resampling from the empirical sample cannot synthesize tail magnitudes that were never observed.

# %% [markdown]
# ## Exercise 3
#
# **Problem restatement.** Implement the Wilson score interval from scratch, compare its empirical $95\%$ coverage against the Wald interval for $p = 0.001, n = 2000$ across $20{,}000$ binomial replications, verify parity with `mc.proportion_ci`, and plot the diagnostic figures for Exercises 2 and 3.

# %%
def wilson_vectorized(k_arr: np.ndarray, n: int, level: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Wilson score interval endpoints (lower, upper) for hit counts k_arr."""
    ph = np.asarray(k_arr, dtype=float) / n
    z = float(sf.norm_ppf(0.5 + level / 2.0))
    z2_n = (z * z) / n
    denom = 1.0 + z2_n
    centre = (ph + 0.5 * z2_n) / denom
    half = z * np.sqrt(ph * (1.0 - ph) / n + z2_n / (4.0 * n)) / denom
    return centre - half, centre + half


p_rare, n_trials, n_sim = 0.001, 2000, 20_000
z95 = float(sf.norm_ppf(0.975))
hits_sim = R(2026).binomial(n_trials, p_rare, size=n_sim)
ph_sim = hits_sim / n_trials

wald_hw = z95 * np.sqrt(ph_sim * (1.0 - ph_sim) / n_trials)
wald_lo, wald_hi = ph_sim - wald_hw, ph_sim + wald_hw
wil_lo, wil_hi = wilson_vectorized(hits_sim, n_trials, level=0.95)

# Verify exact parity against mc.proportion_ci across k = 0..6
for k_chk in range(7):
    lo_s, hi_s = wilson_vectorized(np.array([k_chk]), n_trials)
    ci_lib = mc.proportion_ci(k_chk, n_trials, level=0.95)["ci"]
    assert abs(float(lo_s[0]) - ci_lib[0]) < 1e-15 and abs(float(hi_s[0]) - ci_lib[1]) < 1e-15

cov_wald = oa.coverage(wald_lo, wald_hi, p_rare)
cov_wilson = oa.coverage(wil_lo, wil_hi, p_rare)
zero_hit_frac = float(np.mean(hits_sim == 0))

assert cov_wald["coverage"] < 0.88
assert abs(cov_wilson["coverage"] - 0.95) < 0.02

table(
    [
        ("Plug-in Wald", cov_wald["coverage"], cov_wald["std_error"], 0.0, float(np.mean(wald_hi - wald_lo))),
        ("Wilson score", cov_wilson["coverage"], cov_wilson["std_error"], float(mc.proportion_ci(0, n_trials)["ci"][1]), float(np.mean(wil_hi - wil_lo))),
    ],
    columns=["Interval", "Empirical coverage", "Coverage SE", "Upper limit at k=0", "Mean width"],
    fmt="%.4g",
)
print(f"Zero-hit frequency P(K = 0) observed = {zero_hit_frac:.4f} vs theory (1 - p)^n = {(1.0 - p_rare) ** n_trials:.4f}")

fig, (ax1, ax2) = figure(1, 2, width=6.8, height=3.1)

covered_mask = (t_low <= truth_ln) & (truth_ln <= t_high)
ax1.scatter(means_ln[covered_mask], ses_ln[covered_mask], s=10, alpha=0.55, color=COLORS["cobalt"], label="Covered (95% t)")
ax1.scatter(means_ln[~covered_mask], ses_ln[~covered_mask], s=16, alpha=0.9, color=COLORS["crimson"], marker="x", label="Missed true mean")
ax1.axvline(truth_ln, ls="--", color="#555555", lw=1.1, label=rf"True $\mu = {truth_ln:.2f}$")
ax1.set_xlim(1.8, 5.5)
ax1.set_ylim(0.05, 0.96)
ax1.set_xlabel(r"Sample mean $\hat{\mu}_n$ $[-]$")
ax1.set_ylabel(r"Sample standard error $\mathrm{SE}_n$ $[-]$")
ax1.legend(loc="upper left", bbox_to_anchor=(0.01, 0.87), fontsize=7.4)
panel_label(ax1, "(a)")

k_vals = np.arange(0, 8)
ph_k = k_vals / n_trials
wh_k = z95 * np.sqrt(ph_k * (1.0 - ph_k) / n_trials)
wlo_k, whi_k = wilson_vectorized(k_vals, n_trials)
ax2.errorbar(k_vals - 0.12, ph_k, yerr=wh_k, fmt="s", color=COLORS["crimson"], capsize=2.5, lw=1.2, label="Wald interval")
ax2.vlines(k_vals + 0.12, wlo_k, whi_k, color=COLORS["cobalt"], lw=1.6, label="Wilson score")
ax2.plot(k_vals + 0.12, 0.5 * (wlo_k + whi_k), "o", color=COLORS["cobalt"], ms=4.0)
ax2.axhline(p_rare, ls="--", color="#555555", lw=1.1, label=r"True $p = 0.001$")
ax2.set_ylim(-0.0008, 0.0076)
ax2.set_xlabel(r"Observed rare-event hits $k$ $[-]$ ($n = 2000$)")
ax2.set_ylabel(r"Confidence interval for $p$ $[-]$")
ax2.legend(loc="upper left", bbox_to_anchor=(0.01, 0.87), fontsize=7.4)
panel_label(ax2, "(b)")

show_figure(fig, "sol02_lognormal_and_wilson")

# %% [markdown]
# **Interpretation.** Panel `(a)` visualizes why heavy-tailed intervals undercover: all points exhibit a steep positive $(\hat{\mu}_n, \operatorname{SE}_n)$ fan, so draws landing left of $\mu = 3.08$ carry artificially small standard errors (red crosses) that fail to reach $\mu$. Panel `(b)` shows why Wald fails at $n p = 2$: for $k = 0$ hits (occurring in $e^{-2} \approx 13.5\%$ of runs), Wald collapses to $[0, 0]$ and misses $p = 0.001$ every time, whereas Wilson's interval $[0, 0.00192]$ covers $p = 0.001$ at $k = 0, 1, 2, 3, 4, 5$.
