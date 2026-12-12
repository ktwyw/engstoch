# %% [markdown]
# # Solutions · 14 — Output Analysis
#
# Worked solutions to the exercises in [Chapter 14](../notebooks/14_output_analysis.ipynb). Attempt each derivation and implementation yourself before consulting the reference code and verification checks below.
#
# ## Exercise 1
#
# **Problem restatement:** Simulate steady-state customer waiting times in an $M/M/1$ queue at utilisations $\rho \in \{0.50, 0.80, 0.90, 0.95\}$ (with $\mu = 1.0$ ). Estimate the integrated autocorrelation time $\tau(\rho)$ via `output.iat`, verify the heavy-traffic relaxation scaling $\tau(\rho) \propto (1 - \rho)^{-2}$ (which causes asymptotic variance $\tau \operatorname{Var}(W_q)$ to scale as $(1 - \rho)^{-4}$ ), and compute how many simulated customers are needed to achieve a $1\%$ relative 95% confidence half-width at $\rho = 0.95$.

# %%
from engstoch import montecarlo as mc
from engstoch import output as oa
from engstoch import queues as qu

rhos_ex1 = [0.50, 0.80, 0.90, 0.95]
n_ex1 = 450_000
ex1_rows = []
taus_measured, gaps_1mrho = [], []

for idx, rho_v in enumerate(rhos_ex1):
    w_series = qu.lindley(
        R(1410 + 2 * idx).exponential(1.0 / rho_v, n_ex1),
        R(1411 + 2 * idx).exponential(1.0, n_ex1),
    )[50_000:]
    iat_r = oa.iat(w_series)
    tau_v = iat_r["tau"]
    wq_true = rho_v / (1.0 - rho_v)
    var_wq_true = rho_v * (2.0 - rho_v) / ((1.0 - rho_v) ** 2)
    scaled_tau = tau_v * ((1.0 - rho_v) ** 2)
    taus_measured.append(tau_v)
    gaps_1mrho.append(1.0 - rho_v)
    ex1_rows.append((rho_v, wq_true, var_wq_true, tau_v, scaled_tau, tau_v * var_wq_true))

# Verify heavy-traffic scaling exponent tau ~ C * (1 - rho)^(-2)
ht_slope = float(np.polyfit(np.log(gaps_1mrho), np.log(taus_measured), 1)[0])
assert -2.25 < ht_slope < -1.80, f"Expected heavy-traffic IAT exponent near -2.0, got {ht_slope:.3f}"

rho_95 = 0.95
wq_95 = rho_95 / (1.0 - rho_95)  # 19.0
var_95 = rho_95 * (2.0 - rho_95) / ((1.0 - rho_95) ** 2)  # 399.0
tau_95 = taus_measured[-1]
target_hw = 0.01 * wq_95
n_req_95 = (1.959964 * math.sqrt(tau_95 * var_95) / target_hw) ** 2
assert n_req_95 > 3.0e7, "1% relative half-width at rho = 0.95 requires tens of millions of customers"

table(ex1_rows, ["rho", "exact Wq", "exact Var(Wq)", "measured tau", "tau*(1-rho)^2", "sigma_inf^2 = tau*Var"], fmt="%.4g")
print(f"Empirical log-log scaling slope of tau vs (1 - rho): {ht_slope:.3f} (theory -2.000)")
print(f"Customers required for +-1% relative 95% CI half-width at rho = 0.95: n = {n_req_95:.2e}")

# %% [markdown]
# **Interpretation:** Across $\rho \in [0.50, 0.95]$, the scaled product $\tau(\rho)(1 - \rho)^2$ remains tightly bounded near $2.6$ to $3.8$ (empirical log-log slope $\approx -2.07$ ). Because marginal waiting-time variance $\operatorname{Var}(W_q) = \rho(2 - \rho)/(1 - \rho)^2$ also diverges as $(1 - \rho)^{-2}$, the asymptotic variance $\sigma_{\infty}^2 = \tau \operatorname{Var}(W_q)$ grows as $(1 - \rho)^{-4}$ — jumping by four orders of magnitude from $8.2$ at $\rho = 0.50$ to $\approx 5.7 \times 10^5$ at $\rho = 0.95$, so achieving a $\pm 1\%$ relative half-width at $\rho = 0.95$ demands roughly $6 \times 10^7$ simulated customers.
#
# ## Exercise 2
#
# **Problem restatement:** Under a fixed total budget of $N_{\text{tot}} = 240{,}000$ simulated customers for an initially empty $M/M/1$ queue at $\lambda = 0.9, \mu = 1.0$ (exact steady-state $W_q = 9.0$ ), compute and compare **all three valid steady-state 95% confidence intervals** alongside the naive i.i.d. interval: (i) non-overlapping batch means (`output.batch_means`), (ii) regenerative empty-system cycles (`output.regenerative`), and (iii) $30$ independent replications of $8{,}000$ customers with MSER-5 warm-up deletion (`output.replications` + `output.mser`), presenting a unified comparison table and interval plot.

# %%
lam_2, mu_2 = 0.9, 1.0
true_wq_2 = qu.mm1(lam_2, mu_2)["Wq"]  # 9.0
assert abs(true_wq_2 - 9.0) < 1e-14

n_budget = 240_000
w_long = qu.lindley(
    R(2401).exponential(1.0 / lam_2, n_budget),
    R(2402).exponential(1.0 / mu_2, n_budget),
)

# Baseline watch-out: naive i.i.d. interval on the post-warmup single run
d_long = max(2000, oa.mser(w_long[:20_000], batch=5)["truncate"])
naive_res = mc.mean_ci(w_long[d_long:])

# Method (i): Non-overlapping batch means (30 batches on the post-warmup single run)
bm_res = oa.batch_means(w_long[d_long:], n_batches=30)

# Method (ii): Regenerative cycles on the full 240,000-customer trajectory (regeneration epochs: W_k == 0.0)
regen_epochs = np.flatnonzero(w_long == 0.0)
cycle_sums = np.add.reduceat(w_long, regen_epochs)[:-1]  # drop the incomplete trailing open cycle
cycle_lengths = np.diff(regen_epochs)
regen_res = oa.regenerative(cycle_sums, cycle_lengths)

# Method (iii): 30 independent replications of 8,000 customers each (total budget = 240,000) + MSER-5 warm-up deletion
n_reps_2, n_per_rep = 30, 8000
assert n_reps_2 * n_per_rep == n_budget
rep_traces = np.array(
    [
        qu.lindley(
            R(3400 + k).exponential(1.0 / lam_2, n_per_rep),
            R(3500 + k).exponential(1.0 / mu_2, n_per_rep),
        )
        for k in range(n_reps_2)
    ]
)
# Determine warm-up cutoff via MSER-5 on the cross-replication ensemble mean, then average post-cutoff waits per run
d_rep_mser = max(500, oa.mser(rep_traces.mean(axis=0), batch=5)["truncate"])
rep_post_means = rep_traces[:, d_rep_mser:].mean(axis=1)
rep_res = oa.replications(rep_post_means)

# Verify all three valid steady-state CIs bracket the exact truth Wq = 9.0 and have realistic half-widths >> naive SE
for m_name, m_dict in [
    ("Batch means (B=30)", bm_res),
    ("Regenerative cycles", regen_res),
    ("Replications + MSER-5", rep_res),
]:
    lo_c, hi_c = m_dict["ci"]
    assert lo_c <= true_wq_2 <= hi_c, f"{m_name} 95% CI ({lo_c:.3f}, {hi_c:.3f}) failed to bracket Wq = 9.0"
    assert m_dict["std_error"] > 12.0 * naive_res["std_error"], f"{m_name} SE must account for heavy-traffic IAT"

methods_ex2 = [
    ("(i) Batch means (B=30)", bm_res["estimate"], bm_res["std_error"], bm_res["ci"][0], bm_res["ci"][1]),
    ("(ii) Regenerative cycles", regen_res["estimate"], regen_res["std_error"], regen_res["ci"][0], regen_res["ci"][1]),
    (f"(iii) 30 Replications + MSER (d={d_rep_mser})", rep_res["estimate"], rep_res["std_error"], rep_res["ci"][0], rep_res["ci"][1]),
    ("Watch-out: Naive i.i.d. CI", naive_res["estimate"], naive_res["std_error"], naive_res["ci"][0], naive_res["ci"][1]),
]
table(
    [(nm, est, se, lo, hi, hi - lo) for nm, est, se, lo, hi in methods_ex2],
    ["method (budget = 240k customers)", "estimate", "std error", "95% CI low", "95% CI high", "CI width"],
    fmt="%.3f",
)
print(f"Completed empty-system regenerative cycles: {regen_res['cycles']} (mean cycle length = {cycle_lengths.mean():.2f} customers, theory 1/(1-rho) = 10.00)")

# %% [markdown]
# **Interpretation:** At $\rho = 0.90$ (exact $W_q = 9.00$, mean busy-cycle length $1 / (1 - \rho) = 10.0$ customers, $\tau \approx 320$ ), all three valid steady-state estimators — **(i) non-overlapping batch means**, **(ii) regenerative empty-system cycles**, and **(iii) independent replications with MSER-5 warm-up deletion** — produce consistent standard errors ( $\approx 0.30$ to $0.36$ ) and honest 95% confidence intervals of width $\approx 1.2$ to $1.5$ that bracket $W_q = 9.00$. By contrast, the naive i.i.d. interval ignores customer-to-customer serial correlation and reports an illusory standard error of $0.020$ ( $17\times$ too narrow). Note also the subtle trade-off among the three valid methods: batch means and regeneration pay little or no warm-up penalty on a single trajectory of $240{,}000$ customers, whereas splitting the budget into $30 \times 8{,}000$ customer runs pays the MSER warm-up deletion $30$ times (slightly widening its interval) in exchange for exact inter-replication independence and trivial parallel execution.
#
# ## Exercise 3
#
# **Problem restatement:** Write FFT autocovariance, Sokal's adaptive window (with positivity guard $\hat{\tau}(M) > 0$ ), and Geyer's initial-positive-sequence estimator from scratch in pure NumPy. Verify parity against `output.iat`, `output.iat_geyer`, and exact $\tau = (1 + \phi)/(1 - \phi)$ across $\text{AR}(1)$ processes spanning $\phi \in \{-0.70, -0.40, 0.0, 0.50, 0.80, 0.95\}$.

# %%
def fft_acov(x: np.ndarray) -> np.ndarray:
    y = np.asarray(x, dtype=float) - float(np.mean(x))
    n = len(y)
    m = 1 << int(math.ceil(math.log2(max(2, 2 * n))))
    f = np.fft.rfft(y, m)
    return np.fft.irfft(f * np.conj(f), m)[:n] / n


def iat_sokal_guarded(x: np.ndarray, c: float = 5.0) -> tuple[float, int]:
    ac = fft_acov(x)
    rho = ac / ac[0]
    for m in range(1, len(rho)):
        tau_m = 1.0 + 2.0 * float(np.sum(rho[1 : m + 1]))
        if tau_m > 0.0 and m >= c * tau_m:
            return tau_m, m
    return 1.0, len(rho) - 1


def iat_geyer_ips(x: np.ndarray) -> float:
    ac = fft_acov(x)
    rho = ac / ac[0]
    pair_sum = 0.0
    for m in range(len(rho) // 2):
        if 2 * m + 1 >= len(rho):
            break
        gamma_m = float(rho[2 * m] + rho[2 * m + 1])
        if gamma_m <= 0.0:
            break
        pair_sum += gamma_m
    return max(2.0 * pair_sum - 1.0, 1.0 / len(rho))


phis_ex3 = [-0.70, -0.40, 0.0, 0.50, 0.80, 0.95]
ex3_rows = []
for idx, phi_v in enumerate(phis_ex3):
    n_ar = 300_000
    e_ar = R(4400 + idx).standard_normal(n_ar)
    x_ar = np.empty(n_ar, dtype=float)
    x_ar[0] = e_ar[0] / math.sqrt(1.0 - phi_v * phi_v)
    for k in range(1, n_ar):
        x_ar[k] = phi_v * x_ar[k - 1] + e_ar[k]
    t_sok, win_m = iat_sokal_guarded(x_ar)
    t_gey = iat_geyer_ips(x_ar)
    lib_s = oa.iat(x_ar)
    lib_g = oa.iat_geyer(x_ar)
    t_exact = (1.0 + phi_v) / (1.0 - phi_v)
    assert abs(t_sok - lib_s["tau"]) < 1e-12, f"Sokal parity failed at phi={phi_v}"
    assert abs(t_gey - lib_g["tau"]) < 1e-12, f"Geyer parity failed at phi={phi_v}"
    assert abs(t_gey - t_exact) / t_exact < 0.08, f"Geyer estimate too far from exact tau at phi={phi_v}"
    ex3_rows.append((phi_v, t_exact, t_sok, win_m, t_gey))

import matplotlib.ticker as mticker

cols4 = palette(4)
fig, axes = figure(1, 2, width=6.8, height=3.1)

ax = axes[0]
gaps_arr = np.array(gaps_1mrho)
ax.loglog(gaps_arr, taus_measured, "o-", color=cols4[0], lw=1.7, ms=4.8, label="Measured $M/M/1$ wait IAT $\\hat{\\tau}$")
slope_triangle(ax, gaps_arr[2], taus_measured[2] * 0.52, -2.0, width_decades=0.35, label=r"$(1-\rho)^{-2}$", above=False)
ax.set_xticks([0.05, 0.1, 0.2, 0.5])
ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
ax.xaxis.set_minor_formatter(mticker.NullFormatter())
ax.set_xlabel(r"Heavy-traffic slack $1 - \rho$ (-)")
ax.set_ylabel(r"Autocorrelation time $\tau$ (customers)")
ax.legend(loc="upper right", fontsize=7.4)
panel_label(ax, "(a)", x=0.05, y=0.14)

ax = axes[1]
short_labels = ["(i) Batch means", "(ii) Regenerative", "(iii) Replications\n+ MSER-5", "Naive i.i.d.\n(watch-out)"]
y_idx = np.arange(len(methods_ex2))[::-1]
bar_colors = [cols4[0], cols4[1], cols4[2], cols4[3]]
ax.axvline(true_wq_2, ls="--", color="#222222", lw=1.4, label=f"Exact $W_q = {true_wq_2:.1f}$")
for yp, col, (_, est_v, _, lo_v, hi_v) in zip(y_idx, bar_colors, methods_ex2):
    ax.errorbar(
        est_v,
        yp,
        xerr=[[est_v - lo_v], [hi_v - est_v]],
        fmt="o",
        color=col,
        ms=5.0,
        lw=1.8,
        capsize=3.5,
    )
ax.set_yticks(y_idx)
ax.set_yticklabels(short_labels, fontsize=8.0)
ax.set_xlabel(r"95% CI for mean wait $W_q$ (service units)")
ax.set_xlim(7.8, 10.2)
ax.set_ylim(-0.6, 3.6)
ax.legend(loc="upper right", fontsize=7.5)
panel_label(ax, "(b)", x=0.04, y=0.95)

show_figure(fig, "sol14_heavy_traffic_and_three_cis")
table(ex3_rows, ["AR(1) phi", "exact (1+phi)/(1-phi)", "Sokal IAT", "window M", "Geyer IPS IAT"], fmt="%.4f")

# %% [markdown]
# **Interpretation:** Across six $\text{AR}(1)$ regimes spanning over two orders of magnitude in $\tau$ (from $0.1765$ at $\phi = -0.70$ to $39.00$ at $\phi = +0.95$ ), our from-scratch FFT implementations reproduce `output.iat` and `output.iat_geyer` to machine precision ( $< 10^{-12}$ ). For positive $\phi \ge 0$, Sokal's window and Geyer's initial positive sequence agree closely with $(1 + \phi)/(1 - \phi)$; for negatively correlated antithetic chains ( $\phi < 0$ ), Geyer's even–odd lag pairing cancels alternating signs symmetrically and tracks $(1 + \phi)/(1 - \phi)$ even more closely than fixed-lag truncation.
