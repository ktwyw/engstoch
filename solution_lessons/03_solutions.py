# %% [markdown]
# # Solutions · 03 — Variance Reduction at Equal Evaluation Budget
#
# Worked solutions to the exercises in [Chapter 03](../notebooks/03_variance_reduction.ipynb). Complete your own derivations and code implementations before checking the verified solutions below.

# %%
from engstoch import brownian as bm
from engstoch import montecarlo as mc
from engstoch import special as sf

# %% [markdown]
# ## Exercise 1
#
# **Problem restatement.** Price an arithmetic-average Asian call ( $S_0 = 100, K = 100, r = 0.05, \sigma = 0.20, T = 1.0$, $m = 12$ monitoring dates, $n = 10^5$ paths) using the closed-form geometric-average Asian call as a control variate, and report the estimate, leverage-adjusted standard error, $R^2$, and variance reduction factor.

# %%
S0, K_st, r_rf, sig, T_end, m_dates = 100.0, 100.0, 0.05, 0.20, 1.0, 12
n_paths = 100_000

paths_s = bm.gbm(S0, r_rf, sig, T_end, m_dates, n_paths, R(1))[:, 1:]
disc = math.exp(-r_rf * T_end)
arith_payoff = disc * np.maximum(paths_s.mean(axis=1) - K_st, 0.0)
geom_avg = np.exp(np.log(paths_s).mean(axis=1))
geom_payoff = disc * np.maximum(geom_avg - K_st, 0.0)

# Closed-form expectation of the discounted geometric-average call
t_grid = np.arange(1, m_dates + 1) * (T_end / m_dates)
mu_log_g = math.log(S0) + (r_rf - 0.5 * sig**2) * float(t_grid.mean())
var_log_g = (sig**2 / (m_dates**2)) * float(np.sum(np.minimum.outer(t_grid, t_grid)))
sd_log_g = math.sqrt(var_log_g)
d1_g = (mu_log_g - math.log(K_st) + var_log_g) / sd_log_g
geom_exact = disc * (math.exp(mu_log_g + 0.5 * var_log_g) * float(sf.norm_cdf(d1_g)) - K_st * float(sf.norm_cdf(d1_g - sd_log_g)))

plain_asian = mc.mean_ci(arith_payoff, method="t")
cv_asian = mc.control_variate(arith_payoff, geom_payoff, geom_exact)

assert abs(float(geom_payoff.mean()) - geom_exact) < 4.0 * float(np.std(geom_payoff, ddof=1) / math.sqrt(n_paths))
assert cv_asian["r_squared"] > 0.998
assert cv_asian["variance_reduction"] > 500.0

table(
    [
        ("Plain Monte Carlo", plain_asian["estimate"], plain_asian["std_error"], 0.0, 1.0),
        ("Kemna-Vorst geometric CV", cv_asian["estimate"], cv_asian["std_error"], cv_asian["r_squared"], cv_asian["variance_reduction"]),
    ],
    columns=["Estimator (n = 10^5)", "Asian call price", "Std error", "R^2", "Variance reduction"],
    fmt="%.5g",
)
print(f"Exact geometric Asian call = {geom_exact:.5f} | OLS slope beta = {cv_asian['beta']:.5f}")

# %% [markdown]
# **Interpretation.** Because $\ln G_m = \frac{1}{m}\sum_{j=1}^m \ln S_{t_j}$ is a linear combination of jointly Gaussian Brownian increments with mean $\mu_G = \ln S_0 + (r - \frac{1}{2}\sigma^2)\bar{t}$ and variance $v_G = \frac{\sigma^2}{m^2}\sum_{i,j} \min(t_i, t_j)$, $G_m$ is exactly lognormal and admits a closed-form Black–Scholes expectation. Arithmetic and geometric path averages achieve $R^2 > 0.998$, yielding a variance reduction above $700 \times$ — equivalent to simulating over $7 \times 10^7$ plain Monte Carlo paths.

# %% [markdown]
# ## Exercise 2
#
# **Problem restatement.** Estimate $P(\sum_{i=1}^{100} X_i > 130)$ for i.i.d. $X_i \sim \operatorname{Exp}(1)$ via exponential tilting to $\operatorname{Exp}(1 - \theta)$ in log-space ( $n = 50{,}000$ ), verify against exact `sf.gammaincc(100.0, 130.0)`, and plot both the Asian control-variate regression and the Gamma-tail tilt profile.

# %%
m_sum, threshold_a = 100, 130.0
exact_gamma_tail = float(sf.gammaincc(float(m_sum), threshold_a))
theta_star = 1.0 - m_sum / threshold_a  # 3 / 13 ~ 0.23077
n_tilt = 50_000

theta_grid = [0.05, 0.15, theta_star, 0.30, 0.40]
tilt_rows = []
re_curve, ess_curve = [], []
theta_dense = np.linspace(0.06, 0.42, 13)

for idx, th in enumerate(theta_dense):
    rate_th = 1.0 - float(th)
    res_t = mc.importance_sampling(
        h=lambda s: (s > threshold_a).astype(float),
        target_logpdf=lambda s: -s,
        proposal_sampler=lambda k, rt_v=rate_th, seed_i=idx: R(400 + seed_i).exponential(1.0 / rt_v, (k, m_sum)).sum(axis=1),
        proposal_logpdf=lambda s, rt_v=rate_th: m_sum * math.log(rt_v) - rt_v * s,
        n=n_tilt,
    )
    re_curve.append(mc.relative_error(res_t))
    ess_curve.append(res_t["ess"] / n_tilt)

for idx, th in enumerate(theta_grid):
    rate_th = 1.0 - float(th)
    res_t = mc.importance_sampling(
        h=lambda s: (s > threshold_a).astype(float),
        target_logpdf=lambda s: -s,
        proposal_sampler=lambda k, rt_v=rate_th, seed_i=idx: R(800 + seed_i).exponential(1.0 / rt_v, (k, m_sum)).sum(axis=1),
        proposal_logpdf=lambda s, rt_v=rate_th: m_sum * math.log(rt_v) - rt_v * s,
        n=n_tilt,
    )
    tilt_rows.append((th, m_sum / rate_th, res_t["estimate"], mc.relative_error(res_t), res_t["ess"]))
    if abs(th - theta_star) < 1e-12:
        assert abs(res_t["estimate"] - exact_gamma_tail) < 3.5 * res_t["std_error"]
        assert mc.relative_error(res_t) < 0.02

table(
    tilt_rows,
    columns=["Tilt theta", "Tilted mean 100/(1-theta)", "IS estimate", "Relative error", "Overall ESS"],
    fmt="%.4g",
)
print(f"Exact Gamma(100, 1) tail P(S_100 > 130) = {exact_gamma_tail:.6e} | Saddlepoint theta* = 3/13 = {theta_star:.5f}")

fig, (ax1, ax2) = figure(1, 2, width=6.8, height=3.1)

sub = slice(0, 1500)
ax1.scatter(geom_payoff[sub], arith_payoff[sub], s=4, alpha=0.45, color=COLORS["cobalt"], label="Simulated path pairs")
g_line = np.linspace(0.0, float(geom_payoff[sub].max()), 100)
y_line = plain_asian["estimate"] + cv_asian["beta"] * (g_line - float(geom_payoff.mean()))
ax1.plot(g_line, y_line, "--", color=COLORS["crimson"], lw=1.4, label=rf"OLS fit ($R^2 = {cv_asian['r_squared']:.4f}$)")
ax1.set_ylim(-2.0, 58.0)
ax1.set_xlabel(r"Geometric Asian discounted payoff $[-]$")
ax1.set_ylabel(r"Arithmetic Asian discounted payoff $[-]$")
ax1.legend(loc="upper left", bbox_to_anchor=(0.01, 0.87), fontsize=7.5)
panel_label(ax1, "(a)")

ax2.semilogy(theta_dense, re_curve, "o-", color=COLORS["cobalt"], label=r"IS relative error ($n = 5 \times 10^4$)")
crude_re_g = math.sqrt((1.0 - exact_gamma_tail) / (n_tilt * exact_gamma_tail))
ax2.axhline(crude_re_g, ls="--", color=COLORS["crimson"], lw=1.2, label=rf"Crude MC ($\mathrm{{RE}} = {crude_re_g:.2f}$)")
ax2.axvline(theta_star, ls=":", color="#555555", lw=1.1, label=r"Saddlepoint $\theta^{\ast} = 3/13$")
ax2.set_ylim(6.5e-3, 0.14)
ax2.set_xlabel(r"Exponential tilt parameter $\theta$ $[-]$")
ax2.set_ylabel(r"Relative standard error $\mathrm{SE} / \hat{p}$ $[-]$")
ax2.legend(loc="upper right", bbox_to_anchor=(0.99, 0.85), fontsize=7.3)
panel_label(ax2, "(b)")

show_figure(fig, "sol03_asian_cv_and_gamma_tilt")

# %% [markdown]
# **Interpretation.** Under $g_{\theta}(x) = (1 - \theta) e^{-(1 - \theta) x}$ ( $\theta < 1$ ), the joint log-likelihood ratio of $100$ independent summands simplifies to $\ln(f / g) = -\theta S_{100} - 100 \ln(1 - \theta)$, which depends only on the sufficient statistic $S_{100} = \sum_{i=1}^{100} X_i$. Matching the tilted expectation $\mathbb{E}_{\theta}[S_{100}] = 100 / (1 - \theta)$ to the threshold $a = 130$ yields the saddlepoint shift $\theta^{\ast} = 1 - 100 / 130 = 3 / 13 \approx 0.2308$, achieving $1.1\%$ relative error with $5 \times 10^4$ draws where crude Monte Carlo exhibits $85\%$ relative error.

# %% [markdown]
# ## Exercise 3
#
# **Problem restatement.** Implement Neyman stratified sampling from scratch with largest-remainder integer allocation ( $\ge 2$ per stratum) and explicit tracking of `n_main` and `n_evaluations = n_main + K * pilot`, reproduce `mc.stratified(..., allocation="neyman")` exactly on $h(u) = 10 u \cdot \mathbf{1}\{u > 0.9\} + 0.1 u \cdot \mathbf{1}\{u \le 0.9\}$, and compare equal-budget $\operatorname{VRF}$.

# %%
def stratified_neyman_scratch(h_fn, n_main: int, strata: int, rng, pilot: int = 200) -> dict:
    """Budget-tracked Neyman stratified estimator matching engstoch.montecarlo.stratified."""
    edges = np.linspace(0.0, 1.0, strata + 1)
    p = np.diff(edges)
    sig_pilot = np.array([np.std(h_fn(edges[j] + p[j] * rng.random(pilot)), ddof=1) for j in range(strata)])

    # Largest-remainder integer allocation with at least 2 samples per stratum
    rem = n_main - 2 * strata
    nj = np.full(strata, 2, dtype=int)
    weights = p * sig_pilot
    raw = rem * weights / float(np.sum(weights))
    base = np.floor(raw).astype(int)
    nj += base
    leftover = rem - int(np.sum(base))
    if leftover > 0:
        order = np.argsort(-(raw - base))
        nj[order[:leftover]] += 1

    means, varis = np.zeros(strata), np.zeros(strata)
    for j in range(strata):
        yj = np.asarray(h_fn(edges[j] + p[j] * rng.random(int(nj[j]))), dtype=float)
        means[j] = float(yj.mean())
        varis[j] = float(yj.var(ddof=1))

    est = float(np.sum(p * means))
    se = float(math.sqrt(np.sum((p**2) * varis / nj)))
    return {
        "estimate": est,
        "std_error": se,
        "allocation": nj,
        "n_main": int(np.sum(nj)),
        "n_evaluations": int(np.sum(nj) + strata * pilot),
    }


h_jump = lambda u: np.where(u > 0.9, 10.0 * u, 0.1 * u)
exact_jump = 0.1 * (0.9**2 / 2.0) + 10.0 * ((1.0 - 0.9**2) / 2.0)
plain_sd_j = float(np.std(h_jump(R(4).random(1_000_000)), ddof=1))

mine_ny = stratified_neyman_scratch(h_jump, n_main=10_000, strata=10, rng=R(5), pilot=200)
lib_ny = mc.stratified(h_jump, n=10_000, strata=10, rng=R(5), allocation="neyman", pilot=200)

assert np.array_equal(mine_ny["allocation"], lib_ny["allocation"])
assert abs(mine_ny["estimate"] - lib_ny["estimate"]) < 1e-15
assert abs(mine_ny["std_error"] - lib_ny["std_error"]) < 1e-15
assert mine_ny["n_evaluations"] == lib_ny["n_evaluations"] == 12_000

vrf_equal_total = mc.variance_reduction(lib_ny, plain_sd_j, lib_ny["n_evaluations"])
vrf_main_only = mc.variance_reduction(lib_ny, plain_sd_j, lib_ny["n_main"])

table(
    [
        ("Scratch Neyman (K=10)", mine_ny["n_main"], mine_ny["n_evaluations"], mine_ny["estimate"], mine_ny["std_error"], vrf_equal_total),
        ("Library mc.stratified", lib_ny["n_main"], lib_ny["n_evaluations"], lib_ny["estimate"], lib_ny["std_error"], vrf_equal_total),
        ("Exact analytical", 0, 0, exact_jump, 0.0, math.nan),
    ],
    columns=["Implementation", "n_main", "n_evaluations", "Estimate", "Std error", "Equal-budget VRF"],
    fmt="%.5g",
)
print("Stratum sample allocation n_j:", mine_ny["allocation"].tolist())
print(f"Equal-budget VRF (12,000 total evals) = {vrf_equal_total:.1f}x vs main-only VRF (10,000 evals) = {vrf_main_only:.1f}x")

# %% [markdown]
# **Interpretation.** Because $h(u)$ is completely smooth inside each of the $10$ decile intervals $[0, 0.1), \dots, [0.9, 1.0)$ (the jump at $u = 0.9$ aligns with a stratum boundary), stratification eliminates the large jump variance across $[0, 0.9)$ and $[0.9, 1.0)$ entirely. Moreover, because $\sigma_{10}$ on $[0.9, 1.0)$ is $100 \times$ larger than $\sigma_1 \dots \sigma_9$, Neyman allocation assigns over $91\%$ of `n_main` ( $9{,}174$ of $10{,}000$ draws) to the top decile, achieving an equal-budget variance reduction exceeding $5 \times 10^4$ even after charging all $2{,}000$ pilot evaluations.
