# %% [markdown]
# # Chapter 02 — Monte Carlo Estimation and Confidence Coverage
#
# An engineering simulation estimate is a random variable: reporting a point average without a calibrated uncertainty interval is indistinguishable from reporting an unverified guess. Monte Carlo integration replaces deterministic quadrature over $d$ -dimensional domains by the sample average of independent draws, achieving a standard error $\sigma / \sqrt{n}$ that is independent of dimension $d$. Making that convergence guarantee trustworthy in practice requires Student $t$ calibration on small pilots, streaming variance recurrences immune to floating-point cancellation, empirical coverage audits on skewed or heavy-tailed payoffs, and score-based intervals that do not collapse when rare failure events produce zero hits.
#
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# - Formulate Monte Carlo estimators, standard errors, and confidence intervals via the strong law of large numbers and central limit theorem, and contrast $\mathcal{O}(n^{-1/2})$ scaling against the $\mathcal{O}(N^{-2/d})$ curse of dimensionality in tensor-product grids.
# - Distinguish normal $z$ from Student $t$ intervals at small sample sizes, implement Stein's two-stage sequential stopping rule (`mc.two_stage`) using $t_{n_0 - 1, 1 - \alpha/2}$, and explain why skewed or heavy-tailed payoffs suffer systematic upper-tail undercoverage.
# - Implement Welford's single-pass variance recurrence to prevent catastrophic floating-point cancellation under large baseline offsets.
# - Quantify the $(n p)^{-1/2}$ relative-error scaling of rare-event Bernoulli estimation and replace degenerate Wald intervals at $k = 0$ hits with the Wilson score interval (`mc.proportion_ci`).
#
# | Symbol | Meaning | Domain / Units |
# | :--- | :--- | :--- |
# | $\mu, \sigma^2$ | True expectation $\mathbb{E}[Y]$ and finite variance $\operatorname{Var}(Y)$ | $\mathbb{R}, \mathbb{R}_{\ge 0}$ $[Y], [Y^2]$ |
# | $\hat{\mu}_n, s_n$ | Sample mean and Bessel-corrected sample standard deviation | $\mathbb{R}, \mathbb{R}_{\ge 0}$ $[Y]$ |
# | $\operatorname{SE}_n$ | Estimated standard error $s_n / \sqrt{n}$ | $\mathbb{R}_{\ge 0}$ $[Y]$ |
# | $1 - \alpha, h$ | Nominal confidence level and target interval half-width | $(0, 1), \mathbb{R}_{>0}$ $[-], [Y]$ |
# | $n_0, t_{n_0 - 1}$ | Two-stage pilot sample size and Student $t$ critical quantile | $\mathbb{Z}_{\ge 2}, \mathbb{R}_{>0}$ $[-]$ |
# | $p, \hat{p}_n$ | Rare-event probability $P(A)$ and binomial frequency $K / n$ | $(0, 1), [0, 1]$ $[-]$ |
# | $\operatorname{RE}(\hat{p}_n)$ | Relative standard error $\operatorname{SE}(\hat{p}_n) / \hat{p}_n$ | $\mathbb{R}_{\ge 0}$ $[-]$ |

# %%
from engstoch import montecarlo as mc
from engstoch import output as oa
from engstoch import special as sf

# %% [markdown]
# ## 2. Physical Principles and Probabilistic Formulation
#
# ### 2.1 Law of Large Numbers, Central Limit Scaling, and High-Dimensional Quadrature
#
# Let $Y_1, \dots, Y_n$ be independent copies of a square-integrable simulation output $Y = h(\mathbf{X})$ with mean $\mu = \mathbb{E}[Y]$ and variance $\sigma^2 = \operatorname{Var}(Y) < \infty$. By Kolmogorov's strong law of large numbers, $\hat{\mu}_n = \frac{1}{n}\sum_{i=1}^n Y_i \to \mu$ almost surely as $n \to \infty$, and by the Lindeberg–Lévy central limit theorem,
#
# $$\frac{\hat{\mu}_n - \mu}{\sigma / \sqrt{n}} \xrightarrow{d} \mathcal{N}(0, 1), \qquad s_n^2 = \frac{1}{n - 1}\sum_{i=1}^n (Y_i - \hat{\mu}_n)^2 \xrightarrow{p} \sigma^2$$
#
# Substituting $\operatorname{SE}_n = s_n / \sqrt{n}$ shows that gaining one additional decimal digit of precision requires $100 \times$ more replications. Conversely, on the hypercube $[0, 1]^d$, a tensor-product midpoint rule with $N = m^d$ evaluations places $m = N^{1/d}$ nodes per axis and achieves smooth-integrand error $\mathcal{O}(m^{-2}) = \mathcal{O}(N^{-2/d})$, which falls behind Monte Carlo's dimension-free $\mathcal{O}(N^{-1/2})$ rate once $d > 4$.
#
# ### 2.2 Student $t$ Calibration, Stein's Two-Stage Stopping, and Skewness Undercoverage
#
# When $Y_i \sim \mathcal{N}(\mu, \sigma^2)$, the pivot $(\hat{\mu}_n - \mu) / (s_n / \sqrt{n})$ follows Student's $t_{n-1}$ distribution exactly for every $n \ge 2$. Replacing $t_{n-1, 1 - \alpha/2}$ with the normal quantile $z_{1 - \alpha/2}$ ignores uncertainty in $s_n$ and undercovers whenever $n$ is small. The same distinction governs **Stein's (1945) two-stage sequential procedure** for a prescribed half-width $h > 0$: a pilot of $n_0$ draws estimates $s_0$, and the total sample size is set to
#
# $$N = \max\left(n_0, \left\lceil \left(\frac{t_{n_0 - 1, 1 - \alpha/2} s_0}{h}\right)^2 \right\rceil\right)$$
#
# Because $s_0$ enters the denominator of the random sample size $N$, using $t_{n_0 - 1, 1 - \alpha/2}$ rather than $z_{1 - \alpha/2}$ compensates for downward fluctuations in $s_0$ that would otherwise stop the simulation too early.
#
# For positively skewed or heavy-tailed engineering outputs (such as exponential repair durations or lognormal structural losses with skewness $\gamma_3 = \mathbb{E}[(Y - \mu)^3] / \sigma^3 \gg 0$ ), a one-term Edgeworth expansion reveals that $\hat{\mu}_n$ and $s_n$ are positively correlated: $\operatorname{Cov}(\hat{\mu}_n, s_n^2) = \gamma_3 \sigma^3 / n > 0$. Samples that happen to miss rare upper-tail spikes simultaneously underestimate $\hat{\mu}_n$ *and* shrink $s_n$, pulling the upper confidence endpoint $\hat{\mu}_n + t_{n-1} s_n / \sqrt{n}$ below $\mu$ far more often than $\alpha / 2$.
#
# ### 2.3 Rare-Event Relative Error and Wilson Score vs Wald Intervals
#
# Estimating a small failure probability $p = P(Y \in A) \ll 1$ via $K = \sum_{i=1}^n \mathbf{1}\{Y_i \in A\} \sim \operatorname{Binomial}(n, p)$ yields $\hat{p}_n = K / n$ with exact relative standard error
#
# $$\operatorname{RE}(\hat{p}_n) = \frac{\sqrt{p(1 - p) / n}}{p} = \sqrt{\frac{1 - p}{n p}} \approx \frac{1}{\sqrt{n p}}$$
#
# Achieving $10\%$ relative error requires $n \approx 100 / p$ draws ( $10^8$ draws when $p = 10^{-6}$ ). Worse, when $n p \lesssim 1$, zero hits ( $K = 0, \hat{p}_n = 0$ ) occur with probability $(1 - p)^n \approx e^{-n p}$, causing the plug-in **Wald interval** $\hat{p}_n \pm z \sqrt{\hat{p}_n(1 - \hat{p}_n) / n}$ to collapse to the degenerate point $[0, 0]$. Inverting the exact quadratic score test $(\hat{p}_n - p)^2 \le z^2 p(1 - p) / n$ yields **Wilson's (1927) score interval**:
#
# $$L, U = \frac{\hat{p}_n + \frac{z^2}{2n} \pm z \sqrt{\frac{\hat{p}_n(1 - \hat{p}_n)}{n} + \frac{z^2}{4n^2}}}{1 + z^2 / n}$$
#
# Even when $K = 0$, Wilson's interval returns the non-degenerate upper bound $U_0 = z^2 / (n + z^2) \approx 3.84 / n$ at $95\%$ confidence, honestly bounding the unobserved risk.

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# We implement Welford's (1962) streaming single-pass mean/variance recurrence and the Wilson score interval directly from scratch, then verify exact numerical agreement against `engstoch.montecarlo.mean_ci` and `engstoch.montecarlo.proportion_ci`.

# %%
def welford_t_ci_scratch(x: np.ndarray, level: float = 0.95) -> dict:
    """Single-pass Welford mean, sample variance, and Student-t confidence interval."""
    count = 0
    mean = 0.0
    m2 = 0.0
    for val in np.asarray(x, dtype=float):
        count += 1
        delta = float(val) - mean
        mean += delta / count
        m2 += delta * (float(val) - mean)
    s2 = m2 / (count - 1)
    se = math.sqrt(s2 / count)
    t_crit = float(sf.t_ppf(0.5 + level / 2.0, count - 1))
    return {"estimate": mean, "std_dev": math.sqrt(s2), "std_error": se, "ci": (mean - t_crit * se, mean + t_crit * se)}


def wilson_ci_scratch(successes: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Invert (p_hat - p)^2 = z^2 p (1 - p) / n without plug-in variance collapse."""
    p_hat = successes / n
    z = float(sf.norm_ppf(0.5 + level / 2.0))
    z2_n = (z * z) / n
    denom = 1.0 + z2_n
    centre = (p_hat + 0.5 * z2_n) / denom
    half = (z * math.sqrt(p_hat * (1.0 - p_hat) / n + z2_n / (4.0 * n))) / denom
    return (centre - half, centre + half)


sample_test = np.exp(R(7).random(4000))
wf = welford_t_ci_scratch(sample_test, level=0.95)
lib_mc = mc.mean_ci(sample_test, level=0.95, method="t")
assert abs(wf["estimate"] - lib_mc["estimate"]) < 1e-14
assert abs(wf["std_error"] - lib_mc["std_error"]) < 1e-14
assert np.allclose(wf["ci"], lib_mc["ci"], atol=1e-14)

for k_hits in (0, 2, 17):
    ci_sc = wilson_ci_scratch(k_hits, 5000, level=0.95)
    ci_lb = mc.proportion_ci(k_hits, 5000, level=0.95)["ci"]
    assert np.allclose(ci_sc, ci_lb, atol=1e-15)

# %% [markdown]
# ### Numerical Watch-Out: Textbook Sum-of-Squares Cancellation and Naive Two-Stage Normal Stopping
#
# Two subtle numerical and statistical failures arise in naive Monte Carlo code:
#
# 1. **Catastrophic cancellation in $\sum Y_i^2 - n \bar{Y}^2$**: If a sensor or stiff energy baseline shifts unit-variance fluctuations by $10^9$, then $Y_i^2 \approx 10^{18}$ consumes all $53$ bits of an IEEE-754 float64 significand, erasing the $\mathcal{O}(1)$ variance signal completely (and often returning negative variance). Welford's centered difference updates remain accurate to full precision.
# 2. **Normal $z$ vs Student $t$ pilot stopping**: In a two-stage fixed-half-width run with small pilot $n_0 = 6$ on Gaussian data, plugging $z_{0.975} = 1.960$ instead of Stein's $t_{5, 0.975} = 2.571$ under-allocates $N$ whenever $s_0 < \sigma$, causing the prescribed fixed-width interval $\hat{\mu}_N \pm h$ to drop well below $95\%$ coverage.

# %%
# Watch-out 1: large baseline shift 10^9 destroys one-pass sum(Y^2) - n * Ybar^2
fluct = R(11).standard_normal(10_000)
shifted = fluct + 1.0e9
true_centered_var = float(np.var(fluct, ddof=1))
welford_shifted_var = welford_t_ci_scratch(shifted)["std_dev"] ** 2
naive_ss_var = float((np.sum(shifted**2) - len(shifted) * (np.mean(shifted) ** 2)) / (len(shifted) - 1))

assert abs(welford_shifted_var - true_centered_var) < 1e-7
assert abs(naive_ss_var - true_centered_var) > 5.0  # catastrophic float64 mantissa loss

# Watch-out 2: Stein Student-t two-stage stopping vs naive normal-z pilot stopping (n0 = 6, target half-width h = 0.25)
n_reps_ts = 1500
n0_pilot, hw_target = 6, 0.25
z95 = float(sf.norm_ppf(0.975))
stein_hits = 0
naive_z_hits = 0

for rep in range(n_reps_ts):
    gen_ts = R(5000 + rep)
    res_stein = mc.two_stage(gen_ts.standard_normal, half_width=hw_target, n0=n0_pilot, level=0.95)
    stein_hits += int(abs(res_stein["estimate"] - 0.0) <= hw_target)

    gen_nz = R(5000 + rep)
    pil = gen_nz.standard_normal(n0_pilot)
    s0_nz = float(np.std(pil, ddof=1))
    n_tot_nz = max(n0_pilot, int(math.ceil((z95 * s0_nz / hw_target) ** 2)))
    full_nz = np.r_[pil, gen_nz.standard_normal(n_tot_nz - n0_pilot)] if n_tot_nz > n0_pilot else pil
    naive_z_hits += int(abs(float(np.mean(full_nz)) - 0.0) <= hw_target)

cov_stein = stein_hits / n_reps_ts
cov_naive_z = naive_z_hits / n_reps_ts
assert cov_stein >= 0.94
assert cov_naive_z < cov_stein - 0.04

print(f"Shifted (offset 10^9) variance: exact = {true_centered_var:.6f}, Welford = {welford_shifted_var:.6f}, naive sum-of-squares = {naive_ss_var:.2f}")
print(f"Two-stage fixed-width (|mu_hat - mu| <= h, pilot n0 = 6) coverage: Stein t_5 = {cov_stein:.3f} vs naive normal-z = {cov_naive_z:.3f}")

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# We now execute three core benchmarking experiments with `engstoch.montecarlo` and `engstoch.output.coverage`:
#
# 1. Fixed-budget ( $N \approx 10^5$ evaluations) integration of $f(\mathbf{x}) = \exp(-\frac{1}{d}\sum_{j=1}^d x_j)$ across dimensions $d \in \{1, 2, 4, 8, 12, 16, 20\}$, comparing `mc.integrate` against an $m^d$ tensor-product midpoint grid ( $m = \operatorname{round}(N^{1/d})$ ).
# 2. Finite-sample empirical coverage of nominal $95\%$ normal $z$ and Student $t$ intervals across symmetric Gaussian, skewed Exponential, and heavy-tailed $\operatorname{Lognormal}(0, 1.5)$ payoffs.
# 3. Rare-event Gaussian tail estimation $P(Z > a)$ for $a \in \{1, 2, 3, 4, 5\}$ comparing Wilson score upper limits against Wald interval collapse.

# %%
# 1. Dimension sweep: Monte Carlo vs tensor-product midpoint quadrature at budget N = 100,000
budget_n = 100_000
dims_sweep = [1, 2, 4, 8, 12, 16, 20]
mc_dim_errs, grid_dim_errs = [], []
dim_rows = []

for d_val in dims_sweep:
    f_sep = lambda x, dv=d_val: np.exp(-np.sum(x, axis=1) / dv)
    exact_i = (d_val * (1.0 - math.exp(-1.0 / d_val))) ** d_val
    # Average absolute MC error across 8 independent seeds for a smooth expectation curve
    mc_e = float(
        np.mean([abs(mc.integrate(f_sep, np.zeros(d_val), np.ones(d_val), budget_n, R(100 * d_val + k))["estimate"] - exact_i) for k in range(8)])
    )
    res_single = mc.integrate(f_sep, np.zeros(d_val), np.ones(d_val), budget_n, R(d_val))
    m_axis = max(1, int(round(budget_n ** (1.0 / d_val))))
    nodes_1d = (np.arange(m_axis) + 0.5) / m_axis
    grid_est = float(np.mean(np.exp(-nodes_1d / d_val)) ** d_val)
    grid_e = abs(grid_est - exact_i)
    mc_dim_errs.append(mc_e)
    grid_dim_errs.append(grid_e)
    dim_rows.append((d_val, exact_i, mc_e, res_single["std_error"], m_axis, m_axis**d_val, grid_e))

assert grid_dim_errs[0] < mc_dim_errs[0]
assert mc_dim_errs[-1] < grid_dim_errs[-1]
table(dim_rows, columns=["d", "Exact integral", "Mean |MC err|", "MC SE", "Grid m/axis", "Grid m^d", "|Grid err|"], fmt="%.3g")

# 2. Rare-event table for P(Z > a) at n = 100,000
rare_rows = []
for a_lvl in (1.0, 2.0, 3.0, 4.0, 5.0):
    p_true = float(1.0 - sf.norm_cdf(a_lvl))
    k_obs = int(np.sum(R(int(a_lvl) + 30).standard_normal(budget_n) > a_lvl))
    w_res = mc.proportion_ci(k_obs, budget_n, level=0.95)
    p_hat = w_res["estimate"]
    wald_hi = p_hat + 1.959963984540054 * math.sqrt(p_hat * (1.0 - p_hat) / budget_n)
    rare_rows.append((a_lvl, p_true, k_obs, p_hat, wald_hi, w_res["ci"][1], math.sqrt((1.0 - p_true) / (budget_n * p_true))))

assert rare_rows[-1][2] == 0 and rare_rows[-1][4] == 0.0 and rare_rows[-1][5] > p_true
table(
    rare_rows,
    columns=["Threshold a", "Exact P(Z > a)", "Hits k", "p_hat", "Wald upper", "Wilson upper", "Theory RE"],
    fmt="%.3g",
)

# %%
# Figure 1: O(n^{-1/2}) Monte Carlo convergence and fixed-budget dimension scaling vs product grids
truth_exp = math.e - 1.0
sigma_exp = math.sqrt((math.e**2 - 1.0) / 2.0 - (math.e - 1.0) ** 2)
ns_conv = np.logspace(2, 6, 11).astype(int)
rms_errs, est_ses = [], []
for n_c in ns_conv:
    u_mat = R(int(n_c) + 7).random((24, int(n_c)))
    means_24 = np.exp(u_mat).mean(axis=1)
    rms_errs.append(float(np.sqrt(np.mean((means_24 - truth_exp) ** 2))))
    est_ses.append(mc.mean_ci(np.exp(u_mat[0]))["std_error"])

fig, (ax1, ax2) = figure(1, 2, width=6.8, height=3.1)

ax1.loglog(ns_conv, rms_errs, "o-", color=COLORS["cobalt"], label="24-run empirical RMSE")
ax1.loglog(ns_conv, est_ses, "s--", color=COLORS["cerulean"], label=r"Single-run $s_n / \sqrt{n}$")
ax1.loglog(ns_conv, sigma_exp / np.sqrt(ns_conv), ":", color=COLORS["crimson"], lw=1.5, label=r"Exact $\sigma / \sqrt{n}$")
slope_triangle(ax1, x0=1.5e3, y0=6.5e-3, slope=-0.5, width_decades=0.8, label=r"$n^{-1/2}$", above=False)
ax1.set_xlabel(r"Sample size $n$ $[\text{evaluations}]$")
ax1.set_ylabel(r"Estimation error $[-]$")
ax1.legend(loc="upper right", fontsize=7.6)
panel_label(ax1, "(a)", x=0.04, y=0.14)

ax2.semilogy(dims_sweep, grid_dim_errs, "s-", color=COLORS["crimson"], label=r"Midpoint tensor grid ($m^d \approx 10^5$)")
ax2.semilogy(dims_sweep, mc_dim_errs, "o-", color=COLORS["cobalt"], label=r"Monte Carlo ($n = 10^5$)")
ax2.set_xlabel(r"Integration dimension $d$ $[-]$")
ax2.set_ylabel(r"Absolute integration error $[-]$")
ax2.set_xlim(0, 21)
ax2.set_ylim(1.0e-12, 8.0e-3)
ax2.legend(loc="lower right", fontsize=7.6)
panel_label(ax2, "(b)")

show_figure(fig, "ch02_convergence_and_dimension")

# %%
# Figure 2: Finite-sample coverage across skewness/tails and rare-event Wilson vs Wald coverage
n_grid_cov = [6, 12, 25, 60, 200, 800, 2500]
n_mc_cov = 1600
cov_gauss_z, cov_gauss_t, cov_exp_t, cov_logn_t = [], [], [], []
z_crit = float(sf.norm_ppf(0.975))
truth_logn = math.exp(0.5 * 1.5**2)

for idx, n_sz in enumerate(n_grid_cov):
    t_crit = float(sf.t_ppf(0.975, n_sz - 1))
    g_c = R(8000 + idx)

    xg = g_c.standard_normal((n_mc_cov, n_sz))
    mg, seg = xg.mean(axis=1), xg.std(axis=1, ddof=1) / math.sqrt(n_sz)
    cov_gauss_z.append(oa.coverage(mg - z_crit * seg, mg + z_crit * seg, 0.0)["coverage"])
    cov_gauss_t.append(oa.coverage(mg - t_crit * seg, mg + t_crit * seg, 0.0)["coverage"])

    xe = g_c.exponential(1.0, (n_mc_cov, n_sz))
    me, see = xe.mean(axis=1), xe.std(axis=1, ddof=1) / math.sqrt(n_sz)
    cov_exp_t.append(oa.coverage(me - t_crit * see, me + t_crit * see, 1.0)["coverage"])

    xl = g_c.lognormal(0.0, 1.5, (n_mc_cov, n_sz))
    ml, sel = xl.mean(axis=1), xl.std(axis=1, ddof=1) / math.sqrt(n_sz)
    cov_logn_t.append(oa.coverage(ml - t_crit * sel, ml + t_crit * sel, truth_logn)["coverage"])

assert cov_gauss_z[0] < 0.91 and abs(cov_gauss_t[0] - 0.95) < 0.025
assert cov_logn_t[2] < 0.88  # strong heavy-tail undercoverage at n = 25

# Rare-event coverage across p in [2e-4, 5e-2] at fixed n = 2000
p_grid_rare = np.logspace(-3.7, -1.3, 14)
n_rare_trials = 2000
cov_wald_rare, cov_wilson_rare = [], []
gen_rare = R(9400)
for p_val in p_grid_rare:
    k_sim = gen_rare.binomial(n_rare_trials, p_val, size=15_000)
    ph = k_sim / n_rare_trials
    hw_w = z_crit * np.sqrt(ph * (1.0 - ph) / n_rare_trials)
    cov_wald_rare.append(float(np.mean((ph - hw_w <= p_val) & (p_val <= ph + hw_w))))

    z2_n = (z_crit**2) / n_rare_trials
    ctr = (ph + 0.5 * z2_n) / (1.0 + z2_n)
    hw_wi = z_crit * np.sqrt(ph * (1.0 - ph) / n_rare_trials + z2_n / (4.0 * n_rare_trials)) / (1.0 + z2_n)
    cov_wilson_rare.append(float(np.mean((ctr - hw_wi <= p_val) & (p_val <= ctr + hw_wi))))

assert cov_wald_rare[0] < 0.45 and min(cov_wilson_rare) > 0.925

fig, (ax1, ax2) = figure(1, 2, width=6.8, height=3.1)

ax1.axhline(0.95, ls="--", color="#555555", lw=1.0, label="Nominal 0.95")
ax1.semilogx(n_grid_cov, cov_gauss_t, "o-", color=COLORS["cobalt"], label=r"Gaussian ($t_{n-1}$)")
ax1.semilogx(n_grid_cov, cov_gauss_z, "o--", color=COLORS["cerulean"], label=r"Gaussian (normal $z$)")
ax1.semilogx(n_grid_cov, cov_exp_t, "s-", color=COLORS["coral"], label=r"Exponential ($t_{n-1}$)")
ax1.semilogx(n_grid_cov, cov_logn_t, "^-", color=COLORS["crimson"], label=r"$\mathrm{Lognormal}(0, 1.5)$ ($t_{n-1}$)")
ax1.set_ylim(0.65, 1.00)
ax1.set_xlabel(r"Sample size $n$ $[\text{draws}]$")
ax1.set_ylabel(r"Empirical 95% coverage $[-]$")
ax1.legend(loc="lower right", fontsize=7.2)
panel_label(ax1, "(a)")

ax2.axhline(0.95, ls="--", color="#555555", lw=1.0, label="Nominal 0.95")
ax2.semilogx(p_grid_rare, cov_wilson_rare, "o-", color=COLORS["cobalt"], label="Wilson score interval")
ax2.semilogx(p_grid_rare, cov_wald_rare, "s-", color=COLORS["crimson"], label="Plug-in Wald interval")
ax2.set_ylim(0.20, 1.07)
ax2.set_xlabel(r"True event probability $p$ $[-]$ ($n = 2000$)")
ax2.set_ylabel(r"Empirical 95% coverage $[-]$")
ax2.legend(loc="lower right", fontsize=7.6)
panel_label(ax2, "(b)")

show_figure(fig, "ch02_coverage_and_wilson")

# %% [markdown]
# ### How to Read the Figures
#
# - **Figure `ch02_convergence_and_dimension` (Tier 1 analytical & multi-dimensional quadrature verification)**: Panel `(a)` verifies that both the 24-replication root-mean-square error and single-run standard error $s_n / \sqrt{n}$ follow the exact $\sigma n^{-1/2}$ power law on $\mathbb{E}[e^U] = e - 1$. Panel `(b)` compares absolute error at fixed budget $N \approx 10^5$ across dimensions $d = 1 \dots 20$: tensor-product midpoint quadrature excels in $d \le 2$ ( $\mathcal{O}(N^{-2/d})$ ) but degrades to $2$ or $3$ nodes per axis for $d \ge 12$, whereas `mc.integrate` maintains $\sim 10^{-3}$ accuracy across all $d$.
# - **Figure `ch02_coverage_and_wilson` (Tier 1 empirical coverage calibration)**: Panel `(a)` evaluates $1{,}600$ independent confidence intervals per sample size $n$: on Gaussian outputs, Student $t$ intervals hold $95\%$ coverage down to $n = 6$ while normal $z$ intervals drop below $90\%$; on positively skewed $\operatorname{Exp}(1)$ and heavy-tailed $\operatorname{Lognormal}(0, 1.5)$ outputs, joint underestimation of $(\hat{\mu}_n, s_n)$ depresses coverage until $n \gtrsim 10^3 \text{–} 10^4$. Panel `(b)` shows rare-event binomial coverage at $n = 2000$: Wald coverage collapses toward $1 - (1 - p)^n$ as $n p \to 0$, while Wilson's score interval stays near $95\%$ across the entire domain.

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
#
# - Monte Carlo standard error scales as $\sigma / \sqrt{n}$ regardless of dimension $d$, overtaking fixed-budget tensor-product grids once $d \gtrsim 5 \text{–} 8$.
# - Student $t$ critical values calibrate small-sample variance uncertainty in both fixed $n$ intervals and Stein's two-stage sequential rule (`mc.two_stage`), whereas normal $z$ quantiles under-allocate and undercover on small pilots.
# - Heavy right skewness induces positive correlation between $\hat{\mu}_n$ and $s_n$, causing standard intervals (and naive resampled intervals) to undercover until $n$ is large enough to sample the tail reliably.
# - Crude rare-event estimation suffers relative error $\sim (n p)^{-1/2}$; Wilson score intervals remain calibrated even at $K = 0$ hits where Wald intervals collapse to $[0, 0]$.
#
# ### Self-Check Questions
#
# 1. **To reduce a Monte Carlo confidence half-width from $0.02$ to $0.001$ ( $20 \times$ tighter), by what factor must $n$ increase?**
#    *Answer:* Because $h \propto \sigma / \sqrt{n}$, reducing $h$ by a factor of $20$ requires $20^2 = 400$ times as many independent evaluations.
# 2. **Why does `mc.two_stage` use $t_{n_0 - 1, 1 - \alpha/2}$ instead of $z_{1 - \alpha/2}$ to compute the target sample size $N$?**
#    *Answer:* The pilot standard deviation $s_0$ is random; whenever $s_0$ fluctuates below $\sigma$, a normal $z$ formula stops early with too few samples, whereas Stein's $t_{n_0 - 1}$ quantile inflates $N$ to preserve exact coverage on Gaussian outputs.
# 3. **What upper bound does a $95\%$ Wilson score interval report when $0$ failures occur in $n = 10{,}000$ tests, and what does the Wald interval report?**
#    *Answer:* The Wald interval reports $[0, 0]$, falsely asserting zero failure risk; the Wilson score interval reports $[0, z^2 / (n + z^2)] \approx [0, 3.84 \times 10^{-4}]$, consistent with the rule of three ( $-\ln(0.05) / n \approx 3 / n$ for one-sided bounds).

# %% [markdown]
# ## 6. Exercises
#
# 1. **Estimating $\pi$ and computational cost of six digits**: Estimate $\pi$ from $n = 10^6$ uniform points in $[0, 1)^2$ via $Y = 4 \cdot \mathbf{1}\{U_1^2 + U_2^2 \le 1\}$ with a $99\%$ confidence interval (`mc.mean_ci`), and compute both the sample size `mc.sample_size` and the runtime in hours at $10^8$ points per second required to guarantee a $99\%$ half-width $h = 5 \times 10^{-6}$.
# 2. **Heavy-tail coverage — Student $t$ vs percentile bootstrap**: For $Y \sim \operatorname{Lognormal}(0, 1.5)$ (exact mean $e^{1.125} \approx 3.0802$ ) at $n = 1000$, compare empirical $95\%$ coverage across $500$ independent replications of the Student $t$ interval (`mc.mean_ci(..., method="t")`) and a percentile bootstrap interval ( $2000$ resamples per replication). Explain why ordinary bootstrap resampling does not eliminate the undercoverage.
# 3. **Implement Wilson vs Wald rare-event coverage**: Write the Wilson score interval from scratch and compare its empirical $95\%$ coverage against the plug-in Wald interval for $p = 0.001, n = 2000$ across $20{,}000$ binomial replications, verifying exact numerical parity with `mc.proportion_ci`.
#
# Companion solutions: [Worked Solutions · 02](../solutions/02_solutions.ipynb)
