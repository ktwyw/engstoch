# %% [markdown]
# # 15 · Brownian Motion
#
# Standard Brownian motion (the Wiener process) is the continuous-time scaling limit of random walks and the driving noise of diffusion physics, financial asset pricing, and continuous-time state estimation. Its sample paths are continuous everywhere yet differentiable nowhere, accumulating deterministic quadratic variation $[W, W]_t = t$ while their total path length diverges as the observation mesh refines.
#
# ## 1. Learning Objectives and Engineering Context
#
# After completing this chapter, you will be able to:
#
# - **Construct** exact Brownian paths via Gaussian increments, Lévy midpoint (Brownian-bridge) refinement, Donsker random-walk scaling, and the Karhunen–Loève eigenfunction expansion.
# - **Quantify** path roughness by contrasting finite quadratic variation against unbounded total variation across dyadic partitions, motivating Itô calculus.
# - **Evaluate** running-maximum and inverse-Gaussian first-passage distributions overflow-free via the scaled complementary error function $\operatorname{erfcx}$, and eliminate discrete barrier-monitoring bias with Rao–Blackwellised Brownian-bridge survival weights.
# - **Diagnose** non-stationary volatility regimes in historical asset records (`prices.csv`) and explain why pooled log-returns from shifting geometric Brownian motion exhibit excess kurtosis.
#
# ### Engineering Context and Notation
#
# Continuous-time monitoring systems observe diffusing particles, structural voltages, and traded prices only at discrete sampling intervals $\Delta t = T / n$. Whenever an engineering specification depends on a path extremum—such as thermal threshold exceedance, polymer chain adsorption, or knock-out barrier contracts—naive grid checking misses excursions between samples. Brownian-bridge conditioning restores continuous-time accuracy on coarse grids without sub-stepping.
#
# | Symbol | Meaning | Domain / Units |
# | :--- | :--- | :--- |
# | $W_t$ | Standard one-dimensional Brownian motion starting at $W_0 = 0$ | $\mathbb{R}$ ( $\text{time}^{1/2}$ ) |
# | $X_t$ | Drifted Brownian motion $\mu t + \sigma W_t$ or Ornstein–Uhlenbeck state | $\mathbb{R}$ (state units) |
# | $S_t$ | Geometric Brownian motion price $S_0 \exp( (\mu - \sigma^2 / 2) t + \sigma W_t )$ | $(0, \infty)$ (currency) |
# | $\mu, \sigma$ | Drift rate and volatility (diffusion) parameter | $\text{time}^{-1}$, $\text{time}^{-1/2}$ |
# | $\theta$ | Ornstein–Uhlenbeck mean-reversion rate | $[0, \infty)$ ( $\text{time}^{-1}$ ) |
# | $T_a$ | First-passage time $\inf\{ t \ge 0 : X_t \ge a \}$ to level $a > 0$ | $[0, \infty]$ (time) |
# | $B, K$ | Continuous knock-out barrier level and option strike | $[0, \infty)$, $(0, \infty)$ (currency) |
# | $p_{\text{cross}, k}$ | Conditional Brownian-bridge barrier-crossing probability on $[t_k, t_{k+1}]$ | $[0, 1]$ (dimensionless) |

# %% [markdown]
# ## 2. Physical Principles and Probabilistic Formulation
#
# ### 2.1 Gaussian Characterisation, Lévy Refinement, and Quadratic Variation
#
# A stochastic process $\{W_t : t \ge 0\}$ is a standard Brownian motion if $W_0 = 0$, increments over disjoint intervals are independent with $W_t - W_s \sim \mathcal{N}(0, t - s)$ for $0 \le s < t$, and $t \mapsto W_t$ is almost surely continuous. Consequently, $\{W_t\}$ is a zero-mean Gaussian process completely determined by its covariance kernel:
#
# $$\operatorname{Cov}(W_s, W_t) = \min(s, t).$$
#
# Conditioning on two endpoints $W_a = x_a$ and $W_b = x_b$ over $\Delta t = b - a$ yields a **Brownian bridge**. At the midpoint $m = (a + b) / 2$, the conditional law is Gaussian with mean halfway between the endpoints and variance quartered:
#
# $$W_m \mid (W_a = x_a, W_b = x_b) \sim \mathcal{N}\left( \frac{x_a + x_b}{2}, \frac{\Delta t}{4} \right).$$
#
# Iterating this midpoint insertion on dyadic grids constructs a continuous path top-down (Lévy's construction) and lets adaptive solvers refine an existing trajectory without altering coarse nodes.
#
# Along a uniform partition $0 = t_0 < t_1 < \cdots < t_n = T$ with mesh $\Delta t = T / n$, each increment satisfies $\mathbb{E}[(\Delta W_k)^2] = \Delta t$ and $\operatorname{Var}((\Delta W_k)^2) = 2 (\Delta t)^2$. Summing across all $n$ subintervals gives:
#
# $$\mathbb{E}\left[ \sum_{k=0}^{n-1} (\Delta W_k)^2 \right] = T, \qquad \operatorname{Var}\left( \sum_{k=0}^{n-1} (\Delta W_k)^2 \right) = \frac{2 T^2}{n} \xrightarrow{n \to \infty} 0,$$
#
# whereas the expected total variation $\mathbb{E}\left[ \sum_{k=0}^{n-1} \lvert \Delta W_k \rvert \right] = \sqrt{2 n T / \pi}$ diverges as $n^{1/2}$.
#
# ### 2.2 Exact Ornstein–Uhlenbeck Sampling and the Zero-Reversion Limit
#
# The Ornstein–Uhlenbeck (OU) velocity or rate process $dX_t = \theta (\mu - X_t) \mathrm{d}t + \sigma \mathrm{d}W_t$ integrates over a step $\Delta t$ to an exact discrete-time $\text{AR}(1)$ update:
#
# $$X_{t + \Delta t} = \mu + (X_t - \mu) e^{-\theta \Delta t} + \sqrt{v(\theta, \Delta t)} Z, \qquad v(\theta, \Delta t) = \sigma^2 \frac{1 - e^{-2 \theta \Delta t}}{2 \theta},$$
#
# with $Z \sim \mathcal{N}(0, 1)$. As $\theta \to 0$, naive division produces $0 / 0$; rewriting the numerator with $-\operatorname{expm1}(-2 \theta \Delta t)$ for $\lvert \theta \rvert > 10^{-12}$ and expanding $v(\theta, \Delta t) = \sigma^2 \Delta t (1 - \theta \Delta t + \mathcal{O}(\theta^2 \Delta t^2))$ near $\theta = 0$ preserves machine precision continuously into pure Brownian motion.
#
# ### 2.3 Reflection Principle, `erfcx`-Stabilised First Passage, and Rao–Blackwellised Bridges
#
# For standard Brownian motion and barrier $a > 0$, reflecting every trajectory after $T_a = \inf\{ s \ge 0 : W_s = a \}$ pairs paths ending above $a$ with paths attaining $M_t = \max_{s \le t} W_s \ge a$ and ending below $a$, giving $\mathbb{P}(M_t \ge a) = 2 \Phi(-a / \sqrt{t})$. With drift $X_t = \mu t + \sigma W_t$, Girsanov's change of measure yields the inverse-Gaussian cumulative distribution:
#
# $$\mathbb{P}(T_a \le t) = \Phi\left( \frac{\mu t - a}{\sigma \sqrt{t}} \right) + \exp\left( \frac{2 \mu a}{\sigma^2} \right) \Phi\left( \frac{-\mu t - a}{\sigma \sqrt{t}} \right).$$
#
# When $2 \mu a / \sigma^2 > 709$, $\exp(2 \mu a / \sigma^2)$ overflows IEEE-754 double precision even though $\Phi(z_2)$ for $z_2 = (-\mu t - a) / (\sigma \sqrt{t}) < 0$ is exponentially small of matching order. Expressing $\Phi(z_2) = \frac{1}{2} \operatorname{erfc}(-z_2 / \sqrt{2}) = \frac{1}{2} e^{-z_2^2 / 2} \operatorname{erfcx}(-z_2 / \sqrt{2})$ merges the exponents analytically into a single non-positive quantity:
#
# $$\exp\left( \frac{2 \mu a}{\sigma^2} \right) \Phi(z_2) = \frac{1}{2} \exp\left( \frac{2 \mu a}{\sigma^2} - \frac{z_2^2}{2} \right) \operatorname{erfcx}\left( \frac{-z_2}{\sqrt{2}} \right), \qquad \frac{2 \mu a}{\sigma^2} - \frac{z_2^2}{2} = -\frac{(a - \mu t)^2}{2 \sigma^2 t} \le 0.$$
#
# By the same reflection argument applied conditionally on $[t_k, t_{k+1}]$, a drifted Brownian path with endpoints $x_k, x_{k+1}$ strictly on the safe side of a barrier $b$ crosses $b$ inside $(t_k, t_{k+1})$ with probability (drift cancels in the Brownian bridge law):
#
# $$p_{\text{cross}, k} = \exp\left( -\frac{2 (x_k - b) (x_{k+1} - b)}{\sigma^2 \Delta t} \right).$$
#
# Instead of flipping auxiliary Bernoulli coins $\mathbf{1}_{\{U_k \ge p_{\text{cross}, k}\}}$ to decide survival, conditioning on the grid skeleton $\{X_{t_0}, \dots, X_{t_n}\}$ replaces the binary indicator by its exact conditional expectation—the **Rao–Blackwellised survival weight**:
#
# $$W_{\text{surv}} = \left( \prod_{k=0}^{n} \mathbf{1}_{\{X_{t_k} \text{ safe}\}} \right) \prod_{k=0}^{n-1} (1 - p_{\text{cross}, k}).$$
#
# By the law of total variance, $\operatorname{Var}(g(X_T) W_{\text{surv}}) \le \operatorname{Var}(g(X_T) \mathbf{1}_{\{\text{survive}\}})$ while completely removing the $\mathcal{O}(\sqrt{\Delta t})$ discrete-monitoring bias.

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# Before calling `engstoch.brownian`, we implement two core primitives directly in pure NumPy: (1) overflow-free inverse-Gaussian first-passage evaluation via $\operatorname{erfcx}$, and (2) Rao–Blackwellised Brownian-bridge pricing of a continuously monitored down-and-out call $e^{-r T} \mathbb{E}[(S_T - K)^+ \mathbf{1}_{\{\min_{t \le T} S_t > B\}}]$ in log-price coordinates $X_t = \ln S_t$.

# %%
from engstoch import brownian as bm
from engstoch import datasets
from engstoch import rngtests as rt
from engstoch import special as sf


def first_passage_cdf_scratch(t: float, a: float, drift: float, sigma: float) -> float:
    """Overflow-free P(T_a <= t) using the scaled complementary error function erfcx."""
    st = sigma * math.sqrt(t)
    z1 = (drift * t - a) / st
    z2 = (-drift * t - a) / st
    log_pref = 2.0 * drift * a / (sigma * sigma)
    # Merge log_pref with -0.5 * z2^2 so the exponent is -(a - drift * t)^2 / (2 * sigma^2 * t) <= 0
    second_term = 0.5 * math.exp(log_pref - 0.5 * z2 * z2) * float(sf.erfcx(-z2 / math.sqrt(2.0)))
    return float(sf.norm_cdf(z1)) + second_term


def down_and_out_rb_scratch(
    S0: float, K: float, B: float, r: float, sigma: float, T: float, n_steps: int, n_paths: int, seed: int = 11
) -> dict:
    """Price a continuously monitored down-and-out call via Rao-Blackwellised bridge weights."""
    rng = R(seed)
    dt = T / n_steps
    inc = (r - 0.5 * sigma**2) * dt + sigma * math.sqrt(dt) * rng.standard_normal((n_paths, n_steps))
    log_S = np.hstack([np.full((n_paths, 1), math.log(S0)), math.log(S0) + np.cumsum(inc, axis=1)])
    log_B = math.log(B)
    safe_grid = np.all(log_S > log_B, axis=1)
    dx0 = np.maximum(log_S[:, :-1] - log_B, 0.0)
    dx1 = np.maximum(log_S[:, 1:] - log_B, 0.0)
    p_cross = np.exp(-2.0 * dx0 * dx1 / (sigma**2 * dt))
    surv_weight = np.where(safe_grid, np.prod(1.0 - p_cross, axis=1), 0.0)
    payoff = math.exp(-r * T) * np.maximum(np.exp(log_S[:, -1]) - K, 0.0)
    rb_samples = payoff * surv_weight
    # Compare against Bernoulli bridge coin-flips and naive grid-only monitoring on the same paths
    coins = safe_grid & np.all(rng.random(p_cross.shape) >= p_cross, axis=1)
    coin_samples = payoff * coins
    grid_samples = payoff * safe_grid
    return {
        "rb_mean": float(rb_samples.mean()),
        "rb_se": float(rb_samples.std(ddof=1) / math.sqrt(n_paths)),
        "coin_se": float(coin_samples.std(ddof=1) / math.sqrt(n_paths)),
        "grid_mean": float(grid_samples.mean()),
    }


# 1. Verify erfcx first-passage parity and demonstrate the naive exp(800) overflow watch-out
t_test, a_hi, mu_hi, sig_hi = 1.0, 20.0, 20.0, 1.0  # 2 * mu * a / sigma^2 = 800 > 709.78
with np.errstate(over="ignore", invalid="ignore"):
    naive_term = np.exp(2.0 * mu_hi * a_hi / sig_hi**2) * float(sf.norm_cdf((-mu_hi * t_test - a_hi) / sig_hi))
p_scratch = first_passage_cdf_scratch(t_test, a_hi, mu_hi, sig_hi)
p_lib = bm.first_passage_cdf(t_test, a_hi, mu_hi, sig_hi)

assert math.isnan(naive_term), "Expected naive exp(800) * Phi(z2) to overflow to inf * 0 = nan"
assert abs(p_scratch - p_lib) < 1e-14
assert 0.505 < p_lib < 0.515

# 2. Verify exact OU theta -> 0 limit watch-out
rng_ou_a, rng_ou_b = R(21), R(21)
ou_zero = bm.ou_exact(1.5, 0.0, 0.0, 0.4, 1.0, 64, 5000, rng_ou_a)
ou_tiny = bm.ou_exact(1.5, 1e-15, 0.0, 0.4, 1.0, 64, 5000, rng_ou_b)
assert np.allclose(ou_zero, ou_tiny, atol=1e-13)
assert abs(float(bm.ou_moments(1.5, 0.0, 0.0, 0.4, 2.0)["var"]) - 0.4**2 * 2.0) < 1e-15

# 3. Verify Rao-Blackwellised down-and-out call parity for BOTH B < K and B > K
cases = [
    ("B < K (Merton)", 100.0, 100.0, 90.0),
    ("B > K (Reiner-Rubinstein)", 115.0, 100.0, 105.0),
]
rows_verify = []
for label, s0_v, k_v, b_v in cases:
    exact_v = bm.down_and_out_call(s0_v, k_v, b_v, 0.05, 0.20, 1.0)
    est = down_and_out_rb_scratch(s0_v, k_v, b_v, 0.05, 0.20, 1.0, n_steps=40, n_paths=120_000, seed=33)
    assert abs(est["rb_mean"] - exact_v) < 3.0 * est["rb_se"]
    assert est["grid_mean"] - exact_v > 5.0 * est["rb_se"], "Discrete grid monitoring must overprice knock-out calls"
    assert est["rb_se"] < est["coin_se"], "Rao-Blackwell weights must strictly reduce estimator standard error"
    rows_verify.append((label, exact_v, est["rb_mean"], est["rb_se"], est["coin_se"], est["grid_mean"]))

print(f"Overflow watch-out at 2*mu*a/sigma^2 = 800: naive = {naive_term}, erfcx scratch = {p_scratch:.6f}, library = {p_lib:.6f}")
table(rows_verify, ["Regime", "Exact price", "RB bridge MC", "RB SE", "Coin-flip SE", "Naive 40-step MC"])

# %% [markdown]
# ### Numerical Watch-Outs
#
# 1. **Intermediate exponential overflow in reflection formulas**: At $2 \mu a / \sigma^2 = 800$, `np.exp(800.0)` evaluates to `inf` while `norm_cdf(-40.0)` is approximately $1.4 \times 10^{-349}$ — zero in subnormal arithmetic if underflowed, or `inf * finite` if not — producing `nan` or `inf`. Always combine log-prefactors with the Gaussian exponent $-z^2 / 2$ via `sf.erfcx`.
# 2. **Removable singularity as $\theta \to 0$ in OU exact sampling**: Computing `(1 - np.exp(-2 * theta * dt)) / (2 * theta)` loses all significant digits as $\theta \Delta t \to 0$ and fails at $\theta = 0$. `bm.ou_exact` switches cleanly to the analytical Taylor series $\sigma^2 \Delta t (1 - \theta \Delta t)$ below $\lvert \theta \rvert = 10^{-12}$.
# 3. **Discrete barrier-monitoring bias**: Checking $S_{t_k} > B$ at $n = 40$ grid dates overestimates the survival probability by missing intra-step excursions, inflating the down-and-out price by more than $0.45$ currency units ( $> 20$ standard errors ). Rao–Blackwellised weights $\prod_k (1 - p_{\text{cross}, k})$ recover the exact continuous price for both $B \le K$ and $B > K$ while strictly reducing Monte Carlo variance relative to auxiliary Bernoulli coin flips.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# We now combine `engstoch.brownian` and `engstoch.datasets` in two multi-panel diagnostics:
#
# 1. Path construction, quadratic-versus-total variation scaling across dyadic refinements, bridge-corrected first-passage distributions, and barrier option pricing across $B < K$ and $B > K$.
# 2. Parameter estimation and regime-change diagnostics on the 1501-day equity record `prices.csv`.

# %%
# --- Figure 1: Brownian constructions, variation scaling, first passage, and barrier pricing ---
fig, axes = figure(2, 2, width=6.8, height=5.4)
cols4 = palette(4)

# (a) Levy midpoint refinement from 2^2 to 2^8 intervals on one path
ax = axes[0, 0]
coarse = bm.bridge_construction(1.0, 2, 1, R(2))
levels_to_plot = (2, 4, 8)
for lev in range(2, 9):
    if lev in levels_to_plot:
        c_idx = levels_to_plot.index(lev)
        t_lev = np.linspace(0.0, 1.0, coarse.shape[1])
        ax.plot(
            t_lev,
            coarse[0],
            color=[COLORS["sky"], COLORS["cobalt"], COLORS["carmine"]][c_idx],
            lw=1.1 + 0.35 * c_idx,
            label=rf"$n = {2**lev}$ steps",
        )
    if lev < 8:
        coarse = bm.refine(coarse, 1.0, R(10 + lev))
ax.set_xlabel("Time $t$ (s)")
ax.set_ylabel(r"Displacement $W_t$ ($\mathrm{s}^{1/2}$)")
ax.set_ylim(-1.05, 0.45)
ax.legend(loc="lower left")
panel_label(ax, "(a)")

# (b) Quadratic variation vs total variation along refining dyadic partitions of one path
ax = axes[0, 1]
W_fine = bm.paths(1.0, 2**17, 64, R(6))
ks = np.arange(4, 18)
ns = 2**ks
qv_mean = np.array([bm.quadratic_variation(W_fine[:, :: 2 ** (17 - int(k))]).mean() for k in ks])
tv_mean = np.array([bm.total_variation(W_fine[:, :: 2 ** (17 - int(k))]).mean() for k in ks])
ax.loglog(ns, tv_mean, "o-", color=COLORS["crimson"], ms=4, label=r"Total variation $\sum |\Delta W_k|$")
ax.loglog(ns, np.sqrt(2.0 * ns / np.pi), "--", color=COLORS["indigo"], lw=1.1, label=r"Theory $\sqrt{2 n / \pi}$")
ax.loglog(ns, qv_mean, "s-", color=COLORS["cobalt"], ms=4, label=r"Quadratic variation $\sum (\Delta W_k)^2$")
slope_triangle(ax, 200.0, 8.0, 0.5, width_decades=0.7, label="slope 1/2", above=False)
ax.set_xlabel("Partition intervals $n$ (dimensionless)")
ax.set_ylabel(r"Path variation on $[0, 1]$ (s or $\mathrm{s}^{1/2}$)")
ax.set_ylim(0.5, 1e3)
ax.legend(loc="upper left", fontsize=7.8)
panel_label(ax, "(b)", x=0.86, y=0.22)

# (c) First-passage time CDF to level a = 1: naive coarse grid vs bridge-corrected vs exact
ax = axes[1, 0]
tt = np.linspace(0.04, 4.0, 200)
for idx, mu_fp in enumerate((0.0, 0.6)):
    col = [COLORS["cobalt"], COLORS["carmine"]][idx]
    fp_raw = bm.first_passage_simulated(1.0, 4.0, 32, 25_000, R(80 + idx), drift=mu_fp, bridge_correction=False)
    fp_br = bm.first_passage_simulated(1.0, 4.0, 32, 25_000, R(80 + idx), drift=mu_fp, bridge_correction=True)
    t_marks = np.linspace(0.3, 3.8, 8)
    ax.plot(tt, bm.first_passage_cdf(tt, 1.0, drift=mu_fp), "-", color=col, lw=1.6, label=rf"Exact ($\mu = {mu_fp}$)")
    ax.plot(t_marks, [(fp_br <= x).mean() for x in t_marks], "o", color=col, ms=4.5, label=rf"Bridge MC ($\mu = {mu_fp}$)")
    ax.plot(
        t_marks,
        [(fp_raw <= x).mean() for x in t_marks],
        "x",
        color=col,
        ms=4.5,
        alpha=0.75,
        label=rf"32-step grid ($\mu = {mu_fp}$)" if idx == 1 else None,
    )
ax.set_xlabel("Time $t$ (s)")
ax.set_ylabel(r"Cumulative probability $\mathbb{P}(T_1 \leq t)$")
ax.set_ylim(0.0, 1.05)
ax.legend(loc="lower right", fontsize=7.5)
panel_label(ax, "(c)")

# (d) Down-and-out call across barriers B spanning B < K and B > K (S0 = 115, K = 100)
ax = axes[1, 1]
S0_d, K_d, r_d, sig_d, T_d = 115.0, 100.0, 0.05, 0.22, 1.0
B_dense = np.linspace(75.0, 112.0, 120)
B_mc = np.array([78.0, 86.0, 94.0, 100.0, 105.0, 110.0])
exact_curve = [bm.down_and_out_call(S0_d, K_d, float(b), r_d, sig_d, T_d) for b in B_dense]
rb_pts, grid_pts = [], []
for b_val in B_mc:
    res_b = down_and_out_rb_scratch(S0_d, K_d, float(b_val), r_d, sig_d, T_d, n_steps=32, n_paths=50_000, seed=44)
    rb_pts.append(res_b["rb_mean"])
    grid_pts.append(res_b["grid_mean"])
ax.plot(B_dense, exact_curve, "-", color=COLORS["indigo"], lw=1.7, label="Exact continuous formula")
ax.plot(B_mc, rb_pts, "o", color=COLORS["carmine"], ms=5, label="RB bridge MC (32 steps)")
ax.plot(B_mc, grid_pts, "^--", color=COLORS["cerulean"], ms=4.5, lw=1.1, label="Discrete grid MC (32 steps)")
ax.axvline(K_d, color="#666666", ls=":", lw=1.0, label="Strike $K = 100$")
ax.set_xlabel("Knock-out barrier $B$ (currency)")
ax.set_ylabel("Down-and-out call value (currency)")
ax.legend(loc="lower left", fontsize=7.6)
panel_label(ax, "(d)", x=0.86, y=0.95)

assert abs(qv_mean[-1] - 1.0) < 0.01
assert abs(tv_mean[-1] / math.sqrt(2.0 * 2**17 / math.pi) - 1.0) < 0.01

show_figure(fig, "ch15_constructions_and_passage")

# %%
# --- Figure 2: Geometric Brownian motion diagnostics and volatility regime shift in prices.csv ---
pr = pd.read_csv(datasets.path("prices.csv"), comment="#")
days = pr["day"].to_numpy(dtype=float)
closes = pr["close"].to_numpy(dtype=float)
lr = np.diff(np.log(closes))

# Rolling 63-trading-day (quarter-year) annualised volatility
win = 63
roll_vol = np.array([lr[i - win + 1 : i + 1].std(ddof=1) * math.sqrt(252.0) for i in range(win - 1, len(lr))])
roll_days = days[win:]

# Regime-split statistical tests using engstoch.rngtests.ks_test against N(0, 1)
reg_rows = []
for name, seg in (
    ("Days 0-999 (Regime 1)", lr[:1000]),
    ("Days 1000-1499 (Regime 2)", lr[1000:]),
    ("Pooled record (0-1499)", lr),
):
    vol_ann = float(seg.std(ddof=1) * math.sqrt(252.0))
    mu_ann = float(seg.mean() * 252.0 + 0.5 * vol_ann**2)
    z_seg = (seg - seg.mean()) / seg.std(ddof=1)
    ks_p = rt.ks_test(z_seg, sf.norm_cdf)["p_value"]
    kurt_excess = float(np.mean(z_seg**4) - 3.0)
    reg_rows.append((name, len(seg), vol_ann, mu_ann, ks_p, kurt_excess))

table(reg_rows, ["Segment", "Returns", "Ann. vol (yr^-1/2)", "Ann. drift (yr^-1)", "Normal KS p", "Excess kurtosis"])

assert 0.16 < reg_rows[0][2] < 0.20, "Regime 1 volatility should recover ~0.18"
assert 0.32 < reg_rows[1][2] < 0.38, "Regime 2 volatility should recover ~0.35"
assert reg_rows[0][4] > 0.10 and reg_rows[1][4] > 0.10, "Each regime separately is consistent with Gaussian log-returns"
assert reg_rows[2][5] > 0.80, "Pooling two volatility regimes induces substantial positive excess kurtosis"

fig, axes = figure(1, 2, width=6.8, height=3.0)

ax = axes[0]
ax.plot(days[:1001], closes[:1001], color=COLORS["cobalt"], lw=1.4, label=r"Regime 1 ($\sigma = 0.18$)")
ax.plot(days[1000:], closes[1000:], color=COLORS["carmine"], lw=1.4, label=r"Regime 2 ($\sigma = 0.35$)")
ax.axvline(1000.0, color="#555555", ls="--", lw=1.0, label="Shift at day 1000")
ax.set_xlabel("Trading day $k$ (days)")
ax.set_ylabel("Closing price $S_k$ (currency)")
ax.legend(loc="upper left", fontsize=8.0)
panel_label(ax, "(a)", x=0.58, y=0.95)

ax = axes[1]
ax.plot(roll_days, roll_vol, color=COLORS["indigo"], lw=1.4, label=r"63-day rolling $\hat{\sigma}$")
ax.hlines(0.18, 0.0, 1000.0, colors=COLORS["cobalt"], linestyles="--", lw=1.2, label=r"True $\sigma_1 = 0.18$")
ax.hlines(0.35, 1000.0, 1500.0, colors=COLORS["carmine"], linestyles="--", lw=1.2, label=r"True $\sigma_2 = 0.35$")
ax.axvline(1000.0, color="#555555", ls=":", lw=1.0)
ax.set_xlabel("Trading day $k$ (days)")
ax.set_ylabel(r"Annualised volatility $\hat{\sigma}$ ($\mathrm{yr}^{-1/2}$)")
ax.set_xlim(0.0, 1500.0)
ax.set_ylim(0.08, 0.48)
ax.legend(loc="upper left", fontsize=7.8)
panel_label(ax, "(b)", x=0.86, y=0.18)

show_figure(fig, "ch15_gbm_prices_regime")

# %% [markdown]
# ### How to Read the Figures
#
# - **Figure `ch15_constructions_and_passage` (Tier 1 — Independent Numerical Verification)**:
#   - Panel **(a)** overlays three nested dyadic resolutions ( $n = 4, 16, 256$ ) of a single Brownian realisation built via `bm.bridge_construction` and `bm.refine`; coarse vertices remain pinned while midpoint bridges fill fine-scale fluctuations.
#   - Panel **(b)** tracks ensemble means ( $64$ paths ) of total variation $\sum \lvert \Delta W_k \rvert$ and quadratic variation $\sum (\Delta W_k)^2$ from $n = 2^4$ to $2^{17}$. Total variation follows the exact $\sqrt{2 n / \pi}$ power law ( slope $1/2$ ), whereas quadratic variation remains locked at $T = 1.0\text{ s}$.
#   - Panel **(c)** compares empirical first-passage CDFs $\mathbb{P}(T_1 \le t)$ on a coarse 32-step grid against exact inverse-Gaussian curves (`bm.first_passage_cdf`) for $\mu = 0$ and $\mu = 0.6\text{ s}^{-1/2}$. Uncorrected grid monitoring (crosses) systematically underestimates crossing probabilities; bridge-corrected simulation (circles) lies directly on the analytical curve.
#   - Panel **(d)** sweeps the knock-out barrier $B$ across the strike $K = 100$ (vertical dotted line) for $S_0 = 115$. Discrete 32-step monitoring (dashed triangles) overprices the option everywhere, whereas Rao–Blackwellised bridge weights (circles) match `bm.down_and_out_call` smoothly across both the Merton ( $B \le K$ ) and Reiner–Rubinstein ( $B > K$ ) analytical regimes.
# - **Figure `ch15_gbm_prices_regime` (Tier 2 — Synthetic Recovery & Regime Diagnostics)**:
#   - Panel **(a)** plots the $1501$ closing prices of `prices.csv`, colouring the low-volatility first $1000$ trading days in cobalt and the high-volatility final $500$ days in carmine.
#   - Panel **(b)** plots the trailing 63-day annualised standard deviation of daily log-returns, which transitions sharply across trading day $1000$ from the generating level $\sigma_1 = 0.18\text{ yr}^{-1/2}$ to $\sigma_2 = 0.35\text{ yr}^{-1/2}$. Although each regime passes the Kolmogorov–Smirnov normality test ( $p > 0.10$ ), pooling both regimes produces an excess kurtosis above $1.0$ — illustrating how time-varying volatility manufactures heavy-tailed return histograms.

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
#
# - Standard Brownian motion has independent Gaussian increments $W_t - W_s \sim \mathcal{N}(0, t - s)$, covariance $\min(s, t)$, unbounded total variation $\mathcal{O}(n^{1/2})$, and deterministic quadratic variation $[W, W]_t = t$.
# - Lévy's midpoint construction refines coarse Brownian paths via conditional bridge draws $\mathcal{N}( (W_a + W_b) / 2, \Delta t / 4 )$ without altering previously simulated points.
# - Exact Ornstein–Uhlenbeck transition variances require Taylor stabilisation near $\theta = 0$, and reflection-principle CDFs require $\operatorname{erfcx}$ exponent merging whenever $2 \mu a / \sigma^2$ is large.
# - Conditioning on the discrete grid path replaces noisy barrier-crossing indicators by deterministic survival weights $\prod_k (1 - p_{\text{cross}, k})$, eliminating discrete-monitoring bias while lowering Monte Carlo variance.
#
# ### Self-Check Questions
#
# 1. **Why is volatility $\sigma$ estimated much more accurately than drift $\mu$ from high-frequency observations of $S_t$ over a fixed horizon $T$?**
#    *Answer:* Over $n$ intervals of length $\Delta t = T / n$, log-returns satisfy $r_k \sim \mathcal{N}( (\mu - \sigma^2 / 2)\Delta t, \sigma^2 \Delta t )$. The relative standard error of $\hat{\sigma}^2$ scales as $\sqrt{2 / n} \to 0$ as the sampling mesh refines, whereas the standard error of $\hat{\mu}$ equals $\sigma / \sqrt{T}$ and depends only on the total time span $T$, not on $n$.
# 2. **Why does the drift $\mu$ drop out of the Brownian-bridge crossing probability $p_{\text{cross}, k} = \exp( -2(x_k - b)(x_{k+1} - b) / (\sigma^2 \Delta t) )$?**
#    *Answer:* For $X_t = \mu t + \sigma W_t$, the joint Gaussian distribution of $(X_t)_{t \in [t_k, t_{k+1}]}$ conditioned on both endpoints $X_{t_k} = x_k$ and $X_{t_{k+1}} = x_{k+1}$ depends only on the linear interpolant between $x_k$ and $x_{k+1}$ and the bridge covariance $\sigma^2 (s - t_k)(t_{k+1} - t) / \Delta t$; Girsanov's Radon–Nikodym factor depends solely on $X_{t_{k+1}} - X_{t_k}$ and cancels upon conditioning.
# 3. **What happens to a continuously monitored down-and-out call formula when $B > K$, and why must the Merton ( $B \le K$ ) formula be modified?**
#    *Answer:* When $B \le K$, any path ending in the money ( $S_T > K$ ) automatically finishes above the barrier ( $S_T > B$ ), so the knock-in complement integrates over $[K, \infty)$. When $B > K$, surviving paths must finish above $B$ rather than $K$, truncating the terminal integration domain to $[B, \infty)$ as captured by the Reiner–Rubinstein formula in `bm.down_and_out_call`.

# %% [markdown]
# ## 6. Exercises
#
# 1. **Arcsine laws for the Brownian maximiser and positive occupation time**: Simulate $30{,}000$ paths of standard Brownian motion on $[0, 1]$ across grid resolutions $n \in \{100, 1000, 4000\}$. Compare both the empirical CDF of the maximiser $t^{\ast} = \arg\max_{t \in [0, 1]} W_t$ and the positive-occupation fraction $A^+ = \frac{1}{n} \sum_{k=1}^n \mathbf{1}_{\{W_{t_k} > 0\}}$ (`bm.arcsine_positive_time`) against Lévy's exact arcsine law $F(x) = \frac{2}{\pi} \arcsin(\sqrt{x})$ (`walks.arcsine_cdf`) at $x \in \{0.05, 0.25, 0.50, 0.95\}$, and quantify how grid coarseness biases $\mathbb{P}(t^{\ast} = 0)$.
# 2. **Continuously vs discretely monitored up-and-out call pricing**: Derive the exact closed-form continuous-monitoring price of an up-and-out European call ( $S_0 = 100$, $K = 100$, $B = 130$, $r = 0.05$, $\sigma = 0.20$, $T = 1.0$ ) via normal and `erfcx`-scaled barrier terms. Then compare (a) plain discrete Monte Carlo, (b) the Broadie–Glasserman–Kou continuity-corrected barrier shift $B \exp(-0.5826 \sigma \sqrt{\Delta t})$, and (c) Rao–Blackwellised Brownian-bridge survival weights across step counts $n \in \{16, 64, 252\}$.
# 3. **Lévy midpoint construction and Karhunen–Loève truncation residual**: Implement Lévy's vectorised midpoint Brownian-bridge construction from scratch for $2^{10} = 1024$ steps across $25{,}000$ paths and verify $\operatorname{Cov}(W_s, W_t) = \min(s, t)$ at $(s, t) \in \{(0.25, 0.50), (0.50, 0.75), (0.10, 0.90)\}$. Compare its average path variance residual against a truncated Karhunen–Loève expansion (`bm.karhunen_loeve`) of $m$ modes for $m \in \{8, 16, 32, 64\}$, verifying the exact integrated variance deficit $\frac{1}{T} \int_0^T (t - \operatorname{Var}(W_t^{(m)})) \mathrm{d}t = \frac{T}{\pi^2} \sum_{k=m+1}^{\infty} (k - 1/2)^{-2} \approx \frac{T}{\pi^2 m}$ via deterministic basis norms and Monte Carlo sampling.
#
# [Worked Solutions · 15](../solutions/15_solutions.ipynb)
