# %% [markdown]
# # 16 · Stochastic Differential Equations
#
# Adding state-dependent Brownian noise to an ordinary differential equation yields a stochastic differential equation (SDE), $dX_t = a(t, X_t) \mathrm{d}t + b(t, X_t) \mathrm{d}W_t$. Because Brownian trajectories have non-vanishing quadratic variation $[W, W]_t = t$, second-order Taylor terms proportional to $(\mathrm{d}W_t)^2 = \mathrm{d}t$ alter both the continuum chain rule (Itô's lemma and the Itô–Stratonovich drift shift) and the convergence orders of discrete time-stepping schemes.
#
# ## 1. Learning Objectives and Engineering Context
#
# After completing this chapter, you will be able to:
#
# - **Derive and implement** the Euler–Maruyama, Milstein, and stochastic Heun time-stepping schemes for scalar and vector SDEs.
# - **Measure** strong pathwise convergence (via exact least-common-multiple Brownian path coupling across arbitrary step counts) and weak distributional convergence (controlling Monte Carlo standard error well below discretisation bias).
# - **Convert** between Itô and Stratonovich interpretations using the $\frac{1}{2} b b'$ drift correction (`sde.ito_to_stratonovich_drift`) and enforce positivity in square-root diffusions via full-truncation Euler (`sde.cir_full_truncation`).
# - **Accelerate** expectation estimates from $\mathcal{O}(\varepsilon^{-3})$ to $\mathcal{O}(\varepsilon^{-2})$ total Euler steps using multilevel Monte Carlo (`sde.mlmc`) with coupled coarse-fine increments and pilot-sample reuse.
#
# ### Engineering Context and Notation
#
# SDEs govern thermal Langevin dynamics of colloidal particles, noisy phase-locked loops in communications, turbulent dispersion, stochastic volatility and short-rate models, and chemical Langevin approximations. Choosing the right solver depends on both physical noise origin (white-noise limit of smooth coloured fluctuations gives Stratonovich; non-anticipating martingale increments give Itô) and computational target (trajectory tracking requires strong accuracy; expected payoffs or failure rates require weak accuracy).
#
# | Symbol | Meaning | Domain / Units |
# | :--- | :--- | :--- |
# | $X_t$ | Continuous-time state vector solving the SDE on $[0, T]$ | $\mathbb{R}^d$ (state units) |
# | $a(t, x), b(t, x)$ | Drift vector and diffusion function (or $d \times m$ matrix) | $\text{state} \cdot \text{time}^{-1}$, $\text{state} \cdot \text{time}^{-1/2}$ |
# | $h = T / n$ | Uniform numerical step size for $n$ steps on $[0, T]$ | $(0, T]$ (time) |
# | $\gamma_s, \gamma_w$ | Strong pathwise order and weak distributional order | $(0, \infty)$ (dimensionless) |
# | $\kappa, \theta, \sigma$ | CIR mean-reversion speed, long-run mean, and volatility | $(0, \infty)$ |
# | $P_\ell$ | Discounted payoff approximated with $M^\ell$ Euler steps at level $\ell$ | $\mathbb{R}$ (payoff units) |
# | $V_\ell, C_\ell, N_\ell$ | Level variance $\operatorname{Var}(P_\ell - P_{\ell-1})$, step cost, and sample count | $[0, \infty)$ |

# %% [markdown]
# ## 2. Physical Principles and Probabilistic Formulation
#
# ### 2.1 Itô's Lemma, Strong vs Weak Order, and the Milstein Correction
#
# For a twice continuously differentiable scalar map $f(t, x)$ along an Itô process $dX_t = a(t, X_t) \mathrm{d}t + b(t, X_t) \mathrm{d}W_t$, retaining the quadratic-variation term $(\mathrm{d}X_t)^2 = b(t, X_t)^2 \mathrm{d}t$ produces **Itô's formula**:
#
# $$df(t, X_t) = \left( \frac{\partial f}{\partial t} + a \frac{\partial f}{\partial x} + \frac{1}{2} b^2 \frac{\partial^2 f}{\partial x^2} \right) \mathrm{d}t + b \frac{\partial f}{\partial x} \mathrm{d}W_t.$$
#
# For geometric Brownian motion $dX_t = \mu X_t \mathrm{d}t + \sigma X_t \mathrm{d}W_t$, setting $f(x) = \ln x$ yields $d(\ln X_t) = (\mu - \frac{1}{2}\sigma^2) \mathrm{d}t + \sigma \mathrm{d}W_t$, hence the exact pathwise benchmark $X_t = X_0 \exp( (\mu - \frac{1}{2}\sigma^2) t + \sigma W_t )$.
#
# Expanding $X_{t_{k+1}} - X_{t_k}$ by Itô–Taylor expansion over $\Delta t = h$ with $\Delta W_k = W_{t_{k+1}} - W_{t_k}$ gives:
#
# $$X_{k+1} = X_k + a(t_k, X_k) h + b(t_k, X_k) \Delta W_k + \frac{1}{2} b(t_k, X_k) b_x(t_k, X_k) \left( (\Delta W_k)^2 - h \right) + \mathcal{O}(h^{3/2}).$$
#
# - **Euler–Maruyama** drops the $\frac{1}{2} b b_x ((\Delta W_k)^2 - h)$ iterated-Itô-integral term. Because $\operatorname{Std}((\Delta W_k)^2 - h) = \sqrt{2} h$, accumulating $n = T / h$ independent mean-zero errors of root-mean-square size $\mathcal{O}(h)$ produces pathwise error $\mathcal{O}(n^{1/2} h) = \mathcal{O}(h^{1/2})$, so its **strong order** is $\gamma_s = 1/2$. Because $\mathbb{E}[(\Delta W_k)^2 - h] = 0$, the leading bias in smooth expectations $\mathbb{E}[f(X_n)]$ cancels to $\mathcal{O}(h)$, giving **weak order** $\gamma_w = 1$:
#
# $$e_{\text{strong}}(h) = \mathbb{E}\left[ \lVert X_n - X(T) \rVert \right] = \mathcal{O}(h^{\gamma_s}), \qquad e_{\text{weak}}(h) = \left\lvert \mathbb{E}[f(X_n)] - \mathbb{E}[f(X(T))] \right\rvert = \mathcal{O}(h^{\gamma_w}).$$
#
# - **Milstein's scheme** restores the $\frac{1}{2} b b_x ((\Delta W_k)^2 - h)$ term and achieves strong order $\gamma_s = 1$ whenever $a, b$ are sufficiently smooth.
#
# ### 2.2 Itô versus Stratonovich Calculus and Stochastic Heun
#
# Evaluating the stochastic integrand at the midpoint rather than the left endpoint defines the Stratonovich integral $b(t, X_t) \circ \mathrm{d}W_t = b(t, X_t) \mathrm{d}W_t + \frac{1}{2} b(t, X_t) b_x(t, X_t) \mathrm{d}t$. Consequently, the Itô SDE $dX_t = a(t, X_t) \mathrm{d}t + b(t, X_t) \mathrm{d}W_t$ has the **exact same solution** as the Stratonovich SDE with modified drift $\underline{a}(t, x) = a(t, x) - \frac{1}{2} b(t, x) b_x(t, x)$:
#
# $$dX_t = \left( a(t, X_t) - \frac{1}{2} b(t, X_t) b_x(t, X_t) \right) \mathrm{d}t + b(t, X_t) \circ \mathrm{d}W_t.$$
#
# The predictor-corrector **stochastic Heun** scheme applies trapezoidal averaging to both drift and diffusion, converging naturally to the Stratonovich solution (and, when fed $\underline{a}$, to the Itô solution without requiring explicit derivative evaluations in the corrector step).
#
# ### 2.3 Multilevel Monte Carlo Complexity
#
# Estimating $\mathbb{E}[P]$ to root-mean-square accuracy $\varepsilon$ with single-level Euler–Maruyama at weak bias $\mathcal{O}(h) \sim \varepsilon$ requires $n \sim \varepsilon^{-1}$ steps per path and $N \sim \varepsilon^{-2}$ paths, costing $\mathcal{O}(\varepsilon^{-3})$ Euler updates. Giles (2008) telescopes the expectation across geometric grids $h_\ell = T / M^\ell$ ( $\ell = 0, \dots, L$ ):
#
# $$\mathbb{E}[P_L] = \mathbb{E}[P_0] + \sum_{\ell=1}^{L} \mathbb{E}[P_\ell - P_{\ell - 1}].$$
#
# Coupling level $\ell$ ( $M^\ell$ fine steps ) and level $\ell - 1$ ( $M^{\ell - 1}$ coarse steps ) by summing blocks of $M$ fine Brownian increments causes $V_\ell = \operatorname{Var}(P_\ell - P_{\ell - 1})$ to decay as $\mathcal{O}(h_\ell)$ for Lipschitz payoffs under Euler–Maruyama. Allocating $N_\ell = \lceil 2 \varepsilon^{-2} \sqrt{V_\ell / C_\ell} \sum_{k=0}^L \sqrt{V_k C_k} \rceil$ samples per level concentrates sampling on cheap coarse grids and reduces total computational complexity to $\mathcal{O}(\varepsilon^{-2} (\ln \varepsilon)^2)$ ( or $\mathcal{O}(\varepsilon^{-2})$ when variance decay exceeds step-cost growth ).

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# Measuring strong convergence across arbitrary step counts $n_1, n_2, \dots, n_K$ — including non-divisible lists such as `[6, 10, 15, 30, 60, 120]` — requires every discretisation to integrate **the exact same underlying Brownian trajectories**. We implement least-common-multiple (LCM) fine-grid coupling from scratch in pure NumPy for both Euler–Maruyama and Milstein, verify exact numerical parity with `sde.strong_order`, and expose the flat $\mathcal{O}(1)$ failure mode produced when a programmer draws independent random numbers per grid.

# %%
from engstoch import brownian as bm
from engstoch import sde


def strong_order_lcm_scratch(
    mu: float, sigma: float, x0: float, T: float, steps_list: list[int], n_paths: int, scheme: str, seed: int
) -> dict:
    """Measure strong convergence on arbitrary step counts via exact LCM Brownian coupling."""
    steps = sorted(int(s) for s in steps_list)
    n_lcm = math.lcm(*steps)
    dt_fine = T / n_lcm
    rng = R(seed)
    dW_fine = math.sqrt(dt_fine) * rng.standard_normal((n_paths, n_lcm))
    W_T = dW_fine.sum(axis=1)
    X_true = x0 * np.exp((mu - 0.5 * sigma**2) * T + sigma * W_T)
    errors = []
    for n in steps:
        h = T / n
        dW_coarse = dW_fine.reshape(n_paths, n, n_lcm // n).sum(axis=2)
        x = np.full(n_paths, float(x0))
        for k in range(n):
            dw = dW_coarse[:, k]
            if scheme == "milstein":
                x = x + mu * x * h + sigma * x * dw + 0.5 * sigma**2 * x * (dw * dw - h)
            else:
                x = x + mu * x * h + sigma * x * dw
        errors.append(float(np.mean(np.abs(x - X_true))))
    h_arr = T / np.asarray(steps, float)
    slope = float(np.polyfit(np.log(h_arr), np.log(errors), 1)[0])
    return {"h": h_arr, "error": np.array(errors), "order": slope}


mu_0, sig_0, x0_0, T_0 = 0.2, 0.45, 1.0, 1.0
non_dyadic_steps = [6, 10, 15, 30, 60, 120]  # non-nested counts with lcm = 120

drift_fn = lambda t, x: mu_0 * x
diff_fn = lambda t, x: sig_0 * x
diff_dx_fn = lambda t, x: np.full_like(x, sig_0, dtype=float)
exact_fn = lambda t, w: x0_0 * np.exp((mu_0 - 0.5 * sig_0**2) * t + sig_0 * w)

em_scratch = strong_order_lcm_scratch(mu_0, sig_0, x0_0, T_0, non_dyadic_steps, 4000, "euler", seed=16)
mil_scratch = strong_order_lcm_scratch(mu_0, sig_0, x0_0, T_0, non_dyadic_steps, 4000, "milstein", seed=16)

em_lib = sde.strong_order(drift_fn, diff_fn, exact_fn, x0_0, T_0, non_dyadic_steps, 4000, R(16), scheme="euler")
mil_lib = sde.strong_order(
    drift_fn, diff_fn, exact_fn, x0_0, T_0, non_dyadic_steps, 4000, R(16), scheme="milstein", diffusion_dx=diff_dx_fn
)

assert np.allclose(em_scratch["error"], em_lib["error"], rtol=1e-13, atol=1e-14)
assert np.allclose(mil_scratch["error"], mil_lib["error"], rtol=1e-13, atol=1e-14)
assert 0.45 < em_lib["order"] < 0.56
assert 0.95 < mil_lib["order"] < 1.06

# Watch-out 1: Uncoupled Brownian streams between the discrete solver and exact benchmark
rng_bad = R(99)
uncoupled_errs = []
for n in non_dyadic_steps:
    X_num = sde.milstein(drift_fn, diff_fn, diff_dx_fn, x0_0, T_0, n, 4000, rng_bad)["X"][:, -1]
    W_indep = math.sqrt(T_0) * rng_bad.standard_normal(4000)
    X_ref_indep = exact_fn(T_0, W_indep)
    uncoupled_errs.append(float(np.mean(np.abs(X_num - X_ref_indep))))
uncoupled_slope = float(np.polyfit(np.log(T_0 / np.asarray(non_dyadic_steps, float)), np.log(uncoupled_errs), 1)[0])
assert abs(uncoupled_slope) < 0.08, "Uncoupled paths yield O(1) difference with ~0 convergence slope"

# Watch-out 2: Passing an Ito drift directly into Stratonovich Heun without ito_to_stratonovich_drift
heun_raw = sde.heun_stratonovich(drift_fn, diff_fn, x0_0, T_0, 400, 4000, R(42))
WT_42 = heun_raw["dW"].sum(axis=1)[:, 0]
strat_drift = sde.ito_to_stratonovich_drift(drift_fn, diff_fn, diff_dx_fn)
heun_conv = sde.heun_stratonovich(strat_drift, diff_fn, x0_0, T_0, 400, 4000, R(42), dW=heun_raw["dW"])

err_heun_wrong_ito = float(np.mean(np.abs(heun_raw["X"][:, -1] - exact_fn(T_0, WT_42))))
err_heun_right_ito = float(np.mean(np.abs(heun_conv["X"][:, -1] - exact_fn(T_0, WT_42))))
assert err_heun_wrong_ito > 0.10, "Unconverted Heun converges to Stratonovich, leaving an O(1) bias vs Ito"
assert err_heun_right_ito < 1.5e-3, "Drift-converted Heun converges to the Ito solution at strong order 1"

rows_lcm = [
    (n, T_0 / n, em_lib["error"][i], mil_lib["error"][i], uncoupled_errs[i]) for i, n in enumerate(non_dyadic_steps)
]
table(rows_lcm, ["Steps n", "Step h", "Euler strong err", "Milstein strong err", "Uncoupled watch-out"])
print(
    f"Fitted strong orders: Euler = {em_lib['order']:.3f}, Milstein = {mil_lib['order']:.3f}, "
    f"Uncoupled = {uncoupled_slope:.3f}"
)
print(
    f"Heun vs Ito exact at n = 400: raw drift error = {err_heun_wrong_ito:.4f}, "
    f"ito_to_stratonovich_drift error = {err_heun_right_ito:.5f}"
)

# %% [markdown]
# ### Numerical Watch-Outs
#
# 1. **Uncoupled Brownian paths destroy strong-order measurements**: Comparing $X_n(\omega_1)$ against $X(T, \omega_2)$ on independent random streams measures $\mathbb{E}\lvert X(T, \omega_1) - X(T, \omega_2) \rvert \approx 0.59$ at every $h$, producing a flat slope of $\approx 0.00$. Always couple all step counts to a single fine Brownian path on $\operatorname{lcm}(n_1, \dots, n_K)$ subintervals.
# 2. **Calculus mismatch in predictor-corrector schemes**: Feeding an Itô drift $a(t, x) = \mu x$ directly into `sde.heun_stratonovich` converges to $X_0 \exp(\mu t + \sigma W_t)$ rather than the Itô solution $X_0 \exp((\mu - \sigma^2 / 2) t + \sigma W_t)$, leaving an $\mathcal{O}(1)$ discrepancy of $0.13$ that never shrinks as $h \to 0$. Applying `sde.ito_to_stratonovich_drift` subtracts $\frac{1}{2} \sigma^2 x$ and restores strong order $1$ convergence to the Itô trajectory.
# 3. **Monte Carlo noise floor in weak-order studies**: Because weak error $\lvert \mathbb{E}[f(X_n)] - \mathbb{E}[f(X(T))] \rvert = c h + \mathcal{O}(h^2)$ is estimated from finite ensembles of size $N_{\text{MC}}$, the standard error $\operatorname{Std}(f(X_T)) / \sqrt{N_{\text{MC}}}$ must stay far below $c h$ at the smallest step size tested; otherwise sampling noise dominates the finest points, flattening the fitted slope and producing negative lower error bars on logarithmic axes.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# We now execute two full library workflows:
#
# 1. Pathwise coupling, strong-order vs weak-order verification (with $N_{\text{MC}} = 400{,}000$ paths and strictly positive clamped confidence bars on log-log axes), and Itô–Stratonovich solver comparisons.
# 2. Positivity-preserving Cox–Ingersoll–Ross integration versus Gaussian Vasicek rates, alongside multilevel Monte Carlo (`sde.mlmc`) cost scaling with pilot-sample reuse.

# %%
# --- Figure 1: Pathwise coupling, strong order, weak order, and Ito vs Stratonovich ---
fig, axes = figure(2, 2, width=6.8, height=5.4)

# (a) One Brownian path integrated at coarse n = 16 by Euler and Milstein vs fine exact GBM
ax = axes[0, 0]
fine_1 = sde.euler_maruyama(drift_fn, diff_fn, x0_0, T_0, 1024, 1, R(7))
t_fine = fine_1["t"]
W_fine_path = np.r_[0.0, np.cumsum(fine_1["dW"][0, :, 0])]
X_exact_path = exact_fn(t_fine, W_fine_path)
dW_16 = fine_1["dW"].reshape(1, 16, 64, 1).sum(axis=2)
em_16 = sde.euler_maruyama(drift_fn, diff_fn, x0_0, T_0, 16, 1, R(0), dW=dW_16)
mil_16 = sde.milstein(drift_fn, diff_fn, diff_dx_fn, x0_0, T_0, 16, 1, R(0), dW=dW_16)

ax.plot(t_fine, X_exact_path, "-", color=COLORS["indigo"], lw=1.5, label="Exact Itô path")
ax.plot(em_16["t"], em_16["X"][0], "o--", color=COLORS["cerulean"], ms=4, lw=1.2, label="Euler ($n = 16$)")
ax.plot(mil_16["t"], mil_16["X"][0], "s-", color=COLORS["carmine"], ms=3.8, lw=1.2, label="Milstein ($n = 16$)")
ax.set_xlabel("Time $t$ (yr)")
ax.set_ylabel("State $X_t$ (dimensionless)")
ax.legend(loc="upper left", fontsize=7.8)
panel_label(ax, "(a)", x=0.86, y=0.95)

# (b) Strong convergence on LCM-coupled non-divisible step counts vs uncoupled watch-out
ax = axes[0, 1]
steps_strong = [6, 10, 15, 30, 60, 120, 240]
se_res = sde.strong_order(drift_fn, diff_fn, exact_fn, x0_0, T_0, steps_strong, 4000, R(12), scheme="euler")
sm_res = sde.strong_order(
    drift_fn, diff_fn, exact_fn, x0_0, T_0, steps_strong, 4000, R(12), scheme="milstein", diffusion_dx=diff_dx_fn
)
ax.loglog(
    se_res["h"],
    se_res["error"],
    "o-",
    color=COLORS["cobalt"],
    ms=4.5,
    label=f"Euler (slope {se_res['order']:.2f})",
)
ax.loglog(
    sm_res["h"],
    sm_res["error"],
    "s-",
    color=COLORS["carmine"],
    ms=4.5,
    label=f"Milstein (slope {sm_res['order']:.2f})",
)
slope_triangle(ax, 0.012, 0.018, 0.5, width_decades=0.5, label="slope 1/2", above=True)
slope_triangle(ax, 0.012, 0.0012, 1.0, width_decades=0.5, label="slope 1", above=False)
ax.set_xlabel("Step size $h = T / n$ (yr)")
ax.set_ylabel(r"Strong error $\mathbb{E}|X_n - X(T)|$")
ax.legend(loc="lower right", fontsize=7.8)
panel_label(ax, "(b)")

# (c) Weak convergence of Euler-Maruyama with sigma_MC << bias and clamped log error bars
ax = axes[1, 0]
mu_w, sig_w = 0.65, 0.25
wo_res = sde.weak_order(
    lambda t, x: mu_w * x,
    lambda t, x: sig_w * x,
    1.0,
    1.0,
    [4, 8, 16, 32],
    400_000,
    R(25),
    lambda x: x,
    math.exp(mu_w * 1.0),
)
# Ensure sigma_MC << bias and clamp lower bound strictly above zero for log axes
assert np.all(wo_res["error"] > 12.0 * wo_res["std_error"]), "Weak bias must dominate MC standard error at all steps"
assert 0.90 < wo_res["order"] < 1.08, f"Expected weak order ~1.0, got {wo_res['order']:.3f}"

lower_floor = np.maximum(wo_res["error"] - 2.0 * wo_res["std_error"], 0.1 * wo_res["error"])
yerr_asym = np.vstack([wo_res["error"] - lower_floor, 2.0 * wo_res["std_error"]])
ax.errorbar(
    wo_res["h"],
    wo_res["error"],
    yerr=yerr_asym,
    fmt="o-",
    color=COLORS["indigo"],
    ms=4.5,
    capsize=2.5,
    label=rf"Euler weak $|\mathbb{{E}}[X_n] - e^{{\mu T}}|$ (slope {wo_res['order']:.2f})",
)
slope_triangle(ax, 0.05, 0.015, 1.0, width_decades=0.42, label="slope 1", above=False)
ax.set_xscale("log")
ax.set_yscale("log")
ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.set_xticks([0.03125, 0.0625, 0.125, 0.25])
ax.set_xticklabels(["1/32", "1/16", "1/8", "1/4"])
ax.set_xlabel("Step size $h = T / n$ (yr)")
ax.set_ylabel(r"Weak error $|\mathbb{E}[X_n] - \mathbb{E}[X(T)]|$")
ax.legend(loc="upper left", fontsize=7.6)
panel_label(ax, "(c)", x=0.86, y=0.22)

# (d) Ito vs Stratonovich pathwise error across step counts for dX = sigma X dW
ax = axes[1, 1]
sig_iso = 0.45
steps_iso = [16, 32, 64, 128, 256]
n_max_iso = steps_iso[-1]
dW_iso = math.sqrt(1.0 / n_max_iso) * R(31).standard_normal((3000, n_max_iso, 1))
WT_iso = dW_iso.sum(axis=1)[:, 0]
X_ito_true = np.exp(-0.5 * sig_iso**2 * 1.0 + sig_iso * WT_iso)
X_strat_true = np.exp(sig_iso * WT_iso)
zero_drift = lambda t, x: 0.0 * x
iso_diff = lambda t, x: sig_iso * x
iso_diff_dx = lambda t, x: np.full_like(x, sig_iso, dtype=float)
conv_drift = sde.ito_to_stratonovich_drift(zero_drift, iso_diff, iso_diff_dx)

err_heun_ito, err_heun_strat, err_heun_conv = [], [], []
for n_i in steps_iso:
    dwc = dW_iso.reshape(3000, n_i, n_max_iso // n_i, 1).sum(axis=2)
    xh_raw = sde.heun_stratonovich(zero_drift, iso_diff, 1.0, 1.0, n_i, 3000, R(0), dW=dwc)["X"][:, -1]
    xh_conv = sde.heun_stratonovich(conv_drift, iso_diff, 1.0, 1.0, n_i, 3000, R(0), dW=dwc)["X"][:, -1]
    err_heun_ito.append(float(np.mean(np.abs(xh_raw - X_ito_true))))
    err_heun_strat.append(float(np.mean(np.abs(xh_raw - X_strat_true))))
    err_heun_conv.append(float(np.mean(np.abs(xh_conv - X_ito_true))))

h_iso = 1.0 / np.asarray(steps_iso, float)
ax.loglog(h_iso, err_heun_ito, "^--", color=COLORS["coral"], ms=4.5, label="Raw Heun vs Itô")
ax.loglog(h_iso, err_heun_strat, "o-", color=COLORS["cobalt"], ms=4.5, label="Raw Heun vs Stratonovich")
ax.loglog(h_iso, err_heun_conv, "s-", color=COLORS["carmine"], ms=4.5, label="Converted Heun vs Itô")
slope_triangle(ax, 0.008, 0.0005, 1.0, width_decades=0.45, label="slope 1", above=False)
ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.set_xticks([0.004, 0.01, 0.025, 0.06])
ax.set_xticklabels(["0.004", "0.01", "0.025", "0.06"])
ax.set_xlabel("Step size $h = T / n$ (yr)")
ax.set_ylabel("Mean pathwise error at $T = 1$")
ax.legend(loc="center right", fontsize=7.5)
panel_label(ax, "(d)", x=0.04, y=0.83)

show_figure(fig, "ch16_convergence_and_calculus")

# %%
# --- Figure 2: Mean-reverting rate positivity (OU vs CIR) and MLMC computational savings ---
t_rates = np.linspace(0.0, 5.0, 501)
ou_paths = bm.ou_exact(0.06, 1.8, 0.03, 0.025, 5.0, 500, 4000, R(51))
cir_paths = sde.cir_full_truncation(0.06, 1.8, 0.03, 0.14, 5.0, 500, 4000, R(52))

frac_ou_neg = float(np.mean(np.any(ou_paths < 0.0, axis=1)))
assert frac_ou_neg > 0.15, "Gaussian Vasicek/OU paths exhibit substantial negative-rate excursions"
assert float(np.min(cir_paths)) >= 0.0, "Full-truncation CIR paths remain strictly non-negative"
assert abs(float(cir_paths[:, -1].mean()) - float(sde.cir_mean(0.06, 1.8, 0.03, 5.0))) < 0.001

payoff_call = lambda S: np.maximum(S - 100.0, 0.0)
bs_ref = bm.black_scholes_call(100.0, 100.0, 0.05, 0.20, 1.0)
eps_grid = (0.10, 0.05, 0.025, 0.0125)
mlmc_rows = []
for eps_v in eps_grid:
    # Scale finest level L ~ ceil(log2(1 / eps)) so weak Euler bias O(2^-L) matches target RMS accuracy eps
    L_use = max(4, int(math.ceil(math.log2(1.0 / eps_v))))
    ml = sde.mlmc(payoff_call, 100.0, 0.05, 0.20, 1.0, eps_v, R(int(1000 * eps_v)), L=L_use, n_pilot=1000)
    # Single-level fine-grid MC steps to reach the same variance target eps^2 / 2 at step count 2^L_use
    var_payoff = ml["variances"][0]
    n_mc_fine = math.ceil(2.0 * var_payoff / (eps_v**2))
    std_euler_steps = float(n_mc_fine * (2**L_use))
    saving_ratio = std_euler_steps / ml["euler_steps"]
    assert abs(ml["estimate"] - bs_ref) < 3.5 * eps_v
    assert np.all(ml["samples"] >= 1000), "Pilot draws must be reused in every level estimator"
    mlmc_rows.append((eps_v, L_use, ml["estimate"], ml["std_error"], ml["euler_steps"], std_euler_steps, saving_ratio))

table(
    mlmc_rows,
    ["Target eps", "Finest L", "MLMC price", "MLMC SE", "MLMC Euler steps", "Fine MC Euler steps", "Step speedup"],
)
assert mlmc_rows[-1][6] > 18.0, "At eps = 0.0125, MLMC should save well over an order of magnitude in Euler steps"

fig, axes = figure(1, 2, width=6.8, height=3.0)

ax = axes[0]
for i in range(3):
    ax.plot(
        t_rates,
        100.0 * ou_paths[i],
        "--",
        color=COLORS["cerulean"],
        lw=1.0,
        alpha=0.85,
        label="Vasicek (OU) paths" if i == 0 else None,
    )
    ax.plot(
        t_rates,
        100.0 * cir_paths[i],
        "-",
        color=COLORS["cobalt"],
        lw=1.1,
        label="CIR full-truncation paths" if i == 0 else None,
    )
ax.plot(t_rates, 100.0 * sde.cir_mean(0.06, 1.8, 0.03, t_rates), "-", color=COLORS["carmine"], lw=1.8, label=r"Exact mean $\mathbb{E}[X_t]$")
ax.axhline(0.0, color="#555555", ls=":", lw=0.9)
ax.set_xlabel("Time $t$ (yr)")
ax.set_ylabel("Short rate $X_t$ (% per yr)")
ax.set_ylim(-0.6, 8.2)
ax.legend(loc="upper right", fontsize=7.6)
panel_label(ax, "(a)")

ax = axes[1]
eps_arr = np.array([r[0] for r in mlmc_rows], dtype=float)
ml_steps = np.array([r[4] for r in mlmc_rows], dtype=float)
mc_steps = np.array([r[5] for r in mlmc_rows], dtype=float)
ax.loglog(eps_arr, mc_steps, "s--", color=COLORS["cerulean"], ms=5, label=r"Single-level MC ($\mathcal{O}(\varepsilon^{-3})$)")
ax.loglog(eps_arr, ml_steps, "o-", color=COLORS["carmine"], ms=5, label=r"MLMC Euler steps ($\mathcal{O}(\varepsilon^{-2})$)")
slope_triangle(ax, 0.024, 9.0e7, -3.0, width_decades=0.30, label="slope -3", above=True)
slope_triangle(ax, 0.024, 2.2e6, -2.0, width_decades=0.30, label="slope -2", above=False)
ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.set_xticks([0.0125, 0.025, 0.05, 0.10])
ax.set_xticklabels(["0.0125", "0.025", "0.05", "0.10"])
ax.set_ylim(2e4, 1.2e9)
ax.set_xlabel(r"Target RMS accuracy $\varepsilon$ (currency)")
ax.set_ylabel("Total Euler updates executed")
ax.legend(loc="lower left", fontsize=7.4)
panel_label(ax, "(b)", x=0.88, y=0.95)

show_figure(fig, "ch16_cir_and_mlmc")

# %% [markdown]
# ### How to Read the Figures
#
# - **Figure `ch16_convergence_and_calculus` (Tier 1 — Independent Numerical Verification)**:
#   - Panel **(a)** drives exact Itô GBM, 16-step Euler–Maruyama, and 16-step Milstein with the **identical** Brownian realisation. Milstein tracks the exact peaks closely because its quadratic increment correction $\frac{1}{2} \sigma^2 X_k ((\Delta W_k)^2 - h)$ captures local curvature.
#   - Panel **(b)** measures strong convergence $\mathbb{E}\lvert X_n - X(T) \rvert$ across non-nested step counts `[6, 10, 15, 30, 60, 120, 240]` coupled through their least-common-multiple fine grid ( $\operatorname{lcm} = 240$ ), recovering theoretical slopes $1/2$ (Euler) and $1$ (Milstein).
#   - Panel **(c)** isolates weak bias $\lvert \mathbb{E}[X_n] - e^{\mu T} \rvert$ on $400{,}000$ trajectories at $n \in \{4, 8, 16, 32\}$, keeping bias $> 12 \times \text{SE}$ at every point so error bars remain tight and positive on logarithmic axes with fitted weak slope $\approx 0.96$ – $1.00$.
#   - Panel **(d)** integrates $dX = 0.45 X \mathrm{d}W$ with `sde.heun_stratonovich`. Raw Heun converges at slope $1$ to the Stratonovich exponential $\exp(0.45 W_1)$ and stalls at $\mathcal{O}(1)$ error against the Itô solution; transforming the drift via `sde.ito_to_stratonovich_drift` restores slope $1$ convergence to the Itô solution.
# - **Figure `ch16_cir_and_mlmc` (Tier 1 — Solver Admissibility & Complexity Scaling)**:
#   - Panel **(a)** contrasts Gaussian Vasicek trajectories ( dashed cerulean, crossing below $0\%$ on more than $15\%$ of paths ) against full-truncation Cox–Ingersoll–Ross trajectories (solid cobalt, remaining non-negative and tracking `sde.cir_mean`).
#   - Panel **(b)** plots total executed Euler steps (`ml["euler_steps"]`, counting both fine and coarse legs of every coupled level and reusing the $1000$ pilot samples) against single-level fine-grid Monte Carlo across $\varepsilon \in [0.0125, 0.10]$, confirming the reduction from $\mathcal{O}(\varepsilon^{-3})$ to $\mathcal{O}(\varepsilon^{-2})$ scaling ( a speedup exceeding $20\times$ at $\varepsilon = 0.0125$ ).

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
#
# - Euler–Maruyama attains strong pathwise order $1/2$ and weak distributional order $1$; adding Milstein's $\frac{1}{2} b b_x ((\Delta W_k)^2 - h)$ correction raises strong order to $1$.
# - Measuring strong order across arbitrary step counts requires coarsening a single Brownian trajectory defined on the least-common-multiple grid; measuring weak order requires $\sigma_{\text{MC}} \ll \text{bias}$.
# - Predictor-corrector trapezoidal noise integration (`sde.heun_stratonovich`) converges to the Stratonovich solution unless the drift is shifted by $-\frac{1}{2} b b_x$ (`sde.ito_to_stratonovich_drift`).
# - Multilevel Monte Carlo couples coarse and fine Euler paths so level-difference variances decay as $\mathcal{O}(h_\ell)$, cutting total Euler steps from $\mathcal{O}(\varepsilon^{-3})$ to $\mathcal{O}(\varepsilon^{-2} (\ln \varepsilon)^2)$ or $\mathcal{O}(\varepsilon^{-2})$.
#
# ### Self-Check Questions
#
# 1. **When does Euler–Maruyama automatically achieve strong order $1$ without needing the Milstein term?**
#    *Answer:* Whenever the noise is **additive**, meaning $b(t, x) = b(t)$ does not depend on the state $x$. Then $b_x(t, x) \equiv 0$, so the Milstein correction vanishes identically and Euler–Maruyama coincides with Milstein.
# 2. **Why does `sde.mlmc` report both `cost` ( $\sum_\ell N_\ell M^\ell$ ) and `euler_steps` ( $N_0 + \sum_{\ell=1}^L (1 + 1/M) N_\ell M^\ell$ )?**
#    *Answer:* Each coupled sample at level $\ell \ge 1$ integrates both a fine path of $M^\ell$ steps and a coarse path of $M^{\ell - 1}$ steps, performing $(1 + 1/M) M^\ell$ actual Euler updates; `euler_steps` counts this exact work (with pilot samples reused rather than discarded) for honest comparison against single-level Monte Carlo.
# 3. **Why does naive Euler fail on the Cox–Ingersoll–Ross SDE $dX_t = \kappa(\theta - X_t)\mathrm{d}t + \sigma \sqrt{X_t} \mathrm{d}W_t$ even when the Feller condition $2 \kappa \theta \ge \sigma^2$ holds?**
#    *Answer:* The Feller condition guarantees $X_t > 0$ almost surely for the *continuous* SDE, but a discrete Gaussian increment $\Delta W_k \sim \mathcal{N}(0, h)$ has unbounded negative support and can step $X_{k+1} < 0$ at any finite $h > 0$, causing $\sqrt{X_{k+1}}$ to fail on the next step unless truncated as in `sde.cir_full_truncation`.

# %% [markdown]
# ## 6. Exercises
#
# 1. **Invariant-measure bias of Euler–Maruyama on the Langevin equation**: For the overdamped Langevin SDE $dX_t = -X_t \mathrm{d}t + \sqrt{2} \mathrm{d}W_t$ ( whose exact stationary law is $\mathcal{N}(0, 1)$ ), derive the exact stationary variance $\operatorname{Var}_{\infty}(X_k) = \frac{1}{1 - h / 2}$ of Euler–Maruyama for $0 < h < 2$ and determine the stability limit at $h = 2$. Verify this formula numerically across $h \in \{0.50, 0.25, 0.10, 0.05\}$ and show that the invariant-measure variance error scales linearly as $\mathcal{O}(h)$.
# 2. **Positivity and bias in Feller-violating Cox–Ingersoll–Ross simulation**: Consider a high-volatility CIR process violating the Feller condition: $X_0 = 0.04$, $\kappa = 0.5$, $\theta = 0.04$, $\sigma = 0.40$ ( $2 \kappa \theta = 0.04 < \sigma^2 = 0.16$ ), on $T = 1.0$. Compare absorption/partial-truncation Euler ( replacing $X_k$ by $X_k^+$ only inside $\sqrt{X_k^+}$ ) against Lord–Koekkoek–van Dijk full-truncation Euler (`sde.cir_full_truncation`) across $h \in \{0.20, 0.10, 0.02, 0.005\}$, reporting $\mathbb{P}(X_n < 0)$ and the terminal mean bias against `sde.cir_mean`.
# 3. **Coupled MLMC level differences and variance-halving verification**: Write a pure-NumPy coupled MLMC level estimator $Y_\ell = P_\ell - P_{\ell - 1}$ ( $M = 2$ ) from scratch for an at-the-money European call ( $S_0 = K = 100$, $r = 0.05$, $\sigma = 0.20$, $T = 1.0$ ). Verify statistical parity against `sde.mlmc_level`, demonstrate across levels $\ell = 1, \dots, 7$ that $\operatorname{Var}(P_\ell - P_{\ell - 1})$ halves at every refinement level ( $\mathcal{O}(2^{-\ell})$ ), and verify the exact `euler_steps` accounting identity of `sde.mlmc`.
#
# [Worked Solutions · 16](../solutions/16_solutions.ipynb)
