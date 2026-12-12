# %% [markdown]
# # Solutions · 16 — Stochastic Differential Equations
#
# Worked solutions to the exercises in [Chapter 16](../notebooks/16_stochastic_differential_equations.ipynb). Each solution combines analytical derivations with deterministic simulation benchmarks and quantitative assertions.

# %% [markdown]
# ## Exercise 1
#
# **Problem restatement**: For the overdamped Langevin SDE $dX_t = -X_t \mathrm{d}t + \sqrt{2} \mathrm{d}W_t$ ( whose exact stationary law is $\mathcal{N}(0, 1)$ ), derive the exact stationary variance $\operatorname{Var}_{\infty}(X_k) = \frac{1}{1 - h / 2}$ of Euler–Maruyama for $0 < h < 2$ and determine the stability limit at $h = 2$. Verify this formula numerically across $h \in \{0.50, 0.25, 0.10, 0.05\}$ and show that the invariant-measure variance error scales linearly as $\mathcal{O}(h)$.
#
# ### Derivation
#
# Applying Euler–Maruyama with step $h$ to $dX_t = -X_t \mathrm{d}t + \sqrt{2} \mathrm{d}W_t$ yields the linear $\text{AR}(1)$ recursion $X_{k+1} = (1 - h) X_k + \sqrt{2 h} Z_k$ with independent $Z_k \sim \mathcal{N}(0, 1)$. Mean-square stability requires $\lvert 1 - h \rvert < 1$, or $0 < h < 2$ (at $h \ge 2$ the variance diverges). Under $0 < h < 2$, taking variances in stationarity gives $v_h = (1 - h)^2 v_h + 2 h$, so:
#
# $$v_h = \frac{2 h}{1 - (1 - h)^2} = \frac{2 h}{2 h - h^2} = \frac{1}{1 - h / 2} = 1 + \frac{h}{2} + \mathcal{O}(h^2).$$

# %%
from engstoch import sde

h_grid_1 = (0.50, 0.25, 0.10, 0.05)
lang_rows = []
for h_val in h_grid_1:
    n_steps_1 = round(120.0 / h_val)
    X_lang = sde.euler_maruyama(
        lambda t, x: -x,
        lambda t, x: np.full_like(x, math.sqrt(2.0), dtype=float),
        0.0,
        120.0,
        n_steps_1,
        1500,
        R(int(1000 * h_val)),
    )["X"]
    # Discard initial burn-in [0, 20] so exp(-2 * 20) ~ 4e-18
    stationary_slice = X_lang[:, round(20.0 / h_val) :]
    v_sim = float(stationary_slice.var(ddof=1))
    v_theory = 1.0 / (1.0 - 0.5 * h_val)
    bias_exact = v_theory - 1.0
    assert abs(v_sim - v_theory) < 0.018
    lang_rows.append((h_val, v_sim, v_theory, v_sim - 1.0, bias_exact))

table(lang_rows, ["Step h", "Simulated Var", "Exact Euler 1/(1 - h/2)", "Empirical bias", "Theory bias"])
slope_lang = float(np.polyfit(np.log([r[0] for r in lang_rows]), np.log([r[4] for r in lang_rows]), 1)[0])
assert 1.0 < slope_lang < 1.15, "Invariant-measure variance error must scale at first order O(h)"

# %% [markdown]
# **Interpretation**: Even though the noise $\sqrt{2} \mathrm{d}W_t$ is additive (so Euler–Maruyama coincides with Milstein and has strong order $1$ on finite horizons), its discrete invariant measure $\mathcal{N}(0, (1 - h / 2)^{-1})$ systematically overestimates thermal equilibrium variance by $\frac{h}{2 - h} = \mathcal{O}(h)$, diverging completely at the linear stability threshold $h = 2$. In long-time molecular dynamics and unadjusted Langevin MCMC, this $\mathcal{O}(h)$ stationary-law bias motivates either small step sizes or a Metropolis–Hastings accept/reject filter (MALA).

# %% [markdown]
# ## Exercise 2
#
# **Problem restatement**: Consider a high-volatility CIR process violating the Feller condition: $X_0 = 0.04$, $\kappa = 0.5$, $\theta = 0.04$, $\sigma = 0.40$ ( $2 \kappa \theta = 0.04 < \sigma^2 = 0.16$ ), on $T = 1.0$. Compare absorption/partial-truncation Euler ( replacing $X_k$ by $X_k^+$ only inside $\sqrt{X_k^+}$ ) against Lord–Koekkoek–van Dijk full-truncation Euler (`sde.cir_full_truncation`) across $h \in \{0.20, 0.10, 0.02, 0.005\}$, reporting $\mathbb{P}(X_n < 0)$ and the terminal mean bias against `sde.cir_mean`.

# %%
x0_2, kap_2, th_2, sig_2, T_2 = 0.04, 0.5, 0.04, 0.40, 1.0
exact_cir_mean = float(sde.cir_mean(x0_2, kap_2, th_2, T_2))
n_paths_2 = 120_000
cir_rows = []

for h_2 in (0.20, 0.10, 0.02, 0.005):
    n_2 = round(T_2 / h_2)
    g_part = R(500 + n_2)
    x_part = np.full(n_paths_2, x0_2)
    for _ in range(n_2):
        x_part = x_part + kap_2 * (th_2 - x_part) * h_2 + sig_2 * np.sqrt(np.maximum(x_part, 0.0) * h_2) * g_part.standard_normal(n_paths_2)
    neg_frac_part = float(np.mean(x_part < 0.0))

    x_ft = sde.cir_full_truncation(x0_2, kap_2, th_2, sig_2, T_2, n_2, n_paths_2, R(600 + n_2))[:, -1]
    neg_frac_ft = float(np.mean(x_ft < 0.0))
    cir_rows.append((h_2, float(x_part.mean()), neg_frac_part, float(x_ft.mean()), abs(float(x_ft.mean()) - exact_cir_mean)))
    assert neg_frac_ft == 0.0

print(f"Exact terminal CIR mean E[X_1] = {exact_cir_mean:.5f} (Feller ratio 2*kappa*theta / sigma^2 = {2*kap_2*th_2/sig_2**2:.2f} < 1)")
table(cir_rows, ["Step h", "Partial-trunc mean", "Partial P(X_T < 0)", "Full-trunc mean", "|Full-trunc bias|"])

assert cir_rows[0][2] > 0.25, "Partial truncation leaves over a quarter of terminal states negative at h = 0.20"
assert cir_rows[-1][4] < 6e-4, "Full-truncation terminal mean converges cleanly to exact cir_mean as h -> 0"

# %% [markdown]
# **Interpretation**: When $2 \kappa \theta < \sigma^2$, the origin is attainable and strongly reflecting. Truncating $X_k^+$ only inside the diffusion square root allows over $25\%$ of trajectories at $h = 0.20$ to wander into unphysical negative values (which would break downstream models such as Heston stochastic volatility or survival intensities). Full truncation clamps $X^+$ in both drift and output while letting its auxiliary variable cross zero smoothly, guaranteeing non-negative states everywhere and converging monotonically toward $\mathbb{E}[X_T] = 0.04$ as $h \to 0$.

# %% [markdown]
# ## Exercise 3
#
# **Problem restatement**: Write a pure-NumPy coupled MLMC level estimator $Y_\ell = P_\ell - P_{\ell - 1}$ ( $M = 2$ ) from scratch for an at-the-money European call ( $S_0 = K = 100$, $r = 0.05$, $\sigma = 0.20$, $T = 1.0$ ). Verify statistical parity against `sde.mlmc_level`, demonstrate across levels $\ell = 1, \dots, 7$ that $\operatorname{Var}(P_\ell - P_{\ell - 1})$ halves at every refinement level ( $\mathcal{O}(2^{-\ell})$ ), and verify the exact `euler_steps` accounting identity of `sde.mlmc`.

# %%
def mlmc_level_scratch(
    level: int, n_samples: int, S0: float, K: float, r: float, sigma: float, T: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Coupled fine/coarse GBM call payoff difference P_l - P_{l-1} and fine payoff P_l (M = 2)."""
    rng = R(seed)
    nf = 2**level
    hf = T / nf
    dW = math.sqrt(hf) * rng.standard_normal((n_samples, nf))
    Sf = np.full(n_samples, S0)
    for k in range(nf):
        Sf = Sf + r * Sf * hf + sigma * Sf * dW[:, k]
    Pf = math.exp(-r * T) * np.maximum(Sf - K, 0.0)
    if level == 0:
        return Pf, Pf
    nc = nf // 2
    hc = T / nc
    dWc = dW[:, 0::2] + dW[:, 1::2]
    Sc = np.full(n_samples, S0)
    for k in range(nc):
        Sc = Sc + r * Sc * hc + sigma * Sc * dWc[:, k]
    Pc = math.exp(-r * T) * np.maximum(Sc - K, 0.0)
    return Pf - Pc, Pf


payoff_3 = lambda S: np.maximum(S - 100.0, 0.0)
# Exact seed-for-seed parity against sde.mlmc_level
diff_scr_3, _ = mlmc_level_scratch(3, 5000, 100.0, 100.0, 0.05, 0.20, 1.0, seed=77)
diff_lib_3 = sde.mlmc_level(3, 5000, payoff_3, 100.0, 0.05, 0.20, 1.0, R(77), M=2)
assert np.allclose(diff_scr_3, diff_lib_3, rtol=1e-13, atol=1e-13)

levels_3 = list(range(1, 8))
var_diff, var_fine = [], []
for lv in levels_3:
    dy, pf = mlmc_level_scratch(lv, 60_000, 100.0, 100.0, 0.05, 0.20, 1.0, seed=800 + lv)
    var_diff.append(float(np.var(dy, ddof=1)))
    var_fine.append(float(np.var(pf, ddof=1)))

ratios_3 = [var_diff[i] / var_diff[i + 1] for i in range(len(var_diff) - 1)]
lv_rows = [
    (levels_3[i], 2 ** levels_3[i], var_fine[i], var_diff[i], ratios_3[i - 1] if i > 0 else math.nan)
    for i in range(len(levels_3))
]
table(lv_rows, ["Level l", "Steps 2^l", "Var(P_l)", "Var(P_l - P_{l-1})", "Ratio V_{l-1}/V_l"])

slope_beta = -float(np.polyfit(np.array(levels_3, float), np.log2(var_diff), 1)[0])
assert 0.92 < slope_beta < 1.08, f"Expected variance decay exponent beta ~ 1.0, got {slope_beta:.3f}"

# Verify sde.mlmc exact euler_steps accounting with pilot reuse
ml_check = sde.mlmc(payoff_3, 100.0, 0.05, 0.20, 1.0, 0.03, R(91), L=5, n_pilot=1200, M=2)
expected_steps = float(
    ml_check["samples"][0] * 1.0 + sum(ml_check["samples"][lv] * 1.5 * (2**lv) for lv in range(1, 6))
)
assert abs(ml_check["euler_steps"] - expected_steps) < 1e-9

# Publication figure combining Exercise 1 and Exercise 3
fig, axes = figure(1, 2, width=6.8, height=3.0)

ax = axes[0]
h_dense = np.linspace(0.01, 0.65, 200)
ax.plot(h_dense, 1.0 / (1.0 - 0.5 * h_dense), "-", color=COLORS["indigo"], lw=1.6, label=r"Euler theory $(1 - h/2)^{-1}$")
ax.axhline(1.0, color="#555555", ls="--", lw=1.0, label="Exact Langevin variance $1$")
ax.plot([r[0] for r in lang_rows], [r[1] for r in lang_rows], "o", color=COLORS["carmine"], ms=5, label="Simulated stationary Var")
ax.set_xlabel("Step size $h$ (time units)")
ax.set_ylabel(r"Stationary variance $\operatorname{Var}_{\infty}(X)$")
ax.legend(loc="upper left", fontsize=7.8)
panel_label(ax, "(a)", x=0.86, y=0.22)

ax = axes[1]
h_lv = 1.0 / (2.0 ** np.array(levels_3, float))
ax.loglog(h_lv, var_fine, "s--", color=COLORS["cerulean"], ms=4.5, label=r"Single-level $\operatorname{Var}(P_\ell)$")
ax.loglog(h_lv, var_diff, "o-", color=COLORS["carmine"], ms=4.8, label=r"Coupled $\operatorname{Var}(P_\ell - P_{\ell-1})$")
slope_triangle(ax, 0.015, 0.06, 1.0, width_decades=0.45, label="slope 1", above=False)
ax.set_xlabel(r"Fine-level step size $h_\ell = 2^{-\ell}$ (yr)")
ax.set_ylabel(r"Payoff variance ($\mathrm{currency}^2$)")
ax.legend(loc="center right", fontsize=7.6)
panel_label(ax, "(b)", x=0.04, y=0.80)

show_figure(fig, "sol16_langevin_and_mlmc")

# %% [markdown]
# **Interpretation**: While the single-level payoff variance $\operatorname{Var}(P_\ell) \approx 190$ remains flat as $h_\ell \to 0$, coupling each coarse trajectory to the pairwise sums of fine Brownian increments causes $\operatorname{Var}(P_\ell - P_{\ell - 1})$ to drop proportionally to $h_\ell = 2^{-\ell}$ ( ratio $\approx 2.00$ per level, decay exponent $\beta \approx 1.00$ ). Because the variance-to-cost product $V_\ell C_\ell$ is constant across levels for Euler–Maruyama on Lipschitz payoffs, `sde.mlmc` allocates roughly $2^{-\ell}$ fewer paths to each finer level while reusing all pilot draws, achieving $\mathcal{O}(\varepsilon^{-2} (\ln \varepsilon)^2)$ total Euler work.
