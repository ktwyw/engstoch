# %% [markdown]
# # Solutions · 04 — Quasi-Monte Carlo and Low-Discrepancy Integration
#
# Worked solutions to the exercises in [Chapter 04](../notebooks/04_quasi_monte_carlo.ipynb). Attempt each derivation and implementation independently before reviewing the verified solutions below.

# %%
from engstoch import brownian as bm
from engstoch import qmc
from engstoch import special as sf

# %% [markdown]
# ## Exercise 1
#
# **Problem restatement.** Price a European call and a digital call ( $S_0 = K = 100, r = 0.05, \sigma = 0.20, T = 1.0$ ) by mapping 1-D shifted base $2$ QMC points through `sf.norm_ppf`, and compare mean absolute error against plain Monte Carlo across $n = 2^8, 2^{10}, 2^{12}, 2^{14}, 2^{16}$.

# %%
S0, K_st, r_rf, sig, T_mat = 100.0, 100.0, 0.05, 0.20, 1.0
call_exact = bm.black_scholes_call(S0, K_st, r_rf, sig, T_mat)
d2 = (math.log(S0 / K_st) + (r_rf - 0.5 * sig**2) * T_mat) / (sig * math.sqrt(T_mat))
digital_exact = math.exp(-r_rf * T_mat) * float(sf.norm_cdf(d2))


def option_payoff(u: np.ndarray, kind: str) -> np.ndarray:
    """Discounted European call or digital payoff mapped from uniform u in (0, 1)."""
    z = sf.norm_ppf(np.clip(u, 1e-12, 1.0 - 1e-12))
    st = S0 * np.exp((r_rf - 0.5 * sig**2) * T_mat + sig * math.sqrt(T_mat) * z)
    disc = math.exp(-r_rf * T_mat)
    return disc * np.maximum(st - K_st, 0.0) if kind == "call" else disc * (st > K_st).astype(float)


m_pows = [8, 10, 12, 14, 16]
n_vals = [1 << m for m in m_pows]
ex1_rows = []
err_call_mc, err_call_qmc, err_dig_mc, err_dig_qmc = [], [], [], []

for m in m_pows:
    n_pt = 1 << m
    vdc = qmc.van_der_corput(n_pt, base=2)
    for kind, truth, l_mc, l_q in (
        ("call", call_exact, err_call_mc, err_call_qmc),
        ("digital", digital_exact, err_dig_mc, err_dig_qmc),
    ):
        emc = float(np.mean([abs(float(option_payoff(R(100 * m + k).random(n_pt), kind).mean()) - truth) for k in range(16)]))
        eqm = float(
            np.mean([abs(float(option_payoff(np.mod(vdc + R(500 * m + k).random(), 1.0), kind).mean()) - truth) for k in range(16)])
        )
        l_mc.append(emc)
        l_q.append(eqm)
        ex1_rows.append((n_pt, kind, emc, eqm, emc / eqm))

assert err_call_qmc[-1] < 0.02 * err_call_mc[-1]
assert err_dig_qmc[-1] < 0.01 * err_dig_mc[-1]
table(ex1_rows, columns=["Sample size n", "Payoff", "MC error", "Shifted-QMC error", "Error gain"], fmt="%.3g")

# %% [markdown]
# **Interpretation.** In one dimension, the base $2$ van der Corput sequence coincides with the 1-D Sobol net, and a single step discontinuity $e^{-r T}\mathbf{1}\{u > 1 - \Phi(d_2)\}$ has finite total variation $V(f) = e^{-r T} < 1$, so the Koksma–Hlawka bound guarantees $\lvert \hat{I}_n - I \rvert \le e^{-r T} / n = \mathcal{O}(n^{-1})$. By contrast, the smooth call payoff grows unboundedly like $\exp(\sigma\sqrt{T}\Phi^{-1}(u))$ as $u \to 1^{-}$, slightly tempering its finite $n$ constant. Discontinuities degrade QMC only in $d \ge 2$ dimensions when the jump surface cuts *obliquely* across coordinate axes (such as a multi-asset basket digital), making Hardy–Krause mixed variation infinite unless one variable is conditioned out analytically.

# %% [markdown]
# ## Exercise 2
#
# **Problem restatement.** For $f(\mathbf{x}) = \prod_{j=1}^{20} (1 + (x_j - 1/2) / j^2)$ on $[0, 1)^{20}$ (exact integral $1$ ), compare plain Monte Carlo and Cranley–Patterson RQMC (`qmc.randomised_qmc` on $10$ Sobol plus $10$ permute-scrambled Halton coordinates) across $n \in \{2^8, 2^{10}, 2^{12}, 2^{14}\}$, compute exact ANOVA variance shares, and plot the diagnostic panels for Exercises 1 and 2.

# %%
d_high = 20
weights_j = 1.0 / (np.arange(1, d_high + 1, dtype=float) ** 2)
f_prod20 = lambda x: np.prod(1.0 + (np.asarray(x, dtype=float) - 0.5) * weights_j, axis=1)

# Exact total variance: prod_j E[(1 + (U_j - 1/2)/j^2)^2] - 1 = prod_j (1 + 1/(12 j^4)) - 1
var_1d = weights_j**2 / 12.0
total_var = float(np.prod(1.0 + var_1d) - 1.0)
cum_first_order_share = np.cumsum(var_1d) / total_var

assert cum_first_order_share[0] > 0.91  # coordinate 1 alone carries > 91% of total variance
assert cum_first_order_share[1] > 0.97  # coordinates 1..2 carry > 97%

m_high = [8, 10, 12, 14]
ex2_rows = []
for m in m_high:
    n_pt = 1 << m
    # Use Halton coordinates 11..20 (primes 31..71, coprime to base 2) alongside 10 base-2 Sobol coordinates
    pts_hybrid = np.hstack([qmc.sobol(n_pt, 10), qmc.halton(n_pt, 20, start=1, rng=R(70 + m), scramble="permute")[:, 10:]])
    emc_20 = float(np.mean([abs(float(f_prod20(R(200 * m + k).random((n_pt, d_high))).mean()) - 1.0) for k in range(12)]))
    rq_20 = qmc.randomised_qmc(f_prod20, pts_hybrid, n_shifts=12, rng=R(m))
    erq_20 = float(np.mean(np.abs(rq_20["replicates"] - 1.0)))
    ex2_rows.append((n_pt, emc_20, erq_20, emc_20 / erq_20))

assert ex2_rows[-1][3] > 50.0
table(ex2_rows, columns=["Points per shift n", "MC mean |error|", "RQMC mean |error|", "Error ratio"], fmt="%.3g")
print(
    "Cumulative exact variance shares (coords 1, 2, 5, all 20 first-order):",
    [round(float(cum_first_order_share[idx]), 5) for idx in (0, 1, 4, 19)],
)

fig, (ax1, ax2) = figure(1, 2, width=6.8, height=3.1)

ax1.loglog(n_vals, err_call_mc, "o--", color=COLORS["coral"], label="Call (MC)")
ax1.loglog(n_vals, err_dig_mc, "s--", color=COLORS["cerulean"], label="Digital (MC)")
ax1.loglog(n_vals, err_call_qmc, "o-", color=COLORS["crimson"], label="Call (1-D QMC)")
ax1.loglog(n_vals, err_dig_qmc, "s-", color=COLORS["cobalt"], label="Digital (1-D QMC)")
slope_triangle(ax1, x0=1.2e3, y0=5.8e-1, slope=-0.5, width_decades=0.75, label=r"$n^{-1/2}$", above=True)
slope_triangle(ax1, x0=2.0e3, y0=1.2e-3, slope=-1.0, width_decades=0.75, label=r"$n^{-1}$", above=False)
ax1.set_ylim(1.5e-6, 4.8)
ax1.set_xlabel(r"Sample size $n$ $[\text{evaluations}]$")
ax1.set_ylabel(r"Mean absolute pricing error $[-]$")
ax1.legend(loc="lower left", fontsize=7.0)
panel_label(ax1, "(a)")

coords_j = np.arange(1, d_high + 1)
ax2.bar(coords_j[:8], var_1d[:8] / total_var, color=COLORS["sky"], edgecolor=COLORS["cobalt"], lw=0.8, label=r"Coordinate share $\sigma_j^2 / \sigma^2$")
ax2.plot(coords_j[:8], cum_first_order_share[:8], "o-", color=COLORS["crimson"], lw=1.6, label="Cumulative ANOVA share")
ax2.set_xticks(coords_j[:8])
ax2.set_ylim(0.0, 1.13)
ax2.set_xlabel(r"Coordinate index $j$ $[-]$ ($d = 20$)")
ax2.set_ylabel(r"Fraction of total variance $[-]$")
ax2.legend(loc="center right", fontsize=7.5)
panel_label(ax2, "(b)")

show_figure(fig, "sol04_option_qmc_and_anova")

# %% [markdown]
# **Interpretation.** Although the nominal dimension is $d = 20$, each factor $1 + (x_j - 1/2) / j^2$ contributes first-order variance $\sigma_j^2 = (12 j^4)^{-1}$, while all higher-order interaction terms combined carry less than $0.13\%$ of $\sigma^2 = \prod_{j=1}^{20}(1 + \sigma_j^2) - 1$. Coordinate $j = 1$ alone carries $92.3\%$ of total variance and coordinates $1 \text{–} 5$ carry $99.78\%$; pairing 10 base $2$ Sobol coordinates with primes $p_{11} \dots p_{20}$ (coprime to base $2$ ) achieves a $61 \times$ error reduction ( $> 3{,}700 \times$ variance reduction) at $n = 2^{14}$. Ordering simulation inputs by decreasing variance contribution (such as principal-component or Brownian-bridge ordering) is therefore decisive in high-dimensional QMC.

# %% [markdown]
# ## Exercise 3
#
# **Problem restatement.** Implement `radical_inverse_int(i, b)` using exact integer numerator and denominator accumulation, and reproduce `qmc.halton(100, 5)` to machine precision.

# %%
PRIMES_5 = (2, 3, 5, 7, 11)


def radical_inverse_int(index: int, base: int) -> float:
    """Exact rational evaluation of phi_b(index) = num / base^k with a single float division."""
    num = 0
    den = 1
    rem = int(index)
    while rem > 0:
        rem, digit = divmod(rem, base)
        num = num * base + digit
        den *= base
    return num / den


halton_int = np.array([[radical_inverse_int(i, b) for b in PRIMES_5] for i in range(100)], dtype=float)
halton_lib = qmc.halton(100, 5)
max_abs_diff = float(np.max(np.abs(halton_int - halton_lib)))

assert max_abs_diff < 1e-15

row_preview = [(i, *halton_int[i]) for i in range(6)]
table(row_preview, columns=["Index i", "Base 2", "Base 3", "Base 5", "Base 7", "Base 11"], fmt="%.5g")
print(f"Max absolute discrepancy against qmc.halton(100, 5) = {max_abs_diff:.3e}")

# %% [markdown]
# **Interpretation.** Accumulating `num = num * base + digit` and `den *= base` in Python's arbitrary-precision integers evaluates the exact rational number $\sum_{l=0}^{k-1} d_l b^{k - 1 - l} / b^k$ with a single IEEE-754 rounding operation at the final division, eliminating intermediate `1 / base` power rounding and matching `qmc.halton(100, 5)` to within $1$ unit in the last place ( $< 10^{-15}$ ).
