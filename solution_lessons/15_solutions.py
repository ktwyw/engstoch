# %% [markdown]
# # Solutions · 15 — Brownian Motion
#
# Worked solutions to the exercises in [Chapter 15](../notebooks/15_brownian_motion.ipynb). Each exercise pairs analytical derivations with deterministic Monte Carlo verification and quantitative assertions.

# %% [markdown]
# ## Exercise 1
#
# **Problem restatement**: Simulate $30{,}000$ paths of standard Brownian motion on $[0, 1]$ across grid resolutions $n \in \{100, 1000, 4000\}$. Compare both the empirical CDF of the maximiser $t^{\ast} = \arg\max_{t \in [0, 1]} W_t$ and the positive-occupation fraction $A^+ = \frac{1}{n} \sum_{k=1}^n \mathbf{1}_{\{W_{t_k} > 0\}}$ (`bm.arcsine_positive_time`) against Lévy's exact arcsine law $F(x) = \frac{2}{\pi} \arcsin(\sqrt{x})$ (`walks.arcsine_cdf`) at $x \in \{0.05, 0.25, 0.50, 0.95\}$, and quantify how grid coarseness biases $\mathbb{P}(t^{\ast} = 0)$.

# %%
from engstoch import brownian as bm
from engstoch import special as sf
from engstoch import walks as wk

n_paths_1 = 30_000
quantiles = (0.05, 0.25, 0.50, 0.95)
res_rows = []
argmax_4000 = None
occ_4000 = None

for n_grid in (100, 1000, 4000):
    W_sim = bm.paths(1.0, n_grid, n_paths_1, R(100 + n_grid))
    t_star = np.argmax(W_sim, axis=1) / float(n_grid)
    occ_pos = bm.arcsine_positive_time(W_sim)
    p_at_zero = float(np.mean(t_star == 0.0))
    max_err_t = max(abs(float(np.mean(t_star <= q)) - float(wk.arcsine_cdf(q))) for q in quantiles)
    max_err_occ = max(abs(float(np.mean(occ_pos <= q)) - float(wk.arcsine_cdf(q))) for q in quantiles)
    res_rows.append((n_grid, p_at_zero, max_err_t, max_err_occ))
    if n_grid == 4000:
        argmax_4000 = t_star
        occ_4000 = occ_pos

print("Grid-resolution convergence of the discrete maximiser and occupation fraction:")
table(res_rows, ["Grid steps n", "P(t* == 0) atom", "Max |F_t*(x) - F(x)|", "Max |F_A+(x) - F(x)|"])

cdf_rows = []
for q in quantiles:
    exact_q = float(wk.arcsine_cdf(q))
    emp_t = float(np.mean(argmax_4000 <= q))
    emp_a = float(np.mean(occ_4000 <= q))
    assert abs(emp_t - exact_q) < 0.015
    assert abs(emp_a - exact_q) < 0.015
    cdf_rows.append((q, exact_q, emp_t, emp_a))

assert res_rows[0][1] > res_rows[1][1] > res_rows[2][1], "Point mass P(t* == 0) must decay as O(n^{-1/2})"
print("\nArcsine CDF parity at n = 4000:")
table(cdf_rows, ["Quantile x", "Exact arcsine F(x)", "Simulated P(t* <= x)", "Simulated P(A+ <= x)"])

# %% [markdown]
# **Interpretation**: Both the maximiser $t^{\ast}$ and the positive occupation time $A^+$ share the U-shaped arcsine density $f(x) = \left(\pi \sqrt{x(1 - x)}\right)^{-1}$, concentrating probability mass near $0$ and $1$: a Brownian trajectory tends either to peak very early and spend most of its life negative, or to drift upward and peak near the terminal horizon. On a discrete grid of $n$ steps, trajectories whose continuous maximum occurs during the first interval $(0, 1/n)$ but return negative at $t_1 = 1/n$ assign their grid maximum to $W_0 = 0$, creating a discrete atom $\mathbb{P}(t_n^{\ast} = 0) \propto n^{-1/2}$ that shrinks from $\approx 0.08$ at $n = 100$ to $\approx 0.013$ at $n = 4000$.

# %% [markdown]
# ## Exercise 2
#
# **Problem restatement**: Derive the exact closed-form continuous-monitoring price of an up-and-out European call ( $S_0 = 100$, $K = 100$, $B = 130$, $r = 0.05$, $\sigma = 0.20$, $T = 1.0$ ) via normal and `erfcx`-scaled barrier terms. Then compare (a) plain discrete Monte Carlo, (b) the Broadie–Glasserman–Kou continuity-corrected barrier shift $B \exp(-0.5826 \sigma \sqrt{\Delta t})$, and (c) Rao–Blackwellised Brownian-bridge survival weights across step counts $n \in \{16, 64, 252\}$.

# %%
def up_and_out_call_exact(S0: float, K: float, B: float, r: float, sigma: float, T: float) -> float:
    """Closed-form continuously monitored up-and-out European call price (Reiner-Rubinstein / Merton)."""
    if B <= K or S0 >= B:
        return 0.0
    nu = r - 0.5 * sigma**2
    s = sigma * math.sqrt(T)
    k = math.log(K / S0)
    b = math.log(B / S0)

    def gauss_interval_call(m: float, log_weight: float) -> float:
        # E[exp(log_weight) * (S0 * exp(X) - K) * 1_{k < X < b}] for X ~ N(m, s^2)
        p_stock = float(sf.norm_cdf((b - m - s * s) / s) - sf.norm_cdf((k - m - s * s) / s))
        p_cash = float(sf.norm_cdf((b - m) / s) - sf.norm_cdf((k - m) / s))
        return math.exp(log_weight) * (S0 * math.exp(m + 0.5 * s * s - r * T) * p_stock - K * math.exp(-r * T) * p_cash)

    direct = gauss_interval_call(nu * T, 0.0)
    reflected = gauss_interval_call(2.0 * b + nu * T, 2.0 * nu * b / (sigma * sigma))
    return max(0.0, direct - reflected)


S0_2, K_2, B_2, r_2, sig_2, T_2 = 100.0, 100.0, 130.0, 0.05, 0.20, 1.0
c_exact_uo = up_and_out_call_exact(S0_2, K_2, B_2, r_2, sig_2, T_2)
BETA_BGK = 0.5825971579390107  # -zeta(1/2) / sqrt(2 * pi)

step_grid_2 = (16, 32, 64, 128, 252)
uo_rows = []
for n_s in step_grid_2:
    rng_2 = R(200 + n_s)
    dt_2 = T_2 / n_s
    paths_2 = bm.gbm(S0_2, r_2, sig_2, T_2, n_s, 120_000, rng_2)
    pay_2 = math.exp(-r_2 * T_2) * np.maximum(paths_2[:, -1] - K_2, 0.0)
    plain_mc = float(np.mean(pay_2 * np.all(paths_2 < B_2, axis=1)))

    B_bgk = B_2 * math.exp(-BETA_BGK * sig_2 * math.sqrt(dt_2))
    bgk_mc = float(np.mean(pay_2 * np.all(paths_2 < B_bgk, axis=1)))

    lw_2 = np.log(paths_2)
    lb_2 = math.log(B_2)
    safe_2 = np.all(paths_2 < B_2, axis=1)
    d0 = np.maximum(lb_2 - lw_2[:, :-1], 0.0)
    d1 = np.maximum(lb_2 - lw_2[:, 1:], 0.0)
    pc_2 = np.exp(-2.0 * d0 * d1 / (sig_2**2 * dt_2))
    w_rb = np.where(safe_2, np.prod(1.0 - pc_2, axis=1), 0.0)
    rb_vals = pay_2 * w_rb
    rb_mc = float(rb_vals.mean())
    rb_se = float(rb_vals.std(ddof=1) / math.sqrt(len(rb_vals)))
    uo_rows.append((n_s, plain_mc, bgk_mc, rb_mc, rb_se))

print(f"Exact continuous up-and-out call value: {c_exact_uo:.5f}")
table(uo_rows, ["Steps n", "Plain discrete MC", "BGK shifted MC", "RB bridge MC", "RB SE"])

for n_s, plain_mc, _bgk_mc, rb_mc, rb_se in uo_rows:
    assert plain_mc - c_exact_uo > 4.0 * rb_se, f"Plain discrete MC at n={n_s} must overprice continuous knock-out"
    assert abs(rb_mc - c_exact_uo) < 3.0 * rb_se, f"Rao-Blackwell bridge MC must agree with exact price at n={n_s}"
assert abs(uo_rows[-1][2] - c_exact_uo) < 0.04, "BGK continuity correction at n=252 must be accurate within ~0.04"

# Publication figure combining Exercise 1 and Exercise 2
fig, axes = figure(1, 2, width=6.8, height=3.0)

ax = axes[0]
bins_1 = np.linspace(0.0, 1.0, 41)
ax.hist(argmax_4000, bins=bins_1, density=True, color=COLORS["ice"], edgecolor=COLORS["cobalt"], lw=0.7, label=r"Empirical $t^{\ast}$ ($n=4000$)")
xx = np.linspace(0.01, 0.99, 250)
ax.plot(xx, 1.0 / (np.pi * np.sqrt(xx * (1.0 - xx))), "-", color=COLORS["carmine"], lw=1.7, label=r"Arcsine PDF $(\pi\sqrt{x(1-x)})^{-1}$")
ax.set_xlabel(r"Maximiser time $t^{\ast}$ on $[0, 1]$ (dimensionless)")
ax.set_ylabel("Probability density")
ax.set_ylim(0.0, 4.65)
ax.legend(loc="upper center", fontsize=8.0)
panel_label(ax, "(a)", x=0.10, y=0.95)

ax = axes[1]
ns_arr = np.array([r[0] for r in uo_rows], dtype=float)
ax.axhline(c_exact_uo, color=COLORS["indigo"], ls="-", lw=1.6, label="Exact continuous formula")
ax.plot(ns_arr, [r[1] for r in uo_rows], "^--", color=COLORS["cerulean"], ms=5, label="Plain discrete MC")
ax.plot(ns_arr, [r[2] for r in uo_rows], "s-.", color=COLORS["coral"], ms=4.5, label="BGK continuity shift")
ax.errorbar(
    ns_arr,
    [r[3] for r in uo_rows],
    yerr=[2.0 * r[4] for r in uo_rows],
    fmt="o-",
    color=COLORS["carmine"],
    ms=4.5,
    capsize=2.5,
    label=r"RB bridge MC ($\pm 2$ SE)",
)
ax.set_xscale("log")
ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.set_xticks([16, 32, 64, 128, 252])
ax.set_xticklabels(["16", "32", "64", "128", "252"])
ax.set_xlabel("Monitoring steps $n$ per year")
ax.set_ylabel("Up-and-out call value (currency)")
ax.legend(loc="upper right", fontsize=7.6)
panel_label(ax, "(b)", x=0.04, y=0.80)

show_figure(fig, "sol15_arcsine_and_barrier")

# %% [markdown]
# **Interpretation**: Because an up-and-out call pays $(S_T - K)^+$ right up to the barrier $B = 130 > K = 100$, paths touching $B$ carry the largest intrinsic payoffs. Missing intra-day excursions therefore creates an acute upward bias: even with daily monitoring ( $n = 252$ ), plain discrete Monte Carlo overprices the continuous option by roughly $0.27$ currency units ( $> 18\%$ relative error ). Shifting the discrete barrier inward to $B \exp(-0.5826 \sigma \sqrt{\Delta t})$ (Broadie, Glasserman, and Kou 1997) removes the leading $\mathcal{O}(\sqrt{\Delta t})$ asymptotic bias, while Rao–Blackwellised Brownian-bridge survival weights yield an unbiased continuous-monitoring estimate even at $n = 16$ coarse steps.

# %% [markdown]
# ## Exercise 3
#
# **Problem restatement**: Implement Lévy's vectorised midpoint Brownian-bridge construction from scratch for $2^{10} = 1024$ steps across $25{,}000$ paths and verify $\operatorname{Cov}(W_s, W_t) = \min(s, t)$ at $(s, t) \in \{(0.25, 0.50), (0.50, 0.75), (0.10, 0.90)\}$. Compare its average path variance residual against a truncated Karhunen–Loève expansion (`bm.karhunen_loeve`) of $m$ modes for $m \in \{8, 16, 32, 64\}$, verifying the exact integrated variance deficit $\frac{1}{T} \int_0^T (t - \operatorname{Var}(W_t^{(m)})) \mathrm{d}t = \frac{T}{\pi^2} \sum_{k=m+1}^{\infty} (k - 1/2)^{-2} \approx \frac{T}{\pi^2 m}$ via deterministic basis norms and Monte Carlo sampling.

# %%
def levy_midpoint_scratch(T: float, levels: int, n_paths: int, seed: int = 4) -> np.ndarray:
    """Vectorised Levy dyadic midpoint construction on 2^levels intervals of [0, T]."""
    rng = R(seed)
    n = 2**levels
    W = np.zeros((n_paths, n + 1))
    W[:, -1] = math.sqrt(T) * rng.standard_normal(n_paths)
    step = n
    while step > 1:
        half = step // 2
        dt_cur = T * (step / n)
        left = W[:, 0 : n - half : step]
        right = W[:, step::step]
        W[:, half::step] = 0.5 * (left + right) + math.sqrt(dt_cur / 4.0) * rng.standard_normal(left.shape)
        step = half
    return W


W_levy = levy_midpoint_scratch(1.0, 10, 25_000, seed=304)
cov_rows = []
for s_t, t_t in ((0.25, 0.50), (0.50, 0.75), (0.10, 0.90)):
    i_idx, j_idx = round(s_t * 1024), round(t_t * 1024)
    emp_cov = float(np.cov(W_levy[:, i_idx], W_levy[:, j_idx], ddof=1)[0, 1])
    exact_cov = min(s_t, t_t)
    assert abs(emp_cov - exact_cov) < 0.012
    cov_rows.append((f"({s_t:.2f}, {t_t:.2f})", exact_cov, emp_cov, emp_cov - exact_cov))

print("Levy midpoint covariance verification (25,000 paths, 1024 steps):")
table(cov_rows, ["Pair (s, t)", "Exact min(s, t)", "Sample Cov(W_s, W_t)", "Difference"])

# Karhunen-Loeve truncation variance residual on a fine quadrature grid
T_kl = 1.0
t_quad = np.linspace(0.0, T_kl, 2001)
kl_rows = []
def trapz_mean(y: np.ndarray, t: np.ndarray) -> float:
    return float(np.sum(0.5 * (y[:-1] + y[1:]) * np.diff(t)) / (t[-1] - t[0]))


for m_terms in (8, 16, 32, 64):
    k_idx = np.arange(1, m_terms + 1) - 0.5
    basis = math.sqrt(2.0 * T_kl) * np.sin(np.outer(k_idx, t_quad) * math.pi / T_kl) / (k_idx[:, None] * math.pi)
    var_kl_det = np.sum(basis**2, axis=0)
    resid_quad = trapz_mean(t_quad - var_kl_det, t_quad)
    # Exact analytical tail sum: 0.5 * T - (T / pi^2) * sum_{k=1}^m 1 / (k - 0.5)^2
    resid_exact = 0.5 * T_kl - (T_kl / math.pi**2) * float(np.sum(1.0 / k_idx**2))
    resid_asymp = T_kl / (math.pi**2 * m_terms)
    W_kl_mc = bm.karhunen_loeve(T_kl, m_terms, t_quad, 25_000, R(400 + m_terms))
    resid_mc = trapz_mean(t_quad - W_kl_mc.var(axis=0, ddof=1), t_quad)
    assert abs(resid_quad - resid_exact) < 1e-8
    assert abs(resid_mc - resid_exact) < 0.015
    kl_rows.append((m_terms, resid_exact, resid_asymp, resid_mc))

print("\nKarhunen-Loeve integrated variance residual across truncation orders m:")
table(kl_rows, ["Terms m", "Exact tail sum", "Asymptotic T/(pi^2 m)", "MC residual"])

# %% [markdown]
# **Interpretation**: Lévy's midpoint construction reproduces the exact covariance $\min(s, t)$ at every dyadic grid node with zero truncation error because each conditional bridge draw supplies the exact missing variance $\Delta t / 4$. By contrast, truncating the Karhunen–Loève spectral expansion after $m$ sine modes produces smooth paths whose integrated variance deficit decays only algebraically as $T / (\pi^2 m)$ — a direct consequence of Brownian roughness ( eigenvalues decaying as $k^{-2}$ ).
