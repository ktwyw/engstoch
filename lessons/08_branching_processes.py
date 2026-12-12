# %% [markdown]
# # 08 · Branching Processes
#
# In a Galton–Watson branching process, each individual in generation $n$ independently produces a random number of offspring drawn from a common discrete distribution to form generation $n + 1$. This multiplicative chain governs neutron fission cascades in nuclear reactors, early-stage epidemic transmission before susceptible depletion, polymerase chain reactions, and fault-propagation trees in distributed software systems. Its long-run fate — almost-sure extinction versus supercritical survival — is determined by a single scalar functional equation $G(s) = s$ of the offspring probability generating function.
#
# **Prerequisites:** Chapter 05 (Markov chains); discrete distributions and generating functions · **Estimated Study Time:** 65 minutes
#
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# - **Conceptual and Probabilistic:** Formulate the Galton–Watson recurrence via probability generating functions (PGFs), derive exact generation means $\mathbb{E}[Z_n] = m^n$ and variances, and classify subcritical ( $m < 1$ ), critical ( $m = 1$ ), and supercritical ( $m > 1$ ) threshold regimes.
# - **Algorithmic:** Implement PGF composition $q_{n+1} = G(q_n)$ and Newton root finding for the smallest fixed point $q = G(q)$ in pure NumPy, and diagnose algebraic critical slowing down at $m = 1$ where step-difference stopping tolerances severely underestimate residual survival error.
# - **Verification:** Verify supercritical extinction roots against Lambert $W$ and rational closed forms, compare Kolmogorov's critical survival law $1 - q_n \sim 2 / (\sigma^2 n)$ against exact iterates, and quantify how offspring variance $\sigma^2$ modulates extinction probability at fixed reproduction mean $m$.
#
# ### Engineering Motivation
#
# In reactor physics and epidemic containment, pushing the mean reproduction number $m$ (or $R_0$ ) below unity guarantees finite total progeny $\mathbb{E}[T] = 1 / (1 - m)$. Conversely, when $m > 1$, the mean alone does *not* determine whether a single neutron or index case triggers a sustained cascade: high individual-level dispersion (superspreading) concentrates probability on zero offspring, raising the extinction root $q$ toward $1$ while leaving surviving lineages to grow geometrically as $m^n$.
#
# | Symbol | Meaning | Domain / Units |
# |---|---|---|
# | $Z_n$ | Population size in generation $n$ | Non-negative integers ( $Z_0 = 1$ ancestor) |
# | $\xi_{n,j}$ | Offspring count of individual $j$ in generation $n$ | i.i.d. integers in $\mathbb{N}_0$ with PMF $p_k = \mathbb{P}(\xi = k)$ |
# | $m, \sigma^2$ | Offspring mean $\mathbb{E}[\xi]$ and variance $\operatorname{Var}(\xi)$ | $m \ge 0$, $\sigma^2 \ge 0$ (offspring per individual) |
# | $G(s)$ | Offspring PGF $\mathbb{E}[s^{\xi}] = \sum_{k=0}^{\infty} p_k s^k$ | Convex non-decreasing on $s \in [0, 1]$, $G(1) = 1$ |
# | $G_n(s)$ | $n$ -fold PGF composition $\mathbb{E}[s^{Z_n}] = G(G_{n-1}(s))$ | $s \in [0, 1]$ |
# | $q_n$ | Cumulative extinction probability $\mathbb{P}(Z_n = 0) = G_n(0)$ | Non-decreasing sequence in $[0, 1]$ |
# | $q$ | Ultimate extinction probability $\lim_{n \to \infty} q_n$ | Smallest root of $G(s) = s$ in $[0, 1]$ |
# | $T$ | Total progeny $\sum_{n=0}^{\infty} Z_n$ ever born | Positive integer (or $\infty$ ), $\mathbb{E}[T] = 1 / (1 - m)$ for $m < 1$ |
#
# ## 2. Physical Principles and Probabilistic Formulation
#
# ### The Galton–Watson Recurrence, PGF Composition, and Generation Moments
#
# Starting from a single ancestor $Z_0 = 1$, generation sizes evolve according to
#
# $$Z_{n+1} = \sum_{j=1}^{Z_n} \xi_{n,j}, \qquad (\xi_{n,j})_{n \ge 0, j \ge 1} \stackrel{\mathrm{i.i.d.}}{\sim} (p_k)_{k \ge 0},$$
#
# where an empty sum ( $Z_n = 0$ ) equals $0$, making state $0$ absorbing. Define the offspring **probability generating function** $G(s) = \mathbb{E}[s^{\xi}] = \sum_{k=0}^{\infty} p_k s^k$ for $s \in [0, 1]$, so $G(0) = p_0$, $G(1) = 1$, $G'(1) = m = \mathbb{E}[\xi]$, and $G''(1) = \mathbb{E}[\xi(\xi - 1)] = \sigma^2 + m^2 - m$. Conditioning $G_{n+1}(s) = \mathbb{E}[s^{Z_{n+1}}]$ on $Z_n$ yields the fundamental **composition law**:
#
# $$G_{n+1}(s) = \mathbb{E}\left[\mathbb{E}[s^{\xi_1 + \dots + \xi_{Z_n}} \mid Z_n]\right] = \mathbb{E}\left[(G(s))^{Z_n}\right] = G_n(G(s)) = \underbrace{(G \circ G \circ \dots \circ G)}_{n + 1 \text{ times}}(s).$$
#
# Differentiating $G_n(s)$ once and twice at $s = 1$ (or applying the laws of total expectation and total variance) produces the exact first two moments of $Z_n$:
#
# $$\mathbb{E}[Z_n] = m^n, \qquad \operatorname{Var}(Z_n) = \begin{cases} \sigma^2 m^{n-1} \dfrac{m^n - 1}{m - 1}, & m \neq 1, \\[8pt] n \sigma^2, & m = 1. \end{cases}$$
#
# For $\mathrm{Poisson}(m)$ offspring with $p_k = e^{-m} m^k / \Gamma(k + 1)$, $G(s) = \exp\bigl(m(s - 1)\bigr)$ and $\sigma^2 = m$; for $\mathrm{Geometric}(p)$ offspring on $\{0, 1, 2, \dots\}$ with $p_k = p(1 - p)^k$, $G(s) = p / \bigl(1 - (1 - p)s\bigr)$, $m = (1 - p) / p$, and $\sigma^2 = (1 - p) / p^2$.
#
# ### Extinction Threshold Theorem and Three Criticality Regimes
#
# Because $\{Z_n = 0\} \subseteq \{Z_{n+1} = 0\}$, the probability of extinction by generation $n$ is $q_n = \mathbb{P}(Z_n = 0) = G_n(0)$, generated by fixed-point iteration $q_{n+1} = G(q_n)$ from $q_0 = 0$. By continuity and monotonicity of $G$ on $[0, 1]$, $q_n \uparrow q = \mathbb{P}(\text{eventual extinction})$, where **$q$ is the smallest root of $G(s) = s$ in $[0, 1]$** (excluding the degenerate deterministic case $p_1 = 1$ ). Convexity of $G$ separates three dynamical regimes:
#
# 1. **Subcritical ( $m < 1$ ):** $G(s) > s$ on $[0, 1)$, so **$q = 1$** (extinction is certain). Survival decays geometrically as $1 - q_n = O(m^n)$, and total progeny $T = \sum_{n=0}^{\infty} Z_n$ has finite expectation $\mathbb{E}[T] = \sum_{n=0}^{\infty} m^n = 1 / (1 - m)$.
# 2. **Critical ( $m = 1, 0 < \sigma^2 < \infty$ ):** The curve $y = G(s)$ is tangent to the diagonal $y = s$ at $s = 1$, so **$q = 1$** (extinction remains certain), yet $\mathbb{E}[Z_n] \equiv 1$ and $\mathbb{E}[T] = \infty$. Expanding $G(s) \approx 1 + (s - 1) + \frac{1}{2}\sigma^2 (s - 1)^2$ near $s = 1$ yields **Kolmogorov's algebraic survival law** (1938):
#
# $$1 - q_n = \mathbb{P}(Z_n > 0) \sim \frac{2}{\sigma^2 n} \qquad (n \to \infty).$$
#
# 3. **Supercritical ( $m > 1$ ):** Since $G(0) = p_0 \ge 0$, $G(1) = 1$, and $G'(1) = m > 1$, convexity guarantees a unique root **$q \in [0, 1)$** with $0 \le G'(q) < 1$. Iterates converge linearly as $q - q_n \propto (G'(q))^n$, and by the **Kesten–Stigum theorem** (when $\mathbb{E}[\xi \ln^+ \xi] < \infty$ ), the normalized population martingale $W_n = Z_n / m^n$ converges almost surely to a random variable $W$ that is strictly positive on the survival event $\{Z_n > 0 \text{ for all } n\}$ (probability $1 - q$ ).
# %%
from scipy import special as ssp

from engstoch import walks as wk


# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# When $m > 1$ is well above unity, Newton's method applied to $f(s) = G(s) - s = 0$ from $s_0 = 0$ converges quadratically in a handful of iterations because $f(0) = p_0 > 0$, $f'(s) = G'(s) - 1 < 0$ on $[0, q]$, and $f''(s) = G''(s) \ge 0$ guarantees monotone global convergence from below without overshooting $q$. Below we implement both PGF fixed-point iteration and monotone Newton iteration from scratch in pure NumPy and verify them against closed-form Lambert $W$ and geometric roots as well as `engstoch.walks`.
# %%
def extinction_solvers_numpy(G, dG, tol: float = 1e-14, max_fp: int = 5000) -> dict:
    """Compare PGF fixed-point iteration q_{n+1} = G(q_n) against monotone Newton from s_0 = 0."""
    q_fp = 0.0
    fp_iters = max_fp
    for n_step in range(1, max_fp + 1):
        q_next = float(G(q_fp))
        if abs(q_next - q_fp) < tol:
            q_fp = q_next
            fp_iters = n_step
            break
        q_fp = q_next

    q_newt = 0.0
    newt_iters = 0
    for k_step in range(1, 100):
        f_val = float(G(q_newt) - q_newt)
        df_val = float(dG(q_newt) - 1.0)
        if abs(df_val) < 1e-15:
            break
        step = f_val / df_val
        q_newt = min(1.0, max(0.0, q_newt - step))
        newt_iters = k_step
        if abs(step) < tol:
            break
    return {"q_fp": q_fp, "fp_iters": fp_iters, "q_newton": q_newt, "newton_iters": newt_iters}


m_sup = 1.5
res_pois = extinction_solvers_numpy(
    G=lambda s: np.exp(m_sup * (s - 1.0)),
    dG=lambda s: m_sup * np.exp(m_sup * (s - 1.0)),
)
q_lambertw = float(-ssp.lambertw(-m_sup * math.exp(-m_sup)).real / m_sup)
lib_pois = wk.extinction_probability(wk.pgf_poisson(m_sup), tol=1e-14)

p_geo = 0.4  # mean (1 - p)/p = 1.5, closed-form extinction p / (1 - p) = 2/3
res_geo = extinction_solvers_numpy(
    G=lambda s: p_geo / (1.0 - (1.0 - p_geo) * s),
    dG=lambda s: p_geo * (1.0 - p_geo) / ((1.0 - (1.0 - p_geo) * s) ** 2),
)
lib_geo = wk.extinction_probability(wk.pgf_geometric(p_geo), tol=1e-14)

assert abs(res_pois["q_newton"] - q_lambertw) < 1e-15
assert abs(res_pois["q_fp"] - lib_pois["q"]) < 1e-13
assert res_pois["newton_iters"] <= 8 and res_pois["fp_iters"] > 45
assert abs(res_geo["q_newton"] - 2.0 / 3.0) < 1e-15 and abs(lib_geo["q"] - 2.0 / 3.0) < 1e-12

print(
    f"Poisson(1.5): Newton q = {res_pois['q_newton']:.12f} ({res_pois['newton_iters']} steps) vs "
    f"fixed-point ({res_pois['fp_iters']} steps) vs Lambert-W {q_lambertw:.12f}"
)

# %% [markdown]
# > **Numerical Watch-Out — Critical Slowing Down and Premature Tolerance Termination at $m = 1$:**
# > At criticality ( $m = 1$, $\sigma^2 > 0$ ), $q = 1$ is a *double root* of $G(s) - s = 0$ because $G(1) = 1$ and $G'(1) = 1$. Expanding around $s = 1$ gives
# >
# > $$q_{n+1} - q_n = G(q_n) - q_n \approx \frac{\sigma^2}{2}(1 - q_n)^2.$$
# >
# > Consequently, terminating fixed-point iteration when $\lvert q_{n+1} - q_n \rvert < \tau$ halts as soon as the true survival error satisfies $1 - q_n \approx \sqrt{2\tau / \sigma^2}$ — **square-root loss of accuracy**. At $\tau = 10^{-8}$ for $\mathrm{Poisson}(1.0)$ ( $\sigma^2 = 1$ ), iteration stops after $14{,}138$ steps with true error $1 - q_n \approx 1.414 \times 10^{-4}$ (four orders of magnitude worse than $\tau$ ), and at $\tau = 10^{-14}$ it requires $\approx 1.4 \times 10^7$ iterations (exhausting `max_iter = 1_000_000` with `converged == False`). Even Newton's method degrades from quadratic to linear convergence with factor $1/2$ per step at a double root. Always test $m = G'(1) \le 1$ analytically (`q = 1.0`) when ultimate extinction is desired, reserving PGF iteration at $m = 1$ for finite-generation survival $1 - q_n$.
# %%
off_crit = wk.pgf_poisson(1.0)
watch_crit_rows = []
for tau in (1e-4, 1e-6, 1e-8, 1e-10):
    fp_res = wk.extinction_probability(off_crit, tol=tau, max_iter=2_000_000)
    true_err = 1.0 - fp_res["q"]
    asym_err = math.sqrt(2.0 * tau / off_crit["var"])
    watch_crit_rows.append([tau, fp_res["iterations"], true_err, asym_err, true_err / tau])

table(
    watch_crit_rows,
    ["Stop tol tau", "Iterations n", "True Error 1 - q_n", "Asymptotic sqrt(2*tau)", "Error / tau"],
    fmt="%.4e",
)

res_strict = wk.extinction_probability(off_crit, tol=1e-14, max_iter=50_000)
assert not res_strict["converged"]
assert watch_crit_rows[2][2] > 1e4 * 1e-8

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# ### Subcritical, Critical, and Supercritical Regimes
#
# Using `engstoch.walks`, we compare PGF curves $G(s)$ and finite-generation survival probabilities $\mathbb{P}(Z_n > 0) = 1 - q_n$ across subcritical ( $m = 0.70$ ), critical ( $m = 1.00$ ), and supercritical ( $m = 1.50, 2.50$ ) Poisson branching processes, confirming exponential decay for $m < 1$, Kolmogorov's $2 / (\sigma^2 n)$ power law for $m = 1$, and convergence to a strictly positive survival plateau $1 - q > 0$ for $m > 1$.
# %%
s_grid = np.linspace(0.0, 1.0, 400)
m_regimes = [0.7, 1.0, 1.5, 2.5]
n_max_surv = 400
n_gens = np.arange(1, n_max_surv + 1)

surv_curves = {}
for m_val in m_regimes:
    qn_arr = wk.extinction_by_generation(wk.pgf_poisson(m_val), n_max_surv)
    surv_curves[m_val] = 1.0 - qn_arr[1:]

# Verify Kolmogorov asymptotic 2 / (sigma^2 n) at n = 400 for m = 1.0 (sigma^2 = 1)
kolm_400 = 2.0 / 400.0
assert abs(surv_curves[1.0][-1] / kolm_400 - 1.0) < 0.02
assert abs(wk.total_progeny_mean(wk.pgf_poisson(0.7)) - 1.0 / 0.3) < 1e-12

fig, axes = figure(1, 2, width=6.8, height=3.0)

ax = axes[0]
ax.plot(s_grid, s_grid, "--", color="#555555", lw=1.1, label="Diagonal $y = s$")
for m_val, col in zip(m_regimes, palette(4)):
    off_m = wk.pgf_poisson(m_val)
    q_star = 1.0 if m_val <= 1.0 else wk.extinction_probability(off_m)["q"]
    ax.plot(s_grid, off_m["G"](s_grid), color=col, lw=1.6, label=f"$m = {m_val:.1f}$ ($q = {q_star:.3f}$)")
    ax.plot(q_star, q_star, "o", color=col, ms=5.2, mec="#222222", mew=0.8)
ax.set_xlim(0.0, 1.02)
ax.set_ylim(0.0, 1.13)
ax.set_xlabel("Dummy variable $s$ (dimensionless)")
ax.set_ylabel("Offspring PGF $G(s)$")
ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.88), fontsize=7.4)
panel_label(ax, "(a)")

ax = axes[1]
ax.loglog(n_gens, surv_curves[2.5], color= palette(4)[3], lw=1.6, label="$m = 2.5$ (supercritical)")
ax.loglog(n_gens, surv_curves[1.5], color=palette(4)[2], lw=1.6, label="$m = 1.5$ (supercritical)")
ax.loglog(n_gens, surv_curves[1.0], color=palette(4)[1], lw=1.7, label="$m = 1.0$ (critical)")
ax.loglog(n_gens, 2.0 / n_gens, ":", color="#222222", lw=1.3, label=r"Kolmogorov $2/(\sigma^2 n)$")
ax.loglog(n_gens[:35], surv_curves[0.7][:35], color=palette(4)[0], lw=1.6, label="$m = 0.7$ (subcritical)")
slope_triangle(ax, x0=35.0, y0=0.042, slope=-1.0, width_decades=0.5, label=r"$n^{-1}$", above=False)
ax.set_xlim(1, n_max_surv)
ax.set_ylim(1e-6, 3.8)
ax.set_xlabel("Generation $n$ (epochs)")
ax.set_ylabel(r"Survival probability $\mathbb{P}(Z_n > 0)$")
ax.legend(loc="lower left", fontsize=7.1)
panel_label(ax, "(b)", x=0.88, y=0.95)

show_figure(fig, "ch08_pgf_and_regimes")

# %% [markdown]
# ### Lineage Bifurcation and the Effect of Offspring Variance at Fixed Mean
#
# Next we simulate $4{,}000$ independent $\mathrm{Poisson}(1.3)$ lineages over 15 generations to verify exact moment growth $\mathbb{E}[Z_n] = m^n$ and $\operatorname{Var}(Z_n) = \sigma^2 m^{n-1}(m^n - 1)/(m - 1)$, and then compare four distinct offspring distributions that all share identical mean $m = 1.2$:
# 1. $\mathrm{Geometric}(p = 1 / 2.2)$ ( $\sigma^2 = 2.64$ ),
# 2. $\mathrm{Poisson}(1.2)$ ( $\sigma^2 = 1.20$ ),
# 3. Binary $\{0, 2\}$ with probabilities $[0.4, 0.0, 0.6]$ ( $\sigma^2 = 0.96$ ), and
# 4. Shifted binary $\{1, 2\}$ with probabilities $[0.0, 0.8, 0.2]$ ( $\sigma^2 = 0.16, p_0 = 0$ ).
# %%
m_lin = 1.3
off_lin = wk.pgf_poisson(m_lin)
n_horizon = 15
n_ens = 4000
paths_gw = np.array([
    wk.simulate_galton_watson(lambda k, r: r.poisson(m_lin, k), n_horizon, R(8000 + idx), cap=50_000)
    for idx in range(n_ens)
])

mom_exact = [wk.generation_moments(off_lin, g_idx) for g_idx in range(n_horizon + 1)]
for g_check in (4, 8, 12):
    emp_m = float(paths_gw[:, g_check].mean())
    emp_v = float(paths_gw[:, g_check].var())
    assert abs(emp_m - mom_exact[g_check]["mean"]) / mom_exact[g_check]["mean"] < 0.06
    assert abs(emp_v - mom_exact[g_check]["var"]) / mom_exact[g_check]["var"] < 0.12

# Four offspring laws with identical mean m = 1.2
laws_12 = [
    ("Geometric (m = 1.2)", wk.pgf_geometric(1.0 / 2.2)),
    ("Poisson (m = 1.2)", wk.pgf_poisson(1.2)),
    ("Binary {0, 2} (m = 1.2)", wk.pgf_discrete([0.4, 0.0, 0.6])),
    ("Binary {1, 2} (m = 1.2)", wk.pgf_discrete([0.0, 0.8, 0.2])),
]
var_rows = []
for lbl, off_obj in laws_12:
    ext = wk.extinction_probability(off_obj, tol=1e-13)
    assert abs(off_obj["mean"] - 1.2) < 1e-12
    var_rows.append([lbl, off_obj["mean"], off_obj["var"], float(off_obj["pmf"](0)), ext["q"], ext["iterations"]])

table(var_rows, ["Offspring Law", "Mean m", "Variance sigma^2", "p_0 = P(xi=0)", "Extinction q", "PGF Iters"], fmt="%.4f")
assert var_rows[0][4] > var_rows[1][4] > var_rows[2][4] > var_rows[3][4] == 0.0

fig, axes = figure(1, 2, width=6.8, height=3.0)

ax = axes[0]
gen_axis = np.arange(n_horizon + 1)
for k_p in range(45):
    survived = paths_gw[k_p, -1] > 0
    col_p = COLORS["sky"] if survived else COLORS["salmon"]
    ax.semilogy(gen_axis, np.maximum(paths_gw[k_p], 0.55), color=col_p, lw=0.85, alpha=0.7)
ax.plot([], [], color=COLORS["sky"], lw=1.4, label="Surviving lineages")
ax.plot([], [], color=COLORS["salmon"], lw=1.4, label="Extinct lineages")
exact_means = np.array([m_d["mean"] for m_d in mom_exact])
ax.semilogy(gen_axis, exact_means, "-", color=COLORS["cobalt"], lw=1.9, label=r"Exact $\mathbb{E}[Z_n] = 1.3^n$")
ax.semilogy(gen_axis, paths_gw.mean(axis=0), "o", color="#111111", ms=3.8, label="MC ensemble mean")
ax.set_xlim(0, n_horizon)
ax.set_ylim(0.45, 950)
ax.set_xlabel("Generation $n$ (epochs)")
ax.set_ylabel("Population size $Z_n$ (individuals)")
ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.88), fontsize=7.4)
panel_label(ax, "(a)")

ax = axes[1]
gen_ext = np.arange(0, 31)
for (lbl, off_obj), col in zip(laws_12, palette(4)):
    qn_curve = wk.extinction_by_generation(off_obj, 30)
    q_lim = wk.extinction_probability(off_obj)["q"]
    ax.plot(gen_ext, qn_curve, "o-", color=col, lw=1.4, ms=3.0, label=f"{lbl.split(' (')[0]} ($q={q_lim:.2f}$)")
ax.set_xlim(0, 30)
ax.set_ylim(-0.04, 0.95)
ax.set_xlabel("Generation $n$ (epochs)")
ax.set_ylabel(r"Extinction probability $q_n = \mathbb{P}(Z_n = 0)$")
ax.legend(loc="center right", fontsize=7.4)
panel_label(ax, "(b)")

show_figure(fig, "ch08_lineages_and_variance")

# %% [markdown]
# ### How to Read the Figures
#
# - **Figure `ch08_pgf_and_regimes`:** Panel **(a)** plots exact PGFs $G(s) = e^{m(s-1)}$ (Tier 1) against the $45^{\circ}$ line; subcritical and critical curves meet $y = s$ only at $q = 1$ (with tangency at $m = 1$ ), whereas supercritical curves intersect at an interior root $q < 1$. Panel **(b)** plots exact survival iterates $1 - q_n$ on log-log axes (Tier 1), contrasting exponential decay ( $m = 0.7$ ), the $n^{-1}$ Kolmogorov power law $2 / (\sigma^2 n)$ ( $m = 1.0$ ), and supercritical plateaus $1 - q$ ( $m = 1.5, 2.5$ ).
# - **Figure `ch08_lineages_and_variance`:** Panel **(a)** overlays 45 individual Monte Carlo trajectories (Tier 3; clipped at $0.55$ on the log axis to display absorption at $Z_n = 0$ ) and the 4,000-path ensemble average onto exact exponential mean growth $1.3^n$ (Tier 1), showing early bifurcation into rapid extinction or geometric expansion. Panel **(b)** compares exact PGF iterates $q_n$ across four laws sharing $m = 1.2$ (Tier 1): raising variance from $0.16$ to $2.64$ lifts ultimate extinction from $0$ to $5/6 \approx 0.833$.
#
# ## 5. Summary and Self-Check Questions
#
# - **PGF composition and moments:** $G_n(s) = G(G_{n-1}(s))$ encodes the full distribution of $Z_n$, yielding $\mathbb{E}[Z_n] = m^n$ and $\operatorname{Var}(Z_n) = \sigma^2 m^{n-1}(m^n - 1)/(m - 1)$ (or $n\sigma^2$ at $m = 1$ ).
# - **Criticality trichotomy:** Ultimate extinction $q$ is the smallest root of $G(s) = s$ in $[0, 1]$: $q = 1$ with exponential decay when $m < 1$; $q = 1$ with algebraic survival $1 - q_n \sim 2 / (\sigma^2 n)$ and infinite mean progeny when $m = 1$; and $q < 1$ when $m > 1$.
# - **Variance and numerical conditioning:** Higher offspring variance at fixed $m > 1$ increases extinction probability $q$; at criticality $m = 1$, $G'(1) = 1$ causes fixed-point iteration tolerances $\tau$ to leave $O(\sqrt{\tau})$ survival error.
#
# ### Self-Check Questions
#
# 1. **Question:** Two supercritical pathogens both have mean reproduction number $R_0 = m = 1.5$, but Pathogen A has Poisson offspring ( $\sigma^2 = 1.5$ ) while Pathogen B has Geometric offspring ( $\sigma^2 = 3.75$ ). Which pathogen is more likely to die out from a single introduced case?
#    **Answer:** Pathogen B (Geometric) is much more likely to die out: its extinction probability is $q = p / (1 - p) = 1 / m = 2 / 3 \approx 0.667$, compared with $q \approx 0.417$ for Poisson$(1.5)$, because higher dispersion assigns greater probability mass $p_0 = 0.40$ (vs $e^{-1.5} \approx 0.223$ ) to leaving zero secondary cases.
# 2. **Question:** At criticality ( $m = 1, \sigma^2 = 1$ ), $\mathbb{E}[Z_n] = 1$ for every generation $n$, yet $\mathbb{P}(Z_n = 0) \to 1$. How can the mean remain $1$ while almost all lineages are extinct?
#    **Answer:** At generation $n$, only a fraction $\mathbb{P}(Z_n > 0) \sim 2 / n$ of lineages survive, and conditioned on survival their population size scales proportionally to $n$ (converging after rescaling $Z_n / n$ to an exponential distribution of mean $1/2$ ), so $(2 / n) \times (n / 2) = 1$.
# 3. **Question:** Why does a branching process with $p_0 = 0$ always have extinction probability $q = 0$?
#    **Answer:** If $p_0 = \mathbb{P}(\xi = 0) = 0$, every individual produces at least one offspring, so $Z_n \ge Z_0 = 1$ for all $n \ge 0$ and $G(0) = p_0 = 0$, making $q = 0$ the smallest fixed point of $G(s) = s$.
#
# ## 6. Exercises
#
# 1. **Superspreading and Negative-Binomial Extinction:** Early epidemic transmission is frequently modelled by a negative-binomial offspring distribution with mean $R_0 = 2.5$, dispersion parameter $k > 0$, variance $R_0 + R_0^2 / k$, and PGF $G_k(s) = \bigl(1 + (R_0 / k)(1 - s)\bigr)^{-k}$. Compute the single-introduction extinction probability $q(k)$ and major-outbreak probability $1 - q(k)$ for $k \in \{0.1, 0.5, 1.0, 10.0\}$ and in the Poisson limit $k \to \infty$, and plot $q(k)$ across $k \in [0.05, 50]$.
# 2. **Kolmogorov's Critical Survival Asymptotics:** For the critical $\mathrm{Poisson}(1.0)$ branching process ( $\sigma^2 = 1$ ), compute $1 - q_n = \mathbb{P}(Z_n > 0)$ for $n \in \{10, 30, 100, 300, 1000, 3000\}$ by exact PGF iteration, evaluate the scaled ratio $\frac{1}{2} \sigma^2 n (1 - q_n)$, and verify monotonic convergence toward $1$ with $O(\ln n / n)$ second-order correction.
# 3. **Implement It Yourself — Total Progeny and the Borel Distribution:** For a subcritical $\mathrm{Poisson}(m)$ branching process ( $m = 0.8$ ), the total progeny $T = \sum_{n=0}^{\infty} Z_n$ follows the exact **Borel law**:
#
#    $$\mathbb{P}(T = k) = \frac{e^{-m k} (m k)^{k - 1}}{\Gamma(k + 1)}, \qquad k = 1, 2, \dots$$
#
#    Simulate $20{,}000$ independent Galton–Watson trees to absorption, verify that the sample mean agrees with $1 / (1 - m) = 5$, and test the empirical PMF on $k = 1 \dots 15$ against the Borel formula computed in log-gamma space (`math.lgamma`).
#
# [Worked Solutions · 08](../solutions/08_solutions.ipynb)
