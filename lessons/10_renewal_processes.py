# %% [markdown]
# # 10 — Renewal Processes
#
# When the exponential inter-arrival times of a Poisson process are replaced by arbitrary positive, independent, and identically distributed lifetimes, the counting process becomes a **renewal process**. Component replacements in reliability engineering, scheduled vehicle headways with random delays, and regenerative cycles in discrete-event simulations all follow renewal laws. Once memorylessness is lost, the age of the active interval governs future hazard rates, giving rise to the Volterra renewal equation, the inspection paradox of length-biased sampling, the renewal-reward theorem for preventive maintenance optimization, and distribution-insensitive asymptotic availability.
#
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
# - Formulate the Volterra renewal integral equation $m(t) = F(t) + \int_0^t m(t - s) dF(s)$ and verify second-order $O(h^2)$ convergence of the implicit midpoint Riemann–Stieltjes solver against closed-form Erlang benchmarks.
# - Quantify the inspection paradox — length-biased interval expectations $\mathbb{E}[X^2]/\mathbb{E}[X]$ and the stationary residual-life distribution $F_e(x)$ — and diagnose finite-horizon censoring bias in heavy-tailed decreasing-failure-rate regimes.
# - Apply the renewal-reward theorem to optimize preventive age-replacement thresholds $T^{\ast}$ under increasing-failure-rate wear-out laws and prove why preventive replacement cannot lower cost under memoryless or decreasing-failure-rate hazards.
# - Compute transient and steady-state point availability $A(t)$ for alternating renewal systems and verify long-run insensitivity to up-time and down-time distributions with fixed means.
#
# **Prerequisites:** Chapter 09 (Poisson processes and exponential memorylessness). Primary references: Cox, *Renewal Theory* (1962); Ross, *Stochastic Processes* (1996, Ch. 3).
#
# | Symbol | Meaning | Domain / Units |
# | :--- | :--- | :--- |
# | $X_i$ | Inter-renewal lifetime of cycle $i$ with CDF $F(x)$ and survival $\bar{F}(x) = 1 - F(x)$ | $(0, \infty)$, time units |
# | $\mu, \sigma^2, c_v$ | Mean $\mathbb{E}[X]$, variance $\operatorname{Var}(X)$, and coefficient of variation $\sigma / \mu$ | $\mu > 0$, $\sigma^2 \ge 0$, $c_v \ge 0$ (-) |
# | $S_n, N(t)$ | Renewal epoch $S_n = \sum_{i=1}^n X_i$ and renewal count $\max\{n \ge 0 : S_n \le t\}$ | $S_n \ge 0$ (time), $N(t) \in \{0, 1, \dots\}$ (-) |
# | $m(t)$ | Renewal function $\mathbb{E}[N(t)]$ | $[0, \infty)$ (-) |
# | $A(t), R(t), L(t)$ | Age $t - S_{N(t)}$, residual life $S_{N(t)+1} - t$, and straddling length $A(t) + R(t)$ | $[0, \infty)$, time units |
# | $F_e(x)$ | Equilibrium (stationary residual-life) CDF $\mu^{-1} \int_0^x \bar{F}(s) ds$ | $[0, 1]$ (-) |
# | $c_p, c_f, T^{\ast}$ | Planned replacement cost, failure replacement cost, and optimal replacement age | $0 < c_p < c_f$ (cost), $T^{\ast} > 0$ (time) |
#
# ## 2. Physical Principles and Probabilistic Formulation
#
# ### The Renewal Equation and Second-Order Asymptotics
# Let $\{X_i\}_{i \ge 1}$ be i.i.d. positive lifetimes with distribution $F$, finite mean $\mu = \mathbb{E}[X_1] > 0$, and variance $\sigma^2 = \operatorname{Var}(X_1) < \infty$. Conditioning on the epoch $X_1 = s$ of the first renewal yields the linear Volterra integral equation of the second kind for $m(t) = \mathbb{E}[N(t)]$:
#
# $$
# m(t) = F(t) + \int_0^t m(t - s) dF(s), \qquad t \ge 0.
# $$
#
# For a Poisson process with rate $\lambda$, $F(t) = 1 - e^{-\lambda t}$ and $m(t) = \lambda t$ for all $t \ge 0$. For $\text{Erlang}(2, \lambda)$ inter-renewals (every second arrival of a Poisson stream with rate $\lambda$, so $F(t) = 1 - (1 + \lambda t)e^{-\lambda t}$ and $\mu = 2/\lambda$ ), Laplace inversion gives the exact closed form:
#
# $$
# m_{\text{Erlang-2}}(t) = \frac{\lambda t}{2} - \frac{1 - e^{-2\lambda t}}{4}.
# $$
#
# For non-lattice distributions $F$, the elementary renewal theorem states $m(t)/t \to 1/\mu$ as $t \to \infty$, while Blackwell's theorem and Smith's key renewal theorem give the second-order affine asymptote:
#
# $$
# m(t) = \frac{t}{\mu} + \frac{\sigma^2 - \mu^2}{2\mu^2} + o(1) = \frac{t}{\mu} + \frac{c_v^2 - 1}{2} + o(1), \qquad t \to \infty.
# $$
#
# Lifetimes more regular than exponential ( $c_v < 1$, such as Erlang-2 with $c_v^2 = 1/2$ ) produce a negative intercept $(c_v^2 - 1)/2 < 0$, whereas overdispersed lifetimes ( $c_v > 1$ ) shift $m(t)$ above $t/\mu$.
#
# ### Length-Biased Sampling and the Inspection Paradox
# An observer inspecting the process at a large fixed time $t$ lands in an interval of length $x$ with probability proportional to $x dF(x)$ rather than $dF(x)$. Consequently, the stationary straddling interval $L_{\infty}$ and residual life $R_{\infty}$ satisfy:
#
# $$
# \mathbb{E}[L_{\infty}] = \frac{\mathbb{E}[X^2]}{\mathbb{E}[X]} = \mu (1 + c_v^2) \ge \mu, \qquad F_e(x) = \lim_{t \to \infty} \mathbb{P}(R(t) \le x) = \frac{1}{\mu} \int_0^x \bigl(1 - F(s)\bigr) ds, \qquad \mathbb{E}[R_{\infty}] = \frac{\mathbb{E}[X^2]}{2\mathbb{E}[X]}.
# $$
#
# ### Renewal-Reward Maintenance and Alternating Availability
# If each renewal cycle $i$ incurs a reward or cost $R_i$ with $\mathbb{E}[\lvert R_1 \rvert] < \infty$, the renewal-reward theorem ensures almost surely and in expectation that the long-run cost rate is $\mathbb{E}[R_1] / \mathbb{E}[X_1]$. Under an **age-replacement policy** that replaces a component at planned age $T$ (with cost $c_p$ ) or upon failure (with cost $c_f > c_p$ ), whichever occurs first, the cycle length is $\min(X, T)$ with mean $\int_0^T \bar{F}(s) ds$, giving:
#
# $$
# c(T) = \frac{c_p \bar{F}(T) + c_f F(T)}{\int_0^T \bar{F}(s) ds}.
# $$
#
# Similarly, for an alternating renewal system cycling between up-times $U_i$ and down-times $D_i$, treating $U_i$ as the cycle reward over cycle length $U_i + D_i$ yields the distribution-insensitive steady-state availability:
#
# $$
# A_{\infty} = \lim_{t \to \infty} \mathbb{P}(\text{system up at } t) = \frac{\mathbb{E}[U]}{\mathbb{E}[U] + \mathbb{E}[D]}.
# $$
#
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# To solve $m(t) = F(t) + \int_0^t m(t - s) dF(s)$ on a uniform grid $t_k = k h$ ( $k = 0, \dots, n$, $h = T/n$ ), `engstoch.renewal.renewal_function` partitions $[0, t_k]$ into cells $[t_{j-1}, t_j]$ with probability increments $\Delta F_j = F(t_j) - F(t_{j-1})$ and approximates $m(t_k - s)$ by its cell midpoint average $\frac{1}{2}(m_{k - j + 1} + m_{k - j})$:
#
# $$
# m_k = F_k + \frac{1}{2} \Delta F_1 (m_k + m_{k-1}) + \frac{1}{2} \sum_{j=2}^{k} \Delta F_j (m_{k-j+1} + m_{k-j}) \implies m_k = \frac{F_k + \frac{1}{2}\Delta F_1 m_{k-1} + \frac{1}{2}\sum_{j=2}^{k} \Delta F_j (m_{k-j+1} + m_{k-j})}{1 - \frac{1}{2}\Delta F_1}.
# $$
#
# **Numerical Watch-Out (Implicit Midpoint vs Naive Explicit Left-Endpoint Discretization):** Notice that $m_k$ appears on both sides of the $j = 1$ cell because $t_k - s \to t_k$ as $s \to 0^{+}$. Moving $\frac{1}{2}\Delta F_1 m_k$ to the left-hand side makes the triangular recursion implicit in the diagonal weight $1 - \frac{1}{2}\Delta F_1$ and preserves second-order $O(h^2)$ accuracy. A naive explicit left-endpoint rule $m_k^{\text{left}} = F_k + \sum_{j=1}^k \Delta F_j m_{k-j}$ replaces $m(t_k - s)$ by its right-cell value $m_{k-j}$, dropping to first-order $O(h)$ accuracy with a systematic downward bias.

# %%
from engstoch import renewal as rn


def solve_renewal_midpoint(cdf, t_end: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    """From-scratch second-order Riemann-Stieltjes midpoint solver for m = F + F * m."""
    h = t_end / n
    t = np.arange(n + 1, dtype=float) * h
    F = np.asarray(cdf(t), dtype=float)
    dF = np.diff(F)
    m = np.zeros(n + 1, dtype=float)
    for k in range(1, n + 1):
        # At j = 1, upper[0] is m[k] (still 0.0) and is moved to the denominator 1 - 0.5 * dF[0]
        upper = m[k:0:-1]
        lower = m[k - 1 :: -1]
        rhs = F[k] + 0.5 * float(np.dot(dF[:k], upper + lower))
        m[k] = rhs / (1.0 - 0.5 * dF[0])
    return t, m


def solve_renewal_left_explicit(cdf, t_end: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Watch-out comparison: naive explicit rule m_k = F_k + sum_{j=1..k} dF_j m_{k-j} (only O(h))."""
    h = t_end / n
    t = np.arange(n + 1, dtype=float) * h
    F = np.asarray(cdf(t), dtype=float)
    dF = np.diff(F)
    m = np.zeros(n + 1, dtype=float)
    for k in range(1, n + 1):
        m[k] = F[k] + float(np.dot(dF[:k], m[k - 1 :: -1]))
    return t, m


lam_e2, t_horizon = 2.0, 5.0
erlang2_cdf = lambda x: 1.0 - np.exp(-lam_e2 * np.asarray(x)) * (1.0 + lam_e2 * np.asarray(x))

t_chk, m_scratch = solve_renewal_midpoint(erlang2_cdf, t_horizon, 400)
_, m_lib = rn.renewal_function(erlang2_cdf, t_horizon, 400)
assert np.max(np.abs(m_scratch - m_lib)) < 1e-14, "From-scratch solver must match engstoch.renewal.renewal_function"

grids = [50, 100, 200, 400, 800, 1600]
hs, err_mid, err_left = [], [], []
conv_rows = []
for n_g in grids:
    tg, mg_mid = rn.renewal_function(erlang2_cdf, t_horizon, n_g)
    _, mg_left = solve_renewal_left_explicit(erlang2_cdf, t_horizon, n_g)
    exact = rn.renewal_function_erlang2(tg, lam_e2)
    e_m = float(np.max(np.abs(mg_mid - exact)))
    e_l = float(np.max(np.abs(mg_left - exact)))
    hs.append(t_horizon / n_g)
    err_mid.append(e_m)
    err_left.append(e_l)
    conv_rows.append((n_g, t_horizon / n_g, e_m, e_l, e_l / e_m))

slope_mid = float(np.polyfit(np.log(hs), np.log(err_mid), 1)[0])
slope_left = float(np.polyfit(np.log(hs), np.log(err_left), 1)[0])
assert 1.98 < slope_mid < 2.02, f"Expected second-order convergence ~2.0, got {slope_mid:.4f}"
assert 0.95 < slope_left < 1.05, f"Expected first-order watch-out slope ~1.0, got {slope_left:.4f}"

table(conv_rows, ["grid n", "step h", "L_inf err (midpoint)", "L_inf err (explicit left)", "error ratio"], fmt="%.4g")
print(f"Observed convergence order: midpoint = {slope_mid:.3f} (O(h^2)), explicit left = {slope_left:.3f} (O(h))")

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# We now combine `engstoch.renewal` across four core engineering analyses:
# 1. **Renewal Function & Grid Refinement (`Figure 10.1`):** Solving $m(t)$ for $\text{Weibull}(k = 2, \eta = 1)$ wear-out lifetimes against $3{,}000$ Monte Carlo trajectories and Smith's second-order asymptote, paired with the log-log Riemann–Stieltjes grid-refinement verification on $\text{Erlang}(2, 2)$.
# 2. **Inspection Paradox Across Variability Regimes:** Tabulating simulated vs exact length-biased intervals $\mathbb{E}[X^2]/\mathbb{E}[X]$ and mean residual lives $\mathbb{E}[X^2]/(2\mathbb{E}[X])$ across deterministic-like, IFR, memoryless, and heavy-tailed lifetimes.
# 3. **Age Replacement & Alternating Availability (`Figure 10.2`):** Optimizing planned replacement ages $T^{\ast}$ for $\text{Weibull}(3, 10)$ components at failure-to-preventive cost ratios $c_f / c_p \in \{2, 5, 20\}$ (contrasted against memoryless exponential lifetimes where $c(T)$ decreases monotonically), and comparing transient point availability $A(t)$ for exponential versus Erlang-3 alternating up/down cycles sharing identical means.

# %%
# 1. Weibull(2, 1) renewal function and Monte Carlo ensemble + Erlang-2 convergence figure
wm_w2 = rn.weibull_moments(2.0, 1.0)
weib2_cdf = lambda x: 1.0 - np.exp(-(np.asarray(x, dtype=float) ** 2))
t_w2, m_w2 = rn.renewal_function(weib2_cdf, 8.0, 2000)

sim_t = np.linspace(0.5, 8.0, 16)
n_mc = 3000
rng_mc = R(1001)
counts_mc = np.empty((n_mc, len(sim_t)), dtype=int)
for i in range(n_mc):
    ep = rn.simulate(lambda n, r: r.weibull(2.0, n), 8.2, rng_mc)
    counts_mc[i] = np.searchsorted(ep, sim_t, side="right")
mc_mean = counts_mc.mean(axis=0)
mc_se = counts_mc.std(axis=0, ddof=1) / math.sqrt(n_mc)

asym_w2 = rn.asymptote(t_w2, wm_w2["mean"], wm_w2["var"])
assert abs(float(m_w2[-1] - asym_w2[-1])) < 1e-3, "Weibull(2, 1) m(t) must approach second-order asymptote by t = 8"
assert np.max(np.abs(mc_mean - np.interp(sim_t, t_w2, m_w2))) < 3.5 * float(np.max(mc_se))

fig, axes = figure(1, 2, width=6.8, height=3.1)
cols = palette(4)

ax = axes[0]
ax.plot(t_w2, m_w2, color=cols[0], lw=1.8, label="Volterra solver $m(t)$")
ax.plot(sim_t, mc_mean, "o", color=cols[3], ms=4.0, label="MC mean ($3000$ paths)")
ax.plot(t_w2, t_w2 / wm_w2["mean"], ":", color=cols[1], lw=1.4, label=r"Elementary ray $t / \mu$")
ax.plot(t_w2, asym_w2, "--", color="#333333", lw=1.3, label="Second-order asymptote")
ax.set_xlabel("Time $t$ (lifetime units)")
ax.set_ylabel(r"Expected renewals $m(t) = \mathbb{E}[N(t)]$ (-)")
ax.set_xlim(0.0, 8.0)
ax.set_ylim(0.0, 9.5)
ax.legend(loc="lower right", fontsize=7.8)
panel_label(ax, "(a)")

ax = axes[1]
ax.loglog(hs, err_mid, "o-", color=cols[0], lw=1.6, ms=4.5, label="Implicit midpoint (renewal_function)")
ax.loglog(hs, err_left, "s--", color=cols[3], lw=1.5, ms=4.2, label="Naive explicit left-endpoint")
slope_triangle(ax, hs[3], err_mid[3] * 0.45, 2.0, width_decades=0.45, label=r"$O(h^2)$", above=False)
slope_triangle(ax, hs[3], err_left[3] * 1.45, 1.0, width_decades=0.45, label=r"$O(h)$", above=True)
ax.set_xlabel("Grid step size $h = T / n$ (time units)")
ax.set_ylabel(r"Max error $\max_{0 \leq t \leq 5} |m_h(t) - m(t)|$ (-)")
ax.legend(loc="lower right", fontsize=7.6)
panel_label(ax, "(b)")

show_figure(fig, "ch10_renewal_convergence")

# %%
# 2. Inspection paradox verification across four lifetime variability classes (all scaled to E[X] = 1)
insp_specs = [
    ("Uniform(0.5, 1.5)", lambda n, r: r.uniform(0.5, 1.5, n), 1.0, 1.0 + 1.0 / 12.0),
    (
        "Weibull(2, mean=1)",
        lambda n, r: r.weibull(2.0, n) / wm_w2["mean"],
        1.0,
        wm_w2["second_moment"] / (wm_w2["mean"] ** 2),
    ),
    ("Exponential(mean=1)", lambda n, r: r.exponential(1.0, n), 1.0, 2.0),
    (
        "Lognormal(mean=1, cv=1.5)",
        lambda n, r: r.lognormal(-0.5 * math.log(3.25), math.sqrt(math.log(3.25)), n),
        1.0,
        3.25,
    ),
]

insp_rows = []
for idx, (label, samp, mu_x, m2_x) in enumerate(insp_specs):
    obs = rn.inspect(samp, 80.0, 6000, R(2100 + idx))
    l_exact = rn.length_biased_mean(mu_x, m2_x)
    r_exact = rn.mean_residual_life(mu_x, m2_x)
    l_sim = float(obs["length"].mean())
    r_sim = float(obs["residual"].mean())
    l_se = float(obs["length"].std(ddof=1) / math.sqrt(6000))
    assert abs(l_sim - l_exact) < 4.0 * l_se, f"Length-biased mean mismatch for {label}"
    insp_rows.append((label, math.sqrt(m2_x / mu_x**2 - 1.0), l_sim, l_exact, r_sim, r_exact))

table(
    insp_rows,
    ["lifetime law (E[X]=1)", "cv", "E[L] (sim)", "E[X^2]/E[X]", "E[R] (sim)", "E[X^2]/(2E[X])"],
    fmt="%.3f",
)

# %%
# 3. Preventive age-replacement optimization and alternating-renewal availability
shape_pm, scale_pm = 3.0, 10.0
wm_pm = rn.weibull_moments(shape_pm, scale_pm)
surv_weib3 = lambda x: np.exp(-((np.asarray(x, dtype=float) / scale_pm) ** shape_pm))
surv_exp10 = lambda x: np.exp(-np.asarray(x, dtype=float) / scale_pm)
T_grid = np.linspace(1.0, 22.0, 350)

pm_cols = palette(4)
fig, axes = figure(1, 2, width=6.8, height=3.1)

ax = axes[0]
pm_rows = []
for color, cf in zip(pm_cols[:3], (2.0, 5.0, 20.0)):
    opt = rn.optimal_age_replacement(surv_weib3, 1.0, cf, T_grid)
    rtf = cf / wm_pm["mean"]
    saving_pct = 100.0 * (1.0 - opt["cost_rate"] / rtf)
    pm_rows.append((cf, opt["T"], opt["cost_rate"], rtf, saving_pct))
    ax.plot(T_grid, opt["costs"], color=color, lw=1.6, label=f"$c_f = {cf:g}$ ($T^{{\\ast}} = {opt['T']:.1f}$ h)")
    ax.plot(opt["T"], opt["cost_rate"], "o", color=color, ms=4.8)

c_exp = rn.age_replacement_cost(T_grid, surv_exp10, 1.0, 5.0)
assert bool(np.all(np.diff(c_exp) < 0.0)), "Exponential age-replacement cost must strictly decrease with T"
ax.plot(T_grid, c_exp, "--", color="#444444", lw=1.4, label="Exp($10$), $c_f = 5$ (no $T^{\\ast}$)")
ax.set_xlabel("Planned replacement age $T$ (h)")
ax.set_ylabel("Long-run cost rate $c(T)$ (cost / h)")
ax.set_xlim(1.0, 22.0)
ax.set_ylim(0.15, 1.30)
ax.legend(loc="upper right", fontsize=7.5)
panel_label(ax, "(a)", x=0.03, y=0.95)

# Alternating renewal availability: exponential vs Erlang-3 up/down cycles with identical means
lam_fail, mu_rep = 0.1, 0.9  # mean_up = 10 h, mean_down = 10/9 h -> A_inf = 0.9
t_av = np.linspace(0.0, 30.0, 240)
av_exact = rn.availability_exponential(t_av, lam_fail, mu_rep)
av_limit = rn.availability(1.0 / lam_fail, 1.0 / mu_rep)


def simulate_alternating_availability(up_sampler, down_sampler, t_eval, n_paths: int, seed: int) -> np.ndarray:
    rng = R(seed)
    acc = np.zeros(len(t_eval), dtype=float)
    t_max = float(t_eval[-1])
    for _ in range(n_paths):
        t_cur, is_up = 0.0, True
        ts, st = [0.0], [1]
        while t_cur <= t_max:
            t_cur += float(up_sampler(rng) if is_up else down_sampler(rng))
            is_up = not is_up
            ts.append(t_cur)
            st.append(int(is_up))
        idx = np.searchsorted(ts, t_eval, side="right") - 1
        acc += np.asarray(st, dtype=float)[idx]
    return acc / n_paths


av_exp_mc = simulate_alternating_availability(
    lambda g: g.exponential(1.0 / lam_fail), lambda g: g.exponential(1.0 / mu_rep), t_av, 4000, seed=3100
)
av_erl3_mc = simulate_alternating_availability(
    lambda g: g.gamma(3.0, (1.0 / lam_fail) / 3.0), lambda g: g.gamma(3.0, (1.0 / mu_rep) / 3.0), t_av, 4000, seed=3200
)

assert np.max(np.abs(av_exp_mc - av_exact)) < 0.02, "Simulated exponential availability must match closed form"
assert abs(float(av_erl3_mc[-1]) - av_limit) < 0.015, "Erlang-3 availability must converge to the same E[U]/(E[U]+E[D])"

ax = axes[1]
ax.plot(t_av, av_exact, color=pm_cols[0], lw=1.8, label="Exponential exact $A(t)$")
ax.plot(t_av[::10], av_exp_mc[::10], "o", color=pm_cols[0], ms=3.8, label="Exponential MC ($4000$ paths)")
ax.plot(t_av, av_erl3_mc, color=pm_cols[3], lw=1.6, label="Erlang-3 up/down MC (same means)")
ax.axhline(av_limit, ls=":", color="#333333", lw=1.3, label=f"Steady-state $A_{{\\infty}} = {av_limit:.2f}$")
ax.set_xlabel("Time $t$ (h)")
ax.set_ylabel("Point availability $A(t) = \\mathbb{P}(\\mathrm{up\\ at\\ } t)$ (-)")
ax.set_xlim(0.0, 30.0)
ax.set_ylim(0.84, 1.01)
ax.legend(loc="upper right", fontsize=7.4)
panel_label(ax, "(b)", x=0.03, y=0.22)

show_figure(fig, "ch10_maintenance_availability")
table(pm_rows, ["failure cost c_f", "optimal T* (h)", "min cost rate", "run-to-failure rate", "saving (%)"], fmt="%.4g")

# %% [markdown]
# ### How to Read the Figures
#
# - **Figure 10.1 (`ch10_renewal_convergence`):**
#   - *Panel (a) — Independent numerical & Monte Carlo verification (Tier 1):* Compares `renewal.renewal_function` (solid indigo curve) against the $3{,}000$ simulated trajectories sample average (crimson circles), the elementary renewal ray $t/\mu$ (dotted cerulean), and Smith's second-order asymptote $t/\mu + (\sigma^2 - \mu^2)/(2\mu^2)$ (dashed grey) for $\text{Weibull}(2, 1)$ lifetimes. Because $c_v \approx 0.523 < 1$, wear-out regularity suppresses early clumping and keeps $m(t)$ permanently below $t/\mu$ by $(1 - c_v^2)/2 \approx 0.363$.
#   - *Panel (b) — Grid-convergence audit (Tier 1):* Log-log maximum error on $[0, 5]$ against the exact $\text{Erlang}(2, 2)$ closed form as $h = T/n$ shrinks from $0.1$ to $3.125 \times 10^{-3}$. The implicit midpoint Riemann–Stieltjes solver decays with slope $2$ ( $O(h^2)$ ), whereas the explicit left-endpoint discretization stalls at slope $1$ ( $O(h)$ ), costing over two orders of magnitude in accuracy on the finest grid.
# - **Figure 10.2 (`ch10_maintenance_availability`):**
#   - *Panel (a) — Renewal-reward cost optimization:* Plots $c(T)$ from exact quadrature of `renewal.age_replacement_cost` for $\text{Weibull}(3, 10)$ components (solid curves with dots at $T^{\ast}$ ) versus an $\text{Exponential}(10)$ component (dashed grey). Rising hazard ( $k = 3 > 1$ ) creates an interior minimum $T^{\ast}$ that shifts earlier as $c_f / c_p$ increases (saving $67.8\%$ at $c_f = 20$ ), whereas constant hazard ( $k = 1$ ) makes $c(T) = c_f/\mu + c_p / [\mu(1 - e^{-T/\mu})]$ strictly decreasing so run-to-failure ( $T \to \infty$ ) is optimal.
#   - *Panel (b) — Transient vs asymptotic availability:* Contrasts exact exponential availability $A(t) = \frac{\mu}{\lambda + \mu} + \frac{\lambda}{\lambda + \mu} e^{-(\lambda + \mu)t}$ (monotonic decay) against simulated $\text{Erlang}(3)$ up/down cycles with identical means ( $\mathbb{E}[U] = 10\text{ h}$, $\mathbb{E}[D] = 10/9\text{ h}$ ). Regular Erlang-3 up-times hold $A(t)$ near $1$ for the first $5\text{ h}$ before dipping slightly below $0.90$ and converging to the universal renewal-reward limit $A_{\infty} = 0.90$.
#
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
# - Conditioning on the first renewal epoch converts $\mathbb{E}[N(t)]$ into the Volterra equation $m = F + F \ast m$; retaining the implicit diagonal midpoint weight $1 - \frac{1}{2}\Delta F_1$ guarantees $O(h^2)$ grid convergence.
# - Under Smith's key renewal theorem, $m(t) - t/\mu \to (c_v^2 - 1)/2$ and an unscheduled observer samples intervals proportionally to their length, observing mean interval $\mu(1 + c_v^2)$ and mean residual wait $\frac{1}{2}\mu(1 + c_v^2)$.
# - By the renewal-reward theorem, long-run cost and availability rates equal the ratio of single-cycle expectations $\mathbb{E}[R_1]/\mathbb{E}[X_1]$, making steady-state alternating availability $A_{\infty} = \mathbb{E}[U]/(\mathbb{E}[U] + \mathbb{E}[D])$ completely insensitive to higher moments.
#
# ### Self-Check Questions
# 1. **Why can the mean residual waiting time $\mathbb{E}[R_{\infty}]$ exceed the full mean inter-arrival gap $\mu$?**
#    *Answer:* Because $\mathbb{E}[R_{\infty}] = \frac{1}{2}\mu(1 + c_v^2)$, whenever the inter-renewal coefficient of variation satisfies $c_v > 1$ (for instance, bunched vehicles or Decreasing-Failure-Rate Weibull lifetimes with $k < 1$ ), $1 + c_v^2 > 2$ and the expected residual wait strictly exceeds $\mu$.
# 2. **In the midpoint Riemann–Stieltjes solver, what happens if $F(0) > 0$ (an atom at zero lifetime)?**
#    *Answer:* If $F(t) \to p \in (0, 1)$ as $t \downarrow 0$, instantaneous multiple renewals occur with geometric multiplicity and $\Delta F_1 \to p$; for standard strictly positive lifetimes ( $F(0) = 0$ ), $\Delta F_1 = F(h) = O(h) \ll 1$, ensuring $1 - \frac{1}{2}\Delta F_1$ stays bounded near $1$.
# 3. **Does preventive age replacement ever pay for a component whose hazard rate decreases monotonically with age?**
#    *Answer:* No. Under a decreasing failure rate (DFR, such as Weibull with $k < 1$ ), a surviving component of age $T$ has strictly greater expected remaining life and lower instantaneous failure hazard than a new replacement, so replacing it both incurs $c_p > 0$ and degrades reliability.
#
# ## 6. Exercises
#
# 1. **Transit Headway Variability and Passenger Waiting Cost:** Buses arrive at a stop according to a renewal process with Gamma inter-arrival times of mean $\mu = 10\text{ min}$. For shape parameters $\alpha \in \{0.5, 1.0, 4.0\}$ and the deterministic limit $\alpha \to \infty$, compute the exact stationary passenger mean wait $\mathbb{E}[R_{\infty}]$ and verify each case by Monte Carlo inspection at $t_{\text{inspect}} = 200\text{ min}$. Quantify how many extra minutes per trip a bunched schedule with $c_v = 1.5$ costs passengers compared with deterministic $10\text{ min}$ headways.
# 2. **Heavy-Tailed DFR Inspection Paradox and Finite-Horizon Censoring Bias:** Consider a component with Decreasing-Failure-Rate $\text{Weibull}(k = 0.7, \eta = 1.0)$ lifetimes. Compute its exact unweighted mean $\mathbb{E}[X]$, length-biased mean $\mathbb{E}[X^2]/\mathbb{E}[X]$, and equilibrium residual-life CDF $F_e(x)$. Simulate $n_{\text{paths}} = 15{,}000$ renewal paths to evaluate $\mathbb{E}[L(t)]$ across inspection horizons from $t = 0.5$ up to the stationary horizon $t_{\text{inspect}} = 200.0$, explaining why short horizons (and naive fixed-window path truncation) downward-bias $\mathbb{E}[L(t)]$, and plot both the convergence of $\mathbb{E}[L(t)]$ and the stochastic dominance of $R(200)$ over $X$.
# 3. **Implement It Yourself — Midpoint Renewal Solver and Log-Log Convergence Audit:** Implement the implicit midpoint Volterra renewal-equation solver from scratch on a uniform grid, verify machine-precision agreement with `renewal.renewal_function`, and perform a multi-grid convergence study against the closed-form $\text{Erlang}(2, \lambda = 1.5)$ renewal function across $n \in \{40, 80, 160, 320, 640\}$ steps on $[0, 6]$, confirming second-order $O(h^2)$ decay with a `slope_triangle` visual.
#
# Compare your implementations and numerical checks with [Worked Solutions · 10](../solutions/10_solutions.ipynb).
