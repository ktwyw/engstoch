# %% [markdown]
# # Solutions · 10 — Renewal Processes
#
# Worked solutions to the exercises in [Chapter 10](../notebooks/10_renewal_processes.ipynb). Attempt each derivation and implementation yourself before consulting the reference code and verification checks below.
#
# ## Exercise 1
#
# **Problem restatement:** Buses arrive at a stop according to a renewal process with Gamma inter-arrival times of mean $\mu = 10\text{ min}$. For shape parameters $\alpha \in \{0.5, 1.0, 4.0\}$ and the deterministic limit $\alpha \to \infty$, compute the exact stationary passenger mean wait $\mathbb{E}[R_{\infty}]$ and verify each case by Monte Carlo inspection at $t_{\text{inspect}} = 200\text{ min}$. Quantify how many extra minutes per trip a bunched schedule with $c_v = 1.5$ costs passengers compared with deterministic $10\text{ min}$ headways.

# %%
from engstoch import renewal as rn

mu_bus = 10.0
ex1_rows = []
for idx, alpha in enumerate((0.5, 1.0, 4.0, math.inf)):
    if math.isinf(alpha):
        cv = 0.0
        m2 = mu_bus**2
        # Random phase offset in [0, 10) for deterministic periodic arrivals, or inspect at t = 200 + U(0, 10)
        rng_d = R(1010 + idx)
        waits_det = mu_bus - np.mod(200.0 + rng_d.uniform(0.0, mu_bus, 8000), mu_bus)
        sim_wait = float(waits_det.mean())
        sim_len = mu_bus
    else:
        cv = 1.0 / math.sqrt(alpha)
        m2 = (mu_bus**2) * (1.0 + 1.0 / alpha)
        samp = lambda n, r, a=alpha: r.gamma(a, mu_bus / a, n)
        obs = rn.inspect(samp, 200.0, 8000, R(1010 + idx))
        sim_wait = float(obs["residual"].mean())
        sim_len = float(obs["length"].mean())
    exact_wait = rn.mean_residual_life(mu_bus, m2)
    exact_len = rn.length_biased_mean(mu_bus, m2)
    assert abs(sim_wait - exact_wait) < 0.35, f"Mean wait mismatch at alpha={alpha}"
    ex1_rows.append((str(alpha), cv, sim_len, exact_len, sim_wait, exact_wait))

wait_det = 0.5 * mu_bus
wait_cv15 = rn.mean_residual_life(mu_bus, (mu_bus**2) * (1.0 + 1.5**2))
penalty_min = wait_cv15 - wait_det
assert abs(wait_cv15 - 16.25) < 1e-12
assert abs(penalty_min - 11.25) < 1e-12

table(
    ex1_rows,
    ["Gamma shape alpha", "cv", "E[L] sim (min)", "E[X^2]/E[X] (min)", "E[R] sim (min)", "E[X^2]/(2E[X]) (min)"],
    fmt="%.3f",
)
print(f"Schedule with cv = 1.5: mean passenger wait = {wait_cv15:.2f} min (+{penalty_min:.2f} min over 5.00 min regular headways)")

# %% [markdown]
# **Interpretation:** By $\mathbb{E}[R_{\infty}] = \frac{1}{2}\mu(1 + c_v^2)$, passenger waiting time scales quadratically with headway variability $c_v$. Even though the average dispatch frequency remains $6$ buses per hour ( $\mu = 10\text{ min}$ ), vehicle bunching at $c_v = 1.5$ inflates the average passenger wait from $5.00\text{ min}$ to $16.25\text{ min}$ — an extra $11.25\text{ min}$ penalty that exceeds the entire nominal headway.
#
# ## Exercise 2
#
# **Problem restatement:** Consider a component with Decreasing-Failure-Rate $\text{Weibull}(k = 0.7, \eta = 1.0)$ lifetimes. Compute its exact unweighted mean $\mathbb{E}[X]$, length-biased mean $\mathbb{E}[X^2]/\mathbb{E}[X]$, and equilibrium residual-life CDF $F_e(x)$. Simulate $n_{\text{paths}} = 15{,}000$ renewal paths to evaluate $\mathbb{E}[L(t)]$ across inspection horizons from $t = 0.5$ up to the stationary horizon $t_{\text{inspect}} = 200.0$, explaining why short horizons (and naive fixed-window path truncation) downward-bias $\mathbb{E}[L(t)]$, and plot both the convergence of $\mathbb{E}[L(t)]$ and the stochastic dominance of $R(200)$ over $X$.

# %%
k_dfr, scale_dfr = 0.7, 1.0
wm_dfr = rn.weibull_moments(k_dfr, scale_dfr)
lbm_exact = rn.length_biased_mean(wm_dfr["mean"], wm_dfr["second_moment"])
mrl_exact = rn.mean_residual_life(wm_dfr["mean"], wm_dfr["second_moment"])

t_inspect = 200.0
n_paths = 15_000
weib_dfr_sampler = lambda n, r: scale_dfr * r.weibull(k_dfr, n)

# Stationary inspection at t_inspect = 200.0 using engstoch.renewal.inspect
insp_200 = rn.inspect(weib_dfr_sampler, t_inspect, n_paths, R(2026))
l_200 = float(insp_200["length"].mean())
l_200_se = float(insp_200["length"].std(ddof=1) / math.sqrt(n_paths))
r_200 = float(insp_200["residual"].mean())
assert abs(l_200 - lbm_exact) < 3.5 * l_200_se, "Stationary E[L(200)] must match E[X^2]/E[X]"

# Track E[L(t)] across inspection horizons t in [0.25, 200.0] on n_paths = 15_000 trajectories,
# and contrast with a faulty fixed-window truncation at T_cap = 30.0 that drops paths whose straddling renewal exceeds T_cap.
t_horizons = np.array([0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 15.0, 30.0, 60.0, 120.0, 200.0])
rng_grid = R(2027)
prev_ep = np.zeros(n_paths, dtype=float)
next_ep = np.zeros(n_paths, dtype=float)
el_curve, el_se_curve = [], []
censored_30 = math.nan

for th in t_horizons:
    need = next_ep <= th
    while np.any(need):
        draws = scale_dfr * rng_grid.weibull(k_dfr, int(np.sum(need)))
        prev_ep[need] = next_ep[need]
        next_ep[need] += draws
        need = next_ep <= th
    lengths_t = next_ep - prev_ep
    el_curve.append(float(lengths_t.mean()))
    el_se_curve.append(float(lengths_t.std(ddof=1) / math.sqrt(n_paths)))
    if th == 25.0 or th == 30.0:
        # Demonstrate right-censoring bias if an analyst only logged renewals up to T_log = 31.0 and discarded open intervals
        keep_logged = next_ep <= 31.0
        censored_30 = float(lengths_t[keep_logged].mean())

el_curve = np.asarray(el_curve)
el_se_curve = np.asarray(el_se_curve)
assert el_curve[0] < 0.65 * lbm_exact, "Early inspection horizon must show strong age-censoring bias"
assert censored_30 < 0.80 * lbm_exact, "Right-truncated fixed-window logging severely underestimates E[L]"

# Equilibrium residual-life CDF vs raw Weibull(0.7, 1) CDF
x_cdf = np.linspace(0.0, 8.0, 200)
surv_dfr = lambda x: np.exp(-((np.asarray(x, dtype=float) / scale_dfr) ** k_dfr))
raw_cdf = 1.0 - surv_dfr(x_cdf)
eq_cdf = rn.equilibrium_cdf(x_cdf, surv_dfr, wm_dfr["mean"], n=3000)
emp_res_cdf = np.searchsorted(np.sort(insp_200["residual"]), x_cdf, side="right") / n_paths
assert np.max(np.abs(emp_res_cdf - eq_cdf)) < 0.02, "Empirical residual-life CDF at t=200 must match F_e(x)"

cols = palette(4)
fig, axes = figure(1, 2, width=6.8, height=3.1)

ax = axes[0]
ax.semilogx(t_horizons, el_curve, "o-", color=cols[0], lw=1.7, ms=4.3, label=r"Unbiased MC $\mathbb{E}[L(t)]$ (15,000 paths)")
ax.fill_between(t_horizons, el_curve - 2.0 * el_se_curve, el_curve + 2.0 * el_se_curve, color=COLORS["ice"], alpha=0.8)
ax.axhline(lbm_exact, ls="--", color=cols[3], lw=1.5, label=f"Exact $\\mathbb{{E}}[X^2]/\\mathbb{{E}}[X] = {lbm_exact:.3f}$")
ax.axhline(wm_dfr["mean"], ls=":", color="#444444", lw=1.3, label=f"Unweighted $\\mathbb{{E}}[X] = {wm_dfr['mean']:.3f}$")
ax.plot(30.0, censored_30, "s", color=cols[2], ms=5.5, label=f"Right-censored window ($T_{{\\mathrm{{log}}}}=31$: {censored_30:.2f})")
ax.set_xlabel("Inspection time $t$ (lifetime units)")
ax.set_ylabel(r"Mean straddling interval $\mathbb{E}[L(t)]$ (units)")
ax.set_ylim(1.0, 4.45)
ax.legend(loc="lower right", fontsize=7.2)
panel_label(ax, "(a)")

ax = axes[1]
ax.plot(x_cdf, raw_cdf, "--", color="#444444", lw=1.5, label="New component CDF $F(x)$")
ax.plot(x_cdf, eq_cdf, "-", color=cols[0], lw=1.8, label="Exact equilibrium CDF $F_e(x)$")
ax.plot(x_cdf[::10], emp_res_cdf[::10], "o", color=cols[3], ms=3.8, label="MC residual CDF at $t = 200$")
ax.set_xlabel("Lifetime / residual duration $x$ (lifetime units)")
ax.set_ylabel("Cumulative probability (-)")
ax.set_xlim(0.0, 8.0)
ax.set_ylim(0.0, 1.03)
ax.legend(loc="lower right", fontsize=7.5)
panel_label(ax, "(b)")

show_figure(fig, "sol10_weibull_dfr_inspection")

ex2_summary = [
    ("Unweighted lifetime X", wm_dfr["mean"], math.nan),
    ("Right-censored at t=30 (T_log=31)", math.nan, censored_30),
    ("Early inspection t=0.5", math.nan, float(el_curve[1])),
    ("Stationary length L(200)", lbm_exact, l_200),
    ("Stationary residual R(200)", mrl_exact, r_200),
]
table(ex2_summary, ["quantity", "exact theory", "Monte Carlo (n=15000)"], fmt="%.4f")

# %% [markdown]
# **Interpretation:** Two distinct finite-horizon censoring mechanisms corrupt naive simulations of heavy-tailed DFR renewal processes ( $k = 0.7 < 1$ ):
# 1. *Left-boundary age truncation:* Because renewals start at $t = 0$, the backward age satisfies $A(t) \le t$, depressing $\mathbb{E}[L(t)] = \mathbb{E}[A(t)] + \mathbb{E}[R(t)]$ at short horizons ( $2.13$ at $t = 0.5$ ) before relaxing to $\mathbb{E}[X^2]/\mathbb{E}[X] = 3.973$ (over $3.14\times$ the unweighted mean $\mathbb{E}[X] = 1.266$ ) well before $t_{\text{inspect}} = 200.0$.
# 2. *Right-boundary logging truncation:* If paths are simulated only up to a fixed cap $T_{\text{log}}$ instead of continuing past $t_{\text{inspect}}$ until $S_{N(t)+1} > t_{\text{inspect}}$ (as `renewal.inspect` does), long intervals straddling $t_{\text{inspect}}$ are selectively discarded, pulling the estimate down to $2.46$.
# Furthermore, panel `(b)` confirms $F_e(x) < F(x)$ everywhere for $x > 0$: under DFR infant-mortality dynamics, an older component operating at $t = 200$ has stochastically *longer* remaining life ( $\mathbb{E}[R_{\infty}] = 1.987 > \mathbb{E}[X] = 1.266$ ) than a brand-new replacement.
#
# ## Exercise 3
#
# **Problem restatement:** Implement the implicit midpoint Volterra renewal-equation solver from scratch on a uniform grid, verify machine-precision agreement with `renewal.renewal_function`, and perform a multi-grid convergence study against the closed-form $\text{Erlang}(2, \lambda = 1.5)$ renewal function across $n \in \{40, 80, 160, 320, 640\}$ steps on $[0, 6]$, confirming second-order $O(h^2)$ decay with a `slope_triangle` visual.

# %%
def midpoint_volterra_renewal(cdf, t_end: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Implicit midpoint Riemann-Stieltjes solver for m(t) = F(t) + int_0^t m(t - s) dF(s)."""
    h = t_end / n
    t = np.arange(n + 1, dtype=float) * h
    F = np.asarray(cdf(t), dtype=float)
    dF = np.diff(F)
    m = np.zeros(n + 1, dtype=float)
    denom = 1.0 - 0.5 * dF[0]
    for k in range(1, n + 1):
        known_sum = 0.5 * float(np.dot(dF[:k], m[k:0:-1] + m[k - 1 :: -1]))
        m[k] = (F[k] + known_sum) / denom
    return t, m


lam_ex3, T_ex3 = 1.5, 6.0
cdf_ex3 = lambda x: 1.0 - np.exp(-lam_ex3 * np.asarray(x, dtype=float)) * (1.0 + lam_ex3 * np.asarray(x, dtype=float))

grid_list = [40, 80, 160, 320, 640]
h_list, err_list, parity_list = [], [], []
ex3_rows = []
for n_step in grid_list:
    t_g, m_g = midpoint_volterra_renewal(cdf_ex3, T_ex3, n_step)
    _, m_ref = rn.renewal_function(cdf_ex3, T_ex3, n_step)
    m_exact = rn.renewal_function_erlang2(t_g, lam_ex3)
    parity = float(np.max(np.abs(m_g - m_ref)))
    err = float(np.max(np.abs(m_g - m_exact)))
    assert parity < 1e-14, "Custom solver must match renewal.renewal_function to machine precision"
    h_val = T_ex3 / n_step
    ratio = (err_list[-1] / err) if err_list else math.nan
    h_list.append(h_val)
    err_list.append(err)
    parity_list.append(parity)
    ex3_rows.append((n_step, h_val, err, ratio, parity))

order_obs = float(np.polyfit(np.log(h_list), np.log(err_list), 1)[0])
assert 1.98 < order_obs < 2.02, f"Expected O(h^2) convergence order, got {order_obs:.4f}"

t_fine, m_fine = midpoint_volterra_renewal(cdf_ex3, T_ex3, 640)
fig, axes = figure(1, 2, width=6.8, height=3.0)
c2 = palette(2)

ax = axes[0]
ax.plot(t_fine, rn.renewal_function_erlang2(t_fine, lam_ex3), color=c2[0], lw=1.8, label="Exact Erlang-2 $m(t)$")
ax.plot(t_fine[::32], m_fine[::32], "o", color=c2[1], ms=4.2, label="Midpoint solver ($n=640$)")
ax.plot(t_fine, rn.asymptote(t_fine, 2.0 / lam_ex3, 2.0 / (lam_ex3**2)), "--", color="#444444", lw=1.3, label="Asymptote $0.75 t - 0.25$")
ax.set_xlabel("Time $t$ (time units)")
ax.set_ylabel("Renewal function $m(t)$ (-)")
ax.set_xlim(0.0, T_ex3)
ax.legend(loc="lower right", fontsize=7.6)
panel_label(ax, "(a)")

ax = axes[1]
ax.loglog(h_list, err_list, "o-", color=c2[0], lw=1.7, ms=4.6, label=f"Midpoint error (slope $= {order_obs:.2f}$)")
slope_triangle(ax, h_list[2], err_list[2] * 0.45, 2.0, width_decades=0.45, label=r"$O(h^2)$", above=False)
ax.set_xlabel("Step size $h = T / n$ (time units)")
ax.set_ylabel(r"Supremum error $\|m_h - m\|_{\infty}$ (-)")
ax.legend(loc="lower right", fontsize=7.8)
panel_label(ax, "(b)")

show_figure(fig, "sol10_erlang2_convergence")
table(ex3_rows, ["steps n", "step h", "max error vs exact", "halving ratio", "diff vs library"], fmt="%.4g")

# %% [markdown]
# **Interpretation:** Halving the step size $h$ reduces the supremum error by a factor of $4.00$ across every refinement level (empirical log-log slope $2.00$ ), confirming exact second-order $O(h^2)$ convergence of the implicit midpoint Riemann–Stieltjes discretization to the analytical $\text{Erlang}(2, 1.5)$ renewal function $m(t) = 0.75 t - 0.25(1 - e^{-3t})$.
