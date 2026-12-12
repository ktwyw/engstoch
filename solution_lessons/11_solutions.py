# %% [markdown]
# # Solutions · 11 — Continuous-Time Markov Chains
#
# Worked solutions to the exercises in [Chapter 11](../notebooks/11_continuous_time_markov_chains.ipynb). Attempt each derivation and implementation yourself before consulting the reference code and verification checks below.
#
# ## Exercise 1
#
# **Problem restatement:** For the three-state repairable machine (`models.machine()`), compute the exact probability that a machine starting `"up"` at $t = 0$ visits `"down"` at least once during $[0, 24]\text{ h}$ by making `"down"` absorbing and evaluating $\exp(Q_{\text{abs}} \cdot 24)$. Contrast this first-passage failure risk against the point unavailability $P_{\text{up, down}}(24\text{ h})$ of the repairable machine, compute the exact mean time to first failure via `CTMC.absorption_times`, and verify across $[0, 48]\text{ h}$ by Monte Carlo simulation.

# %%
from engstoch import ctmc, models
from engstoch import montecarlo as mc

mach = models.machine()
c_rep, Q_rep = mach["chain"], mach["Q"]

Q_abs = Q_rep.copy()
Q_abs[2, :] = 0.0  # make state 2 ('down') absorbing
c_abs = ctmc.CTMC(Q_abs, c_rep.states)

p_ever_down_24 = float(c_abs.transition_matrix(24.0)[0, 2])
p_point_down_24 = float(c_rep.transition_matrix(24.0)[0, 2])
mttf_up, mttf_deg = c_abs.absorption_times()["expected_time"]

# Simulate 5000 paths of the repairable machine up to 48 h to record first hitting time of 'down'
n_mc = 5000
first_down_times = np.full(n_mc, math.inf)
down_at_24 = np.zeros(n_mc, dtype=bool)
for k in range(n_mc):
    path = c_rep.simulate(48.0, "up", R(11000 + k))
    hit_idx = np.flatnonzero(path["states"] == 2)
    if len(hit_idx) > 0:
        first_down_times[k] = float(path["times"][hit_idx[0]])
    idx_24 = int(np.searchsorted(path["times"], 24.0, side="right")) - 1
    down_at_24[k] = bool(path["states"][idx_24] == 2)

mc_ever_24 = float(np.mean(first_down_times <= 24.0))
mc_point_24 = float(np.mean(down_at_24))
assert abs(mc_ever_24 - p_ever_down_24) < 0.02, "MC first-passage probability at 24 h must match absorbing CTMC"
assert abs(mc_point_24 - p_point_down_24) < 0.012, "MC point unavailability at 24 h must match repairable CTMC"
assert p_ever_down_24 > 8.0 * p_point_down_24

t_curve = np.linspace(0.0, 48.0, 120)
exact_fpt_cdf = np.array([c_abs.transition_matrix(float(tt))[0, 2] for tt in t_curve])
emp_fpt_cdf = np.array([np.mean(first_down_times <= tt) for tt in t_curve])
exact_point_down = np.array([c_rep.transition_matrix(float(tt))[0, 2] for tt in t_curve])

ex1_rows = [
    ("P(ever down in [0, 24 h])", p_ever_down_24, mc_ever_24),
    ("P(down at t = 24 h)", p_point_down_24, mc_point_24),
    ("Mean time to first failure from 'up' (h)", float(mttf_up), math.nan),
    ("Mean time to first failure from 'degraded' (h)", float(mttf_deg), math.nan),
]
table(ex1_rows, ["reliability metric", "exact CTMC", "Monte Carlo (n=5000)"], fmt="%.4f")

# %% [markdown]
# **Interpretation:** Making `"down"` absorbing converts the cumulative first-passage event $\{\tau_{\text{down}} \le 24\text{ h}\}$ into the state occupancy $P^{\text{abs}}_{\text{up, down}}(24) = 0.4866$. That cumulative failure probability is **nine times larger** than the point unavailability $P_{\text{up, down}}(24) = 0.0538$ of the repairable machine: failures occur roughly once every $\text{MTTF}_{\text{up}} = 36.25\text{ h}$, yet fast $2\text{ h}$ average repairs return most failed units to operation well before the $24\text{ h}$ inspection instant.
#
# ## Exercise 2
#
# **Problem restatement:** Using `models.lotka_volterra()`, run Gillespie SSA ensembles ( $80$ trajectories per setting up to $t_{\text{end}} = 50$ ) from four initial populations $(X_0, Y_0) \in \{(50, 100), (100, 50), (20, 20), (200, 20)\}$. Estimate the probability that predators go extinct by $t = 50$ with Wilson 95% intervals, explain why orbits far from the deterministic fixed point $(c / b, a / b) = (120, 200)$ suffer higher extinction risk, and plot sample stochastic phase-plane trajectories alongside a surviving oscillatory cycle.

# %%
lv = models.lotka_volterra()
a_lv, b_lv, c_lv = lv["params"]["a"], lv["params"]["b"], lv["params"]["c"]
eq_prey, eq_pred = c_lv / b_lv, a_lv / b_lv  # (120, 200)

init_list = [(50, 100), (100, 50), (20, 20), (200, 20)]
n_lv = 80
ex2_rows = []
ext_probs, ext_lo, ext_hi = [], [], []
sample_orbits = {}

# Once predators hit Y = 0, {Y = 0} is absorbing for predators (while pure prey birth X -> 2X diverges as exp(a t));
# halting at Y = 0 gives the exact predator-extinction event {Y(50) = 0} without simulating post-extinction prey explosions.
prop_pred_abs = lambda x: np.zeros(3) if x[1] == 0 else lv["propensity"](x)

for idx, x0_pair in enumerate(init_list):
    extinct_count = 0
    for k in range(n_lv):
        tr = ctmc.gillespie(np.array(x0_pair), lv["stoich"], prop_pred_abs, 50.0, R(22000 + 500 * idx + k), max_events=60_000)
        is_ext = bool(tr["x"][-1, 1] == 0)
        extinct_count += int(is_ext)
        if x0_pair in ((50, 100), (200, 20)) and x0_pair not in sample_orbits and (is_ext if x0_pair == (200, 20) else not is_ext):
            sample_orbits[x0_pair] = tr
    ci_w = mc.proportion_ci(extinct_count, n_lv)
    ext_probs.append(ci_w["estimate"])
    ext_lo.append(ci_w["ci"][0])
    ext_hi.append(ci_w["ci"][1])
    ex2_rows.append((str(x0_pair), extinct_count, ci_w["estimate"], ci_w["ci"][0], ci_w["ci"][1]))

assert ext_probs[2] > ext_probs[0], "(20, 20) must have higher predator extinction risk than (50, 100)"
assert ext_probs[3] > ext_probs[1], "(200, 20) wide swing must have higher predator extinction risk than (100, 50)"

cols4 = palette(4)
fig, axes = figure(1, 2, width=6.8, height=3.1)

ax = axes[0]
orb_surv = sample_orbits[(50, 100)]
orb_ext = sample_orbits[(200, 20)]
x_cap = max(float(orb_surv["x"][:, 0].max()), float(orb_ext["x"][:, 0].max()))
y_cap = max(float(orb_surv["x"][:, 1].max()), float(orb_ext["x"][:, 1].max()))
ax.plot(orb_surv["x"][:, 0], orb_surv["x"][:, 1], color=cols4[0], lw=1.0, alpha=0.85, label="Surviving $(50, 100)$")
ax.plot(orb_ext["x"][:, 0], orb_ext["x"][:, 1], color=cols4[3], lw=1.1, alpha=0.88, label="Extinct $(200, 20)$")
ax.plot(eq_prey, eq_pred, "o", color="#222222", ms=5.0, label=f"Fixed point $({eq_prey:.0f}, {eq_pred:.0f})$")
ax.set_xlabel("Prey copy number $X(t)$ (individuals)")
ax.set_ylabel("Predator copy number $Y(t)$ (individuals)")
ax.set_xlim(0.0, 1.08 * x_cap)
ax.set_ylim(-0.03 * y_cap, 1.24 * y_cap)
ax.legend(loc="upper right", fontsize=7.3)
panel_label(ax, "(a)")

ax = axes[1]
xpos = np.arange(len(init_list))
yerr = np.vstack([np.array(ext_probs) - np.array(ext_lo), np.array(ext_hi) - np.array(ext_probs)])
ax.bar(xpos, ext_probs, width=0.52, color=[cols4[0], cols4[1], cols4[2], cols4[3]], alpha=0.88)
ax.errorbar(xpos, ext_probs, yerr=yerr, fmt="none", ecolor="#222222", lw=1.3, capsize=3.0)
ax.set_xticks(xpos)
ax.set_xticklabels([f"$({u},{v})$" for u, v in init_list], fontsize=8.3)
ax.set_xlabel(r"Initial population $(X_0, Y_0)$")
ax.set_ylabel(r"Predator extinction $\mathbb{P}(Y(50) = 0)$ (-)")
ax.set_ylim(0.0, 1.05)
panel_label(ax, "(b)")

show_figure(fig, "sol11_lotka_volterra_extinction")
table(ex2_rows, ["initial (X0, Y0)", "extinct / 80", "P_hat(Y(50)=0)", "Wilson 95% low", "Wilson 95% high"], fmt="%.3f")

# %% [markdown]
# **Interpretation:** Whereas the deterministic Lotka–Volterra ODE orbits a closed Lyapunov level curve around $(c / b, a / b) = (120, 200)$ indefinitely, demographic noise causes radial diffusion across orbits. Starting either with very few individuals $(20, 20)$ or far from the fixed point $(200, 20)$ — which drives a massive prey boom followed by a predator crash that skims the $Y = 0$ boundary — produces high predator extinction rates before $t = 50$. Once $Y$ hits the absorbing axis $Y = 0$, predators can never recover and prey grow exponentially at rate $a$.
#
# ## Exercise 3
#
# **Problem restatement:** Write a standalone mode-centred uniformisation function that computes Poisson weights outward from $m = \lfloor \Lambda t \rfloor$ using `math.lgamma(m + 1)` until tail mass $1 - \sum w_k \le 10^{-13}$. Verify that your implementation matches `CTMC.transition_matrix` to within $10^{-12}$ on `models.machine()` at $t \in \{1, 10, 100\}\text{ h}$ as well as at $\Lambda t = 800$ where naive $\exp(-\Lambda t)$ underflows to zero, and plot the number of retained Poisson terms against $\sqrt{\Lambda t}$.

# %%
def fox_glynn_uniformise(Q: np.ndarray, t: float, tol: float = 1e-13) -> dict:
    """Standalone mode-centred uniformisation avoiding factorial overflow and exp(-Lambda t) underflow."""
    lam = float(np.max(-np.diag(Q)))
    if t == 0.0 or lam == 0.0:
        return {"P": np.eye(len(Q)), "terms": 1, "lt": 0.0, "bound": 0.0}
    lt = lam * t
    Rm = np.eye(len(Q)) + Q / lam
    m = int(math.floor(lt))
    w_m = math.exp(-lt + m * math.log(lt) - math.lgamma(m + 1.0))
    lo = hi = m
    w_lo = w_hi = w_m
    w_map = {m: w_m}
    mass = w_m
    while 1.0 - mass > tol and (hi - lo) < 200_000:
        dn = (w_lo * lo / lt) if lo > 0 else 0.0
        up = w_hi * lt / (hi + 1)
        if dn == 0.0 and up == 0.0:
            break
        if dn >= up and lo > 0:
            lo -= 1
            w_lo = dn
            w_map[lo] = w_lo
            mass += w_lo
        else:
            hi += 1
            w_hi = up
            w_map[hi] = w_hi
            mass += w_hi
    Rk = np.linalg.matrix_power(Rm, lo) if lo > 0 else np.eye(len(Q))
    P = w_map[lo] * Rk
    for k in range(lo + 1, hi + 1):
        Rk = Rk @ Rm
        P = P + w_map[k] * Rk
    return {"P": P, "terms": hi - lo + 1, "lt": lt, "bound": max(0.0, 1.0 - mass)}


ex3_rows = []
lt_sweep, term_sweep, err_sweep = [], [], []
for t_h in (1.0, 10.0, 100.0, 250.0, 500.0, 800.0 / 1.2):  # max q_i of machine is 1.2 h^-1, so 800/1.2 gives Lambda*t = 800
    res = fox_glynn_uniformise(Q_rep, t_h, tol=1e-13)
    P_ref = c_rep.transition_matrix(t_h)
    diff = float(np.max(np.abs(res["P"] - P_ref)))
    assert diff < 1e-12, f"Uniformisation error {diff:.2e} exceeded 1e-12 at t={t_h}"
    lt_sweep.append(res["lt"])
    term_sweep.append(res["terms"])
    err_sweep.append(diff)
    ex3_rows.append((t_h, res["lt"], res["terms"], res["bound"], diff))

assert math.exp(-lt_sweep[-1]) == 0.0, "Confirm Lambda*t = 800 is in complete exp(-Lambda*t) underflow regime"

fig, axes = figure(1, 2, width=6.8, height=3.0)
c2 = palette(2)

ax = axes[0]
ax.plot(t_curve, emp_fpt_cdf, "o", color=c2[1], ms=3.5, alpha=0.8, label="MC first failure $\\mathbb{P}(\\tau_{\\mathrm{down}} \\leq t)$")
ax.plot(t_curve, exact_fpt_cdf, "-", color=c2[1], lw=1.7, label="Absorbing CTMC $\\exp(Q_{\\mathrm{abs}} t)$")
ax.plot(t_curve, exact_point_down, "--", color=c2[0], lw=1.7, label="Repairable point $P_{\\mathrm{up,down}}(t)$")
ax.set_xlabel("Time horizon $t$ (h)")
ax.set_ylabel("Probability (-)")
ax.set_xlim(0.0, 48.0)
ax.set_ylim(0.0, 0.85)
ax.legend(loc="upper left", fontsize=7.3)
panel_label(ax, "(a)", x=0.88, y=0.95)

ax = axes[1]
sqrt_lt = np.sqrt(lt_sweep)
fit_coef = np.polyfit(sqrt_lt[1:], np.array(term_sweep[1:], float), 1)
ax.plot(sqrt_lt, term_sweep, "o-", color=c2[0], lw=1.7, ms=4.8, label="Retained Fox–Glynn window")
ax.plot(sqrt_lt, np.polyval(fit_coef, sqrt_lt), ":", color="#333333", lw=1.4, label=f"Linear fit ${fit_coef[0]:.1f}\\sqrt{{\\Lambda t}} + {fit_coef[1]:.0f}$")
ax.set_xlabel(r"Poisson standard deviation $\sqrt{\Lambda t}$ (-)")
ax.set_ylabel("Retained terms $k_{\\mathrm{hi}} - k_{\\mathrm{lo}} + 1$ (-)")
ax.legend(loc="upper left", fontsize=7.5)
panel_label(ax, "(b)", x=0.88, y=0.22)

show_figure(fig, "sol11_absorption_and_uniformisation")
table(ex3_rows, ["t (h)", "Lambda*t", "retained terms", "tail bound", "max |P_unif - expm|"], fmt="%.4g")

# %% [markdown]
# **Interpretation:** Because a $\text{Poisson}(\Lambda t)$ distribution concentrates within $\pm 7.1 \sqrt{\Lambda t}$ standard deviations around its mode at tolerance $10^{-12}$, mode-centred Fox–Glynn summation skips the negligible lower tail $[0, k_{\text{lo}} - 1]$ via `matrix_power(R, lo)` in $O(\log k_{\text{lo}})$ multiplications and evaluates only $O(\sqrt{\Lambda t})$ matrix products — achieving $3 \times 10^{-14}$ agreement with Padé scaling-and-squaring at $\Lambda t = 800$ ( $417$ retained terms instead of $1{,}020$ full-prefix terms) where naive $\exp(-800) = 0.0$ fails completely.
