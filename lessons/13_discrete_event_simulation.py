# %% [markdown]
# # 13 — Discrete-Event Simulation
#
# When analytical closed forms break down under time-varying arrival profiles, finite calling populations, customer impatience, priority disciplines, or multi-parameter inventory rules, **discrete-event simulation** (DES) provides an exact algorithmic laboratory. Rather than stepping on a fixed $\Delta t$ clock that wastes work during idle intervals and introduces time-discretization error, an event-scheduling engine advances directly from event epoch to event epoch through a priority heap while integrating continuous-time piecewise-constant state trajectories exactly.
#
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
# - Implement an event-scheduling DES kernel using a binary min-heap future-event list (FEL) with deterministic FIFO tie-breaking and exact piecewise-constant `TimeWeighted` integrators.
# - Prevent post-closing drain dilution when computing operating-window time averages over $[\max(t_{\text{start}}, t_{\text{warm}}), t_{\text{end}}]$ in terminating shift simulations.
# - Validate event-driven models against analytical benchmarks in overlapping regimes: Erlang-A queues with customer abandonment and finite-source machine-repair systems (including distribution insensitivity when `n_repairers == n_machines`).
# - Optimize `(s, S)` inventory control policies via simulation while avoiding selection bias ("winner's curse") through out-of-sample evaluation with Common Random Numbers (`montecarlo.common_random_numbers`).
#
# **Prerequisites:** Chapters 03 (variance reduction and CRN) and 09–12 (Poisson thinning, renewal availability, CTMCs, and queueing theory). Primary references: Law, *Simulation Modeling and Analysis* (2015, Ch. 1–2, 10); Glasserman, *Monte Carlo Methods in Financial Engineering* (2003).
#
# | Symbol | Meaning | Domain / Units |
# | :--- | :--- | :--- |
# | $(t_e, k_e, f_e)$ | Future-event tuple: event timestamp, monotonic insertion counter, and callback | $t_e \ge t_{\text{now}}$ (time), $k_e \in \mathbb{N}$ (-) |
# | $\bar{Y}_{[a, b]}$ | Time-weighted average $\frac{1}{b - a} \int_a^b Y(t) dt$ of piecewise-constant state $Y(t)$ | State units |
# | $\theta$ | Individual customer abandonment (reneging) rate in an Erlang-A queue | $[0, \infty)$, $\text{time}^{-1}$ |
# | $M, r$ | Finite machine population `n_machines` and repair crew size `n_repairers` | $M \ge 1$, $1 \le r \le M$ (-) |
# | $(s, S)$ | Inventory reorder threshold $s$ and order-up-to target $S$ | $s < S$ (stock units) |
# | $h, p, K_o$ | Holding cost rate, backorder shortage cost rate, and fixed setup cost per order | Positive cost units |
#
# ## 2. Physical Principles and Probabilistic Formulation
#
# ### Event-Scheduling Semantics, Heap Tie-Breaking, and Windowed Integration
# A discrete-event state vector $Y(t)$ is piecewise constant between jump epochs $0 = \tau_0 \le \tau_1 \le \tau_2 \le \cdots$. The **future-event list** stores pending transitions ordered by timestamp. Whenever two events are scheduled for the exact same floating-point timestamp $t_1 = t_2$ (for example, a periodic inventory review and a shift change at $t = 0$, or simultaneous departures under deterministic service times), comparing raw tuples `(time, callback)` in Python raises a `TypeError` because function objects have no ordering, while arbitrary tie-breaking makes simulation outputs non-reproducible. Inserting a monotonic integer counter $k_e = 0, 1, 2, \dots$ as the second tuple element `(time, seq, callback, args)` enforces strict first-in, first-out (FIFO) execution of simultaneous events in $O(\log m)$ heap time.
#
# Over an evaluation window $[t_a, t_b]$ with $t_a = \max(t_{\text{start}}, t_{\text{warm}})$ and closing time $t_b = t_{\text{end}}$, the time-weighted mean of a state $Y(t)$ jumping at $t_a = u_0 < u_1 < \cdots < u_m = t_b$ is the exact Riemann sum:
#
# $$
# \bar{Y}_{[t_a, t_b]} = \frac{1}{t_b - t_a} \int_{t_a}^{t_b} Y(t) dt = \frac{1}{t_b - t_a} \sum_{j=0}^{m-1} Y(u_j) (u_{j+1} - u_j).
# $$
#
# ### Analytic Anchor Regimes: Erlang-A and Finite-Source Machine Repair
# Even complex DES engines admit exact CTMC limits when auxiliary distributions are exponential, providing mandatory Tier-1 verification anchors:
# 1. **Erlang-A Queue with Abandonment:** With Poisson arrivals $\lambda$, $c$ exponential servers of rate $\mu$, and i.i.d. $\text{Exponential}(\theta)$ customer patience, $N(t)$ is an ergodic birth–death CTMC for *every* $\lambda > 0$ (as long as $\theta > 0$ ) with death rate $\mu_k = \min(k, c)\mu + \max(k - c, 0)\theta$ in state $k$ and abandonment fraction $\sum_{k > c} \pi_k (k - c)\theta / \lambda$.
# 2. **Finite-Source Machine Repair (`machine_repair`):** When $M$ machines each fail independently at rate $\lambda_{\text{fail}}$ while operational (mean up-time $\mathbb{E}[U] = 1 / \lambda_{\text{fail}}$ ) and queue FCFS for $r$ repair technicians (mean repair time $\mathbb{E}[D]$ ):
#    - For $r < M$ and exponential repairs ( $\mu_{\text{rep}} = 1 / \mathbb{E}[D]$ ), the number of down machines $k \in \{0, \dots, M\}$ is a birth–death CTMC with $\lambda_k = (M - k)\lambda_{\text{fail}}$ and $\mu_k = \min(k, r)\mu_{\text{rep}}$; for non-exponential repairs with $r < M$, queueing couples the machines so high repair variability $c_v$ degrades availability.
#    - When $r = M$ (`n_repairers == n_machines`), queueing vanishes completely: each machine alternates independently between $U$ and $D$, so steady-state availability becomes **distribution-insensitive** by Chapter 10's alternating renewal theorem:
#
# $$
# A_{\infty}(r = M) = \frac{\mathbb{E}[U]}{\mathbb{E}[U] + \mathbb{E}[D]} = \frac{1}{1 + \lambda_{\text{fail}} \mathbb{E}[D]}, \qquad \text{for any repair distribution with mean } \mathbb{E}[D].
# $$
#
# ### `(s, S)` Inventory Control and Common Random Numbers
# Under continuous review, whenever inventory position (net stock plus on-order units) drops to or below $s$, an order of size $Q = S - \text{position}$ is placed and arrives after random lead time $L$, incurring long-run cost rate $C(s, S) = h \mathbb{E}[I^{+}] + p \mathbb{E}[I^{-}] + K_o \lambda_{\text{ord}}$. Driving two candidate policies $(s_A, S_A)$ and $(s_B, S_B)$ with synchronized random seeds (**Common Random Numbers**, CRN) induces positive covariance $\operatorname{Cov}(\hat{C}_A, \hat{C}_B) > 0$, shrinking $\operatorname{Var}(\hat{C}_A - \hat{C}_B) = \operatorname{Var}(\hat{C}_A) + \operatorname{Var}(\hat{C}_B) - 2\operatorname{Cov}(\hat{C}_A, \hat{C}_B)$.
#
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# **Numerical Watch-Out (FEL Tie-Breaking and Post-Closing Drain Dilution):**
# 1. *Simultaneous-event tie-breaking:* Omitting the monotonic sequence counter `seq` from heap tuples causes Python to compare callback functions whenever two events collide at timestamp $t$.
# 2. *Post-closing drain dilution:* In `des.call_centre(..., t_start=8.0, t_end=20.0, drain=True)`, arrivals cease at $20\text{:00}$, `q_len.mean()` and `busy_tw.mean()` are snapshotted *immediately* at $t = 20.0$, and only then does `sim.run()` drain callers still waiting or in service at closing. If an implementation instead reads `TimeWeighted.mean()` *after* draining completes at $t_{\text{drain}} > 20.0$ (for example, when one outlier call or abandonment timeout finishes hours after closing), the denominator expands to $t_{\text{drain}} - t_{\text{start}}$ over an arrival-free tail, severely understating shift occupancy and queue length.

# %%
import heapq
import itertools

from engstoch import ctmc, des
from engstoch import montecarlo as mc


class MiniSimulator:
    """From-scratch 25-line event-scheduling engine with FIFO tie-breaking and windowed TimeWeighted."""

    def __init__(self, start_time: float = 0.0):
        self.now = float(start_time)
        self._fel: list = []
        self._seq = itertools.count()

    def schedule(self, time: float, fn, *args) -> None:
        heapq.heappush(self._fel, (float(time), next(self._seq), fn, args))

    def run(self, until: float = math.inf) -> None:
        while self._fel and self._fel[0][0] <= until:
            t_ev, _, fn, args = heapq.heappop(self._fel)
            self.now = t_ev
            fn(*args)
        if until < math.inf and self.now < until:
            self.now = until


class MiniTimeWeighted:
    def __init__(self, sim: MiniSimulator, value: float = 0.0):
        self.sim, self.value, self.last, self.area, self.start = sim, value, sim.now, 0.0, sim.now

    def update(self, new_val: float) -> None:
        self.area += self.value * (self.sim.now - self.last)
        self.last, self.value = self.sim.now, float(new_val)

    def reset(self) -> None:
        self.area, self.last, self.start = 0.0, self.sim.now, self.sim.now

    def mean(self) -> float:
        return (self.area + self.value * (self.sim.now - self.last)) / (self.sim.now - self.start)


# 1. Verify FIFO tie-breaking on simultaneous events (and confirm raw tuple comparison raises TypeError)
raw_heap_failed = False
try:
    h_bad: list = []
    heapq.heappush(h_bad, (1.0, lambda: None))
    heapq.heappush(h_bad, (1.0, lambda: None))
except TypeError:
    raw_heap_failed = True
assert raw_heap_failed, "Heap tuples without an integer tie-breaker must fail on simultaneous callbacks"

msim = MiniSimulator()
order_log: list[str] = []
for tag in ("first", "second", "third"):
    msim.schedule(2.5, order_log.append, tag)
msim.run()
assert order_log == ["first", "second", "third"]

# 2. Demonstrate post-closing drain dilution vs exact shift-window integration [max(t_start, warmup), t_end]
msim2 = MiniSimulator(start_time=8.0)
tw_busy = MiniTimeWeighted(msim2, value=0.0)
msim2.schedule(10.0, tw_busy.reset)  # warmup ends at 10:00 -> active shift window is [10.0, 20.0] (10 h)
msim2.schedule(10.0, tw_busy.update, 4.0)  # 4 agents busy from 10:00 to 19:50
msim2.schedule(19.5, tw_busy.update, 1.0)  # 1 agent remains on a long call spanning closing at 20:00 until 26:00
msim2.schedule(26.0, tw_busy.update, 0.0)

msim2.run(until=20.0)
exact_window_mean = tw_busy.mean()  # (4.0 * 9.5 + 1.0 * 0.5) / 10.0 = 3.85 agents
msim2.run()  # drain post-closing call to t = 26.0
diluted_post_drain_mean = tw_busy.mean()  # (38.5 + 1.0 * 6.0) / 16.0 = 2.78125 agents

assert abs(exact_window_mean - 3.85) < 1e-14
assert diluted_post_drain_mean < 0.75 * exact_window_mean, "Post-closing drain dilutes shift occupancy by >25%"

# Parity check of engstoch.des.call_centre on a stationary shift [8, 20] with drain=True vs drain=False
cc_drain = des.call_centre(lambda t: 30.0, 30.0, lambda g: g.exponential(0.2), 8, 20.0, R(99), warmup=10.0, t_start=8.0, drain=True)
cc_nodrain = des.call_centre(lambda t: 30.0, 30.0, lambda g: g.exponential(0.2), 8, 20.0, R(99), warmup=10.0, t_start=8.0, drain=False)
assert abs(cc_drain["mean_busy"] - cc_nodrain["mean_busy"]) < 1e-14, "des.call_centre snapshots TimeWeighted strictly at t_end before draining"
assert abs(cc_drain["mean_queue"] - cc_nodrain["mean_queue"]) < 1e-14

print(f"Simultaneous FEL tie-break order: {order_log} (raw tuple TypeError caught: {raw_heap_failed})")
print(f"Shift [10, 20] mean busy: exact window = {exact_window_mean:.4f}, post-drain diluted = {diluted_post_drain_mean:.4f}")
print(f"des.call_centre parity (drain=True vs False): mean_busy = {cc_drain['mean_busy']:.6f} vs {cc_nodrain['mean_busy']:.6f}")

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# We now deploy `engstoch.des` across its three flagship operational models:
# 1. **Erlang-A Abandonment & Finite-Source Machine-Repair Insensitivity (`Figure 13.1`):**
#    - Validating `des.call_centre` with impatient callers ( $\lambda = 4.0$, $\mu = 1.0$, $\theta = 0.5$ ) across $c \in \{2, 3, 4, 5, 6, 7\}$ servers against the exact Erlang-A birth–death CTMC. Notice that at $c = 2$ and $c = 3$ (offered load $4$ Erlangs exceeding server capacity), abandonment keeps the queue stable without unbounded backlog growth.
#    - Simulating `des.machine_repair` for $M = 10$ machines ( $\lambda_{\text{fail}} = 0.05\text{ h}^{-1}$, mean repair $\mathbb{E}[D] = 2.0\text{ h}$ ) across crew sizes $r \in \{1, 2, 3, 5, 10\}$ for deterministic ( $c_v = 0$ ), exponential ( $c_v = 1$ ), and heavy-tailed lognormal ( $c_v = 2$ ) repair durations — demonstrating queueing sensitivity at small $r$ and exact collapse onto $A_{\infty} = 20 / (20 + 2) = 0.9091$ when `n_repairers == n_machines` ( $r = 10$ ).
# 2. **Simulation Optimization of `(s, S)` Inventory Control with Common Random Numbers (`Figure 13.2`):** Evaluating $C(s, S)$ over a two-dimensional policy grid, identifying the pilot minimum, and certifying its cost advantage over a competitor policy $(12, 25)$ on fresh seeds via `montecarlo.common_random_numbers`.

# %%
# 1. Erlang-A abandonment validation and Machine-Repair finite-source insensitivity at r == M
lam_ea, mu_ea, theta_ea = 4.0, 1.0, 0.5
c_ea_grid = [2, 3, 4, 5, 6, 7]
ea_ab_exact, ea_ab_sim, ea_occ_exact, ea_occ_sim = [], [], [], []
ea_rows = []
for c_ag in c_ea_grid:
    n_cap = 90
    pi_ea = ctmc.birth_death(
        [lam_ea] * n_cap,
        [min(k, c_ag) * mu_ea + max(k - c_ag, 0) * theta_ea for k in range(1, n_cap + 1)],
    )["stationary"]
    states_n = np.arange(n_cap + 1, dtype=float)
    ab_ex = float(np.sum(pi_ea * np.maximum(states_n - c_ag, 0.0) * theta_ea) / lam_ea)
    occ_ex = float(np.sum(pi_ea * np.minimum(states_n, float(c_ag))) / c_ag)
    sim_ea = des.call_centre(
        lambda t: lam_ea,
        lam_ea,
        lambda g: g.exponential(1.0 / mu_ea),
        c_ag,
        25_000.0,
        R(1300 + c_ag),
        patience_sampler=lambda g: g.exponential(1.0 / theta_ea),
        answer_within=0.25,
        warmup=300.0,
    )
    assert abs(sim_ea["abandon_rate"] - ab_ex) < 0.012
    assert abs(sim_ea["mean_busy"] / c_ag - occ_ex) < 0.012
    ea_ab_exact.append(ab_ex)
    ea_ab_sim.append(sim_ea["abandon_rate"])
    ea_occ_exact.append(occ_ex)
    ea_occ_sim.append(sim_ea["mean_busy"] / c_ag)
    ea_rows.append((c_ag, ab_ex, sim_ea["abandon_rate"], occ_ex, sim_ea["mean_busy"] / c_ag, sim_ea["service_level"]))

n_mach, fail_r, mean_rep = 10, 0.05, 2.0
crews = [1, 2, 3, 5, 10]
s2_cv2 = math.log(1.0 + 2.0**2)
rep_laws = [
    ("Deterministic (cv=0)", lambda g: mean_rep),
    ("Exponential (cv=1)", lambda g: g.exponential(mean_rep)),
    ("Lognormal (cv=2)", lambda g: g.lognormal(math.log(mean_rep) - 0.5 * s2_cv2, math.sqrt(s2_cv2))),
]
avail_curves = {name: [] for name, _ in rep_laws}
bd_avail_exact = []
for r_crew in crews:
    bd_m = ctmc.birth_death(
        [fail_r * (n_mach - k) for k in range(n_mach)],
        [min(k, r_crew) * (1.0 / mean_rep) for k in range(1, n_mach + 1)],
    )
    mean_down_ex = float(np.dot(np.arange(n_mach + 1, dtype=float), bd_m["stationary"]))
    bd_avail_exact.append(1.0 - mean_down_ex / n_mach)
    for idx_l, (lname, r_samp) in enumerate(rep_laws):
        mr = des.machine_repair(n_mach, r_crew, fail_r, r_samp, 90_000.0, R(2400 + 20 * r_crew + idx_l))
        avail_curves[lname].append(mr["availability"])

# Verify variability spread at r = 1 vs complete insensitivity at r = M = 10
spread_r1 = avail_curves["Deterministic (cv=0)"][0] - avail_curves["Lognormal (cv=2)"][0]
spread_r10 = max(avail_curves[n][-1] for n, _ in rep_laws) - min(avail_curves[n][-1] for n, _ in rep_laws)
exact_insens = (1.0 / fail_r) / (1.0 / fail_r + mean_rep)  # 20 / 22 = 0.90909
assert spread_r1 > 0.045, "Single-repairer queueing must show strong sensitivity to repair cv"
assert spread_r10 < 0.004 and all(abs(avail_curves[n][-1] - exact_insens) < 0.004 for n, _ in rep_laws)

cols4 = palette(4)
fig, axes = figure(1, 2, width=6.8, height=3.1)

ax = axes[0]
ax.plot(c_ea_grid, ea_ab_exact, "-", color=cols4[3], lw=1.7, label="Erlang-A exact abandonment")
ax.plot(c_ea_grid, ea_ab_sim, "o", color=cols4[3], ms=4.5, label="DES simulated abandonment")
ax.plot(c_ea_grid, ea_occ_exact, "--", color=cols4[0], lw=1.7, label="Erlang-A exact occupancy")
ax.plot(c_ea_grid, ea_occ_sim, "s", color=cols4[0], ms=4.3, label="DES simulated occupancy")
ax.set_xticks(c_ea_grid)
ax.set_xlabel("Staffed agents $c$ (servers)")
ax.set_ylabel("Probability / server occupancy (-)")
ax.set_ylim(-0.02, 1.05)
ax.legend(loc="center right", bbox_to_anchor=(0.98, 0.38), fontsize=7.0)
panel_label(ax, "(a)", x=0.88, y=0.95)

ax = axes[1]
ax.plot(crews, avail_curves["Deterministic (cv=0)"], "^-", color=cols4[1], lw=1.6, ms=4.6, label="Deterministic ($c_v = 0$)")
ax.plot(crews, avail_curves["Exponential (cv=1)"], "o-", color=cols4[0], lw=1.6, ms=4.4, label="Exponential DES ($c_v = 1$)")
ax.plot(crews, bd_avail_exact, "+", color="#111111", ms=6.5, mew=1.4, label="Birth–death CTMC exact")
ax.plot(crews, avail_curves["Lognormal (cv=2)"], "s-", color=cols4[3], lw=1.6, ms=4.4, label="Lognormal ($c_v = 2$)")
ax.axhline(exact_insens, ls=":", color="#444444", lw=1.3, label=f"Insensitive $r=M$: ${exact_insens:.4f}$")
ax.set_xticks(crews)
ax.set_xlabel("Repair technicians $r$ (servers for $M = 10$)")
ax.set_ylabel("Machine availability $A$ (-)")
ax.set_ylim(0.71, 0.935)
ax.legend(loc="lower right", fontsize=7.0)
panel_label(ax, "(b)", x=0.14, y=0.22)

show_figure(fig, "ch13_erlang_a_and_machine_repair")
table(ea_rows, ["agents c", "ab_rate (CTMC)", "ab_rate (DES)", "occupancy (CTMC)", "occupancy (DES)", "SL (<=0.25)"], fmt="%.4f")

# %%
# 2. (s, S) Inventory grid search and Common Random Numbers out-of-sample policy comparison
def eval_sS_policy(s_val: int, S_val: int, rng_obj) -> float:
    # Spawn dedicated substreams for demand sizes and lead times so order-timing differences never desynchronize arrival epochs
    g_size = R(int(rng_obj.integers(0, 2**31)))
    g_lead = R(int(rng_obj.integers(0, 2**31)))
    return des.inventory_sS(
        s_val,
        S_val,
        demand_rate=2.0,
        demand_size_sampler=lambda _: 1 + int(g_size.poisson(1.0)),
        lead_time_sampler=lambda _: float(g_lead.uniform(1.0, 3.0)),
        t_end=800.0,
        rng=rng_obj,
        holding=1.0,
        shortage=10.0,
        order_cost=50.0,
    )["cost_rate"]


s_vals = list(range(2, 17, 2))
q_vals = list(range(10, 46, 5))  # order quantity Q = S - s
cost_surface = np.empty((len(s_vals), len(q_vals)), dtype=float)
best_pair, best_pilot_cost = (0, 0), math.inf

for i_s, sv in enumerate(s_vals):
    for j_q, qv in enumerate(q_vals):
        # Use CRN across the pilot grid so surface contours are smooth across policies
        c_mean = float(np.mean([eval_sS_policy(sv, sv + qv, R([700, rep])) for rep in range(8)]))
        cost_surface[i_s, j_q] = c_mean
        if c_mean < best_pilot_cost:
            best_pilot_cost = c_mean
            best_pair = (sv, sv + qv)

# Out-of-sample comparison against baseline (12, 25) using montecarlo.common_random_numbers
ref_pair = (12, 25)
crn_comp = mc.common_random_numbers(
    lambda g: eval_sS_policy(best_pair[0], best_pair[1], g),
    lambda g: eval_sS_policy(ref_pair[0], ref_pair[1], g),
    n=40,
    seed=2026,
)
assert crn_comp["crn"]["ci"][1] < 0.0, "Optimal (s*, S*) must achieve a statistically significant cost reduction"
assert crn_comp["variance_reduction"] > 2.0, "Substream-synchronized CRN must substantially reduce comparison variance"

# Paired scatter points on 40 out-of-sample CRN seeds for visualization
c_best_pts = np.array([eval_sS_policy(best_pair[0], best_pair[1], R([2026, i])) for i in range(40)])
c_ref_pts = np.array([eval_sS_policy(ref_pair[0], ref_pair[1], R([2026, i])) for i in range(40)])

fig, axes = figure(1, 2, width=6.8, height=3.1)

ax = axes[0]
cf = ax.contourf(q_vals, s_vals, cost_surface, levels=16, cmap=JOSEY_CMAP)
fig.colorbar(cf, ax=ax, label="Cost rate (cost / time)")
ax.plot(best_pair[1] - best_pair[0], best_pair[0], "o", color="#ffffff", mec="#111111", mew=1.3, ms=6.5, label=f"Pilot optimum ${best_pair}$")
ax.plot(ref_pair[1] - ref_pair[0], ref_pair[0], "s", color=COLORS["crimson"], mec="#ffffff", mew=1.0, ms=5.8, label=f"Baseline ${ref_pair}$")
ax.set_xlabel("Order quantity $Q = S - s$ (units)")
ax.set_ylabel("Reorder threshold $s$ (units)")
ax.legend(loc="upper right", fontsize=7.3)
panel_label(ax, "(a)", x=0.04, y=0.95)

ax = axes[1]
ax.plot(c_ref_pts, c_best_pts, "o", color=cols4[0], ms=4.5, alpha=0.85, label="Paired CRN runs ($n = 40$)")
lims = [min(float(c_best_pts.min()), float(c_ref_pts.min())) - 1.5, max(float(c_best_pts.max()), float(c_ref_pts.max())) + 1.5]
ax.plot(lims, lims, "--", color="#333333", lw=1.3, label="Equal-cost diagonal $C_A = C_B$")
ax.set_xlim(lims)
ax.set_ylim(lims)
ax.set_xlabel(f"Baseline cost rate $C{ref_pair}$ (cost / time)")
ax.set_ylabel(f"Candidate cost rate $C{best_pair}$ (cost / time)")
ax.legend(loc="upper left", fontsize=7.4)
panel_label(ax, "(b)", x=0.88, y=0.22)

show_figure(fig, "ch13_inventory_sS_crn")

crn_rows = [
    ("Common Random Numbers (CRN)", crn_comp["crn"]["estimate"], crn_comp["crn"]["std_error"], crn_comp["crn"]["ci"][0], crn_comp["crn"]["ci"][1]),
    ("Independent streams", crn_comp["independent"]["estimate"], crn_comp["independent"]["std_error"], crn_comp["independent"]["ci"][0], crn_comp["independent"]["ci"][1]),
]
table(crn_rows, ["comparison method", "Delta cost E[C* - C_ref]", "std error", "95% CI low", "95% CI high"], fmt="%.3f")
print(f"Pilot optimum (s*, S*) = {best_pair} (pilot cost {best_pilot_cost:.2f}) | CRN variance reduction = {crn_comp['variance_reduction']:.2f}x")

# %% [markdown]
# ### How to Read the Figures
#
# - **Figure 13.1 (`ch13_erlang_a_and_machine_repair`):**
#   - *Panel (a) — Erlang-A abandonment verification (Tier 1):* Event-scheduling `des.call_centre` markers fall directly on the exact birth–death CTMC curves across both overloaded ( $c \le 3$, where customer impatience sheds excess load) and underloaded ( $c \ge 5$ ) staffing regimes.
#   - *Panel (b) — Finite-source coupling vs $r = M$ insensitivity (Tier 1):* With $r = 1$ repairer for $M = 10$ machines, heavy-tailed lognormal repairs ( $c_v = 2$ ) depress availability to $0.740$ versus $0.820$ for deterministic repairs because long repairs stall the queue; for exponential repairs ( $0.785$ ), DES coincides with the exact birth–death crosses (`+`). At $r = 10$ (`n_repairers == n_machines`), queueing disappears and all three repair laws converge onto the distribution-insensitive alternating-renewal horizontal line $20 / 22 = 0.9091$.
# - **Figure 13.2 (`ch13_inventory_sS_crn`):**
#   - *Panel (a) — `(s, S)` response surface:* Shows the convex trade-off between stockout penalties at low $s$ (bottom), fixed ordering overhead at small $Q = S - s$ (left), and excess holding costs at high $s$ or $Q$ (top right), with the pilot minimum near $s^{\ast} = 8$, $Q^{\ast} = 20$ ( $S^{\ast} = 28$ ).
#   - *Panel (b) — Common Random Numbers coupling:* On $40$ fresh out-of-sample seeds with dedicated demand-size and lead-time substreams, high-demand realizations push *both* policies upward along a positively correlated cloud strictly below the $45^{\circ}$ equal-cost line, yielding a sharp negative difference interval and $> 3\times$ variance reduction relative to independent streams.
#
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
# - An event-scheduling DES engine requires only a min-heap FEL `(time, seq, callback, args)` with monotonic FIFO tie-breaking and exact piecewise-constant `TimeWeighted` integrators.
# - In shift-bounded simulations (`t_start` to `t_end`), time-weighted queue lengths and server occupancies must be evaluated strictly at `t_end` *before* draining in-progress customers, preventing idle drain-tail dilution.
# - Always anchor a DES model in overlapping analytical limits (Erlang-A birth–death chains, $r = M$ alternating-renewal insensitivity, Cobham priority conservation) and certify simulation-optimized policies out-of-sample with Common Random Numbers.
#
# ### Self-Check Questions
# 1. **Why is reporting the minimum cost observed over a noisy 50-point policy grid biased downward ("winner's curse")?**
#    *Answer:* By Jensen's inequality for the minimum operator, $\mathbb{E}[\min_k \hat{C}_k] \le \min_k \mathbb{E}[\hat{C}_k]$: selecting the empirical minimum preferentially picks policies that enjoyed lucky low-demand random streams during the grid search. Re-evaluating the selected policy on independent out-of-sample seeds removes this selection bias.
# 2. **Why does `machine_repair` depend on repair-time variance when $r = 1$ but become completely insensitive to repair-time variance when $r = M$?**
#    *Answer:* When $r < M$, machines wait in queue behind a busy technician, so waiting times depend on the technician's residual repair life $\mathbb{E}[D^2]/(2\mathbb{E}[D])$. When $r = M$, every machine has a dedicated technician immediately upon failure, decoupling the shop into $M$ independent alternating renewal processes whose steady-state availability $\mathbb{E}[U]/(\mathbb{E}[U] + \mathbb{E}[D])$ depends only on first moments.
# 3. **What subtle synchronization practice preserves high positive correlation when applying Common Random Numbers to two DES policies?**
#    *Answer:* Driving both policies with identical arrival/demand epochs and aligned random draws (or dedicated substreams per random source) keeps customer shocks synchronized; if one policy consumes extra draws from a single shared RNG stream for optional side events, subsequent arrival streams desynchronize and correlation weakens.
#
# ## 6. Exercises
#
# 1. **Call-Centre Abandonment with Customer Retrials (Callbacks):** Extend the 4-agent Erlang-A call-centre DES ( $\lambda = 4.0\text{ h}^{-1}$, $\mu = 1.0\text{ h}^{-1}$, $\theta = 0.5\text{ h}^{-1}$ ) so that each abandoning caller retries after an $\text{Exponential}(\text{mean } 0.5\text{ h})$ delay independently with probability $p_{\text{retry}} \in \{0.0, 0.25, 0.50, 0.75\}$. Measure offered attempts per fresh caller, per-attempt abandonment rate, and the fraction of unique fresh callers permanently lost unserved, explaining why attempt-level logs without caller IDs misjudge customer loss.
# 2. **Continuous vs Periodic Review `(s, S)` Inventory Optimization with CRN:** Optimize $(s, S)$ over $s \in \{4, 6, \dots, 20\}$ and $S - s \in \{10, 15, \dots, 40\}$ separately for continuous review (`review=None`) and periodic review every $2.0$ time units (`review=2.0`). Compare the optimal reorder thresholds $s^{\ast}$ and evaluate the out-of-sample periodic-review cost penalty using substream-synchronized `montecarlo.common_random_numbers` over $40$ fresh replications.
# 3. **Implement It Yourself — Non-Preemptive Priority $M/M/1$ and Cobham's Conservation Law:** Build a two-class non-preemptive priority $M/M/1$ queue on `des.Simulator` (high-priority rate $\lambda_1$, low-priority rate $\lambda_2$, shared service rate $\mu = 1.0$ ). Fixing $\lambda_1 / \lambda_2 = 3 / 5$, sweep total utilisation $\rho = (\lambda_1 + \lambda_2)/\mu \in \{0.4, 0.6, 0.8, 0.9\}$ and verify both class mean waits against **Cobham's exact formula** and **Kleinrock's conservation law** $\rho_1 W_{q,1} + \rho_2 W_{q,2} = \rho W_q^{\text{FCFS}}$.
#
# Compare your implementations and numerical checks with [Worked Solutions · 13](../solutions/13_solutions.ipynb).
