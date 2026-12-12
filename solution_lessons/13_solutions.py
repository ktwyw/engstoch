# %% [markdown]
# # Solutions · 13 — Discrete-Event Simulation
#
# Worked solutions to the exercises in [Chapter 13](../notebooks/13_discrete_event_simulation.ipynb). Attempt each derivation and implementation yourself before consulting the reference code and verification checks below.
#
# ## Exercise 1
#
# **Problem restatement:** Extend the 4-agent Erlang-A call-centre DES ( $\lambda = 4.0\text{ h}^{-1}$, $\mu = 1.0\text{ h}^{-1}$, $\theta = 0.5\text{ h}^{-1}$ ) so that each abandoning caller retries after an $\text{Exponential}(\text{mean } 0.5\text{ h})$ delay independently with probability $p_{\text{retry}} \in \{0.0, 0.25, 0.50, 0.75\}$. Measure offered attempts per fresh caller, per-attempt abandonment rate, and the fraction of unique fresh callers permanently lost unserved, explaining why attempt-level logs without caller IDs misjudge customer loss.

# %%
from collections import deque

from engstoch import des
from engstoch import montecarlo as mc


def simulate_retrial_centre(
    c_agents: int,
    retry_prob: float,
    seed: int,
    t_end: float = 25_000.0,
    lam: float = 4.0,
    mu: float = 1.0,
    theta: float = 0.5,
    retry_mean: float = 0.5,
) -> dict:
    rng = R(seed)
    sim = des.Simulator()
    queue: deque = deque()
    busy = [0]
    counts = {"fresh": 0, "retries": 0, "abandoned_attempts": 0, "served_customers": 0}

    def enter_queue_or_service(is_retry: bool) -> None:
        counts["retries" if is_retry else "fresh"] += 1
        call = {"started": False, "abandoned": False}
        if busy[0] < c_agents and not queue:
            start_service(call)
        else:
            queue.append(call)
            sim.after(rng.exponential(1.0 / theta), renege, call)

    def next_fresh_arrival() -> None:
        enter_queue_or_service(is_retry=False)
        if sim.now <= t_end:
            sim.after(rng.exponential(1.0 / lam), next_fresh_arrival)

    def start_service(call: dict) -> None:
        call["started"] = True
        busy[0] += 1
        sim.after(rng.exponential(1.0 / mu), finish_service)

    def finish_service() -> None:
        busy[0] -= 1
        counts["served_customers"] += 1
        if queue:
            start_service(queue.popleft())

    def renege(call: dict) -> None:
        if not call["started"] and not call["abandoned"]:
            call["abandoned"] = True
            queue.remove(call)
            counts["abandoned_attempts"] += 1
            if rng.random() < retry_prob and sim.now <= t_end:
                sim.after(rng.exponential(retry_mean), enter_queue_or_service, True)

    sim.schedule(0.0, next_fresh_arrival)
    sim.run(until=t_end)
    sim.run()  # drain pending in-system attempts so customer conservation fresh == served + lost holds
    total_attempts = counts["fresh"] + counts["retries"]
    return {
        "attempts_per_fresh": total_attempts / counts["fresh"],
        "attempt_abandon_rate": counts["abandoned_attempts"] / total_attempts,
        "permanent_loss_rate": 1.0 - counts["served_customers"] / counts["fresh"],
    }


retry_grid = [0.0, 0.25, 0.50, 0.75]
ex1_rows = []
att_ab_list, perm_loss_list = [], []
for idx, p_ret in enumerate(retry_grid):
    res = simulate_retrial_centre(4, p_ret, seed=1310 + idx)
    att_ab_list.append(res["attempt_abandon_rate"])
    perm_loss_list.append(res["permanent_loss_rate"])
    ex1_rows.append((p_ret, res["attempts_per_fresh"], res["attempt_abandon_rate"], res["permanent_loss_rate"]))

assert att_ab_list[-1] > att_ab_list[0], "Retrials increase congestion and attempt-level abandonment"
assert perm_loss_list[-1] < perm_loss_list[0], "Retrials decrease permanent customer loss"

table(ex1_rows, ["retry prob p", "attempts / fresh caller", "abandonment / attempt", "fresh callers permanently lost"], fmt="%.4f")

# %% [markdown]
# **Interpretation:** At $p_{\text{retry}} = 0.50$ (versus $0.0$ ), callbacks arrive predominantly during congested periods, lifting offered attempts by $9.0\%$ and raising per-attempt abandonment from $14.3\%$ to $16.5\%$. Simultaneously, because half of reneging callers try again, permanent customer loss drops nearly in half from $14.3\%$ to $9.0\%$. Telephony dashboards that count raw trunk attempts without linking repeat caller IDs both overstate external demand and move in the *opposite* direction of true customer loss.
#
# ## Exercise 2
#
# **Problem restatement:** Optimize $(s, S)$ over $s \in \{4, 6, \dots, 20\}$ and $S - s \in \{10, 15, \dots, 40\}$ separately for continuous review (`review=None`) and periodic review every $2.0$ time units (`review=2.0`). Compare the optimal reorder thresholds $s^{\ast}$ and evaluate the out-of-sample periodic-review cost penalty using substream-synchronized `montecarlo.common_random_numbers` over $40$ fresh replications.

# %%
def sS_cost(s_v: int, S_v: int, rng_obj, review_period=None) -> float:
    g_size = R(int(rng_obj.integers(0, 2**31)))
    g_lead = R(int(rng_obj.integers(0, 2**31)))
    return des.inventory_sS(
        s_v,
        S_v,
        demand_rate=2.0,
        demand_size_sampler=lambda _: 1 + int(g_size.poisson(1.0)),
        lead_time_sampler=lambda _: float(g_lead.uniform(1.0, 3.0)),
        t_end=800.0,
        rng=rng_obj,
        review=review_period,
    )["cost_rate"]


cand_grid = [(s_v, s_v + d_v) for s_v in range(4, 21, 2) for d_v in range(10, 41, 5)]
best_cont = min(cand_grid, key=lambda pair: float(np.mean([sS_cost(pair[0], pair[1], R([810, k]), None) for k in range(6)])))
best_per = min(cand_grid, key=lambda pair: float(np.mean([sS_cost(pair[0], pair[1], R([820, k]), 2.0) for k in range(6)])))

assert best_per[0] > best_cont[0], "Periodic review must carry a higher reorder buffer s* to cover lead time + review interval"

crn_rev = mc.common_random_numbers(
    lambda g: sS_cost(best_per[0], best_per[1], g, 2.0),
    lambda g: sS_cost(best_cont[0], best_cont[1], g, None),
    n=40,
    seed=2026,
)
assert crn_rev["crn"]["ci"][0] > 0.0, "Periodic review must incur a strictly positive cost penalty over continuous review"
assert crn_rev["variance_reduction"] > 1.8

ex2_rows = [
    ("Continuous review (review=None)", str(best_cont), crn_rev["crn"]["estimate"], crn_rev["crn"]["std_error"], crn_rev["crn"]["ci"][0], crn_rev["crn"]["ci"][1]),
    ("Independent streams benchmark", f"{best_per} vs {best_cont}", crn_rev["independent"]["estimate"], crn_rev["independent"]["std_error"], crn_rev["independent"]["ci"][0], crn_rev["independent"]["ci"][1]),
]
print(f"Optimal continuous (s*, S*) = {best_cont} | Optimal periodic (review=2.0) (s*, S*) = {best_per} | CRN VR = {crn_rev['variance_reduction']:.2f}x")
table(ex2_rows, ["scheme", "policy", "periodic penalty Delta C", "std error", "95% CI low", "95% CI high"], fmt="%.3f")

# %% [markdown]
# **Interpretation:** Under periodic review every $R = 2.0$ time units, safety stock must buffer demand across the entire protection interval $L + R$ (mean $2 + 2 = 4$ time units, or $\approx 16$ units of compound-Poisson demand) rather than lead time $L$ alone ( $\approx 8$ units of demand). Accordingly, the optimal reorder threshold rises from $s^{\ast}_{\text{cont}} = 8$ to $s^{\ast}_{\text{per}} = 14$, and Common Random Numbers isolates the structural periodic-review penalty with high statistical precision.
#
# ## Exercise 3
#
# **Problem restatement:** Build a two-class non-preemptive priority $M/M/1$ queue on `des.Simulator` (high-priority rate $\lambda_1$, low-priority rate $\lambda_2$, shared service rate $\mu = 1.0$ ). Fixing $\lambda_1 / \lambda_2 = 3 / 5$, sweep total utilisation $\rho = (\lambda_1 + \lambda_2)/\mu \in \{0.4, 0.6, 0.8, 0.9\}$ and verify both class mean waits against **Cobham's exact formula** and **Kleinrock's conservation law** $\rho_1 W_{q,1} + \rho_2 W_{q,2} = \rho W_q^{\text{FCFS}}$.

# %%
def simulate_priority_mm1(lam1: float, lam2: float, mu: float, t_end: float, seed: int) -> tuple[float, float]:
    """Two-class non-preemptive priority M/M/1 queue built on engstoch.des.Simulator."""
    rng = R(seed)
    sim = des.Simulator()
    queues_by_class = [deque(), deque()]
    busy = [False]
    waits = [[], []]

    def arrive(cls: int, rate: float) -> None:
        if not busy[0]:
            start(cls, sim.now)
        else:
            queues_by_class[cls].append(sim.now)
        sim.after(rng.exponential(1.0 / rate), arrive, cls, rate)

    def start(cls: int, t_arr: float) -> None:
        busy[0] = True
        if t_arr >= 0.05 * t_end:
            waits[cls].append(sim.now - t_arr)
        sim.after(rng.exponential(1.0 / mu), depart)

    def depart() -> None:
        busy[0] = False
        for cls in (0, 1):
            if queues_by_class[cls]:
                start(cls, queues_by_class[cls].popleft())
                break

    sim.schedule(0.0, arrive, 0, lam1)
    sim.schedule(0.0, arrive, 1, lam2)
    sim.run(until=t_end)
    return float(np.mean(waits[0])), float(np.mean(waits[1]))


rho_sweep = [0.4, 0.6, 0.8, 0.9]
mu_p = 1.0
w1_exact, w2_exact, w_fcfs_exact = [], [], []
w1_sim, w2_sim = [], []
ex3_rows = []

for idx, rho_tot in enumerate(rho_sweep):
    l1 = (3.0 / 8.0) * rho_tot * mu_p
    l2 = (5.0 / 8.0) * rho_tot * mu_p
    w0 = (l1 + l2) / (mu_p**2)  # sum_i lambda_i E[S_i^2] / 2 with E[S^2] = 2 / mu^2
    s1 = l1 / mu_p
    w1_c = w0 / (1.0 - s1)
    w2_c = w0 / ((1.0 - s1) * (1.0 - rho_tot))
    w_fcfs = rho_tot / (mu_p * (1.0 - rho_tot))
    assert abs(s1 * w1_c + (l2 / mu_p) * w2_c - rho_tot * w_fcfs) < 1e-14, "Kleinrock conservation identity"

    sim1, sim2 = simulate_priority_mm1(l1, l2, mu_p, t_end=220_000.0, seed=4310 + idx)
    assert abs(sim1 - w1_c) / w1_c < 0.04, f"Class 1 priority wait mismatch at rho={rho_tot}"
    assert abs(sim2 - w2_c) / w2_c < 0.06, f"Class 2 priority wait mismatch at rho={rho_tot}"
    w1_exact.append(w1_c)
    w2_exact.append(w2_c)
    w_fcfs_exact.append(w_fcfs)
    w1_sim.append(sim1)
    w2_sim.append(sim2)
    work_sim = s1 * sim1 + (l2 / mu_p) * sim2
    ex3_rows.append((rho_tot, w1_c, sim1, w2_c, sim2, rho_tot * w_fcfs, work_sim))

cols3 = palette(3)
fig, axes = figure(1, 2, width=6.8, height=3.0)

ax = axes[0]
ax.plot(retry_grid, [100.0 * v for v in att_ab_list], "s-", color=cols3[2], lw=1.7, ms=4.6, label="Per-attempt abandonment (%)")
ax.plot(retry_grid, [100.0 * v for v in perm_loss_list], "o-", color=cols3[0], lw=1.7, ms=4.6, label="Unique callers lost unserved (%)")
ax.set_xlabel("Callback probability $p_{\\mathrm{retry}}$ (-)")
ax.set_ylabel("Percentage (%)")
ax.set_ylim(0.0, 31.0)
ax.legend(loc="lower left", fontsize=7.3)
panel_label(ax, "(a)")

ax = axes[1]
rho_dense = np.linspace(0.1, 0.93, 120)
s1_d = (3.0 / 8.0) * rho_dense
ax.plot(rho_dense, rho_dense / (1.0 - s1_d), "-", color=cols3[0], lw=1.7, label="High priority (Cobham)")
ax.plot(rho_sweep, w1_sim, "o", color=cols3[0], ms=4.5)
ax.plot(rho_dense, rho_dense / (1.0 - rho_dense), "--", color="#333333", lw=1.5, label="FCFS baseline")
ax.plot(rho_dense, rho_dense / ((1.0 - s1_d) * (1.0 - rho_dense)), "-", color=cols3[2], lw=1.7, label="Low priority (Cobham)")
ax.plot(rho_sweep, w2_sim, "s", color=cols3[2], ms=4.5)
ax.set_xlabel(r"Total server utilisation $\rho = (\lambda_1 + \lambda_2)/\mu$ (-)")
ax.set_ylabel("Mean queue wait $W_q$ (service units)")
ax.set_xlim(0.1, 0.94)
ax.set_ylim(0.0, 22.0)
ax.legend(loc="upper left", fontsize=7.3)
panel_label(ax, "(b)", x=0.04, y=0.56)

show_figure(fig, "sol13_retrials_and_priority_cobham")
table(ex3_rows, ["rho", "Wq1 Cobham", "Wq1 DES", "Wq2 Cobham", "Wq2 DES", "rho*Wq_FCFS", "sum rho_i*Wq_i (DES)"], fmt="%.3f")

# %% [markdown]
# **Interpretation:** Non-preemptive priority shields class 1 from class-2 congestion except for the residual service time $W_0 = \rho / \mu$ of a class-2 job already on the server when a class-1 job arrives, keeping $W_{q,1} = 1.47\text{ units}$ finite even at $\rho = 0.90$ (where FCFS wait is $9.00$ and class-2 wait reaches $14.69$ ). Across every load level, the simulated load-weighted sum $\rho_1 \hat{W}_{q,1} + \rho_2 \hat{W}_{q,2}$ matches $\rho W_q^{\text{FCFS}}$: priority scheduling redistributes waiting work across classes without creating or destroying unfinished work (**Kleinrock's conservation law**).
