# %% [markdown]
# # Solutions · 12 — Queueing Theory
#
# Worked solutions to the exercises in [Chapter 12](../notebooks/12_queueing_theory.ipynb). Attempt each derivation and implementation yourself before consulting the reference code and verification checks below.
#
# ## Exercise 1
#
# **Problem restatement:** A hospital ward operates $c = 30$ beds with Poisson emergency admissions at $\lambda = 5\text{ day}^{-1}$ and average length of stay $\mathbb{E}[S] = 5\text{ days}$. Compute the exact Erlang B turn-away probability at $30$ beds and determine the minimum bed count required to keep blocking at or below $1\%$. Verify distribution insensitivity at $30$ beds by simulating an $M/G/30/30$ loss ward under exponential, deterministic, and heavy-tailed lognormal ( $c_s = 1.5$ ) lengths of stay.

# %%
import heapq

from engstoch import datasets
from engstoch import output as oa
from engstoch import queues as qu

lam_ward, mean_stay = 5.0, 5.0
a_ward = lam_ward * mean_stay  # 25.0 Erlangs
b_30 = qu.erlang_b(30, a_ward)
c_1pct = next(c for c in range(1, 100) if qu.erlang_b(c, a_ward) <= 0.01)
b_1pct = qu.erlang_b(c_1pct, a_ward)
assert c_1pct == 36 and b_1pct <= 0.01 < qu.erlang_b(c_1pct - 1, a_ward)


def simulate_mgcc_loss(arrivals: np.ndarray, stays: np.ndarray, c_beds: int) -> float:
    """Exact event-heap loss simulation for M/G/c/c (no waiting room)."""
    occupied_end: list[float] = []
    blocked = 0
    for t_arr, s_len in zip(arrivals, stays):
        while occupied_end and occupied_end[0] <= t_arr:
            heapq.heappop(occupied_end)
        if len(occupied_end) < c_beds:
            heapq.heappush(occupied_end, float(t_arr + s_len))
        else:
            blocked += 1
    return blocked / len(arrivals)


n_adm = 250_000
s2_ln15 = math.log(1.0 + 1.5**2)
stay_laws = [
    ("Exponential (cs = 1.0)", lambda n, g: g.exponential(mean_stay, n)),
    ("Deterministic (cs = 0.0)", lambda n, g: np.full(n, mean_stay)),
    ("Lognormal (cs = 1.5)", lambda n, g: g.lognormal(math.log(mean_stay) - 0.5 * s2_ln15, math.sqrt(s2_ln15), n)),
]

ex1_rows = []
for idx, (law_name, sampler) in enumerate(stay_laws):
    arr_w = np.cumsum(R(1210 + idx).exponential(1.0 / lam_ward, n_adm))
    stays_w = sampler(n_adm, R(1220 + idx))
    p_blk = simulate_mgcc_loss(arr_w, stays_w, 30)
    assert abs(p_blk - b_30) < 0.004, f"Insensitivity violated for {law_name}: {p_blk:.4f} vs {b_30:.4f}"
    ex1_rows.append((law_name, b_30, p_blk, p_blk - b_30))

table(ex1_rows, ["length-of-stay distribution", "Erlang B(30, 25)", "simulated blocking", "difference"], fmt="%.4f")
print(f"Minimum beds for <= 1% blocking at 25 Erlangs: c* = {c_1pct} beds (B({c_1pct}, 25) = {b_1pct:.4f})")

# %% [markdown]
# **Interpretation:** At $25$ Erlangs of offered load, $30$ beds turn away $B(30, 25) = 5.26\%$ of arriving patients, and meeting a $1\%$ blocking standard requires $c^{\ast} = 36$ beds ( $B(36, 25) = 0.79\%$ ). Across deterministic, exponential, and heavy-tailed lognormal stays ( $c_s = 1.5$ ), all three $M/G/30/30$ simulations match $0.0526$ to within $\pm 0.0015$, confirming Sevastyanov's insensitivity theorem for pure loss systems.
#
# ## Exercise 2
#
# **Problem restatement:** Two regional help desks each receive $\lambda = 100\text{ calls/h}$ with nominal $4.0\text{ min}$ calls and must answer at least $80\%$ of calls within $20\text{ s}$. Compare the total agents required when the desks operate separately versus as a single pooled $200\text{ calls/h}$ queue. Then filter `call_centre.csv` (`handle_min > 0`) and simulate the pooled queue with resampled empirical handle times across staffing levels around $c^{\ast}$, comparing simulated $\mathbb{P}(W_q \le 20\text{ s})$ and $W_q$ against Erlang C and Allen–Cunneen.

# %%
lam_desk = 100.0 / 60.0  # calls/min
mu_nom = 1.0 / 4.0  # 4-min nominal calls
t_sl = 20.0 / 60.0  # 20 s in minutes

sep_staff = qu.staffing(lam_desk, mu_nom, target=0.80, t=t_sl)
pool_staff = qu.staffing(2.0 * lam_desk, mu_nom, target=0.80, t=t_sl)
agents_saved = 2 * sep_staff["c"] - pool_staff["c"]
assert agents_saved >= 2, "Pooling two 100 call/h queues must save at least 2 agents"

cc_df = pd.read_csv(datasets.path("call_centre.csv"), comment="#")
n_zero = int(np.sum(cc_df["handle_min"].to_numpy() == 0.0))
h_pos = cc_df.loc[cc_df["handle_min"] > 0.0, "handle_min"].to_numpy(dtype=float)
assert n_zero == 82
mean_emp = float(h_pos.mean())
cs2_emp = float(h_pos.var(ddof=1) / (mean_emp**2))

c_scan = list(range(pool_staff["c"] - 2, pool_staff["c"] + 3))
ex2_rows = []
sl_erl_list, sl_sim_list = [], []
for idx, c_val in enumerate(c_scan):
    sl_erl = qu.service_level(2.0 * lam_desk, 1.0 / mean_emp, c_val, t_sl)
    wq_erl_s = qu.mmc(2.0 * lam_desk, 1.0 / mean_emp, c_val)["Wq"] * 60.0
    wq_ac_s = qu.allen_cunneen(2.0 * lam_desk, mean_emp, c_val, ca2=1.0, cs2=cs2_emp) * 60.0
    n_c = 250_000
    arr_p = np.cumsum(R(2210 + idx).exponential(1.0 / (2.0 * lam_desk), n_c))
    srv_p = R(2220 + idx).choice(h_pos, size=n_c, replace=True)
    w_p = qu.simulate_ggc(arr_p, srv_p, c_val)["wait"][20_000:]
    sl_emp = float(np.mean(w_p <= t_sl))
    wq_emp_s = float(w_p.mean() * 60.0)
    sl_erl_list.append(sl_erl)
    sl_sim_list.append(sl_emp)
    ex2_rows.append((c_val, sl_erl, sl_emp, wq_erl_s, wq_ac_s, wq_emp_s))

idx_star = c_scan.index(pool_staff["c"])
assert sl_sim_list[idx_star] > sl_erl_list[idx_star], "Sub-exponential empirical handle times improve service level over Erlang C"

print(
    f"Separate desks: 2 x {sep_staff['c']} = {2 * sep_staff['c']} agents | "
    f"Pooled desk: {pool_staff['c']} agents (saves {agents_saved} agents; removed {n_zero} zero-duration rows)"
)
table(ex2_rows, ["agents c", "Erlang C SL", "M/G/c sim SL", "Erlang C Wq (s)", "Allen-Cunneen Wq (s)", "sim Wq (s)"], fmt="%.3f")

# %% [markdown]
# **Interpretation:** Separate operation requires $2 \times 10 = 20$ agents (each desk at $6.67$ Erlangs), whereas pooling into a single centre of load $13.33$ Erlangs requires only $17$ agents — saving $3$ full-time positions ( $15\%$ of staff) while maintaining the service-level target of $80\%$ within $20\text{ s}$. Resampling the $22{,}100$ positive handle times (`handle_min > 0`, $c_s = 0.786 < 1$ ) raises the service level at $c = 17$ agents from Erlang C's $81.9\%$ to $83.7\%$ and trims mean wait by $(1 + c_s^2)/2 \approx 0.81$, showing that exponential Erlang C is slightly conservative for lognormal talk times.
#
# ## Exercise 3
#
# **Problem restatement:** Write the single-server Lindley recursion $W_{n+1} = \max(0, W_n + S_n - A_{n+1})$ from scratch in pure NumPy and simulate $N = 500{,}000$ customers of an $M/M/1$ queue at $\lambda = 0.8, \mu = 1.0$. Verify both the zero-wait probability atom $\mathbb{P}(W_q = 0) = 1 - \rho$ and the exponential tail $\mathbb{P}(W_q > t) = \rho e^{-(\mu - \lambda) t}$ across $t \in [0, 15]$ with batch-means confidence bands.

# %%
def lindley_from_scratch(interarrivals: np.ndarray, services: np.ndarray) -> np.ndarray:
    """Customer waiting times in a FCFS G/G/1 queue via W_{k} = max(0, W_{k-1} + S_{k-1} - A_{k})."""
    a = np.asarray(interarrivals, dtype=float)
    s = np.asarray(services, dtype=float)
    w = np.zeros(len(s), dtype=float)
    for k in range(1, len(s)):
        diff = w[k - 1] + s[k - 1] - a[k]
        w[k] = diff if diff > 0.0 else 0.0
    return w


lam_l, mu_l, n_cust = 0.8, 1.0, 500_000
ia_l = R(3301).exponential(1.0 / lam_l, n_cust)
sv_l = R(3302).exponential(1.0 / mu_l, n_cust)
w_scratch = lindley_from_scratch(ia_l, sv_l)
assert np.max(np.abs(w_scratch - qu.lindley(ia_l, sv_l))) < 1e-14

w_ss = w_scratch[25_000:]
p_zero_bm = oa.batch_means((w_ss == 0.0).astype(float), n_batches=25)
assert abs(p_zero_bm["estimate"] - (1.0 - lam_l / mu_l)) < 3.0 * p_zero_bm["std_error"]

t_tail = np.linspace(0.0, 15.0, 16)
tail_exact = (lam_l / mu_l) * np.exp(-(mu_l - lam_l) * t_tail)
tail_est, tail_se = [], []
ex3_rows = []
for t_v, ex_v in zip(t_tail, tail_exact):
    bm_t = oa.batch_means((w_ss > t_v).astype(float), n_batches=25)
    tail_est.append(bm_t["estimate"])
    tail_se.append(1.96 * bm_t["std_error"])
    assert abs(bm_t["estimate"] - ex_v) < 3.5 * bm_t["std_error"]
    if t_v in (0.0, 2.0, 5.0, 10.0, 15.0):
        ex3_rows.append((t_v, ex_v, bm_t["estimate"], bm_t["std_error"]))

cols3 = palette(3)
fig, axes = figure(1, 2, width=6.8, height=3.0)

ax = axes[0]
ax.plot(c_scan, [100.0 * v for v in sl_erl_list], "s--", color=cols3[2], lw=1.6, ms=4.5, label="Erlang C ($M/M/c$)")
ax.plot(c_scan, [100.0 * v for v in sl_sim_list], "o-", color=cols3[0], lw=1.7, ms=4.6, label="Empirical handle-time $M/G/c$")
ax.axhline(80.0, ls=":", color="#333333", lw=1.3, label="Target $80\\%$ in $20$ s")
ax.set_xticks(c_scan)
ax.set_xlabel("Pooled staffing $c$ (agents)")
ax.set_ylabel("Service level $\\mathbb{P}(W_q \\leq 20\\ \\mathrm{s})$ (%)")
ax.set_ylim(55.0, 96.0)
ax.legend(loc="lower right", fontsize=7.3)
panel_label(ax, "(a)")

ax = axes[1]
ax.semilogy(t_tail, tail_exact, "-", color=cols3[0], lw=1.8, label=r"Exact $\rho e^{-(\mu - \lambda)t}$")
ax.errorbar(t_tail, tail_est, yerr=tail_se, fmt="o", color=cols3[2], ms=4.0, lw=1.2, capsize=2.5, label="Lindley MC $\\pm 1.96\\ \\mathrm{SE}$")
ax.set_xlabel("Waiting-time threshold $t$ (service units)")
ax.set_ylabel(r"Tail probability $\mathbb{P}(W_q > t)$ (-)")
ax.set_xlim(-0.3, 15.5)
ax.set_ylim(2.5e-2, 1.1)
ax.legend(loc="upper right", fontsize=7.4)
panel_label(ax, "(b)", x=0.05, y=0.14)

show_figure(fig, "sol12_pooling_and_lindley_tail")
print(f"Atom at zero wait P(Wq = 0): simulated = {p_zero_bm['estimate']:.4f} +- {p_zero_bm['std_error']:.4f} (exact 1 - rho = 0.2000)")
table(ex3_rows, ["threshold t", "exact P(Wq > t)", "Lindley batch-means est", "batch-means SE"], fmt="%.4f")

# %% [markdown]
# **Interpretation:** In steady-state $M/M/1$, PASTA ensures an arrival finds the server idle with probability $1 - \rho = 0.2000$ (creating the point mass $\mathbb{P}(W_q = 0) = 0.20$ ), while conditioned on $W_q > 0$ the geometrically distributed backlog of $\text{Exponential}(\mu)$ services sums to an $\text{Exponential}(\mu - \lambda)$ random variable. Notice in panel `(b)` that relative batch-means uncertainty widens in the deep tail $t = 15$ because long waiting excursions occur in strongly autocorrelated busy-period bursts — motivating the systematic output analysis of Chapter 14.
