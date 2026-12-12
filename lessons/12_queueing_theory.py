# %% [markdown]
# # 12 — Queueing Theory
#
# Queueing systems translate point-process arrivals and Markovian or general service durations into operational performance laws governing telecommunications trunks, hospital wards, cloud clusters, and customer contact centres. This chapter develops exact conservation laws (Little's law), birth–death loss and delay systems ( $M/M/1$, Erlang B, Erlang C, $M/M/c/K$ ), non-Markovian variability laws (Pollaczek–Khinchine, Kingman, Allen–Cunneen), square-root staffing economies of scale, and trace-driven multi-server verification on empirical call-centre handle times.
#
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
# - Apply Little's conservation law $L = \lambda_{\text{eff}} W$ across infinite-buffer, finite-capacity blocking, and customer-abandonment systems, distinguishing service completions (`depart`) from physical system exits (`exit`).
# - Compute multi-server blocking and waiting probabilities at scale via the overflow-free Erlang B recursion and log-space detailed balance for $M/M/c/K$ queues at large buffer capacity $K$.
# - Quantify how service-time variability $c_s^2$ amplifies congestion through the Pollaczek–Khinchine exact formula for $M/G/1$ and the Kingman / Allen–Cunneen approximations for $G/G/c$.
# - Audit empirical handle-time logs (`call_centre.csv`) by filtering zero-duration dropped connections before computing $c_s$ and staffing multi-server pools under Halfin–Whitt square-root scaling.
#
# **Prerequisites:** Chapters 09–11 (Poisson arrivals, renewal theory, and birth–death CTMCs). Primary references: Kleinrock, *Queueing Systems, Vol. 1* (1975); Gross et al., *Fundamentals of Queueing Theory* (2008); Halfin and Whitt, *Operations Research* (1981); Gans, Koole, and Mandelbaum, *Manufacturing & Service Operations Management* (2003).
#
# | Symbol | Meaning | Domain / Units |
# | :--- | :--- | :--- |
# | $\lambda, \mu, c$ | Arrival rate, per-server service rate $1 / \mathbb{E}[S]$, and server count | $\lambda \ge 0$, $\mu > 0$ ( $\text{time}^{-1}$ ), $c \in \mathbb{N}^{+}$ (-) |
# | $a, \rho$ | Offered load $a = \lambda / \mu$ and per-server utilisation $\rho = a / c$ | $a \ge 0$ (Erlangs), $\rho \ge 0$ (-) |
# | $c_a, c_s$ | Coefficients of variation of inter-arrival and service times | $[0, \infty)$ (-) |
# | $L, L_q$ | Time-averaged number of customers in system and waiting in queue | $[0, \infty)$ (customers) |
# | $W, W_q$ | Customer-averaged sojourn time in system and waiting time in queue | $[0, \infty)$ (time units) |
# | $B(c, a), C(c, a)$ | Erlang B loss probability ( $M/G/c/c$ ) and Erlang C delay probability ( $M/M/c$ ) | $[0, 1]$ (-) |
# | $K, \lambda_{\text{eff}}$ | System capacity ( $M/M/c/K$ ) and admitted throughput $\lambda (1 - P_K)$ | $K \ge c$ (-), $\lambda_{\text{eff}} \ge 0$ ( $\text{time}^{-1}$ ) |
#
# ## 2. Physical Principles and Probabilistic Formulation
#
# ### Little's Conservation Law and Birth–Death Multi-Server Queues
# For any ergodic queueing system in which admitted customers arrive at effective rate $\lambda_{\text{eff}}$ and spend mean time $W$ in the system (or $W_q$ in the waiting line), **Little's law** holds independently of arrival, service, or scheduling distributions:
#
# $$
# L = \lambda_{\text{eff}} W, \qquad L_q = \lambda_{\text{eff}} W_q, \qquad W = W_q + \mathbb{E}[S].
# $$
#
# When arrivals are $\text{Poisson}(\lambda)$ and $c$ parallel servers have $\text{Exponential}(\mu)$ service times up to total system capacity $K \ge c$ ( $M/M/c/K$ ), the customer count $N(t) \in \{0, \dots, K\}$ is a birth–death CTMC satisfying detailed balance $p_{n-1} \lambda = p_n \min(n, c)\mu$. Defining offered load $a = \lambda / \mu$:
#
# $$
# p_n = p_0 \prod_{j=1}^{n} \frac{a}{\min(j, c)}, \qquad n = 0, 1, \dots, K, \qquad \lambda_{\text{eff}} = \lambda (1 - p_K).
# $$
#
# Two limits govern telecommunications and service operations:
# 1. **Pure loss system $M/G/c/c$ ( $K = c$, Erlang B ):** Blocking probability $B(c, a) = \frac{a^c / \Gamma(c + 1)}{\sum_{k=0}^c a^k / \Gamma(k + 1)}$ is insensitive to the service distribution beyond its mean (Sevastyanov's theorem) and obeys the exact overflow-free recursion:
#
# $$
# B(0, a) = 1, \qquad B(k, a) = \frac{a B(k - 1, a)}{k + a B(k - 1, a)}, \qquad k = 1, \dots, c.
# $$
#
# 2. **Infinite-buffer delay system $M/M/c$ ( $K \to \infty$ with $\rho = a / c < 1$, Erlang C ):** The probability that an arriving caller must wait is $C(c, a) = \frac{c B(c, a)}{c - a [1 - B(c, a)]}$, and conditioned on waiting, $W_q$ is exponential with rate $c\mu - \lambda$:
#
# $$
# \mathbb{P}(W_q \le t) = 1 - C(c, a) \exp\bigl(-(c\mu - \lambda) t\bigr), \qquad W_q^{M/M/c} = \frac{C(c, a)}{c\mu - \lambda}.
# $$
#
# ### Variability Penalty: Pollaczek–Khinchine, Kingman, and Allen–Cunneen
# Relaxing exponential service in a single-server queue with Poisson arrivals ( $M/G/1$, $\rho = \lambda \mathbb{E}[S] < 1$ ) yields the exact **Pollaczek–Khinchine** formula via the residual service life $\mathbb{E}[S^2]/(2\mathbb{E}[S])$ seen by a PASTA arrival:
#
# $$
# W_q^{M/G/1} = \frac{\lambda \mathbb{E}[S^2]}{2(1 - \rho)} = \frac{\rho \mathbb{E}[S]}{1 - \rho} \left(\frac{1 + c_s^2}{2}\right).
# $$
#
# Deterministic service ( $c_s = 0$ ) halves the $M/M/1$ queue wait, whereas sub-exponential lognormal service with $c_s = 0.80$ scales wait by $(1 + 0.80^2)/2 = 0.82$. For general $G/G/c$ queues, **Allen–Cunneen** (reducing to **Kingman's formula** at $c = 1$ ) scales the Markovian wait by both arrival and service squared coefficients of variation:
#
# $$
# W_q^{G/G/c} \approx W_q^{M/M/c} \left(\frac{c_a^2 + c_s^2}{2}\right).
# $$
#
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# Two numerical and data-accounting watch-outs arise in production queueing codes:
# 1. **Overflow in Direct Factorial / Power Formulas at Large $c$ or $K$:** Evaluating $a^c / \Gamma(c + 1)$ directly at $c = 400, a = 380$ raises an `OverflowError` because $380^{400} \approx 10^{1031} \gg 1.8 \times 10^{308}$. Similarly, in an overloaded finite buffer $M/M/5/1000$ at $\lambda = 50, \mu = 2$ ( $a / c = 5$ ), unnormalized weights grow like $5^{1000} \approx 10^{699}$ and overflow float64. Accumulating detailed-balance log-weights $\ell_n = \sum_{j=1}^n [\ln \lambda - \ln(\min(j, c)\mu)]$ and shifting by $\ell_{\max} = \max_n \ell_n$ before exponentiating (`exp(log_w - max(log_w))`) guarantees bounded weights in $(0, 1]$.
# 2. **Abandonment Accounting (`depart` vs `exit`) in `number_in_system`:** In `queues.simulate_ggc` with customer abandonment, callers who renege after patience $P_k$ never complete service, so `depart[k] = NaN` while physical system departure is `exit[k] = arr[k] + patience[k]`. Passing `exit` counts all callers physically present (waiting plus in service). Passing `depart` must symmetrically omit `NaN` indices from *both* arrival and departure arrays (counting only ultimately served callers); a naive difference `searchsorted(arr, t) - searchsorted(depart, t)` without `np.isfinite(depart)` filtering strands `NaN` entries at the end of `np.sort(depart)` and permanently leaks abandoned callers into $N(t)$ after the queue empties.

# %%
from engstoch import datasets, models
from engstoch import output as oa
from engstoch import queues as qu


def erlang_b_from_scratch(c: int, a: float) -> float:
    """Stable O(c) recursion B(k) = a B(k-1) / (k + a B(k-1)) with iterates strictly in [0, 1]."""
    if a == 0.0:
        return 1.0 if c == 0 else 0.0
    b = 1.0
    for k in range(1, c + 1):
        b = (a * b) / (k + a * b)
    return b


def mmck_logspace_from_scratch(lam: float, mu: float, c: int, K: int) -> np.ndarray:
    """Log-space detailed-balance stationary distribution for M/M/c/K safe at arbitrary K and load."""
    service_rates = np.minimum(np.arange(1, K + 1, dtype=float), float(c)) * mu
    log_w = np.r_[0.0, np.cumsum(math.log(lam) - np.log(service_rates))]
    w = np.exp(log_w - float(np.max(log_w)))
    return w / float(np.sum(w))


# Verification 1: Erlang B at c = 400, a = 380 and overloaded M/M/5/1000
b_scratch = erlang_b_from_scratch(400, 380.0)
b_lib = qu.erlang_b(400, 380.0)
assert abs(b_scratch - b_lib) < 1e-15

overflow_triggered = False
try:
    _ = (380.0**400) / math.factorial(400)
except OverflowError:
    overflow_triggered = True
assert overflow_triggered, "Direct power/factorial evaluation must overflow float64 at c=400, a=380"

p_heavy_scratch = mmck_logspace_from_scratch(50.0, 2.0, 5, 1000)
heavy_lib = qu.mmck(50.0, 2.0, 5, 1000)
assert np.all(np.isfinite(p_heavy_scratch)) and np.max(np.abs(p_heavy_scratch - heavy_lib["p"])) < 1e-15
assert abs(heavy_lib["P_block"] - 0.80) < 1e-6, "At a=25, c=5, K=1000, blocking approaches 1 - c/a = 0.80"
with np.errstate(over="ignore", invalid="ignore"):
    naive_prod = np.cumprod(np.full(1000, 5.0))
assert not np.isfinite(naive_prod[-1]), "Unlogged detailed-balance product 5^1000 overflows float64"

# Verification 2: Abandonment accounting in number_in_system (depart vs exit vs naive NaN leak)
arr_toy = np.array([0.0, 0.2, 0.4, 0.6])
srv_toy = np.array([1.0, 1.0, 1.0, 1.0])
pat_toy = np.array([5.0, 0.05, 5.0, 0.05])  # callers 1 and 3 abandon at t = 0.25 and t = 0.65
sim_toy = qu.simulate_ggc(arr_toy, srv_toy, c=1, patience=pat_toy)
t_probe = np.array([0.3, 0.5, 5.0])

n_total_phys = qu.number_in_system(arr_toy, sim_toy["exit"], t_probe)
n_served_only = qu.number_in_system(arr_toy, sim_toy["depart"], t_probe)
naive_leaked = np.searchsorted(np.sort(arr_toy), t_probe, side="right") - np.searchsorted(
    np.sort(sim_toy["depart"]), t_probe, side="right"
)

assert n_total_phys[-1] == 0 and n_served_only[-1] == 0, "System must empty completely by t = 5.0"
assert naive_leaked[-1] == 2, "Unfiltered NaN departures permanently leak the 2 abandoned callers"

print(f"Erlang B(400, 380) = {b_lib:.6e} (direct formula overflows float64: {overflow_triggered})")
print(f"M/M/5/1000 (a=25): P_block = {heavy_lib['P_block']:.6f}, L = {heavy_lib['L']:.2f}, sum(p) = {heavy_lib['p'].sum():.12f}")
print(f"At t = {t_probe.tolist()}: physical N(t) via 'exit' = {n_total_phys.tolist()}, served N(t) via 'depart' = {n_served_only.tolist()}, naive NaN-leak = {naive_leaked.tolist()}")

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# We now verify the closed-form and simulation tools in `engstoch.queues`:
# 1. **Pollaczek–Khinchine Variability Scaling & Square-Root Staffing (`Figure 12.1`):** Comparing exact $M/G/1$ waiting-time curves across $c_s \in \{0, 0.8, 1.0, 2.0\}$ against Lindley recursion batch-means estimates, paired with Halfin–Whitt economies of scale across offered loads $a \in [4, 1600]$ Erlangs under the standard $80\%$ answered within $20\text{ s}$ service-level target.
# 2. **Little's Law, Finite-Buffer Birth–Death Parity, and Open Jackson Networks:** Confirming $L = \lambda_{\text{eff}} W$ on $M/M/10/15$ (matching `models.mmck_chain`) and solving traffic equations $\Lambda = \gamma + \Lambda R$ for a three-tier Jackson service network.
# 3. **Empirical Handle-Time Hygiene & Allen–Cunneen Call-Centre Audit (`Figure 12.2`):** Inspecting `call_centre.csv`, we filter **`handle_min > 0`** before computing service moments: **`82` rows have `handle_min == 0.0`**, representing dropped connections rather than rapid completed calls. The remaining $22{,}100$ positive handle times follow a lognormal profile with mean $\approx 3.96\text{ min}$ (nominal $4.0\text{ min}$ ) and $c_s \approx 0.79$ (nominal $0.80$ ), reducing waiting times by $(1 + c_s^2)/2 \approx 0.81$ (nominal $0.82$ ) relative to exponential Erlang C predictions.

# %%
# 1. Pollaczek-Khinchine M/G/1 curves + Lindley verification and Halfin-Whitt staffing scaling
rho_grid = np.linspace(0.05, 0.95, 180)
wq_md1 = np.array([qu.mg1(r, 1.0, 1.0)["Wq"] for r in rho_grid])
wq_ln08 = np.array([qu.mg1(r, 1.0, 1.0 + 0.8**2)["Wq"] for r in rho_grid])
wq_mm1 = np.array([qu.mm1(r, 1.0)["Wq"] for r in rho_grid])
wq_cv2 = np.array([qu.mg1(r, 1.0, 1.0 + 2.0**2)["Wq"] for r in rho_grid])

rho_pts = np.array([0.3, 0.5, 0.7, 0.85, 0.92])
lindley_pts = []
for idx, r_val in enumerate(rho_pts):
    n_sim = 250_000
    ia = R(1200 + idx).exponential(1.0 / r_val, n_sim)
    # Lognormal service with mean 1.0 and cs = 0.8 -> E[S^2] = 1.64
    s2_ln = math.log(1.0 + 0.8**2)
    sv = R(1300 + idx).lognormal(-0.5 * s2_ln, math.sqrt(s2_ln), n_sim)
    w_sim = qu.lindley(ia, sv)[25_000:]
    bm_res = oa.batch_means(w_sim, n_batches=25)
    exact_pk = qu.mg1(float(r_val), 1.0, 1.64)["Wq"]
    assert abs(bm_res["estimate"] - exact_pk) < 3.5 * bm_res["std_error"]
    lindley_pts.append(bm_res["estimate"])

loads_a = np.geomspace(4.0, 1600.0, 26)
staff_util, staff_beta = [], []
staff_table_rows = []
for a_val in loads_a:
    lam_pm = a_val / 4.0  # calls/min for 4-min mean handle time
    st = qu.staffing(lam_pm, 0.25, target=0.80, t=20.0 / 60.0)
    staff_util.append(a_val / st["c"])
    staff_beta.append(st["beta"])
for lam_tab in (2.5, 25.0, 250.0, 2500.0):
    st_t = qu.staffing(lam_tab, 0.25, target=0.80, t=20.0 / 60.0)
    staff_table_rows.append((lam_tab, st_t["offered_load"], st_t["c"], st_t["offered_load"] / st_t["c"], st_t["beta"], st_t["service_level"]))

cols4 = palette(4)
fig, axes = figure(1, 2, width=6.8, height=3.1)

ax = axes[0]
ax.plot(rho_grid, wq_cv2, color=cols4[3], lw=1.6, label=r"$M/G/1$, $c_s = 2.0$ ($2.50\times$)")
ax.plot(rho_grid, wq_mm1, "--", color="#333333", lw=1.5, label=r"$M/M/1$, $c_s = 1.0$ ($1.00\times$)")
ax.plot(rho_grid, wq_ln08, color=cols4[0], lw=1.7, label=r"$M/G/1$, $c_s = 0.8$ ($0.82\times$)")
ax.plot(rho_pts, lindley_pts, "o", color=cols4[0], ms=4.2, label="Lindley MC ($c_s = 0.8$)")
ax.plot(rho_grid, wq_md1, color=cols4[1], lw=1.6, label=r"$M/D/1$, $c_s = 0.0$ ($0.50\times$)")
ax.set_xlabel(r"Server utilisation $\rho = \lambda \mathbb{E}[S]$ (-)")
ax.set_ylabel(r"Mean queue wait $W_q / \mathbb{E}[S]$ (-)")
ax.set_xlim(0.05, 0.96)
ax.set_ylim(0.0, 26.0)
ax.legend(loc="upper left", fontsize=7.2)
panel_label(ax, "(a)", x=0.04, y=0.45)

ax = axes[1]
ax.semilogx(loads_a, 100.0 * np.asarray(staff_util), "o-", color=cols4[0], lw=1.7, ms=3.8, label=r"Agent utilisation $100\,a / c^{\ast}$ (%)")
ax.semilogx(loads_a, 100.0 * (np.asarray(staff_beta) / np.sqrt(loads_a)), "s--", color=cols4[3], lw=1.5, ms=3.6, label=r"Safety staffing $100\,(c^{\ast}-a)/a$ (%)")
ax.set_xlabel("Offered load $a = \\lambda / \\mu$ (Erlangs)")
ax.set_ylabel("Percentage of capacity (%)")
ax.set_ylim(0.0, 105.0)
ax.legend(loc="center right", fontsize=7.4)
panel_label(ax, "(b)", x=0.04, y=0.95)

show_figure(fig, "ch12_pollaczek_staffing")
table(staff_table_rows, ["calls / min", "load a (Erl)", "agents c*", "utilisation", "beta=(c*-a)/sqrt(a)", "P(Wq<=20s)"], fmt="%.4g")

# %%
# 2. Little's law, M/M/c/K birth-death parity, and Open Jackson network check
m_10_15 = qu.mmck(12.0, 1.0, 10, 15)
bd_10_15 = models.mmck_chain(12.0, 1.0, 10, 15)
assert np.max(np.abs(m_10_15["p"] - bd_10_15["chain"].stationary())) < 1e-14
assert abs(m_10_15["L"] - qu.little(lam=m_10_15["throughput"], W=m_10_15["W"])) < 1e-14

jack = qu.jackson(
    arrivals=[4.0, 1.0, 0.0],
    routing=[[0.0, 0.6, 0.2], [0.1, 0.0, 0.5], [0.0, 0.0, 0.0]],
    mu=[3.0, 2.5, 2.0],
    servers=[2, 2, 2],
)
assert abs(jack["W_network"] - float(jack["L"].sum()) / 5.0) < 1e-14

# 3. Call-centre handle-time hygiene (filter handle_min > 0) and Allen-Cunneen multi-server verification
cc_df = pd.read_csv(datasets.path("call_centre.csv"), comment="#")
n_dropped_zero = int(np.sum(cc_df["handle_min"].to_numpy() == 0.0))
assert n_dropped_zero == 82, f"Expected 82 zero-duration dropped calls in call_centre.csv, found {n_dropped_zero}"

h_clean = cc_df.loc[cc_df["handle_min"] > 0.0, "handle_min"].to_numpy(dtype=float)
h_mean = float(h_clean.mean())
h_std = float(h_clean.std(ddof=1))
cs_emp = h_std / h_mean
ac_factor_emp = 0.5 * (1.0 + cs_emp**2)

# Compare against raw unfiltered series to quantify the bias of retaining 0.0 dropped connections
h_raw = cc_df["handle_min"].to_numpy(dtype=float)
cs_raw = float(h_raw.std(ddof=1) / h_raw.mean())
assert 3.90 < h_mean < 4.05 and 0.77 < cs_emp < 0.82

lam_cc = 150.0 / 60.0  # 2.5 calls/min -> offered load ~ 9.90 Erlangs
c_levels = [11, 12, 13, 14, 15]
wq_exp_s, wq_ac_s, wq_sim_s, wq_sim_se = [], [], [], []
cc_audit_rows = []
for idx, c_ag in enumerate(c_levels):
    w_mmc = qu.mmc(lam_cc, 1.0 / h_mean, c_ag)["Wq"] * 60.0
    w_ac = qu.allen_cunneen(lam_cc, h_mean, c_ag, ca2=1.0, cs2=cs_emp**2) * 60.0
    n_calls = 240_000
    arr_cc = np.cumsum(R(3100 + idx).exponential(1.0 / lam_cc, n_calls))
    srv_cc = R(3200 + idx).choice(h_clean, size=n_calls, replace=True)
    waits_cc = qu.simulate_ggc(arr_cc, srv_cc, c_ag)["wait"][20_000:] * 60.0
    bm_cc = oa.batch_means(waits_cc, n_batches=20)
    wq_exp_s.append(w_mmc)
    wq_ac_s.append(w_ac)
    wq_sim_s.append(bm_cc["estimate"])
    wq_sim_se.append(1.96 * bm_cc["std_error"])
    cc_audit_rows.append((c_ag, (lam_cc * h_mean) / c_ag, w_mmc, w_ac, bm_cc["estimate"], bm_cc["std_error"]))

assert all(a < e for a, e in zip(wq_ac_s, wq_exp_s)), "Sub-exponential handle times (cs ~ 0.79) must yield Wq below Erlang C"
assert abs(wq_ac_s[1] - wq_sim_s[1]) < 4.0, "Allen-Cunneen must closely track trace-resampled M/G/c wait"

fig, axes = figure(1, 2, width=6.8, height=3.1)

ax = axes[0]
x_h = np.linspace(0.02, 16.0, 250)
mu_ln, sig_ln = models.CALL_CENTRE["service_lognormal"]
pdf_ln = np.exp(-0.5 * ((np.log(x_h) - mu_ln) / sig_ln) ** 2) / (x_h * sig_ln * math.sqrt(2.0 * math.pi))
pdf_exp = (1.0 / 4.0) * np.exp(-x_h / 4.0)
ax.hist(h_clean[h_clean <= 16.0], bins=42, density=True, color=COLORS["ice"], edgecolor=cols4[0], lw=0.6, label=f"Filtered handle_min > 0 ($n={len(h_clean)}$)")
ax.plot(x_h, pdf_ln, color=cols4[0], lw=1.7, label=r"Lognormal ($\mu=4$ min, $c_s=0.80$)")
ax.plot(x_h, pdf_exp, "--", color=cols4[3], lw=1.5, label=r"Exponential ($\mu=4$ min, $c_s=1.00$)")
ax.set_xlabel("Call handle time $S$ (min)")
ax.set_ylabel("Probability density ($\\mathrm{min}^{-1}$)")
ax.set_xlim(0.0, 16.0)
ax.set_ylim(0.0, 0.285)
ax.legend(loc="upper right", fontsize=7.2)
panel_label(ax, "(a)", x=0.88, y=0.52)

ax = axes[1]
ax.plot(c_levels, wq_exp_s, "s--", color=cols4[3], lw=1.6, ms=4.5, label="Erlang C ($M/M/c$, $c_s = 1$)")
ax.plot(c_levels, wq_ac_s, "^-", color=cols4[1], lw=1.6, ms=4.8, label=f"Allen–Cunneen (${ac_factor_emp:.2f}\\times$)")
ax.errorbar(c_levels, wq_sim_s, yerr=wq_sim_se, fmt="o-", color=cols4[0], lw=1.7, ms=4.5, capsize=2.8, label="Trace-resampled $M/G/c$ MC")
ax.set_xticks(c_levels)
ax.set_xlabel("Staffed agents $c$ (servers)")
ax.set_ylabel("Mean queue wait $W_q$ (s)")
ax.legend(loc="upper right", fontsize=7.3)
panel_label(ax, "(b)", x=0.05, y=0.16)

show_figure(fig, "ch12_call_centre_handle_audit")
print(f"call_centre.csv hygiene: dropped 0-min rows = {n_dropped_zero}; positive mean = {h_mean:.3f} min, cs = {cs_emp:.3f} (unfiltered cs = {cs_raw:.3f}), P-K factor = {ac_factor_emp:.3f}")
table(cc_audit_rows, ["agents c", "utilisation", "Erlang C Wq (s)", "Allen-Cunneen Wq (s)", "M/G/c sim Wq (s)", "sim SE (s)"], fmt="%.3f")

# %% [markdown]
# ### How to Read the Figures
#
# - **Figure 12.1 (`ch12_pollaczek_staffing`):**
#   - *Panel (a) — Pollaczek–Khinchine & Lindley verification (Tier 1):* Mean waiting time in units of $\mathbb{E}[S]$ diverges hyperbolically like $\rho / (1 - \rho)$ as $\rho \to 1$, scaled vertically by $(1 + c_s^2)/2$. Eliminating variability ( $M/D/1$ ) cuts waiting times in half relative to $M/M/1$, while Lindley simulations of $250{,}000$ customers at $c_s = 0.8$ (circles) fall directly on the exact $0.82 \times M/M/1$ theoretical curve.
#   - *Panel (b) — Square-root economies of scale:* Under a fixed service-level constraint of $80\%$ answered within $20\text{ s}$ (`queues.staffing`), a centre with load $a = 4$ Erlangs must keep agents idle nearly $43\%$ of the time ( $7$ agents), whereas a centre with load $a = 1{,}000$ Erlangs runs above $98\%$ utilisation because safety capacity $c^{\ast} - a \approx \beta \sqrt{a}$ shrinks relative to $a$ like $a^{-1/2}$.
# - **Figure 12.2 (`ch12_call_centre_handle_audit`):**
#   - *Panel (a) — Empirical data hygiene:* Removing the $82$ dropped-call artifacts (`handle_min == 0.0`) reveals an unimodal lognormal handle-time distribution ( $c_s = 0.786$, mean $3.961\text{ min}$ ) with zero density near $S = 0$, unlike the memoryless exponential curve that peaks at $S = 0$.
#   - *Panel (b) — Multi-server waiting-time audit:* At $150\text{ calls/h}$ ( $a \approx 9.90$ Erlangs), exponential Erlang C overpredicts mean waiting time by roughly $18\%$ to $22\%$ across $c = 11..15$, whereas scaling by $(1 + c_s^2)/2 = 0.809$ (Allen–Cunneen) closely tracks trace-resampled $M/G/c$ simulations.
#
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
# - Little's law $L = \lambda_{\text{eff}} W$ equates time averages and customer averages across arbitrary stable queues, provided $\lambda_{\text{eff}}$ counts only admitted customers when blocking occurs and departures match the occupancy definition (`exit` for total physical customers, `depart` with symmetric `NaN` exclusion for served customers).
# - The Erlang B recursion and log-space detailed balance evaluate multi-server blocking and $M/M/c/K$ distributions without factorial or power overflow at thousands of servers or buffer slots.
# - Waiting times depend linearly on $(c_a^2 + c_s^2)/2$ (exact for $M/G/1$ via Pollaczek–Khinchine, approximate for $G/G/c$ via Allen–Cunneen) and diverge as $(1 - \rho)^{-1}$ near capacity, while pooling servers unlocks Halfin–Whitt $\sqrt{a}$ economies of scale.
#
# ### Self-Check Questions
# 1. **Why must $\lambda$ in Little's law be replaced by $\lambda_{\text{eff}} = \lambda (1 - P_K)$ in an $M/M/c/K$ queue?**
#    *Answer:* Blocked arrivals spend zero time in the system; if $W$ denotes the mean sojourn time of *admitted* customers, conservation of customer-hours applies strictly to the admitted stream $\lambda_{\text{eff}} = \lambda (1 - P_K)$. Equivalently, assigning $W = 0$ to blocked arrivals averages to $W_{\text{all}} = (1 - P_K) W$, giving $\lambda W_{\text{all}} = \lambda_{\text{eff}} W = L$.
# 2. **How do the `82` zero-duration records in `call_centre.csv` distort queueing predictions if left unfiltered?**
#    *Answer:* Retaining `handle_min == 0.0` artificially lowers $\mathbb{E}[S]$ while inflating $c_s$, conflating instantaneous line drops (an arrival-loss phenomenon) with completed agent handle times.
# 3. **Why is Erlang B exact for lognormal hospital stays in $M/G/c/c$, whereas Erlang C is only an approximation for lognormal handle times in $M/G/c$?**
#    *Answer:* By Sevastyanov's insensitivity theorem, pure loss systems without a waiting room ( $K = c$ ) have product-form stationary probabilities depending on the service law solely through $\mathbb{E}[S]$; once a queue forms ( $K > c$ ), waiting customers depend on the residual service life of busy servers, introducing $\mathbb{E}[S^2]$ (and hence $c_s^2$ ).
#
# ## 6. Exercises
#
# 1. **Hospital Ward Loss Sizing and Sevastyanov Insensitivity:** A hospital ward operates $c = 30$ beds with Poisson emergency admissions at $\lambda = 5\text{ day}^{-1}$ and average length of stay $\mathbb{E}[S] = 5\text{ days}$. Compute the exact Erlang B turn-away probability at $30$ beds and determine the minimum bed count required to keep blocking at or below $1\%$. Verify distribution insensitivity at $30$ beds by simulating an $M/G/30/30$ loss ward under exponential, deterministic, and heavy-tailed lognormal ( $c_s = 1.5$ ) lengths of stay.
# 2. **Call-Centre Pooling Economies and Empirical Handle-Time Verification:** Two regional help desks each receive $\lambda = 100\text{ calls/h}$ with nominal $4.0\text{ min}$ calls and must answer at least $80\%$ of calls within $20\text{ s}$. Compare the total agents required when the desks operate separately versus as a single pooled $200\text{ calls/h}$ queue. Then filter `call_centre.csv` (`handle_min > 0`) and simulate the pooled queue with resampled empirical handle times across staffing levels around $c^{\ast}$, comparing simulated $\mathbb{P}(W_q \le 20\text{ s})$ and $W_q$ against Erlang C and Allen–Cunneen.
# 3. **Implement It Yourself — Lindley Recursion and the Mixed Waiting-Time Distribution:** Write the single-server Lindley recursion $W_{n+1} = \max(0, W_n + S_n - A_{n+1})$ from scratch in pure NumPy and simulate $N = 500{,}000$ customers of an $M/M/1$ queue at $\lambda = 0.8, \mu = 1.0$. Verify both the zero-wait probability atom $\mathbb{P}(W_q = 0) = 1 - \rho$ and the exponential tail $\mathbb{P}(W_q > t) = \rho e^{-(\mu - \lambda) t}$ across $t \in [0, 15]$ with batch-means confidence bands.
#
# Compare your implementations and numerical checks with [Worked Solutions · 12](../solutions/12_solutions.ipynb).
