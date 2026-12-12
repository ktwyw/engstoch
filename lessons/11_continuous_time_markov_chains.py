# %% [markdown]
# # 11 — Continuous-Time Markov Chains
#
# A **continuous-time Markov chain** (CTMC) evolves on a discrete state space by holding in each state $i$ for an exponentially distributed duration of rate $q_i$ before jumping to a distinct state $j$ with probability $Q_{ij} / q_i$. Specified completely by its infinitesimal generator matrix $Q$, the CTMC framework unifies repairable multi-state reliability models, finite-capacity birth–death queues, empirical transition-rate estimation under right censoring, and exact stochastic simulation of chemical and epidemiological reaction networks.
#
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
# - Construct generator matrices $Q$, solve Kolmogorov's forward and backward equations via scaling-and-squaring Padé exponentials $P(t) = \exp(Qt)$ and Jensen's uniformisation, and prevent IEEE-754 subnormal underflow at large $\Lambda t$ using mode-centred Fox–Glynn Poisson weights.
# - Derive and compute maximum-likelihood generator estimates $\hat{Q}_{ij} = N_{ij} / T_i$ from continuous-time event logs while properly accounting for right-censored final sojourns.
# - Evaluate product-form stationary distributions of birth–death processes in log-space and solve $Q_{TT} m = -\mathbf{1}$ for expected absorption times.
# - Simulate discrete-molecule and epidemic reaction networks exactly with Gillespie's direct stochastic simulation algorithm (SSA) and approximately with explicit tau-leaping, distinguishing minor early-extinction outbreaks from major epidemics.
#
# **Prerequisites:** Chapters 05–06 (discrete-time Markov chains), Chapter 08 (branching extinction), and Chapter 09 (exponential competing risks). Primary references: Norris, *Markov Chains* (1997, Ch. 2–3); Moler and Van Loan, *SIAM Review* (2003); Fox and Glynn, *Communications of the ACM* (1988); Gillespie, *Journal of Physical Chemistry* (1977).
#
# | Symbol | Meaning | Domain / Units |
# | :--- | :--- | :--- |
# | $Q = (Q_{ij})$ | Infinitesimal generator with $Q_{ij} \ge 0$ ( $i \ne j$ ) and $Q_{ii} = -q_i$ | $\mathbb{R}^{n \times n}$, $\text{time}^{-1}$ |
# | $q_i$ | Total exit rate $\sum_{j \ne i} Q_{ij}$ from state $i$ (mean sojourn $1 / q_i$ ) | $[0, \infty)$, $\text{time}^{-1}$ |
# | $P(t)$ | Transition probability matrix $\exp(Qt)$ with entries $\mathbb{P}(X(t) = j \text{ given } X(0) = i)$ | $[0, 1]^{n \times n}$ (-) |
# | $\Lambda, R$ | Uniformisation dominating rate $\Lambda \ge \max_i q_i$ and stochastic matrix $I + Q / \Lambda$ | $\Lambda > 0$ ( $\text{time}^{-1}$ ), $R \in [0, 1]^{n \times n}$ |
# | $\pi, \nu$ | Stationary distribution of the CTMC ( $\pi Q = 0$ ) and of the embedded jump chain | Probability simplex $\Delta^{n-1}$ (-) |
# | $N_{ij}, T_i$ | Observed transition count $i \to j$ and cumulative occupation time in state $i$ | $N_{ij} \in \mathbb{N}$ (-), $T_i \ge 0$ (time) |
# | $a_r(x), S_{rs}$ | Reaction propensity of channel $r$ at copy-number vector $x$ and stoichiometric update | $a_r \ge 0$ ( $\text{time}^{-1}$ ), $S_{rs} \in \mathbb{Z}$ |
#
# ## 2. Physical Principles and Probabilistic Formulation
#
# ### Kolmogorov Equations, Matrix Exponentials, and Uniformisation
# Because the transition kernel $P(t)$ satisfies the Chapman–Kolmogorov semigroup identity $P(t + s) = P(t) P(s)$ with $P'(0^{+}) = Q$, differentiating yields Kolmogorov's backward and forward differential equations:
#
# $$
# \frac{d}{dt} P(t) = Q P(t) = P(t) Q, \qquad P(0) = I \implies P(t) = \exp(Q t) = \sum_{k=0}^{\infty} \frac{(Q t)^k}{\Gamma(k + 1)}.
# $$
#
# Direct Taylor summation of $(Qt)^k$ suffers from severe alternating-sign cancellation because $Q$ has negative diagonal entries. Two numerically sound alternatives avoid this cancellation:
# 1. **Scaling and squaring with a diagonal $[6/6]$ Padé approximant** (`ctmc.expm`): choose $s \ge 0$ so $\lVert Q t / 2^s \rVert_{\infty} \le 1/2$, approximate $\exp(Q t / 2^s) \approx D_6^{-1} N_6$, and square $s$ times.
# 2. **Uniformisation / Jensen's method** (`CTMC.uniformisation`): choose $\Lambda \ge \max_i q_i$ and define the non-negative stochastic matrix $R = I + Q / \Lambda$. Then $Q = \Lambda (R - I)$, so:
#
# $$
# P(t) = \exp(-\Lambda t I) \exp(\Lambda t R) = \sum_{k=0}^{\infty} w_k(\Lambda t) R^k, \qquad w_k(\Lambda t) = \frac{e^{-\Lambda t} (\Lambda t)^k}{\Gamma(k + 1)}.
# $$
#
# Every summand $w_k R^k$ is non-negative, and truncating the sum to an index window $[k_{\text{lo}}, k_{\text{hi}}]$ yields the guaranteed supremum error bound $\lVert P(t) - \tilde{P}(t) \rVert_{\infty} \le 1 - \sum_{k = k_{\text{lo}}}^{k_{\text{hi}}} w_k(\Lambda t)$.
#
# ### Stationarity, Censoring-Aware MLE, and Gillespie SSA
# For an irreducible finite CTMC, the unique stationary vector $\pi$ solves $\pi Q = 0$ with $\sum_i \pi_i = 1$, or equivalently reweights the embedded jump chain's invariant distribution $\nu$ by mean holding times: $\pi_i \propto \nu_i / q_i$.
#
# Given a continuous record of state transitions on $[0, T_{\text{obs}}]$ with transition counts $N_{ij}$ and total occupation durations $T_i$ (including the right-censored final sojourn $[t_{\text{last}}, T_{\text{obs}}]$ ), the log-likelihood separates across states:
#
# $$
# \ell(Q) = \sum_{i} \Biggl( \sum_{j \ne i} N_{ij} \ln Q_{ij} - q_i T_i \Biggr) \implies \hat{Q}_{ij} = \frac{N_{ij}}{T_i}, \qquad \operatorname{SE}(\hat{Q}_{ij}) = \frac{\sqrt{N_{ij}}}{T_i} \quad (i \ne j).
# $$
#
# For molecular or epidemiological populations $x \in \mathbb{N}^d$ with $M$ reaction channels of stoichiometric rows $S_r$ and propensities $a_r(x)$, the state space is too large to assemble $Q$ explicitly. **Gillespie's direct method** samples exact CTMC trajectories by drawing the next reaction waiting time $\Delta t \sim \text{Exponential}(a_0(x))$ with $a_0(x) = \sum_{r=1}^M a_r(x)$ and selecting channel $r$ with probability $a_r(x) / a_0(x)$.
#
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# **Numerical Watch-Out (Subnormal Underflow of Naive $w_0 = \exp(-\Lambda t)$ in Uniformisation):** A textbook implementation of uniformisation initializes $w_0 = \exp(-\Lambda t)$ and recurses upward via $w_k = w_{k-1} (\Lambda t) / k$. In IEEE-754 double precision, the smallest normal float is $\approx 2.225 \times 10^{-308}$ ( $\Lambda t \approx 708.4$ ) and the smallest subnormal quantum is $2^{-1074} \approx 4.94 \times 10^{-324}$ ( $\Lambda t \approx 745.1$ ).
# - At $\Lambda t = 744.0$, $\exp(-744.0) \approx 7.78 \times 10^{-324}$ rounds to the 1-bit subnormal value $9.88 \times 10^{-324}$, introducing a $+27\%$ quantization error that scales every subsequent weight and destroys row stochasticity (rows sum to $1.288$ instead of $1.0$ ).
# - Beyond $\Lambda t \approx 745.2$ (for instance, $\Lambda t = 750.0$ ), $w_0$ underflows identically to $0.0$, so the naive recursion returns the **zero matrix**.
#
# Mode-centred **Fox–Glynn summation** eliminates this failure by anchoring at the Poisson mode $m = \lfloor \Lambda t \rfloor$ in log-space — $w_m = \exp(-\Lambda t + m \ln(\Lambda t) - \ln \Gamma(m + 1))$, which stays $O((\Lambda t)^{-1/2})$ — and expanding outward to both smaller and larger indices until the accumulated mass exceeds $1 - \text{tol}$.

# %%
from engstoch import ctmc, datasets, models


def uniformise_naive_forward(Q: np.ndarray, t: float) -> np.ndarray:
    """Watch-out implementation: naive forward sum from w_0 = exp(-Lambda t) up to K_max."""
    rates = -np.diag(Q)
    lam = float(np.max(rates))
    lt = lam * t
    Rm = np.eye(len(Q)) + Q / lam
    w = math.exp(-lt)
    Rk = np.eye(len(Q))
    P = w * Rk
    k_max = int(math.ceil(lt + 8.5 * math.sqrt(max(lt, 1.0)) + 25.0))
    for k in range(1, k_max + 1):
        w = w * lt / k
        if w == 0.0:
            break
        Rk = Rk @ Rm
        P = P + w * Rk
    return P


def uniformise_mode_centred(Q: np.ndarray, t: float, tol: float = 1e-12) -> tuple[np.ndarray, int]:
    """From-scratch mode-centred Fox-Glynn uniformisation safe across arbitrary Lambda t."""
    lam = float(np.max(-np.diag(Q)))
    if t == 0.0 or lam == 0.0:
        return np.eye(len(Q)), 1
    lt = lam * t
    Rm = np.eye(len(Q)) + Q / lam
    mode = int(math.floor(lt))
    w_mode = math.exp(-lt + mode * math.log(lt) - math.lgamma(mode + 1.0))
    lo = hi = mode
    w_lo = w_hi = w_mode
    weights = {mode: w_mode}
    acc = w_mode
    while 1.0 - acc > tol and (hi - lo) < 200_000:
        cand_dn = (w_lo * lo / lt) if lo > 0 else 0.0
        cand_up = w_hi * lt / (hi + 1)
        if cand_dn == 0.0 and cand_up == 0.0:
            break
        if cand_dn >= cand_up and lo > 0:
            lo -= 1
            w_lo = cand_dn
            weights[lo] = w_lo
            acc += w_lo
        else:
            hi += 1
            w_hi = cand_up
            weights[hi] = w_hi
            acc += w_hi
    Rk = np.linalg.matrix_power(Rm, lo) if lo > 0 else np.eye(len(Q))
    P = weights[lo] * Rk
    for k in range(lo + 1, hi + 1):
        Rk = Rk @ Rm
        P = P + weights[k] * Rk
    return P, hi - lo + 1


Q_stiff = np.array([[-200.0, 150.0, 50.0], [80.0, -180.0, 100.0], [60.0, 90.0, -150.0]])
chain_stiff = ctmc.CTMC(Q_stiff)

uf_rows = []
for t_test in (0.25, 3.72, 3.73):  # Lambda * t = 50.0, 744.0 (1-bit subnormal), 746.0 (zero underflow)
    lt_val = 200.0 * t_test
    P_expm = chain_stiff.transition_matrix(t_test)
    P_naive = uniformise_naive_forward(Q_stiff, t_test)
    P_fg, n_terms = uniformise_mode_centred(Q_stiff, t_test, tol=1e-13)
    P_lib = chain_stiff.uniformisation(t_test, tol=1e-13)["P"]
    assert np.max(np.abs(P_fg - P_lib)) < 1e-14, "From-scratch Fox-Glynn must match CTMC.uniformisation"
    assert np.max(np.abs(P_lib - P_expm)) < 1e-12, "Mode-centred uniformisation must match expm to < 1e-12"
    uf_rows.append(
        (
            lt_val,
            math.exp(-lt_val),
            float(P_naive[0].sum()),
            float(np.max(np.abs(P_naive - P_expm))),
            float(np.max(np.abs(P_lib - P_expm))),
            n_terms,
        )
    )

assert abs(uf_rows[1][2] - 1.0) > 0.25, "At Lambda t = 744, subnormal w_0 quantizes and corrupts naive row sums"
assert uf_rows[2][2] == 0.0, "At Lambda t = 746, naive w_0 underflows to 0.0 and returns the zero matrix"

table(
    uf_rows,
    ["Lambda*t", "exp(-Lambda*t)", "naive row sum", "naive err vs expm", "Fox-Glynn err vs expm", "terms"],
    fmt="%.3e",
)

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# We now apply `engstoch.ctmc` across three engineering and biological benchmarks:
# 1. **Repairable Machine Dynamics & Right-Censored Event-Log Inference (`Figure 11.1`):** Evaluating $P(t)$ and stationary availability of `models.machine()`, then inferring $\hat{Q}$ from the two-year factory record `machine_log.csv` ( $T_{\text{obs}} = 17{,}520\text{ h}$ ). Crucially, the final row `log.iloc[-1]` records an entry into `"up"` at $t = 17{,}495.82\text{ h}$ that is **right-censored** when logging ends at $17{,}520.0\text{ h}$; `ctmc.estimate_generator` includes those final $24.18\text{ h}$ in $T_{\text{up}}$ without fabricating a failure transition.
# 2. **Birth–Death Queue Parity & Absorption Times:** Verifying log-space detailed balance on $M/M/1/30$ and solving $Q_{TT} m = -\mathbf{1}$ for mean extinction times of a capped population process.
# 3. **Bimodal Stochastic SIR Epidemics & Gene-Expression Bursting (`Figure 11.2`):** Simulating $N = 500$ individuals with $I_0 = 3$ and $R_0 = 3.0$ via `ctmc.gillespie`, visually separating minor early-extinction outbreaks ( $R(\infty) < 50$, branching approximation $(1 / R_0)^{I_0} = 1 / 27 \approx 0.037$ ) from major Kermack–McKendrick epidemics, and verifying translational bursting Fano factors via SSA and tau-leaping.

# %%
# 1. Machine CTMC transient evolution and right-censored MLE on machine_log.csv
mach = models.machine()
c_mach, Q_true = mach["chain"], mach["Q"]
pi_true = c_mach.stationary()
assert np.max(np.abs(pi_true - c_mach.stationary_via_jump_chain())) < 1e-14

log_df = pd.read_csv(datasets.path("machine_log.csv"), comment="#")
T_obs = 17_520.0
state_map = {name: idx for idx, name in enumerate(c_mach.states)}
times_arr = log_df["time_h"].to_numpy(dtype=float)
states_arr = log_df["state"].map(state_map).to_numpy(dtype=int)

# Verify right-censoring of the final sojourn log.iloc[-1]
last_row = log_df.iloc[-1]
censored_tail_h = T_obs - float(last_row["time_h"])
assert last_row["state"] == "up" and censored_tail_h > 0.0

est = ctmc.estimate_generator(times_arr, states_arr, T_obs, n_states=3)
Q_hat, Q_se = est["Q"], est["std_error"]

# Check exponentiality (cv ~ 1) on uncensored completed sojourns only (exclude iloc[-1])
durations = np.diff(np.r_[times_arr, T_obs])
completed_dur = durations[:-1]
completed_st = log_df["state"].to_numpy()[:-1]
soj_rows = []
for s_idx, s_name in enumerate(c_mach.states):
    d_s = completed_dur[completed_st == s_name]
    cv_s = float(d_s.std(ddof=1) / d_s.mean())
    assert 0.90 < cv_s < 1.10, f"Completed {s_name} sojourns should have exponential cv near 1"
    soj_rows.append((s_name, len(d_s), float(d_s.mean()), 1.0 / c_mach.rates[s_idx], cv_s, float(est["occupation_time"][s_idx])))

table(soj_rows, ["state", "completed sojourns", "mean sojourn (h)", "true 1/q_i (h)", "empirical cv", "total T_i (h)"], fmt="%.3f")
print(f"Right-censored final sojourn (iloc[-1]): state='{last_row['state']}', entered at {last_row['time_h']:.2f} h, censored duration = {censored_tail_h:.2f} h")

t_grid = np.linspace(0.0, 25.0, 150)
P_curve = np.array([c_mach.transition_matrix(float(tt))[0] for tt in t_grid])
t_dots = np.linspace(1.0, 24.0, 9)
P_unif = np.array([c_mach.uniformisation(float(tt))["P"][0] for tt in t_dots])
assert np.max(np.abs(P_unif - np.array([c_mach.transition_matrix(float(tt))[0] for tt in t_dots]))) < 1e-12

transitions = [
    (0, 1, r"up $\to$ deg"),
    (0, 2, r"up $\to$ down"),
    (1, 0, r"deg $\to$ up"),
    (1, 2, r"deg $\to$ down"),
    (2, 0, r"down $\to$ up"),
]
q_true_vals = np.array([Q_true[i, j] for i, j, _ in transitions])
q_hat_vals = np.array([Q_hat[i, j] for i, j, _ in transitions])
q_ci95 = np.array([1.96 * Q_se[i, j] for i, j, _ in transitions])
assert bool(np.all(np.abs(q_hat_vals - q_true_vals) <= 3.0 * (q_ci95 / 1.96))), "MLE rates must lie within simultaneous 3-SE band of true Q"

cols3 = palette(3)
fig, axes = figure(1, 2, width=6.8, height=3.1)

ax = axes[0]
for j, (sname, col) in enumerate(zip(c_mach.states, cols3)):
    ax.plot(t_grid, P_curve[:, j], color=col, lw=1.7, label=f"$P_{{\\mathrm{{up}},\\mathrm{{{sname}}}}}(t)$")
    ax.plot(t_dots, P_unif[:, j], "o", color=col, ms=3.8)
    ax.axhline(pi_true[j], ls="--", color=col, lw=1.0, alpha=0.75)
ax.set_xlabel("Elapsed time $t$ (h)")
ax.set_ylabel("Transition probability (-)")
ax.set_xlim(0.0, 25.0)
ax.set_ylim(-0.02, 1.03)
ax.legend(loc="center right", fontsize=7.6)
panel_label(ax, "(a)", x=0.03, y=0.82)

ax = axes[1]
ypos = np.arange(len(transitions))
ax.errorbar(q_hat_vals, ypos - 0.10, xerr=q_ci95, fmt="o", color=cols3[0], ms=4.5, lw=1.4, capsize=2.5, label=r"MLE $\hat{Q}_{ij} \pm 1.96\ \mathrm{SE}$")
ax.plot(q_true_vals, ypos + 0.10, "s", color=cols3[2], ms=4.8, label=r"True rate $Q_{ij}$")
ax.set_yticks(ypos)
ax.set_yticklabels([lbl for _, _, lbl in transitions])
ax.set_xlabel(r"Transition rate ($\mathrm{h}^{-1}$)")
ax.set_xlim(-0.05, 1.25)
ax.legend(loc="lower right", fontsize=7.5)
panel_label(ax, "(b)", x=0.88, y=0.95)

show_figure(fig, "ch11_machine_log_inference")

# %%
# 2. Birth-death detailed balance and absorption times + Stochastic SIR & Gene Expression
bd30 = ctmc.birth_death([0.8] * 30, [1.0] * 30)
exact_mm1_30 = (1.0 - 0.8) * (0.8 ** np.arange(31)) / (1.0 - 0.8**31)
assert np.max(np.abs(bd30["stationary"] - exact_mm1_30)) < 1e-14

Q_pop = np.array(
    [
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, -2.5, 1.5, 0.0, 0.0],
        [0.0, 2.0, -5.0, 3.0, 0.0],
        [0.0, 0.0, 3.0, -7.5, 4.5],
        [0.0, 0.0, 0.0, 4.0, -4.0],
    ]
)
pop_chain = ctmc.CTMC(Q_pop)
abs_res = pop_chain.absorption_times()
mc_ext = [pop_chain.simulate(1e6, 1, R(4100 + k))["times"][-1] for k in range(2500)]
assert abs(float(np.mean(mc_ext)) - float(abs_res["expected_time"][0])) < 3.5 * float(np.std(mc_ext, ddof=1) / math.sqrt(2500))

# Stochastic SIR (N = 500, beta = 0.3, gamma = 0.1, I0 = 3 -> R0 = 3.0)
sir_mod = models.sir(N=500, beta=0.3, gamma=0.1, I0=3)
n_sir = 400
minor_paths, major_paths = [], []
final_R = np.empty(n_sir, dtype=int)
for k in range(n_sir):
    path = ctmc.gillespie(sir_mod["x0"], sir_mod["stoich"], sir_mod["propensity"], 220.0, R(5000 + k))
    r_inf = int(path["x"][-1, 2])
    final_R[k] = r_inf
    if r_inf < 50 and len(minor_paths) < 12:
        minor_paths.append(path)
    elif r_inf >= 50 and len(major_paths) < 22:
        major_paths.append(path)

p_minor_obs = float(np.mean(final_R < 50))
p_minor_branch = (1.0 / sir_mod["R0"]) ** 3
# Deterministic Kermack-McKendrick final-size root z* = 1 - exp(-R0 * z*)
z_star = 0.94
for _ in range(30):
    z_star = 1.0 - math.exp(-sir_mod["R0"] * z_star)
assert abs(p_minor_obs - p_minor_branch) < 0.03, "Minor outbreak fraction must match branching estimate (1/R0)^I0"
assert abs(float(final_R[final_R >= 50].mean()) / 500.0 - z_star) < 0.02

# Gene expression translational bursting check (SSA vs tau-leaping)
ge = models.gene_expression()
ge_ssa = ctmc.gillespie(ge["x0"], ge["stoich"], ge["propensity"], 1600.0, R(6100))
ge_grid = np.linspace(150.0, 1600.0, 4500)
prot_ssa = ctmc.sample_path_at(ge_ssa["t"], ge_ssa["x"][:, 1], ge_grid)
ge_tl = ctmc.tau_leap(ge["x0"], ge["stoich"], ge["propensity"], 1600.0, 0.05, R(6101))
prot_tl = ge_tl["x"][3000:, 1]
fano_ssa = float(prot_ssa.var() / prot_ssa.mean())
fano_tl = float(prot_tl.var() / prot_tl.mean())
assert abs(float(prot_ssa.mean()) - ge["mean_protein"]) < 35.0
assert 4.0 < fano_ssa < 7.2, f"Expected super-Poisson translational bursting Fano ~ {ge['fano_protein']:.2f}"

col_minor = COLORS["cobalt"]
col_major = COLORS["crimson"]
fig, axes = figure(1, 2, width=6.8, height=3.1)

ax = axes[0]
for idx, p in enumerate(major_paths):
    ax.step(p["t"], p["x"][:, 1], where="post", color=col_major, lw=0.85, alpha=0.45, label="Major epidemics ($R(\\infty) \\geq 50$)" if idx == 0 else None)
for idx, p in enumerate(minor_paths):
    ax.step(p["t"], p["x"][:, 1], where="post", color=col_minor, lw=1.35, alpha=0.90, label="Minor outbreaks ($R(\\infty) < 50$)" if idx == 0 else None)
ax.annotate(
    "Major Kermack–McKendrick\nepidemic wave",
    xy=(36.0, 155.0),
    xytext=(58.0, 168.0),
    color=col_major,
    fontsize=7.8,
    arrowprops={"arrowstyle": "->", "color": col_major, "lw": 1.0},
)
ax.annotate(
    "Early stochastic\nextinction ($R(\\infty) < 50$)",
    xy=(8.0, 6.0),
    xytext=(54.0, 42.0),
    color=col_minor,
    fontsize=7.8,
    arrowprops={"arrowstyle": "->", "color": col_minor, "lw": 1.0},
)
ax.set_xlabel("Time $t$ (days)")
ax.set_ylabel("Infectious count $I(t)$ (individuals)")
ax.set_xlim(0.0, 130.0)
ax.set_ylim(0.0, 215.0)
ax.legend(loc="upper right", fontsize=7.4)
panel_label(ax, "(a)")

ax = axes[1]
bins = np.linspace(0.0, 1.0, 36)
frac_minor = final_R[final_R < 50] / 500.0
frac_major = final_R[final_R >= 50] / 500.0
weights_minor = np.full(len(frac_minor), 1.0 / n_sir)
weights_major = np.full(len(frac_major), 1.0 / n_sir)
ax.hist(frac_minor, bins=bins, weights=weights_minor, color=col_minor, alpha=0.88, label=f"Minor branch ({100*p_minor_obs:.1f}%)")
ax.hist(frac_major, bins=bins, weights=weights_major, color=col_major, alpha=0.82, label=f"Major branch ({100*(1-p_minor_obs):.1f}%)")
ax.axvline(z_star, ls="--", color="#333333", lw=1.3, label=f"ODE final size $z^{{\\ast}} = {z_star:.2f}$")
ax.annotate(
    f"Branching extinction\n$(1/R_0)^{{I_0}} = {p_minor_branch:.3f}$",
    xy=(0.02, max(p_minor_obs, 0.03)),
    xytext=(0.16, 0.16),
    color=col_minor,
    fontsize=7.7,
    arrowprops={"arrowstyle": "->", "color": col_minor, "lw": 1.0},
)
ax.annotate(
    f"Epidemic peak\nnear $z^{{\\ast}} = {z_star:.2f}$",
    xy=(z_star - 0.01, 0.30),
    xytext=(0.45, 0.33),
    color=col_major,
    fontsize=7.7,
    arrowprops={"arrowstyle": "->", "color": col_major, "lw": 1.0},
)
ax.set_xlabel(r"Final infected fraction $R(\infty) / N$ (-)")
ax.set_ylabel("Empirical probability per bin (-)")
ax.set_xlim(0.0, 1.02)
ax.set_ylim(0.0, 0.56)
ax.legend(loc="upper left", fontsize=7.3)
panel_label(ax, "(b)", x=0.62, y=0.95)

show_figure(fig, "ch11_sir_bimodal_epidemic")

sir_ge_rows = [
    ("SIR minor outbreak P(R_inf < 50)", p_minor_branch, p_minor_obs),
    ("SIR major epidemic mean R_inf / N", z_star, float(frac_major.mean())),
    ("Gene expression mean protein", ge["mean_protein"], float(prot_ssa.mean())),
    ("Gene expression protein Fano (SSA)", ge["fano_protein"], fano_ssa),
    ("Gene expression protein Fano (tau=0.05)", ge["fano_protein"], fano_tl),
]
table(sir_ge_rows, ["observable", "analytical / asymptotic theory", "stochastic simulation"], fmt="%.4g")

# %% [markdown]
# ### How to Read the Figures
#
# - **Figure 11.1 (`ch11_machine_log_inference`):**
#   - *Panel (a) — Semigroup parity (Tier 1):* Plots exact Padé scaling-and-squaring curves $P_{\text{up}, j}(t) = [\exp(Qt)]_{0j}$ (solid lines) overlaid with mode-centred uniformisation evaluations (circles) and stationary limits $\pi_j$ (dashed lines). Starting `"up"`, the machine relaxes exponentially to steady-state availability $1 - \pi_{\text{down}} = 0.9462$ within roughly $10\text{ h}$.
#   - *Panel (b) — Synthetic parameter recovery with right censoring (Tier 2):* Compares 95% confidence intervals $\hat{Q}_{ij} \pm 1.96 \sqrt{N_{ij}} / T_i$ recovered from the factory log `machine_log.csv` with $2{,}355$ events ( $T_{\text{obs}} = 17{,}520\text{ h}$, including the right-censored final `"up"` sojourn `iloc[-1]` ) against true generating rates (crimson squares). Four of the five pointwise 95% intervals contain the true rate and all five lie within $2.72$ standard errors (well inside the simultaneous Bonferroni 99% band).
# - **Figure 11.2 (`ch11_sir_bimodal_epidemic`):**
#   - *Panel (a) — Bifurcating stochastic trajectories:* Displays Gillespie SSA trajectories of $I(t)$ for $N = 500$, $I_0 = 3$, $R_0 = 3.0$. Cobalt trajectories undergo rapid early demographic extinction before depleting susceptibles, whereas crimson trajectories escape the initial bottleneck and trace full Kermack–McKendrick epidemic waves peaking near $I \approx 150$.
#   - *Panel (b) — Bimodal final-size distribution:* Histogram of $R(\infty)/N$ across $400$ runs separates into two disjoint regimes that a deterministic ODE cannot represent simultaneously: a cobalt extinction spike at $R(\infty) < 50$ matching the Galton–Watson branching probability $(1 / R_0)^{I_0} = 0.037$, and a crimson epidemic bell centered near the transcendental ODE final-size root $z^{\ast} \approx 0.940$.
#
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
# - $P(t) = \exp(Qt)$ solves Kolmogorov's differential equations; scaling-and-squaring Padé approximants run in $O(n^3 \log(\lVert Qt \rVert))$ time, while uniformisation writes $P(t)$ as a positive Poisson mixture of $R = I + Q / \Lambda$ with an exact tail-truncation bound, provided Poisson weights are summed outward from mode $\lfloor \Lambda t \rfloor$ to prevent $\exp(-\Lambda t)$ underflow.
# - Maximum-likelihood estimation $\hat{Q}_{ij} = N_{ij} / T_i$ naturally handles right censoring at the end of an observation window: the incomplete final sojourn adds duration to $T_i$ without incrementing $N_{ij}$.
# - When molecular or individual counts are small, demographic stochasticity produces phenomena absent from mean-field ODEs, including early epidemic extinction $(1 / R_0)^{I_0}$, Lotka–Volterra predator extinction, and translational bursting.
#
# ### Self-Check Questions
# 1. **Why is the stationary CTMC probability $\pi_i$ proportional to $\nu_i / q_i$ rather than equal to the embedded jump-chain probability $\nu_i$?**
#    *Answer:* The embedded jump chain counts *visits* without regard to duration. By the renewal-reward theorem, the fraction of continuous time spent in state $i$ equals the visit frequency $\nu_i$ multiplied by the mean duration $1 / q_i$ of each visit, normalized over all states.
# 2. **What bias arises if an analyst discards the final right-censored row `iloc[-1]` of `machine_log.csv` (truncating $T_{\text{obs}}$ back to the last jump time $t_{\text{last}}$ ) instead of keeping $[t_{\text{last}}, T_{\text{obs}}]$?**
#    *Answer:* Stopping the clock at random jump epoch $t_{\text{last}}$ selectively omits a conditioned tail of time spent in `"up"`, underestimating $T_{\text{up}}$ and upward-biasing $\hat{Q}_{\text{up}, j}$; on long records the bias is $O(1 / N_{\text{jumps}})$, whereas on short reliability tests with few failures ignoring right-censored survivors severely overstates failure rates.
# 3. **When does explicit tau-leaping fail even if $\tau$ looks small compared with macroscopic timescales?**
#    *Answer:* When any reactant species has a copy number near zero (such as $1$ to $5$ molecules or predators in a trough), an unbounded Poisson draw $\text{Poisson}(a_r(x)\tau)$ can fire more reactions than available molecules, producing non-physical negative counts that must be clipped or reverted to exact SSA.
#
# ## 6. Exercises
#
# 1. **First-Passage Failure Probability Within 24 Hours:** For the three-state repairable machine (`models.machine()`), compute the exact probability that a machine starting `"up"` at $t = 0$ visits `"down"` at least once during $[0, 24]\text{ h}$ by making `"down"` absorbing and evaluating $\exp(Q_{\text{abs}} \cdot 24)$. Contrast this first-passage failure risk against the point unavailability $P_{\text{up, down}}(24\text{ h})$ of the repairable machine, compute the exact mean time to first failure via `CTMC.absorption_times`, and verify across $[0, 48]\text{ h}$ by Monte Carlo simulation.
# 2. **Demographic Extinction in Stochastic Lotka–Volterra Dynamics:** Using `models.lotka_volterra()`, run Gillespie SSA ensembles ( $80$ trajectories per setting up to $t_{\text{end}} = 50$ ) from four initial populations $(X_0, Y_0) \in \{(50, 100), (100, 50), (20, 20), (200, 20)\}$. Estimate the probability that predators go extinct by $t = 50$ with Wilson 95% intervals, explain why orbits far from the deterministic fixed point $(c / b, a / b) = (120, 200)$ suffer higher extinction risk, and plot sample stochastic phase-plane trajectories alongside a surviving oscillatory cycle.
# 3. **Implement It Yourself — Mode-Centred Uniformisation Across Stiff Horizons:** Write a standalone mode-centred uniformisation function that computes Poisson weights outward from $m = \lfloor \Lambda t \rfloor$ using `math.lgamma(m + 1)` until tail mass $1 - \sum w_k \le 10^{-13}$. Verify that your implementation matches `CTMC.transition_matrix` to within $10^{-12}$ on `models.machine()` at $t \in \{1, 10, 100\}\text{ h}$ as well as at $\Lambda t = 800$ where naive $\exp(-\Lambda t)$ underflows to zero, and plot the number of retained Poisson terms against $\sqrt{\Lambda t}$.
#
# Compare your implementations and numerical checks with [Worked Solutions · 11](../solutions/11_solutions.ipynb).
