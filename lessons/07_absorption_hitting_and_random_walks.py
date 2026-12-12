# %% [markdown]
# # 07 · Absorption, Hitting Times, and Random Walks
#
# Many stochastic engineering problems terminate upon reaching a boundary: a capital reserve or battery buffer hits depletion before reaching target capacity, a packet or board token reaches an absorbing sink, or a diffusing defect on a crystal lattice returns to a recombination site. First-step linear algebra — the absorbing fundamental matrix $N = (I - Q)^{-1}$ — solves arbitrary finite absorbing chains in one matrix inversion, while path-reflection combinatorics and Fourier lattice integrals reveal the counterintuitive fluctuation laws of symmetric random walks: Lévy's U-shaped arcsine law and Pólya's dimension-dependent recurrence transition on $\mathbb{Z}^d$.
#
# **Prerequisites:** Chapters 05–06 (Markov chains, fundamental matrices) · **Estimated Study Time:** 75 minutes
#
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# - **Conceptual and Probabilistic:** Partition an absorbing Markov chain into transient submatrix $Q$ and absorbing submatrix $R$, derive expected visit counts, absorption probabilities, and absorption-time variances from $N = (I - Q)^{-1}$, and apply the reflection principle, ballot theorem, Lévy's arcsine law, and Pólya's lattice recurrence theorem.
# - **Algorithmic:** Implement first-step absorbing solvers and overflow-free non-positive-exponent gambler's ruin formulas in pure NumPy, avoiding catastrophic IEEE-754 float64 overflow when $(q / p)^N \gg 10^{308}$.
# - **Verification:** Cross-check closed-form ruin probabilities, exact discrete absorption PMFs, and finite-horizon lattice return fractions against linear solves, Dvoretzky–Erdős logarithmic asymptotics in $d = 2$, and Watson's constant in $d = 3$.
#
# ### Engineering Motivation
#
# Sequential hypothesis tests (Wald's SPRT), buffered credit/energy reserves, and retry protocols with absorbing failure states all reduce to boundary-hitting problems on transient state spaces. Meanwhile, carrier diffusion in nanowires ( $d = 1$ ), graphene sheets ( $d = 2$ ), and bulk crystals ( $d = 3$ ) obeys Pólya's lattice walk: knowing *whether* a walker returns with probability $1$ — and why a 2-D simulation at $n = 10^4$ steps still leaves roughly $27\%$ of walkers unreturned — prevents misinterpreting slow logarithmic recurrence as transience.
#
# | Symbol | Meaning | Domain / Units |
# |---|---|---|
# | $T, A$ | Transient and absorbing state subsets | Disjoint partition $S = T \cup A$ |
# | $Q, R$ | Transient-to-transient and transient-to-absorbing blocks of $P$ | Matrices of shapes $\lvert T \rvert \times \lvert T \rvert$ and $\lvert T \rvert \times \lvert A \rvert$ |
# | $N = (I - Q)^{-1}$ | Absorbing fundamental matrix (expected visits prior to absorption) | Non-negative $\lvert T \rvert \times \lvert T \rvert$ matrix |
# | $B = N R$ | Absorption probability matrix $B_{ia} = \mathbb{P}_i(X_{\tau} = a)$ | Row-stochastic $\lvert T \rvert \times \lvert A \rvert$ matrix |
# | $\tau$ | Absorption epoch $\inf\{n \ge 0 : X_n \in A\}$ | Non-negative integer steps |
# | $u_i, d_i$ | Gambler's ruin probability and expected duration from capital $i$ | $u_i \in [0, 1]$, $d_i \ge 0$ (bets or steps) |
# | $S_n$ | Position of 1-D simple random walk after $n$ steps | Integer lattice $\mathbb{Z}$ |
# | $R_d(n)$ | Probability a walk on $\mathbb{Z}^d$ returns to $\mathbf{0}$ by step $n$ | Dimensionless in $[0, 1]$ |
#
# ## 2. Physical Principles and Probabilistic Formulation
#
# ### Absorbing Chains and the Fundamental Matrix $N = (I - Q)^{-1}$
#
# Reordering states so transient states $T$ precede absorbing states $A$ ( $P_{aa} = 1$ for $a \in A$ ) puts the transition matrix into canonical block form:
#
# $$P = \begin{pmatrix} Q & R \\ 0 & I \end{pmatrix}, \qquad P^k = \begin{pmatrix} Q^k & (I + Q + \dots + Q^{k-1}) R \\ 0 & I \end{pmatrix}.$$
#
# Provided every transient state can reach at least one absorbing state, the spectral radius of $Q$ satisfies $\rho(Q) < 1$, so $Q^k \to 0$ and the Neumann series converges to the **absorbing fundamental matrix**:
#
# $$N = \sum_{k=0}^{\infty} Q^k = (I - Q)^{-1}, \qquad N_{ij} = \mathbb{E}_i\left[\sum_{k=0}^{\tau - 1} \mathbf{1}\{X_k = j\}\right].$$
#
# From $N$, three exact observables follow without simulation:
#
# $$B = N R, \qquad \mathbf{t} = \mathbb{E}[\tau] = N \mathbf{1}, \qquad \operatorname{Var}(\tau) = (2 N - I)\mathbf{t} - \mathbf{t} \odot \mathbf{t},$$
#
# where $\odot$ denotes elementwise multiplication. Furthermore, for $k \ge 1$, the exact discrete probability mass function of the absorption epoch from transient state $i$ is $\mathbb{P}_i(\tau = k) = (Q^{k-1} R \mathbf{1})_i$.
#
# ### Gambler's Ruin and Overflow-Free Non-Positive Exponents
#
# On $\{0, 1, \dots, N\}$ with absorbing boundaries at $0$ (ruin) and $N$ (target), up-step probability $p \in (0, 1)$, down-step probability $q = 1 - p$, and odds ratio $r = q / p$, first-step analysis $u_i = p u_{i+1} + q u_{i-1}$ ( $u_0 = 1, u_N = 0$ ) and $d_i = 1 + p d_{i+1} + q d_{i-1}$ ( $d_0 = d_N = 0$ ) yields
#
# $$u_i = \begin{cases} 1 - \dfrac{i}{N}, & p = \dfrac{1}{2}, \\[8pt] \dfrac{r^i - r^N}{1 - r^N}, & p \neq \dfrac{1}{2}, \end{cases} \qquad d_i = \begin{cases} i (N - i), & p = \dfrac{1}{2}, \\[8pt] \dfrac{i}{q - p} - \dfrac{N}{q - p}\dfrac{1 - r^i}{1 - r^N}, & p \neq \dfrac{1}{2}. \end{cases}$$
#
# When $p < 1/2$ ( $r > 1$ ) and $N$ is large, $r^N$ overflows IEEE-754 double precision. Dividing numerator and denominator by $r^N$ and setting $s = p / q = r^{-1} \in (0, 1)$ rewrites both expressions solely in terms of **non-positive exponents** ( $s^k = e^{k \ln s} \le 1$ ):
#
# $$u_i = \frac{1 - s^{N - i}}{1 - s^N} \quad (p < 1/2), \qquad \frac{1 - r^i}{1 - r^N} = s^{N - i} \frac{1 - s^i}{1 - s^N} \quad (p < 1/2).$$
#
# ### Reflection Principle, Ballot Theorem, and Lévy's Arcsine Law
#
# For the symmetric walk on $\mathbb{Z}$ ( $p = q = 1/2$, $S_0 = 0$ ), the number of $n$ -step paths ending at $k$ is $\binom{n}{(n + k)/2}$ when $n + k$ is even and $\lvert k \rvert \le n$. Reflecting every path at its first hitting epoch of level $a \ge 1$ establishes a bijection between paths touching $a$ that end below $a$ and paths ending above $a$:
#
# $$\mathbb{P}\left(\max_{0 \le k \le n} S_k \ge a\right) = \mathbb{P}(S_n \ge a) + \mathbb{P}(S_n > a) = 2 \mathbb{P}(S_n \ge a) - \mathbb{P}(S_n = a).$$
#
# Conditioning on $a$ up-steps (votes for candidate A) and $b < a$ down-steps (votes for candidate B), reflection from $(1, +1)$ yields **Bertrand's ballot theorem**: $\mathbb{P}(S_1 > 0, \dots, S_{a+b} > 0) = (a - b) / (a + b)$. Similarly, the first return to the origin occurs at even step $2n$ with probability
#
# $$f_{2n} = \mathbb{P}(T_0^+ = 2n) = \frac{1}{2n - 1}\binom{2n}{n} 4^{-n} \sim \frac{1}{2\sqrt{\pi} n^{3/2}}, \qquad \sum_{n=1}^{\infty} f_{2n} = 1, \quad \mathbb{E}[T_0^+] = \infty.$$
#
# Heavy-tailed $n^{-3/2}$ excursions produce **Lévy's arcsine laws**: both the fraction of steps spent positive $L_{2n} / (2n)$ and the scaled epoch of the last visit to zero $G_{2n} / (2n)$ converge in distribution on $[0, 1]$ to
#
# $$F(x) = \frac{2}{\pi}\arcsin(\sqrt{x}), \qquad f(x) = \frac{1}{\pi\sqrt{x(1 - x)}} \quad (0 < x < 1).$$
#
# ### Pólya's Lattice Recurrence Theorem and Dvoretzky–Erdős Scaling
#
# On the $d$ -dimensional integer lattice $\mathbb{Z}^d$, the simple symmetric walk moves one coordinate by $\pm 1$ uniformly (probability $1 / (2d)$ per neighbour). By renewal Decomposition, return to $\mathbf{0}$ is certain ( $\mathbb{P}_{\mathbf{0}}(T_{\mathbf{0}}^+ < \infty) = 1$ ) if and only if the Green's sum $u^{(d)} = \sum_{n=0}^{\infty} \mathbb{P}_{\mathbf{0}}(S_{2n} = \mathbf{0})$ diverges:
#
# - **$d = 1$:** $\mathbb{P}(S_{2n} = 0) \sim (\pi n)^{-1/2} \implies u^{(1)} = \infty$ (**recurrent**), with $1 - R_1(2m) \sim (\pi m)^{-1/2}$.
# - **$d = 2$:** Rotating axes by $45^{\circ}$ decouples two independent 1-D walks, so $\mathbb{P}(\mathbf{S}_{2n} = \mathbf{0}) = \binom{2n}{n}^2 16^{-n} \sim (\pi n)^{-1} \implies u^{(2)} = \infty$ (**recurrent**), but Dvoretzky and Erdős (1951) proved that finite-horizon return approaches $1$ only logarithmically:
#
# $$R_2(n) = \mathbb{P}_{\mathbf{0}}(T_{\mathbf{0}}^+ \le n) = 1 - \frac{\pi}{\ln(8 n)} + O\bigl((\ln n)^{-2}\bigr).$$
#
# - **$d = 3$:** $\mathbb{P}(\mathbf{S}_{2n} = \mathbf{0}) \sim c_3 n^{-3/2} \implies u^{(3)} < \infty$ (**transient**). Evaluating Watson's triple Fourier integral gives $u^{(3)} \approx 1.516386$, so the ultimate return probability is strictly less than one:
#
# $$R_3(\infty) = 1 - \frac{1}{u^{(3)}} \approx 0.34053733.$$
# %%
from engstoch import markov as mk
from engstoch import models
from engstoch import walks as wk


# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# Below we implement from scratch in pure NumPy: (i) the canonical absorbing-chain solver returning $N$, $B$, $\mathbf{t}$, and $\operatorname{Var}(\tau)$, and (ii) the non-positive-exponent gambler's ruin formulas using `math.expm1`, verifying exact agreement against `engstoch` on $N = 10, p = 0.47$.
# %%
def absorbing_solver_numpy(P: np.ndarray) -> dict:
    """Solve an absorbing Markov chain via N = (I - Q)^(-1)."""
    P_arr = np.asarray(P, dtype=float)
    m = P_arr.shape[0]
    absorbing = [i for i in range(m) if abs(P_arr[i, i] - 1.0) <= 1e-12]
    transient = [i for i in range(m) if i not in absorbing]
    Q = P_arr[np.ix_(transient, transient)]
    R_blk = P_arr[np.ix_(transient, absorbing)]
    N_mat = np.linalg.inv(np.eye(len(transient)) - Q)
    B_mat = N_mat @ R_blk
    t_mean = N_mat @ np.ones(len(transient))
    t_var = (2.0 * N_mat - np.eye(len(transient))) @ t_mean - t_mean * t_mean
    return {"N": N_mat, "B": B_mat, "expected_steps": t_mean, "variance_steps": t_var}


def ruin_stable_numpy(i: int, N: int, p: float) -> tuple[float, float]:
    """Overflow-free ruin probability and expected duration via non-positive exponents."""
    if i == 0 or i == N:
        return (1.0 if i == 0 else 0.0), 0.0
    q = 1.0 - p
    lr = math.log(q / p)
    if abs(N * lr) < 1e-8:
        return 1.0 - i / N, float(i * (N - i))
    if lr < 0.0:  # p > 1/2: lr < 0
        u_i = (math.exp(i * lr) - math.exp(N * lr)) / (-math.expm1(N * lr))
        ratio = (-math.expm1(i * lr)) / (-math.expm1(N * lr))
    else:  # p < 1/2: ls = -lr < 0
        ls = -lr
        u_i = (-math.expm1((N - i) * ls)) / (-math.expm1(N * ls))
        ratio = math.exp((N - i) * ls) * (-math.expm1(i * ls)) / (-math.expm1(N * ls))
    d_i = i / (q - p) - (N / (q - p)) * ratio
    return float(u_i), float(d_i)


N_cap, p_bet = 10, 0.47
P_ruin = np.zeros((N_cap + 1, N_cap + 1))
P_ruin[0, 0] = P_ruin[N_cap, N_cap] = 1.0
for cap in range(1, N_cap):
    P_ruin[cap, cap + 1], P_ruin[cap, cap - 1] = p_bet, 1.0 - p_bet

ab_num = absorbing_solver_numpy(P_ruin)
ab_lib = mk.MarkovChain(P_ruin).absorption()

assert np.allclose(ab_num["N"], ab_lib["N"], atol=1e-13)
assert np.allclose(ab_num["B"], ab_lib["B"], atol=1e-13)
assert np.allclose(ab_num["expected_steps"], ab_lib["expected_steps"], atol=1e-12)
assert np.allclose(ab_num["variance_steps"], ab_lib["variance_steps"], atol=1e-11)

for cap in range(1, N_cap):
    u_s, d_s = ruin_stable_numpy(cap, N_cap, p_bet)
    assert abs(u_s - ab_num["B"][cap - 1, 0]) < 1e-13
    assert abs(d_s - ab_num["expected_steps"][cap - 1]) < 1e-12
    assert abs(u_s - wk.ruin_probability(cap, N_cap, p_bet)) < 1e-14
    assert abs(d_s - wk.ruin_duration(cap, N_cap, p_bet)) < 1e-12

print("Verified absorbing fundamental matrix and stable closed-form gambler's ruin parity.")

# %% [markdown]
# > **Numerical Watch-Out — Catastrophic Float64 Overflow in Naive Gambler's Ruin:**
# > Textbook formulas write $u_i = \bigl((q/p)^i - (q/p)^N\bigr) / \bigl(1 - (q/p)^N\bigr)$ and $d_i = \frac{i}{q - p} - \frac{N}{q - p}\frac{1 - (q/p)^i}{1 - (q/p)^N}$. For an unfavourable game with $p = 0.01$, $i = 200$, and $N = 1000$, the odds ratio is $r = q / p = 99$, so both $r^i = 99^{200} \approx 1.3 \times 10^{399}$ and $r^N = 99^{1000} \approx 4.3 \times 10^{1995}$ exceed the IEEE-754 double-precision ceiling ( $\approx 1.8 \times 10^{308}$ ). Evaluating `(r**i - r**N) / (1 - r**N)` and `(1 - r**i) / (1 - r**N)` in float64 produces `(-inf) / (-inf) = nan` for *both* the ruin probability and expected duration (and even at $i = 10$, $u_i$ already collapses to `nan`). By factoring $r^N$ out so every exponential argument is non-positive ( $s = p / q = 1 / 99$ ), both `ruin_stable_numpy` and `engstoch.walks` evaluate cleanly without overflow, matching the drift limit $d_i \approx i / (q - p) = 200 / 0.98 = 204.081633$ steps.
# %%
p_unfav, i_start, N_large = 0.01, 200, 1000
r_float = np.float64((1.0 - p_unfav) / p_unfav)

with np.errstate(over="ignore", invalid="ignore"):
    r_pow_i = r_float ** i_start
    r_pow_N = r_float ** N_large
    u_naive = float((r_pow_i - r_pow_N) / (1.0 - r_pow_N))
    d_naive = float(i_start / 0.98 - (N_large / 0.98) * (1.0 - r_pow_i) / (1.0 - r_pow_N))
    u_naive_i10 = float((r_float**10 - r_pow_N) / (1.0 - r_pow_N))

u_exact, d_exact = ruin_stable_numpy(i_start, N_large, p_unfav)
u_wk = wk.ruin_probability(i_start, N_large, p_unfav)
d_wk = wk.ruin_duration(i_start, N_large, p_unfav)

assert np.isinf(r_pow_N) and np.isnan(u_naive_i10) and np.isnan(u_naive) and np.isnan(d_naive)
assert u_exact == u_wk == 1.0
assert abs(d_exact - d_wk) < 1e-13 and abs(d_wk - 200.0 / 0.98) < 1e-11
assert abs(wk.ruin_duration(10, 1000, 0.01) - 10.0 / 0.98) < 1e-12

print(f"Naive float64 at (p = {p_unfav}, i = {i_start}, N = {N_large}): r^N = {r_pow_N}, u_naive = {u_naive}, d_naive = {d_naive}")
print(f"Non-positive-exponent form: u = {u_wk:.12f}, E[duration] = {d_wk:.12f} bets (drift limit i/(q - p) = {200.0 / 0.98:.12f})")

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# ### Snakes and Ladders, Reflection Principle, Ballot Theorem, and Arcsine Law
#
# `models.snakes_and_ladders()` builds the 37-state absorbing chain for a $6 \times 6$ board (squares $0 \dots 36$, five ladders, five snakes, overshoot wastes the turn). Below we extract the exact mean ( $20.374$ throws), standard deviation ( $12.31$ throws), and discrete hitting-time PMF $\mathbb{P}_0(\tau = k) = (Q^{k-1} R)_0$ alongside $10{,}000$ simulated games, then verify the reflection principle, Bertrand's ballot theorem, and Lévy's arcsine law for time spent positive.
# %%
sl_mod = models.snakes_and_ladders()
sl_chain = sl_mod["chain"]
sl_ab = sl_chain.absorption()
mean_throws = float(sl_ab["expected_steps"][0])
sd_throws = math.sqrt(float(sl_ab["variance_steps"][0]))

# Exact discrete PMF of game length from Q^(k-1) R
Q_sl = sl_chain.P[:36, :36]
R_sl = sl_chain.P[:36, 36]
k_throws = np.arange(1, 95)
pmf_throws = np.empty(len(k_throws))
vec = np.zeros(36)
vec[0] = 1.0
for idx_k in range(len(k_throws)):
    pmf_throws[idx_k] = float(vec @ R_sl)
    vec = vec @ Q_sl

sim_games = np.array([int(np.argmax(sl_chain.simulate(400, 0, R(7000 + g)) == 36)) for g in range(8000)])
assert abs(float(sim_games.mean()) - mean_throws) < 3.5 * sd_throws / math.sqrt(len(sim_games))

# Reflection principle and ballot verification table
refl_rows = []
for level_a in (2, 4, 6):
    p_max = wk.max_distribution(20, level_a)
    p_comb = (2 * sum(wk.paths_count(20, k) for k in range(level_a, 21)) - wk.paths_count(20, level_a)) / (2**20)
    assert abs(p_max - p_comb) < 1e-15
    refl_rows.append([level_a, p_max, p_comb, wk.ballot(10 + level_a // 2, 10 - level_a // 2)])

table(refl_rows, ["Threshold a", "wk.max_distribution(20, a)", "2P(S_20>=a) - P(S_20=a)", "Ballot(10+a/2, 10-a/2)"], fmt="%.5f")

# Simulate 20,000 1000-step symmetric walks for Levy's arcsine law
walks_1k = wk.simple_walk(1000, R(703), n_paths=20_000)
frac_pos = np.mean(walks_1k[:, 1:] > 0, axis=1)
assert abs(float(np.mean(frac_pos <= 0.1)) - wk.arcsine_cdf(0.1)) < 0.015

fig, axes = figure(1, 2, width=6.8, height=3.0)

ax = axes[0]
bins_sl = np.arange(0.5, 92.5, 2.0)
ax.hist(sim_games, bins=bins_sl, density=True, color=COLORS["ice"], edgecolor=COLORS["cerulean"], lw=0.7, label="MC (8,000 games)")
ax.plot(k_throws, pmf_throws, color=COLORS["cobalt"], lw=1.7, label=r"Exact $(Q^{k-1}R)_0$")
ax.axvline(mean_throws, color=COLORS["carmine"], ls="--", lw=1.2, label=f"Mean $= {mean_throws:.1f}$ throws")
ax.set_xlim(0, 90)
ax.set_ylim(0.0, 0.072)
ax.set_xlabel("Game duration $k$ (die throws)")
ax.set_ylabel("Probability density (per throw)")
ax.legend(loc="upper right", fontsize=7.6)
panel_label(ax, "(a)")

ax = axes[1]
x_arc = np.linspace(0.008, 0.992, 300)
arc_pdf = 1.0 / (np.pi * np.sqrt(x_arc * (1.0 - x_arc)))
ax.hist(frac_pos, bins=36, density=True, color=COLORS["peach"], edgecolor=COLORS["coral"], lw=0.7, label=r"MC $L_{1000}/1000$")
ax.plot(x_arc, arc_pdf, color=COLORS["carmine"], lw=1.7, label=r"Arcsine $(\pi\sqrt{x(1-x)})^{-1}$")
ax.set_xlim(0.0, 1.0)
ax.set_ylim(0.0, 3.8)
ax.set_xlabel("Fraction of time positive $x$ (dimensionless)")
ax.set_ylabel("Probability density $f(x)$")
ax.legend(loc="upper center", fontsize=7.6)
panel_label(ax, "(b)", x=0.07, y=0.95)

show_figure(fig, "ch07_absorption_and_arcsine")

# %% [markdown]
# ### Pólya Lattice Recurrence ( $d = 1, 2, 3$ ) and Gambler's Ruin Phase Transition
#
# Why does a 2-D lattice walk simulation up to $n = 10^4$ steps still show roughly $27\%$ of walkers failing to revisit the origin even though $d = 2$ is recurrent? Below we track the cumulative return fraction $R_d(n)$ across horizons $n \in [20, 10^4]$ in one, two, and three dimensions on a single trajectory ensemble per dimension, overlaying exact $d = 1$ combinatorial sums, the **Dvoretzky–Erdős (1951)** logarithmic approach $1 - \pi / \ln(8 n)$ in $d = 2$, and **Watson's constant** `wk.POLYA_3D` ( $0.340537$ ) in $d = 3$. Panel **(b)** complements this with gambler's ruin probability $u_i$ across win probabilities $p$ for $N = 80$.
# %%
def cumulative_return_curve(d: int, horizons: np.ndarray, n_paths: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Track fraction of walks on Z^d that have returned to 0 by each horizon in `horizons`."""
    n_max = int(horizons[-1])
    pos = np.zeros((n_paths, d), dtype=np.int64)
    hit = np.zeros(n_paths, dtype=bool)
    fracs, ses = [], []
    prev = 0
    for h_step in horizons:
        m_chunk = int(h_step) - prev
        axis = rng.integers(0, d, (n_paths, m_chunk))
        sign = rng.choice(np.array([-1, 1], dtype=np.int64), (n_paths, m_chunk))
        steps = np.zeros((n_paths, m_chunk, d), dtype=np.int64)
        np.put_along_axis(steps, axis[..., None], sign[..., None], axis=2)
        traj = pos[:, None, :] + np.cumsum(steps, axis=1)
        hit |= np.any(np.all(traj == 0, axis=2), axis=1)
        pos = traj[:, -1, :]
        p_h = float(hit.mean())
        fracs.append(p_h)
        ses.append(math.sqrt(p_h * (1.0 - p_h) / n_paths))
        prev = int(h_step)
    assert prev == n_max
    return np.array(fracs), np.array(ses)


horizons = np.array([20, 50, 100, 250, 500, 1000, 2500, 5000, 10_000])
n_polya_paths = 4000
r1_mc, se1 = cumulative_return_curve(1, horizons, n_polya_paths, R(711))
r2_mc, se2 = cumulative_return_curve(2, horizons, n_polya_paths, R(712))
r3_mc, se3 = cumulative_return_curve(3, horizons, n_polya_paths, R(713))

# Analytical / asymptotic references
f_all = np.array([wk.first_return_probability(k) for k in range(1, 5001)])
f_cum = np.cumsum(f_all)
r1_exact = np.array([f_cum[h // 2 - 1] for h in horizons])
n_dense = np.geomspace(20, 10_000, 200)
de_2d = 1.0 - np.pi / np.log(8.0 * n_dense)

polya_rows = [
    [int(horizons[idx]), r1_mc[idx], r1_exact[idx], r2_mc[idx], 1.0 - math.pi / math.log(8.0 * horizons[idx]), r3_mc[idx]]
    for idx in (2, 5, 8)
]
table(
    polya_rows,
    ["Horizon n", "d=1 MC", "d=1 Exact", "d=2 MC", "d=2 1 - pi/ln(8n)", "d=3 MC"],
    fmt="%.4f",
)

assert abs(r1_mc[-1] - r1_exact[-1]) < 0.01
assert abs(r2_mc[-1] - (1.0 - math.pi / math.log(8.0 * 10_000))) < 0.025
assert abs(r3_mc[-1] - wk.POLYA_3D) < 0.025

fig, axes = figure(1, 2, width=6.8, height=3.0)

ax = axes[0]
ax.errorbar(horizons, r1_mc, yerr=2.0 * se1, fmt="o", color=COLORS["cobalt"], ms=4.2, capsize=2, label="$d = 1$ MC")
ax.plot(horizons, r1_exact, "-", color=COLORS["cobalt"], lw=1.5, label="$d = 1$ exact")
ax.errorbar(horizons, r2_mc, yerr=2.0 * se2, fmt="s", color=COLORS["cerulean"], ms=4.2, capsize=2, label="$d = 2$ MC")
ax.plot(n_dense, de_2d, "--", color=COLORS["cerulean"], lw=1.5, label=r"$d = 2$: $1 - \pi/\ln(8n)$")
ax.errorbar(horizons, r3_mc, yerr=2.0 * se3, fmt="^", color=COLORS["crimson"], ms=4.5, capsize=2, label="$d = 3$ MC")
ax.axhline(wk.POLYA_3D, color=COLORS["crimson"], ls=":", lw=1.4, label="Watson $0.3405$")
ax.set_xscale("log")
ax.set_xlim(16, 13_000)
ax.set_ylim(0.22, 1.05)
ax.set_xlabel("Walk horizon $n$ (steps)")
ax.set_ylabel("Return probability $R_d(n)$")
ax.legend(loc="lower right", bbox_to_anchor=(0.99, 0.18), fontsize=6.8, ncol=2, columnspacing=0.9)
panel_label(ax, "(a)")

ax = axes[1]
N_phase = 80
cap_grid = np.arange(0, N_phase + 1)
p_list = [0.45, 0.48, 0.50, 0.52, 0.55]
for p_val, col in zip(p_list, palette(5)):
    ls = "--" if p_val == 0.50 else "-"
    u_curve = [wk.ruin_probability(int(c_i), N_phase, p_val) for c_i in cap_grid]
    ax.plot(cap_grid / N_phase, u_curve, ls=ls, color=col, lw=1.6, label=f"$p = {p_val:.2f}$")
ax.set_xlim(0.0, 1.0)
ax.set_ylim(-0.02, 1.12)
ax.set_xlabel("Initial capital fraction $i / N$ (dimensionless)")
ax.set_ylabel("Ruin probability $u_i$")
ax.legend(loc="lower left", fontsize=7.6)
panel_label(ax, "(b)")

show_figure(fig, "ch07_polya_recurrence")

# %% [markdown]
# ### How to Read the Figures
#
# - **Figure `ch07_absorption_and_arcsine`:** Panel **(a)** overlays the exact matrix-power absorption PMF $(Q^{k-1} R)_0$ (solid cobalt curve, Tier 1) onto an $8{,}000$ -game Monte Carlo histogram (Tier 3), capturing the long geometric right tail produced by late-board snakes. Panel **(b)** compares $20{,}000$ symmetric $1000$ -step walks (Tier 3) against Lévy's exact arcsine density $(\pi\sqrt{x(1 - x)})^{-1}$ (Tier 1), showing probability mass piling up near $x = 0$ and $x = 1$ rather than $x = 1/2$.
# - **Figure `ch07_polya_recurrence`:** Panel **(a)** plots finite-horizon lattice return fractions with $\pm 2 \mathrm{SE}$ bars (Tier 3) against exact $d = 1$ combinatorics, the Dvoretzky–Erdős curve $1 - \pi / \ln(8 n)$ in $d = 2$, and Watson's asymptotic ceiling $0.340537$ in $d = 3$ (Tier 1). Even at $n = 10^4$, $\pi / \ln(8 \times 10^4) \approx 0.278$, explaining why roughly $27\%$ of planar walkers have not yet returned despite almost-sure ultimate recurrence; reaching $R_2(n) = 0.99$ requires $n \approx \frac{1}{8} e^{100\pi} \approx 10^{135}$ steps. Panel **(b)** shows exact overflow-free gambler's ruin profiles $u_i$ at $N = 80$ (Tier 1), illustrating how a small drift $\lvert p - 1/2 \rvert = 0.05$ bends the linear fair-game line into near-certain ruin or victory.
#
# ## 5. Summary and Self-Check Questions
#
# - **Fundamental matrix of absorption:** For any finite absorbing chain, $N = (I - Q)^{-1}$ gives expected state visits before absorption, $B = N R$ gives absorption probabilities, and $\mathbf{t} = N \mathbf{1}$ with $(2 N - I)\mathbf{t} - \mathbf{t} \odot \mathbf{t}$ gives the mean and variance of absorption time.
# - **Numerical stability:** Closed-form exponential ratios such as $((q/p)^i - (q/p)^N) / (1 - (q/p)^N)$ must always be factored so every exponent is non-positive, preventing `inf / inf` `NaN` failures when $p < 1/2$ and $N \gg 1$.
# - **Random-walk fluctuations and dimension:** 1-D symmetric walks obey the reflection principle and U-shaped arcsine laws ( $f_{2n} \propto n^{-3/2}$, infinite mean return time), while $\mathbb{Z}^d$ walks transition from recurrent ( $d = 1, 2$, with logarithmic $1 - \pi / \ln(8n)$ approach in $d = 2$ ) to transient ( $d \ge 3$, $R_3(\infty) \approx 0.340537$ ).
#
# ### Self-Check Questions
#
# 1. **Question:** On a 1-D symmetric random walk, why is a $50\% / 50\%$ split of time spent positive *less* likely than spending $95\%$ of the time on one side of the origin?
#    **Answer:** Return times to the origin follow a heavy-tailed $n^{-3/2}$ power law with infinite mean; once the walk strays away from zero, a single long excursion typically consumes most of the finite horizon $n$, producing the U-shaped arcsine density $1 / (\pi\sqrt{x(1 - x)})$ whose minimum sits at $x = 1/2$.
# 2. **Question:** Why does starting with half the target capital ( $i = N / 2$ ) at $p = 0.47$ yield ruin probability $0.646$ when $N = 10$, but $0.999999$ when $N = 1000$?
#    **Answer:** With $s = p / q = 47 / 53 < 1$, $u_{N/2} = (1 - s^{N/2}) / (1 - s^N) = 1 / (1 + s^{N/2}) \to 1$ exponentially in $N$: by the law of large numbers, the negative drift $p - q = -0.06$ per step overwhelms the $\sqrt{N}$ diffusive fluctuations at large $N$.
# 3. **Question:** If a student simulates simple random walks on $\mathbb{Z}^2$ for $n = 10^4$ steps and observes $R_2(10^4) \approx 0.73$, why would concluding that the 2-D walk is transient be wrong?
#    **Answer:** In $d = 2$, $\mathbb{P}(\mathbf{S}_{2k} = \mathbf{0}) \sim (\pi k)^{-1}$ sums to $\infty$ (proving recurrence), but the harmonic divergence is only logarithmic, so the unreturned fraction decays as $\pi / \ln(8 n) \approx 0.278$ at $n = 10^4$ rather than algebraically.
#
# ## 6. Exercises
#
# 1. **Snakes and Ladders Bottleneck Sensitivity:** On the default 37-state board (`models.snakes_and_ladders()`), compute the exact expected game duration when each of the five snakes is removed one at a time. Identify the single snake whose removal shortens the expected game the most, and relate its impact quantitatively to the baseline expected visits $N_{0, \text{head}}$ and the drop length `head - tail`.
# 2. **Lévy's Second Arcsine Law (Last Visit to the Origin):** Simulate $10^4$ symmetric 1-D random walks of $n = 10^4$ steps and compute for each trajectory the scaled last-zero epoch $G_n / n = \max\{0 \le k \le n : S_k = 0\} / n$. Verify the empirical probabilities $\mathbb{P}(G_n / n \le 0.1)$, $\mathbb{P}(G_n / n \ge 0.9)$, and $\mathbb{P}(0.45 < G_n / n < 0.55)$ against `engstoch.walks.arcsine_cdf`, and plot the empirical histogram and CDF against the exact arcsine law.
# 3. **Implement It Yourself — Ballot Path Enumeration vs Reflection Formula:** Enumerate all $2^{12} = 4096$ step sequences in $\{-1, +1\}^{12}$ in pure NumPy, count how many paths stay strictly positive ( $S_1 > 0, \dots, S_{12} > 0$ ) and end at $S_{12} = k$ for every even $k \in \{2, 4, 6, 8, 10, 12\}$, and verify exact integer equality with the ballot identity $\frac{k}{n}\binom{n}{(n + k)/2}$.
#
# [Worked Solutions · 07](../solutions/07_solutions.ipynb)
