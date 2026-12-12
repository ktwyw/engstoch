# %% [markdown]
# # 06 · Long-Run Behaviour and Mixing
#
# Once a finite Markov chain is known to be irreducible, three quantitative questions govern its engineering design: *where* does the system spend its time in equilibrium, *how many steps* elapse before it first reaches or revisits a critical state, and *how rapidly* does the transient distribution forget its initial condition? These three questions are answered by the stationary linear system, the Kemeny–Snell ergodic fundamental matrix, and spectral-gap / total-variation mixing theory — the mathematical foundation of inventory optimization, network centrality (PageRank), and Markov chain Monte Carlo burn-in.
#
# **Prerequisites:** Chapter 05 (discrete-time Markov chains); eigenvalues and linear solvers · **Estimated Study Time:** 75 minutes
#
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# - **Conceptual and Probabilistic:** Characterize stationary laws via linear balance, power iteration, and ergodic simulation; apply Kac's return-time theorem and Kemeny's constant; and distinguish reversibility (detailed balance) from cyclic probability flux.
# - **Algorithmic:** Implement the Kemeny–Snell ergodic fundamental matrix $Z = (I - P + \mathbf{1}\pi)^{-1}$ and first-step passage solvers from scratch in pure NumPy, and diagnose why periodic chains fail to mix in total variation.
# - **Verification and Engineering Design:** Contrast non-mixing periodic Ehrenfest diffusion against the cutoff mixing of lazy Ehrenfest diffusion, evaluate stock-out return times in an $(s, S)$ inventory policy, and quantify PageRank sensitivity to teleportation damping on directed graphs with dangling nodes.
#
# ### Engineering Motivation
#
# An inventory controller choosing reorder threshold $s$ and restock capacity $S$ needs the long-run stock-out probability $\pi_0$ and the mean weeks $m_{S, 0}$ between replenishment and depletion. A search engine or dependency-graph analyzer ranking directed nodes needs a stationary distribution that resists trapping by dead-end (dangling) nodes and converges in a few dozen matrix-vector products. An MCMC practitioner needs to know whether a chain actually mixes to its stationary law or oscillates forever due to bipartite parity.
#
# | Symbol | Meaning | Domain / Units |
# |---|---|---|
# | $\pi$ | Unique stationary row distribution of an irreducible chain | $\pi P = \pi$, $\pi_i > 0$, $\sum_i \pi_i = 1$ |
# | $T_j^+$ | First hitting / return epoch $\inf\{n \ge 1 : X_n = j\}$ | Positive integer steps |
# | $m_{ij} = \mathbb{E}_i[T_j^+]$ | Mean first-passage time (mean return time when $i = j$ ) | Steps ( $m_{ii} = 1 / \pi_i$ ) |
# | $Z$ | Kemeny–Snell ergodic fundamental matrix $(I - P + \mathbf{1}\pi)^{-1}$ | Dimensionless $m \times m$ matrix |
# | $K$ | Kemeny's constant $\sum_{j \neq i} \pi_j m_{ij} = \operatorname{tr}(Z) - 1$ | Steps (invariant across all start states $i$ ) |
# | $d_{\mathrm{TV}}(\mu, \pi)$ | Total-variation distance $\frac{1}{2}\sum_j \lvert \mu_j - \pi_j \rvert$ | Dimensionless in $[0, 1]$ |
# | $\lambda_{\star}, \gamma$ | Second-largest eigenvalue modulus $\lvert \lambda_2 \rvert$ and spectral gap $1 - \lambda_{\star}$ | Dimensionless in $[0, 1]$ |
# | $t_{\mathrm{rel}}, t_{\mathrm{mix}}(\varepsilon)$ | Relaxation time $1 / \gamma$ and $\varepsilon$ -mixing time | Steps |
# | $d$ | PageRank link-following damping factor | Dimensionless in $(0, 1)$, typically $0.85$ |
#
# ## 2. Physical Principles and Probabilistic Formulation
#
# ### Stationary Distributions, Kac's Lemma, and Kemeny's Constant
#
# Every finite irreducible Markov chain possesses a unique strictly positive stationary row vector $\pi$ satisfying $\pi(P - I) = \mathbf{0}^{\top}$ and $\sum_{i=0}^{m-1} \pi_i = 1$. Because the columns of $P - I$ sum to zero, $\operatorname{rank}(P - I) = m - 1$; replacing the last balance equation in $(P^{\top} - I)\pi^{\top} = \mathbf{0}$ by the normalization $\mathbf{1}^{\top}\pi^{\top} = 1$ yields a non-singular $m \times m$ linear system. By **Kac's theorem**, the expected return time $m_{ii} = \mathbb{E}_i[T_i^+]$ to any state $i$ is the reciprocal of its stationary probability:
#
# $$m_{ii} = \mathbb{E}_i[T_i^+] = \frac{1}{\pi_i}.$$
#
# Off-diagonal **mean first-passage times** $m_{ij} = \mathbb{E}_i[T_j^+]$ (for $i \neq j$ ) satisfy the first-step linear equations $m_{ij} = 1 + \sum_{k \neq j} P_{ik} m_{kj}$. Kemeny and Snell (1960) showed that the matrix $I - P + \mathbf{1}\pi$ is invertible for any irreducible chain (even periodic ones), defining the **ergodic fundamental matrix**
#
# $$Z = (I - P + \mathbf{1}\pi)^{-1}, \qquad Z \mathbf{1} = \mathbf{1}, \qquad \pi Z = \pi.$$
#
# All $m^2$ mean first-passage and return times follow simultaneously from $Z$ via
#
# $$m_{ij} = \frac{Z_{jj} - Z_{ij}}{\pi_j} \quad (i \neq j), \qquad m_{ii} = \frac{1}{\pi_i}.$$
#
# Weighting $m_{ij}$ (for $j \neq i$ ) by the target probabilities $\pi_j$ cancels the $i$ -dependent term $\sum_j Z_{ij} = 1$, proving that the expected time to reach a stationary-random destination is completely independent of the starting state $i$ — **Kemeny's constant**:
#
# $$K = \sum_{j \neq i} \pi_j m_{ij} = \sum_{j=0}^{m-1} (Z_{jj} - Z_{ij}) = \operatorname{tr}(Z) - 1.$$
#
# ### Total-Variation Mixing, Spectral Gap, and Cutoff
#
# Existence of a unique $\pi$ does *not* imply that $P^k(i, \cdot)$ converges to $\pi$; convergence requires **aperiodicity** in addition to irreducibility. Discrepancy from equilibrium after $k$ steps is measured in **total-variation distance**:
#
# $$d_{\mathrm{TV}}(\mu, \pi) = \max_{A \subseteq S} \lvert \mu(A) - \pi(A) \rvert = \frac{1}{2} \sum_{j \in S} \lvert \mu_j - \pi_j \rvert, \qquad d(k) = \max_{i \in S} d_{\mathrm{TV}}\bigl(P^k(i, \cdot), \pi\bigr).$$
#
# The **mixing time** at tolerance $\varepsilon \in (0, 1/2)$ (conventionally $\varepsilon = 1/4$ ) is $t_{\mathrm{mix}}(\varepsilon) = \min\{k \ge 1 : d(k) \le \varepsilon\}$. Ordering the eigenvalues of $P$ by modulus $1 = \lambda_1 \ge \lvert \lambda_2 \rvert \ge \dots \ge \lvert \lambda_m \rvert$, let $\lambda_{\star} = \lvert \lambda_2 \rvert$ be the second-largest eigenvalue modulus (SLEM). The **spectral gap** and **relaxation time** are
#
# $$\gamma = 1 - \lambda_{\star}, \qquad t_{\mathrm{rel}} = \frac{1}{\gamma}.$$
#
# A chain is aperiodic and irreducible if and only if $\gamma > 0$, in which case $d(k)$ decays asymptotically as $\lambda_{\star}^k \approx e^{-\gamma k}$. On high-dimensional state spaces such as the **lazy Ehrenfest urn** on $\{0, \dots, N\}$ with $P_{\mathrm{lazy}} = \frac{1}{2}(I + P)$, $\gamma = 1 / N$ so $t_{\mathrm{rel}} = N$, yet starting from all $N$ particles in one urn exhibits a sharp **Diaconis cutoff** at $t_{\mathrm{mix}} \approx \frac{1}{2} N \ln N$.
#
# ### Detailed Balance (Reversibility) and Damped PageRank
#
# A chain is **reversible** with respect to $\pi$ if it satisfies **detailed balance**:
#
# $$\pi_i P_{ij} = \pi_j P_{ji} \qquad \text{for all } i, j \in S.$$
#
# Letting $D = \operatorname{diag}(\pi)$, detailed balance is equivalent to symmetry of $D^{1/2} P D^{-1/2}$, which guarantees that **all eigenvalues of a reversible chain are real**. For a simple random walk on a connected undirected graph with adjacency matrix $A$, $P_{ij} = A_{ij} / \deg(i)$ satisfies detailed balance with $\pi_i = \deg(i) / (2 \lvert E \rvert)$.
#
# On a *directed* web graph $A$, pages with zero out-links (dangling pages) and disconnected sinks break irreducibility. **PageRank** (Brin and Page 1998) replaces zero rows of the normalized link matrix $S$ by the uniform distribution $\frac{1}{n}\mathbf{1}^{\top}$ and forms the **Google matrix** with damping $d \in (0, 1)$:
#
# $$G = d S + \frac{1 - d}{n} \mathbf{1}\mathbf{1}^{\top}.$$
#
# Because every entry of $G$ is at least $(1 - d) / n > 0$, $G$ is strictly positive (hence irreducible and aperiodic) with $\lambda_{\star}(G) \le d$ and spectral gap $\gamma \ge 1 - d$.
# %%
from engstoch import markov as mk
from engstoch import models


# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# Below we implement from scratch in pure NumPy: (i) the direct stationary linear solver, (ii) the Kemeny–Snell ergodic fundamental matrix $Z = (I - P + \mathbf{1}\pi)^{-1}$ and full mean first-passage matrix $M$, and (iii) an independent first-step linear solve $(I - P_{-j,-j})\mathbf{m}_{-j} = \mathbf{1}$ for passage into stock-out state $j = 0$ on the $(s, S)$ inventory chain ( $s = 2, S = 6, \mu_D = 2.0$ ).
# %%
def ergodic_passage_numpy(P: np.ndarray) -> dict:
    """Compute stationary law pi, Kemeny-Snell Z, mean first-passage M, and Kemeny constant K."""
    P_arr = np.asarray(P, dtype=float)
    m = P_arr.shape[0]
    A = P_arr.T - np.eye(m)
    A[-1, :] = 1.0
    rhs = np.zeros(m)
    rhs[-1] = 1.0
    pi = np.linalg.solve(A, rhs)

    Z = np.linalg.inv(np.eye(m) - P_arr + np.outer(np.ones(m), pi))
    M = (np.diag(Z)[None, :] - Z) / pi[None, :]
    np.fill_diagonal(M, 1.0 / pi)
    kemeny = float(np.trace(Z) - 1.0)
    return {"pi": pi, "Z": Z, "M": M, "kemeny": kemeny}


def first_step_hitting_numpy(P: np.ndarray, target: int) -> np.ndarray:
    """Solve m_ij = 1 + sum_{k != j} P_ik m_kj directly for a single target state j."""
    m = P.shape[0]
    others = [i for i in range(m) if i != target]
    A_sub = np.eye(m - 1) - P[np.ix_(others, others)]
    return np.linalg.solve(A_sub, np.ones(m - 1))


inv_model = models.inventory_chain(s=2, S=6, demand_mean=2.0)
inv_chain = inv_model["chain"]
res_num = ergodic_passage_numpy(inv_chain.P)
m_to_zero_direct = first_step_hitting_numpy(inv_chain.P, target=0)

pi_lib = inv_chain.stationary()
M_lib = inv_chain.mean_first_passage()
K_lib = inv_chain.kemeny_constant()

assert np.allclose(res_num["pi"], pi_lib, atol=1e-14)
assert np.allclose(res_num["M"], M_lib, atol=1e-12)
assert np.allclose(res_num["M"][1:, 0], m_to_zero_direct, atol=1e-12)
assert abs(res_num["kemeny"] - K_lib) < 1e-12

# Verify Kemeny's constant invariance across all 7 starting states i = 0..6
row_kemeny = [float(np.sum(pi_lib * M_lib[i]) - pi_lib[i] * M_lib[i, i]) for i in range(inv_chain.n)]
assert np.ptp(row_kemeny) < 1e-12 and abs(row_kemeny[0] - K_lib) < 1e-12
print(f"Verified Z, M, and Kemeny constant K = {K_lib:.6f} steps (max spread across starts = {np.ptp(row_kemeny):.1e})")

# %% [markdown]
# > **Numerical Watch-Out — Periodic Chains Have Zero Spectral Gap and Never Mix:**
# > Because `MarkovChain.stationary()` solves a linear system, it returns the exact Binomial$(N, 1/2)$ stationary law for the standard Ehrenfest urn (`models.ehrenfest(N)["chain"]`). However, the standard Ehrenfest chain is bipartite (`period == 2`): every step flips the parity of the ball count in Urn 1, so $\lambda = -1$ is an eigenvalue of $P$. Consequently:
# > - $\lambda_{\star} = \lvert -1 \rvert = 1$, the **spectral gap vanishes** ( $\gamma = 0$ ), and the **relaxation time is infinite** ( $t_{\mathrm{rel}} = \infty$ ).
# > - Starting from $X_0 = 0$, $P^k(0, \cdot)$ is supported exclusively on even states at even $k$ and odd states at odd $k$. Because even and odd states each carry stationary mass $1/2$, the total-variation distance $d_{\mathrm{TV}}(P^k(0, \cdot), \pi)$ never drops below $0.50$, power iteration from a point mass oscillates forever, and `mixing_time(0.25)` raises `RuntimeError`.
# > - Adding a $1/2$ holding probability ( $P_{\mathrm{lazy}} = \frac{1}{2}(I + P)$ ) maps eigenvalues $\lambda \mapsto (1 + \lambda)/2 \in [0, 1]$, preserving the exact same stationary distribution $\pi$ while opening a spectral gap $\gamma = 1 / N$.
# %%
N_eh = 20
eh20 = models.ehrenfest(N_eh)
ch_per = eh20["chain"]
ch_lazy = eh20["lazy"]

sg_per = ch_per.spectral_gap()
sg_lazy = ch_lazy.spectral_gap()

assert ch_per.classify()["classes"][0]["period"] == 2
assert ch_lazy.classify()["classes"][0]["period"] == 1
assert abs(sg_per["gap"]) < 1e-14 and math.isinf(sg_per["relaxation_time"])
assert abs(sg_lazy["gap"] - 1.0 / N_eh) < 1e-12 and abs(sg_lazy["relaxation_time"] - N_eh) < 1e-10
assert np.allclose(ch_per.stationary(), ch_lazy.stationary(), atol=1e-14)

# Verify that periodic Ehrenfest TV distance stalls at 0.50 and mixing_time raises RuntimeError
tv_per_80 = ch_per.tv_distance(80)
tv_per_81 = ch_per.tv_distance(81)
tv_lazy_80 = ch_lazy.tv_distance(80)
assert abs(tv_per_80 - 0.5) < 1e-12 and abs(tv_per_81 - 0.5) < 1e-12
assert tv_lazy_80 < 0.05

caught_periodic_nonmixing = False
try:
    ch_per.mixing_time(eps=0.25, k_max=200)
except RuntimeError:
    caught_periodic_nonmixing = True
assert caught_periodic_nonmixing

watch_eh_rows = [
    ["Periodic Ehrenfest (N = 20)", 2, sg_per["slem"], sg_per["gap"], sg_per["relaxation_time"], tv_per_80],
    ["Lazy Ehrenfest (N = 20)", 1, sg_lazy["slem"], sg_lazy["gap"], sg_lazy["relaxation_time"], tv_lazy_80],
]
table(watch_eh_rows, ["Chain", "Period", "SLEM |lam_2|", "Gap gamma", "Relaxation t_rel", "TV at k = 80"], fmt="%.4f")

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# ### Three Routes to Stationarity, Return Times, and Reversibility
#
# On the $(s, S) = (2, 6)$ inventory model, we compare the exact linear solve `stationary()`, power iteration `stationary_power()`, and a $200{,}000$ -week trajectory, and tabulate Kac return times $1 / \pi_x$ alongside first-passage weeks $m_{x, 0}$ to an empty shelf. Note that for $x \in \{0, 1, 2\}$ the policy immediately replenishes to $S = 6$ at the start of the week, so $m_{0,0} = m_{1,0} = m_{2,0} = m_{6,0} = 9.287$ weeks identically. We then test detailed balance and spectral reality across four representative chains.
# %%
pw_inv = inv_chain.stationary_power(tol=1e-13)
sim_inv = inv_chain.simulate(200_000, 6, R(601))
emp_inv = np.bincount(sim_inv, minlength=7) / len(sim_inv)

assert np.max(np.abs(pw_inv["pi"] - pi_lib)) < 1e-12
assert np.max(np.abs(emp_inv - pi_lib)) < 0.004
assert np.allclose(np.diag(M_lib), inv_chain.mean_return_times(), atol=1e-12)

inv_rows = [
    [x_s, pi_lib[x_s], emp_inv[x_s], 1.0 / pi_lib[x_s], M_lib[x_s, 0]]
    for x_s in range(7)
]
table(inv_rows, ["Stock x (units)", "pi_x (exact)", "pi_x (MC)", "Kac 1/pi_x (wk)", "M_{x,0} to empty (wk)"], fmt="%.4f")

# Reversibility vs real-spectrum diagnostic table
G_undir = np.array([[0, 1, 1, 1], [1, 0, 1, 0], [1, 1, 0, 1], [1, 0, 1, 0]], dtype=float)
ch_graph = mk.random_walk_on_graph(G_undir)
ch_cyclic = mk.MarkovChain([[0.1, 0.8, 0.1], [0.1, 0.1, 0.8], [0.8, 0.1, 0.1]])

rev_rows = []
for label, ch_obj in [
    ("Periodic Ehrenfest (N = 20)", ch_per),
    ("Lazy Ehrenfest (N = 20)", ch_lazy),
    ("Undirected 4-vertex graph walk", ch_graph),
    ("(s, S) = (2, 6) inventory chain", inv_chain),
    ("Cyclic drift 0 -> 1 -> 2 -> 0", ch_cyclic),
]:
    eigs = ch_obj.spectral_gap()["eigenvalues"]
    rev = ch_obj.is_reversible()
    max_imag = float(np.max(np.abs(eigs.imag)))
    if rev:
        assert max_imag < 1e-12
    rev_rows.append([label, str(rev), f"{max_imag:.2e}", f"{ch_obj.spectral_gap()['gap']:.4f}"])

table(rev_rows, ["Chain", "Reversible", "Max |Im(lambda)|", "Spectral Gap"], fmt="%s")
assert ch_per.is_reversible() and ch_lazy.is_reversible() and ch_graph.is_reversible()
assert not inv_chain.is_reversible() and not ch_cyclic.is_reversible()

# %% [markdown]
# ### Visualizing Ehrenfest Mixing Cutoff vs Periodic Non-Mixing
#
# Figure `ch06_ehrenfest_mixing` contrasts the stalled total-variation distance of the periodic Ehrenfest urn against the lazy Ehrenfest urn from extreme ( $X_0 = 0$ ) and balanced ( $X_0 = N / 2$ ) initial conditions, and tracks how $t_{\mathrm{mix}}(1/4)$ scales as $\frac{1}{2} N \ln N$ across $N \in [10, 100]$, outgrowing the linear relaxation time $t_{\mathrm{rel}} = N$ by the logarithmic cutoff factor.
# %%
ks = np.arange(1, 161)
pi_eh20 = ch_lazy.stationary()
tv_per_curve = np.array([0.5 * np.sum(np.abs(ch_per.n_step(int(k))[0] - pi_eh20)) for k in ks])
tv_lazy_ext = np.array([0.5 * np.sum(np.abs(ch_lazy.n_step(int(k))[0] - pi_eh20)) for k in ks])
tv_lazy_mid = np.array([0.5 * np.sum(np.abs(ch_lazy.n_step(int(k))[N_eh // 2] - pi_eh20)) for k in ks])
geom_ref = (1.0 - sg_lazy["gap"]) ** ks

N_grid = np.array([10, 20, 30, 40, 60, 80, 100])
tmix_grid = np.array([models.ehrenfest(int(n_val))["lazy"].mixing_time(0.25) for n_val in N_grid])
trel_grid = N_grid.astype(float)
# Diaconis-Shahshahani asymptotic cutoff for lazy Ehrenfest: N * ln(N) + c * N (since lazy halves step rate: N ln N)
# Note: standard continuous/discrete Ehrenfest cutoff is (1/4) N ln N; lazy (stay w.p. 1/2) doubles steps to (1/2) N ln N.
cutoff_asym = 0.5 * N_grid * np.log(N_grid) + 0.45 * N_grid

assert tmix_grid[1] == 39 and np.all(np.diff(tmix_grid / trel_grid) > 0)

fig, axes = figure(1, 2, width=6.8, height=3.0)

ax = axes[0]
ax.semilogy(ks, tv_per_curve, color=COLORS["carmine"], lw=1.6, label=r"Periodic ($X_0 = 0$, period 2)")
ax.semilogy(ks, tv_lazy_ext, color=COLORS["cobalt"], lw=1.7, label=r"Lazy ($X_0 = 0$, extreme)")
ax.semilogy(ks, tv_lazy_mid, color=COLORS["cerulean"], lw=1.5, label=r"Lazy ($X_0 = 10$, balanced)")
ax.semilogy(ks, geom_ref, "--", color="#444444", lw=1.1, label=r"$(1 - \gamma)^k = (19/20)^k$")
ax.axhline(0.25, color=COLORS["coral"], ls=":", lw=1.2, label=r"Threshold $\varepsilon = 0.25$")
ax.set_xlim(0, 160)
ax.set_ylim(1e-4, 1.8)
ax.set_xlabel("Step $k$ (transitions)")
ax.set_ylabel(r"TV distance $d_{\mathrm{TV}}(P^k(x_0,\cdot), \pi)$")
ax.legend(loc="lower left", fontsize=7.2)
panel_label(ax, "(a)", x=0.88, y=0.95)

ax = axes[1]
ax.plot(N_grid, tmix_grid, "o-", color=COLORS["cobalt"], lw=1.6, ms=5.0, label=r"Exact $t_{\mathrm{mix}}(1/4)$")
ax.plot(N_grid, cutoff_asym, "--", color=COLORS["crimson"], lw=1.4, label=r"Cutoff $\frac{1}{2}N\ln N + 0.45N$")
ax.plot(N_grid, trel_grid, "-.", color=COLORS["cerulean"], lw=1.4, label=r"Relaxation $t_{\mathrm{rel}} = 1/\gamma = N$")
ax.set_xlim(5, 105)
ax.set_ylim(0, 315)
ax.set_xlabel("Number of particles $N$ (dimensionless)")
ax.set_ylabel("Characteristic time (steps)")
ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.88), fontsize=7.5)
panel_label(ax, "(b)")

show_figure(fig, "ch06_ehrenfest_mixing")

# %% [markdown]
# ### Inventory Stationary Law and PageRank Damping Sensitivity
#
# Next we examine how PageRank redistributes stationary mass on the 6-page directed web graph (`models.web_graph()`, where `pdf` at index 5 has zero out-links) as the damping factor $d$ sweeps from uniform teleportation ( $d \to 0$ ) toward pure link following ( $d \to 0.99$ ).
# %%
web = models.web_graph()
pages = web["pages"]
adj_web = web["adjacency"]
d_grid = np.linspace(0.10, 0.99, 45)
pr_curves = np.array([mk.pagerank(adj_web, float(d_val)) for d_val in d_grid])

pr_rows = []
for d_val in (0.50, 0.85, 0.99):
    pr_vec = mk.pagerank(adj_web, d_val)
    # Build explicit Google matrix to report its exact spectral gap vs lower bound 1 - d
    out_deg = adj_web.sum(axis=1, keepdims=True)
    S_mat = np.where(out_deg > 0, adj_web / np.where(out_deg > 0, out_deg, 1.0), 1.0 / len(pages))
    G_mat = d_val * S_mat + (1.0 - d_val) / len(pages)
    gap_g = mk.MarkovChain(G_mat).spectral_gap()["gap"]
    assert gap_g >= (1.0 - d_val) - 1e-12
    top_page = pages[int(np.argmax(pr_vec))]
    pr_rows.append([d_val, top_page, float(pr_vec.max()), float(pr_vec[-1]), gap_g, 1.0 - d_val])

table(pr_rows, ["Damping d", "Top Page", "Max Rank", "Dangling 'pdf' Rank", "Actual Gap", "Bound 1 - d"], fmt="%.4f")

fig, axes = figure(1, 2, width=6.8, height=3.0)

ax = axes[0]
states_inv = np.arange(7)
ax.bar(states_inv, pi_lib, width=0.58, color=COLORS["sky"], edgecolor=COLORS["cobalt"], lw=1.1, label=r"Exact linear solve $\pi_x$")
ax.plot(states_inv, emp_inv, "o", color=COLORS["carmine"], ms=5.0, label=r"Simulated ($2\times 10^5$ wk)")
ax.axvline(2.5, color="#555555", ls="--", lw=1.0, label=r"Reorder threshold $s = 2$")
ax.set_xticks(states_inv)
ax.set_ylim(0.0, 0.285)
ax.set_xlabel("End-of-week stock $x$ (units)")
ax.set_ylabel(r"Stationary probability $\pi_x$")
ax.legend(loc="upper right", fontsize=7.5)
panel_label(ax, "(a)")

ax = axes[1]
cols_web = palette(6)
markers_idx = [0, 20, 37, 44]
for idx_p, (p_name, col) in enumerate(zip(pages, cols_web)):
    ls = "--" if p_name == "pdf" else "-"
    ax.plot(d_grid, pr_curves[:, idx_p], ls=ls, color=col, lw=1.5, label=p_name)
ax.axvline(0.85, color="#444444", ls=":", lw=1.0)
ax.set_xlim(0.10, 1.0)
ax.set_ylim(0.04, 0.345)
ax.set_xlabel("Damping factor $d$ (dimensionless)")
ax.set_ylabel("PageRank probability (dimensionless)")
ax.legend(loc="upper left", bbox_to_anchor=(0.13, 0.99), ncol=2, fontsize=7.5)
panel_label(ax, "(b)")

show_figure(fig, "ch06_inventory_and_pagerank")

# %% [markdown]
# ### How to Read the Figures
#
# - **Figure `ch06_ehrenfest_mixing`:** In Panel **(a)**, exact matrix powers $P^k$ (Tier 1) show the periodic Ehrenfest chain stalling permanently at $d_{\mathrm{TV}} = 0.50$, whereas the lazy chain from $X_0 = 0$ exhibits a flat plateau near $1.0$ before plunging steeply past $\varepsilon = 0.25$ at $t_{\mathrm{mix}}(1/4) = 39$ steps with asymptotic slope $(1 - \gamma)^k$. Panel **(b)** compares exact mixing times against the Diaconis cutoff curve $\frac{1}{2}N\ln N + 0.45 N$ and the linear relaxation time $t_{\mathrm{rel}} = N$ (Tier 1).
# - **Figure `ch06_inventory_and_pagerank`:** Panel **(a)** overlays $2 \times 10^5$ simulated inventory weeks (Tier 3 markers) onto the exact stationary solve $\pi_x$ (Tier 1 bars), peaking at $x = 3, 4$ after replenishment to $S = 6$. Panel **(b)** traces exact PageRank solutions $\pi(d)$ across $d \in [0.10, 0.99]$ (Tier 1), showing how teleportation prevents the dangling `pdf` node (dashed line) from draining or disconnecting the network while concentrating authority on strongly linked hub pages (`blog`, `shop`, `docs`) as $d \to 1$.
#
# ## 5. Summary and Self-Check Questions
#
# - **Stationarity and return times:** Every finite irreducible chain has a unique positive stationary law $\pi$ solving $\pi P = \pi$, with mean return times $m_{ii} = 1 / \pi_i$ (Kac's theorem), mean first-passage matrix $m_{ij} = (Z_{jj} - Z_{ij}) / \pi_j$ from $Z = (I - P + \mathbf{1}\pi)^{-1}$, and start-invariant Kemeny constant $K = \operatorname{tr}(Z) - 1$.
# - **Aperiodicity and mixing:** Convergence of $P^k(i, \cdot) \to \pi$ in total variation requires $\gamma = 1 - \lvert \lambda_2 \rvert > 0$; periodic chains have $\gamma = 0$ and never mix, whereas lazy chains ( $P_{\mathrm{lazy}} = \frac{1}{2}(I + P)$ ) share $\pi$ while ensuring $\gamma > 0$.
# - **Reversibility and PageRank:** Detailed balance $\pi_i P_{ij} = \pi_j P_{ji}$ forces a purely real spectrum; PageRank enforces irreducibility, aperiodicity, and spectral gap $\gamma \ge 1 - d$ via uniform teleportation and dangling-node redistribution.
#
# ### Self-Check Questions
#
# 1. **Question:** Does making an irreducible Markov chain lazy via $P_{\mathrm{lazy}} = \frac{1}{2}(I + P)$ alter its stationary distribution $\pi$ or its mean return times $1 / \pi_i$?
#    **Answer:** Neither changes: $\pi P_{\mathrm{lazy}} = \frac{1}{2}\pi + \frac{1}{2}\pi P = \pi$, so $\pi$ and every Kac mean return time $m_{ii} = 1 / \pi_i$ remain identical, even though off-diagonal passage times $m_{ij}$ ( $i \neq j$ ) double because the chain idles on half its steps.
# 2. **Question:** Why does a complex conjugate pair of eigenvalues immediately prove that a finite Markov chain is non-reversible?
#    **Answer:** Detailed balance $\pi_i P_{ij} = \pi_j P_{ji}$ implies $D^{1/2} P D^{-1/2}$ is real symmetric (where $D = \operatorname{diag}(\pi)$ ), and every real symmetric matrix has strictly real eigenvalues; complex eigenvalues indicate net cyclic probability currents in equilibrium.
# 3. **Question:** What happens to PageRank power iteration as the damping parameter $d$ approaches $1$?
#    **Answer:** The spectral gap lower bound $1 - d$ shrinks toward zero, slowing power-iteration convergence (from $\sim 80$ steps at $d = 0.85$ to $> 10^3$ steps at $d = 0.99$ ) and concentrating rank inside closed or nearly closed link components.
#
# ## 6. Exercises
#
# 1. **Diffusive Mixing on a Cycle vs Cutoff:** For the lazy simple random walk on an $n$ -vertex cycle ( $P_{ii} = 1/2$, $P_{i, (i \pm 1) \bmod n} = 1/4$ ), compute the exact mixing time $t_{\mathrm{mix}}(1/4)$ and relaxation time $t_{\mathrm{rel}} = 1 / \gamma$ for $n \in \{8, 16, 32, 64, 128\}$. Verify the analytical spectral gap $\gamma = \frac{1}{2}\bigl(1 - \cos(2\pi / n)\bigr)$ and show that both $t_{\mathrm{mix}}(1/4)$ and $t_{\mathrm{rel}}$ scale quadratically as $O(n^2)$ without a logarithmic cutoff factor.
# 2. **Optimal $(s, S)$ Inventory Policy Search:** Compute the exact long-run weekly expected cost of `models.inventory_chain(s, S, demand_mean=2.0)` over $s \in \{0, 1, 2, 3, 4\}$ and $S \in \{s + 1, \dots, 15\}$ with holding cost $c_h = 1$ per end-of-week unit, lost-sale penalty $c_{\ell} = 20$ per unmet unit, and fixed ordering cost $c_o = 15$ whenever end-of-week stock satisfies $x \le s$. Identify the global cost-minimizing policy $(s^{\ast}, S^{\ast})$ and explain why extending the search beyond $S = 10$ is essential to verify an interior optimum.
# 3. **Implement It Yourself — Sparse Adjacency-List PageRank:** Implement PageRank power iteration using only a sparse dictionary of outgoing links `{node: [targets]}` (never forming a dense $n \times n$ Google matrix), handling dangling nodes and damping $d = 0.85$ in $O(\lvert V \rvert + \lvert E \rvert)$ work per step. Verify agreement to $10^{-13}$ against `engstoch.markov.pagerank` on `models.web_graph()` and confirm that single-step $\ell_1$ residuals contract by a factor bounded by $d$.
#
# [Worked Solutions · 06](../solutions/06_solutions.ipynb)
