# %% [markdown]
# # 05 · Discrete-Time Markov Chains
#
# A discrete-time stochastic process satisfies the Markov property when its conditional law at the next epoch depends only on its present state and not on its earlier trajectory. Despite this structural simplicity, finite Markov chains govern engineering reliability models, inventory replenishment policies, packet switches observed at departure epochs, and daily hydrological persistence records. Matrix powers, directed-graph decomposition, and multinomial count statistics answer the fundamental transient, structural, and inferential questions for such systems.
#
# **Prerequisites:** Chapter 00 (randomness and generators); matrix algebra and linear systems · **Estimated Study Time:** 75 minutes
#
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# - **Conceptual and Probabilistic:** Formulate row-stochastic transition matrices, apply the Chapman–Kolmogorov semigroup equations for $n$ -step distributions, and decompose a finite state space into transient and recurrent communicating classes with well-defined periods.
# - **Algorithmic:** Implement breadth-first search (BFS) cycle-gcd period detection and boundary-masked multinomial maximum-likelihood estimation (MLE) from scratch in pure NumPy.
# - **Verification and Data Hygiene:** Verify ergodic occupation averages and geometric sojourn distributions against analytical closed forms, and diagnose how seasonal non-homogeneity in ten years of daily rainfall records (`weather.csv`) masquerades as second-order memory under the Anderson–Goodman likelihood-ratio test.
#
# ### Engineering Motivation
#
# Consider two recurring engineering tasks: predicting multi-day wet/dry persistence for stormwater reservoir sizing, and tracking daily equipment degradation across operational states. Both problems require (i) propagating state probabilities forward over finite horizons, (ii) determining whether subsets of states trap the system permanently or cycle periodically, and (iii) estimating transition probabilities from historical logs without boundary artifacts or unverified time-homogeneity assumptions.
#
# | Symbol | Meaning | Domain / Units |
# |---|---|---|
# | $S = \{0, 1, \dots, m - 1\}$ | Finite discrete state space | Dimensionless indices ( $m \ge 1$ ) |
# | $X_n$ | Chain state at discrete epoch $n$ | $X_n \in S$, epoch $n \in \mathbb{N}_0$ (steps or days) |
# | $P = (P_{ij})$ | One-step row-stochastic transition matrix | $P_{ij} \ge 0$, $\sum_{j \in S} P_{ij} = 1$ |
# | $P^{(n)} = P^n$ | $n$ -step transition probability matrix | Entries $P_{ij}^{(n)} \in [0, 1]$ |
# | $\mu_n$ | State distribution row vector at epoch $n$ | $\mu_n = \mu_0 P^n$, $\sum_{i \in S} \mu_{n,i} = 1$ |
# | $d(i)$ | Period of state $i$ (class invariant) | Positive integer $\gcd\{n \ge 1 : P_{ii}^{(n)} > 0\}$ |
# | $\pi$ | Stationary probability row vector | $\pi P = \pi$, $\pi_i \ge 0$, $\sum_{i \in S} \pi_i = 1$ |
# | $S_i$ | Single-visit sojourn duration in state $i$ | Positive integer steps, $\mathbb{E}[S_i] = 1 / (1 - P_{ii})$ |
# | $n_{ij}, n_i$ | Observed transition counts and row departures | Non-negative integers, $n_i = \sum_{j \in S} n_{ij}$ |
# | $G^2$ | Anderson–Goodman order-test statistic | Dimensionless, asymptotic $\chi^2_{m(m - 1)^2}$ |
#
# ## 2. Physical Principles and Probabilistic Formulation
#
# ### The Markov Property and Chapman–Kolmogorov Equations
#
# Let $(X_n)_{n \ge 0}$ be a stochastic process taking values in a finite state space $S = \{0, 1, \dots, m - 1\}$. The process is a **time-homogeneous first-order Markov chain** with transition matrix $P \in \mathbb{R}^{m \times m}$ if for every $n \ge 0$ and every trajectory $(i_0, i_1, \dots, i_{n-1}, i, j) \in S^{n+2}$ with positive joint probability,
#
# $$\mathbb{P}(X_{n+1} = j \mid X_n = i, X_{n-1} = i_{n-1}, \dots, X_0 = i_0) = \mathbb{P}(X_{n+1} = j \mid X_n = i) = P_{ij}.$$
#
# Every row of $P$ is a conditional probability mass function, so $P_{ij} \ge 0$ and $\sum_{j=0}^{m-1} P_{ij} = 1$ (equivalently, $P \mathbf{1} = \mathbf{1}$ where $\mathbf{1}$ is the all-ones column vector). Conditioning on the intermediate state $X_r = k$ at step $r$ yields the **Chapman–Kolmogorov equation** for $P_{ij}^{(r+s)} = \mathbb{P}(X_{r+s} = j \mid X_0 = i)$:
#
# $$P_{ij}^{(r+s)} = \sum_{k=0}^{m-1} P_{ik}^{(r)} P_{kj}^{(s)} \quad \Longleftrightarrow \quad P^{(n)} = P^n.$$
#
# Representing an initial state law as a row vector $\mu_0$, the marginal distribution after $n$ steps is $\mu_n = \mu_0 P^n$. For the canonical two-state dry/wet chain with $P(\text{dry} \to \text{wet}) = a \in (0, 1)$ and $P(\text{wet} \to \text{dry}) = b \in (0, 1)$,
#
# $$P = \begin{pmatrix} 1 - a & a \\ b & 1 - b \end{pmatrix}, \qquad P^n = \frac{1}{a + b}\begin{pmatrix} b & a \\ b & a \end{pmatrix} + \frac{(1 - a - b)^n}{a + b}\begin{pmatrix} a & -a \\ -b & b \end{pmatrix}.$$
#
# Provided $a + b \in (0, 2)$, the eigenvalues of $P$ are $\lambda_1 = 1$ and $\lambda_2 = 1 - a - b \in (-1, 1)$, so both rows of $P^n$ converge geometrically at rate $\lvert 1 - a - b \rvert^n$ to the unique stationary distribution $\pi = \bigl(b / (a + b), a / (a + b)\bigr)$. Furthermore, once the chain enters state $i$, each subsequent step remains in $i$ with probability $P_{ii}$ and exits with probability $1 - P_{ii}$, giving a **geometric sojourn duration** $\mathbb{P}(S_i = \ell) = (1 - P_{ii}) P_{ii}^{\ell - 1}$ for $\ell \ge 1$ with mean $\mathbb{E}[S_i] = 1 / (1 - P_{ii})$.
#
# ### Communicating Classes, Recurrence, Periodicity, and Ergodic Averages
#
# Associate to $P$ the directed transition graph $G = (S, E)$ with edge $(i, j) \in E$ whenever $P_{ij} > 0$. State $j$ is accessible from $i$ (written $i \to j$ ) if $G$ contains a directed path from $i$ to $j$, and $i \leftrightarrow j$ if $i \to j$ and $j \to i$. Mutual accessibility partitions $S$ into **communicating classes** — the strongly connected components of $G$ (computed in $O(\lvert S \rvert + \lvert E \rvert)$ time by Tarjan's depth-first algorithm):
#
# 1. **Closed (Recurrent) vs Open (Transient) Classes:** On a *finite* state space, a communicating class $C$ is **recurrent** ( $\mathbb{P}_i(\text{return to } i) = 1$ for all $i \in C$ ) if and only if $C$ is **closed** ( $\sum_{j \in C} P_{ij} = 1$ for every $i \in C$ ). Any open class leaks probability into downstream classes and is **transient** ( $\sum_{n=0}^{\infty} P_{ii}^{(n)} < \infty$, so the chain leaves $C$ permanently with probability $1$ ).
# 2. **Periodicity:** The period of state $i$ is $d(i) = \gcd\{n \ge 1 : P_{ii}^{(n)} > 0\}$, which takes a common value across each communicating class. If $d = 1$, the class is **aperiodic**. If $d \ge 2$ (as in the Ehrenfest diffusion urn where ball count parity alternates at every step, giving $d = 2$ ), $P^n$ oscillates across cyclic subclasses rather than converging elementwise, yet the **ergodic theorem** still guarantees almost-sure convergence of empirical occupation fractions for any irreducible finite chain:
#
# $$\lim_{N \to \infty} \frac{1}{N} \sum_{k=0}^{N-1} \mathbf{1}\{X_k = i\} = \pi_i \qquad \text{almost surely}.$$
#
# ### Maximum-Likelihood Estimation and Order / Homogeneity Testing
#
# Given a single observed trajectory $(x_0, x_1, \dots, x_T) \in S^{T+1}$ with transition counts $n_{ij} = \sum_{t=0}^{T-1} \mathbf{1}\{x_t = i, x_{t+1} = j\}$ and row totals $n_i = \sum_{j=0}^{m-1} n_{ij}$, the conditional log-likelihood given $x_0$ factors over departure rows:
#
# $$\ell(P) = \sum_{i=0}^{m-1} \sum_{j=0}^{m-1} n_{ij} \ln P_{ij}, \qquad \sum_{j=0}^{m-1} P_{ij} = 1.$$
#
# Maximizing each row independently via Lagrange multipliers yields the multinomial MLE and its asymptotic standard error (for $n_i > 0$ ):
#
# $$\hat{P}_{ij} = \frac{n_{ij}}{n_i}, \qquad \widehat{\mathrm{SE}}(\hat{P}_{ij}) = \sqrt{\frac{\hat{P}_{ij}(1 - \hat{P}_{ij})}{n_i}}.$$
#
# To test the null hypothesis that $(x_t)$ is a **first-order** homogeneous Markov chain against a **second-order** alternative $\mathbb{P}(X_{t+1} = k \mid X_t = j, X_{t-1} = i) = p_{ijk}$, Anderson and Goodman (1957) introduced the triple-count likelihood-ratio statistic $n_{ijk} = \sum_{t=1}^{T-1} \mathbf{1}\{x_{t-1} = i, x_t = j, x_{t+1} = k\}$:
#
# $$G^2 = 2 \sum_{i,j,k} n_{ijk} \ln\left(\frac{n_{ijk} / n_{ij\cdot}}{n_{\cdot jk} / n_{\cdot j\cdot}}\right) \xrightarrow{d} \chi^2_{m(m - 1)^2} \quad \text{under } H_0.$$
# %%
from engstoch import datasets, models
from engstoch import markov as mk


# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# Two core discrete-chain algorithms benefit from transparent from-scratch inspection before calling `engstoch`:
#
# 1. **Graph-Theoretic Period Detection via BFS Spanning Levels:** Computing matrix powers $P^n$ to find $d(C) = \gcd\{n \ge 1 : P_{ii}^{(n)} > 0\}$ is slow and susceptible to floating-point underflow on large graphs. Instead, build a breadth-first search tree rooted at $r \in C$ with integer depth $\ell(i)$ for each vertex $i \in C$. Every directed edge $(i, j)$ inside $C$ closes a fundamental cycle discrepancy $\Delta(i, j) = \ell(i) + 1 - \ell(j)$, and the class period equals $\lvert \gcd_{(i,j) \in E_C} \Delta(i, j) \rvert$.
# 2. **Boundary-Masked Transition-Count MLE:** When a time series is partitioned into seasonal regimes (such as calendar quarters), transitions $(x_t, x_{t+1})$ must only be accumulated at indices $t$ where *both* endpoints belong to the target regime.
# %%
def bfs_class_period_numpy(P: np.ndarray, class_nodes: list[int]) -> int:
    """Compute the period of a communicating class via BFS level differences."""
    node_set = set(class_nodes)
    root = class_nodes[0]
    level = {root: 0}
    queue = [root]
    head = 0
    period_gcd = 0
    while head < len(queue):
        i = queue[head]
        head += 1
        for j in np.flatnonzero(P[i] > 0.0):
            j_idx = int(j)
            if j_idx not in node_set:
                continue
            if j_idx not in level:
                level[j_idx] = level[i] + 1
                queue.append(j_idx)
            else:
                period_gcd = math.gcd(period_gcd, level[i] + 1 - level[j_idx])
    if period_gcd != 0:
        return abs(period_gcd)
    return 1 if (len(class_nodes) > 1 or P[root, root] > 0.0) else 0


def masked_mle_numpy(path: np.ndarray, m: int, step_mask: np.ndarray | None = None) -> dict:
    """Multinomial transition MLE and standard errors over masked valid steps."""
    x = np.asarray(path, dtype=int)
    valid = np.ones(len(x) - 1, dtype=bool) if step_mask is None else np.asarray(step_mask, dtype=bool)
    counts = np.zeros((m, m), dtype=float)
    np.add.at(counts, (x[:-1][valid], x[1:][valid]), 1.0)
    n_i = counts.sum(axis=1, keepdims=True)
    P_hat = np.divide(counts, n_i, out=np.full((m, m), 1.0 / m), where=n_i > 0.0)
    se_hat = np.sqrt(np.divide(P_hat * (1.0 - P_hat), n_i, out=np.zeros((m, m)), where=n_i > 0.0))
    return {"P": P_hat, "std_error": se_hat, "counts": counts}


# Verify BFS period finder against engstoch on Ehrenfest (d = 2), a 3-cycle (d = 3), and weather (d = 1)
eh6 = models.ehrenfest(6)["chain"]
cyc3 = mk.MarkovChain([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
w_ref = models.weather()["chain"]

for label, ch, expected_d in [("Weather (2-state)", w_ref, 1), ("Ehrenfest (N = 6)", eh6, 2), ("Directed 3-cycle", cyc3, 3)]:
    d_num = bfs_class_period_numpy(ch.P, list(range(ch.n)))
    d_lib = ch.classify()["classes"][0]["period"]
    assert d_num == d_lib == expected_d, f"Period mismatch on {label}: {d_num} vs {d_lib}"

# Verify unmasked MLE parity against mk.estimate on weather.csv
df_weather = pd.read_csv(datasets.path("weather.csv"), comment="#")
wet_series = df_weather["wet"].to_numpy()
mle_num = masked_mle_numpy(wet_series, m=2)
mle_lib = mk.estimate(wet_series, 2, ["dry", "wet"])

assert np.allclose(mle_num["P"], mle_lib["P"], atol=1e-15)
assert np.allclose(mle_num["std_error"], mle_lib["std_error"], atol=1e-15)
print(f"Verified BFS period finder and MLE parity (max |P_num - P_lib| = {np.max(np.abs(mle_num['P'] - mle_lib['P'])):.1e})")

# %% [markdown]
# > **Numerical Watch-Out — Calendar Bucketing, Boundary Leakage, and Spurious Higher-Order Memory:**
# > In `weather.csv`, `day_of_year` runs $1 \dots 365$ across ten 365-day years (3,650 rows). Two common indexing shortcuts corrupt seasonal transition estimates:
# > 1. **Stray fifth bucket or dropped December 31:** Computing `(day_of_year - 1) // 91` maps day 365 to bucket `4` (creating a 10-day fifth bucket), whereas filtering `day_of_year < 365` silently discards December 31 every year, and `day_of_year // 92` misaligns calendar quarters. Always partition $1 \dots 365$ with explicit bin edges `q = np.digitize(doy, [1, 91, 182, 274, 366]) - 1`, which assigns all 3,650 days cleanly to four calendar quarters of $(90, 91, 92, 92)$ days per year.
# > 2. **Cross-quarter boundary transitions:** Filtering `q[:-1] == s` without checking `q[1:] == s` leaks 39 cross-quarter steps (March 31 $\to$ April 1, June 30 $\to$ July 1, September 30 $\to$ October 1, and December 31 $\to$ January 1) into the departing quarter. Always enforce `same_q = q[:-1] == q[1:]`.
# > 3. **Simpson-type seasonal pooling in the Anderson–Goodman test:** `weather.csv` was generated from a strictly *first-order* chain with seasonally varying rates, yet applying `mk.order_test` to the pooled 10-year series yields $p \approx 0.006$, falsely suggesting two-day memory because wet winter runs and dry summer runs cluster two-step triples.
# %%
doy = df_weather["day_of_year"].to_numpy()

# Demonstrate the defective // 91 bucketing vs clean 4-quarter digitize partition
q_defective = (doy - 1) // 91
q = np.digitize(doy, [1, 91, 182, 274, 366]) - 1
same_q = q[:-1] == q[1:]

assert len(np.unique(q_defective)) == 5 and int(np.sum(q_defective == 4)) == 10
assert np.array_equal(np.bincount(q), np.array([900, 910, 920, 920]))
assert int(np.sum(~same_q)) == 39

# Compare pooled order test against quarterly intra-block triple counts
pooled_order = mk.order_test(wet_series, 2)
quarter_names = ["Q1 (Jan–Mar, d 1–90)", "Q2 (Apr–Jun, d 91–181)", "Q3 (Jul–Sep, d 182–273)", "Q4 (Oct–Dec, d 274–365)"]
watch_rows = []
valid_triple = (q[:-2] == q[1:-1]) & (q[1:-1] == q[2:])

for s_idx, q_name in enumerate(quarter_names):
    step_mask = same_q & (q[:-1] == s_idx)
    est_q = masked_mle_numpy(wet_series, m=2, step_mask=step_mask)
    # Anderson-Goodman G^2 restricted to triples wholly inside quarter s_idx
    t_mask = valid_triple & (q[:-2] == s_idx)
    n3 = np.zeros((2, 2, 2))
    np.add.at(n3, (wet_series[:-2][t_mask], wet_series[1:-1][t_mask], wet_series[2:][t_mask]), 1.0)
    n_ij = n3.sum(axis=2, keepdims=True)
    n_jk = n3.sum(axis=0, keepdims=True)
    n_j = n3.sum(axis=(0, 2), keepdims=True)
    ratio = np.where(n3 > 0, (n3 / np.maximum(n_ij, 1.0)) / (n_jk / np.maximum(n_j, 1.0)), 1.0)
    g2_q = float(2.0 * np.sum(n3 * np.log(ratio)))
    p_q = float(engstoch.special.chi2_sf(g2_q, 2))
    watch_rows.append([
        q_name,
        int(step_mask.sum()),
        est_q["P"][0, 1],
        est_q["std_error"][0, 1],
        est_q["P"][1, 0],
        g2_q,
        p_q,
    ])

print(f"Pooled 10-year Anderson-Goodman test: G^2 = {pooled_order['G2']:.3f}, df = {pooled_order['df']}, p = {pooled_order['p_value']:.4f}")
table(
    watch_rows,
    ["Quarter", "Steps", "P(dry->wet)", "SE(d->w)", "P(wet->dry)", "Intra-Q G^2", "p-value"],
    fmt="%.4f",
)
assert pooled_order["p_value"] < 0.01
assert all(row[6] > 0.05 for row in watch_rows), "Every individual quarter is consistent with first-order memory"

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# ### Multi-Step Convergence and State-Space Classification
#
# With `engstoch.markov.MarkovChain`, matrix powers $P^k$ (`n_step`), marginal propagation $\mu_0 P^k$ (`distribution`), Tarjan strongly connected component classification (`classify`), stationary solves (`stationary`), and path simulation (`simulate`) are available in a single validated interface. Below we examine geometric memory loss on the two-state weather model ( $a = 0.2, b = 0.6$, second eigenvalue $\lambda_2 = 0.2$ ) alongside a six-state reducible chain `A..F` containing an aperiodic closed class `{A, B}`, an open transient class `{C, D}`, and a period-2 closed class `{E, F}`.
# %%
chain_w = models.weather(p_dw=0.2, p_wd=0.6)["chain"]
pi_w = chain_w.stationary()
p0_wet = np.array([0.0, 1.0])

step_rows = []
for k in (1, 2, 5, 10, 20):
    pk_wet = float(chain_w.distribution(p0_wet, k)[1])
    exact_wet = 0.25 + 0.75 * (0.2**k)
    assert abs(pk_wet - exact_wet) < 1e-14
    step_rows.append([k, float(chain_w.n_step(k)[0, 1]), pk_wet, abs(pk_wet - float(pi_w[1]))])

table(step_rows, ["Step k", "P^k(dry->wet)", "P^k(wet->wet)", "|P^k(wet->wet) - pi_wet|"], fmt="%.6f")

P_red = np.array([
    [0.5, 0.5, 0.0, 0.0, 0.0, 0.0],
    [0.3, 0.7, 0.0, 0.0, 0.0, 0.0],
    [0.2, 0.0, 0.3, 0.5, 0.0, 0.0],
    [0.0, 0.0, 0.4, 0.0, 0.6, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
])
chain_red = mk.MarkovChain(P_red, list("ABCDEF"))
cls_info = chain_red.classify()

cls_rows = [
    [",".join(c_item["states"]), "recurrent (closed)" if c_item["recurrent"] else "transient (open)", c_item["period"]]
    for c_item in cls_info["classes"]
]
table(cls_rows, ["Communicating Class", "Classification", "Period"], fmt="%s")

assert not cls_info["irreducible"] and not cls_info["aperiodic"]
assert np.allclose(chain_red.n_step(50)[2, 2:4], 0.0, atol=1e-6)
assert np.allclose(chain_red.n_step(50)[4], [0, 0, 0, 0, 1, 0]) and np.allclose(chain_red.n_step(51)[4], [0, 0, 0, 0, 0, 1])

# %% [markdown]
# ### Ergodic Convergence and Geometric Sojourn Verification
#
# Simulating $20{,}000$ days of the homogeneous weather chain from both initial states illustrates the ergodic law of large numbers and verifies that uninterrupted wet spells follow the exact geometric distribution $\mathbb{P}(S_{\mathrm{wet}} = \ell) = p_{\mathrm{wd}}(1 - p_{\mathrm{wd}})^{\ell - 1}$ with mean $1 / p_{\mathrm{wd}} = 5 / 3 \approx 1.667$ days.
# %%
n_sim = 20_000
path_dry = chain_w.simulate(n_sim, "dry", R(501))
path_wet = chain_w.simulate(n_sim, "wet", R(502))
epochs = np.arange(1, len(path_dry) + 1)
run_avg_dry = np.cumsum(path_dry == 1) / epochs
run_avg_wet = np.cumsum(path_wet == 1) / epochs

# Asymptotic variance of wet indicator for 2-state chain: pi_1 (1 - pi_1) (1 + lambda_2) / (1 - lambda_2)
lam2 = float(chain_w.spectral_gap()["eigenvalues"][1].real)
sigma_erg = math.sqrt(float(pi_w[1] * pi_w[0]) * (1.0 + lam2) / (1.0 - lam2))

# Extract wet-spell lengths from path_dry
splits = np.split(path_dry, np.flatnonzero(np.diff(path_dry)) + 1)
wet_spells = np.array([len(seg) for seg in splits if seg[0] == 1], dtype=int)
max_l = 8
lengths = np.arange(1, max_l + 1)
emp_pmf = np.array([np.mean(wet_spells == ell) for ell in lengths])
geo_pmf = 0.6 * (0.4 ** (lengths - 1))

assert abs(float(run_avg_dry[-1]) - float(pi_w[1])) < 3.0 * sigma_erg / math.sqrt(n_sim)
assert abs(float(wet_spells.mean()) - 1.0 / 0.6) < 0.05

fig, axes = figure(1, 2, width=6.8, height=3.0)

ax = axes[0]
env = 2.0 * sigma_erg / np.sqrt(epochs)
ax.fill_between(epochs, pi_w[1] - env, pi_w[1] + env, color=COLORS["ice"], label=r"$\pi_{\mathrm{wet}} \pm 2\sigma_{\mathrm{asym}}/\sqrt{n}$")
ax.semilogx(epochs, run_avg_dry, color=COLORS["cobalt"], lw=1.5, label=r"Start $X_0 = \mathrm{dry}$")
ax.semilogx(epochs, run_avg_wet, color=COLORS["crimson"], lw=1.5, label=r"Start $X_0 = \mathrm{wet}$")
ax.axhline(pi_w[1], color="#333333", ls="--", lw=1.1, label=r"Exact $\pi_{\mathrm{wet}} = 0.25$")
ax.set_xlim(1, n_sim)
ax.set_ylim(0.0, 0.92)
ax.set_xlabel("Simulated horizon $n$ (days)")
ax.set_ylabel("Wet-day fraction (dimensionless)")
ax.legend(loc="upper right", fontsize=7.8)
panel_label(ax, "(a)", x=0.05, y=0.95)

ax = axes[1]
ax.semilogy(lengths, geo_pmf, "-", color=COLORS["cobalt"], lw=1.6, label=r"Exact $p_{\mathrm{wd}}(1 - p_{\mathrm{wd}})^{\ell - 1}$")
ax.semilogy(lengths, emp_pmf, "o", color=COLORS["crimson"], ms=5.2, mfc="white", mew=1.4, label="Simulated wet spells")
ax.set_xlim(0.6, max_l + 0.4)
ax.set_ylim(6e-4, 1.45)
ax.set_xticks(lengths)
ax.set_xlabel(r"Wet-spell duration $\ell$ (days)")
ax.set_ylabel(r"Probability $\mathbb{P}(S_{\mathrm{wet}} = \ell)$")
ax.legend(loc="upper right", fontsize=8.0)
panel_label(ax, "(b)")

show_figure(fig, "ch05_ergodic_and_sojourns")

# %% [markdown]
# ### Seasonal Transition Structure in `weather.csv`
#
# Using the exact 4-quarter partition `q = np.digitize(doy, [1, 91, 182, 274, 366]) - 1` with boundary masking `same_q = q[:-1] == q[1:]`, we contrast the quarterly transition probabilities and implied quasi-stationary wet fractions against the pooled 10-year homogeneous fit and the empirical day-of-year wet frequency across the 365-day annual cycle.
# %%
q_idx = np.arange(1, 5)
q_short = ["Q1\nJan–Mar", "Q2\nApr–Jun", "Q3\nJul–Sep", "Q4\nOct–Dec"]
p_dw_q = np.array([row[2] for row in watch_rows])
se_dw_q = np.array([row[3] for row in watch_rows])
p_wd_q = np.array([row[4] for row in watch_rows])

# Recompute SE for P(wet -> dry) per quarter
se_wd_q = np.array([
    masked_mle_numpy(wet_series, m=2, step_mask=same_q & (q[:-1] == s))["std_error"][1, 0]
    for s in range(4)
])
pi_wet_q = p_dw_q / (p_dw_q + p_wd_q)

# Empirical 10-year wet fraction smoothed with a periodic 31-day circular window over days 1..365
daily_wet = wet_series.reshape(10, 365).mean(axis=0)
kernel = np.ones(31) / 31.0
padded = np.r_[daily_wet[-15:], daily_wet, daily_wet[:15]]
smooth_wet = np.convolve(padded, kernel, mode="valid")
doy_grid = np.arange(1, 366)
q_edges = np.array([1.0, 91.0, 182.0, 274.0, 366.0])

assert abs(float(wet_series.mean()) - float(mle_lib["chain"].stationary()[1])) < 0.002
assert float(pi_wet_q[0] - pi_wet_q[2]) > 0.18, "Winter Q1 wet fraction exceeds summer Q3 by > 18 percentage points"

fig, axes = figure(1, 2, width=6.8, height=3.0)

ax = axes[0]
ax.errorbar(q_idx - 0.08, p_dw_q, yerr=2.0 * se_dw_q, fmt="o-", color=COLORS["cobalt"], capsize=3, lw=1.4, label=r"Quarterly $\hat{P}(\mathrm{dry}\to\mathrm{wet})$")
ax.errorbar(q_idx + 0.08, p_wd_q, yerr=2.0 * se_wd_q, fmt="s-", color=COLORS["crimson"], capsize=3, lw=1.4, label=r"Quarterly $\hat{P}(\mathrm{wet}\to\mathrm{dry})$")
ax.axhline(mle_lib["P"][0, 1], color=COLORS["cobalt"], ls="--", lw=1.0, alpha=0.75, label="Pooled 10-yr MLE")
ax.axhline(mle_lib["P"][1, 0], color=COLORS["crimson"], ls="--", lw=1.0, alpha=0.75)
ax.set_xticks(q_idx)
ax.set_xticklabels(q_short)
ax.set_ylim(0.05, 0.98)
ax.set_xlabel("Calendar quarter")
ax.set_ylabel("Transition probability (per day)")
ax.legend(loc="upper right", fontsize=7.4)
panel_label(ax, "(a)")

ax = axes[1]
ax.plot(doy_grid, smooth_wet, color=COLORS["cerulean"], lw=1.7, label="31-day rolling data mean")
ax.stairs(pi_wet_q, q_edges, baseline=None, color=COLORS["carmine"], lw=1.7, label=r"Quarterly stationary $\hat{\pi}_{\mathrm{wet}}$")
ax.axhline(mle_lib["chain"].stationary()[1], color="#444444", ls="--", lw=1.1, label=r"Pooled homogeneous $\hat{\pi}_{\mathrm{wet}}$")
ax.set_xlim(1, 366)
ax.set_ylim(0.08, 0.56)
ax.set_xlabel("Day of year (d)")
ax.set_ylabel("Wet-day probability (dimensionless)")
ax.legend(loc="upper center", fontsize=7.5)
panel_label(ax, "(b)")

show_figure(fig, "ch05_weather_seasonality")

# %% [markdown]
# ### How to Read the Figures
#
# - **Figure `ch05_ergodic_and_sojourns`:** Panel **(a)** compares fixed-seed Monte Carlo running averages (Tier 3) from opposite starting states against the exact stationary wet probability $\pi_{\mathrm{wet}} = 0.25$ and its analytical $\pm 2 \sigma_{\mathrm{asym}} / \sqrt{n}$ central-limit envelope (Tier 1). Panel **(b)** plots the exact geometric sojourn PMF (solid cobalt line, Tier 1) against open crimson markers from $20{,}000$ simulated days (Tier 3); log-linear alignment confirms memoryless state holding times.
# - **Figure `ch05_weather_seasonality`:** Panel **(a)** displays boundary-masked quarterly MLEs with $\pm 2 \mathrm{SE}$ binomial error bars on `weather.csv` (Tier 3), revealing why the pooled dashed lines misrepresent both winter wet persistence and summer dry spells. Panel **(b)** overlays the 31-day circular moving average of empirical rainfall frequency against the piecewise-constant quarterly stationary fractions plotted across `[1, 366]` via `ax.stairs`.
#
# ## 5. Summary and Self-Check Questions
#
# - **Matrix powers and memory decay:** An $n$ -step transition distribution satisfies $\mu_n = \mu_0 P^n$; for an irreducible aperiodic finite chain, $P^n$ converges geometrically to $\mathbf{1}\pi$ at rate $\lvert \lambda_2 \rvert^n$.
# - **Graph structure:** Communicating classes correspond to Tarjan strongly connected components; on a finite state space, closed classes are recurrent and open classes are transient, while class periods follow from BFS cycle discrepancies without matrix exponentiation.
# - **Inference and model adequacy:** Multinomial row fractions $\hat{P}_{ij} = n_{ij} / n_i$ maximize the first-order likelihood, but seasonal non-homogeneity must be stratified (with strict boundary masking) before interpreting higher-order likelihood-ratio rejections.
#
# ### Self-Check Questions
#
# 1. **Question:** A finite Markov chain has a recurrent class $\{E, F\}$ with $P_{EF} = P_{FE} = 1$. Does $P^n$ converge as $n \to \infty$, and does the time-average fraction of visits to $E$ converge?
#    **Answer:** $P^n$ does not converge because the class has period $d = 2$, alternating between the identity matrix (even $n$ ) and the swap matrix (odd $n$ ). However, the empirical occupation fraction of $E$ inside $\{E, F\}$ converges almost surely to $\pi_E = 1/2$ by the ergodic theorem.
# 2. **Question:** Why do state sojourn durations in a time-homogeneous first-order Markov chain always follow a geometric distribution?
#    **Answer:** By the Markov property and time homogeneity, conditioned on currently occupying state $i$, each step independently stays in $i$ with probability $P_{ii}$ and exits with probability $1 - P_{ii}$, regardless of how many steps have already been spent in $i$.
# 3. **Question:** Why did the pooled Anderson–Goodman test reject first-order memory on `weather.csv` even though each individual quarter passed?
#    **Answer:** Pooling wet winter months (high $P_{01}$, low $P_{10}$ ) with dry summer months (low $P_{01}$, high $P_{10}$ ) creates positive clustering across consecutive pairs $(X_{t-1}, X_t, X_{t+1})$: observing $X_{t-1} = 1$ signals winter, elevating $\mathbb{P}(X_{t+1} = 1 \mid X_t = 1, X_{t-1} = 1)$ relative to the seasonally averaged first-order rate.
#
# ## 6. Exercises
#
# 1. **Preventive vs Corrective Machine Maintenance:** A production machine occupies one of three daily states — `good`, `worn`, or `broken`. Under a corrective-only policy, transition rows are $[0.90, 0.08, 0.02]$ from `good`, $[0.00, 0.85, 0.15]$ from `worn`, and $[0.70, 0.00, 0.30]$ from `broken`. Compute the exact stationary distribution, verify it against a $10^5$ -day simulation, and quantify how much a preventive policy that repairs half of worn machines daily (row `[0.50, 0.45, 0.05]`) reduces the long-run fraction of broken days.
# 2. **Seasonal vs Homogeneous Annual Wet-Spell Maxima:** Partition `weather.csv` into four calendar quarters using `q = np.digitize(df["day_of_year"].to_numpy(), [1, 91, 182, 274, 366]) - 1` and fit four boundary-masked quarterly chains (`same_q = q[:-1] == q[1:]`). Simulate 100 synthetic 10-year records from both the quarterly-piecewise chain and the pooled homogeneous chain, compare the distribution of the annual longest wet spell with the observed 10-year data, and explain why piecewise-quarterly averaging still underestimates the observed peak spell length relative to a smooth cosine seasonal chain.
# 3. **Implement It Yourself — Multinomial MLE with Zero-Row Protection:** Write a pure-NumPy estimator `estimate_markov_mle(path, m)` returning transition matrix $\hat{P}$, binomial standard errors, and count matrix, with safe fallback to uniform rows ( $1 / m$ ) and zero standard error when a state has zero departures ( $n_i = 0$ ). Verify exact machine-precision agreement with `engstoch.markov.estimate` on `weather.csv` and test the zero-departure edge case.
#
# [Worked Solutions · 05](../solutions/05_solutions.ipynb)
