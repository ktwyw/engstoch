# %% [markdown]
# # Chapter 01 — Generating Non-Uniform Random Variates
#
# Pseudo-uniform streams $U \sim \mathcal{U}[0, 1)$ are only raw input to engineering simulations. Reliability models require Weibull component lifetimes, queueing engines consume exponential and gamma service times, chemical kinetics step through discrete reaction channels of arbitrary probability weights, and portfolio or multi-site load studies require correlated vectors with prescribed non-Gaussian marginals. Transforming uniforms into exact draws from these laws with guaranteed floating-point stability and $\mathcal{O}(1)$ amortized cost is the subject of random variate generation.
#
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# - Derive and apply the quantile inversion principle for continuous and discrete distributions, explaining why inversion preserves monotonicity for variance reduction while costing $\mathcal{O}(\log K)$ per discrete binary-search draw.
# - Design envelope proposals for acceptance–rejection sampling, compute exact acceptance probabilities $1 / M$, and compare Box–Muller, Marsaglia polar, and Kinderman–Monahan ratio-of-uniforms normal generators.
# - Construct Walker's alias table in $\mathcal{O}(K)$ time via Vose's two-worklist algorithm for $\mathcal{O}(1)$ discrete sampling, and implement Marsaglia–Tsang cubic-squeeze gamma and log-space Beta generation without IEEE-754 underflow.
# - Generate dependent random vectors via Cholesky factorization and Gaussian copulas while distinguishing rank correlation from linear Pearson correlation, and benchmark pure throughput without generator-allocation artifacts.
#
# | Symbol | Meaning | Domain / Units |
# | :--- | :--- | :--- |
# | $U$ | Standard uniform random input | $[0, 1)$ $[-]$ |
# | $F(x), F^{-1}(u)$ | Cumulative distribution and generalized quantile function | $[0, 1], \mathbb{R}$ $[X]$ |
# | $f(x), g(x)$ | Target probability density and proposal envelope density | $\mathbb{R}_{\ge 0}$ $[X^{-1}]$ |
# | $M$ | Envelope domination constant satisfying $f(x) \le M g(x)$ | $[1, \infty)$ $[-]$ |
# | $K, p_k$ | Discrete support size and probability mass of outcome $k$ | $\mathbb{Z}_{>0}, [0, 1]$ $[-]$ |
# | $q_k, a_k$ | Walker–Vose primary column threshold and alias index | $[0, 1], \{0, \dots, K - 1\}$ $[-]$ |
# | $\alpha, \beta$ | Shape parameters of Gamma and Beta distributions | $\mathbb{R}_{>0}$ $[-]$ |
# | $\mathbf{L}, \mathbf{\Sigma}$ | Lower Cholesky factor and covariance or correlation matrix | $\mathbb{R}^{d \times d}$ $[X], [X^2]$ |

# %%
import timeit

from scipy import stats

from engstoch import rng as rg
from engstoch import rngtests as rt
from engstoch import special as sf

# %% [markdown]
# ## 2. Physical Principles and Probabilistic Formulation
#
# ### 2.1 Quantile Inversion (Continuous and Discrete)
#
# For any distribution function $F : \mathbb{R} \to [0, 1]$, define the generalized inverse $F^{-1}(u) = \inf \{ x \in \mathbb{R} : F(x) \ge u \}$ for $u \in (0, 1)$. Because the set $\{ u : F^{-1}(u) \le x \}$ coincides with $\{ u : u \le F(x) \}$ by right-continuity of $F$, drawing $U \sim \mathcal{U}(0, 1)$ gives
#
# $$P\left(F^{-1}(U) \le x\right) = P\left(U \le F(x)\right) = F(x)$$
#
# For exponential waiting times of rate $\lambda > 0$, $F(x) = 1 - e^{-\lambda x}$ yields $X = -\ln(1 - U) / \lambda$ (retaining $1 - U \in (0, 1]$ avoids $\ln 0$ when $U = 0$ ); for Weibull lifetimes of shape $k$ and scale $\eta$, $X = \eta (-\ln(1 - U))^{1/k}$. For discrete probabilities $p_0, \dots, p_{K-1}$ with cumulative sums $C_k = \sum_{j=0}^k p_j$, inversion returns the smallest index $k$ with $C_k > U$ via binary search in $\mathcal{O}(\log K)$ comparisons per draw.
#
# ### 2.2 Acceptance–Rejection and Exact Normal Transforms
#
# When $F^{-1}$ has no fast closed form, let $g(x)$ be an easily sampled proposal density and $M \ge 1$ a constant such that $f(x) \le M g(x)$ everywhere. Drawing $Y \sim g$ and $U \sim \mathcal{U}(0, 1)$ independently and accepting $Y$ whenever $U \le f(Y) / (M g(Y))$ yields unconditional acceptance probability
#
# $$P(\text{accept}) = \int_{-\infty}^{\infty} \frac{f(y)}{M g(y)} g(y) \mathrm{d}y = \frac{1}{M}$$
#
# and conditional density $P(Y \le x \mid \text{accept}) = \int_{-\infty}^x \frac{f(y)}{M} \mathrm{d}y / (1 / M) = F(x)$. The number of proposals per accepted variate is geometric with mean $M$.
#
# Three classical algorithms produce exact $\mathcal{N}(0, 1)$ variates:
#
# 1. **Box–Muller (1958)**: In polar coordinates, independent normals $(Z_1, Z_2)$ have squared radius $R^2 = Z_1^2 + Z_2^2 \sim \operatorname{Exp}(1/2)$ and angle $\Theta \sim \mathcal{U}[0, 2\pi)$, giving $Z_1 = \sqrt{-2 \ln(1 - U_1)} \cos(2\pi U_2)$ and $Z_2 = \sqrt{-2 \ln(1 - U_1)} \sin(2\pi U_2)$ with acceptance $1$.
# 2. **Marsaglia's polar method (1964)**: Sample $(V_1, V_2) \sim \mathcal{U}(-1, 1)^2$ and reject outside the unit disc $0 < S = V_1^2 + V_2^2 < 1$ (acceptance $\pi / 4 \approx 0.7854$ ), eliminating trigonometric calls via $Z_i = V_i \sqrt{-2 \ln S / S}$.
# 3. **Kinderman–Monahan ratio of uniforms (1977)**: Sample $(U, V)$ uniformly on $(0, 1] \times [-\sqrt{2/e}, \sqrt{2/e}]$ and accept $X = V / U$ when $X^2 \le -4 \ln U$ (acceptance $\sqrt{\pi e} / 4 \approx 0.7306$ ).
#
# ### 2.3 Walker–Vose Alias Tables, Marsaglia–Tsang Gamma, Log-Space Beta, and Copulas
#
# - **Walker–Vose alias table (1977, 1991)**: Any $K$ -point discrete distribution can be partitioned into $K$ equal-probability columns of mass $1 / K$, each holding at most two outcomes: a primary index $j$ with conditional acceptance threshold $q_j \in [0, 1]$ and an alias index $a_j$. Vose's worklist algorithm splits scaled weights $K p_j$ into `small` ( $< 1$ ) and `large` ( $\ge 1$ ) lists, pairing one element from each in $\mathcal{O}(K)$ total setup steps; each draw then scales one uniform $K U = J + F$ (with $J = \lfloor K U \rfloor$, $F = K U - J$ ) and returns $J$ if $F < q_J$ else $a_J$ in strict $\mathcal{O}(1)$ time.
# - **Marsaglia–Tsang gamma (2000) and log-space Beta**: For shape $\alpha \ge 1$, setting $d = \alpha - 1/3$ and $c = 1 / \sqrt{9 d}$ maps $Z \sim \mathcal{N}(0, 1)$ through the cubic $V = (1 + c Z)^3 > 0$, accepting $X = d V$ when $\ln U < \frac{1}{2} Z^2 + d - d V + d \ln V$ (acceptance $> 95\%$ for all $\alpha \ge 1$ ). Shapes $0 < \alpha < 1$ apply the exact power boost $X = G (1 - U)^{1/\alpha}$ with $G \sim \operatorname{Gamma}(\alpha + 1, 1)$. Forming $B \sim \operatorname{Beta}(\alpha, \beta)$ via $X / (X + Y)$ in log-space sets $\Delta = \ln Y - \ln X$, where $\ln X = \ln G + \ln(1 - U) / \alpha$, and evaluates $(1 + e^{\Delta})^{-1}$ via $e^{-\lvert \Delta \rvert}$ to prevent exponent overflow or underflow for arbitrarily small $\alpha, \beta$.
# - **Cholesky normals and Gaussian copulas**: Factoring a symmetric positive-definite covariance $\mathbf{\Sigma} = \mathbf{L} \mathbf{L}^{\top}$ maps $\mathbf{Z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$ to $\mathbf{X} = \boldsymbol{\mu} + \mathbf{L}\mathbf{Z} \sim \mathcal{N}(\boldsymbol{\mu}, \mathbf{\Sigma})$. Applying $\mathbf{U} = \Phi(\mathbf{L}\mathbf{Z})$ for a correlation matrix $\mathbf{R} = \mathbf{L}\mathbf{L}^{\top}$ and marginal quantiles $X_j = F_j^{-1}(U_j)$ constructs a **Gaussian copula** whose bivariate Spearman rank correlation satisfies $\rho_S = \frac{6}{\pi}\arcsin(\rho_{12} / 2)$ regardless of marginal skewness.

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# We first build Vose's $\mathcal{O}(K)$ alias-table constructor and $\mathcal{O}(1)$ sampler from scratch in pure NumPy and verify exact probability-mass reconstruction and bitwise parity against `engstoch.rng.alias_table` and `engstoch.rng.alias_sample`.

# %%
def vose_alias_table_scratch(probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build (prob, alias) arrays in O(K) operations using Vose's two-worklist algorithm."""
    p = np.asarray(probs, dtype=float)
    k = len(p)
    scaled = (p / np.sum(p)) * k
    prob = np.zeros(k, dtype=float)
    alias = np.zeros(k, dtype=int)
    small = [i for i in range(k) if scaled[i] < 1.0]
    large = [i for i in range(k) if scaled[i] >= 1.0]
    while small and large:
        s = small.pop()
        g = large.pop()
        prob[s] = scaled[s]
        alias[s] = g
        scaled[g] = (scaled[g] + scaled[s]) - 1.0
        if scaled[g] < 1.0:
            small.append(g)
        else:
            large.append(g)
    for idx in large + small:
        prob[idx] = 1.0
        alias[idx] = idx
    return prob, alias


def vose_alias_sample_scratch(prob: np.ndarray, alias: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Draw discrete indices in O(1) per uniform u in [0, 1)."""
    k = len(prob)
    ku = np.asarray(u, dtype=float) * k
    col = np.minimum(ku.astype(int), k - 1)
    frac = ku - col
    return np.where(frac < prob[col], col, alias[col])


pmf_test = np.array([0.42, 0.23, 0.18, 0.11, 0.04, 0.02])
q_sc, a_sc = vose_alias_table_scratch(pmf_test)
q_lib, a_lib = rg.alias_table(pmf_test)
assert np.allclose(q_sc, q_lib, atol=1e-15)
assert np.array_equal(a_sc, a_lib)

# Reconstruct exact implied PMF from the table columns and verify stream parity
k_len = len(pmf_test)
implied_pmf = np.array(
    [(q_sc[j] + np.sum(1.0 - q_sc[(a_sc == j) & (np.arange(k_len) != j)])) / k_len for j in range(k_len)]
)
assert np.allclose(implied_pmf, pmf_test, atol=1e-15)

u_shared = R(19).random(20_000)
draws_sc = vose_alias_sample_scratch(q_sc, a_sc, u_shared)
draws_lib = rg.alias_sample((q_lib, a_lib), R(19), 20_000)
assert np.array_equal(draws_sc, draws_lib)

# %% [markdown]
# ### Numerical Watch-Out: Small-Shape Beta Underflow (`0.0 / 0.0 = NaN`) and Benchmark Warm-Up Hygiene
#
# When $\alpha = \beta = 0.001$, a naive Beta generator evaluates $X \sim \operatorname{Gamma}(0.001, 1)$ as $G_1 (1 - U_1)^{1000}$ and returns $X / (X + Y)$. Because IEEE-754 binary64 subnormals vanish below $2^{-1074} \approx 4.94 \times 10^{-324}$, every uniform draw satisfying $1 - U < 2^{-1.074} \approx 0.475$ (nearly half of all draws) underflows $(1 - U)^{1000}$ to exact `0.0`. Whenever both $X$ and $Y$ underflow simultaneously—which occurs in roughly $0.475^2 \approx 22.6\%$ of pairs—the naive quotient evaluates `0.0 / 0.0` and silently injects `NaN` values into the sample. By contrast, `rg.beta` computes $\ln Y - \ln X$ directly in log-space without exponentiating either small Gamma variate.

# %%
n_beta = 50_000
alpha_tiny = 0.001
gen_naive = R(2026)
gx = rg.gamma(alpha_tiny, gen_naive.standard_normal, gen_naive, n_beta)
gy = rg.gamma(alpha_tiny, gen_naive.standard_normal, gen_naive, n_beta)
with np.errstate(divide="ignore", invalid="ignore"):
    beta_naive = gx / (gx + gy)

nan_fraction = float(np.mean(np.isnan(beta_naive)))
gen_safe = R(2026)
beta_safe = rg.beta(alpha_tiny, alpha_tiny, gen_safe.standard_normal, gen_safe, n_beta)

theo_var = (alpha_tiny * alpha_tiny) / (((2.0 * alpha_tiny) ** 2) * (2.0 * alpha_tiny + 1.0))
assert 0.20 < nan_fraction < 0.26
assert not np.any(np.isnan(beta_safe))
assert np.all((beta_safe >= 0.0) & (beta_safe <= 1.0))
assert abs(float(np.mean(beta_safe)) - 0.5) < 0.01
assert abs(float(np.var(beta_safe)) - theo_var) < 0.01

table(
    [
        ("Naive X / (X + Y) in float64", nan_fraction, float(np.nanmean(beta_naive)), float(np.nanvar(beta_naive))),
        ("Log-space rg.beta(0.001, 0.001)", float(np.mean(np.isnan(beta_safe))), float(np.mean(beta_safe)), float(np.var(beta_safe))),
        ("Exact analytical Beta(0.001, 0.001)", 0.0, 0.5, theo_var),
    ],
    columns=["Method", "NaN fraction", "Mean", "Variance"],
    fmt="%.4g",
)

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# Next we verify continuous inversion, the three exact normal algorithms, Marsaglia–Tsang gamma, and Gaussian copulas, and run a clean throughput benchmark. To measure pure variate-generation throughput accurately, we **pre-allocate** `gen_bench = R(42)` once *outside* every timed closure and **warm up** each callable once before calling `timeit.timeit`—allocating `np.random.default_rng(...)` inside a timing lambda would benchmark OS/seed-state instantiation overhead rather than the sampling algorithm itself.

# %%
gen_check = R(101)
normal_rows = []
for label, out, theo_acc in (
    ("Inversion (AS 241 norm_ppf)", {"x": rg.inverse_transform(sf.norm_ppf, gen_check, 80_000), "acceptance": 1.0}, 1.0),
    ("Box-Muller", {"x": rg.box_muller(gen_check, 80_000), "acceptance": 1.0}, 1.0),
    ("Marsaglia polar", rg.polar_normal(gen_check, 80_000), math.pi / 4.0),
    ("Kinderman-Monahan RoU", rg.ratio_of_uniforms_normal(gen_check, 80_000), math.sqrt(math.pi * math.e) / 4.0),
):
    arr = out["x"]
    ks_p = rt.ks_test(arr, sf.norm_cdf)["p_value"]
    assert abs(out["acceptance"] - theo_acc) < 0.015
    assert ks_p > 0.01
    normal_rows.append((label, out["acceptance"], theo_acc, float(arr.mean()), float(arr.var()), ks_p))

table(
    normal_rows,
    columns=["Normal generator", "Obs accept", "Theory accept", "Sample mean", "Sample var", "KS p-value"],
    fmt="%.4g",
)

# Pure variate-generation throughput: pre-allocated Generator + one warm-up call before timeit
gen_bench = R(42)
n_batch = 200_000
support_sizes = [8, 32, 128, 512, 2048, 8192]
alias_ms_per_m, inv_ms_per_m = [], []

for k_sup in support_sizes:
    weights = gen_bench.dirichlet(np.ones(k_sup))
    tbl = rg.alias_table(weights)
    # Warm up both functions once before timing
    _ = rg.alias_sample(tbl, gen_bench, 1024)
    _ = rg.discrete_inverse(weights, gen_bench, 1024)
    reps = 5
    t_alias = timeit.timeit(lambda t=tbl: rg.alias_sample(t, gen_bench, n_batch), number=reps)
    t_inv = timeit.timeit(lambda w=weights: rg.discrete_inverse(w, gen_bench, n_batch), number=reps)
    alias_ms_per_m.append((t_alias / reps) * (1_000_000 / n_batch) * 1000.0)
    inv_ms_per_m.append((t_inv / reps) * (1_000_000 / n_batch) * 1000.0)

# Warm up and time continuous generators on pre-allocated gen_bench
_ = rg.inverse_transform(np.expm1, gen_bench, 1024)
_ = rg.exponential(2.0, gen_bench, 1024)
_ = rg.box_muller(gen_bench, 1024)
_ = rg.gamma(2.5, gen_bench.standard_normal, gen_bench, 1024)

t_exp = timeit.timeit(lambda: rg.exponential(2.0, gen_bench, n_batch), number=5) * 1000.0
t_bm = timeit.timeit(lambda: rg.box_muller(gen_bench, n_batch), number=5) * 1000.0
t_mt = timeit.timeit(lambda: rg.gamma(2.5, gen_bench.standard_normal, gen_bench, n_batch), number=5) * 1000.0
assert alias_ms_per_m[-1] < inv_ms_per_m[-1]
print(
    f"Continuous throughput per 10^6 draws (warmed-up, pre-allocated RNG): "
    f"Exp inversion {t_exp:.1f} ms | Box-Muller {t_bm:.1f} ms | Marsaglia-Tsang Gamma(2.5) {t_mt:.1f} ms"
)

# %%
# Figure 1: Acceptance-rejection geometry for Beta(2.7, 6.3) and O(1) alias vs O(log K) inversion scaling
a_b, b_b = 2.7, 6.3
log_norm = math.lgamma(a_b + b_b) - math.lgamma(a_b) - math.lgamma(b_b)
beta_pdf = lambda v: np.where(
    (v > 0.0) & (v < 1.0),
    np.exp(log_norm + (a_b - 1.0) * np.log(np.clip(v, 1e-300, 1.0)) + (b_b - 1.0) * np.log1p(-np.clip(v, 0.0, 1.0 - 1e-16))),
    0.0,
)
x_mode = (a_b - 1.0) / (a_b + b_b - 2.0)
M_env = float(beta_pdf(x_mode)) * 1.001
gen_prop, gen_acc = R(12), R(13)
rej = rg.rejection(beta_pdf, gen_prop.random, lambda v: np.ones_like(v, dtype=float), M_env, gen_acc, 25_000)
assert abs(rej["acceptance"] - 1.0 / M_env) < 0.015
assert rt.ks_test(rej["x"], lambda v: sf.betainc(a_b, b_b, v))["p_value"] > 0.01

fig, (ax1, ax2) = figure(1, 2, width=6.8, height=3.1)

x_grid = np.linspace(0.0, 1.0, 400)
f_grid = beta_pdf(x_grid)
ax1.fill_between(x_grid, f_grid, M_env, color=COLORS["peach"], alpha=0.85, label=r"Rejected area $M g(x) - f(x)$")
ax1.hist(rej["x"], bins=45, density=True, color=COLORS["sky"], edgecolor="none", alpha=0.85, label="Accepted draws")
ax1.plot(x_grid, np.full_like(x_grid, M_env), "--", color=COLORS["crimson"], lw=1.3, label=rf"Envelope $M = {M_env:.2f}$")
ax1.plot(x_grid, f_grid, "-", color=COLORS["indigo"], lw=1.8, label=r"Target $\mathrm{Beta}(2.7, 6.3)$")
ax1.set_xlim(0.0, 1.0)
ax1.set_ylim(0.0, M_env * 1.24)
ax1.set_xlabel(r"Variate $x$ $[-]$")
ax1.set_ylabel(r"Probability density $f(x)$ $[-]$")
ax1.legend(loc="upper right", fontsize=7.6)
panel_label(ax1, "(a)")

ax2.semilogx(support_sizes, inv_ms_per_m, "o-", color=COLORS["crimson"], label=r"Binary-search inversion $\mathcal{O}(\log K)$")
ax2.semilogx(support_sizes, alias_ms_per_m, "s-", color=COLORS["cobalt"], label=r"Walker-Vose alias $\mathcal{O}(1)$")
ax2.set_xlabel(r"Discrete support size $K$ $[\text{outcomes}]$")
ax2.set_ylabel(r"Time per $10^6$ draws $[\text{ms}]$")
ax2.set_ylim(0.0, max(inv_ms_per_m) * 1.28)
ax2.legend(loc="upper left", bbox_to_anchor=(0.01, 0.87), fontsize=7.6)
panel_label(ax2, "(b)")

show_figure(fig, "ch01_rejection_and_alias_scaling")

# %%
# Figure 2: Log-space Beta(alpha, alpha) stability across 4 orders of magnitude & Gaussian copula dependence
gen_cop = R(77)
rho_z = 0.75
corr_mat = np.array([[1.0, rho_z], [rho_z, 1.0]])
# X1: service duration ~ Exp(mean = 4.0 min); X2: repair cost ~ Lognormal(mu = 0, sigma = 1.35) in kUSD
cop_xy = rg.gaussian_copula(
    corr_mat,
    [lambda u: -4.0 * np.log1p(-u), lambda u: np.exp(1.35 * sf.norm_ppf(u))],
    gen_cop.standard_normal,
    25_000,
)
rho_spearman_emp = float(stats.spearmanr(cop_xy[:, 0], cop_xy[:, 1]).statistic)
rho_spearman_theo = float((6.0 / math.pi) * math.asin(rho_z / 2.0))
rho_pearson_emp = float(np.corrcoef(cop_xy.T)[0, 1])
assert abs(rho_spearman_emp - rho_spearman_theo) < 0.02
assert rho_pearson_emp < rho_spearman_emp - 0.12  # nonlinear marginals attenuate linear correlation

fig, (ax1, ax2) = figure(1, 2, width=6.8, height=3.1)

shapes_demo = [2.0, 0.5, 0.05, 0.001]
cols_demo = palette(4)
x_cdf = np.linspace(1e-4, 1.0 - 1e-4, 300)
gen_bplot = R(303)
for shp, col in zip(shapes_demo, cols_demo):
    b_draws = np.sort(rg.beta(shp, shp, gen_bplot.standard_normal, gen_bplot, 12_000))
    ax1.plot(x_cdf, sf.betainc(shp, shp, x_cdf), "--", color=col, lw=1.1)
    ax1.plot(b_draws[::40], np.linspace(0.0, 1.0, len(b_draws))[::40], "-", color=col, lw=1.5, label=rf"$\alpha = {shp:g}$")

ax1.set_xlim(0.0, 1.0)
ax1.set_ylim(0.0, 1.02)
ax1.set_xlabel(r"Variate $x$ $[-]$")
ax1.set_ylabel(r"Cumulative probability $F(x)$ $[-]$")
ax1.legend(loc="lower right", fontsize=7.8)
panel_label(ax1, "(a)")

ax2.scatter(cop_xy[:2000, 0], cop_xy[:2000, 1], s=3.5, alpha=0.45, color=COLORS["cobalt"], rasterized=True)
ax2.set_xscale("log")
ax2.set_yscale("log")
ax2.set_xlim(2e-2, 40.0)
ax2.set_ylim(2e-2, 80.0)
ax2.set_xlabel(r"Service time $X_1$ $[\text{min}]$")
ax2.set_ylabel(r"Repair cost $X_2$ $[\text{kUSD}]$")
ax2.text(
    0.05,
    0.16,
    rf"$\rho_S = {rho_spearman_emp:.3f}$ (theory ${rho_spearman_theo:.3f}$)" + "\n" + rf"Pearson $r = {rho_pearson_emp:.3f}$",
    transform=ax2.transAxes,
    fontsize=8.0,
)
panel_label(ax2, "(b)")

show_figure(fig, "ch01_beta_underflow_and_copula")

# %% [markdown]
# ### How to Read the Figures
#
# - **Figure `ch01_rejection_and_alias_scaling` (Tier 1 exact density & complexity verification)**: Panel `(a)` overlays the histogram of $25{,}000$ accepted draws from `rg.rejection` onto the analytical $\operatorname{Beta}(2.7, 6.3)$ density (indigo curve); the ratio of the area under $f(x)$ to the uniform rectangle of height $M = 2.67$ equals the acceptance fraction $1 / M \approx 0.374$. Panel `(b)` compares pure warmed-up sampling time per $10^6$ draws using a single pre-allocated `Generator`: `rg.discrete_inverse` grows linearly with $\log K$, whereas `rg.alias_sample` stays flat across three decades of support size $K$.
# - **Figure `ch01_beta_underflow_and_copula` (Tier 1 numerical stability & copula verification)**: Panel `(a)` overlays empirical CDFs from `rg.beta(alpha, alpha, ...)` (solid curves) onto exact incomplete-beta curves `sf.betainc` (dashed) down to $\alpha = 0.001$, where mass concentrates almost entirely near $\{0, 1\}$ with zero `NaN` underflows. Panel `(b)` displays $2{,}000$ bivariate draws from a Gaussian copula with exponential and lognormal marginals ( $\rho_Z = 0.75$ ), confirming exact preservation of Spearman rank correlation $\rho_S = \frac{6}{\pi}\arcsin(\rho_Z / 2) = 0.734$ alongside lower linear Pearson correlation.

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
#
# - Quantile inversion $X = F^{-1}(U)$ is monotone in $U$ (essential for common random numbers and antithetic variates), while discrete binary-search inversion costs $\mathcal{O}(\log K)$ per draw compared with $\mathcal{O}(1)$ for Walker–Vose alias tables.
# - Acceptance–rejection yields exact draws from $f$ whenever $f(x) \le M g(x)$, requiring $M$ proposals on average; tight proposal envelopes keep $M$ close to $1$.
# - Marsaglia–Tsang cubic-squeeze sampling generates Gamma variates across all $\alpha > 0$, while evaluating $\ln Y - \ln X$ in log-space prevents `0.0 / 0.0 = NaN` float64 underflow in small-shape Beta laws.
# - Microbenchmarks of random variate generators must pre-allocate the underlying `Generator` outside the timing loop and execute a warm-up call before measuring throughput.
#
# ### Self-Check Questions
#
# 1. **When would you prefer `discrete_inverse` over `alias_sample` despite its $\mathcal{O}(\log K)$ cost?**
#    *Answer:* First, when the probability vector changes at every simulation step (such as state-dependent Gillespie reaction propensities), because building an $\mathcal{O}(K)$ alias table for a single draw is slower than one pass. Second, when common random numbers or antithetic variates require a monotone coupling from $U$ to ordered discrete states.
# 2. **Why does naive `X / (X + Y)` fail for `Beta(0.001, 0.001)` in IEEE-754 binary64 arithmetic?**
#    *Answer:* The power boost $(1 - U)^{1/0.001} = (1 - U)^{1000}$ falls below the smallest positive float64 subnormal $2^{-1074} \approx 5 \times 10^{-324}$ whenever $1 - U < 0.475$, flushing both $X$ and $Y$ to `0.0` simultaneously in roughly $23\%$ of draws and yielding `0.0 / 0.0 = NaN`.
# 3. **Why does a Gaussian copula with parameter $\rho_Z = 0.75$ yield Pearson correlation noticeably below $0.75$ for heavy-tailed marginals?**
#    *Answer:* Monotone marginal transformations $X_j = F_j^{-1}(U_j)$ preserve rank order (hence Spearman's $\rho_S$ and Kendall's $\tau$ depend only on the copula), whereas Pearson linear correlation depends on marginal second moments and nonlinear tail stretching.

# %% [markdown]
# ## 6. Exercises
#
# 1. **Cauchy variates and failure of the law of large numbers**: Generate $10^5$ standard Cauchy variates both by quantile inversion $X = \tan(\pi(U - 1/2))$ and by the normal ratio $Z_1 / Z_2$; verify both against the exact Cauchy CDF $F(x) = \frac{1}{2} + \frac{1}{\pi}\arctan(x)$ using `rt.ks_test`, and compute running sample means up to $n = 10^6$ to demonstrate non-convergence.
# 2. **Optimal exponential envelope for the half-normal law**: Sample the half-normal density $f(x) = \sqrt{2/\pi} \exp(-x^2 / 2)$ on $x > 0$ by acceptance–rejection from $g_{\lambda}(x) = \lambda \exp(-\lambda x)$. Derive the rate $\lambda^{\ast}$ that minimizes $M(\lambda) = \sup_{x > 0} f(x) / g_{\lambda}(x)$, verify the empirical acceptance rate against $1 / M(\lambda)$ across $\lambda \in [0.4, 2.4]$, and test the accepted sample with `rt.ks_test`.
# 3. **Implement and benchmark Box–Muller vs Marsaglia polar from scratch**: Write pure-NumPy implementations of both normal generators, warm each up once with a pre-allocated `Generator` outside `timeit`, measure generation time for $10^6$ variates, and verify both with `rt.ks_test` against `sf.norm_cdf`.
#
# Companion solutions: [Worked Solutions · 01](../solutions/01_solutions.ipynb)
