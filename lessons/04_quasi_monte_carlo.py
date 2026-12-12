# %% [markdown]
# # Chapter 04 — Quasi-Monte Carlo and Low-Discrepancy Integration
#
# Independent pseudo-random draws obey Poisson clumping: in a sample of $n$ points on $[0, 1)^d$, roughly $e^{-1} \approx 36.8\%$ of equal-volume cells of size $1 / n$ remain completely empty while others receive two or three points, limiting plain Monte Carlo integration to $\mathcal{O}(n^{-1/2})$ convergence. **Quasi-Monte Carlo (QMC)** replaces independent points with deterministic low-discrepancy point sets—Halton radical-inverse sequences, Sobol $(t, m, s)$ digital nets, and rank-1 Korobov lattices—that stratify every elementary box simultaneously. Applying independent Cranley–Patterson random shifts modulo $1$ restores unbiasedness and Student $t$ confidence intervals while preserving nearly $\mathcal{O}(n^{-1})$ accuracy on smooth integrands of low effective dimension.
#
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# - Compute star discrepancy via Warnock's closed-form $L_2^{\ast}$ identity and interpret the Koksma–Hlawka error bound $\lvert \hat{I}_n - I \rvert \le V_{\text{HK}}(f) D_n^{\ast}(P_n)$.
# - Construct van der Corput, Halton, and Gray-code Sobol point sets, verify $(0, m, 2)$ elementary dyadic net balance across all aspect ratios $2^{-k} \times 2^{-(m-k)}$, and break high-prime Halton linear correlations with digit-permutation scrambling (`scramble="permute"`).
# - Select optimal rank-1 Korobov lattice multipliers by minimizing worst-case Sobolev criteria $P_2$ and $P_4$ evaluated through Bernoulli polynomials (`qmc.search_korobov`).
# - Combine low-discrepancy point sets with Cranley–Patterson random shifts (`qmc.randomised_qmc`) to achieve nearly $\mathcal{O}(n^{-1})$ convergence alongside calibrated Student $t$ standard errors.
#
# | Symbol | Meaning | Domain / Units |
# | :--- | :--- | :--- |
# | $\phi_b(i)$ | Radical inverse of integer $i$ mirrored in base $b$ | $[0, 1)$ $[-]$ |
# | $D_n^{\ast}, D_{n, L_2}^{\ast}$ | Supremum and $L_2$ star discrepancy of an $n$ -point set | $(0, 1]$ $[-]$ |
# | $V_{\text{HK}}(f)$ | Hardy–Krause total variation of integrand $f$ on $[0, 1]^d$ | $\mathbb{R}_{\ge 0} \cup \{\infty\}$ $[f]$ |
# | $(t, m, s)$ | Digital net quality $t$, log-size $m$ ( $n = 2^m$ ), and dimension $s$ | $\mathbb{Z}_{\ge 0}^3$ $[-]$ |
# | $\mathbf{z}(a)$ | Korobov lattice generator $(1, a, a^2, \dots, a^{d-1}) \bmod n$ | $\{0, \dots, n - 1\}^d$ $[-]$ |
# | $P_{\alpha}(a)$ | Squared worst-case lattice error in smoothness $\alpha$ Korobov space | $\mathbb{R}_{>0}$ $[-]$ |
# | $\boldsymbol{\Delta}_r$ | Cranley–Patterson shift vector for randomized QMC replicate $r$ | $[0, 1)^d$ $[-]$ |

# %%
from matplotlib.patches import Rectangle
from scipy.stats import qmc as sqmc

from engstoch import montecarlo as mc
from engstoch import qmc

# %% [markdown]
# ## 2. Physical Principles and Probabilistic Formulation
#
# ### 2.1 Star Discrepancy, Warnock's Identity, and the Koksma–Hlawka Bound
#
# For an $n$ -point set $P_n = \{\mathbf{x}_0, \dots, \mathbf{x}_{n-1}\} \subset [0, 1)^d$, define the local discrepancy of an anchored box $[\mathbf{0}, \mathbf{u}) = \prod_{j=1}^d [0, u_j)$ as the gap between empirical fraction and Lebesgue volume:
#
# $$\Delta(\mathbf{u}; P_n) = \frac{1}{n}\sum_{i=0}^{n-1} \mathbf{1}\{\mathbf{x}_i \in [\mathbf{0}, \mathbf{u})\} - \prod_{j=1}^d u_j$$
#
# The supremum norm $D_n^{\ast}(P_n) = \sup_{\mathbf{u} \in [0, 1]^d} \lvert \Delta(\mathbf{u}; P_n) \rvert$ enters the deterministic **Koksma–Hlawka inequality**:
#
# $$\left\lvert \frac{1}{n}\sum_{i=0}^{n-1} f(\mathbf{x}_i) - \int_{[0, 1]^d} f(\mathbf{x}) \mathrm{d}\mathbf{x} \right\rvert \le V_{\text{HK}}(f) D_n^{\ast}(P_n)$$
#
# where $V_{\text{HK}}(f)$ is the variation of $f$ in the sense of Hardy and Krause. Because computing $D_n^{\ast}$ costs exponential work in $d$, numerical audits use the $L_2^{\ast}$ star discrepancy, which Warnock (1972) reduced to an exact $\mathcal{O}(n^2 d)$ closed form by integrating $\Delta(\mathbf{u}; P_n)^2$ analytically:
#
# $$\left(D_{n, L_2}^{\ast}(P_n)\right)^2 = 3^{-d} - \frac{2^{1-d}}{n}\sum_{i=0}^{n-1} \prod_{j=1}^d \left(1 - x_{i,j}^2\right) + \frac{1}{n^2}\sum_{i=0}^{n-1}\sum_{k=0}^{n-1} \prod_{j=1}^d \left(1 - \max(x_{i,j}, x_{k,j})\right)$$
#
# Low-discrepancy constructions achieve $D_n^{\ast}(P_n) = \mathcal{O}((\log n)^d / n)$, accelerating smooth integration from $\mathcal{O}(n^{-1/2})$ toward $\mathcal{O}(n^{-1 + \varepsilon})$.
#
# ### 2.2 Radical Inverses, Halton Scrambling, and Sobol $(t, m, s)$ Digital Nets
#
# - **Van der Corput and Halton sequences**: Writing integer $i = \sum_{l \ge 0} d_l(i) b^l$ in base $b \ge 2$, the radical inverse mirrors digits across the radix point: $\phi_b(i) = \sum_{l \ge 0} d_l(i) b^{-l - 1}$. Halton (1960) assigns the first $d$ primes $b_1 = 2, b_2 = 3, \dots, b_d = p_d$ across coordinates. When $p_j$ is large (for example $p_{15} = 47, p_{16} = 53$ ) and $n$ is moderate, consecutive indices share low-order digits that march in lockstep along parallel diagonal lines; applying an independent random permutation $\pi_j$ of $\{1, \dots, b_j - 1\}$ fixing $\pi_j(0) = 0$ (`scramble="permute"`) destroys these cross-coordinate correlations while preserving univariate net stratification.
# - **Sobol sequences and $(t, m, s)$ -nets**: An elementary dyadic box in $[0, 1)^s$ has the form $E = \prod_{j=1}^s [a_j 2^{-d_j}, (a_j + 1) 2^{-d_j})$ with integers $d_j \ge 0$ and $0 \le a_j < 2^{d_j}$. A point set of size $n = 2^m$ is a **$(t, m, s)$ -net in base $2$** ( $0 \le t \le m$ ) if *every* elementary dyadic box of volume $2^{t - m}$ ( $\sum_{j=1}^s d_j = m - t$ ) contains **exact count $2^t$ points**. In two dimensions, Sobol's sequence (`qmc.sobol(2**m, 2)`) achieves optimal quality $t = 0$: every dyadic box of area $2^{-m}$ — whether $1 \times 2^{-m}$, $2^{-m/2} \times 2^{-m/2}$, or $2^{-m} \times 1$ — contains *one and only one* point. Antonov and Saleev's Gray-code order updates $\mathbf{x}_i = \mathbf{x}_{i-1} \oplus \mathbf{v}_c$ in a single bitwise XOR using the index $c$ of the rightmost zero bit of $i - 1$ and Joe–Kuo direction numbers.
#
# ### 2.3 Rank-1 Korobov Lattices ( $P_2, P_4$ ) and Cranley–Patterson Randomized QMC
#
# A **rank-1 Korobov lattice** of $n$ points uses generating vector $\mathbf{z}(a) = (1, a, a^2, \dots, a^{d-1}) \bmod n$ with $\gcd(a, n) = 1$, placing $\mathbf{x}_i = (i \mathbf{z}(a) / n) \bmod 1$ for $i = 0, \dots, n - 1$. In a periodic Korobov reproducing-kernel Hilbert space of smoothness $\alpha \in \{2, 4\}$, the squared worst-case error reduces via Bernoulli polynomials $B_2(u) = u^2 - u + 1/6$ and $B_4(u) = u^4 - 2 u^3 + u^2 - 1/30$ to
#
# $$P_2(a) = \frac{1}{n}\sum_{i=0}^{n-1} \prod_{j=1}^d \left(1 + 2\pi^2 B_2(x_{i,j})\right) - 1, \qquad P_4(a) = \frac{1}{n}\sum_{i=0}^{n-1} \prod_{j=1}^d \left(1 - \frac{2\pi^4}{3} B_4(x_{i,j})\right) - 1$$
#
# Exhaustive search over coprime $a \in \{1, \dots, n - 1\}$ (`qmc.search_korobov`) eliminates degenerate multipliers such as $a = 2$. Finally, **Cranley–Patterson randomized QMC (RQMC)** draws $M$ i.i.d. uniform shifts $\boldsymbol{\Delta}_1, \dots, \boldsymbol{\Delta}_M \sim \mathcal{U}[0, 1)^d$ and forms $M$ unbiased replicate averages $\hat{I}^{(r)} = \frac{1}{n}\sum_{i=0}^{n-1} f((\mathbf{x}_i + \boldsymbol{\Delta}_r) \bmod 1)$, whose sample spread provides an honest Student $t_{M-1}$ confidence interval.

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# We build a two-dimensional Gray-code Sobol generator, Warnock's exact $L_2^{\ast}$ discrepancy, and an exhaustive $(0, m, 2)$ dyadic net verifier from scratch in pure NumPy, checking exact parity against `engstoch.qmc` and `scipy.stats.qmc`.

# %%
def sobol_2d_gray_scratch(n: int, bits: int = 30) -> np.ndarray:
    """Two-dimensional Sobol sequence in Gray-code order using direction polynomial x + 1."""
    v = np.zeros((2, bits), dtype=np.int64)
    v[0] = [1 << (bits - 1 - k) for k in range(bits)]
    # For d = 2 (degree s = 1, a = 0, m_1 = 1): recurrence v_k = v_{k-1} ^ (v_{k-1} >> 1)
    v_col = [1 << (bits - 1)]
    for k in range(1, bits):
        v_col.append(v_col[k - 1] ^ (v_col[k - 1] >> 1))
    v[1] = v_col

    pts = np.zeros((n, 2), dtype=np.int64)
    state = np.zeros(2, dtype=np.int64)
    for i in range(1, n):
        c = ((i - 1) ^ i).bit_length() - 1
        state = state ^ v[:, c]
        pts[i] = state
    return pts / float(1 << bits)


def warnock_l2_star_scratch(x: np.ndarray) -> float:
    """Warnock's exact O(n^2 d) closed-form L2-star discrepancy on [0, 1)^d."""
    pts = np.asarray(x, dtype=float)
    n, d = pts.shape
    term1 = 3.0 ** (-d)
    term2 = (2.0 ** (1 - d) / n) * float(np.sum(np.prod(1.0 - pts**2, axis=1)))
    pair_max = np.maximum(pts[:, None, :], pts[None, :, :])
    term3 = float(np.sum(np.prod(1.0 - pair_max, axis=2))) / (n * n)
    return math.sqrt(max(term1 - term2 + term3, 0.0))


def verify_0_m_2_dyadic_net(pts: np.ndarray, m: int) -> bool:
    """Return True iff every (2^{-k} x 2^{-(m-k)}) dyadic box for k = 0..m holds 1 point."""
    for k in range(m + 1):
        nx, ny = 1 << k, 1 << (m - k)
        ix = np.minimum((pts[:, 0] * nx).astype(int), nx - 1)
        iy = np.minimum((pts[:, 1] * ny).astype(int), ny - 1)
        counts = np.bincount(ix * ny + iy, minlength=nx * ny)
        if not np.all(counts == 1):
            return False
    return True


sob_sc = sobol_2d_gray_scratch(256)
sob_lb = qmc.sobol(256, 2)
assert np.array_equal(sob_sc, sob_lb)
assert np.array_equal(qmc.sobol(512, 6), sqmc.Sobol(6, scramble=False).random(512))
assert np.allclose(qmc.halton(300, 4), sqmc.Halton(4, scramble=False).random(300), atol=1e-14)
assert abs(warnock_l2_star_scratch(sob_sc) - qmc.l2_star_discrepancy(sob_lb)) < 1e-15
assert verify_0_m_2_dyadic_net(sob_lb, m=8)

# %% [markdown]
# ### Numerical Watch-Outs: Non-Power-of-Two Sobol Truncation, Unscrambled High-Base Halton, and Unsearched Lattices
#
# Three practical pitfalls routinely degrade QMC performance if left unchecked:
#
# 1. **Breaking $(t, m, s)$ dyadic balance by non $2^m$ truncation**: Truncating Sobol at $n = 250$ instead of $n = 2^8 = 256$ leaves $6$ elementary boxes empty in every dyadic partition, inflating $L_2^{\ast}$ discrepancy (a decimal budget such as $n = 200$ can sit at *worse* discrepancy than $n = 128$ ).
# 2. **High-dimension Halton striping**: Coordinates $15$ and $16$ of `qmc.halton(500, 16)` use prime bases $47$ and $53$, arranging the first $500$ points along parallel diagonal stripes ( $L_2^{\ast} = 0.0369$ ), whereas `scramble="permute"` restores uniform two-dimensional filling ( $L_2^{\ast} = 0.0056$ ).
# 3. **Unsearched Korobov generators**: Choosing $a = 2$ for `qmc.korobov(1021, 4, a=2)` confines points to sparse hyperplanes ( $1, 2, 4, 8 \ll 1021$ for small indices $i$ ), yielding $L_2^{\ast}$ an order of magnitude worse than multipliers selected by `qmc.search_korobov` under $P_2$ or $P_4$.

# %%
# Watch-out 1: power-of-two Sobol net balance vs non-power-of-two truncation (n = 200)
d_sob_128 = qmc.l2_star_discrepancy(qmc.sobol(128, 2))
d_sob_200 = qmc.l2_star_discrepancy(qmc.sobol(200, 2))
d_sob_256 = qmc.l2_star_discrepancy(qmc.sobol(256, 2))
assert d_sob_256 < d_sob_128 and d_sob_256 < 0.60 * d_sob_200
assert not verify_0_m_2_dyadic_net(qmc.sobol(200, 2), m=8)

# Watch-out 2: high-base Halton linear correlation vs digit-permutation scrambling
hal_raw = qmc.halton(500, 16)
hal_scr = qmc.halton(500, 16, rng=R(3), scramble="permute")
d_hal_raw_15_16 = qmc.l2_star_discrepancy(hal_raw[:, 14:16])
d_hal_scr_15_16 = qmc.l2_star_discrepancy(hal_scr[:, 14:16])
assert d_hal_scr_15_16 < 0.25 * d_hal_raw_15_16

# Watch-out 3: Korobov lattice search under P_2 (alpha = 2) and P_4 (alpha = 4) vs naive a = 2
n_lat, d_lat = 1021, 4
best_p2 = qmc.search_korobov(n_lat, d_lat, alpha=2)
best_p4 = qmc.search_korobov(n_lat, d_lat, alpha=4)
l2_a2 = qmc.l2_star_discrepancy(qmc.korobov(n_lat, d_lat, 2))
l2_p2 = qmc.l2_star_discrepancy(qmc.korobov(n_lat, d_lat, best_p2["a"]))
l2_p4 = qmc.l2_star_discrepancy(qmc.korobov(n_lat, d_lat, best_p4["a"]))
assert l2_p2 < 0.20 * l2_a2 and l2_p4 < 0.20 * l2_a2

table(
    [
        ("Sobol 2-D (n = 128 = 2^7)", d_sob_128),
        ("Sobol 2-D truncated (n = 200)", d_sob_200),
        ("Sobol 2-D (n = 256 = 2^8)", d_sob_256),
        ("Halton (bases 47, 53) unscrambled", d_hal_raw_15_16),
        ("Halton (bases 47, 53) permute-scrambled", d_hal_scr_15_16),
        ("Korobov (n=1021, d=4) poor a = 2", l2_a2),
        (f"Korobov P_2 optimal a = {best_p2['a']}", l2_p2),
        (f"Korobov P_4 optimal a = {best_p4['a']}", l2_p4),
    ],
    columns=["Point set configuration", "L2-star discrepancy"],
    fmt="%.5g",
)

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# We now construct two multi-panel diagnostics using `engstoch.qmc`:
#
# 1. A $2 \times 2$ spatial audit comparing $n = 256$ pseudo-random points against `qmc.sobol(256, 2)` on the $16 \times 16$ ( $2^{-4} \times 2^{-4}$ ) elementary dyadic net grid (shading every empty box), paired with unscrambled versus digit-permuted Halton projections in bases $(47, 53)$.
# 2. A $1 \times 2$ integration and lattice-design benchmark evaluating the 5-D Genz product-peak test integral $\int_{[0, 1]^5} \prod_{j=1}^5 (c_j^{-2} + (x_j - w_j)^2)^{-1} \mathrm{d}\mathbf{x}$ (`qmc.genz_product_peak`) across $n = 2^6 \dots 2^{15}$ with Cranley–Patterson Student $t$ intervals (`qmc.randomised_qmc`), alongside the complete coprime scan of Korobov $P_2(a)$ and $P_4(a)$ criteria for $n = 257, d = 4$.

# %%
# Figure 1 (2 x 2, ncols = 2): Elementary (0, 8, 2) dyadic net boxes & high-dimension Halton scrambling
pts_rng = R(1).random((256, 2))
pts_sob = qmc.sobol(256, 2)

g_boxes = 16
edges_16 = np.linspace(0.0, 1.0, g_boxes + 1)
ix_r = np.minimum((pts_rng[:, 0] * g_boxes).astype(int), g_boxes - 1)
iy_r = np.minimum((pts_rng[:, 1] * g_boxes).astype(int), g_boxes - 1)
counts_rng_16 = np.bincount(ix_r * g_boxes + iy_r, minlength=g_boxes * g_boxes).reshape(g_boxes, g_boxes)
empty_rng_boxes = int(np.sum(counts_rng_16 == 0))
assert empty_rng_boxes > 70

fig, axes = figure(2, 2, width=6.8, height=6.1)
(ax_a, ax_b), (ax_c, ax_d) = axes

# Panel (a): Pseudo-random 256 points with shaded empty 16x16 dyadic boxes
for i_b in range(g_boxes):
    for j_b in range(g_boxes):
        if counts_rng_16[i_b, j_b] == 0:
            ax_a.add_patch(Rectangle((i_b / g_boxes, j_b / g_boxes), 1.0 / g_boxes, 1.0 / g_boxes, facecolor=COLORS["peach"], edgecolor="none", zorder=0))
for e_line in edges_16[1:-1]:
    ax_a.axvline(e_line, color="#cccccc", lw=0.45, zorder=1)
    ax_a.axhline(e_line, color="#cccccc", lw=0.45, zorder=1)
ax_a.scatter(pts_rng[:, 0], pts_rng[:, 1], s=7, color=COLORS["crimson"], zorder=2)
ax_a.set_title(rf"Pseudo-random ($n=256$, {empty_rng_boxes} empty boxes)", fontsize=9.2)

# Panel (b): Sobol (0, 8, 2)-net with 0 empty boxes in 16x16 (and 32x8, 8x32, ...)
for e_line in edges_16[1:-1]:
    ax_b.axvline(e_line, color="#cccccc", lw=0.45, zorder=1)
    ax_b.axhline(e_line, color="#cccccc", lw=0.45, zorder=1)
# Highlight one 2^{-5} x 2^{-3} (1/32 x 1/8) and one 2^{-3} x 2^{-5} (1/8 x 1/32) elementary dyadic box
ax_b.add_patch(Rectangle((0.25, 0.50), 1.0 / 32.0, 1.0 / 8.0, facecolor=COLORS["ice"], edgecolor=COLORS["indigo"], lw=1.1, zorder=1))
ax_b.add_patch(Rectangle((0.50, 0.125), 1.0 / 8.0, 1.0 / 32.0, facecolor=COLORS["peach"], edgecolor=COLORS["crimson"], lw=1.1, zorder=1))
ax_b.scatter(pts_sob[:, 0], pts_sob[:, 1], s=7, color=COLORS["cobalt"], zorder=2)
ax_b.set_title(r"Sobol $(0, 8, 2)$ -net (0 empty boxes)", fontsize=9.2)

# Panel (c): Unscrambled Halton dimensions 15 & 16 (bases 47 & 53)
ax_c.scatter(hal_raw[:, 14], hal_raw[:, 15], s=7, color=COLORS["crimson"], alpha=0.8)
ax_c.set_title(rf"Halton bases 47, 53 ($L_2^{{\ast}} = {d_hal_raw_15_16:.4f}$)", fontsize=9.2)

# Panel (d): Digit-permuted Halton dimensions 15 & 16
ax_d.scatter(hal_scr[:, 14], hal_scr[:, 15], s=7, color=COLORS["cobalt"], alpha=0.8)
ax_d.set_title(rf"Permuted Halton ($L_2^{{\ast}} = {d_hal_scr_15_16:.4f}$)", fontsize=9.2)

for ax, lbl, x_lbl, y_lbl in (
    (ax_a, "(a)", r"Coordinate $x_1$ $[-]$", r"Coordinate $x_2$ $[-]$"),
    (ax_b, "(b)", r"Coordinate $x_1$ $[-]$", r"Coordinate $x_2$ $[-]$"),
    (ax_c, "(c)", r"Coordinate $x_{15}$ (base 47) $[-]$", r"Coordinate $x_{16}$ (base 53) $[-]$"),
    (ax_d, "(d)", r"Coordinate $x_{15}$ (base 47) $[-]$", r"Coordinate $x_{16}$ (base 53) $[-]$"),
):
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect("equal")
    ax.set_xlabel(x_lbl)
    ax.set_ylabel(y_lbl)
    panel_label(
        ax,
        lbl,
        x=0.03,
        y=0.96,
        bbox={"facecolor": "white", "alpha": 0.82, "edgecolor": "none", "pad": 1.2},
    )

show_figure(fig, "ch04_point_sets_and_dyadic_nets")

# %%
# Equal-budget RQMC table + Figure 2: 5-D Genz product-peak convergence & Korobov P_2 / P_4 scan
d_genz = 5
exact_genz = qmc.genz_product_peak_integral(d_genz)
rqmc_rows = []
for m_pow in (8, 10, 12):
    n_pts = 1 << m_pow
    n_sh = 16
    rq = qmc.randomised_qmc(qmc.genz_product_peak, qmc.sobol(n_pts, d_genz), n_shifts=n_sh, rng=R(m_pow))
    mc_same = mc.mean_ci(qmc.genz_product_peak(R(100 + m_pow).random((rq["n_evaluations"], d_genz))), method="t")
    vrf_rq = (mc_same["std_error"] / rq["std_error"]) ** 2
    assert rq["ci"][0] <= exact_genz <= rq["ci"][1]
    rqmc_rows.append((rq["n_evaluations"], abs(rq["estimate"] - exact_genz), rq["std_error"], mc_same["std_error"], vrf_rq))

assert rqmc_rows[-1][4] > 500.0
table(
    rqmc_rows,
    columns=["Total evaluations (16 * 2^m)", "|RQMC error|", "RQMC SE (16 shifts)", "Equal-budget MC SE", "Equal-budget VRF"],
    fmt="%.4g",
)

ms_conv = np.arange(6, 15)
ns_qmc = 2.0**ms_conv
err_mc_5d, err_rqmc_5d, err_kor_5d = [], [], []
for m_val in ms_conv:
    n_m = int(1 << m_val)
    err_mc_5d.append(
        float(np.mean([abs(float(np.mean(qmc.genz_product_peak(R(100 * m_val + k).random((n_m, d_genz))))) - exact_genz) for k in range(12)]))
    )
    sob_m = qmc.sobol(n_m, d_genz)
    rq_m = qmc.randomised_qmc(qmc.genz_product_peak, sob_m, n_shifts=12, rng=R(500 + int(m_val)))
    err_rqmc_5d.append(float(np.mean(np.abs(rq_m["replicates"] - exact_genz))))

    a_opt_m = qmc.search_korobov(n_m, d_genz, alpha=2)["a"]
    kor_m = qmc.korobov(n_m, d_genz, a_opt_m)
    rq_kor = qmc.randomised_qmc(qmc.genz_product_peak, kor_m, n_shifts=12, rng=R(700 + int(m_val)))
    err_kor_5d.append(float(np.mean(np.abs(rq_kor["replicates"] - exact_genz))))

slope_mc = float(np.polyfit(np.log(ns_qmc), np.log(err_mc_5d), 1)[0])
slope_sob = float(np.polyfit(np.log(ns_qmc), np.log(err_rqmc_5d), 1)[0])
assert -0.65 < slope_mc < -0.35
assert slope_sob < -0.85

# Scan P_2(a) and P_4(a) across all coprime a in 1..256 for prime n = 257, d = 4
n_prime = 257
a_vals = np.arange(1, n_prime)
p2_vals, p4_vals = np.empty(len(a_vals)), np.empty(len(a_vals))
for idx, a_cand in enumerate(a_vals):
    xk = qmc.korobov(n_prime, 4, int(a_cand))
    b2 = xk * xk - xk + 1.0 / 6.0
    b4 = xk**4 - 2.0 * xk**3 + xk * xk - 1.0 / 30.0
    p2_vals[idx] = float(np.mean(np.prod(1.0 + 2.0 * (math.pi**2) * b2, axis=1)) - 1.0)
    p4_vals[idx] = float(np.mean(np.prod(1.0 - (2.0 * (math.pi**4) / 3.0) * b4, axis=1)) - 1.0)

k2_best = qmc.search_korobov(n_prime, 4, alpha=2)
k4_best = qmc.search_korobov(n_prime, 4, alpha=4)
assert int(a_vals[np.argmin(p2_vals)]) == k2_best["a"]
assert int(a_vals[np.argmin(p4_vals)]) == k4_best["a"]

fig, (ax1, ax2) = figure(1, 2, width=6.8, height=3.2)

ax1.loglog(ns_qmc, err_mc_5d, "o-", color=COLORS["crimson"], label="Plain Monte Carlo")
ax1.loglog(ns_qmc, err_kor_5d, "s--", color=COLORS["cerulean"], label=r"Shifted Korobov ($P_2$)")
ax1.loglog(ns_qmc, err_rqmc_5d, "^-", color=COLORS["cobalt"], label="Shifted Sobol (RQMC)")
slope_triangle(ax1, x0=5.0e2, y0=2.5e-1, slope=-0.5, width_decades=0.75, label=r"$n^{-1/2}$", above=True)
slope_triangle(ax1, x0=1.2e3, y0=8.0e-3, slope=-1.0, width_decades=0.75, label=r"$n^{-1}$", above=False)
ax1.set_ylim(1.5e-5, 85.0)
ax1.set_xlabel(r"Points per replicate $n$ $[\text{evaluations}]$")
ax1.set_ylabel(r"Mean absolute error $[-]$")
ax1.legend(loc="lower left", fontsize=7.3)
panel_label(ax1, "(a)")

ax2.semilogy(a_vals, p2_vals, "-", color=COLORS["cobalt"], lw=1.0, alpha=0.85, label=r"$P_2(a)$ ($\alpha = 2$)")
ax2.semilogy(a_vals, p4_vals, "-", color=COLORS["cerulean"], lw=1.0, alpha=0.85, label=r"$P_4(a)$ ($\alpha = 4$)")
ax2.plot(2, p2_vals[1], "x", color=COLORS["crimson"], ms=6.5, mew=1.8, label="Poor generator $a = 2$")
ax2.plot(k2_best["a"], k2_best["criterion"], "o", color=COLORS["indigo"], ms=5.5, label=rf"$P_2$ optimum $a = {k2_best['a']}$")
ax2.plot(k4_best["a"], k4_best["criterion"], "s", color=COLORS["carmine"], ms=5.0, label=rf"$P_4$ optimum $a = {k4_best['a']}$")
ax2.set_xlim(0, n_prime)
ax2.set_ylim(2.0e-3, 180.0)
ax2.set_xlabel(r"Korobov multiplier $a$ $[-]$ ($n = 257, d = 4$)")
ax2.set_ylabel(r"Worst-case criterion $P_{\alpha}(a)$ $[-]$")
ax2.legend(loc="upper center", bbox_to_anchor=(0.54, 0.99), fontsize=6.9)
panel_label(ax2, "(b)")

show_figure(fig, "ch04_rqmc_convergence_and_korobov")

# %% [markdown]
# ### How to Read the Figures
#
# - **Figure `ch04_point_sets_and_dyadic_nets` (Tier 1 digital-net & scrambling geometry)**: Panel `(a)` overlays $256$ pseudo-random points onto the $16 \times 16$ elementary dyadic grid, shading all $95$ empty cells ( $\approx 256 e^{-1}$ ) in pale peach. Panel `(b)` plots `qmc.sobol(256, 2)` on the same grid (zero empty cells) and highlights a $2^{-5} \times 2^{-3}$ blue box and a $2^{-3} \times 2^{-5}$ peach box, each containing exact count $1$ point as guaranteed by the $(0, 8, 2)$ -net property. Panels `(c)` and `(d)` project $500$ sixteen-dimensional Halton points onto $(x_{15}, x_{16})$ (bases $47$ and $53$ ), showing how `scramble="permute"` eliminates diagonal striping and cuts $L_2^{\ast}$ by $85\%$.
# - **Figure `ch04_rqmc_convergence_and_korobov` (Tier 1 RQMC convergence & Korobov lattice criterion)**: Panel `(a)` tracks single-replicate mean absolute error on the 5-D Genz product-peak integral from $n = 64$ to $n = 16{,}384$: plain Monte Carlo follows the $n^{-1/2}$ slope triangle, whereas Cranley–Patterson shifted Sobol and $P_2$ -optimal Korobov lattices track the $n^{-1}$ slope triangle, reaching two orders of magnitude smaller error at $n = 2^{14}$. Panel `(b)` scans $P_2(a)$ and $P_4(a)$ across all multipliers $a \in \{1, \dots, 256\}$ for $n = 257, d = 4$, contrasting the severely correlated boundary spike at $a = 2$ (and $a = n - 2 = 255$ ) with the interior minima identified by `qmc.search_korobov`.

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
#
# - The Koksma–Hlawka inequality separates deterministic integration error into integrand roughness $V_{\text{HK}}(f)$ times point-set star discrepancy $D_n^{\ast}(P_n) = \mathcal{O}((\log n)^d / n)$, audited numerically via Warnock's $L_2^{\ast}$ formula.
# - Base $2$ Sobol $(t, m, s)$ -nets achieve exact dyadic box balance at power-of-two sample sizes $n = 2^m$; Halton sequences in high dimensions require digit-permutation scrambling (`scramble="permute"`), and rank-1 Korobov lattices require computer-searched multipliers (`search_korobov`).
# - Cranley–Patterson randomized shifts (`qmc.randomised_qmc`) restore unbiasedness and valid Student $t$ confidence intervals while delivering variance reductions of $10^2 \text{–} 10^4 \times$ on smooth integrands of low effective dimension.
#
# ### Self-Check Questions
#
# 1. **Why should Sobol sequences always be evaluated at power-of-two sample sizes $n = 2^m$ rather than round decimal sizes like $n = 1000$?**
#    *Answer:* The first $2^m$ Gray-code Sobol points form a complete $(t, m, s)$ digital net placing exact count $2^t$ points in every elementary dyadic box of volume $2^{t - m}$; stopping mid-block leaves partially filled dyadic strata and forfeits net cancellation.
# 2. **Why does deterministic QMC provide no direct standard error from a single point set, and how does Cranley–Patterson randomization solve this?**
#    *Answer:* Deterministic points are strongly negatively correlated by design, so $(s_n / \sqrt{n})$ grossly overestimates the true integration error ( $\mathcal{O}(n^{-1/2})$ vs $\mathcal{O}(n^{-1})$ ). Averaging over $M$ independent uniform modulo $1$ shifts produces $M$ genuinely i.i.d. unbiased replicate estimates whose sample standard error reflects the true $\mathcal{O}(n^{-1})$ QMC variance.
# 3. **Why can QMC outperform plain Monte Carlo even in nominal dimension $d = 50$ or $d = 200$?**
#    *Answer:* Many engineering and financial models exhibit low *effective dimension* in their ANOVA decomposition: the first few coordinates or low-order pairwise interactions carry over $95\%$ of total variance, where Sobol's earliest direction numbers achieve $t \approx 0$ net balance.

# %% [markdown]
# ## 6. Exercises
#
# 1. **Smooth European call vs discontinuous digital option under 1-D QMC**: Price a European call and a cash-or-nothing digital call ( $\mathbf{1}\{S_T > K\}$, exact discounted value $e^{-r T}\Phi(d_2)$ ) at $S_0 = K = 100, r = 0.05, \sigma = 0.20, T = 1.0$ by mapping shifted base $2$ QMC points through `sf.norm_ppf`, comparing mean absolute error against plain Monte Carlo for $n = 2^8, 2^{10}, 2^{12}, 2^{14}, 2^{16}$. Explain why the 1-D digital payoff retains nearly $\mathcal{O}(n^{-1})$ QMC convergence whereas multi-dimensional basket digitals lose it.
# 2. **Effective dimension in $d = 20$ via ANOVA variance decomposition**: For $f(\mathbf{x}) = \prod_{j=1}^{20} (1 + (x_j - 1/2) / j^2)$ on $[0, 1)^{20}$ (exact integral $1$ ), compare plain Monte Carlo against Cranley–Patterson RQMC (`qmc.randomised_qmc` on $10$ Sobol plus $10$ permute-scrambled Halton coordinates) for $n \in \{2^8, 2^{10}, 2^{12}, 2^{14}\}$, and compute the exact cumulative first-order variance shares carried by coordinates $1, 2, 5$.
# 3. **Implement exact rational radical-inverse arithmetic**: Write `radical_inverse_int(i, b)` using pure integer numerator and denominator accumulation (dividing once at the end) and verify exact machine-precision agreement with `qmc.halton(100, 5)`.
#
# Companion solutions: [Worked Solutions · 04](../solutions/04_solutions.ipynb)
