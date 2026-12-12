# %% [markdown]
# # Solutions · 00 — Randomness and Pseudo-Random Generators
#
# Worked solutions to the exercises in [Chapter 00](../notebooks/00_randomness_and_generators.ipynb). Attempt each problem independently before consulting the derivations and verification checks below.

# %%
from engstoch import rng as rg
from engstoch import rngtests as rt
from engstoch import special as sf

# %% [markdown]
# ## Exercise 1
#
# **Problem restatement.** Find all multipliers $a \in \{1, 2, \dots, 63\}$ for which $x_{k+1} = (a x_k + 1) \bmod 64$ achieves full period $T = 64$, and verify `rg.full_period_conditions(a, 1, 64)` against `rg.LCG(a, 1, 64).period()` for every $a$.

# %%
def eventual_cycle_period(a: int, c: int = 1, m: int = 64, seed: int = 1) -> int:
    """Advance m steps onto the attracting cycle, then measure exact cycle length <= m."""
    g = rg.LCG(a, c, m, seed=seed)
    g.integers(m)
    p = g.period(limit=m)
    assert p is not None
    return int(p)


periods = [eventual_cycle_period(a, 1, 64) for a in range(1, 64)]
full_empirical = [a for a in range(1, 64) if rg.LCG(a, 1, 64, seed=1).period(limit=64) == 64]
full_hull_dobell = [a for a in range(1, 64) if rg.full_period_conditions(a, 1, 64)]
expected_mod4 = [a for a in range(1, 64) if a % 4 == 1]

assert full_empirical == full_hull_dobell == expected_mod4
assert [a for a, p in zip(range(1, 64), periods) if p == 64] == full_empirical
assert len(full_empirical) == 16

# Tabulate representative residue classes modulo 4
sample_rows = [
    (a, a % 4, eventual_cycle_period(a, 1, 64), rg.full_period_conditions(a, 1, 64))
    for a in (1, 2, 3, 4, 5, 9, 13, 21, 33, 61, 63)
]
table(sample_rows, columns=["Multiplier a", "a mod 4", "Attracting cycle T", "Hull-Dobell True/False"])
print("All 16 full-period multipliers:", full_empirical)

# %% [markdown]
# **Interpretation.** Because $m = 64 = 2^6$ and $c = 1$ satisfy $\gcd(1, 64) = 1$, the only prime factor of $m$ is $q = 2$, and $4 \mid 64$. The Hull–Dobell theorem therefore reduces to $4 \mid (a - 1)$, or $a \equiv 1 \pmod 4$. Exactly $16$ multipliers in $\{1, \dots, 63\}$ reach $T = 64$, while $a \equiv 3 \pmod 4$ reaches $T = 32$, even $a \equiv 2 \pmod 4$ reaches shorter transient-plus-cycle lengths, and $a = 1$ confirms that full period alone does not imply statistical randomness.

# %% [markdown]
# ## Exercise 2
#
# **Problem restatement.** Generate $10^6$ non-overlapping triples $(u_1, u_2, u_3)$ from `LCG.park_miller(7)`, `LCG.randu(7)`, and NumPy's `PCG64`, and compute the fraction falling in the inter-plane slab $(9 u_1 - 6 u_2 + u_3) \bmod 1 \in (0.45, 0.55)$. Compare with the exact theoretical fraction for an ideal $\mathcal{U}[0, 1)^3$ sequence.

# %%
n_triples = 1_000_000
slab_rows = []
fractions_by_gen = {}

for name, u_raw in (
    ("Park-Miller", rg.LCG.park_miller(7).random(3 * n_triples)),
    ("RANDU", rg.LCG.randu(7).random(3 * n_triples)),
    ("NumPy PCG64", R(7).random(3 * n_triples)),
):
    tri = u_raw.reshape(-1, 3)
    s = 9.0 * tri[:, 0] - 6.0 * tri[:, 1] + tri[:, 2]
    frac_mod1 = np.mod(s, 1.0)
    in_slab = (frac_mod1 > 0.45) & (frac_mod1 < 0.55)
    count = int(np.sum(in_slab))
    frac = count / n_triples
    fractions_by_gen[name] = frac
    slab_rows.append((name, count, frac, 0.10, abs(frac - 0.10)))

assert fractions_by_gen["RANDU"] == 0.0
assert abs(fractions_by_gen["Park-Miller"] - 0.10) < 0.002
assert abs(fractions_by_gen["NumPy PCG64"] - 0.10) < 0.002

table(
    slab_rows,
    columns=["Generator", "Hits in (0.45, 0.55)", "Empirical fraction", "Ideal fraction", "Abs error"],
    fmt="%.5g",
)

# %% [markdown]
# **Interpretation.** Notice that if $(U_1, U_2, U_3) \sim \mathcal{U}[0, 1)^3$ are independent, then conditioning on $(U_1, U_2)$ shifts $U_3 \sim \mathcal{U}[0, 1)$ modulo $1$ by $(9 U_1 - 6 U_2) \bmod 1$. Because wrapping a $\mathcal{U}[0, 1)$ variable on the circle modulo $1$ preserves exact uniformity for every $(U_1, U_2)$, the fractional part $(9 U_1 - 6 U_2 + U_3) \bmod 1$ is *identically* $\mathcal{U}[0, 1)$, so any interval $(0.45, 0.55)$ of width $0.10$ has exact probability $0.10$. Both Park–Miller and `PCG64` match $0.1000$ within sampling noise ( $\sim 3 \times 10^{-4}$ ), whereas RANDU places zero of one million triples in the midpoint slab because $9 u_1 - 6 u_2 + u_3$ is always an exact integer.

# %% [markdown]
# ## Exercise 3
#
# **Problem restatement.** Implement Knuth's gap test on $[0, 0.1)$ from scratch (pooling gap lengths at $t = 10$, geometric expected counts, and `sf.chi2_sf`), verify exact parity against `rt.gap_test` on $10^5$ uniforms from `rg.PCG32(3, 9)`, and visualize both the modulo $64$ period spectrum and the gap-length distribution.

# %%
def gap_test_scratch(u: np.ndarray, a: float = 0.0, b: float = 0.1, t: int = 10) -> dict:
    """Knuth's gap test for visits to [a, b), pooled at gap length >= t."""
    hits = np.flatnonzero((u >= a) & (u < b))
    gaps = np.diff(hits) - 1
    p = b - a
    counts = np.bincount(np.minimum(gaps, t), minlength=t + 1).astype(float)
    probs = np.r_[p * (1.0 - p) ** np.arange(t), (1.0 - p) ** t]
    expected = probs * len(gaps)
    stat = float(np.sum((counts - expected) ** 2 / expected))
    return {
        "statistic": stat,
        "df": t,
        "p_value": float(sf.chi2_sf(stat, t)),
        "counts": counts,
        "expected": expected,
    }


u_pcg = rg.PCG32(3, 9).random(100_000)
mine = gap_test_scratch(u_pcg, a=0.0, b=0.1, t=10)
lib = rt.gap_test(u_pcg, a=0.0, b=0.1, t=10)

assert abs(mine["statistic"] - lib["statistic"]) < 1e-12
assert abs(mine["p_value"] - lib["p_value"]) < 1e-12
assert mine["p_value"] > 0.05

gap_labels = [str(r) for r in range(10)] + [">=10"]
gap_rows = [
    (lbl, int(obs), exp, (obs - exp) / math.sqrt(exp))
    for lbl, obs, exp in zip(gap_labels, mine["counts"], mine["expected"])
]
table(gap_rows, columns=["Gap length r", "Observed count", "Expected count", "Pearson residual"], fmt="%.4g")
print(f"Chi-square statistic = {mine['statistic']:.6f} (df = {mine['df']}), p-value = {mine['p_value']:.6f}")

fig, (ax1, ax2) = figure(1, 2, width=6.8, height=3.1)

mults = np.arange(1, 64)
is_hd = np.array([a % 4 == 1 for a in mults])
ax1.vlines(mults[~is_hd], 0, np.array(periods)[~is_hd], color=COLORS["cerulean"], lw=1.2, label=r"$a \neq 1\ (\mathrm{mod}\ 4)$")
ax1.vlines(mults[is_hd], 0, np.array(periods)[is_hd], color=COLORS["crimson"], lw=1.6, label=r"$a \equiv 1\ (\mathrm{mod}\ 4)$ ($T = 64$)")
ax1.plot(mults[is_hd], np.array(periods)[is_hd], "o", color=COLORS["crimson"], ms=4.0)
ax1.set_xlim(0, 65)
ax1.set_ylim(0, 88)
ax1.set_xlabel(r"Multiplier $a$ $[-]$")
ax1.set_ylabel(r"Cycle period $T$ $[\text{steps}]$")
ax1.legend(loc="upper right", fontsize=7.6)
panel_label(ax1, "(a)")

x_idx = np.arange(11)
ax2.bar(x_idx - 0.18, mine["counts"], width=0.36, color=COLORS["cobalt"], label="PCG32 observed")
ax2.bar(x_idx + 0.18, mine["expected"], width=0.36, color=COLORS["coral"], label="Geometric theory")
ax2.set_xticks(x_idx)
ax2.set_xticklabels([str(r) for r in range(10)] + [r"$\geq 10$"], fontsize=8)
ax2.set_xlabel(r"Pooled gap length $r$ $[\text{draws}]$")
ax2.set_ylabel(r"Gap count $[-]$")
ax2.legend(loc="upper center", bbox_to_anchor=(0.52, 0.98), fontsize=8.0)
panel_label(ax2, "(b)")

show_figure(fig, "sol00_period_and_gaps")

# %% [markdown]
# **Interpretation.** Under independence, visits to $[0, 0.1)$ form a Bernoulli stream with success probability $p = 0.10$, so inter-visit gap lengths follow the geometric probability mass function $P(G = r) = p(1 - p)^r$ for $r \ge 0$, with tail mass $P(G \ge 10) = 0.9^{10} \approx 0.3487$ pooled into the final cell. Pooling keeps every expected cell count above $500$, ensuring accuracy of the $\chi_{10}^2$ asymptotic distribution, and our scratch implementation matches `rt.gap_test` to machine precision.
