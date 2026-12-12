# %% [markdown]
# # Solutions · 08 — Branching Processes
#
# Worked solutions for [Chapter 08](../notebooks/08_branching_processes.ipynb). Attempt each exercise independently before reviewing the derivations and verification code below.
# %%
from scipy import optimize

from engstoch import walks as wk

# %% [markdown]
# ## Exercise 1
#
# **Problem Restatement:** For a negative-binomial offspring law with mean $R_0 = 2.5$, dispersion $k > 0$, variance $R_0 + R_0^2 / k$, and PGF $G_k(s) = \bigl(1 + (R_0 / k)(1 - s)\bigr)^{-k}$, compute the extinction probability $q(k)$ and major-outbreak probability $1 - q(k)$ for $k \in \{0.1, 0.5, 1.0, 10.0, \infty\}$.
# %%
R0 = 2.5


def solve_nb_extinction(r0: float, k_disp: float) -> float:
    if math.isinf(k_disp):
        G_fn = lambda s: math.exp(r0 * (s - 1.0))
    else:
        G_fn = lambda s: (1.0 + (r0 / k_disp) * (1.0 - s)) ** (-k_disp)
    return float(optimize.brentq(lambda s: G_fn(s) - s, 0.0, 1.0 - 1e-12))


k_table = [0.1, 0.5, 1.0, 10.0, math.inf]
ex1_rows = []
for k_val in k_table:
    q_val = solve_nb_extinction(R0, k_val)
    var_val = R0 if math.isinf(k_val) else R0 + (R0**2) / k_val
    p0_val = math.exp(-R0) if math.isinf(k_val) else (1.0 + R0 / k_val) ** (-k_val)
    ex1_rows.append([k_val, var_val, p0_val, q_val, 1.0 - q_val])

table(ex1_rows, ["Dispersion k", "Variance", "p_0 = P(xi=0)", "P(extinct) q", "P(outbreak) 1-q"], fmt="%.4f")

q_pois_lib = wk.extinction_probability(wk.pgf_poisson(R0))["q"]
assert abs(ex1_rows[-1][3] - q_pois_lib) < 1e-12
assert abs(ex1_rows[2][3] - 1.0 / R0) < 1e-12  # k = 1 is Geometric(1 / (1 + R0)), so q = 1 / R0 = 0.40
assert ex1_rows[0][3] > 0.85 and ex1_rows[-1][3] < 0.12

# %% [markdown]
# **Interpretation:** At $k = 1$, the negative-binomial law reduces to the geometric distribution with $q = 1 / R_0 = 0.40$. Under strong superspreading ( $k = 0.1$, variance $65.0$ ), $72.5\%$ of infected individuals transmit to *zero* secondary cases ( $p_0 = 0.725$ ), causing $86.2\%$ of single introductions to self-extinguish despite $R_0 = 2.5$ — compared with just $10.7\%$ extinction in the homogeneous Poisson limit ( $k \to \infty$ ).
#
# ## Exercise 2
#
# **Problem Restatement:** Iterate the critical $\mathrm{Poisson}(1.0)$ PGF up to $n = 3000$, evaluate $1 - q_n = \mathbb{P}(Z_n > 0)$ at $n \in \{10, 30, 100, 300, 1000, 3000\}$, and verify Kolmogorov's asymptotic estimate $2 / (\sigma^2 n)$ and its logarithmic second-order correction.
# %%
off_c = wk.pgf_poisson(1.0)
qn_3000 = wk.extinction_by_generation(off_c, 3000)
n_checks = [10, 30, 100, 300, 1000, 3000]

ex2_rows = []
for n_c in n_checks:
    surv = 1.0 - float(qn_3000[n_c])
    kolm_1 = 2.0 / n_c
    # Second-order asymptotic for Poisson(1): 1 / (1 - q_n) = n / 2 + (1/3) ln(n) + const
    kolm_2 = 1.0 / (0.5 * n_c + (1.0 / 3.0) * math.log(n_c) + 0.30)
    ratio = surv / kolm_1
    ex2_rows.append([n_c, surv, kolm_1, kolm_2, ratio])

table(ex2_rows, ["Generation n", "P(Z_n > 0)", "Leading 2/n", "2nd-Order Fit", "Ratio n*P/2"], fmt="%.6f")

ratios = [r[4] for r in ex2_rows]
assert all(ratios[i] < ratios[i + 1] < 1.0 for i in range(len(ratios) - 1))
assert abs(ratios[-1] - 1.0) < 0.006

# %% [markdown]
# **Interpretation:** Defining $u_n = 1 / (1 - q_n)$, Taylor expansion of $1 - G(1 - 1 / u_n) = 1 - \exp(-1 / u_n)$ yields the recurrence $u_{n+1} = u_n + \frac{1}{2} + \frac{1}{12 u_n} + O(u_n^{-2})$. Summing over $n$ gives $u_n = \frac{1}{2} n + \frac{1}{6} \ln n + O(1)$, explaining why $\frac{1}{2} n (1 - q_n) = 1 - O(\ln n / n)$ approaches $1$ monotonically from below ( $0.995$ at $n = 3000$ ).
#
# ## Exercise 3
#
# **Problem Restatement:** Simulate the total progeny $T = \sum_{n=0}^{\infty} Z_n$ of a subcritical $\mathrm{Poisson}(0.8)$ branching process across $20{,}000$ independent trees, verify $\mathbb{E}[T] = 1 / (1 - m) = 5$, and compare the empirical PMF on $k = 1 \dots 15$ against the Borel distribution $\mathbb{P}(T = k) = e^{-m k} (m k)^{k - 1} / \Gamma(k + 1)$.
# %%
m_sub = 0.8
n_trees = 20_000
rng_borel = R(831)

# Fast vectorized simulation of 20,000 subcritical trees simultaneously
alive = np.ones(n_trees, dtype=np.int64)
progeny = alive.copy()
while np.any(alive > 0):
    active = alive > 0
    alive[active] = rng_borel.poisson(m_sub * alive[active])
    progeny += alive

k_vals = np.arange(1, 16)
log_borel = -m_sub * k_vals + (k_vals - 1.0) * np.log(m_sub * k_vals) - np.array([math.lgamma(int(k) + 1) for k in k_vals])
borel_pmf = np.exp(log_borel)
emp_borel = np.array([np.mean(progeny == k_i) for k_i in k_vals])

ex3_rows = [
    [int(k_vals[i]), emp_borel[i], borel_pmf[i], abs(emp_borel[i] - borel_pmf[i])]
    for i in range(10)
]
table(ex3_rows, ["Total Progeny k", "Simulated PMF", "Exact Borel PMF", "Abs Error"], fmt="%.5f")

exact_mean_T = wk.total_progeny_mean(wk.pgf_poisson(m_sub))
# Theoretical variance of Borel(m) total progeny: m / (1 - m)^3 = 0.8 / 0.008 = 100
exact_sd_T = math.sqrt(m_sub / ((1.0 - m_sub) ** 3))
print(f"Sample mean T = {progeny.mean():.4f} (exact {exact_mean_T:.4f}); sample SD = {progeny.std():.3f} (exact {exact_sd_T:.3f})")

assert abs(float(progeny.mean()) - exact_mean_T) < 3.5 * exact_sd_T / math.sqrt(n_trees)
assert np.max(np.abs(emp_borel - borel_pmf)) < 0.01

fig, axes = figure(1, 2, width=6.8, height=3.0)

ax = axes[0]
k_dense = np.geomspace(0.05, 50.0, 120)
q_dense = np.array([solve_nb_extinction(R0, float(kv)) for kv in k_dense])
ax.semilogx(k_dense, q_dense, color=COLORS["cobalt"], lw=1.7, label=r"Extinction $q(k)$")
ax.semilogx(k_dense, 1.0 - q_dense, color=COLORS["crimson"], lw=1.7, label=r"Major outbreak $1 - q(k)$")
ax.axhline(q_pois_lib, color=COLORS["cobalt"], ls="--", lw=1.1, label=f"Poisson limit $q = {q_pois_lib:.3f}$")
ax.set_xlim(0.05, 50.0)
ax.set_ylim(0.0, 1.12)
ax.set_xlabel("Dispersion parameter $k$ (dimensionless)")
ax.set_ylabel("Probability (dimensionless)")
ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.50), fontsize=7.0, handlelength=1.4)
panel_label(ax, "(a)")

ax = axes[1]
k_tail = np.arange(1, 26)
borel_tail = np.exp(-m_sub * k_tail + (k_tail - 1.0) * np.log(m_sub * k_tail) - np.array([math.lgamma(int(k) + 1) for k in k_tail]))
emp_tail = np.array([np.mean(progeny == k_i) for k_i in k_tail])
ax.semilogy(k_tail, borel_tail, "-", color=COLORS["cobalt"], lw=1.7, label="Exact Borel PMF")
ax.semilogy(k_tail, np.maximum(emp_tail, 1e-5), "o", color=COLORS["carmine"], ms=4.5, mfc="white", mew=1.3, label="MC (20,000 trees)")
ax.set_xlim(0.5, 25.5)
ax.set_ylim(5e-4, 1.25)
ax.set_xlabel("Total progeny $k$ (individuals)")
ax.set_ylabel(r"Probability $\mathbb{P}(T = k)$")
ax.legend(loc="upper right", fontsize=7.8)
panel_label(ax, "(b)")

show_figure(fig, "sol08_superspreading_and_borel")

# %% [markdown]
# **Interpretation:** Because the sum of $Z_n$ independent $\mathrm{Poisson}(m)$ random variables is $\mathrm{Poisson}(m Z_n)$, vectorizing across all $20{,}000$ trees finishes in milliseconds. Although the mean total cluster size is modest ( $\mathbb{E}[T] = 5$ ), the variance $m / (1 - m)^3 = 100$ ( $\mathrm{SD} = 10$ ) reflects a heavy near-critical tail: clusters exceeding $40$ individuals occur roughly $1.5\%$ of the time even at $m = 0.8$.
