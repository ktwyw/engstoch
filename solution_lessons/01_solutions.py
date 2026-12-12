# %% [markdown]
# # Solutions · 01 — Generating Non-Uniform Random Variates
#
# Worked solutions to the exercises in [Chapter 01](../notebooks/01_generating_random_variates.ipynb). Attempt each derivation and implementation yourself before reviewing the verified solutions below.

# %%
import timeit

from engstoch import rng as rg
from engstoch import rngtests as rt
from engstoch import special as sf

# %% [markdown]
# ## Exercise 1
#
# **Problem restatement.** Generate $10^5$ standard Cauchy variates by quantile inversion $X = \tan(\pi(U - 1/2))$ and by the independent normal ratio $Z_1 / Z_2$; verify both against $F(x) = \frac{1}{2} + \frac{1}{\pi}\arctan(x)$ using `rt.ks_test`, and compute running sample means up to $n = 10^6$.

# %%
cauchy_cdf = lambda x: 0.5 + np.arctan(x) / math.pi

gen1 = R(11)
c_inv = np.tan(math.pi * (gen1.random(100_000) - 0.5))
z_num = rg.box_muller(gen1, 100_000)
z_den = rg.box_muller(gen1, 100_000)
c_ratio = z_num / z_den

ks_inv = rt.ks_test(c_inv, cauchy_cdf)
ks_ratio = rt.ks_test(c_ratio, cauchy_cdf)
assert ks_inv["p_value"] > 0.05
assert ks_ratio["p_value"] > 0.05

checkpoints = [10**3, 10**4, 10**5, 10**6]
traj_seeds = [21, 22, 23]
cauchy_trajs = [np.tan(math.pi * (R(s).random(10**6) - 0.5)) for s in traj_seeds]
normal_ref = R(24).standard_normal(10**6)

ex1_rows = []
for k in checkpoints:
    ex1_rows.append(
        (
            k,
            float(np.mean(cauchy_trajs[0][:k])),
            float(np.mean(cauchy_trajs[1][:k])),
            float(np.mean(cauchy_trajs[2][:k])),
            float(np.mean(normal_ref[:k])),
        )
    )

table(ex1_rows, columns=["Sample size n", "Cauchy seed 21", "Cauchy seed 22", "Cauchy seed 23", "Normal(0,1) ref"], fmt="%.4g")
print(f"KS p-values vs Cauchy CDF: inversion p = {ks_inv['p_value']:.4f}, normal ratio p = {ks_ratio['p_value']:.4f}")

# %% [markdown]
# **Interpretation.** Both algorithms pass the Kolmogorov–Smirnov test against $F(x) = \frac{1}{2} + \frac{1}{\pi}\arctan(x)$: geometrically, an isotropic two-dimensional Gaussian vector $(Z_1, Z_2)$ has polar angle $\Theta \sim \mathcal{U}(-\pi/2, \pi/2)$ modulo $\pi$, so $Z_1 / Z_2 = \tan \Theta$ shares the exact Cauchy law. Because $\int_{-\infty}^{\infty} \lvert x \rvert (1 + x^2)^{-1} \mathrm{d}x = \infty$, Kolmogorov's strong law of large numbers does not apply; via the characteristic function $\varphi(t) = e^{-\lvert t \rvert}$, the sample average $\frac{1}{n}\sum_{i=1}^n X_i$ has the *exact same* standard Cauchy distribution for every $n \ge 1$, exhibiting persistent order-unity jumps at $n = 10^6$.

# %% [markdown]
# ## Exercise 2
#
# **Problem restatement.** Sample the half-normal density $f(x) = \sqrt{2/\pi} \exp(-x^2 / 2)$ ( $x > 0$ ) by acceptance–rejection from $g_{\lambda}(x) = \lambda \exp(-\lambda x)$. Find $\lambda^{\ast}$ minimizing $M(\lambda)$, check empirical acceptance rates against $1 / M(\lambda)$, and test the accepted sample against the exact half-normal CDF $F_{\text{HN}}(x) = 2 \Phi(x) - 1$.

# %%
halfnorm_pdf = lambda x: math.sqrt(2.0 / math.pi) * np.exp(-0.5 * np.asarray(x, dtype=float) ** 2)
halfnorm_cdf = lambda x: 2.0 * sf.norm_cdf(x) - 1.0
M_of_lam = lambda lam: math.sqrt(2.0 / math.pi) * np.exp(0.5 * np.asarray(lam, dtype=float) ** 2) / np.asarray(lam, dtype=float)

lam_star = 1.0
M_star = float(M_of_lam(lam_star))
assert abs(M_star - math.sqrt(2.0 * math.e / math.pi)) < 1e-15

lam_scan = [0.4, 0.7, 1.0, 1.4, 2.0, 2.4]
ex2_rows = []
emp_acc_scan = []

for idx, lam in enumerate(lam_scan):
    M_val = float(M_of_lam(lam))
    g_prop = R(100 + idx)
    g_acc = R(200 + idx)
    res = rg.rejection(
        halfnorm_pdf,
        lambda m, rate=lam, gp=g_prop: rg.exponential(rate, gp, m),
        lambda x, rate=lam: rate * np.exp(-rate * np.asarray(x, dtype=float)),
        M_val,
        g_acc,
        40_000,
    )
    ks_hn = rt.ks_test(res["x"], halfnorm_cdf)["p_value"]
    assert abs(res["acceptance"] - 1.0 / M_val) < 0.015
    assert ks_hn > 0.01
    emp_acc_scan.append(res["acceptance"])
    ex2_rows.append((lam, M_val, 1.0 / M_val, res["acceptance"], ks_hn))

table(ex2_rows, columns=["Proposal rate lambda", "Envelope M(lambda)", "Theory 1/M", "Observed accept", "KS p-value"], fmt="%.4g")

fig, (ax1, ax2) = figure(1, 2, width=6.8, height=3.1)

n_idx = np.unique(np.logspace(1, 6, 600).astype(int))
cols_c = [COLORS["crimson"], COLORS["coral"], COLORS["plum"]]
for tr, col, s_id in zip(cauchy_trajs, cols_c, traj_seeds):
    running = np.cumsum(tr)[n_idx - 1] / n_idx
    ax1.semilogx(n_idx, running, "-", color=col, lw=1.2, label=f"Cauchy (seed {s_id})")
ax1.semilogx(n_idx, np.cumsum(normal_ref)[n_idx - 1] / n_idx, "--", color=COLORS["cobalt"], lw=1.5, label=r"$\mathcal{N}(0, 1)$ mean")
ax1.set_ylim(-6.5, 8.2)
ax1.set_xlabel(r"Sample size $n$ $[\text{draws}]$")
ax1.set_ylabel(r"Running sample mean $\bar{X}_n$ $[-]$")
ax1.legend(loc="upper right", ncol=2, fontsize=6.9, columnspacing=0.8)
panel_label(ax1, "(a)")

lam_dense = np.linspace(0.35, 2.5, 250)
ax2.plot(lam_dense, 1.0 / M_of_lam(lam_dense), "-", color=COLORS["cobalt"], lw=1.7, label=r"Theory $1 / M(\lambda)$")
ax2.plot(lam_scan, emp_acc_scan, "o", color=COLORS["crimson"], ms=5.0, label="Empirical acceptance")
ax2.axvline(lam_star, ls="--", color="#555555", lw=1.0, label=r"Optimum $\lambda^{\ast} = 1$")
ax2.set_xlim(0.35, 2.5)
ax2.set_ylim(0.15, 0.85)
ax2.set_xlabel(r"Proposal rate $\lambda$ $[-]$")
ax2.set_ylabel(r"Acceptance probability $1 / M(\lambda)$ $[-]$")
ax2.legend(loc="lower left", fontsize=7.8)
panel_label(ax2, "(b)")

show_figure(fig, "sol01_cauchy_and_halfnormal")

# %% [markdown]
# **Interpretation.** For fixed $\lambda > 0$, the likelihood ratio $f(x) / g_{\lambda}(x) = \frac{\sqrt{2/\pi}}{\lambda} \exp(\lambda x - x^2 / 2)$ attains its unique maximum on $x > 0$ at $x = \lambda$, giving $M(\lambda) = \frac{\sqrt{2/\pi}}{\lambda} \exp(\lambda^2 / 2)$. Differentiating $\ln M(\lambda) = \frac{1}{2}\ln(2/\pi) - \ln\lambda + \frac{1}{2}\lambda^2$ sets $ -1/\lambda + \lambda = 0$, yielding $\lambda^{\ast} = 1$ and $M(1) = \sqrt{2 e / \pi} \approx 1.3155$ (acceptance $1 / M(1) \approx 0.7602$ ). Attaching a symmetric random sign $\pm 1$ produces an exact $\mathcal{N}(0, 1)$ generator without trigonometric functions.

# %% [markdown]
# ## Exercise 3
#
# **Problem restatement.** Write Box–Muller and Marsaglia polar normal generators from scratch, warm each up once with a pre-allocated `Generator` outside `timeit`, measure the time for $10^6$ draws, and verify both with `rt.ks_test` against `sf.norm_cdf`.

# %%
def box_muller_scratch(gen, n: int) -> np.ndarray:
    """Generate n standard normal variates by the Box-Muller transform."""
    m = (n + 1) // 2
    u1 = 1.0 - gen.random(m)
    u2 = gen.random(m)
    rad = np.sqrt(-2.0 * np.log(u1))
    two_pi_u2 = 2.0 * math.pi * u2
    return np.concatenate([rad * np.cos(two_pi_u2), rad * np.sin(two_pi_u2)])[:n]


def polar_normal_scratch(gen, n: int) -> np.ndarray:
    """Generate n standard normal variates by Marsaglia's polar disc rejection."""
    chunks = []
    count = 0
    while count < n:
        m = max(32, int(1.32 * (n - count) / 2))
        v = 2.0 * gen.random((m, 2)) - 1.0
        s = v[:, 0] ** 2 + v[:, 1] ** 2
        mask = (s > 0.0) & (s < 1.0)
        scale = np.sqrt(-2.0 * np.log(s[mask]) / s[mask])
        accepted = (v[mask] * scale[:, None]).ravel()
        chunks.append(accepted)
        count += len(accepted)
    return np.concatenate(chunks)[:n]


gen_bench = R(505)
# Warm up both callables once outside timeit
_ = box_muller_scratch(gen_bench, 2048)
_ = polar_normal_scratch(gen_bench, 2048)

n_million = 1_000_000
reps = 5
ms_bm = (timeit.timeit(lambda: box_muller_scratch(gen_bench, n_million), number=reps) / reps) * 1000.0
ms_pol = (timeit.timeit(lambda: polar_normal_scratch(gen_bench, n_million), number=reps) / reps) * 1000.0

z_bm = box_muller_scratch(R(601), 100_000)
z_pol = polar_normal_scratch(R(602), 100_000)
ks_bm = rt.ks_test(z_bm, sf.norm_cdf)["p_value"]
ks_pol = rt.ks_test(z_pol, sf.norm_cdf)["p_value"]

assert ks_bm > 0.05 and ks_pol > 0.05
assert abs(float(z_bm.mean())) < 0.02 and abs(float(z_bm.var()) - 1.0) < 0.02
assert abs(float(z_pol.mean())) < 0.02 and abs(float(z_pol.var()) - 1.0) < 0.02

table(
    [
        ("Box-Muller (scratch)", ms_bm, float(z_bm.mean()), float(z_bm.var()), ks_bm),
        ("Marsaglia polar (scratch)", ms_pol, float(z_pol.mean()), float(z_pol.var()), ks_pol),
    ],
    columns=["Algorithm", "Time per 10^6 [ms]", "Mean (n=10^5)", "Variance (n=10^5)", "KS p-value"],
    fmt="%.4g",
)

# %% [markdown]
# **Interpretation.** Both implementations produce exact $\mathcal{N}(0, 1)$ variates passing the Kolmogorov–Smirnov test. In vectorized NumPy on modern SIMD hardware, Box–Muller runs faster than Marsaglia's polar method: hardware vector `sin`/`cos` pipelines stream contiguously without branch mispredictions, whereas polar rejection discards $1 - \pi/4 \approx 21.5\%$ of proposals and incurs boolean-mask compaction and dynamic buffer concatenation overhead.
