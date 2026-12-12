# %% [markdown]
# # 18 · Markov Chain Monte Carlo
#
# When a target probability distribution $\pi(\mathbf{x})$ is known only up to an intractable normalising constant $Z = \int \tilde{\pi}(\mathbf{x}) \mathrm{d}\mathbf{x}$ — as in Bayesian inverse problems, statistical mechanics spin lattices, and high-dimensional reliability conditioning — direct variate generation and importance sampling break down. Markov chain Monte Carlo (MCMC) reverses the problem of Chapter 06: instead of finding the stationary distribution of a given transition kernel, we construct an ergodic kernel $K(\mathbf{x}, \mathrm{d}\mathbf{y})$ satisfying detailed balance with respect to $\pi$.
#
# ## 1. Learning Objectives and Engineering Context
#
# After completing this chapter, you will be able to:
#
# - **Construct and tune** random-walk Metropolis–Hastings samplers (`mcmc.metropolis`), explain the Roberts–Gelman–Gilks $2.38 / \sqrt{d}$ optimal scaling and $0.234$ acceptance law, and verify linear $\mathcal{O}(d)$ integrated autocorrelation growth.
# - **Diagnose** slow mixing in coordinate-wise Gibbs sampling (`mcmc.gibbs_bivariate_normal`) under strong parameter correlation and validate multi-chain convergence using Gelman–Rubin $\hat{R}$ (`output.gelman_rubin`) and Sokal's integrated autocorrelation time (`output.iat`).
# - **Implement** symplectic leapfrog Hamiltonian Monte Carlo (`mcmc.hmc`), verify second-order $\mathcal{O}(\epsilon^2)$ Hamiltonian conservation, and demonstrate near-dimension-free trajectory mixing alongside the $\epsilon < 2 \sigma_{\min}$ linear stability threshold.
# - **Simulate** the two-dimensional Ising model on a periodic torus via bipartite checkerboard updates (`mcmc.ising`) and benchmark spontaneous magnetisation and internal energy against the exact Onsager–Yang infinite-lattice solutions.
#
# ### Engineering Context and Notation
#
# MCMC powers Bayesian calibration of constitutive and transport parameters, uncertainty quantification in structural health monitoring, rare-configuration thermodynamics in materials modelling, and combinatorial layout optimisation via simulated annealing.
#
# | Symbol | Meaning | Domain / Units |
# | :--- | :--- | :--- |
# | $\pi(\mathbf{x}) \propto \tilde{\pi}(\mathbf{x})$ | Target probability density (or PMF) on state space $\mathbb{R}^d$ or $\{\pm 1\}^{L \times L}$ | $[0, \infty)$ |
# | $\alpha(\mathbf{x}, \mathbf{y})$ | Metropolis–Hastings acceptance probability | $[0, 1]$ (dimensionless) |
# | $\tau_{\text{int}}, \text{ESS}$ | Integrated autocorrelation time $1 + 2 \sum_{k \ge 1} \rho(k)$ and effective sample size $n / \tau_{\text{int}}$ | $(0, \infty)$ (steps, draws) |
# | $\hat{R}$ | Gelman–Rubin potential scale reduction factor across $m$ dispersed chains | $[1, \infty)$ (dimensionless) |
# | $H(\mathbf{x}, \mathbf{p})$ | Hamiltonian $-\ln \tilde{\pi}(\mathbf{x}) + \frac{1}{2} \mathbf{p}^{\top} M^{-1} \mathbf{p}$ with leapfrog step $\epsilon$ and length $L_{\text{lf}}$ | $\mathbb{R}$ (nats) |
# | $\beta, \beta_c$ | Inverse temperature $1 / (k_B T)$ and square-lattice Ising critical point $\frac{1}{2}\ln(1 + \sqrt{2})$ | $[0, \infty)$ ( $\text{energy}^{-1}$ ) |

# %% [markdown]
# ## 2. Physical Principles and Probabilistic Formulation
#
# ### 2.1 Detailed Balance, Metropolis–Hastings, and High-Dimensional Scaling
#
# Given proposal density $q(\mathbf{y} \mid \mathbf{x})$, accepting a proposed state $\mathbf{y}$ from $\mathbf{x}$ with probability
#
# $$\alpha(\mathbf{x}, \mathbf{y}) = \min\left( 1, \frac{\tilde{\pi}(\mathbf{y}) q(\mathbf{x} \mid \mathbf{y})}{\tilde{\pi}(\mathbf{x}) q(\mathbf{y} \mid \mathbf{x})} \right)$$
#
# enforces $\pi(\mathbf{x}) q(\mathbf{y} \mid \mathbf{x}) \alpha(\mathbf{x}, \mathbf{y}) = \pi(\mathbf{y}) q(\mathbf{x} \mid \mathbf{y}) \alpha(\mathbf{y}, \mathbf{x})$, leaving $\pi$ invariant while cancelling the unknown normaliser $Z$.
#
# For symmetric random-walk Metropolis (RWM) $\mathbf{y} = \mathbf{x} + s \mathbf{Z}$ with $\mathbf{Z} \sim \mathcal{N}(\mathbf{0}, I_d)$ on smooth product-like targets in dimension $d \gg 1$, keeping $\ln \tilde{\pi}(\mathbf{y}) - \ln \tilde{\pi}(\mathbf{x}) = \mathcal{O}(1)$ forces the coordinate proposal standard deviation to shrink as $s = \ell / \sqrt{d}$. Under the Roberts–Gelman–Gilks diffusion limit, expected squared jumping distance is maximised near $\ell^{\ast} \approx 2.38$ ( asymptotic acceptance rate $0.234$ ), so each step moves only $\mathcal{O}(d^{-1/2})$ per coordinate and requires $\tau_{\text{int}} = \mathcal{O}(d)$ random-walk steps to traverse the typical set.
#
# ### 2.2 Correlated Gibbs Ridges versus Symplectic Hamiltonian Monte Carlo
#
# Systematic-scan **Gibbs sampling** updates each coordinate from its exact full conditional $\pi(x_i \mid \mathbf{x}_{-i})$ with acceptance probability $1$. However, on a correlated bivariate Gaussian with correlation $\rho$, alternating conditional draws $X_1^{(k)} \mid X_2^{(k-1)}$ and $X_2^{(k)} \mid X_1^{(k)}$ yields $X_1^{(k)} = \rho^2 X_1^{(k-1)} + \sqrt{1 - \rho^4} Z_k$, an $\text{AR}(1)$ sequence with exact integrated autocorrelation time:
#
# $$\tau_{\text{int}}(\rho) = 1 + 2 \sum_{k=1}^{\infty} \rho^{2k} = \frac{1 + \rho^2}{1 - \rho^2} \approx \frac{1}{1 - \lvert \rho \rvert} \quad ( \lvert \rho \rvert \to 1 ).$$
#
# **Hamiltonian Monte Carlo (HMC)** lifts $\mathbf{x} \in \mathbb{R}^d$ to phase space $(\mathbf{x}, \mathbf{p})$ with auxiliary Gaussian momentum $\mathbf{p} \sim \mathcal{N}(\mathbf{0}, M)$ and potential energy $U(\mathbf{x}) = -\ln \tilde{\pi}(\mathbf{x})$. Integrating Hamilton's equations $\dot{\mathbf{x}} = M^{-1} \mathbf{p}$, $\dot{\mathbf{p}} = \nabla \ln \tilde{\pi}(\mathbf{x})$ through $L_{\text{lf}}$ steps of the time-reversible, volume-preserving **leapfrog integrator**:
#
# $$\mathbf{p}_{k + 1/2} = \mathbf{p}_k + \frac{\epsilon}{2} \nabla \ln \tilde{\pi}(\mathbf{x}_k), \qquad \mathbf{x}_{k+1} = \mathbf{x}_k + \epsilon M^{-1} \mathbf{p}_{k + 1/2}, \qquad \mathbf{p}_{k+1} = \mathbf{p}_{k + 1/2} + \frac{\epsilon}{2} \nabla \ln \tilde{\pi}(\mathbf{x}_{k+1}),$$
#
# conserves $H(\mathbf{x}, \mathbf{p}) = U(\mathbf{x}) + \frac{1}{2} \mathbf{p}^{\top} M^{-1} \mathbf{p}$ up to $\Delta H = \mathcal{O}(\epsilon^2)$. Accepting $(\mathbf{x}^{\ast}, -\mathbf{p}^{\ast})$ with probability $\min(1, e^{-\Delta H})$ preserves exact detailed balance even for imperfect finite-step trajectories. Because $\Delta H$ across $d$ coordinates accumulates $d$ independent $\mathcal{O}(\epsilon^4)$ energy variances, maintaining $\mathcal{O}(1)$ acceptance requires only $\epsilon \propto d^{-1/4}$, allowing coherent trajectories of fixed physical duration $T_{\text{traj}} = L_{\text{lf}} \epsilon = \mathcal{O}(1)$ to mix in $\mathcal{O}(1)$ HMC iterations ( $\mathcal{O}(d^{1/4})$ gradient evaluations ).
#
# ### 2.3 Two-Dimensional Ising Lattice and Onsager's Phase Transition
#
# On an even $L \times L$ periodic square torus with spins $s_i \in \{-1, +1\}$ and zero-field energy $E(\mathbf{s}) = -\sum_{\langle i, j \rangle} s_i s_j$, the Boltzmann law $\pi_\beta(\mathbf{s}) \propto e^{-\beta E(\mathbf{s})}$ undergoes a continuous ferromagnetic phase transition in the thermodynamic limit $L \to \infty$ at Onsager's critical inverse temperature:
#
# $$\beta_c = \frac{1}{2} \ln(1 + \sqrt{2}) \approx 0.440687, \qquad m_{\infty}(\beta) = \begin{cases} 0, & \beta \le \beta_c, \\ \left( 1 - \sinh^{-4}(2 \beta) \right)^{1/8}, & \beta > \beta_c. \end{cases}$$
#
# Partitioning the torus into even and odd checkerboard sublattices decouples same-colour spins so an entire sublattice updates simultaneously in vectorised NumPy while preserving exact detailed balance.

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# We implement a pure-NumPy symplectic leapfrog HMC step and energy-error probe from scratch, verify machine-precision parity against `mcmc.leapfrog_energy_error` and `mcmc.hmc`, and demonstrate the sharp linear-stability breakdown when the leapfrog step $\epsilon$ exceeds twice the narrowest target standard deviation ( $2 \sigma_{\min}$ ).

# %%
from engstoch import mcmc
from engstoch import output as oa


def leapfrog_trajectory_scratch(
    logpdf, grad_logpdf, x0: np.ndarray, p0: np.ndarray, step: float, n_leapfrog: int
) -> tuple[np.ndarray, np.ndarray, float]:
    """Advance (x0, p0) through n_leapfrog unit-mass symplectic leapfrog steps and return (x, p, dH)."""
    x = np.asarray(x0, float).copy()
    p = np.asarray(p0, float).copy()
    h_init = -float(logpdf(x)) + 0.5 * float(np.dot(p, p))
    p = p + 0.5 * step * np.asarray(grad_logpdf(x), float)
    for k in range(n_leapfrog):
        x = x + step * p
        g = np.asarray(grad_logpdf(x), float)
        if k < n_leapfrog - 1:
            p = p + step * g
    p = p + 0.5 * step * g
    h_final = -float(logpdf(x)) + 0.5 * float(np.dot(p, p))
    return x, p, h_final - h_init


def hmc_scratch(logpdf, grad_logpdf, x0: np.ndarray, n: int, step: float, n_leapfrog: int, seed: int) -> dict:
    """Pure-NumPy unit-mass Hamiltonian Monte Carlo sampler."""
    rng = R(seed)
    x = np.asarray(x0, float).copy()
    d = len(x)
    chain = np.empty((n, d))
    acc = 0
    for k in range(n):
        p0 = rng.standard_normal(d)
        x_prop, _, dh = leapfrog_trajectory_scratch(logpdf, grad_logpdf, x, p0, step, n_leapfrog)
        if math.isfinite(dh) and math.log(rng.random() + 1e-300) < -dh:
            x = x_prop
            acc += 1
        chain[k] = x
    return {"chain": chain, "acceptance": acc / n}


# 1. Verify O(step^2) leapfrog energy error and exact parity with mcmc.leapfrog_energy_error and mcmc.hmc
scales_aniso = np.array([1.0, 8.0])
lp_aniso = lambda z: -0.5 * float(np.sum((z / scales_aniso) ** 2))
glp_aniso = lambda z: -np.asarray(z, float) / (scales_aniso**2)

dh_steps = (0.20, 0.10, 0.05)
dh_vals = []
for eps_lf in dh_steps:
    n_lf = round(1.6 / eps_lf)
    _, _, dh_s = leapfrog_trajectory_scratch(lp_aniso, glp_aniso, [1.2, -3.0], [0.7, 0.4], eps_lf, n_lf)
    dh_l = mcmc.leapfrog_energy_error(glp_aniso, lp_aniso, [1.2, -3.0], [0.7, 0.4], eps_lf, n_lf)
    assert abs(dh_s - dh_l) < 1e-13
    dh_vals.append(abs(dh_s))

assert 3.8 < dh_vals[0] / dh_vals[1] < 4.2 and 3.8 < dh_vals[1] / dh_vals[2] < 4.2, "Leapfrog dH must scale as O(eps^2)"

hmc_s = hmc_scratch(lp_aniso, glp_aniso, np.zeros(2), 1200, 0.35, 16, seed=18)
hmc_l = mcmc.hmc(lp_aniso, glp_aniso, np.zeros(2), 1200, 0.35, 16, R(18))
assert np.allclose(hmc_s["chain"], hmc_l["chain"], atol=1e-13)

# 2. Watch-out: Leapfrog linear stability boundary at step = 2 * sigma_min = 2.0
hmc_stable = mcmc.hmc(lp_aniso, glp_aniso, np.zeros(2), 1500, 0.85, 18, R(21))
hmc_unstable = mcmc.hmc(lp_aniso, glp_aniso, np.zeros(2), 1500, 2.08, 18, R(21))
assert hmc_stable["acceptance"] > 0.75
assert hmc_unstable["acceptance"] < 0.03, "Exceeding step = 2 * sigma_min destabilises leapfrog trajectories"

print("Leapfrog Hamiltonian error |dH| at step = (0.20, 0.10, 0.05):", [round(v, 7) for v in dh_vals])
print(
    f"Stability watch-out (sigma_min = 1.0, limit = 2.0): step = 0.85 acceptance = {hmc_stable['acceptance']:.3f}; "
    f"step = 2.08 acceptance = {hmc_unstable['acceptance']:.4f}, median dH = {float(np.median(hmc_unstable['energy_error'])):.1e}"
)

# %% [markdown]
# ### Numerical Watch-Outs
#
# 1. **Leapfrog stability limit $\epsilon < 2 \sigma_{\min}$ in stiff targets**: Along a Gaussian direction of variance $\sigma_i^2$ (unit mass), one leapfrog step multiplies phase coordinates by a $2 \times 2$ symplectic matrix of trace $2 - \epsilon^2 / \sigma_i^2$. Whenever $\epsilon > 2 \sigma_{\min}$, the eigenvalues leave the unit circle and grow exponentially with $L_{\text{lf}}$, sending $\Delta H$ to extreme positive values and driving the acceptance rate to zero unless the mass matrix $M$ preconditions the curvature.
# 2. **Identical burn-in removal and coordinate averaging when measuring dimension scaling**: Adaptive Robbins–Monro scaling (`adapt_until > 0`) modifies the Markov kernel at early steps; those adaptive draws must be discarded before estimating $\hat{\tau}_{\text{int}}$, and averaging $\hat{\tau}_{\text{int}}$ across coordinates on sufficiently long post-burn-in chains suppresses single-coordinate Sokal window variance so the true $\mathcal{O}(d)$ scaling emerges cleanly.
# 3. **Single-chain diagnostics cannot detect isolated modes**: An autocorrelation time $\hat{\tau}_{\text{int}} \approx 10$ computed from one chain trapped inside a single mode reports only *intra-mode* mixing; running $m \ge 4$ chains from overdispersed starting points and verifying $\hat{R} < 1.01$ is mandatory before trusting posterior summaries.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# We execute two `2 x 2` publication studies:
#
# 1. Dimension scaling of coordinate-averaged integrated autocorrelation time ( `mcmc.metropolis` with `5_000` adaptive burn-in steps discarded from `30_000` total iterations versus `mcmc.hmc` with `500` burn-in steps discarded from `3_500` iterations across $d \in \{3, 6, 12, 24, 48\}$ ), Gibbs correlation slow-down, and multi-chain Bayesian logistic regression diagnostics.
# 2. Bipartite checkerboard Ising MCMC (`mcmc.ising`) across the Onsager phase transition, pairing $32 \times 32$ disordered and ordered spin snapshots in a `2 x 2` layout with infinite-lattice Onsager–Yang magnetisation and internal-energy benchmarks.

# %%
# --- Figure 1: RWM O(d) vs HMC mixing, Gibbs ridge slow-down, and Bayesian logistic regression ---
dims = [3, 6, 12, 24, 48]
n_adapt_rwm, n_post_rwm = 5_000, 25_000
n_burn_hmc, n_post_hmc = 500, 3_000

rwm_taus, hmc_taus = [], []
scale_rows = []
for d_val in dims:
    lp_d = lambda z: -0.5 * float(np.dot(z, z))
    glp_d = lambda z: -np.asarray(z, float)
    # RWM: 5,000 adaptive burn-in steps + 25,000 stationary steps; discard adapt_until identically
    res_rwm = mcmc.metropolis(
        lp_d, np.zeros(d_val), n_adapt_rwm + n_post_rwm, 2.38 / math.sqrt(d_val), R(100 + d_val), adapt_until=n_adapt_rwm
    )
    post_rwm = res_rwm["chain"][n_adapt_rwm:]
    tau_rwm = float(np.mean([oa.iat(post_rwm[:, j])["tau"] for j in range(min(d_val, 16))]))

    # HMC: step ~ d^(-1/4) with constant physical trajectory time T_traj ~ 1.35; discard 500 burn-in steps identically
    eps_d = 0.42 * (d_val ** (-0.25))
    L_d = max(4, round(1.35 / eps_d))
    res_hmc = mcmc.hmc(lp_d, glp_d, np.zeros(d_val), n_burn_hmc + n_post_hmc, eps_d, L_d, R(200 + d_val))
    post_hmc = res_hmc["chain"][n_burn_hmc:]
    tau_hmc = float(np.mean([oa.iat(post_hmc[:, j])["tau"] for j in range(min(d_val, 16))]))

    rwm_taus.append(tau_rwm)
    hmc_taus.append(tau_hmc)
    scale_rows.append((d_val, res_rwm["acceptance"], tau_rwm, res_hmc["acceptance"], L_d, tau_hmc))

table(scale_rows, ["Dim d", "RWM acc", "RWM mean IAT", "HMC acc", "HMC leapfrogs", "HMC mean IAT"])

rwm_slope = float(np.polyfit(np.log(dims), np.log(rwm_taus), 1)[0])
assert 0.86 < rwm_slope < 1.15, f"Expected RWM IAT to scale linearly O(d), got slope {rwm_slope:.3f}"
assert all(rwm_taus[i] < rwm_taus[i + 1] for i in range(len(dims) - 1)), "RWM IAT must increase monotonically with d"
assert max(hmc_taus) < 1.8, "HMC trajectory IAT must remain O(1) across all dimensions d <= 48"

# Gibbs bivariate normal IAT across correlations rho
rhos_gibbs = np.array([0.0, 0.4, 0.7, 0.85, 0.93, 0.97])
gibbs_tau_emp = []
for idx_r, rho_v in enumerate(rhos_gibbs):
    g_ch = mcmc.gibbs_bivariate_normal(float(rho_v), 40_000, R(300 + idx_r))
    gibbs_tau_emp.append(0.5 * (oa.iat(g_ch[2000:, 0])["tau"] + oa.iat(g_ch[2000:, 1])["tau"]))
gibbs_tau_th = (1.0 + rhos_gibbs**2) / (1.0 - rhos_gibbs**2)
assert np.allclose(gibbs_tau_emp[:4], gibbs_tau_th[:4], rtol=0.15)

# Bayesian logistic regression posterior from 4 dispersed starting states
rng_dat = R(6)
x_log = rng_dat.uniform(0.0, 10.0, 45)
y_log = (rng_dat.random(45) < 1.0 / (1.0 + np.exp(-(-3.0 + 0.75 * x_log)))).astype(float)


def log_post_logistic(beta):
    eta = beta[0] + beta[1] * x_log
    return float(np.sum(y_log * eta - np.logaddexp(0.0, eta)) - 0.5 * np.sum(beta**2) / 100.0)


starts_log = [[-5.5, 1.8], [0.0, 0.0], [2.5, -0.8], [-1.0, 1.3]]
chains_log = [mcmc.metropolis(log_post_logistic, s0, 16_000, [0.55, 0.11], R(400 + k))["chain"] for k, s0 in enumerate(starts_log)]
rhat_b0 = oa.gelman_rubin([c[8_000:, 0] for c in chains_log])["R_hat"]
rhat_b1 = oa.gelman_rubin([c[8_000:, 1] for c in chains_log])["R_hat"]
assert rhat_b0 < 1.01 and rhat_b1 < 1.01, f"Dispersed logistic chains must converge to R-hat < 1.01, got ({rhat_b0:.4f}, {rhat_b1:.4f})"
post_log = np.vstack([c[4_000:] for c in chains_log])

fig, axes = figure(2, 2, width=6.8, height=5.4)

# (a) Dimension scaling: RWM O(d) vs HMC O(1)
ax = axes[0, 0]
ax.loglog(dims, rwm_taus, "o-", color=COLORS["carmine"], ms=4.8, label=f"RWM (slope {rwm_slope:.2f})")
ax.loglog(dims, hmc_taus, "s-", color=COLORS["cobalt"], ms=4.5, label="HMC ($T_{\\mathrm{traj}} \\approx 1.35$)")
slope_triangle(ax, 6.0, 11.0, 1.0, width_decades=0.45, label="slope 1", above=False)
ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.set_xticks(dims)
ax.set_xticklabels([str(d) for d in dims])
ax.set_xlabel("Target dimension $d$")
ax.set_ylabel(r"Mean coordinate IAT $\bar{\tau}_{\mathrm{int}}$ (steps)")
ax.set_ylim(0.3, 280.0)
ax.legend(loc="upper left", fontsize=7.6)
panel_label(ax, "(a)", x=0.86, y=0.22)

# (b) Gibbs correlation slow-down
ax = axes[0, 1]
rho_fine = np.linspace(0.0, 0.975, 200)
ax.semilogy(rho_fine, (1.0 + rho_fine**2) / (1.0 - rho_fine**2), "-", color=COLORS["indigo"], lw=1.6, label=r"Exact $(1+\rho^2)/(1-\rho^2)$")
ax.semilogy(rhos_gibbs, gibbs_tau_emp, "o", color=COLORS["carmine"], ms=4.8, label="Simulated Gibbs IAT")
ax.set_xlabel(r"Bivariate correlation $\rho$ (dimensionless)")
ax.set_ylabel(r"Integrated autocorrelation $\tau_{\mathrm{int}}$")
ax.legend(loc="upper left", fontsize=7.6)
panel_label(ax, "(b)", x=0.86, y=0.22)

# (c) Four dispersed logistic chains converging during burn-in
ax = axes[1, 0]
cols_ch = palette(4)
for k, c_tr in enumerate(chains_log):
    ax.plot(np.arange(1500), c_tr[:1500, 1], "-", color=cols_ch[k], lw=0.9, alpha=0.85, label=f"Chain {k + 1}")
ax.set_xlabel("Metropolis iteration $k$")
ax.set_ylabel(r"Logistic slope $\beta_1$ ($\mathrm{unit}^{-1}$)")
ax.set_ylim(-0.95, 2.05)
ax.set_title(rf"$\hat{{R}}(\beta_1) = {rhat_b1:.4f}$ across 4 starts", fontsize=8.8)
ax.legend(loc="lower right", ncol=2, fontsize=7.2)
panel_label(ax, "(c)")

# (d) Joint posterior ridge (beta_0, beta_1)
ax = axes[1, 1]
ax.scatter(post_log[::25, 0], post_log[::25, 1], s=4, color=COLORS["cobalt"], alpha=0.35, rasterized=True, label="Posterior draws")
ax.plot(-3.0, 0.75, "*", color=COLORS["carmine"], ms=8, label="Generating $(-3.0, 0.75)$")
ax.set_xlabel(r"Intercept $\beta_0$ (log-odds)")
ax.set_ylabel(r"Slope $\beta_1$ (log-odds / unit)")
ax.legend(loc="upper right", fontsize=7.5)
panel_label(ax, "(d)", x=0.04, y=0.22)

show_figure(fig, "ch18_mcmc_scaling_and_diagnostics")

# %%
# --- Figure 2: 2 x 2 Ising spin configurations and Onsager infinite-lattice phase transition ---
L_ising = 28
betas_scan = np.linspace(0.24, 0.64, 11)
mag_sim, eng_sim = [], []
for idx_b, b_val in enumerate(betas_scan):
    run_is = mcmc.ising(L_ising, float(b_val), 1400, R(600 + idx_b), method="heatbath", start="cold")
    mag_sim.append(float(np.mean(np.abs(run_is["magnetisation"][300:]))))
    eng_sim.append(float(np.mean(run_is["energy"][300:])))

# Snapshot spins in disordered (beta = 0.25 < beta_c) and ordered (beta = 0.54 > beta_c) phases
snap_dis = mcmc.ising(32, 0.25, 800, R(701), method="heatbath", start="hot")["spins"]
snap_ord = mcmc.ising(32, 0.54, 800, R(702), method="heatbath", start="hot")["spins"]

# Critical slowing down verification across beta < beta_c, beta = beta_c, beta > beta_c
iat_ising = {}
for label_b, b_test in (("high_T", 0.28), ("critical", mcmc.BETA_C), ("low_T", 0.58)):
    tr_is = mcmc.ising(28, b_test, 3000, R(750), method="metropolis", start="cold")
    iat_ising[label_b] = oa.iat(np.abs(tr_is["magnetisation"][500:]))["tau"]

assert iat_ising["critical"] > 3.0 * iat_ising["high_T"], "Critical slowing down must spike IAT near beta_c"
assert abs(eng_sim[0] - mcmc.onsager_energy(float(betas_scan[0]))) < 0.035
assert abs(eng_sim[-1] - mcmc.onsager_energy(float(betas_scan[-1]))) < 0.025
assert abs(mag_sim[-1] - mcmc.onsager_magnetisation(float(betas_scan[-1]))) < 0.02

print(
    f"Ising |M| IAT (28x28 Metropolis): beta = 0.28 -> {iat_ising['high_T']:.1f} sweeps, "
    f"beta_c = {mcmc.BETA_C:.4f} -> {iat_ising['critical']:.1f} sweeps, beta = 0.58 -> {iat_ising['low_T']:.1f} sweeps"
)

fig, axes = figure(2, 2, width=6.8, height=5.4)

# (a) Disordered paramagnetic spin snapshot (beta = 0.25)
ax = axes[0, 0]
ax.imshow(snap_dis, cmap=JOSEY_CMAP, vmin=-1.2, vmax=1.2, interpolation="nearest")
ax.set_xlabel("Lattice column $j$ (sites)")
ax.set_ylabel("Lattice row $i$ (sites)")
ax.set_title(r"Disordered ($\beta = 0.25 < \beta_c$)", fontsize=9.0)
panel_label(ax, "(a)", color="#111111")

# (b) Ordered ferromagnetic spin snapshot (beta = 0.54)
ax = axes[0, 1]
ax.imshow(snap_ord, cmap=JOSEY_CMAP, vmin=-1.2, vmax=1.2, interpolation="nearest")
ax.set_xlabel("Lattice column $j$ (sites)")
ax.set_ylabel("Lattice row $i$ (sites)")
ax.set_title(r"Ordered ($\beta = 0.54 > \beta_c$)", fontsize=9.0)
panel_label(ax, "(b)", color="#ffffff")

# (c) Spontaneous magnetisation vs Onsager-Yang exact curve
ax = axes[1, 0]
b_fine = np.linspace(0.22, 0.66, 250)
ax.plot(b_fine, [mcmc.onsager_magnetisation(float(b)) for b in b_fine], "-", color=COLORS["indigo"], lw=1.6, label="Onsager–Yang ($L \\to \\infty$)")
ax.plot(betas_scan, mag_sim, "o", color=COLORS["carmine"], ms=4.6, label=f"Heat-bath ({L_ising}x{L_ising})")
ax.axvline(mcmc.BETA_C, color="#555555", ls="--", lw=1.0, label=rf"$\beta_c = {mcmc.BETA_C:.3f}$")
ax.set_xlabel(r"Inverse temperature $\beta$ ($\mathrm{energy}^{-1}$)")
ax.set_ylabel(r"Mean magnetisation $\langle |m| \rangle$")
ax.set_ylim(-0.04, 1.06)
ax.legend(loc="lower right", fontsize=7.3)
panel_label(ax, "(c)")

# (d) Energy per site vs Onsager exact elliptic-integral curve
ax = axes[1, 1]
ax.plot(b_fine, [mcmc.onsager_energy(float(b)) for b in b_fine], "-", color=COLORS["cobalt"], lw=1.6, label="Onsager exact ($L \\to \\infty$)")
ax.plot(betas_scan, eng_sim, "s", color=COLORS["carmine"], ms=4.4, label=f"Heat-bath ({L_ising}x{L_ising})")
ax.axvline(mcmc.BETA_C, color="#555555", ls="--", lw=1.0, label=r"Critical $\beta_c$")
ax.set_xlabel(r"Inverse temperature $\beta$ ($\mathrm{energy}^{-1}$)")
ax.set_ylabel(r"Energy per site $\langle e \rangle$ ($J$)")
ax.legend(loc="upper right", fontsize=7.3)
panel_label(ax, "(d)", x=0.04, y=0.22)

show_figure(fig, "ch18_ising_phase_transition")

# %% [markdown]
# ### How to Read the Figures
#
# - **Figure `ch18_mcmc_scaling_and_diagnostics` (Tier 1 & Tier 2 — Mixing Complexity and Posterior Diagnostics)**:
#   - Panel **(a)** compares post-burn-in coordinate-averaged $\bar{\tau}_{\text{int}}$ across dimensions $d \in \{3, 6, 12, 24, 48\}$ after identically discarding the 5,000-step Robbins–Monro adaptation window for RWM and 500-step warm-up for HMC. RWM exhibits its theoretical linear $\mathcal{O}(d)$ growth ( fitted slope $\approx 1.0$ ), whereas HMC remains near $\bar{\tau}_{\text{int}} \approx 1$ across every dimension.
#   - Panel **(b)** confirms the exact Gibbs slow-down formula $\tau_{\text{int}} = (1 + \rho^2) / (1 - \rho^2)$: axis-aligned full-conditional moves crawl along narrow diagonal ridges as $\rho \to 1$.
#   - Panels **(c)** and **(d)** track four dispersed logistic-regression chains converging rapidly to the same negatively correlated posterior ridge ( $\hat{R} < 1.005$ ), enclosing the generating parameter pair $(-3.0, 0.75)$.
# - **Figure `ch18_ising_phase_transition` (Tier 1 — Exact Statistical Mechanics Benchmark in `2 x 2` Layout)**:
#   - Panels **(a)** and **(b)** contrast equilibrated $32 \times 32$ torus configurations on either side of $\beta_c \approx 0.441$: short-range thermal fluctuations at $\beta = 0.25$ versus system-spanning ferromagnetic alignment at $\beta = 0.54$.
#   - Panels **(c)** and **(d)** benchmark $28 \times 28$ heat-bath expectations against the exact infinite-lattice Onsager–Yang magnetisation and Onsager elliptic-integral energy curves (`mcmc.onsager_magnetisation`, `mcmc.onsager_energy`). Finite lattice size $L = 28$ smooths the non-analytic magnetisation kink right at $\beta_c$ while matching both exact branches away from criticality.

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
#
# - Metropolis–Hastings enforces detailed balance without requiring the normalising constant $Z$; in dimension $d$, optimal random-walk scaling $s \approx 2.38 / \sqrt{d}$ yields acceptance $\approx 0.234$ and linear $\tau_{\text{int}} = \mathcal{O}(d)$ diffusive mixing.
# - Coordinate-wise Gibbs sampling requires zero step-size tuning but suffers $\tau_{\text{int}} = (1 + \rho^2) / (1 - \rho^2)$ slow-down along correlated ridges.
# - Symplectic leapfrog HMC suppresses random-walk diffusion via gradient-guided phase-space trajectories ( $\tau_{\text{int}} = \mathcal{O}(1)$ per trajectory, $\mathcal{O}(d^{1/4})$ gradient cost ), provided $\epsilon < 2 \sigma_{\min}$.
# - Multi-chain Gelman–Rubin $\hat{R}$ and Sokal's $\tau_{\text{int}}$ (`ess = n / tau`) are complementary: $\tau_{\text{int}}$ measures local variance inflation, whereas dispersed $\hat{R}$ detects global non-mixing across isolated modes.
#
# ### Self-Check Questions
#
# 1. **Why must adaptive proposal tuning (`adapt_until > 0` in `mcmc.metropolis`) be stopped or diminished after burn-in?**
#    *Answer:* Modifying the proposal scale indefinitely based on past states makes the transition rule depend on the entire history rather than only the current state $\mathbf{X}_k$, violating the Markov property and potentially distorting the stationary law unless adaptation stops after `adapt_until` (or decays with vanishing Robbins–Monro gains satisfying diminishing adaptation).
# 2. **How can an HMC chain achieve an integrated autocorrelation time $\tau_{\text{int}} < 1$, so its effective sample size exceeds the number of iterations $n$?**
#    *Answer:* When the trajectory integration duration $T_{\text{traj}} = L_{\text{lf}} \epsilon$ is close to half an oscillation period ( $\approx \pi \sigma$ ), consecutive positions lie on opposite sides of the posterior mean ( antithetic negative lag-1 autocorrelation $\rho(1) < 0$ ), making $\tau_{\text{int}} = 1 + 2 \sum_{k \ge 1} \rho(k) < 1$.
# 3. **Why must the square lattice side $L$ be even (`L % 2 == 0`) for vectorised checkerboard Ising updates on a periodic torus?**
#    *Answer:* Periodic wrap-around (`np.roll`) connects column $L - 1$ directly to column $0$; if $L$ were odd, sites $(i, 0)$ and $(i, L - 1)$ would share the same parity $(i + j) \bmod 2$ while being nearest neighbours, so updating one sublattice simultaneously would flip interacting neighbours concurrently and violate detailed balance.

# %% [markdown]
# ## 6. Exercises
#
# 1. **Bayesian logistic regression via HMC versus random-walk Metropolis**: Derive the exact log-posterior gradient $\nabla \ln \pi(\boldsymbol{\beta} \mid \mathbf{y}) = X^{\top}(\mathbf{y} - \mathbf{p}) - \boldsymbol{\beta} / 100$ for the logistic regression model of Section 4, verify it against centred finite differences to $< 10^{-7}$, and compare posterior moments, coordinate $\hat{\tau}_{\text{int}}$, and effective samples per log-density/gradient evaluation between `mcmc.metropolis` and `mcmc.hmc`.
# 2. **Mode trapping in bimodal mixtures and replica-exchange parallel tempering**: Consider the symmetric bimodal target $\pi(x) = \frac{1}{2} \mathcal{N}(x \mid -4, 1) + \frac{1}{2} \mathcal{N}(x \mid +4, 1)$. Run four single-temperature RWM chains from starts $(-4, -4, +4, +4)$ and show that $\hat{R}$ diagnoses mode trapping while single-chain $\hat{\tau}_{\text{int}}$ appears deceptively small. Implement a two-replica parallel-tempering sampler at inverse temperatures $(\beta_0, \beta_1) = (1.0, 0.08)$ with replica-swap acceptance $\min(1, \exp((\beta_0 - \beta_1)(\ln \tilde{\pi}(x_1) - \ln \tilde{\pi}(x_0))))$, verifying $\hat{R} < 1.02$ and balanced mode occupation $\mathbb{P}(X > 0) \approx 0.50$.
# 3. **Checkerboard Ising Metropolis from scratch and Onsager energy benchmark**: Implement bipartite checkerboard Metropolis sweeps on a $32 \times 32$ periodic square lattice from scratch in pure NumPy. Verify equilibrium internal energy per site $\langle e \rangle$ across $\beta \in \{0.25, 0.30, 0.55\}$ against `mcmc.onsager_energy`, computing rigorous correlated Monte Carlo standard errors $\hat{\sigma}_e \sqrt{\hat{\tau}_{\text{int}} / n_{\text{eff}}}$ via `output.iat`.
#
# [Worked Solutions · 18](../solutions/18_solutions.ipynb)
