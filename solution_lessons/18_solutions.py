# %% [markdown]
# # Solutions · 18 — Markov Chain Monte Carlo
#
# Worked solutions to the exercises in [Chapter 18](../notebooks/18_markov_chain_monte_carlo.ipynb).

# %% [markdown]
# ## Exercise 1
#
# **Problem restatement**: Derive the exact log-posterior gradient $\nabla \ln \pi(\boldsymbol{\beta} \mid \mathbf{y}) = X^{\top}(\mathbf{y} - \mathbf{p}) - \boldsymbol{\beta} / 100$ for the logistic regression model of Section 4, verify it against centred finite differences to $< 10^{-7}$, and compare posterior moments, coordinate $\hat{\tau}_{\text{int}}$, and effective samples per log-density/gradient evaluation between `mcmc.metropolis` and `mcmc.hmc`.

# %%
from engstoch import mcmc
from engstoch import output as oa

rng_1 = R(6)
x_1 = rng_1.uniform(0.0, 10.0, 45)
y_1 = (rng_1.random(45) < 1.0 / (1.0 + np.exp(-(-3.0 + 0.75 * x_1)))).astype(float)


def log_post_1(beta) -> float:
    b = np.asarray(beta, float)
    eta = b[0] + b[1] * x_1
    return float(np.sum(y_1 * eta - np.logaddexp(0.0, eta)) - 0.5 * np.sum(b**2) / 100.0)


def grad_log_post_1(beta) -> np.ndarray:
    b = np.asarray(beta, float)
    eta = b[0] + b[1] * x_1
    p = 1.0 / (1.0 + np.exp(-eta))
    resid = y_1 - p
    return np.array([float(np.sum(resid)), float(np.dot(resid, x_1))]) - b / 100.0


# Centred finite-difference gradient check
b_probe = np.array([-2.6, 0.68])
eps_fd = 1e-6
g_exact = grad_log_post_1(b_probe)
g_fd = np.array(
    [
        (log_post_1(b_probe + np.array([eps_fd, 0.0])) - log_post_1(b_probe - np.array([eps_fd, 0.0]))) / (2.0 * eps_fd),
        (log_post_1(b_probe + np.array([0.0, eps_fd])) - log_post_1(b_probe - np.array([0.0, eps_fd]))) / (2.0 * eps_fd),
    ]
)
assert float(np.max(np.abs(g_exact - g_fd))) < 1e-7

# Compare RWM (25,000 steps, 5,000 burn-in) vs preconditioned HMC (2,500 steps, 500 burn-in)
rwm_1 = mcmc.metropolis(log_post_1, [0.0, 0.0], 25_000, [0.55, 0.11], R(181))
post_rwm_1 = rwm_1["chain"][5_000:]

# Mass matrix inversely proportional to posterior scale squared (~[1.0, 0.18]^-2)
hmc_1 = mcmc.hmc(log_post_1, grad_log_post_1, [0.0, 0.0], 2_500, 0.18, 16, R(182), mass=np.array([1.0, 30.0]))
post_hmc_1 = hmc_1["chain"][500:]

assert np.allclose(post_rwm_1.mean(axis=0), post_hmc_1.mean(axis=0), atol=0.10)
assert np.allclose(post_rwm_1.std(axis=0), post_hmc_1.std(axis=0), atol=0.06)

comp_rows = []
for name_s, ch_s, acc_s, evals_per_iter in (
    ("Random-walk Metropolis", post_rwm_1, rwm_1["acceptance"], 1),
    ("Preconditioned HMC (L=16)", post_hmc_1, hmc_1["acceptance"], 17),
):
    taus = [oa.iat(ch_s[:, j])["tau"] for j in range(2)]
    min_ess = min(oa.ess(ch_s[:, j]) for j in range(2))
    total_evals = len(ch_s) * evals_per_iter
    comp_rows.append((name_s, acc_s, max(taus), min_ess, min_ess / total_evals))

table(comp_rows, ["Sampler", "Acceptance", "Worst IAT", "Min post-burn ESS", "Min ESS / eval"])
assert comp_rows[1][2] < 3.0 and comp_rows[0][2] > 15.0, "HMC must drastically reduce trajectory IAT vs RWM"

# %% [markdown]
# **Interpretation**: Because the predictor mean $\bar{x} \approx 5$ shifts the likelihood pivot away from zero, $\beta_0$ and $\beta_1$ exhibit strong negative posterior correlation ( $\rho \approx -0.89$ ). Random-walk Metropolis takes small isotropic steps and exhibits $\hat{\tau}_{\text{int}} > 20$, whereas preconditioned HMC follows the curved ridge coherently and achieves $\hat{\tau}_{\text{int}} \approx 1$ – $2$ per trajectory. In $d = 2$ dimensions their effective samples per target/gradient evaluation are comparable; as parameter dimension $d$ grows, RWM requires $\mathcal{O}(d)$ steps while HMC scales at $\mathcal{O}(d^{1/4})$.

# %% [markdown]
# ## Exercise 2
#
# **Problem restatement**: Consider the symmetric bimodal target $\pi(x) = \frac{1}{2} \mathcal{N}(x \mid -4, 1) + \frac{1}{2} \mathcal{N}(x \mid +4, 1)$. Run four single-temperature RWM chains from starts $(-4, -4, +4, +4)$ and show that $\hat{R}$ diagnoses mode trapping while single-chain $\hat{\tau}_{\text{int}}$ appears deceptively small. Implement a two-replica parallel-tempering sampler at inverse temperatures $(\beta_0, \beta_1) = (1.0, 0.08)$ with replica-swap acceptance $\min(1, \exp((\beta_0 - \beta_1)(\ln \tilde{\pi}(x_1) - \ln \tilde{\pi}(x_0))))$, verifying $\hat{R} < 1.02$ and balanced mode occupation $\mathbb{P}(X > 0) \approx 0.50$.

# %%
def log_bimodal(z) -> float:
    x_v = float(np.atleast_1d(z)[0])
    return float(np.logaddexp(-0.5 * (x_v - 4.0) ** 2, -0.5 * (x_v + 4.0) ** 2))


starts_2 = (-4.0, -4.0, 4.0, 4.0)
rwm_bimodal = [mcmc.metropolis(log_bimodal, [s], 16_000, 0.7, R(210 + k))["chain"][:, 0] for k, s in enumerate(starts_2)]
rhat_single = oa.gelman_rubin([c[8_000:] for c in rwm_bimodal])["R_hat"]
fake_single_iat = oa.iat(rwm_bimodal[0][8_000:])["tau"]
assert rhat_single > 3.5, f"Single-temperature RWM must be trapped in local modes (R-hat = {rhat_single:.2f})"
assert fake_single_iat < 15.0, "Intra-mode IAT looks deceptively small despite global non-convergence"


def parallel_tempering_bimodal(n_steps: int, seed: int, start_cold: float, betas: tuple[float, float] = (1.0, 0.08)) -> dict:
    """Two-replica parallel-tempering RWM sampler satisfying joint detailed balance."""
    g = R(seed)
    scales_pt = (1.2, 4.5)
    x_rep = np.array([start_cold, start_cold], dtype=float)
    lp_rep = np.array([log_bimodal(x_rep[0]), log_bimodal(x_rep[1])])
    cold_trace = np.empty(n_steps)
    swaps = 0
    for k in range(n_steps):
        for j in range(2):
            y_prop = x_rep[j] + scales_pt[j] * g.standard_normal()
            lp_y = log_bimodal(y_prop)
            if math.log(g.random() + 1e-300) < betas[j] * (lp_y - lp_rep[j]):
                x_rep[j], lp_rep[j] = y_prop, lp_y
        # Propose replica exchange between cold (beta_0) and hot (beta_1) chains
        log_swap = (betas[0] - betas[1]) * (lp_rep[1] - lp_rep[0])
        if math.log(g.random() + 1e-300) < log_swap:
            x_rep = x_rep[::-1].copy()
            lp_rep = lp_rep[::-1].copy()
            swaps += 1
        cold_trace[k] = x_rep[0]
    return {"cold": cold_trace, "swap_rate": swaps / n_steps}


pt_runs = [parallel_tempering_bimodal(20_000, 230 + k, s) for k, s in enumerate(starts_2)]
pt_chains = [r["cold"] for r in pt_runs]
rhat_pt = oa.gelman_rubin([c[10_000:] for c in pt_chains])["R_hat"]
pt_pooled = np.concatenate([c[5_000:] for c in pt_chains])
prob_pos = float(np.mean(pt_pooled > 0.0))

assert rhat_pt < 1.02, f"Parallel tempering must mix across modes with R-hat < 1.02, got {rhat_pt:.4f}"
assert abs(prob_pos - 0.50) < 0.04, f"Expected symmetric mode occupation ~0.50, got {prob_pos:.4f}"
assert abs(float(pt_pooled.var(ddof=1)) - 17.0) < 1.2, "Exact bimodal mixture variance is 4^2 + 1 = 17"

print(
    f"Single-temperature RWM: chain means = {[round(float(c[8000:].mean()), 2) for c in rwm_bimodal]}, "
    f"single-chain IAT = {fake_single_iat:.1f}, Gelman-Rubin R-hat = {rhat_single:.2f}"
)
print(
    f"Parallel tempering (betas = 1.0, 0.08): R-hat = {rhat_pt:.4f}, swap rate = {pt_runs[0]['swap_rate']:.3f}, "
    f"P(X > 0) = {prob_pos:.3f}, pooled variance = {float(pt_pooled.var(ddof=1)):.2f} (exact 17.00)"
)

# %% [markdown]
# **Interpretation**: Separated by an $8\sigma$ gap, the saddle point $x = 0$ has density $e^{-8} \approx 3.4 \times 10^{-4}$ relative to each peak, so single-temperature RWM chains remain trapped near their starting wells ( $\hat{R} \gg 1.1$ ) even though each individual chain mixes smoothly inside its local well ( $\hat{\tau}_{\text{int}} < 18$ ). At $\beta_1 = 0.08$, the barrier shrinks to $e^{-0.64} \approx 0.53$, letting the hot replica cross freely; replica-exchange swaps satisfy detailed balance on the product distribution $\pi^{\beta_0}(x_0) \pi^{\beta_1}(x_1)$ and transport the cold chain cleanly between $-4$ and $+4$, recovering $\mathbb{E}[X] \approx 0$ and $\operatorname{Var}(X) = 17$.

# %% [markdown]
# ## Exercise 3
#
# **Problem restatement**: Implement bipartite checkerboard Metropolis sweeps on a $32 \times 32$ periodic square lattice from scratch in pure NumPy. Verify equilibrium internal energy per site $\langle e \rangle$ across $\beta \in \{0.25, 0.30, 0.55\}$ against `mcmc.onsager_energy`, computing rigorous correlated Monte Carlo standard errors $\hat{\sigma}_e \sqrt{\hat{\tau}_{\text{int}} / n_{\text{eff}}}$ via `output.iat`.

# %%
def ising_checkerboard_scratch(L: int, beta: float, n_sweeps: int, seed: int) -> np.ndarray:
    """Vectorised bipartite checkerboard Metropolis on an even L x L periodic torus."""
    assert L >= 2 and L % 2 == 0
    g = R(seed)
    spins = g.choice(np.array([-1, 1], dtype=int), (L, L))
    ii, jj = np.indices((L, L))
    sublattices = ((ii + jj) % 2 == 0, (ii + jj) % 2 == 1)
    energies = np.empty(n_sweeps)
    for k in range(n_sweeps):
        for mask in sublattices:
            neighbours = np.roll(spins, 1, 0) + np.roll(spins, -1, 0) + np.roll(spins, 1, 1) + np.roll(spins, -1, 1)
            dE = 2 * spins * neighbours
            flip = mask & (g.random((L, L)) < np.exp(-beta * np.maximum(dE, 0)))
            spins = np.where(flip, -spins, spins)
        energies[k] = -float(np.sum(spins * (np.roll(spins, 1, 0) + np.roll(spins, 1, 1)))) / float(L * L)
    return energies


ising_rows = []
traces_3 = {}
for idx_b, beta_v in enumerate((0.25, 0.30, 0.55)):
    e_tr = ising_checkerboard_scratch(32, beta_v, 2400, seed=310 + idx_b)
    traces_3[beta_v] = e_tr
    e_post = e_tr[400:]
    tau_e = oa.iat(e_post)["tau"]
    se_e = float(e_post.std(ddof=1) * math.sqrt(tau_e / len(e_post)))
    e_mean = float(e_post.mean())
    e_ons = mcmc.onsager_energy(beta_v)
    assert abs(e_mean - e_ons) < max(3.5 * se_e, 0.012), f"Energy mismatch at beta={beta_v}: {e_mean} vs {e_ons}"
    ising_rows.append((beta_v, e_ons, e_mean, se_e, tau_e))

table(ising_rows, ["Inverse temp beta", "Onsager energy", "Checkerboard MC", "Correlated SE", "Energy IAT (sweeps)"])

# Publication figure combining Exercise 2 (parallel tempering vs trapped RWM) and Exercise 3 (Ising relaxation)
fig, axes = figure(1, 2, width=6.8, height=3.0)

ax = axes[0]
xx_bi = np.linspace(-8.0, 8.0, 300)
pdf_bi = 0.5 * (np.exp(-0.5 * (xx_bi - 4.0) ** 2) + np.exp(-0.5 * (xx_bi + 4.0) ** 2)) / math.sqrt(2.0 * math.pi)
ax.hist(pt_pooled, bins=56, density=True, color=COLORS["ice"], edgecolor=COLORS["cobalt"], lw=0.6, label="Parallel tempering")
ax.hist(rwm_bimodal[2][5_000:], bins=28, density=True, color=COLORS["coral"], alpha=0.45, label="Trapped single-T RWM")
ax.plot(xx_bi, pdf_bi, "-", color=COLORS["carmine"], lw=1.6, label="Exact bimodal PDF")
ax.set_xlabel("State $x$ (dimensionless)")
ax.set_ylabel("Probability density")
ax.legend(loc="upper left", fontsize=7.3)
panel_label(ax, "(a)", x=0.88, y=0.95)

ax = axes[1]
sweeps_plot = np.arange(1, 451)
for b_v, col in ((0.25, COLORS["cobalt"]), (0.30, COLORS["cerulean"]), (0.55, COLORS["carmine"])):
    ax.plot(sweeps_plot, traces_3[b_v][:450], "-", color=col, lw=1.0, alpha=0.85, label=rf"MC ($\beta = {b_v:.2f}$)")
    ax.axhline(mcmc.onsager_energy(b_v), color=col, ls="--", lw=1.1)
ax.set_xlabel("Checkerboard sweep $k$")
ax.set_ylabel(r"Energy per site $E_k / L^2$ ($J$)")
ax.legend(loc="center right", fontsize=7.4)
panel_label(ax, "(b)", x=0.14, y=0.52)

show_figure(fig, "sol18_tempering_and_ising")

# %% [markdown]
# **Interpretation**: Because nearest-neighbour interactions on a bipartite square torus couple even-parity sites exclusively to odd-parity sites, updating an entire checkerboard sublattice in parallel is mathematically equivalent to $L^2 / 2$ sequential single-spin updates and preserves exact Boltzmann detailed balance. Away from $\beta_c \approx 0.441$, hot-started $32 \times 32$ trajectories relax within $150$ sweeps and match Onsager's exact infinite-lattice elliptic-integral energy within $0.005 J$.
