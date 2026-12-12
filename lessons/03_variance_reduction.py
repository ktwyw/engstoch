# %% [markdown]
# # Chapter 03 — Variance Reduction at Equal Evaluation Budget
#
# Because a Monte Carlo standard error scales as $\sigma / \sqrt{N_{\text{eval}}}$, halving the effective standard deviation $\sigma$ reduces computational runtime by a factor of four without altering the physical model. Variance-reduction techniques exploit structural knowledge of the forward problem—monotonicity, auxiliary quantities with closed-form expectations, rare-event dominating regions, input-space heterogeneity, and synchronized random streams across competing designs. Crucially, every comparison must be audited at **equal total function-evaluation budget** $N_{\text{eval}}$, accounting for paired evaluations, pilot runs, regression degrees-of-freedom leverage, and importance-weight degeneracy.
#
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# - Define the equal-budget variance reduction factor ( $\operatorname{VRF}$ ) against plain Monte Carlo at identical total evaluations $N_{\text{eval}}$, including pilot overhead in two-stage Neyman stratification (`n_evaluations` vs `n_main`).
# - Predict when antithetic pairs $(U, 1 - U)$ reduce variance (monotone responses) versus double variance at equal evaluation count (even responses symmetric about $1/2$ ).
# - Derive the ordinary least-squares (OLS) multi-control-variate estimator, including its exact finite-sample leverage factor $(\bar{\mathbf{C}} - \boldsymbol{\mu}_C)^{\top}(\mathbf{C}_c^{\top}\mathbf{C}_c)^{-1}(\bar{\mathbf{C}} - \boldsymbol{\mu}_C)$ in the standard error (`mc.control_variate`).
# - Design exponentially tilted importance-sampling proposals, evaluate likelihood ratios stably in log-space, diagnose weight collapse via the effective sample size ( $\operatorname{ESS}$ ), and synchronize common random numbers (`mc.common_random_numbers`) for queueing comparisons.
#
# | Symbol | Meaning | Domain / Units |
# | :--- | :--- | :--- |
# | $N_{\text{eval}}$ | Total forward-model evaluations including pairs and pilots | $\mathbb{Z}_{>0}$ $[\text{evaluations}]$ |
# | $\operatorname{VRF}$ | Equal-budget variance ratio $(\sigma_{\text{plain}}^2 / N_{\text{eval}}) / \operatorname{SE}^2$ | $\mathbb{R}_{>0}$ $[-]$ |
# | $\rho$ | Antithetic pair correlation $\operatorname{Corr}(h(U), h(1 - U))$ | $[-1, 1]$ $[-]$ |
# | $\boldsymbol{\beta}^{\ast}, R^2$ | Optimal control-variate slope vector and multiple determination | $\mathbb{R}^k, [0, 1)$ $[-]$ |
# | $\ell_i, \tilde{w}_i$ | Log-likelihood ratio $\ln(f(X_i)/g(X_i))$ and normalized weight | $\mathbb{R}, [0, 1]$ $[-]$ |
# | $\operatorname{ESS}$ | Importance-sampling effective sample size $1 / \sum_{i=1}^n \tilde{w}_i^2$ | $[1, n]$ $[\text{draws}]$ |
# | $p_j, \sigma_j, n_j$ | Stratum $j$ probability mass, standard deviation, and sample count | $(0, 1), \mathbb{R}_{\ge 0}, \mathbb{Z}_{\ge 2}$ $[-]$ |

# %%
from engstoch import brownian as bm
from engstoch import montecarlo as mc
from engstoch import queues
from engstoch import special as sf

# %% [markdown]
# ## 2. Physical Principles and Probabilistic Formulation
#
# ### 2.1 Equal-Budget Efficiency and Antithetic Coupling
#
# If plain Monte Carlo exhibits single-draw variance $\sigma_{\text{plain}}^2$, then $N_{\text{eval}}$ independent evaluations achieve variance $\sigma_{\text{plain}}^2 / N_{\text{eval}}$. Any unbiased variance-reduced estimator $\hat{\mu}$ consuming $N_{\text{eval}}$ total function evaluations achieves **equal-budget variance reduction factor**
#
# $$\operatorname{VRF} = \frac{\sigma_{\text{plain}}^2 / N_{\text{eval}}}{\operatorname{Var}(\hat{\mu})}$$
#
# An **antithetic estimator** draws $m$ uniforms $U_i \sim \mathcal{U}(0, 1)^d$ and averages $m$ coupled pairs $Y_i = \frac{1}{2}(h(U_i) + h(1 - U_i))$ using $N_{\text{eval}} = 2 m$ evaluations. Because $\operatorname{Var}(Y_i) = \frac{1}{2}\sigma_{\text{plain}}^2 (1 + \rho)$ where $\rho = \operatorname{Corr}(h(U), h(1 - U))$, comparing $\operatorname{Var}(\bar{Y}_m) = \sigma_{\text{plain}}^2 (1 + \rho) / (2 m)$ against $\sigma_{\text{plain}}^2 / (2 m)$ yields
#
# $$\operatorname{VRF}_{\text{antithetic}} = \frac{1}{1 + \rho}$$
#
# When $h$ is coordinate-wise monotone, Chebyshev's covariance inequality guarantees $\rho \le 0$ and $\operatorname{VRF} \ge 1$ (exact cancellation $\rho = -1$ when $h$ is linear). Conversely, when $h(u) = h(1 - u)$ is symmetric about $1/2$, $\rho = +1$ and $\operatorname{VRF} = 1/2$: pairing duplicates every evaluation and halves statistical efficiency.
#
# ### 2.2 Control Variates and Finite-Sample OLS Regression Leverage
#
# Let $\mathbf{C} \in \mathbb{R}^k$ be an auxiliary output simulated alongside $Y$ with known analytical expectation $\boldsymbol{\mu}_C = \mathbb{E}[\mathbf{C}]$. For any fixed vector $\boldsymbol{\beta} \in \mathbb{R}^k$, $Y(\boldsymbol{\beta}) = Y - (\mathbf{C} - \boldsymbol{\mu}_C)^{\top}\boldsymbol{\beta}$ is unbiased, and minimizing $\operatorname{Var}(Y(\boldsymbol{\beta}))$ yields $\boldsymbol{\beta}^{\ast} = \operatorname{Cov}(\mathbf{C})^{-1}\operatorname{Cov}(\mathbf{C}, Y)$ with asymptotic variance ratio $\operatorname{VRF} = 1 / (1 - R^2)$.
#
# In practice $\boldsymbol{\beta}^{\ast}$ is estimated from the same $n$ replications by ordinary least squares on centered controls $\mathbf{C}_c = \mathbf{C} - \mathbf{1}\bar{\mathbf{C}}^{\top}$:
#
# $$\hat{\boldsymbol{\beta}} = (\mathbf{C}_c^{\top}\mathbf{C}_c)^{-1}\mathbf{C}_c^{\top}(\mathbf{Y} - \bar{Y}\mathbf{1}), \qquad \hat{\mu}_{\text{CV}} = \bar{Y} - (\bar{\mathbf{C}} - \boldsymbol{\mu}_C)^{\top}\hat{\boldsymbol{\beta}}$$
#
# Notice that $\hat{\mu}_{\text{CV}}$ is the OLS regression line evaluated at $\mathbf{c} = \boldsymbol{\mu}_C$ rather than at the sample centroid $\bar{\mathbf{C}}$. Conditional on $\mathbf{C}$, standard linear-model theory gives the exact finite-sample prediction variance with **regression leverage**:
#
# $$\operatorname{SE}(\hat{\mu}_{\text{CV}}) = \sqrt{\hat{s}_{\varepsilon}^2 \left(\frac{1}{n} + (\bar{\mathbf{C}} - \boldsymbol{\mu}_C)^{\top}(\mathbf{C}_c^{\top}\mathbf{C}_c)^{-1}(\bar{\mathbf{C}} - \boldsymbol{\mu}_C)\right)}, \qquad \hat{s}_{\varepsilon}^2 = \frac{\lVert \mathbf{e} \rVert_2^2}{n - k - 1}$$
#
# Under multivariate normality of $\mathbf{C}$, $\mathbb{E}[(\bar{\mathbf{C}} - \boldsymbol{\mu}_C)^{\top}(\mathbf{C}_c^{\top}\mathbf{C}_c)^{-1}(\bar{\mathbf{C}} - \boldsymbol{\mu}_C)] = \frac{k}{n(n - k - 2)}$, inflating variance by the loss factor $(n - 2) / (n - k - 2)$ when too many weak controls are regressed on a small sample.
#
# ### 2.3 Log-Space Importance Sampling, Effective Sample Size, Stratification, and CRN
#
# - **Importance sampling (IS)**: Rewriting $\mu = \int h(x) f(x) \mathrm{d}x = \int h(x) w(x) g(x) \mathrm{d}x$ with $X_i \sim g$ and likelihood ratio $w(x) = f(x) / g(x)$ concentrates samples where $\lvert h(x) \rvert f(x)$ is large. For rare Gaussian tails $P(Z > a)$ ( $Z \sim \mathcal{N}(0, 1)$ ), exponential tilting $g_{\theta}(z) = \phi(z - \theta)$ yields $\ell(z) = \ln w(z) = -\theta z + \frac{1}{2}\theta^2$; shifting the tilted mean to the dominating point $\theta^{\ast} \approx a$ makes the rare event occur on half of all draws. To prevent float64 overflow or underflow when $\lvert \ell_i \rvert > 700$, weights are shifted by $m_{\ell} = \max_i \ell_i$: $w_{\text{rel}, i} = \exp(\ell_i - m_{\ell})$ and $\tilde{w}_i = w_{\text{rel}, i} / \sum_j w_{\text{rel}, j}$. Weight degeneracy is diagnosed by Kong's effective sample size
#
# $$\operatorname{ESS} = \frac{\left(\sum_{i=1}^n w_i\right)^2}{\sum_{i=1}^n w_i^2} = \frac{1}{\sum_{i=1}^n \tilde{w}_i^2} \in [1, n]$$
#
# - **Stratified sampling and pilot budget**: Partitioning $[0, 1)$ into $K$ strata of probabilities $p_j$ and within-stratum variances $\sigma_j^2$ gives $\operatorname{Var}(\hat{\mu}_{\text{strat}}) = \sum_{j=1}^K p_j^2 \sigma_j^2 / n_j$. Proportional allocation ( $n_j = n p_j$ ) eliminates between-strata variance without pilots ( $N_{\text{eval}} = n$ ); **Neyman allocation** ( $n_j \propto p_j \sigma_j$ ) minimizes variance to $(\sum_j p_j \sigma_j)^2 / n_{\text{main}}$, *provided* we charge the $K n_{\text{pilot}}$ pilot evaluations used to estimate $\sigma_j$ to the total budget $N_{\text{eval}} = n_{\text{main}} + K n_{\text{pilot}}$.
# - **Common random numbers (CRN)**: When comparing two designs $\Delta = \mathbb{E}[A - B]$, driving both systems with synchronized seed streams induces $\operatorname{Cov}(A, B) > 0$, cutting $\operatorname{Var}(A - B) = \operatorname{Var}(A) + \operatorname{Var}(B) - 2\operatorname{Cov}(A, B)$.

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# We implement multi-control OLS regression with exact leverage standard error and log-space stabilized importance sampling from scratch, then verify exact numerical parity against `engstoch.montecarlo.control_variate` and `engstoch.montecarlo.importance_sampling`.

# %%
def control_variate_ols_scratch(y: np.ndarray, c: np.ndarray, c_mean: np.ndarray, level: float = 0.95) -> dict:
    """Multi-control OLS estimator including finite-sample regression leverage in the SE."""
    yv = np.asarray(y, dtype=float)
    cm = np.asarray(c, dtype=float).reshape(len(yv), -1)
    mu = np.atleast_1d(np.asarray(c_mean, dtype=float))
    n, k = cm.shape
    cc = cm - cm.mean(axis=0)
    yc = yv - yv.mean()
    beta = np.linalg.lstsq(cc, yc, rcond=None)[0]
    resid = yc - cc @ beta
    dbar = cm.mean(axis=0) - mu
    s2 = float(np.sum(resid**2)) / (n - k - 1)
    leverage = float(dbar @ np.linalg.pinv(cc.T @ cc) @ dbar)
    se = math.sqrt(max(0.0, s2 * (1.0 / n + leverage)))
    est = float(yv.mean() - dbar @ beta)
    r2 = 1.0 - float(np.sum(resid**2) / np.sum(yc**2))
    q = float(sf.t_ppf(0.5 + level / 2.0, n - k - 1))
    return {"estimate": est, "std_error": se, "beta": beta, "r_squared": r2, "leverage": leverage, "ci": (est - q * se, est + q * se)}


def importance_sampling_logspace_scratch(h_vals: np.ndarray, log_weights: np.ndarray) -> dict:
    """Log-space shifted importance sampling with overflow-safe scaling and ESS."""
    hx = np.asarray(h_vals, dtype=float)
    lw = np.asarray(log_weights, dtype=float)
    m_shift = float(np.max(lw))
    w_rel = np.exp(lw - m_shift)
    wn = w_rel / np.sum(w_rel)
    ess = float(1.0 / np.sum(wn**2))
    scale = math.exp(m_shift)
    scaled_prod = hx * w_rel
    est = scale * float(np.mean(scaled_prod))
    se = scale * float(np.std(scaled_prod, ddof=1) / math.sqrt(len(hx)))
    return {"estimate": est, "std_error": se, "ess": ess, "max_weight_share": float(np.max(wn))}


# Verify OLS control-variate parity (including leverage SE) on two controls
g_ver = R(44)
u_ver = g_ver.random((120, 2))
y_ver = np.exp(u_ver[:, 0] + 0.5 * u_ver[:, 1])
c_ver = np.column_stack([u_ver[:, 0], u_ver[:, 1]])
cv_sc = control_variate_ols_scratch(y_ver, c_ver, np.array([0.5, 0.5]))
cv_lb = mc.control_variate(y_ver, c_ver, [0.5, 0.5])
assert abs(cv_sc["estimate"] - cv_lb["estimate"]) < 1e-14
assert abs(cv_sc["std_error"] - cv_lb["std_error"]) < 1e-14
assert np.allclose(cv_sc["beta"], cv_lb["beta"], atol=1e-14)

# Verify log-space IS parity on P(Z > 4.5) with tilt theta = 4.5
z_prop = R(55).normal(4.5, 1.0, 20_000)
lw_prop = mc.exponential_tilting_normal(4.5)(z_prop)
is_sc = importance_sampling_logspace_scratch((z_prop > 4.5).astype(float), lw_prop)
is_lb = mc.importance_sampling(
    lambda z: (z > 4.5).astype(float),
    lambda z: -0.5 * z**2,
    lambda n: R(55).normal(4.5, 1.0, n),
    lambda z: -0.5 * (z - 4.5) ** 2,
    20_000,
)
assert abs(is_sc["estimate"] - is_lb["estimate"]) < 1e-15
assert abs(is_sc["std_error"] - is_lb["std_error"]) < 1e-15
assert abs(is_sc["ess"] - is_lb["ess"]) < 1e-11

# %% [markdown]
# ### Numerical Watch-Outs: OLS Leverage Overfitting, Unaccounted Neyman Pilots, and Weight Collapse
#
# Three diagnostic checks prevent illusory variance-reduction claims:
#
# 1. **OLS control-variate overfitting**: Regressing $Y \sim \mathcal{N}(0, 1)$ onto $k = 18$ independent noise controls at $n = 28$ achieves sample $R^2 \approx 0.65$ purely by fitting noise. A naive plug-in SE formula $\sqrt{\frac{1}{n(n-1)}\sum e_i^2}$ shrinks falsely by $\sqrt{1 - R^2}$, whereas `mc.control_variate` includes the $(n - k - 1)$ degrees of freedom and leverage penalty $(\bar{\mathbf{C}} - \boldsymbol{\mu}_C)^{\top}(\mathbf{C}_c^{\top}\mathbf{C}_c)^{-1}(\bar{\mathbf{C}} - \boldsymbol{\mu}_C)$, matching the actual $\sqrt{(n - 2)/(n - k - 2)}$ error inflation.
# 2. **Unaccounted pilot budget in Neyman stratification**: Calling `mc.stratified(h, n=5000, strata=25, allocation="neyman", pilot=200)` consumes $25 \times 200 = 5{,}000$ pilot evaluations *plus* $5{,}000$ main evaluations (`n_evaluations = 10_000`). Comparing against plain MC at $n_{\text{main}} = 5{,}000$ instead of `n_evaluations = 10_000` inflates reported $\operatorname{VRF}$ by $2 \times$.
# 3. **Over-tilted importance-sampling weight degeneracy**: At $\theta = 8.5$ for $P(Z > 4.5)$, almost every draw exceeds $4.5$ with tiny weight $\exp(-8.5 z + 36.125)$, except rare draws near $z \approx 4.5$ that carry massive weights, collapsing $\operatorname{ESS} / n$ below $1\%$.

# %%
# Watch-out 1: OLS nuisance-control overfitting at n = 28 across k = 1..18 noise controls
n_small = 28
k_list = [1, 4, 8, 12, 16, 18]
emp_se_k, lev_se_k, naive_se_k = [], [], []
for k_nuis in k_list:
    ests, lses, nses = [], [], []
    for rep in range(400):
        g_o = R(10_000 + 500 * k_nuis + rep)
        y_o = g_o.standard_normal(n_small)
        c_o = g_o.standard_normal((n_small, k_nuis))
        res_o = mc.control_variate(y_o, c_o, np.zeros(k_nuis))
        ests.append(res_o["estimate"])
        lses.append(res_o["std_error"])
        # Naive unleveraged plug-in residual SE without leverage or k-df adjustment
        cc_o = c_o - c_o.mean(axis=0)
        e_o = (y_o - y_o.mean()) - cc_o @ np.linalg.lstsq(cc_o, y_o - y_o.mean(), rcond=None)[0]
        nses.append(math.sqrt(float(np.sum(e_o**2)) / (n_small * (n_small - 1))))
    emp_se_k.append(float(np.std(ests, ddof=1)))
    lev_se_k.append(float(np.mean(lses)))
    naive_se_k.append(float(np.mean(nses)))

assert naive_se_k[-1] < 0.65 * emp_se_k[-1]  # naive SE severely underestimates true error
assert abs(lev_se_k[-1] - emp_se_k[-1]) / emp_se_k[-1] < 0.12  # leverage-corrected SE stays honest

# Watch-out 2: Neyman pilot budget accounting
h_step_ramp = lambda u: np.where(u > 0.9, 10.0 * u, 0.1 * u)
ny_unaccounted = mc.stratified(h_step_ramp, n=5000, strata=25, rng=R(9), allocation="neyman", pilot=200)
assert ny_unaccounted["n_main"] == 5000 and ny_unaccounted["n_evaluations"] == 10_000
plain_sd_ramp = float(np.std(h_step_ramp(R(4).random(1_000_000)), ddof=1))
vrf_wrong = mc.variance_reduction(ny_unaccounted, plain_sd_ramp, ny_unaccounted["n_main"])
vrf_honest = mc.variance_reduction(ny_unaccounted, plain_sd_ramp, ny_unaccounted["n_evaluations"])
assert abs(vrf_wrong / vrf_honest - 2.0) < 1e-12

print(f"k = 18 noise controls (n = 28): true empirical SE = {emp_se_k[-1]:.3f}, OLS leverage SE = {lev_se_k[-1]:.3f}, naive SE = {naive_se_k[-1]:.3f}")
print(f"Neyman K = 25 (pilot = 200): VRF ignoring pilot = {vrf_wrong:.1f}x vs equal-budget VRF (n_evaluations = 10,000) = {vrf_honest:.1f}x")

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# Let us now benchmark all five classical variance-reduction methods in `engstoch.montecarlo` under strict equal-evaluation accounting:
#
# 1. **Antithetic variates** on monotone vs even integrands ( $N_{\text{eval}} = 100{,}000 = 2 \times 50{,}000$ pairs).
# 2. **Control variates** on a European call option under geometric Brownian motion (`bm.gbm`, $S_0 = K = 100, r = 0.05, \sigma = 0.20, T = 1.0$, exact price from `bm.black_scholes_call`), using terminal price $S_T$ alone and paired with an out-of-the-money $K_2 = 110$ call.
# 3. **Equal-budget stratified sampling** at fixed total budget $N_{\text{budget}} = 10{,}000$, allocating `pilot = 40` per stratum and `n_main = N_budget - K * pilot` so `ny["n_evaluations"] == 10_000` identically across all $K$.
# 4. **Common random numbers** comparing mean steady-state waiting time in an $M/M/1$ Lindley queue (`queues.lindley`) when mean service time improves by $5\%$ ( $1.00 \to 0.95$ min at arrival rate $0.80\text{ min}^{-1}$ ).

# %%
# 1. Antithetic variates: monotone gains vs symmetric doubling of variance
anti_rows = []
for label, fn in (
    ("exp(u) [monotone]", np.exp),
    ("u^3 [monotone]", lambda u: u**3),
    ("(u - 0.5)^2 [even about 0.5]", lambda u: (u - 0.5) ** 2),
):
    ra = mc.antithetic(fn, n_pairs=50_000, rng=R(1))
    anti_rows.append((label, 100_000, ra["estimate"], ra["std_error"], ra["correlation"], ra["variance_reduction"]))

assert anti_rows[0][5] > 30.0
assert abs(anti_rows[2][5] - 0.5) < 0.02  # symmetric integrand halves efficiency (doubles variance)
table(anti_rows, columns=["Integrand", "N_eval", "Estimate", "Std error", "Pair corr rho", "Equal-budget VRF"], fmt="%.4g")

# 2. Control variates on GBM European call pricing (N_eval = 80,000)
S0, K_strike, r_rate, sigma_v, T_mat = 100.0, 100.0, 0.05, 0.20, 1.0
bs_exact = bm.black_scholes_call(S0, K_strike, r_rate, sigma_v, T_mat)
st_paths = bm.gbm(S0, r_rate, sigma_v, T_mat, n_steps=1, n_paths=80_000, rng=R(2))[:, -1]
disc_payoff = math.exp(-r_rate * T_mat) * np.maximum(st_paths - K_strike, 0.0)
plain_call = mc.mean_ci(disc_payoff, method="t")
cv_one = mc.control_variate(disc_payoff, st_paths, S0 * math.exp(r_rate * T_mat))
otm_payoff = math.exp(-r_rate * T_mat) * np.maximum(st_paths - 110.0, 0.0)
otm_exact = bm.black_scholes_call(S0, 110.0, r_rate, sigma_v, T_mat)
cv_two = mc.control_variate(disc_payoff, np.column_stack([st_paths, otm_payoff]), [S0 * math.exp(r_rate * T_mat), otm_exact])

assert cv_one["ci"][0] <= bs_exact <= cv_one["ci"][1]
assert cv_two["variance_reduction"] > 35.0

# 3. Common random numbers on G/G/1 Lindley waiting time reduction
sim_slow = lambda rng: float(np.mean(queues.lindley(rng.exponential(1.0 / 0.8, 1500), rng.exponential(1.00, 1500))[200:]))
sim_fast = lambda rng: float(np.mean(queues.lindley(rng.exponential(1.0 / 0.8, 1500), rng.exponential(0.95, 1500))[200:]))
crn_res = mc.common_random_numbers(sim_slow, sim_fast, n=160, seed=12)
assert crn_res["variance_reduction"] > 15.0

table(
    [
        ("Call: plain MC", 80_000, plain_call["estimate"], plain_call["std_error"], 1.0),
        ("Call: 1 control (S_T)", 80_000, cv_one["estimate"], cv_one["std_error"], cv_one["variance_reduction"]),
        ("Call: 2 controls (S_T, K=110 call)", 80_000, cv_two["estimate"], cv_two["std_error"], cv_two["variance_reduction"]),
        ("Queue wait diff: independent", 320, crn_res["independent"]["estimate"], crn_res["independent"]["std_error"], 1.0),
        ("Queue wait diff: CRN", 320, crn_res["crn"]["estimate"], crn_res["crn"]["std_error"], crn_res["variance_reduction"]),
    ],
    columns=["Experiment & estimator", "N_eval / runs", "Estimate", "Std error", "Equal-budget VRF"],
    fmt="%.4g",
)

# %%
# Figure 1: Equal-budget stratified VRF (accounting for Neyman pilots) and OLS leverage SE calibration
n_budget = 10_000
pilot_per_stratum = 100
strata_grid = [10, 20, 40, 50, 80, 90]
vrf_prop, vrf_neyman_equal, vrf_neyman_naive = [], [], []

for k_st in strata_grid:
    rp = mc.stratified(h_step_ramp, n=n_budget, strata=k_st, rng=R(100 + k_st), allocation="proportional")
    assert rp["n_evaluations"] == n_budget
    vrf_prop.append(mc.variance_reduction(rp, plain_sd_ramp, rp["n_evaluations"]))

    n_main_budget = n_budget - k_st * pilot_per_stratum
    rn_eq = mc.stratified(
        h_step_ramp, n=n_main_budget, strata=k_st, rng=R(200 + k_st), allocation="neyman", pilot=pilot_per_stratum
    )
    assert rn_eq["n_evaluations"] == n_budget
    vrf_neyman_equal.append(mc.variance_reduction(rn_eq, plain_sd_ramp, rn_eq["n_evaluations"]))

    rn_un = mc.stratified(h_step_ramp, n=n_budget, strata=k_st, rng=R(300 + k_st), allocation="neyman", pilot=pilot_per_stratum)
    vrf_neyman_naive.append(mc.variance_reduction(rn_un, plain_sd_ramp, rn_un["n_main"]))

assert vrf_neyman_equal[0] > vrf_prop[0]  # at K = 10, pilot cost (1000) is small and Neyman beats proportional
assert vrf_neyman_equal[-1] < vrf_prop[-1]  # at K = 90, pilot consumes 9000 of 10000 evaluations, hurting equal-budget VRF

fig, (ax1, ax2) = figure(1, 2, width=6.8, height=3.1)

ax1.loglog(strata_grid, vrf_neyman_naive, "s--", color=COLORS["coral"], label="Neyman (ignoring pilot cost)")
ax1.loglog(strata_grid, vrf_neyman_equal, "o-", color=COLORS["crimson"], label=r"Neyman ($N_{\mathrm{eval}} = 10^4$)")
ax1.loglog(strata_grid, vrf_prop, "^-", color=COLORS["cobalt"], label=r"Proportional ($N_{\mathrm{eval}} = 10^4$)")
ax1.set_ylim(7.0e2, 2.2e6)
ax1.set_xlabel(r"Number of strata $K$ $[-]$")
ax1.set_ylabel(r"Variance reduction factor $\mathrm{VRF}$ $[-]$")
ax1.legend(loc="upper left", bbox_to_anchor=(0.01, 0.87), fontsize=7.2)
panel_label(ax1, "(a)")

ax2.plot(k_list, emp_se_k, "o-", color=COLORS["indigo"], label="Empirical RMSE (400 runs)")
ax2.plot(k_list, lev_se_k, "s--", color=COLORS["cobalt"], label="OLS leverage-adjusted SE")
ax2.plot(k_list, naive_se_k, "^:", color=COLORS["crimson"], label="Naive unleveraged SE")
ax2.set_xlabel(r"Nuisance controls $k$ $[-]$ ($n = 28$)")
ax2.set_ylabel(r"Estimator standard error $[-]$")
ax2.set_ylim(0.08, 0.41)
ax2.legend(loc="upper left", bbox_to_anchor=(0.01, 0.87), fontsize=7.3)
panel_label(ax2, "(b)")

show_figure(fig, "ch03_budget_vrf_and_leverage")

# %%
# Figure 2: Exponentially tilted importance sampling for P(Z > 4.5) — relative error and ESS diagnostics
a_tail = 4.5
p_tail_exact = float(1.0 - sf.norm_cdf(a_tail))
thetas = np.linspace(1.5, 8.0, 14)
n_is = 40_000
re_is, ess_frac_all, ess_hit_frac = [], [], []

for idx, th in enumerate(thetas):
    res_is = mc.importance_sampling(
        lambda z: (z > a_tail).astype(float),
        lambda z: -0.5 * z**2,
        lambda m, t=float(th), s=idx: R(700 + s).normal(t, 1.0, m),
        lambda z, t=float(th): -0.5 * (z - t) ** 2,
        n_is,
    )
    re_is.append(mc.relative_error(res_is))
    ess_frac_all.append(res_is["ess"] / n_is)
    # Effective sample size of the nonzero-payoff contributions w_i * 1{Z_i > a}
    z_chk = R(700 + idx).normal(float(th), 1.0, n_is)
    lw_chk = mc.exponential_tilting_normal(float(th))(z_chk)
    hits_mask = z_chk > a_tail
    if np.any(hits_mask):
        lw_h = lw_chk[hits_mask]
        wh = np.exp(lw_h - np.max(lw_h))
        wh /= np.sum(wh)
        ess_hit_frac.append(float(1.0 / np.sum(wh**2)) / n_is)
    else:
        ess_hit_frac.append(0.0)

opt_idx = int(np.argmin(re_is))
assert abs(float(thetas[opt_idx]) - a_tail) <= 0.6
assert min(re_is) < 0.02

fig, (ax1, ax2) = figure(1, 2, width=6.8, height=3.1)

ax1.semilogy(thetas, re_is, "o-", color=COLORS["cobalt"], label=r"Importance sampling ($n = 4 \times 10^4$)")
crude_re = math.sqrt((1.0 - p_tail_exact) / (n_is * p_tail_exact))
ax1.axhline(crude_re, ls="--", color=COLORS["crimson"], lw=1.2, label=rf"Crude MC theory ($\mathrm{{RE}} = {crude_re:.2f}$)")
ax1.axvline(a_tail, ls=":", color="#555555", lw=1.1, label=r"Dominating point $\theta = a = 4.5$")
ax1.set_ylim(7.0e-3, 8.0)
ax1.set_xlabel(r"Proposal mean shift $\theta$ $[-]$")
ax1.set_ylabel(r"Relative standard error $\mathrm{SE} / \hat{p}$ $[-]$")
ax1.legend(loc="upper right", bbox_to_anchor=(0.99, 0.85), fontsize=7.2)
panel_label(ax1, "(a)")

ax2.plot(thetas, ess_hit_frac, "o-", color=COLORS["cobalt"], label=r"Active-tail $\mathrm{ESS}(w \mathbf{1}_{Z>a}) / n$")
ax2.axvline(a_tail, ls=":", color="#555555", lw=1.1, label=r"Dominating point $\theta = 4.5$")
ax2.set_xlabel(r"Proposal mean shift $\theta$ $[-]$")
ax2.set_ylabel(r"Normalized active $\mathrm{ESS} / n$ $[-]$")
ax2.set_ylim(0.0, 0.35)
ax2.legend(loc="upper right", fontsize=7.5)
panel_label(ax2, "(b)")

show_figure(fig, "ch03_importance_tilting_and_ess")

# %% [markdown]
# ### How to Read the Figures
#
# - **Figure `ch03_budget_vrf_and_leverage` (Tier 1 equal-budget & finite-sample audit)**: Panel `(a)` plots stratified $\operatorname{VRF}$ on $h(u) = 10 u \cdot \mathbf{1}\{u > 0.9\} + 0.1 u \cdot \mathbf{1}\{u \le 0.9\}$ across jump-aligned partitions $K \in \{10, 20, 40, 50, 80, 90\}$ at strict total budget $N_{\text{eval}} = 10^4$: Neyman allocation outperforms proportional allocation up to $K = 80$ (peaking at $K = 50$ ), but at $K = 90$ the $100 K = 9{,}000$ pilot evaluations starve `n_main`, pulling true equal-budget $\operatorname{VRF}$ below proportional stratification (whereas ignoring pilot cost falsely suggests monotonic improvement). Panel `(b)` verifies that `mc.control_variate`'s OLS leverage standard error tracks empirical root-mean-square error across $k = 1 \dots 18$ nuisance controls at $n = 28$, while the unleveraged residual formula drops to half the true error.
# - **Figure `ch03_importance_tilting_and_ess` (Tier 1 rare-event saddlepoint verification)**: Panel `(a)` shows relative standard error for $P(Z > 4.5) = 3.398 \times 10^{-6}$ across proposal shifts $\theta \in [1.5, 8.0]$: tilting near $\theta^{\ast} \approx 4.5$ cuts relative error from $2.71$ ( $271\%$ under crude MC) down to $0.011$ ( $1.1\%$ ). Panel `(b)` plots the normalized effective sample size of the nonzero payoff terms $w_i \mathbf{1}\{Z_i > 4.5\}$, peaking near $\theta \approx 4.8$ and collapsing when $\theta$ under-tilts (few hits) or over-tilts (skewed likelihood ratios).

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
#
# - Every variance-reduction benchmark must hold total forward evaluations $N_{\text{eval}}$ constant—charging $2$ evaluations per antithetic pair and $K n_{\text{pilot}}$ pilot evaluations to Neyman stratification.
# - Antithetic variates yield $\operatorname{VRF} = 1 / (1 + \rho)$: guaranteed $\ge 1$ for monotone responses, but $< 1$ (harmful) for symmetric responses with $\rho > 0$.
# - Multi-control OLS reduces asymptotic variance by $1 / (1 - R^2)$ but incurs finite-sample leverage $(\bar{\mathbf{C}} - \boldsymbol{\mu}_C)^{\top}(\mathbf{C}_c^{\top}\mathbf{C}_c)^{-1}(\bar{\mathbf{C}} - \boldsymbol{\mu}_C)$ that penalizes uninformative controls.
# - Log-space importance sampling prevents floating-point overflow/underflow, while $\operatorname{ESS}$ and `max_weight_share` expose proposal mismatch; common random numbers sharply reduce comparison variance whenever competing configurations respond monotonically to shared inputs.
#
# ### Self-Check Questions
#
# 1. **Why do antithetic variates hurt accuracy when estimating $\mathbb{E}[Z^2]$ via $Z = \Phi^{-1}(U)$?**
#    *Answer:* Because $\Phi^{-1}(1 - U) = -\Phi^{-1}(U) = -Z$, both members of the antithetic pair produce the identical value $Z^2 = (-Z)^2$ ( $\rho = +1$ ), so $2 m$ function evaluations yield only $m$ distinct samples and $\operatorname{VRF} = 1 / (1 + 1) = 0.5$.
# 2. **Why does `mc.control_variate` include $(\bar{\mathbf{C}} - \boldsymbol{\mu}_C)^{\top}(\mathbf{C}_c^{\top}\mathbf{C}_c)^{-1}(\bar{\mathbf{C}} - \boldsymbol{\mu}_C)$ inside its standard error?**
#    *Answer:* Estimating $\hat{\boldsymbol{\beta}}$ from the same sample introduces slope uncertainty proportional to the displacement $\bar{\mathbf{C}} - \boldsymbol{\mu}_C$ from the sample centroid; omitting this leverage term causes systematic undercoverage when $k / n$ is not negligible.
# 3. **Why can an over-tilted importance-sampling run report a small sample standard error while severely underestimating the true expectation?**
#    *Answer:* When the proposal places almost no mass near the region carrying the largest $h(x) f(x) / g(x)$ weights, typical samples miss those spikes altogether, producing tiny weights with tiny empirical spread and a low $\operatorname{ESS}$.

# %% [markdown]
# ## 6. Exercises
#
# 1. **Kemna–Vorst geometric control variate for arithmetic Asian options**: Price a discretely monitored arithmetic-average Asian call ( $S_0 = 100, K = 100, r = 0.05, \sigma = 0.20, T = 1.0$, $m = 12$ equal monitoring steps, $n = 10^5$ paths via `bm.gbm`) using the geometric-average Asian call (derive and evaluate its exact lognormal Black–Scholes closed form) as a control variate (`mc.control_variate`). Report the estimate, leverage-adjusted standard error, $R^2$, and variance reduction factor.
# 2. **Exponential tilting for a rare Gamma sum**: Estimate $P(\sum_{i=1}^{100} X_i > 130)$ for independent $X_i \sim \operatorname{Exp}(1)$ by tilting each summand to $\operatorname{Exp}(1 - \theta)$ for $\theta \in \{0.05, 0.15, 3/13, 0.30, 0.40\}$ using `mc.importance_sampling` in log-space ( $n = 50{,}000$ ). Derive the saddlepoint tilt $\theta^{\ast} = 3 / 13$, verify estimates against the exact tail `sf.gammaincc(100.0, 130.0)`, and report relative errors and active $\operatorname{ESS}$.
# 3. **Implement budget-aware Neyman stratified sampling from scratch**: Write a pure-NumPy Neyman stratified sampler for $\mathbb{E}[h(U)]$ with largest-remainder integer allocation ( $\ge 2$ draws per stratum) and explicit tracking of `n_main` and `n_evaluations = n_main + K * pilot`. Verify exact numerical parity against `mc.stratified(..., allocation="neyman")` on $h(u) = 10 u \cdot \mathbf{1}\{u > 0.9\} + 0.1 u \cdot \mathbf{1}\{u \le 0.9\}$, and report both `n_main` and `n_evaluations` $\operatorname{VRF}$ values.
#
# Companion solutions: [Worked Solutions · 03](../solutions/03_solutions.ipynb)
