# %% [markdown]
# # 17 · Gaussian Processes and Stationary Time Series
#
# A zero-mean Gaussian process (GP) in continuous time or space and a second-order stationary time series in discrete time are governed by the same mathematical object: a positive-semidefinite autocovariance function. Behaviour near lag zero controls sample-path differentiability and matrix conditioning; decay at large lags controls memory and block-average convergence; and its Fourier transform — the power spectral density — enables both $\mathcal{O}(n \log n)$ exact simulation via circulant embedding and nonparametric frequency-domain inference.
#
# ## 1. Learning Objectives and Engineering Context
#
# After completing this chapter, you will be able to:
#
# - **Relate** covariance regularity at zero lag to sample-path smoothness ( Ornstein–Uhlenbeck $C^0$, Matérn $C^1 / C^2$, squared-exponential $C^\infty$ ) and explain why smooth kernels produce ill-conditioned Gram matrices.
# - **Simulate** stationary Gaussian fields and fractional Brownian motion in $\mathcal{O}(n \log n)$ operations via Wood–Chan FFT circulant embedding (`gp.circulant_embedding`, `gp.fbm_davies_harte`).
# - **Condition** Gaussian processes on noise-corrupted observations (`gp.condition`) and select kernel hyperparameters by maximising the exact log marginal likelihood.
# - **Identify, estimate, and check** causal invertible $\text{ARMA}(p, q)$ time-series models using the Durbin–Levinson PACF recursion, AIC/BIC order selection ( including $p = 0$ ), Ljung–Box portmanteau tests, and Welch averaged periodograms.
#
# ### Engineering Context and Notation
#
# Gaussian random fields and $\text{ARMA}$ processes underpin spatial kriging in geostatistics, surrogate modelling for expensive finite-element solvers, turbulent wind and wave spectrum synthesis, long-memory hydrological and network-traffic sizing, and vibration modal diagnostics.
#
# | Symbol | Meaning | Domain / Units |
# | :--- | :--- | :--- |
# | $k(s, t), \gamma(h)$ | Covariance kernel and stationary autocovariance at lag $h = t - s$ | $\mathbb{R}$ ( $\text{state}^2$ ) |
# | $\ell, \sigma_f^2, \sigma_n^2$ | Kernel correlation length, signal variance, and observation noise variance | $(0, \infty)$, $[0, \infty)$ |
# | $H$ | Hurst exponent of fractional Brownian motion $B_t^H$ | $(0, 1)$ (dimensionless) |
# | $\phi(z), \theta(z)$ | Autoregressive $1 - \sum_{i=1}^p \phi_i z^i$ and moving-average $1 + \sum_{j=1}^q \theta_j z^j$ polynomials | $\mathbb{C}$ |
# | $\rho(k), \phi_{kk}$ | Theoretical autocorrelation at lag $k$ and partial autocorrelation (PACF) | $[-1, 1]$ (dimensionless) |
# | $S(f), I(f)$ | One-sided power spectral density and sample periodogram at frequency $f$ | $[0, \infty)$ ( $\text{state}^2 \cdot \text{time}$ ) |

# %% [markdown]
# ## 2. Physical Principles and Probabilistic Formulation
#
# ### 2.1 Covariance Regularity, Circulant Embedding, and Fractional Brownian Motion
#
# A stationary zero-mean Gaussian process with autocovariance $C(r) = \mathbb{E}[X_t X_{t+r}]$ is mean-square differentiable $m$ times if and only if $C^{(2m)}(0)$ exists and is finite:
#
# - **Exponential (OU)**: $C(r) = \sigma_f^2 \exp(-\lvert r \rvert / \ell)$ has a slope discontinuity at $r = 0$, giving continuous, nowhere differentiable trajectories.
# - **Matérn $3/2$ and $5/2$**: $C_{3/2}(r) = \sigma_f^2 (1 + \sqrt{3}\lvert r \rvert / \ell) e^{-\sqrt{3}\lvert r \rvert / \ell}$ is twice differentiable at $r = 0$ (once-differentiable paths); $C_{5/2}$ is four times differentiable at $r = 0$ (twice-differentiable paths).
# - **Squared exponential**: $C_{\text{SE}}(r) = \sigma_f^2 \exp(-r^2 / (2 \ell^2))$ is analytic at $r = 0$, producing $C^\infty$ trajectories whose $n \times n$ Gram matrix eigenvalues decay super-exponentially, driving $\kappa(K)$ past $10^{16}$ on dense grids.
#
# On a uniform grid $t_j = j \Delta t$ ( $j = 0, \dots, n - 1$ ), the stationary covariance matrix $T_{ij} = c_{\lvert i - j \rvert}$ is symmetric Toeplitz. **Wood–Chan circulant embedding** embeds $T$ as the top-left $n \times n$ block of a $m \times m$ circulant matrix $C_{\text{circ}}$ with $m = 2(n - 1 + \text{pad})$ and first row:
#
# $$\mathbf{r} = (c_0, c_1, \dots, c_{n - 1 + \text{pad}}, c_{n - 2 + \text{pad}}, \dots, c_1).$$
#
# Because every circulant matrix is diagonalised by the discrete Fourier transform, its eigenvalues are $\boldsymbol{\lambda} = \operatorname{Re}(\operatorname{FFT}(\mathbf{r}))$. Whenever $\min_k \lambda_k \ge 0$, multiplying $\sqrt{\lambda_k / m}$ by complex Gaussian white noise $Z_k = U_k + i V_k$ ( $U_k, V_k \sim \mathcal{N}(0, 1)$ independent ) and taking one FFT produces **two independent exact sample paths** in its real and imaginary parts at $\mathcal{O}(m \log m)$ cost without Cholesky jitter. Applying this exact scheme to the stationary increments of fractional Brownian motion $B_t^H$ ( $\operatorname{Var}(B_t^H) = t^{2H}$ ) yields the **Davies–Harte algorithm**, which is guaranteed non-negative definite for every $H \in (0, 1)$.
#
# ### 2.2 Exact Noise-Corrupted Kriging and Marginal Likelihood
#
# Given observations $\mathbf{y} = \mathbf{f}(\mathbf{t}_{\text{obs}}) + \boldsymbol{\varepsilon}$ with $\boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0}, \sigma_n^2 I)$ and prior $f \sim \mathcal{GP}(m_0, k_\vartheta)$, joint Gaussian conditioning at query locations $\mathbf{t}_{\ast}$ with $A = K(\mathbf{t}_{\text{obs}}, \mathbf{t}_{\text{obs}}) + \sigma_n^2 I = L L^{\top}$ gives:
#
# $$\boldsymbol{\mu}_{\ast} = m_0 + K_{\ast}^{\top} A^{-1} (\mathbf{y} - m_0 \mathbf{1}), \qquad \Sigma_{\ast} = K_{\ast\ast} - K_{\ast}^{\top} A^{-1} K_{\ast},$$
#
# and the exact log marginal likelihood balancing data fit against determinant complexity:
#
# $$\ln p(\mathbf{y} \mid \vartheta) = -\frac{1}{2} (\mathbf{y} - m_0 \mathbf{1})^{\top} A^{-1} (\mathbf{y} - m_0 \mathbf{1}) - \sum_{i=1}^{n_{\text{obs}}} \ln L_{ii} - \frac{n_{\text{obs}}}{2} \ln(2 \pi).$$
#
# ### 2.3 Causal ARMA Processes, Durbin–Levinson Recursion, and Spectral Density
#
# A zero-mean $\text{ARMA}(p, q)$ sequence $X_t = \sum_{i=1}^p \phi_i X_{t-i} + e_t + \sum_{j=1}^q \theta_j e_{t-j}$ with $e_t \sim \mathcal{WN}(0, \sigma^2)$ is **causal** when all roots of $\phi(z) = 0$ lie strictly outside the unit circle ( $\lvert z \rvert > 1$ ) and **invertible** when all roots of $\theta(z) = 0$ satisfy $\lvert z \rvert > 1$. Given autocovariances $\gamma(0), \dots, \gamma(p)$, the **Durbin–Levinson recursion** solves the Yule–Walker equations across all orders $k = 1, \dots, p$ in $\mathcal{O}(p^2)$ arithmetic:
#
# $$\phi_{kk} = \frac{\gamma(k) - \sum_{j=1}^{k-1} \phi_{k-1, j} \gamma(k - j)}{v_{k-1}}, \qquad \phi_{kj} = \phi_{k-1, j} - \phi_{kk} \phi_{k-1, k-j}, \qquad v_k = v_{k-1} (1 - \phi_{kk}^2).$$
#
# By Wiener–Khinchin, the one-sided spectral density on $f \in [0, 1 / (2 \Delta t)]$ is $S(f) = 2 \sigma^2 \Delta t \lvert \theta(e^{-i 2 \pi f \Delta t}) \rvert^2 / \lvert \phi(e^{-i 2 \pi f \Delta t}) \rvert^2$. The raw periodogram $I(f_j) = (\Delta t / n) \lvert \sum_{t=0}^{n-1} X_t e^{-i 2 \pi f_j t \Delta t} \rvert^2$ (doubled on interior frequencies) is asymptotically unbiased but **inconsistent** because $I(f_j) / S(f_j) \xrightarrow{d} \operatorname{Exp}(1)$ has unit relative standard deviation for all $n$; Welch's overlapped Hann-windowed segment averaging restores consistency by reducing variance proportionally to the segment count.

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# We implement Wood–Chan FFT circulant embedding and the Durbin–Levinson PACF recursion from scratch in pure NumPy, verify machine-precision parity against `engstoch.gaussian` and `engstoch.timeseries`, and demonstrate two numerical failure modes on smooth squared-exponential kernels: Cholesky Breakdown at $\kappa(K) > 10^{18}$ and negative minimal-embedding eigenvalues cured by padding.

# %%
from engstoch import gaussian as gp
from engstoch import timeseries as ts


def circulant_embedding_scratch(acov: np.ndarray, n_paths: int, pad: int, seed: int) -> dict:
    """Wood-Chan FFT circulant embedding returning n_paths exact stationary Gaussian paths."""
    c = np.asarray(acov, float)
    n_out = len(c) - pad
    first_row = np.r_[c, c[-2:0:-1]]
    m = len(first_row)
    lam = np.fft.fft(first_row).real
    if float(np.min(lam)) < -1e-10 * float(np.max(lam)):
        raise ValueError(f"Negative circulant eigenvalue {np.min(lam):.3e}; increase pad")
    lam = np.maximum(lam, 0.0)
    rng = R(seed)
    n_fft = (n_paths + 1) // 2
    z = rng.standard_normal((n_fft, m)) + 1j * rng.standard_normal((n_fft, m))
    y = np.fft.fft(np.sqrt(lam / m) * z, axis=1)
    paths = np.vstack([y.real[:, :n_out], y.imag[:, :n_out]])[:n_paths]
    return {"X": paths, "min_eig": float(np.min(lam)), "m": m}


def durbin_levinson_scratch(acov: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Durbin-Levinson recursion returning (phi_matrix, pacf, prediction_variance)."""
    g = np.asarray(acov, float)
    p = len(g) - 1
    phi = np.zeros((p + 1, p + 1))
    pacf = np.zeros(p + 1)
    v = np.zeros(p + 1)
    pacf[0], v[0] = 1.0, g[0]
    for k in range(1, p + 1):
        a = (g[k] - float(np.dot(phi[k - 1, 1:k], g[k - 1 : 0 : -1]))) / v[k - 1]
        phi[k, k] = a
        phi[k, 1:k] = phi[k - 1, 1:k] - a * phi[k - 1, k - 1 : 0 : -1]
        v[k] = v[k - 1] * (1.0 - a * a)
        pacf[k] = a
    return phi, pacf, v


# 1. Verify exact parity of circulant_embedding_scratch and durbin_levinson_scratch
acov_exp = gp.exponential(0.0, np.arange(256) * 0.02, ell=0.6)
ce_scr = circulant_embedding_scratch(acov_exp, 7, pad=0, seed=17)
ce_lib = gp.circulant_embedding(acov_exp, 7, R(17), pad=0)
assert np.allclose(ce_scr["X"], ce_lib["X"], rtol=1e-13, atol=1e-13)

gam_arma = ts.arma_acov([0.65, -0.35], [0.40], max_lag=6)
phi_s, pacf_s, v_s = durbin_levinson_scratch(gam_arma)
dl_lib = ts.durbin_levinson(gam_arma)
assert np.allclose(phi_s, dl_lib["phi"], atol=1e-14)
assert np.allclose(pacf_s, dl_lib["pacf"], atol=1e-14)
assert np.allclose(v_s, dl_lib["variance"], atol=1e-14)

# 2. Watch-out A: Cholesky breakdown on smooth squared-exponential covariance without jitter
t_dense = np.linspace(0.0, 4.0, 256)
K_se = gp.cov_matrix(gp.squared_exponential, t_dense, ell=1.0)
cholesky_failed = False
try:
    np.linalg.cholesky(K_se)
except np.linalg.LinAlgError:
    cholesky_failed = True
chol_se = gp.sample_cholesky(gp.squared_exponential, t_dense, 4, R(18), ell=1.0)
assert cholesky_failed, "Unjittered Cholesky must fail on dense squared-exponential covariance"
assert chol_se["cond"] > 1e16 and chol_se["jitter"] > 0.0

# 3. Watch-out B: Minimal circulant embedding fails on short smooth window, cured by padding
dt_se = t_dense[1] - t_dense[0]
min_embed_failed = False
try:
    circulant_embedding_scratch(gp.squared_exponential(0.0, np.arange(256) * dt_se, ell=1.0), 4, pad=0, seed=19)
except ValueError:
    min_embed_failed = True
acov_se_pad = gp.squared_exponential(0.0, np.arange(256 + 384) * dt_se, ell=1.0)
ce_se_ok = gp.circulant_embedding(acov_se_pad, 4000, R(19), pad=384)
emp_se_cov = float(np.cov(ce_se_ok["X"][:, 0], ce_se_ok["X"][:, 64], ddof=1)[0, 1])
true_se_cov = float(gp.squared_exponential(0.0, 64 * dt_se, ell=1.0))
assert min_embed_failed, "Unpadded squared-exponential on [0, 4] has negative circulant eigenvalues"
assert abs(emp_se_cov - true_se_cov) < 0.03

print(
    f"Squared-exponential Cholesky watch-out (n=256, ell=1.0): unjittered failed = {cholesky_failed}, "
    f"cond(K) = {chol_se['cond']:.2e}, auto-jitter = {chol_se['jitter']:.1e}"
)
print(
    f"Circulant embedding watch-out: pad=0 failed = {min_embed_failed}; pad=384 embedding size = {ce_se_ok['embedding_size']}, "
    f"lag-64 sample cov = {emp_se_cov:.4f} (exact {true_se_cov:.4f})"
)

# %% [markdown]
# ### Numerical Watch-Outs
#
# 1. **Super-exponential ill-conditioning of smooth Gram matrices**: On $n = 256$ points over four correlation lengths, `gp.squared_exponential` reaches $\kappa(K) > 10^{18}$; floating-point rounding turns tiny positive eigenvalues negative and crashes `np.linalg.cholesky`. `gp.sample_cholesky` rescues factorisation with diagonal jitter, whereas **padded circulant embedding** samples the exact unjittered stationary covariance in $\mathcal{O}(m \log m)$ time.
# 2. **Checking circulant eigenvalues before taking square roots**: On a window comparable to $\ell$, reflecting a smooth autocovariance creates a derivative cusp at the wrap-around midpoint that produces negative Fourier eigenvalues. Always check $\min_k \lambda_k \ge -10^{-10} \max_k \lambda_k$ (and increase `pad` so $c_{n - 1 + \text{pad}} \approx 0$ before reflection) rather than silently clamping large negative eigenvalues to zero.
# 3. **Including $p = 0$ and residual degrees-of-freedom adjustment in ARMA diagnostics**: Omitting $p = 0$ forces every white-noise sequence to fit at least an $\text{AR}(1)$, and testing $\text{AR}(p)$ residuals with `ts.ljung_box(resid, lags=K)` without passing `fitted_params=p` uses $\chi^2_K$ instead of $\chi^2_{K - p}$, biasing residual whiteness p-values upward.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# We build two 4-panel (`2 x 2`) figures covering continuous-domain Gaussian processes and discrete-time stationary $\text{ARMA}$ analysis:
#
# 1. Sample-path smoothness across kernels, Gram-matrix condition-number growth, Davies–Harte fractional Brownian motion with aggregated-variance Hurst recovery, and marginal-likelihood-tuned GP regression.
# 2. $\text{ARMA}(2, 1)$ sample versus theoretical ACF and Durbin–Levinson PACF, Welch averaged spectral estimation versus the inconsistent raw periodogram, and AIC/BIC order selection paired with Ljung–Box residual diagnostics.

# %%
# --- Figure 1: GP smoothness, covariance conditioning, fBM long memory, and kriging ---
fig, axes = figure(2, 2, width=6.8, height=5.4)

# (a) Sample paths of Exponential (OU), Matern 3/2, and Squared Exponential (vertically offset for clarity)
ax = axes[0, 0]
t_gp = np.linspace(0.0, 5.0, 300)
specs = [
    ("Exponential ($C^0$)", gp.exponential, -2.8, COLORS["cobalt"]),
    ("Matérn 3/2 ($C^1$)", gp.matern32, 0.0, COLORS["indigo"]),
    ("Squared exp. ($C^\\infty$)", gp.squared_exponential, 2.8, COLORS["carmine"]),
]
for label_k, kern, offset, col in specs:
    path_k = gp.sample_cholesky(kern, t_gp, 1, R(31), ell=0.85)["X"][0]
    ax.plot(t_gp, path_k + offset, "-", color=col, lw=1.3, label=label_k)
    ax.axhline(offset, color="#888888", ls=":", lw=0.6)
ax.set_xlabel("Coordinate $t$ (time or length)")
ax.set_ylabel("Offset GP realisation $X_t$")
ax.set_ylim(-5.2, 5.6)
ax.legend(loc="upper right", fontsize=7.5)
panel_label(ax, "(a)")

# (b) Condition number kappa(K) vs grid density n on [0, 5]
ax = axes[0, 1]
n_cond_grid = [25, 50, 100, 150, 220, 300]
for label_k, kern, col, mk in (
    ("Exponential", gp.exponential, COLORS["cobalt"], "o-"),
    ("Matérn 3/2", gp.matern32, COLORS["cerulean"], "s-"),
    ("Matérn 5/2", gp.matern52, COLORS["coral"], "^-"),
    ("Squared exp.", gp.squared_exponential, COLORS["carmine"], "d-"),
):
    conds = [float(np.linalg.cond(gp.cov_matrix(kern, np.linspace(0.0, 5.0, n_g), ell=1.0))) for n_g in n_cond_grid]
    ax.semilogy(n_cond_grid, conds, mk, color=col, ms=4.2, label=label_k)
ax.axhline(1.0 / np.finfo(float).eps, color="#555555", ls="--", lw=0.9, label=r"$\epsilon_{\mathrm{mach}}^{-1}$ ceiling")
ax.set_xlabel("Grid points $n$ on $[0, 5]$")
ax.set_ylabel(r"Condition number $\kappa(K)$")
ax.legend(loc="center right", fontsize=7.3)
panel_label(ax, "(b)")

# (c) Fractional Brownian motion block-mean variance scaling via Davies-Harte
ax = axes[1, 0]
for H_val, col, mk in ((0.25, COLORS["cobalt"], "o-"), (0.50, COLORS["indigo"], "s-"), (0.80, COLORS["carmine"], "^-")):
    fgn_inc = np.diff(gp.fbm_davies_harte(2**15, H_val, 1.0, 1, R(int(100 * H_val)))[0])
    est_h = gp.hurst_aggregated_variance(fgn_inc)
    assert abs(est_h["H"] - H_val) < 0.05
    ax.loglog(
        est_h["block_sizes"],
        est_h["variances"],
        mk,
        color=col,
        ms=3.8,
        label=rf"$H = {H_val:.2f}$ ($\hat{{H}} = {est_h['H']:.2f}$)",
    )
slope_triangle(ax, 12.0, 1.2e-3, -1.0, width_decades=0.55, label="slope -1", above=False)
ax.set_xlabel("Aggregation block size $m$")
ax.set_ylabel(r"Block-mean variance $\operatorname{Var}(\bar{X}^{(m)})$")
ax.set_ylim(5e-10, 4e-2)
ax.legend(loc="upper right", fontsize=7.4)
panel_label(ax, "(c)", x=0.04, y=0.22)

# (d) Exact noise-corrupted GP conditioning with marginal-likelihood length-scale selection
ax = axes[1, 1]
rng_gp = R(88)
t_obs = np.sort(rng_gp.uniform(0.4, 9.6, 14))
f_truth = lambda z: np.sin(0.9 * z) + 0.35 * np.cos(2.7 * z)
noise_sd = 0.12
y_obs = f_truth(t_obs) + noise_sd * rng_gp.standard_normal(len(t_obs))
t_query = np.linspace(0.0, 10.0, 250)

ell_candidates = np.linspace(0.3, 3.0, 28)
fits_gp = [
    (float(el), gp.condition(gp.matern52, t_obs, y_obs, t_query, noise_var=noise_sd**2, ell=float(el)))
    for el in ell_candidates
]
best_ell, post_gp = max(fits_gp, key=lambda item: item[1]["log_marginal_likelihood"])
assert 0.6 < best_ell < 1.8
interior_mask = (t_query >= t_obs[0]) & (t_query <= t_obs[-1])
rmse_gp = float(np.sqrt(np.mean((post_gp["mean"][interior_mask] - f_truth(t_query[interior_mask])) ** 2)))
assert rmse_gp < 0.22

ax.fill_between(
    t_query,
    post_gp["mean"] - 2.0 * post_gp["std"],
    post_gp["mean"] + 2.0 * post_gp["std"],
    color=COLORS["ice"],
    label=r"Posterior $\pm 2\sigma$",
)
ax.plot(t_query, f_truth(t_query), "--", color="#444444", lw=1.2, label="True signal $f(t)$")
ax.plot(t_query, post_gp["mean"], "-", color=COLORS["cobalt"], lw=1.6, label=rf"GP mean ($\ell^{{\ast}} = {best_ell:.2f}$)")
ax.plot(t_obs, y_obs, "o", color=COLORS["carmine"], ms=4.5, label="Noisy observations")
ax.set_xlabel("Input coordinate $t$ (s)")
ax.set_ylabel("Response $y$ (signal units)")
ax.legend(loc="lower left", fontsize=7.3)
panel_label(ax, "(d)", x=0.86, y=0.95)

show_figure(fig, "ch17_gp_smoothness_and_kriging")

# %%
# --- Figure 2: Causal ARMA(2, 1) ACF, Durbin-Levinson PACF, Welch PSD, and AR order diagnostics ---
phi_true, theta_true = [0.60, -0.30], [0.45]
assert ts.is_causal(phi_true) and ts.is_invertible(theta_true)

n_ts = 3000
x_arma = ts.simulate_arma(phi_true, theta_true, n_ts, R(91))
max_lag = 16
lags = np.arange(max_lag + 1)
acf_emp = ts.sample_acf(x_arma, max_lag)
acf_th = ts.arma_acf(phi_true, theta_true, max_lag)
pacf_emp = ts.sample_pacf(x_arma, max_lag)
pacf_th = ts.durbin_levinson(ts.arma_acov(phi_true, theta_true, max_lag))["pacf"]
wn_band = ts.acf_bands(n_ts)

assert float(np.max(np.abs(acf_emp - acf_th))) < 0.06
assert float(np.max(np.abs(pacf_emp - pacf_th))) < 0.06

sel_aic = ts.select_ar_order(x_arma, 10, criterion="aic")
sel_bic = ts.select_ar_order(x_arma, 10, criterion="bic")
lb_pvals = []
for p_cand in range(1, 11):
    fit_p = ts.ar_least_squares(x_arma[10 - p_cand :], p_cand)
    lb_pvals.append(ts.ljung_box(fit_p["residuals"], lags=20, fitted_params=p_cand)["p_value"])

assert lb_pvals[1] < 0.01, "Pure AR(2) misses the MA(1) tail and must be rejected by Ljung-Box"
assert lb_pvals[sel_aic["p"] - 1] > 0.10, "AIC-selected AR order must leave white residuals"

fig, axes = figure(2, 2, width=6.8, height=5.4)

# (a) Sample vs theoretical ACF
ax = axes[0, 0]
ax.axhspan(-wn_band, wn_band, color=COLORS["ice"], label="95% white-noise band")
ax.axhline(0.0, color="#555555", lw=0.8)
ax.vlines(lags, 0.0, acf_emp, color=COLORS["cobalt"], lw=1.6, label="Sample ACF")
ax.plot(lags, acf_th, "o", color=COLORS["carmine"], ms=4.2, label="Exact ARMA(2,1) ACF")
ax.set_xlabel("Lag $k$ (samples)")
ax.set_ylabel(r"Autocorrelation $\rho(k)$")
ax.set_ylim(-0.35, 1.08)
ax.legend(loc="upper right", fontsize=7.4)
panel_label(ax, "(a)", x=0.86, y=0.22)

# (b) Sample vs theoretical Durbin-Levinson PACF
ax = axes[0, 1]
ax.axhspan(-wn_band, wn_band, color=COLORS["ice"], label="95% white-noise band")
ax.axhline(0.0, color="#555555", lw=0.8)
ax.vlines(lags, 0.0, pacf_emp, color=COLORS["indigo"], lw=1.6, label="Sample PACF")
ax.plot(lags, pacf_th, "s", color=COLORS["carmine"], ms=4.0, label="Durbin–Levinson PACF")
ax.set_xlabel("Lag $k$ (samples)")
ax.set_ylabel(r"Partial autocorrelation $\phi_{kk}$")
ax.set_ylim(-0.55, 1.08)
ax.legend(loc="upper right", fontsize=7.4)
panel_label(ax, "(b)", x=0.86, y=0.22)

# (c) Raw periodogram vs Welch Hann-averaged PSD vs exact ARMA spectrum
ax = axes[1, 0]
pgram = ts.periodogram(x_arma, dt=1.0)
w_psd = ts.welch(x_arma, segment=256, dt=1.0, overlap=0.5)
f_grid = np.linspace(0.0, 0.5, 300)
s_true = ts.arma_spectrum(phi_true, theta_true, f_grid, sigma=1.0, dt=1.0)

ax.semilogy(pgram["f"][1:], pgram["psd"][1:], "-", color=COLORS["sky"], lw=0.7, alpha=0.8, label="Raw periodogram")
ax.semilogy(w_psd["f"], w_psd["psd"], "-", color=COLORS["cobalt"], lw=1.6, label=f"Welch ({w_psd['segments']} segments)")
ax.semilogy(f_grid, s_true, "--", color=COLORS["carmine"], lw=1.5, label="Exact ARMA PSD")
ax.set_xlabel("Frequency $f$ (cycles / sample)")
ax.set_ylabel(r"One-sided PSD $S(f)$ ($\mathrm{state}^2$ / Hz)")
ax.set_ylim(1e-2, 4e1)
ax.legend(loc="lower left", fontsize=7.4)
panel_label(ax, "(c)", x=0.86, y=0.95)

# (d) Relative AIC/BIC across p = 0..10 and Ljung-Box residual whiteness p-values
ax = axes[1, 1]
orders = sel_aic["orders"]
daic = sel_aic["aic"] - np.min(sel_aic["aic"])
dbic = sel_bic["bic"] - np.min(sel_bic["bic"])
ax.plot(orders, daic, "o-", color=COLORS["cobalt"], ms=4.2, label=rf"$\Delta\mathrm{{AIC}}$ ($\hat{{p}} = {sel_aic['p']}$)")
ax.plot(orders, dbic, "s--", color=COLORS["carmine"], ms=4.0, label=rf"$\Delta\mathrm{{BIC}}$ ($\hat{{p}} = {sel_bic['p']}$)")
ax.set_xlabel("Candidate AR order $p$")
ax.set_ylabel(r"Criterion excess $\Delta\mathrm{IC}(p)$")
ax.set_ylim(-15.0, 320.0)
ax.legend(loc="upper right", fontsize=7.6)
panel_label(ax, "(d)")

table(
    [(p_c, daic[p_c], dbic[p_c], lb_pvals[p_c - 1]) for p_c in (1, 2, 3, 4, 5, 6)],
    ["AR order p", "Delta AIC", "Delta BIC", "Residual Ljung-Box p (K=20)"],
)

show_figure(fig, "ch17_arma_identification_and_spectra")

# %% [markdown]
# ### How to Read the Figures
#
# - **Figure `ch17_gp_smoothness_and_kriging` (Tier 1 & Tier 2 — Kernel Smoothness, Scaling, and Synthetic Recovery)**:
#   - Panel **(a)** compares unit-variance trajectories with $\ell = 0.85$ across three smoothness classes: exponential paths exhibit Brownian roughness at fine scales, Matérn $3/2$ paths have continuous slopes, and squared-exponential paths are infinitely smooth.
#   - Panel **(b)** explains the numerical consequence: on $[0, 5]$, $\kappa(K)$ grows algebraically for Exponential and Matérn kernels ( $\mathcal{O}(n^2)$, $\mathcal{O}(n^4)$, $\mathcal{O}(n^6)$ ) but crosses $\epsilon_{\text{mach}}^{-1} \approx 4.5 \times 10^{15}$ by $n = 100$ for the squared-exponential kernel.
#   - Panel **(c)** applies aggregated-variance scaling (`gp.hurst_aggregated_variance`) to Davies–Harte fractional Gaussian noise of length $2^{15}$: anti-persistent increments ( $H = 0.25$ ) decay faster than $m^{-1}$, standard Brownian increments ( $H = 0.50$ ) follow slope $-1$, and long-memory increments ( $H = 0.80$ ) decay slowly as $m^{-0.40}$.
#   - Panel **(d)** demonstrates synthetic recovery (`gp.condition`) of a noisy two-frequency signal from $14$ observations: maximising the exact log marginal likelihood selects $\ell^{\ast} \approx 1.0$, yielding calibrated $\pm 2\sigma$ uncertainty bands that tighten at observed points and widen smoothly in data gaps.
# - **Figure `ch17_arma_identification_and_spectra` (Tier 1 & Tier 2 — ARMA Identification and Spectral Consistency)**:
#   - Panels **(a)** and **(b)** overlay sample ACF and Durbin–Levinson PACF stems ( $n = 3000$ ) against exact `ts.arma_acf` and `ts.durbin_levinson` markers. Because $\theta_1 = 0.45 \neq 0$, the PACF does not cut off at lag $2$ but decays geometrically in alternating sign.
#   - Panel **(c)** shows why the raw periodogram (pale sky curve) fluctuates across two orders of magnitude around the true spectrum `ts.arma_spectrum`, whereas Welch's 50%-overlapped Hann periodogram tracks the exact resonant peak and high-frequency roll-off smoothly.
#   - Panel **(d)** plots $\Delta\text{AIC}(p)$ and $\Delta\text{BIC}(p)$ across $p = 0, \dots, 10$ ( including white noise $p = 0$, which suffers $\Delta\text{IC} > 1000$ ). Pure $\text{AR}(2)$ fails the Ljung–Box residual test ( $p < 10^{-3}$ ), whereas the higher-order $\text{AR}$ approximation chosen by AIC/BIC captures the invertible $\text{MA}(1)$ geometrically decaying weights and leaves white residuals ( $p > 0.30$ ).

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
#
# - Sample-path differentiability of a stationary GP is set by covariance derivatives at lag zero; higher smoothness accelerates Gram-matrix eigenvalue decay and makes Cholesky factorisation ill-conditioned without jitter.
# - Wood–Chan FFT circulant embedding samples exact stationary GPs (and fractional Brownian motion via Davies–Harte) in $\mathcal{O}(n \log n)$ operations whenever the circulant eigenvalues are non-negative, using zero-padding when needed on smooth kernels.
# - Exact Gaussian conditioning (`gp.condition`) delivers closed-form posterior means, posterior variances, and log marginal likelihoods in $\mathcal{O}(n_{\text{obs}}^3)$ Cholesky work.
# - Durbin–Levinson computes all partial autocorrelations $\phi_{kk}$ in $\mathcal{O}(p^2)$ time; AIC is minimax prediction-optimal for infinite-order processes whereas BIC is order-consistent for finite-order $\text{AR}(p^{\ast})$ models; and Welch segment averaging cures periodogram inconsistency.
#
# ### Self-Check Questions
#
# 1. **Why does one complex FFT in Wood–Chan circulant embedding generate two independent real Gaussian paths?**
#    *Answer:* When independent standard normal vectors $\mathbf{U}, \mathbf{V} \sim \mathcal{N}(\mathbf{0}, I_m)$ form $\mathbf{Z} = \mathbf{U} + i \mathbf{V}$, circular symmetry $\mathbb{E}[\mathbf{Z} \mathbf{Z}^{\top}] = 0$ and $\mathbb{E}[\mathbf{Z} \mathbf{Z}^{\ast}] = 2 I_m$ ensure that the real and imaginary parts of $\mathbf{Y} = F \operatorname{diag}(\sqrt{\boldsymbol{\lambda} / m}) \mathbf{Z}$ have identical covariance $C_{\text{circ}}$ and zero cross-covariance $\mathbb{E}[\operatorname{Re}(\mathbf{Y}) \operatorname{Im}(\mathbf{Y})^{\top}] = 0$.
# 2. **Why is the biased divisor $1 / n$ used in `ts.sample_acf` instead of the unbiased divisor $1 / (n - k)$?**
#    *Answer:* Dividing by $n$ guarantees that the sample autocovariance matrix $\hat{\Gamma}_p$ is symmetric positive-semidefinite for every sample and every lag $p < n$ (being proportional to a Gram matrix of zero-padded data), preventing Durbin–Levinson prediction variances $v_k = v_{k-1}(1 - \hat{\phi}_{kk}^2)$ from turning negative or producing $\lvert \hat{\phi}_{kk} \rvert > 1$.
# 3. **What trade-off governs the segment length $M$ in Welch's spectral estimator `ts.welch`?**
#    *Answer:* Decreasing $M$ increases the number of segments $\approx 2 n / M$ (for $50\%$ overlap) and lowers estimator variance proportionally to $M / n$, but widens the main lobe of the Hann spectral window to $\Delta f \approx 1 / (M \Delta t)$, smearing narrow spectral peaks (the bias–variance resolution trade-off).

# %% [markdown]
# ## 6. Exercises
#
# 1. **AR order selection including $p = 0$ — AIC versus BIC consistency (Shibata 1976)**: Verify that `ts.select_ar_order(x, p_max=8)` evaluates all candidate orders $p \in \{0, 1, \dots, 8\}$ on a common effective sample. Across $300$ independent replications each of (a) Gaussian white noise ( $p^{\ast} = 0$, $n = 600$ ) and (b) a causal $\text{AR}(2)$ process ( $\phi = [0.65, -0.35]$, $p^{\ast} = 2$, $n = 600$ ), tabulate $\mathbb{P}(\hat{p} = p^{\ast})$ and $\mathbb{P}(\hat{p} > p^{\ast})$ for `criterion="aic"` and `criterion="bic"`, and explain the asymptotic contrast between Shibata's minimax prediction optimality (AIC) and Schwarz's order consistency (BIC).
# 2. **Circulant embedding from scratch and Matérn $5/2$ variogram verification**: Implement Wood–Chan FFT circulant embedding from scratch, verify its sample covariance across $10{,}000$ exponential paths against `gp.exponential`, and simulate $32$ realisations of a Matérn $5/2$ process ( $\ell = 2.0$ ) on $2^{14}$ points of $[0, 100]$ (`gp.circulant_embedding`). Compare the empirical variogram (`gp.empirical_variogram`) against $1 - C_{5/2}(h)$, and contrast eigenvalue positivity on $[0, 100]$ against a short domain $[0, 6]$ where `pad > 0` is required.
# 3. **Uncorrelated returns versus autocorrelated squared returns in `prices.csv`**: Apply `ts.select_ar_order` ( including $p = 0$ ) and `ts.ljung_box` ( $K = 20$ lags ) to the daily log-returns $r_t$ and centred squared returns $(r_t - \bar{r})^2$ of `prices.csv` over the full record and separately within Days `0..999` and Days `1000..1499`. Show how the Day-1000 volatility regime shift creates strong apparent long-range autocorrelation in pooled squared returns while intra-regime squared returns remain white.
#
# [Worked Solutions · 17](../solutions/17_solutions.ipynb)
