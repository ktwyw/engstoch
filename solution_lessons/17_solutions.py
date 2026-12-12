# %% [markdown]
# # Solutions · 17 — Gaussian Processes and Stationary Time Series
#
# Worked solutions to the exercises in [Chapter 17](../notebooks/17_gaussian_processes_and_time_series.ipynb).

# %% [markdown]
# ## Exercise 1
#
# **Problem restatement**: Verify that `ts.select_ar_order(x, p_max=8)` evaluates all candidate orders $p \in \{0, 1, \dots, 8\}$ on a common effective sample. Across $300$ independent replications each of (a) Gaussian white noise ( $p^{\ast} = 0$, $n = 600$ ) and (b) a causal $\text{AR}(2)$ process ( $\phi = [0.65, -0.35]$, $p^{\ast} = 2$, $n = 600$ ), tabulate $\mathbb{P}(\hat{p} = p^{\ast})$ and $\mathbb{P}(\hat{p} > p^{\ast})$ for `criterion="aic"` and `criterion="bic"`, and explain the asymptotic contrast between Shibata's minimax prediction optimality (AIC) and Schwarz's order consistency (BIC).

# %%
from engstoch import datasets
from engstoch import gaussian as gp
from engstoch import timeseries as ts

p_max_1 = 8
n_obs_1 = 600
n_reps_1 = 300

# Verify explicitly that p = 0 is included in select_ar_order
probe = ts.select_ar_order(R(1).standard_normal(100), p_max_1)
assert probe["orders"].tolist() == list(range(0, p_max_1 + 1)), "select_ar_order must include p = 0"

counts_ar2_aic = np.zeros(p_max_1 + 1, dtype=int)
counts_ar2_bic = np.zeros(p_max_1 + 1, dtype=int)
sel_rows = []

for label_m, phi_m, p_true, seed_base in (
    ("White noise (p* = 0)", [], 0, 1000),
    ("Causal AR(2) (p* = 2)", [0.65, -0.35], 2, 2000),
):
    p_aic_list, p_bic_list = [], []
    for rep in range(n_reps_1):
        x_rep = ts.simulate_arma(phi_m, [], n_obs_1, R(seed_base + rep))
        sa = ts.select_ar_order(x_rep, p_max_1, criterion="aic")
        sb = ts.select_ar_order(x_rep, p_max_1, criterion="bic")
        p_aic_list.append(sa["p"])
        p_bic_list.append(sb["p"])
        if p_true == 2:
            counts_ar2_aic[sa["p"]] += 1
            counts_ar2_bic[sb["p"]] += 1
    pa = np.array(p_aic_list)
    pb = np.array(p_bic_list)
    aic_hit = float(np.mean(pa == p_true))
    aic_over = float(np.mean(pa > p_true))
    bic_hit = float(np.mean(pb == p_true))
    bic_over = float(np.mean(pb > p_true))
    assert bic_hit > 0.94, f"BIC must recover true order p*={p_true} in >94% of runs"
    assert aic_over > bic_over + 0.10, "AIC must exhibit higher asymptotic overfitting rate than BIC"
    sel_rows.append((label_m, aic_hit, aic_over, bic_hit, bic_over))

table(
    sel_rows,
    ["Generating process", "AIC P(p_hat == p*)", "AIC P(p_hat > p*)", "BIC P(p_hat == p*)", "BIC P(p_hat > p*)"],
)

# %% [markdown]
# **Interpretation**: Including $p = 0$ (`ar_least_squares(x, 0)`) is essential so a white-noise sequence is not forced into a spurious $\text{AR}(1)$ fit. Under a true finite-order $\text{AR}(p^{\ast})$, adding $k$ redundant lags reduces $n_{\text{eff}} \ln \hat{\sigma}^2$ by an asymptotic $\chi^2_k$ random variable. Because AIC penalises complexity by $2 k$, $\mathbb{P}(\chi^2_1 > 2) \approx 0.157$ at $k = 1$ ( and cumulative random-walk excursions up to $p_{\max} = 8$ give $\mathbb{P}(\hat{p}_{\text{AIC}} > p^{\ast}) \approx 0.25$ – $0.30$ even as $n \to \infty$ ). As Shibata (1976) proved, this non-vanishing overfitting penalty makes AIC asymptotically minimax optimal for one-step mean-square prediction on infinite-order $\text{AR}(\infty)$ processes ( such as invertible $\text{ARMA}(p, q)$ approximations ), whereas BIC replaces $2$ with $\ln n_{\text{eff}} \to \infty$ (Schwarz 1978) and recovers the true finite order $p^{\ast}$ with probability tending to $1$.

# %% [markdown]
# ## Exercise 2
#
# **Problem restatement**: Implement Wood–Chan FFT circulant embedding from scratch, verify its sample covariance across $10{,}000$ exponential paths against `gp.exponential`, and simulate $32$ realisations of a Matérn $5/2$ process ( $\ell = 2.0$ ) on $2^{14}$ points of $[0, 100]$ (`gp.circulant_embedding`). Compare the empirical variogram (`gp.empirical_variogram`) against $1 - C_{5/2}(h)$, and contrast eigenvalue positivity on $[0, 100]$ against a short domain $[0, 6]$ where `pad > 0` is required.

# %%
def wood_chan_scratch(acov: np.ndarray, n_paths: int, seed: int) -> np.ndarray:
    """Pure-NumPy Wood-Chan circulant embedding generating two real paths per complex FFT."""
    c = np.asarray(acov, float)
    n_out = len(c)
    row = np.r_[c, c[-2:0:-1]]
    m = len(row)
    lam = np.fft.fft(row).real
    if float(np.min(lam)) < -1e-10 * float(np.max(lam)):
        raise ValueError(f"Non-PSD circulant embedding (min eig = {np.min(lam):.3e})")
    lam = np.maximum(lam, 0.0)
    g = R(seed)
    n_fft = (n_paths + 1) // 2
    z = g.standard_normal((n_fft, m)) + 1j * g.standard_normal((n_fft, m))
    y = np.fft.fft(np.sqrt(lam / m) * z, axis=1)
    return np.vstack([y.real[:, :n_out], y.imag[:, :n_out]])[:n_paths]


t_exp = np.arange(200) * 0.05
X_exp = wood_chan_scratch(gp.exponential(0.0, t_exp, ell=0.5), 10_000, seed=172)
cov_check_rows = []
for idx_lag in (0, 5, 20, 50):
    c_emp = float(np.cov(X_exp[:, 0], X_exp[:, idx_lag], ddof=1)[0, 1]) if idx_lag > 0 else float(X_exp[:, 0].var(ddof=1))
    c_th = float(gp.exponential(0.0, t_exp[idx_lag], ell=0.5))
    assert abs(c_emp - c_th) < 0.025
    cov_check_rows.append((t_exp[idx_lag], c_th, c_emp, c_emp - c_th))

print("From-scratch circulant embedding covariance check (10,000 exponential paths):")
table(cov_check_rows, ["Lag h", "Exact exp(-h/ell)", "Sample covariance", "Difference"])

# Matern 5/2 on [0, 100] (50 correlation lengths -> minimal embedding valid with pad = 0)
n_m52, L_long, ell_m52 = 2**14, 100.0, 2.0
dt_long = L_long / n_m52
acov_long = gp.matern52(0.0, np.arange(n_m52) * dt_long, ell=ell_m52)
ce_long = gp.circulant_embedding(acov_long, 32, R(173), pad=0)
vg_emp = gp.empirical_variogram(ce_long["X"], 1600)
lags_vg = np.arange(1601) * dt_long
vg_true = 1.0 - gp.matern52(0.0, lags_vg, ell=ell_m52)
assert float(np.max(np.abs(vg_emp[:600] - vg_true[:600]))) < 0.08

# Contrast with short domain [0, 6] (only 3 correlation lengths -> pad = 0 fails, pad = 512 succeeds)
n_short = 256
dt_short = 6.0 / n_short
short_unpadded_failed = False
try:
    gp.circulant_embedding(gp.matern52(0.0, np.arange(n_short) * dt_short, ell=ell_m52), 4, R(174), pad=0)
except ValueError:
    short_unpadded_failed = True
ce_short_padded = gp.circulant_embedding(
    gp.matern52(0.0, np.arange(n_short + 512) * dt_short, ell=ell_m52), 4, R(174), pad=512
)
assert short_unpadded_failed and ce_short_padded["X"].shape == (4, n_short)
print(
    f"\nMatérn 5/2 embedding check: [0, 100] pad=0 min eig = {ce_long['eigenvalues'].min():.3e} (valid); "
    f"[0, 6] pad=0 failed = {short_unpadded_failed}, pad=512 valid (m = {ce_short_padded['embedding_size']})"
)

# Publication figure combining Exercise 1 (AIC vs BIC histograms) and Exercise 2 (Matern 5/2 variogram)
fig, axes = figure(1, 2, width=6.8, height=3.0)

ax = axes[0]
ord_x = np.arange(p_max_1 + 1)
w_bar = 0.36
ax.bar(ord_x - 0.5 * w_bar, counts_ar2_aic / n_reps_1, width=w_bar, color=COLORS["cerulean"], label="AIC selection")
ax.bar(ord_x + 0.5 * w_bar, counts_ar2_bic / n_reps_1, width=w_bar, color=COLORS["carmine"], label="BIC selection")
ax.axvline(2.0, color="#444444", ls=":", lw=1.0, label=r"True order $p^{\ast} = 2$")
ax.set_xlabel(r"Selected AR order $\hat{p}$")
ax.set_ylabel("Empirical selection probability")
ax.set_xticks(ord_x)
ax.set_ylim(0.0, 1.08)
ax.legend(loc="upper right", fontsize=7.6)
panel_label(ax, "(a)")

ax = axes[1]
ax.plot(lags_vg, vg_emp, "-", color=COLORS["cobalt"], lw=1.6, label="Empirical variogram (32 paths)")
ax.plot(lags_vg, vg_true, "--", color=COLORS["carmine"], lw=1.5, label=r"Exact $1 - C_{5/2}(h)$")
ax.axhline(1.0, color="#666666", ls=":", lw=0.9, label="Sill variance $1.0$")
ax.set_xlabel("Spatial lag $h$ (length units)")
ax.set_ylabel(r"Semivariogram $\gamma(h)$ ($\mathrm{state}^2$)")
ax.set_ylim(0.0, 1.25)
ax.legend(loc="lower right", fontsize=7.6)
panel_label(ax, "(b)")

show_figure(fig, "sol17_order_selection_and_variogram")

# %% [markdown]
# **Interpretation**: On $[0, 100]$ with $\ell = 2.0$, the domain spans $50$ correlation lengths so $C_{5/2}(100) \approx 10^{-36}$, making the minimal circulant reflection indistinguishable from the continuum spectral density and keeping every eigenvalue non-negative without padding. On $[0, 6]$ ( $3 \ell$ ), $C_{5/2}(6)$ is still appreciable, so unpadded reflection introduces a curvature kink with negative Fourier modes; padding by $512$ lags extends the window past $18\text{ units}$ and restores exact positive-semidefiniteness.

# %% [markdown]
# ## Exercise 3
#
# **Problem restatement**: Apply `ts.select_ar_order` ( including $p = 0$ ) and `ts.ljung_box` ( $K = 20$ lags ) to the daily log-returns $r_t$ and centred squared returns $(r_t - \bar{r})^2$ of `prices.csv` over the full record and separately within Days `0..999` and Days `1000..1499`. Show how the Day-1000 volatility regime shift creates strong apparent long-range autocorrelation in pooled squared returns while intra-regime squared returns remain white.

# %%
pr_df = pd.read_csv(datasets.path("prices.csv"), comment="#")
lr_all = np.diff(np.log(pr_df["close"].to_numpy(dtype=float)))

diag_rows = []
for seg_name, r_seg in (
    ("Pooled record (0-1499)", lr_all),
    ("Regime 1 (0-999)", lr_all[:1000]),
    ("Regime 2 (1000-1499)", lr_all[1000:]),
):
    sq_seg = (r_seg - r_seg.mean()) ** 2
    lb_r = ts.ljung_box(r_seg, lags=20)["p_value"]
    p_bic_r = ts.select_ar_order(r_seg, 10, criterion="bic")["p"]
    lb_sq = ts.ljung_box(sq_seg, lags=20)["p_value"]
    p_aic_sq = ts.select_ar_order(sq_seg, 10, criterion="aic")["p"]
    p_bic_sq = ts.select_ar_order(sq_seg, 10, criterion="bic")["p"]
    diag_rows.append((seg_name, lb_r, p_bic_r, lb_sq, p_aic_sq, p_bic_sq))

table(
    diag_rows,
    ["Window", "Returns LB p", "Returns BIC p", "Squared LB p", "Squared AIC p", "Squared BIC p"],
)

assert diag_rows[0][1] > 0.10 and diag_rows[0][2] == 0, "Raw log-returns are serially uncorrelated (BIC p = 0)"
assert diag_rows[0][3] < 1e-10 and diag_rows[0][4] >= 4, "Pooled squared returns show strong apparent persistence"
assert diag_rows[1][3] > 0.10 and diag_rows[2][3] > 0.10, "Within each constant-volatility regime, squared returns are white"
assert diag_rows[1][5] == 0 and diag_rows[2][5] == 0, "Within each regime, BIC selects p = 0 on squared returns"

# %% [markdown]
# **Interpretation**: Under geometric Brownian motion with deterministic time-varying volatility $\sigma_t$, returns $r_t = \mu_t \Delta t + \sigma_t \sqrt{\Delta t} Z_t$ have zero linear autocovariance at all nonzero lags ( $\operatorname{Cov}(r_t, r_{t+k}) = 0$ ), so BIC selects $p = 0$ and Ljung–Box accepts whiteness even across the regime break. However, squared centred returns track the local variance level $\sigma_t^2 \Delta t$: shifting $\sigma$ from $0.18$ to $0.35$ after trading day $1000$ shifts the mean of $(r_t - \bar{r})^2$ by nearly a factor of four, inducing spurious positive sample autocorrelation at all lags ( Ljung–Box $p < 10^{-10}$, AIC selecting a long $\text{AR}$ lag polynomial ) that vanishes completely once the structural break is split.
