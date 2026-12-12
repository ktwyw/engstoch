# %% [markdown]
# # 09 · The Poisson Process
#
# Arrivals of service requests, packet bursts, photon detections, equipment shocks, and insurance claims over continuous time or space are governed at baseline by the Poisson point process. Three equivalent probabilistic laws define the homogeneous process — independent Poisson counts over disjoint intervals, independent exponential interarrival gaps, and conditionally uniform arrival epochs given the total count. Extending the constant rate $\lambda$ to a time-varying intensity $\lambda(t)$ produces the non-homogeneous Poisson process (NHPP), simulated exactly via Lewis–Shedler thinning or cumulative-intensity time rescaling, and audited on real operational logs via exact Garwood intervals, conditional-uniformity Kolmogorov–Smirnov tests, and Fisher dispersion diagnostics.
#
# **Prerequisites:** Chapters 01–02 (exponential and Poisson variates, goodness-of-fit tests) · **Estimated Study Time:** 75 minutes
#
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# - **Conceptual and Probabilistic:** Prove the equivalence of increment, gap, and order-statistics characterizations of the homogeneous Poisson process; formulate non-homogeneous thinning and time-rescaling; and derive moments and distributions for split, superposed, compound, and planar spatial Poisson processes.
# - **Algorithmic:** Implement Lewis–Shedler thinning and cumulative-intensity inversion from scratch in pure NumPy, avoiding majorant-clipping bias and inactive-window rejection waste.
# - **Verification and Data Hygiene:** Audit 20 weekdays of service-line arrivals (`call_centre.csv`), retaining zero-duration dropped connections as valid NHPP arrivals while isolating the Day-8 afternoon logging outage and Monday demand surge, and plot full-horizon piecewise-constant intensities across `[8.0, 20.0]` via step functions without boundary truncation.
#
# ### Engineering Motivation
#
# Capacity planning for call centres, emergency departments, and cloud API gateways depends on an accurate half-hourly arrival intensity $\lambda(t)$. Operational telemetry logs inevitably contain two distinct anomalies: (i) *abandoned or dropped connections* (`handle_min == 0.0`), which represent genuine customer arrivals that must be **kept** when estimating $\lambda(t)$ even though they are excluded from service-time fitting, and (ii) *recorder outages* (zero arrivals logged during an active window), which depress estimated afternoon rates and artificially inflate count dispersion unless quarantined.
#
# | Symbol | Meaning | Domain / Units |
# |---|---|---|
# | $N(t), N(A)$ | Cumulative count on $[0, t]$ or point count in Borel set $A$ | Non-negative integers (arrivals or points) |
# | $\lambda, \lambda(t)$ | Constant rate or instantaneous arrival intensity | Non-negative real ( $\mathrm{h}^{-1}$, $\mathrm{s}^{-1}$, or $\mathrm{m}^{-2}$ ) |
# | $\Lambda(t)$ | Cumulative intensity $\int_0^t \lambda(s)\mathrm{d}s = \mathbb{E}[N(t)]$ | Dimensionless expected count |
# | $\lambda_{\max}$ | Majorant bound $\sup_{t \in [t_0, t_1]} \lambda(t)$ for thinning | Positive rate (same units as $\lambda(t)$ ) |
# | $T_k, W_k$ | $k$ -th arrival epoch and interarrival gap $T_k - T_{k-1}$ | Continuous time ( $W_k \stackrel{\mathrm{i.i.d.}}{\sim} \mathrm{Exp}(\lambda)$ for HPP) |
# | $S(t)$ | Compound Poisson aggregate $\sum_{i=1}^{N(t)} Y_i$ | Units of jump size $Y_i$ |
# | $I$ | Fisher index of dispersion $s^2 / \bar{c}$ across $k$ equal windows | Dimensionless, $(k - 1) I \sim \chi^2_{k - 1}$ under Poisson null |
#
# ## 2. Physical Principles and Probabilistic Formulation
#
# ### Three Equivalent Constructions of the Homogeneous Process
#
# For constant rate $\lambda > 0$, the following three specifications define the exact same counting process $(N(t))_{t \ge 0}$ with $N(0) = 0$:
#
# 1. **Stationary Independent Increments:** Counts over disjoint intervals are independent, and for every $0 \le s < t$, $N(t) - N(s) \sim \mathrm{Poisson}\bigl(\lambda(t - s)\bigr)$:
#
#    $$\mathbb{P}\bigl(N(t) - N(s) = k\bigr) = \frac{\bigl(\lambda(t - s)\bigr)^k e^{-\lambda(t - s)}}{\Gamma(k + 1)}, \qquad k = 0, 1, 2, \dots$$
#
# 2. **Memoryless Exponential Gaps:** Interarrival times $W_1, W_2, \dots$ are i.i.d. $\mathrm{Exponential}(\lambda)$ with density $\lambda e^{-\lambda w}$ ( $w \ge 0$ ), arrival epochs $T_k = \sum_{j=1}^k W_j$, and $N(t) = \max\{k \ge 0 : T_k \le t\}$. Memorylessness $\mathbb{P}(W > u + v \mid W > u) = \mathbb{P}(W > v) = e^{-\lambda v}$ ensures the residual wait from any fixed clock epoch remains $\mathrm{Exponential}(\lambda)$.
# 3. **Conditional Order Statistics:** Given $N(T) = n$, the joint density of $(T_1, \dots, T_n)$ on $0 < t_1 < \dots < t_n < T$ equals $\Gamma(n + 1) / T^n$, identical to the order statistics $(U_{(1)}, \dots, U_{(n)})$ of $n$ i.i.d. $\mathrm{Uniform}(0, T)$ variates.
#
# ### Non-Homogeneous Processes: Time Rescaling and Lewis–Shedler Thinning
#
# An integrable intensity $\lambda(t) \ge 0$ defines an NHPP with independent increments $N(b) - N(a) \sim \mathrm{Poisson}\bigl(\Lambda(b) - \Lambda(a)\bigr)$, where $\Lambda(t) = \int_0^t \lambda(s)\mathrm{d}s$. Two exact simulation algorithms follow:
#
# - **Time-Rescaling Theorem (Inversion):** If $0 < E_1 < E_2 < \dots$ are arrivals of a unit-rate HPP on $[0, \Lambda(T)]$, then $T_k = \Lambda^{-1}(E_k)$ are exact NHPP arrivals on $[0, T]$ with zero rejected variates.
# - **Lewis–Shedler Thinning (1979):** Given a finite majorant $\lambda_{\max} \ge \sup_{t \in [t_0, t_1]} \lambda(t)$, generate candidate arrivals $\tilde{T}_j$ from an HPP of rate $\lambda_{\max}$ on $[t_0, t_1]$ and retain each candidate independently with probability $\lambda(\tilde{T}_j) / \lambda_{\max}$. By Poisson marking, the accepted points form an exact NHPP of intensity $\lambda(t)$ with expected acceptance fraction $\int_{t_0}^{t_1} \lambda(s)\mathrm{d}s / \bigl(\lambda_{\max}(t_1 - t_0)\bigr)$.
#
# ### Splitting, Compounding, Spatial Void Laws, and Exact Inference
#
# - **Independent Splitting and Superposition:** Classifying each arrival of a rate $\lambda$ Poisson process independently as type $j \in \{1, \dots, m\}$ with probability $p_j$ ( $\sum_j p_j = 1$ ) yields $m$ *mutually independent* Poisson processes of rates $\lambda p_j$. Conversely, superposing independent Poisson streams sums their intensities.
# - **Compound Poisson Moments:** For $S(t) = \sum_{i=1}^{N(t)} Y_i$ with i.i.d. jumps $Y_i$ independent of $N(t)$, Wald's identity and the law of total variance yield
#
#   $$\mathbb{E}[S(t)] = \lambda t \mathbb{E}[Y], \qquad \operatorname{Var}\bigl(S(t)\bigr) = \lambda t \mathbb{E}[Y]^2 + \lambda t \operatorname{Var}(Y) = \lambda t \mathbb{E}[Y^2].$$
#
# - **Planar Spatial Poisson Process:** With intensity $\lambda$ points per unit area, the count in any region $A$ is $\mathrm{Poisson}(\lambda \lvert A \rvert)$. The distance $D$ from a reference point to its nearest neighbour exceeds $r > 0$ if and only if the disc of area $\pi r^2$ is empty:
#
#   $$F_D(r) = \mathbb{P}(D \le r) = 1 - \exp(-\lambda \pi r^2), \qquad r \ge 0.$$
#
# - **Garwood Exact Interval and Fisher Dispersion:** Observing $N$ events over exposure $T$ yields $\hat{\lambda} = N / T$ and **Garwood's (1936) exact $(1 - \alpha)$ confidence interval** $\bigl[\chi^2_{\alpha/2, 2N} / (2T), \chi^2_{1-\alpha/2, 2N+2} / (2T)\bigr]$ (lower limit $0$ when $N = 0$ ). Across $k$ equal-exposure counts $c_1, \dots, c_k$, the **index of dispersion** $I = s^2 / \bar{c}$ satisfies $(k - 1) I \approx \chi^2_{k - 1}$ under equidispersion; $I \gg 1$ diagnoses unmodelled rate variation or clustering.
# %%
from engstoch import datasets, models
from engstoch import poisson as pp
from engstoch import rngtests as rt


# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# Below we implement both Lewis–Shedler thinning restricted to an active support window $[t_0, t_1]$ and tabulated cumulative-intensity time rescaling in pure NumPy, verifying their count distributions, acceptance efficiency, and Kolmogorov–Smirnov parity against `engstoch.poisson` on `models.call_centre_rate` (active on `[8.0, 20.0]` hours).
# %%
def thinning_window_numpy(intensity_fn, lam_max: float, t_open: float, t_close: float, rng) -> dict:
    """Lewis-Shedler thinning restricted to the active operating window [t_open, t_close]."""
    span = t_close - t_open
    batch = max(32, int(1.15 * lam_max * span) + 16)
    cand_chunks = []
    clock = t_open
    while True:
        gaps = rng.exponential(1.0 / lam_max, size=batch)
        epochs = clock + np.cumsum(gaps)
        cand_chunks.append(epochs[epochs < t_close])
        if epochs[-1] >= t_close:
            break
        clock = float(epochs[-1])
    candidates = np.concatenate(cand_chunks)
    lam_vals = np.asarray(intensity_fn(candidates), dtype=float)
    if np.any(lam_vals > lam_max * (1.0 + 1e-12)) or np.any(lam_vals < -1e-12):
        raise ValueError("Majorant violated: require 0 <= lambda(t) <= lam_max on [t_open, t_close]")
    keep = rng.random(len(candidates)) < (np.clip(lam_vals, 0.0, lam_max) / lam_max)
    return {"times": candidates[keep], "candidates": len(candidates), "acceptance": float(keep.mean())}


def time_rescaling_numpy(intensity_fn, t_open: float, t_close: float, rng, n_grid: int = 4001) -> np.ndarray:
    """NHPP generation via trapezoidal cumulative intensity and inverse linear interpolation."""
    t_grid = np.linspace(t_open, t_close, n_grid)
    y_grid = np.asarray(intensity_fn(t_grid), dtype=float)
    lam_cum = np.r_[0.0, np.cumsum(0.5 * (y_grid[1:] + y_grid[:-1]) * np.diff(t_grid))]
    total_mass = float(lam_cum[-1])
    # Unit-rate HPP on [0, total_mass] via order statistics
    n_events = int(rng.poisson(total_mass))
    unit_epochs = np.sort(rng.random(n_events) * total_mass)
    return np.interp(unit_epochs, lam_cum, t_grid)


lam_cc = models.call_centre_rate
exact_daily_mean = pp.cumulative_intensity(lam_cc, 24.0, 24_001)

n_rep_alg = 1500
cnt_thin = np.array([len(thinning_window_numpy(lam_cc, 160.0, 8.0, 20.0, R(9000 + k))["times"]) for k in range(n_rep_alg)])
cnt_inv = np.array([len(time_rescaling_numpy(lam_cc, 8.0, 20.0, R(12_000 + k))) for k in range(n_rep_alg)])

acc_active = thinning_window_numpy(lam_cc, 160.0, 8.0, 20.0, R(91))["acceptance"]
acc_24h = pp.thinning(lam_cc, 160.0, 24.0, R(91))["acceptance"]

assert abs(float(cnt_thin.mean()) - exact_daily_mean) < 3.5 * math.sqrt(exact_daily_mean / n_rep_alg)
assert abs(float(cnt_inv.mean()) - exact_daily_mean) < 3.5 * math.sqrt(exact_daily_mean / n_rep_alg)
assert abs(float(cnt_thin.var()) / exact_daily_mean - 1.0) < 0.12
assert acc_active > 1.9 * acc_24h

print(
    f"Expected daily calls Lambda = {exact_daily_mean:.2f} | "
    f"Thinning mean = {cnt_thin.mean():.2f}, Inversion mean = {cnt_inv.mean():.2f} | "
    f"Acceptance on [8, 20] = {acc_active:.3f} vs [0, 24] = {acc_24h:.3f}"
)

# %% [markdown]
# > **Numerical and Data-Hygiene Watch-Outs — Majorant Clipping and Cross-Chapter `call_centre.csv` Rules:**
# > 1. **Majorant Violation in Thinning:** Setting $\lambda_{\max} = 120 < \sup_t \lambda(t) \approx 156.9$ clips the morning rush peak unless explicitly guarded (`thinning_window_numpy` and `pp.thinning` raise `ValueError`).
# > 2. **Cross-Chapter `call_centre.csv` Arrival Hygiene (Must Match Chapters 12 and 19):**
# >    - **Keep zero-duration (`handle_min == 0.0`) dropped calls as valid arrivals:** The dataset logs $22{,}182$ calls across 20 weekdays, including **82 dropped connections** with `handle_min == 0.0`. Those 82 calls *did* arrive at the switch and consume arrival capacity; discarding `handle_min == 0.0` belongs strictly to lognormal service-time fitting (Chapters 12 and 19) and biases arrival rates downward if applied here.
# >    - **Quarantine Day 8 (`13:00–14:30` logging outage) and stratify Mondays:** Day 8 (a Wednesday) suffered a 90-minute recorder outage with zero calls logged between `13:00` and `14:30`, while the 4 Mondays carry a $1.15\times$ traffic surge. Leaving Day 8 uncleaned in the Tuesday–Friday baseline inflates the daily-total dispersion index from $1.038$ ( $p = 0.822$ ) to $1.967$ ( $p = 0.028$ ) and depresses the estimated `13:00–14:30` rate by $6.25\%$ while driving per-slot dispersion inside the outage window above $9.0$. Excluding `day == 8` leaves **15 clean Tuesday–Friday days** and **4 Mondays**.
# %%
# 1. Verify majorant violation guard
caught_majorant = False
try:
    pp.thinning(lam_cc, 120.0, 24.0, R(92))
except ValueError:
    caught_majorant = True
assert caught_majorant

# 2. Quantify call_centre.csv arrival hygiene rules
cc_df = pd.read_csv(datasets.path("call_centre.csv"), comment="#")
n_total_calls = len(cc_df)
n_dropped_zero = int((cc_df["handle_min"] == 0.0).sum())
n_day8_outage = int(((cc_df["day"] == 8) & (cc_df["arrival_h"] >= 13.0) & (cc_df["arrival_h"] < 14.5)).sum())

assert n_total_calls == 22_182 and n_dropped_zero == 82 and n_day8_outage == 0

per_day_all = cc_df.groupby(["day", "weekday"]).size().reset_index(name="calls")
tue_fri_dirty16 = per_day_all[per_day_all["weekday"] != "Mon"]["calls"].to_numpy()
tue_fri_clean15 = per_day_all[(per_day_all["weekday"] != "Mon") & (per_day_all["day"] != 8)]["calls"].to_numpy()
mondays_4 = per_day_all[per_day_all["weekday"] == "Mon"]["calls"].to_numpy()

assert len(tue_fri_clean15) == 15 and len(mondays_4) == 4

disp_all20 = pp.dispersion_test(per_day_all["calls"])
disp_dirty16 = pp.dispersion_test(tue_fri_dirty16)
disp_clean15 = pp.dispersion_test(tue_fri_clean15)

edges_half = np.arange(8.0, 20.01, 0.5)
days_dirty16 = [g["arrival_h"].to_numpy() for _, g in cc_df[cc_df["weekday"] != "Mon"].groupby("day")]
days_clean15 = [g["arrival_h"].to_numpy() for _, g in cc_df[(cc_df["weekday"] != "Mon") & (cc_df["day"] != 8)].groupby("day")]
days_mon4 = [g["arrival_h"].to_numpy() for _, g in cc_df[cc_df["weekday"] == "Mon"].groupby("day")]

ie_dirty16 = pp.intensity_estimate(days_dirty16, edges_half)
ie_clean15 = pp.intensity_estimate(days_clean15, edges_half)
ie_mon4 = pp.intensity_estimate(days_mon4, edges_half)

# Check slot 13:00-13:30 (bin index 10) dispersion with vs without Day 8
slot10_dirty = pp.dispersion_test(ie_dirty16["counts"][:, 10])
slot10_clean = pp.dispersion_test(ie_clean15["counts"][:, 10])

hygiene_rows = [
    ["All 20 weekdays (pooled)", 20, float(per_day_all["calls"].mean()), disp_all20["index"], disp_all20["p_value"]],
    ["Tue–Fri uncleaned (incl. Day 8)", 16, float(tue_fri_dirty16.mean()), disp_dirty16["index"], disp_dirty16["p_value"]],
    ["Tue–Fri clean (excl. Day 8, keep h=0)", 15, float(tue_fri_clean15.mean()), disp_clean15["index"], disp_clean15["p_value"]],
    ["Mondays (keep h=0)", 4, float(mondays_4.mean()), pp.dispersion_test(mondays_4)["index"], pp.dispersion_test(mondays_4)["p_value"]],
]
table(hygiene_rows, ["Subset", "Days", "Mean Calls/Day", "Dispersion I", "p-value"], fmt="%.4f")
print(
    f"13:00-13:30 bin: clean rate = {ie_clean15['rate'][10]:.1f}/h (I = {slot10_clean['index']:.2f}, p = {slot10_clean['p_value']:.3f}) "
    f"vs uncleaned = {ie_dirty16['rate'][10]:.1f}/h (I = {slot10_dirty['index']:.2f}, p = {slot10_dirty['p_value']:.2e})"
)

assert disp_all20["p_value"] < 1e-8 and disp_dirty16["p_value"] < 0.05 and disp_clean15["p_value"] > 0.5
assert slot10_dirty["index"] > 4.0 and slot10_clean["p_value"] > 0.1

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# ### Full-Horizon Call-Centre Intensity (`ax.stairs`) and Daily Dispersion Audit
#
# Plotting piecewise-constant bin estimates at bin midpoints `[8.25, ..., 19.75]` visually truncates the opening `[8.0, 8.25]` and closing `[19.75, 20.0]` quarter-hours. Below we use `ax.stairs(rate, edges)` across the **entire `[8.0, 20.0]` horizon** to display the clean 15-day Tuesday–Friday step profile with its $\pm 2 \mathrm{SE}$ uncertainty band alongside the uncleaned 16-day profile (exposing the `13:00–14:30` Day-8 trough) and the exact generating curve `models.call_centre_rate`. Panel **(b)** audits all 20 daily call totals against the theoretical Tuesday–Friday Poisson $95\%$ band $\Lambda \pm 1.96\sqrt{\Lambda}$.
# %%
t_fine = np.linspace(8.0, 20.0, 600)
lo_clean = ie_clean15["rate"] - 2.0 * ie_clean15["std_error"]
hi_clean = ie_clean15["rate"] + 2.0 * ie_clean15["std_error"]

fig, axes = figure(1, 2, width=6.8, height=3.0)

ax = axes[0]
ax.stairs(hi_clean, edges_half, baseline=lo_clean, fill=True, color=COLORS["ice"], label=r"Clean Tue–Fri $\pm 2\,\mathrm{SE}$")
ax.stairs(ie_clean15["rate"], edges_half, baseline=None, color=COLORS["cobalt"], lw=1.7, label="Clean Tue–Fri (15 d)")
ax.stairs(ie_dirty16["rate"], edges_half, baseline=None, color=COLORS["crimson"], ls="--", lw=1.4, label="Uncleaned (16 d, w/ Day 8)")
ax.plot(t_fine, lam_cc(t_fine), ":", color="#222222", lw=1.3, label=r"Generating $\lambda(t)$")
ax.axvspan(13.0, 14.5, color=COLORS["peach"], alpha=0.55, zorder=0)
ax.set_xlim(8.0, 20.0)
ax.set_ylim(25.0, 198.0)
ax.set_xlabel("Time of day $t$ (hours)")
ax.set_ylabel("Arrival intensity (calls / h)")
ax.legend(loc="upper right", fontsize=7.1)
panel_label(ax, "(a)")

ax = axes[1]
day_nums = per_day_all["day"].to_numpy()
day_calls = per_day_all["calls"].to_numpy()
is_mon = (per_day_all["weekday"] == "Mon").to_numpy()
is_d8 = day_nums == 8
is_clean_tf = (~is_mon) & (~is_d8)

band_half = 1.96 * math.sqrt(exact_daily_mean)
ax.axhspan(exact_daily_mean - band_half, exact_daily_mean + band_half, color=COLORS["ice"], label=r"Tue–Fri $\Lambda \pm 1.96\sqrt{\Lambda}$")
ax.axhline(exact_daily_mean, color=COLORS["cobalt"], ls="--", lw=1.1)
ax.axhline(1.15 * exact_daily_mean, color=COLORS["plum"], ls=":", lw=1.2, label=r"Monday $1.15\Lambda$")
ax.plot(day_nums[is_clean_tf], day_calls[is_clean_tf], "o", color=COLORS["cobalt"], ms=5.0, label="Clean Tue–Fri (15 d)")
ax.plot(day_nums[is_mon], day_calls[is_mon], "s", color=COLORS["plum"], ms=5.2, label="Mondays (4 d)")
ax.plot(day_nums[is_d8], day_calls[is_d8], "D", color=COLORS["carmine"], ms=6.0, label="Day 8 (outage)")
ax.set_xlim(0.3, 20.7)
ax.set_ylim(800, 1340)
ax.set_xlabel("Operating day index (day)")
ax.set_ylabel("Total logged arrivals (calls / day)")
ax.legend(loc="lower right", fontsize=7.0)
panel_label(ax, "(b)")

show_figure(fig, "ch09_call_centre_intensity")

# %% [markdown]
# ### HPP Equivalence, Within-Window Uniformity, Garwood CI, Compound Claims, and Spatial Point Patterns
#
# Next we verify the three homogeneous constructions, local half-hour conditional uniformity and Garwood intervals on `call_centre.csv`, independent Poisson splitting, compound Poisson lognormal claims, and the planar nearest-neighbour distance law $F_D(r) = 1 - \exp(-\lambda \pi r^2)$ (contrasting interior reference points against boundary-clipped points).
# %%
# 1. HPP equivalence & memorylessness
rate_h, T_h = 3.0, 2.0
n_hpp_mc = 15_000
cnt_gaps = np.array([len(pp.homogeneous(rate_h, T_h, R(15_000 + k))) for k in range(n_hpp_mc)])
cnt_ord = np.array([len(pp.homogeneous_order_statistics(rate_h, T_h, R(35_000 + k))) for k in range(n_hpp_mc)])
long_gaps = pp.interarrival_gaps(pp.homogeneous(rate_h, 4000.0, R(93)))

assert abs(float(cnt_gaps.mean()) - 6.0) < 0.08 and abs(float(cnt_ord.mean()) - 6.0) < 0.08
assert rt.ks_test(long_gaps, lambda w: 1.0 - np.exp(-rate_h * w))["p_value"] > 0.05
assert abs(float(np.mean(long_gaps[long_gaps > 0.3] > 0.5)) - float(np.mean(long_gaps > 0.2))) < 0.025

# 2. Local half-hour conditional uniformity & Garwood exact 95% CI on Day 3
local_rows = []
for h_start in (9.0, 10.5, 13.0, 17.0):
    sub_t = cc_df[(cc_df["day"] == 3) & (cc_df["arrival_h"] >= h_start) & (cc_df["arrival_h"] < h_start + 0.5)]["arrival_h"].to_numpy() - h_start
    p_unif = pp.uniformity_test(sub_t, 0.5)["p_value"]
    gw = pp.rate_mle(len(sub_t), 0.5, level=0.95)
    true_mid = float(lam_cc(h_start + 0.25))
    local_rows.append([f"{h_start:04.1f}–{h_start + 0.5:04.1f}", len(sub_t), gw["rate"], gw["ci"][0], gw["ci"][1], true_mid, p_unif])

table(local_rows, ["Window (h)", "Calls", "MLE (/h)", "Garwood 2.5%", "Garwood 97.5%", "Model Mid (/h)", "Unif KS p"], fmt="%.3f")
assert all(r[6] > 0.05 for r in local_rows)

# 3. Splitting independence and compound Poisson lognormal risk
split_streams = pp.split(pp.homogeneous(10.0, 2000.0, R(94)), [0.25, 0.75], R(95))
w_edges = np.arange(0.0, 2001.0, 1.0)
c_type1 = pp.counts_in_windows(split_streams[0], w_edges)
c_type2 = pp.counts_in_windows(split_streams[1], w_edges)
assert abs(float(np.corrcoef(c_type1, c_type2)[0, 1])) < 0.05

mu_ln, sig_ln = 1.0, 0.8
ey1 = math.exp(mu_ln + 0.5 * sig_ln**2)
ey2 = math.exp(2.0 * mu_ln + 2.0 * sig_ln**2)
comp_theory = pp.compound_moments(5.0, 10.0, ey1, ey2)
comp_totals = np.array([
    pp.compound(5.0, 10.0, lambda n, r: r.lognormal(mu_ln, sig_ln, n), R(55_000 + k))["total"]
    for k in range(15_000)
])
assert abs(float(comp_totals.mean()) - comp_theory["mean"]) / comp_theory["mean"] < 0.02
assert abs(float(comp_totals.var()) - comp_theory["var"]) / comp_theory["var"] < 0.05

# 4. Planar spatial Poisson nearest-neighbour law: interior buffer vs unbuffered boundary bias
lam_sp = 60.0
W_box, H_box = 2.0, 1.5
# Interior probe points at distance >= 0.35 from boundary across 400 realizations for exact void-law parity
d_interior, d_boundary = [], []
probe_in = np.stack(np.meshgrid(np.linspace(0.4, 1.6, 12), np.linspace(0.4, 1.1, 8)), axis=-1).reshape(-1, 2)
probe_all = np.stack(np.meshgrid(np.linspace(0.0, 2.0, 16), np.linspace(0.0, 1.5, 12)), axis=-1).reshape(-1, 2)
for rep in range(120):
    pts = pp.spatial_rectangle(lam_sp, W_box, H_box, R(75_000 + rep))
    if len(pts) > 0:
        d_in = np.min(np.hypot(probe_in[:, None, 0] - pts[None, :, 0], probe_in[:, None, 1] - pts[None, :, 1]), axis=1)
        d_al = np.min(np.hypot(probe_all[:, None, 0] - pts[None, :, 0], probe_all[:, None, 1] - pts[None, :, 1]), axis=1)
        d_interior.append(d_in)
        d_boundary.append(d_al)
d_interior = np.concatenate(d_interior)
d_boundary = np.concatenate(d_boundary)

r_grid = np.linspace(0.0, 0.25, 100)
cdf_exact = pp.nearest_neighbour_cdf(r_grid, lam_sp)
cdf_int_emp = np.array([np.mean(d_interior <= rv) for rv in r_grid])
cdf_bnd_emp = np.array([np.mean(d_boundary <= rv) for rv in r_grid])

assert np.max(np.abs(cdf_int_emp - cdf_exact)) < 0.02
assert float(cdf_bnd_emp[60]) < float(cdf_exact[60]) - 0.02  # boundary clipping lowers neighbour probability

fig, axes = figure(1, 2, width=6.8, height=3.0)

ax = axes[0]
q995 = float(np.quantile(comp_totals, 0.995))
ax.hist(comp_totals, bins=48, density=True, color=COLORS["ice"], edgecolor=COLORS["cerulean"], lw=0.6, label="MC aggregate $S(10)$")
ax.axvline(comp_theory["mean"], color=COLORS["cobalt"], lw=1.6, label=f"Wald mean $= {comp_theory['mean']:.0f}$")
ax.axvline(q995, color=COLORS["carmine"], ls="--", lw=1.5, label=f"$99.5\\%$ quantile $= {q995:.0f}$")
ax.set_xlim(40, 480)
ax.set_xlabel("Aggregate claim loss $S(10)$ (currency units)")
ax.set_ylabel("Probability density (per unit)")
ax.legend(loc="upper right", fontsize=7.5)
panel_label(ax, "(a)")

ax = axes[1]
ax.plot(r_grid, cdf_exact, "-", color=COLORS["cobalt"], lw=1.8, label=r"Exact $1 - \exp(-\lambda\pi r^2)$")
ax.plot(r_grid[::6], cdf_int_emp[::6], "o", color=COLORS["carmine"], ms=4.6, mfc="white", mew=1.3, label="MC interior probes")
ax.plot(r_grid, cdf_bnd_emp, "--", color=COLORS["coral"], lw=1.4, label="Unbuffered grid (edge bias)")
ax.set_xlim(0.0, 0.25)
ax.set_ylim(0.0, 1.05)
ax.set_xlabel("Search radius $r$ (length units)")
ax.set_ylabel(r"Nearest-neighbour CDF $\mathbb{P}(D \leq r)$")
ax.legend(loc="lower right", fontsize=7.4)
panel_label(ax, "(b)")

show_figure(fig, "ch09_compound_and_spatial")

# %% [markdown]
# ### How to Read the Figures
#
# - **Figure `ch09_call_centre_intensity`:** Panel **(a)** plots full-horizon `[8.0, 20.0]` piecewise-constant rates via `ax.stairs` on `call_centre.csv` (Tier 3), comparing the 15 clean Tuesday–Friday days (solid cobalt step curve and shaded $\pm 2 \mathrm{SE}$ band, retaining all 82 `handle_min == 0` arrivals) against the uncleaned 16-day curve (dashed crimson, depressed inside the shaded `13:00–14:30` Day-8 outage window) and the exact generating rate `models.call_centre_rate` (dotted black, Tier 1). Panel **(b)** plots all 20 daily totals: the 15 clean Tuesday–Friday days fall inside the Poisson $\Lambda \pm 1.96\sqrt{\Lambda}$ band, the 4 Mondays cluster around $1.15 \Lambda$, and Day 8 drops far below the lower band.
# - **Figure `ch09_compound_and_spatial`:** Panel **(a)** shows the right-skewed compound Poisson claim distribution ( $15{,}000$ replications, Tier 3) with exact Wald mean $\lambda t \mathbb{E}[Y] = 187.1$ (Tier 1) and empirical $99.5\%$ solvency level. Panel **(b)** verifies planar nearest-neighbour distances on interior probes (open markers, Tier 3) against the exact void-probability curve $1 - \exp(-\lambda \pi r^2)$ (Tier 1), while the dashed coral curve demonstrates downward edge bias when boundary probes are left unbuffered.
#
# ## 5. Summary and Self-Check Questions
#
# - **Equivalent HPP laws:** Independent $\mathrm{Poisson}(\lambda h)$ increments, i.i.d. $\mathrm{Exponential}(\lambda)$ gaps, and conditionally uniform arrival epochs given $N(T) = n$ describe the same point process.
# - **Exact NHPP generation:** Lewis–Shedler thinning accepts rate $\lambda_{\max}$ candidates with probability $\lambda(t) / \lambda_{\max}$ (requiring $\lambda(t) \le \lambda_{\max}$ everywhere), while cumulative-intensity inversion $T_k = \Lambda^{-1}(E_k)$ transforms unit-rate arrivals with $100\%$ efficiency.
# - **Operational data hygiene:** In `call_centre.csv`, zero-handle dropped calls (`handle_min == 0.0`) are valid NHPP arrivals and must be retained for intensity estimation, whereas Day 8's `13:00–14:30` logging outage and the 4 Mondays must be separated to restore Poisson equidispersion ( $I \approx 1.04$, $p = 0.82$ ), and bin estimates must be rendered across the full `[8.0, 20.0]` support with `ax.stairs`.
#
# ### Self-Check Questions
#
# 1. **Question:** Why must the 82 records with `handle_min == 0.0` in `call_centre.csv` be kept when estimating the arrival intensity $\lambda(t)$, even though Chapters 12 and 19 remove them when fitting lognormal handle times?
#    **Answer:** A dropped connection (`handle_min == 0.0`) is an actual customer call arrival offered to the telephony switch; removing it undercounts true arrival traffic, whereas including a zero service duration in $\ln(\text{handle\_min})$ is undefined and corrupts service-time distribution fitting.
# 2. **Question:** When is cumulative-intensity inversion $T_k = \Lambda^{-1}(E_k)$ preferable to Lewis–Shedler thinning?
#    **Answer:** Whenever $\lambda(t)$ exhibits sharp spikes ( $\lambda_{\max} \gg \bar{\lambda}$ ) or long inactive intervals where $\lambda(t) = 0$: thinning rejects most proposals ( $1 - \bar{\lambda} / \lambda_{\max}$ ), whereas inverting a tabulated or closed-form $\Lambda(t)$ accepts every generated exponential variate.
# 3. **Question:** Why does a compound Poisson sum have variance $\lambda t \mathbb{E}[Y^2]$ rather than $\lambda t \operatorname{Var}(Y)$?
#    **Answer:** Randomness enters through *both* the jump sizes $Y_i$ ( $\mathbb{E}[\operatorname{Var}(S \mid N)] = \lambda t \operatorname{Var}(Y)$ ) and the random count $N(t)$ of jumps ( $\operatorname{Var}(\mathbb{E}[S \mid N]) = (\mathbb{E}[Y])^2 \operatorname{Var}(N) = \lambda t (\mathbb{E}[Y])^2$ ), whose sum is $\lambda t (\operatorname{Var}(Y) + (\mathbb{E}[Y])^2) = \lambda t \mathbb{E}[Y^2]$.
#
# ## 6. Exercises
#
# 1. **Proportional Monday Profile Test on `call_centre.csv`:** Retaining all `handle_min == 0.0` arrivals and excluding `day == 8` from the Tuesday–Friday baseline (15 clean baseline days and 4 Mondays), estimate hourly arrival rates on `[8.0, 20.0]` for Mondays and for Tuesday–Friday. Compute the MLE traffic multiplier $\hat{\alpha}$, perform a Pearson chi-square test of the proportional-profile hypothesis $\lambda_{\mathrm{Mon}}(t) = \alpha \lambda_{\mathrm{Tue-Fri}}(t)$, plot both profiles across the full `[8.0, 20.0]` horizon using `ax.stairs`, and interpret which single hour drives the test statistic.
# 2. **Doubly Stochastic Cox Process Overdispersion:** Simulate 500 days of a Cox (mixed-Poisson) call-centre process in which day $d$ draws a random traffic multiplier $F_d \sim \mathrm{Gamma}(\text{shape } \kappa = 20, \text{ scale } 1 / \kappa)$ ( $\mathbb{E}[F_d] = 1$, $\operatorname{Var}(F_d) = 1 / \kappa$ ) and generates arrivals from intensity $F_d \lambda(t)$ on `[8.0, 20.0]`. Verify the theoretical daily variance-to-mean ratio $1 + \Lambda / \kappa$ against simulation and contrast it with 500 days of a pure NHPP ( $\kappa \to \infty$ ).
# 3. **Implement It Yourself — Exact Root-Finding Time Rescaling:** For $\lambda(t) = 2 + \sin t$ on $[0, 20]$ with analytical cumulative intensity $\Lambda(t) = 2 t + 1 - \cos t$, simulate $3{,}000$ realizations by generating unit-rate arrivals on $[0, \Lambda(20)]$ and inverting $\Lambda(t) = E_k$ via `scipy.optimize.brentq`. Verify that window counts on $[0, 10)$ and $[10, 20)$ match their exact Poisson means and variances and have near-zero sample correlation (independent increments).
#
# [Worked Solutions · 09](../solutions/09_solutions.ipynb)
