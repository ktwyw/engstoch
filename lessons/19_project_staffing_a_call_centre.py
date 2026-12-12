# %% [markdown]
# # 19 · Project: Staffing a Call Centre from Data
#
# This capstone project synthesises the entire textbook on an operational engineering decision: given 20 weekdays of raw telephony logs (`call_centre.csv`), determine the minimum-cost hourly agent schedule $c(h)$ across opening hours `08:00–20:00` that answers at least $80\%$ of incoming calls within $20\text{ s}$ while accounting for non-stationary demand peaks, non-exponential handle times, caller abandonment, and data-logging faults.
#
# ## 1. Learning Objectives and Engineering Context
#
# After completing this chapter, you will be able to:
#
# - **Audit and clean** operational event logs on documented physical grounds — separating arrival-stream faults (Day 8's afternoon logging outage) from service-duration faults (zero-duration dropped connections) without biasing arrival counts.
# - **Estimate and validate** piecewise-constant non-homogeneous Poisson arrival intensities (`poisson.intensity_estimate`, `poisson.dispersion_test`) and non-exponential service-time distributions (`rngtests.ks_test`).
# - **Eliminate** boundary-interpolation drops and closed-hour time-average dilution when coupling empirical arrival profiles to discrete-event queueing simulations (`des.call_centre` with `t_start=8.0, t_end=20.0`).
# - **Optimise** hourly staffing conservatively from an Erlang-C baseline using Common Random Numbers (CRN) and certify out-of-sample compliance on independent validation replications.
#
# ### Engineering Context and Notation
#
# Workforce staffing balances payroll ( measured in daily agent-hours $\sum_{h=8}^{19} c(h)$ ) against congestion risk. Closed-form stationary formulas (Chapter 12) execute instantaneously and provide transparent baselines, but real service lines violate three stationary M/M/c assumptions simultaneously: arrival rates ramp steeply mid-morning, talk-plus-wrap-up durations follow a lognormal law with coefficient of variation $c_s < 1$, and impatient callers abandon the queue.
#
# | Symbol | Meaning | Domain / Units |
# | :--- | :--- | :--- |
# | $\lambda(t), \hat{\lambda}_b$ | Continuous arrival intensity and 30-min bin estimate on $[8, 20)$ | $[0, \infty)$ ( $\text{calls} \cdot \text{h}^{-1}$ ) |
# | $\alpha_{\text{Mon}}$ | Monday daily volume multiplier relative to clean Tue–Fri weekdays | $(0, \infty)$ (dimensionless) |
# | $S, \mathbb{E}[S], c_s$ | Positive handle time, mean duration, and coefficient of variation | $(0, \infty)$ (min or h), dimensionless |
# | $m(t)$ | Lagged infinite-server offered load $\int_0^{\infty} \lambda(t - s) \mathbb{P}(S > s) \mathrm{d}s$ | $[0, \infty)$ (erlangs) |
# | $c(h)$ | Scheduled agent count during operating hour $[h, h + 1)$ for $h = 8, \dots, 19$ | $\{1, 2, \dots\}$ (agents) |
# | $\text{SL}_{20}$ | Fraction of calls answered (not abandoned) within $\tau = 20\text{ s}$ | $[0, 1]$ (dimensionless) |

# %% [markdown]
# ## 2. Physical Principles and Probabilistic Formulation
#
# ### 2.1 Fault-Separated Estimation of Non-Homogeneous Arrivals and Service Laws
#
# Suppose $D$ independent weekdays share a piecewise-constant intensity $\lambda_b$ on half-hour bins $[e_b, e_{b+1})$ of width $\Delta = 0.5\text{ h}$. Under a non-homogeneous Poisson process (NHPP), the bin counts $N_{d, b} \sim \operatorname{Poisson}(\lambda_b \Delta)$ have maximum-likelihood rate and standard error:
#
# $$\hat{\lambda}_b = \frac{1}{D \Delta} \sum_{d=1}^{D} N_{d, b}, \qquad \operatorname{SE}(\hat{\lambda}_b) = \frac{\sqrt{\sum_{d=1}^{D} N_{d, b}}}{D \Delta},$$
#
# and Fisher's index of dispersion $(D - 1) s_b^2 / \bar{N}_{\cdot, b}$ follows an asymptotic $\chi^2_{D - 1}$ distribution when day-to-day variation is purely Poissonian.
#
# Crucially, **data hygiene depends on which stochastic primitive is being estimated**:
#
# 1. **Telephony outage (Day 8, `13:00–14:30`)**: No arrivals reached the logger during three consecutive peak afternoon bins. Including Day 8 in weekday averages biases afternoon rates downward; excluding Day 8 leaves $D = 15$ complete, clean Tuesday–Friday weekdays ( while scaling the $4$ busier Mondays via $\hat{\alpha}_{\text{Mon}} = \bar{N}_{\text{Mon}} / \bar{N}_{\text{Tue–Fri}}$ ).
# 2. **Dropped connections (`handle_min == 0.0`, $\approx 0.4\%$ of rows)**: These callers genuinely arrived at the switch before disconnecting, so they **must be retained** when estimating $\lambda(t)$ and $\alpha_{\text{Mon}}$, and **filtered out** (`handle_min > 0`) when fitting the positive handle-time law $\ln S \sim \mathcal{N}(\mu_{\ln}, \sigma_{\ln}^2)$.
#
# ### 2.2 Stationary SIPP, Offered-Load Lag, and Operating-Window Conservation
#
# In the **Stationary Independent Period-by-Period (SIPP)** baseline, each hour $h \in \{8, \dots, 19\}$ with average arrival rate $\bar{\lambda}_h$ and mean service rate $\mu = 1 / \mathbb{E}[S]$ is staffed independently with the smallest server count $c_0(h)$ satisfying the M/M/c waiting-time bound:
#
# $$c_0(h) = \min\left\{ c \in \mathbb{N} : c > a_h \text{ and } 1 - C(c, a_h) \exp\left( -(c \mu - \bar{\lambda}_h) \tau \right) \ge 0.80 \right\}, \qquad a_h = \frac{\bar{\lambda}_h}{\mu}.$$
#
# Because calls remain in service after arrival, a steep morning ramp delays peak server occupancy relative to peak arrivals. In an infinite-server $M_t / G / \infty$ queue (Eick, Massey, and Whitt 1993), the exact mean number of busy servers at time $t$ is the causal survival convolution:
#
# $$m(t) = \int_0^{\infty} \lambda(t - s) \mathbb{P}(S > s) \mathrm{d}s.$$
#
# Staffing hour $h$ for its peak lagged load $m_{\max}(h) = \max_{t \in [h, h+1)} m(t)$ yields the conservative lag-aware schedule $c_{\text{lag}}(h)$.
#
# Over the 12-hour opening window $[T_0, T_1] = [8, 20]$, time-averaged busy agents $\bar{B}$ and queue length $\bar{L}_q$ must be integrated **strictly over $[T_0, T_1]$**:
#
# $$\bar{B} = \frac{1}{T_1 - T_0} \int_{T_0}^{T_1} B(t) \mathrm{d}t, \qquad \bar{L}_q = \frac{1}{T_1 - T_0} \int_{T_0}^{T_1} L_q(t) \mathrm{d}t.$$
#
# By Little's conservation principle on a finite day (up to small end-of-day boundary drain), $\bar{B} \approx \bar{\lambda}_{\text{served}} \mathbb{E}[S]$.
#
# ### 2.3 Conservative CRN Simulation Trimming and Out-of-Sample Certification
#
# Both $c_0(h)$ and $c_{\text{lag}}(h)$ ignore two offsetting realities: $c_s \approx 0.79 < 1$ reduces queueing delays relative to exponential service ( captured in mean wait by the Allen–Cunneen factor $(1 + c_s^2) / 2 \approx 0.81$ ), and caller abandonment ( mean patience $3\text{ min}$ ) relieves transient overloads. Starting from $c_0(h)$, we evaluate candidate decrements across $R_{\text{opt}} = 80$ Common Random Number (CRN) days and accept a 1-agent reduction **only if** the $95\%$ Student-t lower confidence bound of overall daily service level remains comfortably above $80\%$ ( $\text{LCB}_{0.95}(\text{SL}_{20}) \ge 0.815$ ) and every individual hour maintains $\widehat{\text{SL}}_{20}(h) \ge 0.79$. Finally, to eliminate selection bias (the winner's curse), the chosen schedule $c_{\text{rec}}(h)$ is certified on $R_{\text{val}} = 100$ fresh random seeds.

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# Before running the full discrete-event optimisation, we implement piecewise-constant bin lookup and $M_t / G / \infty$ survival convolution from scratch on the cleaned `call_centre.csv` dataset, and expose two subtle bugs that corrupt call-centre studies:
#
# 1. **Boundary interpolation drop**: Calling `np.interp(t, mids, lam_bins, left=0, right=0)` zeroes out arrivals on `[8.00, 8.25)` and `(19.75, 20.00)` because `mids[0] = 8.25` and `mids[-1] = 19.75` lie strictly inside `[8, 20)`.
# 2. **Closed-hour integration dilution**: Calling `des.call_centre(..., t_end=21.0)` with default `t_start=0.0` averages queue and busy-agent areas across `00:00–08:00` and `20:00–21:00`, under-reporting true operating occupancy by $12 / 21 \approx 0.571$.

# %%
from engstoch import datasets, des, models
from engstoch import montecarlo as mc
from engstoch import poisson as pp
from engstoch import queues as qu
from engstoch import rngtests as rt
from engstoch import special as sf

# 1. Consistent data-hygiene split (N1): keep handle_min == 0 for arrivals; filter > 0 for service law
cc = pd.read_csv(datasets.path("call_centre.csv"), comment="#")
n_zero_handle = int((cc["handle_min"] == 0.0).sum())
hh_table = cc.assign(slot=np.floor(cc["arrival_h"] * 2.0) / 2.0).groupby(["day", "slot"]).size().unstack(fill_value=0)
outage_days = [int(d) for d in hh_table.index if (hh_table.loc[d] == 0).any()]
assert outage_days == [8], f"Expected Day 8 alone to contain empty outage slots, found {outage_days}"

# 15 clean non-Monday days for baseline Tue-Fri rate estimation (all calls retained, including dropped handle_min == 0)
clean_tf = cc[(cc["weekday"] != "Mon") & (cc["day"] != 8)]
mon_all = cc[cc["weekday"] == "Mon"]
assert clean_tf["day"].nunique() == 15 and mon_all["day"].nunique() == 4

monday_factor = float(mon_all.groupby("day").size().mean() / clean_tf.groupby("day").size().mean())
edges_30m = np.arange(8.0, 20.01, 0.5)
mids_30m = edges_30m[:-1] + 0.25
days_arrivals = [g["arrival_h"].to_numpy(dtype=float) for _, g in clean_tf.groupby("day")]
ie_30m = pp.intensity_estimate(days_arrivals, edges_30m)
lam_bins = ie_30m["rate"]
lam_se = ie_30m["std_error"]
disp_pvals = [pp.dispersion_test(ie_30m["counts"][:, j])["p_value"] for j in range(len(mids_30m))]

# Positive handle times (handle_min > 0) for service-duration distribution fitting
svc_min = cc.loc[cc["handle_min"] > 0.0, "handle_min"].to_numpy(dtype=float)
ln_mu = float(np.mean(np.log(svc_min)))
ln_sd = float(np.std(np.log(svc_min), ddof=1))
mean_svc_min = float(svc_min.mean())
mean_svc_h = mean_svc_min / 60.0
cs_svc = float(svc_min.std(ddof=1) / mean_svc_min)

ks_lognorm_p = rt.ks_test((np.log(svc_min) - ln_mu) / ln_sd, sf.norm_cdf)["p_value"]
ks_expon_p = rt.ks_test(svc_min, lambda x: 1.0 - np.exp(-np.maximum(x, 0.0) / mean_svc_min))["p_value"]
assert ks_lognorm_p > 0.15 and ks_expon_p < 1e-10
assert 3.85 < mean_svc_min < 4.10 and 0.75 < cs_svc < 0.84
assert 1.08 < monday_factor < 1.22


def rate_piecewise_lookup(t: float, edges: np.ndarray = edges_30m, rates: np.ndarray = lam_bins) -> float:
    """Exact piecewise-constant bin lookup on [8.0, 20.0), strictly zero outside opening hours."""
    if t < 8.0 or t >= 20.0:
        return 0.0
    idx = int(np.clip(np.searchsorted(edges, t, side="right") - 1, 0, len(rates) - 1))
    return float(rates[idx])


def offered_load_convolution_scratch(t_grid: np.ndarray) -> np.ndarray:
    """Compute M_t/G/inf mean busy servers m(t) = int_0^inf lambda(t - s) P(S > s) ds in pure NumPy."""
    dt = float(t_grid[1] - t_grid[0])
    lam_vec = np.array([rate_piecewise_lookup(float(t)) for t in t_grid])
    s_lag = np.arange(0.0, 2.5, dt)
    # Lognormal survival P(S_min > 60 * s) = 1 - Phi((ln(60 * s) - ln_mu) / ln_sd)
    with np.errstate(divide="ignore"):
        z_lag = np.where(s_lag > 0.0, (np.log(np.maximum(s_lag * 60.0, 1e-300)) - ln_mu) / ln_sd, -math.inf)
    surv = np.where(s_lag <= 0.0, 1.0, sf.norm_cdf(-z_lag))
    return np.convolve(lam_vec, surv)[: len(t_grid)] * dt


# Watch-out 1 (N5): Boundary drop from np.interp(..., left=0, right=0) vs exact piecewise lookup
t_quad = np.linspace(8.0, 20.0 - 1e-9, 4800)
dt_q = 12.0 / len(t_quad)
calls_exact_lookup = float(sum(rate_piecewise_lookup(float(t)) for t in t_quad) * dt_q)
calls_buggy_interp = float(np.sum(np.interp(t_quad, mids_30m, lam_bins, left=0.0, right=0.0)) * dt_q)
lost_boundary_calls = calls_exact_lookup - calls_buggy_interp
assert abs(calls_exact_lookup - 0.5 * float(np.sum(lam_bins))) < 0.05
assert lost_boundary_calls > 20.0, "Buggy left=0, right=0 interpolation drops >20 calls/day in boundary quarters"

# Watch-out 2 (N5): Closed-hour dilution when t_start=0.0, t_end=21.0 vs t_start=8.0, t_end=20.0
rate_max = float(1.05 * np.max(lam_bins))
svc_sampler = lambda g: float(np.exp(ln_mu + ln_sd * g.standard_normal())) / 60.0
pat_sampler = lambda g: float(g.exponential(3.0 / 60.0))
sim_open_only = des.call_centre(
    rate_piecewise_lookup, rate_max, svc_sampler, 10, 20.0, R(19), patience_sampler=pat_sampler, t_start=8.0
)
sim_diluted = des.call_centre(
    rate_piecewise_lookup, rate_max, svc_sampler, 10, 21.0, R(19), patience_sampler=pat_sampler, t_start=0.0
)
assert sim_open_only["mean_busy"] > 1.6 * sim_diluted["mean_busy"], "t_start=0, t_end=21 dilutes mean_busy by ~12/21"

print(
    f"Cleaned logs: {len(cc)} total calls, {n_zero_handle} zero-handle drops retained in arrivals; "
    f"15 clean Tue-Fri days, Monday factor = {monday_factor:.3f}"
)
print(
    f"Service fit (handle_min > 0): mean = {mean_svc_min:.3f} min, c_s = {cs_svc:.3f}, "
    f"lognormal KS p = {ks_lognorm_p:.3f}, exponential KS p = {ks_expon_p:.2e}"
)
print(
    f"Boundary watch-out: exact daily mean calls = {calls_exact_lookup:.1f}, "
    f"buggy left=0/right=0 interp = {calls_buggy_interp:.1f} (lost {lost_boundary_calls:.1f} calls/day)"
)
print(
    f"Window watch-out (10 agents): t_start=8..20 mean_busy = {sim_open_only['mean_busy']:.2f} agents vs "
    f"t_start=0..21 diluted mean_busy = {sim_diluted['mean_busy']:.2f} agents"
)

# %% [markdown]
# ### Numerical Watch-Outs
#
# 1. **Never pass `left=0, right=0` when interpolating bin midpoints (`N5`)**: Because half-hour midpoints run from `8.25` to `19.75`, `np.interp(t, mids_30m, lam_bins, left=0, right=0)` forces $\lambda(t) = 0$ across `[8.00, 8.25)` and `(19.75, 20.00)`, silently erasing `22.7` calls every day and making opening and closing shifts look artificially idle. Use piecewise-constant bin lookup `lam_bins[np.clip(np.searchsorted(edges, t, side="right") - 1, 0, len(lam_bins) - 1)]` (or boundary-clamped interpolation) on `[8.0, 20.0)`.
# 2. **Match `t_start=8.0, t_end=20.0` to actual operating hours**: `des.call_centre` integrates `TimeWeighted` queue length and server utilisation from `t_start` to `t_end` (and drains pre-closing callers afterward when `drain=True`). Leaving `t_start=0.0, t_end=21.0` divides integrated busy agent-hours by `21` instead of `12`, corrupting occupancy and Little's-law checks.
# 3. **Avoid aggressive point-estimate trimming (`N6`)**: Trimming agents whenever a noisy 20-day point estimate exceeds $80\%$ suffers severe selection bias and can collapse true out-of-sample service levels to $\approx 76.7\%$. Require the **95% lower confidence bound** across $\ge 80$ CRN replications to stay safely above target, then certify on fresh random streams.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# We construct and compare three hourly schedules $c(h)$ across the $12$ operating hours $h \in \{8, 9, \dots, 19\}$:
#
# 1. **SIPP Erlang-C baseline $c_0(h)$** ( `qu.staffing` on hourly arrival rates $\bar{\lambda}_h$, compared alongside `qu.allen_cunneen` wait predictions for $c_s \approx 0.79$ ).
# 2. **Lag-aware peak offered-load schedule $c_{\text{lag}}(h)$** (staffing each hour for $\max_{t \in [h, h+1)} m(t)$ from the $M_t / G / \infty$ convolution).
# 3. **Recommended conservatively trimmed schedule $c_{\text{rec}}(h)$**: starting from $c_0(h)$, iteratively trimming $1$ agent-hour on $80$ CRN days only when $\text{LCB}_{0.95}(\text{SL}_{20}) \ge 0.815$ and $\min_h \widehat{\text{SL}}_{20}(h) \ge 0.79$, followed by out-of-sample verification on $100$ independent days.

# %%
# --- Build baseline schedules and execute conservative CRN simulation-guided trimming ---
hours_op = np.arange(8, 20)
lam_hour = 0.5 * (lam_bins[0::2] + lam_bins[1::2])
target_sl = 0.80
answer_h = 20.0 / 3600.0
shift_boundaries = np.arange(8.0, 20.5, 1.0)

c0_sipp = np.array([qu.staffing(float(lh), 1.0 / mean_svc_h, target_sl, answer_h)["c"] for lh in lam_hour], dtype=int)

t_conv = np.linspace(8.0, 20.0, 2401)
m_load = offered_load_convolution_scratch(t_conv)
c_lag = np.array(
    [
        qu.staffing(float(np.max(m_load[(t_conv >= h) & (t_conv < h + 1.0)])) / mean_svc_h, 1.0 / mean_svc_h, target_sl, answer_h)["c"]
        for h in hours_op
    ],
    dtype=int,
)

# Allen-Cunneen G/G/c mean wait vs M/M/c mean wait at peak hour h = 10
ac_wait_s = 3600.0 * qu.allen_cunneen(float(lam_hour[2]), mean_svc_h, int(c0_sipp[2]), ca2=1.0, cs2=cs_svc**2)
mmc_wait_s = 3600.0 * qu.mmc(float(lam_hour[2]), 1.0 / mean_svc_h, int(c0_sipp[2]))["Wq"]
assert ac_wait_s < mmc_wait_s, "With c_s < 1, Allen-Cunneen mean wait is strictly below exponential M/M/c wait"


def make_hourly_agents(schedule: np.ndarray):
    sched_arr = np.asarray(schedule, dtype=int)
    return lambda t: int(sched_arr[min(max(int(t - 8.0), 0), 11)])


def evaluate_schedule(schedule: np.ndarray, reps: int = 80, seed0: int = 200) -> dict:
    """Simulate `reps` operating days strictly on [8.0, 20.0] with end-of-day drain."""
    day_sl, day_ab, day_mq, day_mb = [], [], [], []
    hr_sl = np.empty((reps, 12))
    staff_fn = make_hourly_agents(schedule)
    for k in range(reps):
        res = des.call_centre(
            rate_piecewise_lookup,
            rate_max,
            svc_sampler,
            staff_fn,
            20.0,
            R(seed0 + k),
            patience_sampler=pat_sampler,
            answer_within=answer_h,
            t_start=8.0,
            shift_times=shift_boundaries,
        )
        day_sl.append(res["service_level"])
        day_ab.append(res["abandon_rate"])
        day_mq.append(res["mean_queue"])
        day_mb.append(res["mean_busy"])
        h_idx = np.clip((res["arrival"] - 8.0).astype(int), 0, 11)
        ok = (~res["abandoned"]) & (np.nan_to_num(res["wait"], nan=1.0) <= answer_h)
        for j in range(12):
            mask_j = h_idx == j
            hr_sl[k, j] = float(ok[mask_j].mean()) if np.any(mask_j) else 1.0
    ci_day = mc.mean_ci(day_sl, method="t")
    return {
        "sl_mean": ci_day["estimate"],
        "sl_se": ci_day["std_error"],
        "sl_ci": ci_day["ci"],
        "ab_mean": float(np.mean(day_ab)),
        "mq_mean": float(np.mean(day_mq)),
        "mb_mean": float(np.mean(day_mb)),
        "hr_sl": hr_sl.mean(axis=0),
        "hr_se": hr_sl.std(axis=0, ddof=1) / math.sqrt(reps),
    }


# Conservative CRN trimming starting from SIPP baseline c0_sipp (80 CRN days, seed0 = 200)
c_rec = c0_sipp.copy()
ev_cur = evaluate_schedule(c_rec, reps=80, seed0=200)
while True:
    accepted_step = False
    for j in np.argsort(-ev_cur["hr_sl"]):
        min_safe_agents = max(2, int(math.floor(lam_hour[j] * mean_svc_h)))
        if c_rec[j] <= min_safe_agents:
            continue
        cand = c_rec.copy()
        cand[j] -= 1
        ev_cand = evaluate_schedule(cand, reps=80, seed0=200)
        if ev_cand["sl_ci"][0] >= 0.815 and float(np.min(ev_cand["hr_sl"])) >= 0.79:
            c_rec, ev_cur, accepted_step = cand, ev_cand, True
            break
    if not accepted_step:
        break

# Independent out-of-sample certification across 100 fresh days (seed0 = 9000)
ev_sipp_val = evaluate_schedule(c0_sipp, reps=100, seed0=9000)
ev_lag_val = evaluate_schedule(c_lag, reps=100, seed0=9000)
ev_rec_val = evaluate_schedule(c_rec, reps=100, seed0=9000)

sim_sl = ev_rec_val["sl_mean"]
assert sim_sl >= 0.80, f"Recommended schedule failed 80% daily service-level target: {sim_sl:.4f}"
assert 0.81 <= sim_sl <= 0.85, f"Expected conservative target window 81%-85%, got {sim_sl:.4f}"
assert ev_rec_val["sl_ci"][0] >= 0.80, "Even the 95% out-of-sample lower confidence bound exceeds 80%"
assert int(c_rec.sum()) < int(c0_sipp.sum()) < int(c_lag.sum())

sched_rows = [
    ("Lag-aware M_t/G/inf", int(c_lag.sum()), ev_lag_val["sl_mean"], ev_lag_val["sl_ci"][0], float(np.min(ev_lag_val["hr_sl"])), ev_lag_val["ab_mean"], ev_lag_val["mb_mean"]),
    ("SIPP Erlang-C baseline", int(c0_sipp.sum()), ev_sipp_val["sl_mean"], ev_sipp_val["sl_ci"][0], float(np.min(ev_sipp_val["hr_sl"])), ev_sipp_val["ab_mean"], ev_sipp_val["mb_mean"]),
    ("Recommended CRN-trimmed", int(c_rec.sum()), ev_rec_val["sl_mean"], ev_rec_val["sl_ci"][0], float(np.min(ev_rec_val["hr_sl"])), ev_rec_val["ab_mean"], ev_rec_val["mb_mean"]),
]
table(
    sched_rows,
    ["Policy", "Agent-h", "Daily SL", "95% LCB", "Worst hour SL", "Abandon rate", "Mean busy"],
)
print("SIPP c0(h)  (08..19):", c0_sipp.tolist())
print("Recommended c_rec(h):", c_rec.tolist())

# %%
from matplotlib.patches import Patch

# --- Figure 1: Call-log hygiene, NHPP arrival rate & offered load, and service-time verification ---
fig, axes = figure(2, 2, width=6.8, height=5.4)

# (a) Daily call counts across all 20 weekdays highlighting Mondays and Day-8 outage
ax = axes[0, 0]
day_counts = cc.groupby("day").size()
day_wk = cc.groupby("day")["weekday"].first()
for d_i in day_counts.index:
    col_bar = COLORS["carmine"] if d_i == 8 else (COLORS["indigo"] if day_wk.loc[d_i] == "Mon" else COLORS["cerulean"])
    ax.bar(d_i, day_counts.loc[d_i], color=col_bar, width=0.72)
legend_patches = [
    Patch(facecolor=COLORS["indigo"], label="Mondays (+13%)"),
    Patch(facecolor=COLORS["cerulean"], label="Clean Tue–Fri (15 d)"),
    Patch(facecolor=COLORS["carmine"], label="Day 8 (outage)"),
]
ax.legend(handles=legend_patches, loc="upper right", fontsize=6.9)
ax.set_xlabel("Logged weekday index $d$")
ax.set_ylabel("Total logged arrivals (calls / day)")
ax.set_ylim(0.0, 1650.0)
panel_label(ax, "(a)")

# (b) Half-hourly arrival intensity, lagged offered-load rate, and boundary-drop watch-out
ax = axes[0, 1]
t_plot = np.linspace(8.0, 19.999, 600)
ax.errorbar(
    mids_30m,
    lam_bins,
    yerr=2.0 * lam_se,
    fmt="o",
    color=COLORS["cobalt"],
    ms=3.6,
    capsize=2.0,
    label=r"Tue–Fri $\hat{\lambda}_b \pm 2$ SE",
)
ax.plot(t_conv, m_load / mean_svc_h, "-", color=COLORS["carmine"], lw=1.5, label=r"Lagged load $m(t)/\mathbb{E}[S]$")
ax.plot(
    t_plot,
    np.interp(t_plot, mids_30m, lam_bins, left=0.0, right=0.0),
    ":",
    color="#666666",
    lw=1.2,
    label="Buggy left=0, right=0",
)
ax.set_xlabel("Time of day $t$ (hours)")
ax.set_ylabel("Rate (calls / h)")
ax.set_xlim(7.8, 20.2)
ax.set_ylim(0.0, 185.0)
ax.legend(loc="upper right", fontsize=7.0)
panel_label(ax, "(b)")

# (c) Positive handle-time histogram vs fitted Lognormal and Exponential PDFs
ax = axes[1, 0]
s_grid_m = np.linspace(0.05, 18.0, 300)
pdf_ln = np.exp(-0.5 * ((np.log(s_grid_m) - ln_mu) / ln_sd) ** 2) / (s_grid_m * ln_sd * math.sqrt(2.0 * math.pi))
pdf_ex = np.exp(-s_grid_m / mean_svc_min) / mean_svc_min
ax.hist(svc_min, bins=np.linspace(0.0, 18.0, 46), density=True, color=COLORS["ice"], edgecolor=COLORS["cobalt"], lw=0.6, label="Observed handle_min > 0")
ax.plot(s_grid_m, pdf_ln, "-", color=COLORS["carmine"], lw=1.7, label=f"Lognormal ($p = {ks_lognorm_p:.2f}$)")
ax.plot(s_grid_m, pdf_ex, "--", color=COLORS["indigo"], lw=1.3, label="Exponential (rejected)")
ax.set_xlabel("Handle duration $S$ (min)")
ax.set_ylabel(r"Probability density ($\mathrm{min}^{-1}$)")
ax.set_xlim(0.0, 18.0)
ax.legend(loc="upper right", fontsize=7.3)
panel_label(ax, "(c)")

# (d) Stationarity of mean handle duration across operating hours
ax = axes[1, 1]
pos_calls = cc[cc["handle_min"] > 0.0].copy()
pos_calls["hour"] = np.clip(pos_calls["arrival_h"].astype(int), 8, 19)
hr_grp = pos_calls.groupby("hour")["handle_min"]
hr_means = hr_grp.mean().to_numpy(dtype=float)
hr_ses = (hr_grp.std(ddof=1) / np.sqrt(hr_grp.size())).to_numpy(dtype=float)
ax.errorbar(hours_op + 0.5, hr_means, yerr=2.0 * hr_ses, fmt="s-", color=COLORS["cobalt"], ms=4.2, capsize=2.5, label=r"Hourly mean $\pm 2$ SE")
ax.axhline(mean_svc_min, color=COLORS["carmine"], ls="--", lw=1.3, label=f"Global mean {mean_svc_min:.2f} min")
ax.set_xlabel("Arrival hour of day $t$ (hours)")
ax.set_ylabel("Mean handle time (min)")
ax.set_xlim(8.0, 20.0)
ax.set_ylim(3.3, 4.6)
ax.legend(loc="upper right", fontsize=7.5)
panel_label(ax, "(d)")

show_figure(fig, "ch19_data_hygiene_and_arrivals")

# %%
# --- Figure 2: Staffing schedules vs offered load and out-of-sample hourly service-level compliance ---
fig, axes = figure(1, 2, width=6.8, height=3.1)

ax = axes[0]
edges_hr = np.arange(8.0, 20.5, 1.0)
ax.stairs(c_lag, edges_hr, color=COLORS["cerulean"], lw=1.5, ls="--", label=f"Lag-aware ({c_lag.sum()} agent-h)")
ax.stairs(c0_sipp, edges_hr, color=COLORS["indigo"], lw=1.6, label=f"SIPP baseline ({c0_sipp.sum()} agent-h)")
ax.stairs(c_rec, edges_hr, color=COLORS["carmine"], lw=1.8, label=f"Recommended ({c_rec.sum()} agent-h)")
ax.plot(t_conv, m_load, ":", color="#555555", lw=1.3, label=r"Offered load $m(t)$ (erlangs)")
ax.set_xlabel("Operating hour $t$ (hours)")
ax.set_ylabel("Scheduled agents / load")
ax.set_xlim(8.0, 20.0)
ax.set_ylim(0.0, 17.5)
ax.legend(loc="upper right", fontsize=7.2)
panel_label(ax, "(a)")

ax = axes[1]
hr_mids = hours_op + 0.5
ax.axhline(0.80, color="#444444", ls="--", lw=1.1, label="80% SLA target")
ax.plot(hr_mids, ev_lag_val["hr_sl"], "^--", color=COLORS["cerulean"], ms=4.2, lw=1.2, label=f"Lag-aware (day {ev_lag_val['sl_mean']:.1%})")
ax.plot(hr_mids, ev_sipp_val["hr_sl"], "s-", color=COLORS["indigo"], ms=4.2, lw=1.3, label=f"SIPP (day {ev_sipp_val['sl_mean']:.1%})")
ax.errorbar(
    hr_mids,
    ev_rec_val["hr_sl"],
    yerr=2.0 * ev_rec_val["hr_se"],
    fmt="o-",
    color=COLORS["carmine"],
    ms=4.4,
    capsize=2.2,
    lw=1.6,
    label=f"Recommended (day {ev_rec_val['sl_mean']:.1%})",
)
ax.set_xlabel("Operating hour $t$ (hours)")
ax.set_ylabel("Answered within 20 s")
ax.set_xlim(8.0, 20.0)
ax.set_ylim(0.72, 1.01)
ax.legend(loc="lower right", fontsize=7.2)
panel_label(ax, "(b)")

show_figure(fig, "ch19_staffing_schedules_and_performance")

# %% [markdown]
# ### How to Read the Figures
#
# - **Figure `ch19_data_hygiene_and_arrivals` (Tier 2 & Tier 3 — Empirical Log Hygiene and Input-Model Validation)**:
#   - Panel **(a)** audits daily arrival counts across the 20 logged weekdays: Mondays (indigo) average $13.3\%$ more traffic than clean Tuesday–Friday weekdays (cerulean), while Day 8 (carmine) displays a clear deficit from its `13:00–14:30` logging outage.
#   - Panel **(b)** plots the 30-minute piecewise-constant intensity $\hat{\lambda}_b \pm 2 \text{ SE}$ estimated across the 15 clean non-Monday days (retaining zero-duration dropped connections in the arrival count). The red curve $m(t) / \mathbb{E}[S]$ shows how 4-minute call durations lag the `10:30` morning peak rightward; the grey dotted curve illustrates the `left=0, right=0` boundary-interpolation bug collapsing opening and closing demand to zero.
#   - Panels **(c)** and **(d)** validate the positive handle-time law (`handle_min > 0`): durations follow a time-homogeneous lognormal law with mean $3.96\text{ min}$ and $c_s = 0.79$ ( Kolmogorov–Smirnov $p = 0.43$ ), decisively rejecting the exponential M/M/c assumption.
# - **Figure `ch19_staffing_schedules_and_performance` (Tier 1 & Tier 2 — Out-of-Sample Discrete-Event Certification)**:
#   - Panel **(a)** compares hourly capacity profiles against offered load $m(t)$: SIPP Erlang-C requires $109\text{ agent-h}$ and lag-aware peak staffing requires $122\text{ agent-h}$, whereas conservative CRN trimming reduces payroll to **$98\text{ agent-h}$** (`[7, 10, 12, 11, 9, 9, 10, 9, 7, 5, 5, 4]`).
#   - Panel **(b)** evaluates all three schedules on $100$ fresh simulated days (`t_start=8.0, t_end=20.0`). Because sub-exponential service variability ( $c_s = 0.79$ ) and caller abandonment offset morning ramp lag, SIPP over-achieves at $90.0\%$. The recommended 98-agent-hour schedule achieves an out-of-sample daily service level of **$82.9\%$** (95% CI `[82.3%, 83.6%]`), maintaining every operating hour near or above the $80\%$ line while saving $11\text{ agent-hours}$ per day.

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
#
# - Operational logs must be cleaned separately per primitive: dropped connections (`handle_min == 0`) count as arrivals but not service observations, whereas logging outages (Day 8) must be excluded from arrival-rate averages.
# - Empirical arrival profiles must never vanish inside opening boundaries `[8.0, 20.0)` via `left=0, right=0` interpolation, and continuous-time queue integrators must match `t_start=8.0, t_end=20.0`.
# - Stationary Erlang-C (`109` agent-h) and $M_t / G / \infty$ peak-load (`122` agent-h) formulas provide fast analytical upper bounds when $c_s < 1$ and abandonment is present.
# - Simulation-guided trimming requires CRN variance reduction, a conservative lower-confidence-bound acceptance margin, and final evaluation on independent random seeds ( `98` agent-h, certified daily service level $82.9\% \ge 80\%$ ).
#
# ### Self-Check Questions
#
# 1. **Why did retaining `handle_min == 0.0` rows in the arrival stream while excluding them from `svc_min` follow queueing physics?**
#    *Answer:* A dropped connection corresponds to an external customer arrival whose call disconnected immediately upon answer; omitting it from arrivals under-counts offered demand $\lambda(t)$, whereas including $S = 0$ in $\ln S$ produces $-\infty$ and biases mean service duration downward.
# 2. **Verify Little's conservation identity on the recommended 98-agent-hour schedule from the simulation output table.**
#    *Answer:* Clean Tuesday–Friday demand averages $\approx 905\text{ calls}$ over $12\text{ h}$ ( $\bar{\lambda} \approx 75.4\text{ calls/h}$ ). With abandonment $p_{\text{ab}} \approx 4.6\%$ and mean service $\mathbb{E}[S] = 3.961 / 60 = 0.0660\text{ h}$, served traffic is $75.4 \times (1 - 0.046) \times 0.0660 \approx 4.75\text{ erlangs}$ — matching simulated `mean_busy` ( $\approx 4.75\text{ agents}$ ) integrated strictly over `[8.0, 20.0]`.
# 3. **Why must out-of-sample random seeds (`seed0 = 9000`) be used after CRN schedule trimming (`seed0 = 200`)?**
#    *Answer:* Searching over candidate decrements preferentially accepts reductions in hours where the optimisation sample happened to experience slightly favourable arrival bursts; evaluating on fresh random numbers removes this optimistic selection bias.

# %% [markdown]
# ## 6. Exercises
#
# 1. **Monday staffing — noisy 4-day direct rates versus 15-day scaled profile**: Estimate Monday arrival intensities two ways (retaining `handle_min == 0.0` arrivals): (a) directly from the $4$ Mondays in `call_centre.csv`, and (b) scaling the 15-day clean Tuesday–Friday intensity by $\hat{\alpha}_{\text{Mon}}$. Construct both SIPP and conservatively trimmed Monday schedules for each estimate and test them across $80$ fresh days against the true generating Monday profile `1.15 * models.call_centre_rate(t)` (`t_start=8.0, t_end=20.0`), comparing daily service level, worst-hour vulnerability, and estimation variance.
# 2. **Patience-distribution sensitivity on the recommended Chapter 19 schedule**: Take the **exact 98-agent-hour recommended schedule** $c_{\text{rec}} = [7, 10, 12, 11, 9, 9, 10, 9, 7, 5, 5, 4]$ from Section 4 and evaluate its performance across $80$ fresh days under five patience regimes: exponential patience with mean `1.5, 3.0, 6.0, inf min` (infinite patience = zero abandonment) and deterministic patience of `3.0 min`. Quantify how abandonment acts as a nonlinear congestion relief valve and identify when $\text{SL}_{20}$ drops below $80\%$.
# 3. **Exact optimal 4-hour and 8-hour shift-cover integer programming**: Real agents work contiguous shifts rather than isolated hours. Formulate and solve **to proven optimality** the minimum-agent-hours integer linear program covering $c_{\text{rec}}(h)$ ( $h = 8..19$ ) using (a) 4-hour shifts starting on the hour ( $s \in \{8, \dots, 16\}$ ), (b) 8-hour shifts ( $s \in \{8, \dots, 12\}$ ), and (c) mixed 4-hour and 8-hour shifts. Solve via both pure-NumPy branch-and-bound and `scipy.optimize.milp`, verify zero gap against the linear-programming relaxation (total unimodularity), contrast against a naive greedy loop, and certify the optimal shift schedule in simulation.
#
# [Worked Solutions · 19](../solutions/19_solutions.ipynb)
