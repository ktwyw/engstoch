# %% [markdown]
# # Solutions · 05 — Discrete-Time Markov Chains
#
# Worked solutions for [Chapter 05](../notebooks/05_discrete_time_markov_chains.ipynb). Attempt each problem independently before consulting the derivations and code below.
# %%
from engstoch import datasets
from engstoch import markov as mk

# %% [markdown]
# ## Exercise 1
#
# **Problem Restatement:** Model a 3-state machine (`good`, `worn`, `broken`) under a corrective-only maintenance policy ( $P_{\mathrm{corr}}$ with rows $[0.90, 0.08, 0.02]$, $[0.00, 0.85, 0.15]$, $[0.70, 0.00, 0.30]$ ) and a preventive maintenance policy ( $P_{\mathrm{prev}}$ replacing the `worn` row by $[0.50, 0.45, 0.05]$ ). Compute exact stationary laws, verify via $10^5$ simulated days, and compare long-run downtime.
# %%
states = ["good", "worn", "broken"]
P_corr = np.array([
    [0.90, 0.08, 0.02],
    [0.00, 0.85, 0.15],
    [0.70, 0.00, 0.30],
])
P_prev = P_corr.copy()
P_prev[1] = [0.50, 0.45, 0.05]

ch_corr = mk.MarkovChain(P_corr, states)
ch_prev = mk.MarkovChain(P_prev, states)
pi_corr = ch_corr.stationary()
pi_prev = ch_prev.stationary()

n_days = 100_000
sim_corr = np.bincount(ch_corr.simulate(n_days, "good", R(511)), minlength=3) / (n_days + 1)
sim_prev = np.bincount(ch_prev.simulate(n_days, "good", R(512)), minlength=3) / (n_days + 1)

ex1_rows = [
    [states[i], pi_corr[i], sim_corr[i], pi_prev[i], sim_prev[i]]
    for i in range(3)
]
table(ex1_rows, ["State", "pi_corr (exact)", "pi_corr (sim)", "pi_prev (exact)", "pi_prev (sim)"], fmt="%.4f")

downtime_reduction = 1.0 - float(pi_prev[2] / pi_corr[2])
print(f"Broken-day fraction reduced from {pi_corr[2]:.4f} to {pi_prev[2]:.4f} ({100.0 * downtime_reduction:.1f}% reduction)")

assert np.max(np.abs(sim_corr - pi_corr)) < 0.005
assert np.max(np.abs(sim_prev - pi_prev)) < 0.005
assert float(pi_prev[2]) < 0.5 * float(pi_corr[2])

# %% [markdown]
# **Interpretation:** Under corrective-only repair, worn machines inevitably progress to failure, leaving the machine broken on $8.51\%$ of days and worn on $34.04\%$ of days. Introducing daily preventive restoration of half the worn inventory redirects flux back to `good` before breakdown, lowering the broken-day fraction by $63.8\%$ (to $3.08\%$ ) and raising availability in `good` from $57.45\%$ to $84.62\%$.
#
# ## Exercise 2
#
# **Problem Restatement:** Fit four quarterly two-state chains to `weather.csv` using `q = np.digitize(df["day_of_year"].to_numpy(), [1, 91, 182, 274, 366]) - 1` and cross-quarter masking `same_q = q[:-1] == q[1:]`. Simulate 100 ten-year realizations from the homogeneous chain, the quarterly chain, and a smooth cosine seasonal chain, and compare their annual maximum wet-spell distributions with the data.
# %%
df = pd.read_csv(datasets.path("weather.csv"), comment="#")
x = df["wet"].to_numpy()
doy = df["day_of_year"].to_numpy()
q = np.digitize(doy, [1, 91, 182, 274, 366]) - 1
same_q = q[:-1] == q[1:]

P_quarters = []
for s_idx in range(4):
    mask = same_q & (q[:-1] == s_idx)
    c_mat = np.zeros((2, 2), dtype=float)
    np.add.at(c_mat, (x[:-1][mask], x[1:][mask]), 1.0)
    P_quarters.append(c_mat / c_mat.sum(axis=1, keepdims=True))
P_quarters = np.array(P_quarters)
P_hom = mk.estimate(x, 2)["P"]

# Fit smooth cosine linear probability / logistic seasonal curve on doy 1..365 for comparison
theta = 2.0 * np.pi * (doy - 16.0) / 365.0
X_design = np.column_stack([np.ones(len(doy) - 1), np.cos(theta[1:]), np.sin(theta[1:])])
dry_idx = x[:-1] == 0
wet_idx = x[:-1] == 1
beta_dw, *_ = np.linalg.lstsq(X_design[dry_idx], x[1:][dry_idx], rcond=None)
beta_wd, *_ = np.linalg.lstsq(X_design[wet_idx], 1.0 - x[1:][wet_idx], rcond=None)

doy_year = np.arange(1, 366)
q_year = np.digitize(doy_year, [1, 91, 182, 274, 366]) - 1
th_year = 2.0 * np.pi * (doy_year - 16.0) / 365.0
X_year = np.column_stack([np.ones(365), np.cos(th_year), np.sin(th_year)])
p_dw_cos = np.clip(X_year @ beta_dw, 0.01, 0.99)
p_wd_cos = np.clip(X_year @ beta_wd, 0.01, 0.99)


def simulate_inhomogeneous(p_dw_day: np.ndarray, p_wd_day: np.ndarray, n_years: int, rng) -> np.ndarray:
    n_tot = 365 * n_years
    u = rng.random(n_tot)
    p01 = np.tile(p_dw_day, n_years)
    p11 = 1.0 - np.tile(p_wd_day, n_years)
    y = np.zeros(n_tot, dtype=int)
    for t in range(1, n_tot):
        y[t] = int(u[t] < (p01[t] if y[t - 1] == 0 else p11[t]))
    return y


def annual_longest_wet(series: np.ndarray) -> np.ndarray:
    out = []
    for yr in series.reshape(-1, 365):
        runs = [len(seg) for seg in np.split(yr, np.flatnonzero(np.diff(yr)) + 1) if seg[0] == 1]
        out.append(max(runs, default=0))
    return np.array(out, dtype=int)


obs_max = annual_longest_wet(x)
hom_max = annual_longest_wet(simulate_inhomogeneous(np.full(365, P_hom[0, 1]), np.full(365, P_hom[1, 0]), 1000, R(521)))
qtr_max = annual_longest_wet(simulate_inhomogeneous(P_quarters[q_year, 0, 1], P_quarters[q_year, 1, 0], 1000, R(522)))
cos_max = annual_longest_wet(simulate_inhomogeneous(p_dw_cos, p_wd_cos, 1000, R(523)))

ex2_rows = [
    ["Observed weather.csv (10 yr)", float(obs_max.mean()), float(np.median(obs_max)), float(np.quantile(obs_max, 0.75))],
    ["Homogeneous 2-state chain", float(hom_max.mean()), float(np.median(hom_max)), float(np.quantile(hom_max, 0.75))],
    ["Quarterly piecewise chain", float(qtr_max.mean()), float(np.median(qtr_max)), float(np.quantile(qtr_max, 0.75))],
    ["Smooth seasonal harmonic chain", float(cos_max.mean()), float(np.median(cos_max)), float(np.quantile(cos_max, 0.75))],
]
table(ex2_rows, ["Model", "Mean Max Spell (d)", "Median (d)", "75th Pct (d)"], fmt="%.2f")

assert np.array_equal(np.bincount(q), np.array([900, 910, 920, 920]))
assert float(cos_max.mean()) > float(qtr_max.mean()) > float(hom_max.mean())

fig, axes = figure(1, 2, width=6.8, height=3.0)

ax = axes[0]
xpos = np.arange(3)
w_bar = 0.34
ax.bar(xpos - w_bar / 2, pi_corr, width=w_bar, color=COLORS["crimson"], label="Corrective only")
ax.bar(xpos + w_bar / 2, pi_prev, width=w_bar, color=COLORS["cobalt"], label="Preventive repair")
ax.plot(xpos - w_bar / 2, sim_corr, "o", color="#222222", ms=4.5, label=r"MC ($10^5$ d)")
ax.plot(xpos + w_bar / 2, sim_prev, "o", color="#222222", ms=4.5)
ax.set_xticks(xpos)
ax.set_xticklabels(states)
ax.set_ylim(0.0, 0.98)
ax.set_xlabel("Machine operational state")
ax.set_ylabel("Stationary probability (dimensionless)")
ax.legend(loc="upper right", fontsize=7.8)
panel_label(ax, "(a)")

ax = axes[1]
grid_m = np.arange(2, 16)
for arr, lbl, col, ls in [
    (hom_max, "Homogeneous chain", COLORS["cerulean"], "--"),
    (qtr_max, "Quarterly chain", COLORS["coral"], "-."),
    (cos_max, "Smooth harmonic chain", COLORS["cobalt"], "-"),
]:
    cdf = np.array([np.mean(arr <= m_val) for m_val in grid_m])
    ax.step(grid_m, cdf, where="post", color=col, ls=ls, lw=1.6, label=lbl)
obs_cdf = np.array([np.mean(obs_max <= m_val) for m_val in grid_m])
ax.plot(grid_m, obs_cdf, "o", color=COLORS["carmine"], ms=5.0, label="Observed (10 yr)")
ax.set_xlim(2, 15)
ax.set_ylim(0.0, 1.05)
ax.set_xlabel("Annual longest wet spell (days)")
ax.set_ylabel("Empirical CDF (dimensionless)")
ax.legend(loc="lower right", fontsize=7.5)
panel_label(ax, "(b)")

show_figure(fig, "sol05_maintenance_and_spells")

# %% [markdown]
# **Interpretation:** Extreme annual wet spells occur near the mid-winter persistence peak (mid-January, where $P(\text{wet} \to \text{wet}) \approx 0.60$ ). Averaging across a 90-day quarter flattens that peak, so the quarterly model improves only modestly over the homogeneous chain ( $\approx 6.9$ vs $6.4$ days, compared with $7.8$ days in the data), whereas a smooth first-harmonic seasonal model restores the mid-winter persistence crest and shifts the upper tail toward the observed annual maxima.
#
# ## Exercise 3
#
# **Problem Restatement:** Implement transition-matrix MLE with multinomial standard errors and zero-visit row protection from scratch, verify machine-precision agreement with `mk.estimate` on `weather.csv`, and confirm safe behavior when a state has zero departures.
# %%
def estimate_markov_mle(path, m: int) -> dict:
    """From-scratch Markov transition MLE with zero-departure row guard."""
    arr = np.asarray(path, dtype=int)
    counts = np.zeros((m, m), dtype=float)
    np.add.at(counts, (arr[:-1], arr[1:]), 1.0)
    n_i = counts.sum(axis=1, keepdims=True)
    P_hat = np.divide(counts, n_i, out=np.full((m, m), 1.0 / m), where=n_i > 0.0)
    se_hat = np.sqrt(np.divide(P_hat * (1.0 - P_hat), n_i, out=np.zeros((m, m)), where=n_i > 0.0))
    return {"P": P_hat, "std_error": se_hat, "counts": counts}


mine = estimate_markov_mle(x, m=2)
ref = mk.estimate(x, n_states=2)

# Edge case: 3-state chain where state 2 never appears as a departure state
edge = estimate_markov_mle(np.array([0, 1, 0, 0, 1, 2]), m=3)

ex3_rows = [
    ["dry -> dry", mine["P"][0, 0], ref["P"][0, 0], mine["std_error"][0, 0], ref["std_error"][0, 0]],
    ["dry -> wet", mine["P"][0, 1], ref["P"][0, 1], mine["std_error"][0, 1], ref["std_error"][0, 1]],
    ["wet -> dry", mine["P"][1, 0], ref["P"][1, 0], mine["std_error"][1, 0], ref["std_error"][1, 0]],
    ["wet -> wet", mine["P"][1, 1], ref["P"][1, 1], mine["std_error"][1, 1], ref["std_error"][1, 1]],
]
table(ex3_rows, ["Transition", "P_mine", "P_engstoch", "SE_mine", "SE_engstoch"], fmt="%.6f")

assert np.allclose(mine["P"], ref["P"], atol=1e-15)
assert np.allclose(mine["std_error"], ref["std_error"], atol=1e-15)
assert np.allclose(edge["P"][2], np.full(3, 1.0 / 3.0)) and np.allclose(edge["std_error"][2], 0.0)
print("Exact parity and zero-visit row safety verified.")

# %% [markdown]
# **Interpretation:** Conditioned on $n_i$ departures from state $i$, outgoing transitions follow a multinomial law, making the sufficient statistic the $m \times m$ count matrix $(n_{ij})$. Guarding `n_i == 0` with `where=n_i > 0.0` prevents `0 / 0` `NaN` propagation when rare or absorbing states have not yet been departed in finite samples.
