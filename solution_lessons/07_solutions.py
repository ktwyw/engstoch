# %% [markdown]
# # Solutions · 07 — Absorption, Hitting Times, and Random Walks
#
# Worked solutions for [Chapter 07](../notebooks/07_absorption_hitting_and_random_walks.ipynb). Attempt each exercise before consulting the solutions below.
# %%
from engstoch import models
from engstoch import walks as wk

# %% [markdown]
# ## Exercise 1
#
# **Problem Restatement:** On `models.snakes_and_ladders()`, remove each of the five snakes individually, compute the exact expected game duration from square $0$ via the absorbing fundamental matrix, identify which removal saves the most throws, and explain why using baseline expected visits $N_{0, \text{head}}$.
# %%
base_mod = models.snakes_and_ladders()
base_ab = base_mod["chain"].absorption()
E_base = float(base_ab["expected_steps"][0])
transient_states = base_ab["transient"]
visit_map = {int(sq): float(base_ab["N"][0, idx]) for idx, sq in enumerate(transient_states)}

snakes = {head: tail for head, tail in base_mod["jumps"].items() if tail < head}
ex1_rows = []
for head, tail in sorted(snakes.items()):
    jumps_mod = dict(base_mod["jumps"])
    del jumps_mod[head]
    E_new = float(models.snakes_and_ladders(jumps=jumps_mod)["chain"].absorption()["expected_steps"][0])
    # Note: on the baseline board, landing on `head` immediately teleports to `tail`, so square `head` itself is never occupied at end of turn;
    # the landing frequency on `head` equals sum_i N_{0, i} P_raw(i -> head), which equals visits to `head` when that snake is removed.
    ab_no_snake = models.snakes_and_ladders(jumps=jumps_mod)["chain"].absorption()
    idx_h = ab_no_snake["transient"].index(head)
    hits_without = float(ab_no_snake["N"][0, idx_h])
    ex1_rows.append([f"{head} -> {tail}", head - tail, hits_without, E_new, E_base - E_new])

ex1_rows.sort(key=lambda row: row[3])
print(f"Baseline expected duration (all 5 snakes active): {E_base:.4f} throws")
table(ex1_rows, ["Snake Removed", "Drop (sq)", "Visits if Removed", "New E[Throws]", "Throws Saved"], fmt="%.4f")

assert ex1_rows[0][0] == "35 -> 22"
assert ex1_rows[0][4] > 4.0 and ex1_rows[0][4] > 1.8 * ex1_rows[1][4]

# %% [markdown]
# **Interpretation:** Removing snake `35 -> 22` shortens the expected game by $4.33$ throws (from $20.37$ to $16.04$ throws), more than triple the savings of removing the equally long 13-square snake `17 -> 4` ( $1.17$ throws). Because a die roll overshooting square $36$ forfeits movement, tokens stall on squares $32$ – $35$ (`visit_map[34] = 2.49`), repeatedly exposing players to square $35$ one step shy of victory.
#
# ## Exercise 2
#
# **Problem Restatement:** Simulate $10^4$ symmetric random walks of $n = 10^4$ steps, compute the scaled last visit to the origin $G_n / n = \max\{0 \le k \le n : S_k = 0\} / n$, verify tail and central-interval probabilities against `wk.arcsine_cdf`, and plot the empirical distribution alongside the exact arcsine law.
# %%
n_steps = 10_000
n_paths = 10_000
paths = wk.simple_walk(n_steps, R(721), n_paths=n_paths)
# Vectorized last zero per path: reverse columns and find first zero via argmax
rev_zero_offset = np.argmax((paths == 0)[:, ::-1], axis=1)
last_zero_scaled = (n_steps - rev_zero_offset) / float(n_steps)

ex2_rows = []
for label, emp_p, exact_p in [
    ("P(G_n / n <= 0.10)", float(np.mean(last_zero_scaled <= 0.10)), wk.arcsine_cdf(0.10)),
    ("P(G_n / n >= 0.90)", float(np.mean(last_zero_scaled >= 0.90)), 1.0 - wk.arcsine_cdf(0.90)),
    ("P(0.45 < G_n / n < 0.55)", float(np.mean((last_zero_scaled > 0.45) & (last_zero_scaled < 0.55))), wk.arcsine_cdf(0.55) - wk.arcsine_cdf(0.45)),
    ("Median P(G_n / n <= 0.50)", float(np.mean(last_zero_scaled <= 0.50)), wk.arcsine_cdf(0.50)),
]:
    ex2_rows.append([label, emp_p, exact_p, abs(emp_p - exact_p)])

table(ex2_rows, ["Event", "Monte Carlo", "Arcsine Exact", "Abs Error"], fmt="%.4f")

for row in ex2_rows:
    assert row[3] < 0.018

fig, axes = figure(1, 2, width=6.8, height=3.0)

ax = axes[0]
labels_s = [r[0] for r in ex1_rows]
saved_s = [r[4] for r in ex1_rows]
ypos = np.arange(len(labels_s))
ax.barh(ypos, saved_s, height=0.58, color=COLORS["cobalt"], edgecolor="#222222", lw=0.8)
ax.set_yticks(ypos)
ax.set_yticklabels(labels_s)
ax.invert_yaxis()
ax.set_xlim(0.0, 5.0)
ax.set_xlabel("Expected throws saved (throws)")
ax.set_ylabel("Removed snake (head -> tail)")
panel_label(ax, "(a)", x=0.88, y=0.16)

ax = axes[1]
xg = np.linspace(0.008, 0.992, 300)
ax.hist(last_zero_scaled, bins=40, density=True, color=COLORS["ice"], edgecolor=COLORS["cerulean"], lw=0.7, label=r"MC $G_n / n$ ($n = 10^4$)")
ax.plot(xg, 1.0 / (np.pi * np.sqrt(xg * (1.0 - xg))), color=COLORS["carmine"], lw=1.7, label=r"Arcsine $(\pi\sqrt{x(1-x)})^{-1}$")
ax.set_xlim(0.0, 1.0)
ax.set_ylim(0.0, 3.8)
ax.set_xlabel("Scaled last-zero epoch $G_n / n$ (dimensionless)")
ax.set_ylabel("Probability density $f(x)$")
ax.legend(loc="upper center", fontsize=7.6)
panel_label(ax, "(b)", x=0.07, y=0.95)

show_figure(fig, "sol07_snakes_and_last_zero")

# %% [markdown]
# **Interpretation:** Over $41\%$ of fair $10{,}000$ -step walks have their *final* tie either in the first $1{,}000$ steps ( $\approx 20.5\%$ ) or in the last $1{,}000$ steps ( $\approx 20.5\%$ ), whereas only $6.4\%$ experience their last tie near the midpoint $[0.45 n, 0.55 n]$. Long stretches without lead changes are intrinsic to symmetric martingales rather than evidence of drift.
#
# ## Exercise 3
#
# **Problem Restatement:** Enumerate all $2^{12} = 4096$ paths of length $n = 12$ in pure NumPy, count the paths satisfying $S_1 > 0, \dots, S_{12} > 0$ and $S_{12} = k$ for $k \in \{2, 4, 6, 8, 10, 12\}$, and verify exact equality with $\frac{k}{n}\binom{n}{(n + k)/2}$.
# %%
n_enum = 12
bits = ((np.arange(1 << n_enum)[:, None] >> np.arange(n_enum)) & 1)
steps_all = np.where(bits == 1, 1, -1)
trajectories = np.cumsum(steps_all, axis=1)
strictly_pos = np.all(trajectories > 0, axis=1)

ex3_rows = []
for k_end in (2, 4, 6, 8, 10, 12):
    total_to_k = wk.paths_count(n_enum, k_end)
    brute_pos = int(np.sum(strictly_pos & (trajectories[:, -1] == k_end)))
    ballot_exact = (k_end * total_to_k) // n_enum
    a_votes = (n_enum + k_end) // 2
    b_votes = (n_enum - k_end) // 2
    assert brute_pos == ballot_exact
    assert math.isclose(brute_pos / total_to_k, wk.ballot(a_votes, b_votes), abs_tol=1e-15)
    ex3_rows.append([k_end, total_to_k, brute_pos, ballot_exact, brute_pos / total_to_k])

table(ex3_rows, ["Endpoint k", "Total Paths C(n,(n+k)/2)", "Brute-Force Positive", "Ballot (k/n)C", "Fraction k/n"], fmt="%.4f")
print(f"All 6 endpoints verified identically across 2^{n_enum} = {1 << n_enum} enumerated paths.")

# %% [markdown]
# **Interpretation:** Every strictly positive $n$ -step path ending at $k > 0$ begins with $S_1 = +1$ and never hits $0$ on steps $1 \dots n$. Subtracting trajectories from $(1, 1)$ to $(n, k)$ that touch $0$ (bijected by reflection onto trajectories from $(1, -1)$ to $(n, k)$ ) gives $\binom{n - 1}{(n + k)/2 - 1} - \binom{n - 1}{(n + k)/2} = \frac{k}{n}\binom{n}{(n + k)/2}$ identically.
