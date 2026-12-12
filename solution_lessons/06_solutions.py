# %% [markdown]
# # Solutions · 06 — Long-Run Behaviour and Mixing
#
# Worked solutions for [Chapter 06](../notebooks/06_long_run_behaviour_and_mixing.ipynb). Attempt each exercise before studying the solutions below.
# %%
from engstoch import markov as mk
from engstoch import models

# %% [markdown]
# ## Exercise 1
#
# **Problem Restatement:** For the lazy random walk on an $n$ -vertex cycle ( $P_{ii} = 1/2$, $P_{i,(i \pm 1)\bmod n} = 1/4$ ), compute $t_{\mathrm{mix}}(1/4)$ and $t_{\mathrm{rel}} = 1 / \gamma$ for $n \in \{8, 16, 32, 64, 128\}$, verify $\gamma = \frac{1}{2}(1 - \cos(2\pi / n))$, and demonstrate quadratic $O(n^2)$ diffusive scaling.
# %%
n_vals = [8, 16, 32, 64, 128]
ex1_rows = []
for n_v in n_vals:
    P_cyc = np.zeros((n_v, n_v), dtype=float)
    idx = np.arange(n_v)
    P_cyc[idx, idx] = 0.5
    P_cyc[idx, (idx + 1) % n_v] += 0.25
    P_cyc[idx, (idx - 1) % n_v] += 0.25
    ch_c = mk.MarkovChain(P_cyc)
    sg = ch_c.spectral_gap()
    gap_exact = 0.5 * (1.0 - math.cos(2.0 * math.pi / n_v))
    assert abs(sg["gap"] - gap_exact) < 1e-12
    tmix = ch_c.mixing_time(0.25)
    trel = sg["relaxation_time"]
    ex1_rows.append([n_v, tmix, trel, tmix / (n_v**2), trel / (n_v**2)])

table(ex1_rows, ["Vertices n", "t_mix(1/4)", "t_rel = 1/gamma", "t_mix / n^2", "t_rel / n^2"], fmt="%.4f")

arr1 = np.array(ex1_rows, dtype=float)
slope_mix = float(np.polyfit(np.log(arr1[:, 0]), np.log(arr1[:, 1]), 1)[0])
assert abs(slope_mix - 2.0) < 0.04
assert abs(arr1[-1, 4] - 1.0 / (math.pi**2)) < 0.002

# %% [markdown]
# **Interpretation:** Fourier modes $v_k(j) = e^{2\pi i k j / n}$ diagonalize the circulant transition matrix with eigenvalues $\lambda_k = \frac{1}{2} + \frac{1}{2}\cos(2\pi k / n)$. For $k = \pm 1$, $\gamma = \frac{1}{2}(1 - \cos(2\pi / n)) = \pi^2 / n^2 + O(n^{-4})$, so $t_{\mathrm{rel}} / n^2 \to 1 / \pi^2 \approx 0.1013$ and $t_{\mathrm{mix}}(1/4) / n^2 \to 0.0663$. Because a 1-D random walk advances root-mean-square distance $\sqrt{t}$ in $t$ steps, traversing diameter $n / 2$ requires $O(n^2)$ steps with no logarithmic cutoff.
#
# ## Exercise 2
#
# **Problem Restatement:** Evaluate long-run expected weekly cost for the $(s, S)$ inventory chain across $s \in \{0, \dots, 4\}$ and $S \in \{s + 1, \dots, 15\}$ with holding cost $c_h = 1$, lost-sale penalty $c_{\ell} = 20$, fixed order cost $c_o = 15$, and Poisson demand mean $\mu_D = 2.0$. Find $(s^{\ast}, S^{\ast})$ and verify that it is a true interior minimum.
# %%
def expected_weekly_cost(s: int, S: int, c_h: float = 1.0, c_lost: float = 20.0, c_order: float = 15.0, mean_d: float = 2.0) -> float:
    mod = models.inventory_chain(s=s, S=S, demand_mean=mean_d)
    pi = mod["chain"].stationary()
    pmf = mod["demand_pmf"]
    d_grid = np.arange(len(pmf), dtype=float)
    total = 0.0
    for x_end in range(S + 1):
        stock_after_order = S if x_end <= s else x_end
        order_fee = c_order if x_end <= s else 0.0
        lost_fee = c_lost * float(np.sum(pmf * np.maximum(d_grid - stock_after_order, 0.0)))
        hold_fee = c_h * x_end
        total += float(pi[x_end]) * (order_fee + lost_fee + hold_fee)
    return total


cost_curves = {s_v: [(S_v, expected_weekly_cost(s_v, S_v)) for S_v in range(s_v + 1, 16)] for s_v in range(5)}
all_policies = [(s_v, S_v, c_v) for s_v, pairs in cost_curves.items() for S_v, c_v in pairs]
best_s, best_S, best_cost = min(all_policies, key=lambda t: t[2])

summary_rows = []
for s_v in range(5):
    S_opt, c_opt = min(cost_curves[s_v], key=lambda t: t[1])
    c_at_10 = dict(cost_curves[s_v])[10]
    c_at_12 = dict(cost_curves[s_v])[12]
    summary_rows.append([s_v, S_opt, c_opt, c_at_10, c_at_12])

table(summary_rows, ["Reorder s", "Best S (<=15)", "Min Weekly Cost", "Cost at S = 10", "Cost at S = 12"], fmt="%.4f")
print(f"Global optimum: (s*, S*) = ({best_s}, {best_S}) with weekly cost {best_cost:.4f}")

assert (best_s, best_S) == (2, 10)
assert expected_weekly_cost(2, 10) < expected_weekly_cost(2, 9)
assert expected_weekly_cost(2, 10) < expected_weekly_cost(2, 11)

fig, axes = figure(1, 2, width=6.8, height=3.0)

ax = axes[0]
ax.loglog(arr1[:, 0], arr1[:, 1], "o-", color=COLORS["cobalt"], lw=1.6, ms=5.0, label=r"$t_{\mathrm{mix}}(1/4)$")
ax.loglog(arr1[:, 0], arr1[:, 2], "s--", color=COLORS["crimson"], lw=1.5, ms=4.8, label=r"$t_{\mathrm{rel}} = 1/\gamma$")
slope_triangle(ax, x0=22.0, y0=28.0, slope=2.0, width_decades=0.45, label=r"$n^2$", above=False)
ax.set_ylim(4.0, 3200.0)
ax.set_xlabel("Cycle size $n$ (vertices)")
ax.set_ylabel("Time scale (steps)")
ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.88), fontsize=8.0)
panel_label(ax, "(a)")

ax = axes[1]
for s_v, col in zip(range(5), palette(5)):
    S_list = [p[0] for p in cost_curves[s_v]]
    C_list = [p[1] for p in cost_curves[s_v]]
    ax.plot(S_list, C_list, "o-", color=col, lw=1.4, ms=3.8, label=f"$s = {s_v}$")
ax.plot(best_S, best_cost, "D", color="#111111", ms=6.5, mfc="none", mew=1.6, label=f"Optimum $({best_s}, {best_S})$")
ax.set_xlim(1, 15.5)
ax.set_ylim(8.5, 22.0)
ax.set_xlabel("Order-up-to capacity $S$ (units)")
ax.set_ylabel("Expected weekly cost (cost / wk)")
ax.legend(loc="upper right", ncol=2, fontsize=7.4)
panel_label(ax, "(b)", x=0.14, y=0.95)

show_figure(fig, "sol06_cycle_mixing_and_inventory")

# %% [markdown]
# **Interpretation:** When the search grid stops at $S = 10$, the optimizer lands on the upper boundary $(s, S) = (2, 10)$, leaving it ambiguous whether larger orders reduce cost further. Extending the grid to $S = 15$ confirms that holding costs bend every curve upward past $S = 10$ or $11$, proving $(s^{\ast}, S^{\ast}) = (2, 10)$ (weekly cost $9.0137$, compared with $10.0252$ at the default $(2, 6)$ policy) is a genuine interior minimum.
#
# ## Exercise 3
#
# **Problem Restatement:** Implement sparse adjacency-list PageRank power iteration with dangling-node mass redistribution and damping $d = 0.85$, verify agreement with `mk.pagerank` on `models.web_graph()`, and check the step-to-step $\ell_1$ contraction ratio against $d$.
# %%
def pagerank_sparse(links: dict[int, list[int]], n_nodes: int, damping: float = 0.85, tol: float = 1e-14, max_iter: int = 500) -> dict:
    """Sparse O(|V| + |E|) PageRank power iteration without dense matrix construction."""
    rank = np.full(n_nodes, 1.0 / n_nodes, dtype=float)
    dangling_nodes = [u for u in range(n_nodes) if len(links.get(u, [])) == 0]
    l1_diffs = []

    for it in range(1, max_iter + 1):
        dangling_mass = float(np.sum(rank[dangling_nodes])) if dangling_nodes else 0.0
        nxt = np.full(n_nodes, (1.0 - damping + damping * dangling_mass) / n_nodes, dtype=float)
        for u, targets in links.items():
            deg = len(targets)
            if deg > 0:
                share = damping * rank[u] / deg
                for v in targets:
                    nxt[v] += share
        diff = float(np.sum(np.abs(nxt - rank)))
        l1_diffs.append(diff)
        rank = nxt
        if diff < tol:
            return {"rank": rank, "iterations": it, "l1_diffs": np.array(l1_diffs)}
    return {"rank": rank, "iterations": max_iter, "l1_diffs": np.array(l1_diffs)}


web = models.web_graph()
adj = web["adjacency"]
sparse_links = {i: [int(j) for j in np.flatnonzero(adj[i] > 0)] for i in range(len(adj))}

sp_res = pagerank_sparse(sparse_links, n_nodes=len(adj), damping=0.85, tol=1e-14)
lib_pr = mk.pagerank(adj, damping=0.85)
ratios = sp_res["l1_diffs"][1:] / sp_res["l1_diffs"][:-1]

ex3_rows = [
    [web["pages"][i], sp_res["rank"][i], lib_pr[i], abs(sp_res["rank"][i] - lib_pr[i])]
    for i in range(len(adj))
]
table(ex3_rows, ["Page", "Sparse Power PR", "engstoch PR", "Abs Error"], fmt="%.6e")
print(f"Converged in {sp_res['iterations']} iterations; max contraction ratio = {ratios.max():.4f} <= d = 0.85")

assert np.max(np.abs(sp_res["rank"] - lib_pr)) < 1e-13
assert float(ratios.max()) <= 0.85 + 1e-12

# %% [markdown]
# **Interpretation:** Each sparse sweep touches only the non-zero hyperlinks plus one scalar sum over dangling vertices, matching the dense linear solver to $10^{-14}$ in under 80 iterations. Because the Google operator contracts $\ell_1$ differences on the probability simplex by at most $d = 0.85$ per step, convergence speed depends on $d$ rather than graph size $n$.
