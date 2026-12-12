"""Regenerate all landing-page and book-intro visuals in docs/images/ using engstoch and engstoch.plotting.

Run:
    python tools/make_images.py
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from engstoch import brownian as bm  # noqa: E402
from engstoch import ctmc, datasets, mcmc, models, qmc, queues, sde  # noqa: E402
from engstoch import poisson as pp  # noqa: E402
from engstoch import rng as rg  # noqa: E402
from engstoch.plotting import COLORS, figure, palette, panel_label, slope_triangle, use_style  # noqa: E402

OUT = ROOT / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)


def hero() -> None:
    """Animated Brownian paths growing on [0, t_k] paired with instantaneous running-maximum reflection law."""
    use_style()
    rng = np.random.default_rng(7)
    n, n_paths = 360, 600
    t = np.linspace(0.0, 1.0, n + 1)
    W = bm.paths(1.0, n, n_paths, rng)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.6, 3.2), dpi=95, gridspec_kw={"width_ratios": [1.55, 1.0]}, constrained_layout=True
    )
    cols = palette(6)
    lines = [ax1.plot([], [], lw=0.95, color=cols[j % len(cols)], alpha=0.82)[0] for j in range(12)]
    ax1.axhline(1.0, color=COLORS["crimson"], ls="--", lw=1.1, label="Barrier $a = 1$")
    ax1.axhline(0.0, color="#888888", ls=":", lw=0.8)
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(-2.9, 2.9)
    ax1.set_xlabel("Time $t$ (-)")
    ax1.set_ylabel("Brownian state $W_t$ (-)")
    ax1.legend(loc="lower left", fontsize=8.0)
    panel_label(ax1, "(a)")

    a_grid = np.linspace(0.0, 2.8, 180)
    ax2.plot(a_grid, bm.max_cdf(a_grid, 1.0), "--", color="#888888", lw=1.1, label=r"$t = 1$ limit")
    (theo_ln,) = ax2.plot([], [], "-", color=COLORS["cobalt"], lw=1.7, label=r"$2(1 - \Phi(a/\sqrt{t}))$")
    (emp_ln,) = ax2.plot([], [], "-", color=COLORS["crimson"], lw=1.6, label="Empirical (600 paths)")
    time_txt = ax2.text(0.96, 0.56, "", transform=ax2.transAxes, ha="right", va="center", fontsize=8.3)
    ax2.set_xlim(0.0, 2.8)
    ax2.set_ylim(0.0, 1.04)
    ax2.set_xlabel("Threshold $a$ (-)")
    ax2.set_ylabel(r"$\mathbb{P}(\max_{s \leq t} W_s \geq a)$ (-)")
    ax2.legend(loc="upper right", fontsize=7.6)
    panel_label(ax2, "(b)")

    frames = 54

    def update(f: int):
        k = max(2, int(round((f + 1) / frames * n)))
        tk = float(t[k])
        for j, ln in enumerate(lines):
            ln.set_data(t[: k + 1], W[j, : k + 1])
        mx = W[:, : k + 1].max(axis=1)
        emp = np.mean(mx[:, None] >= a_grid[None, :], axis=0)
        theo_ln.set_data(a_grid, bm.max_cdf(a_grid, tk))
        emp_ln.set_data(a_grid, emp)
        time_txt.set_text(f"$t = {tk:.2f}$")
        return [*lines, theo_ln, emp_ln, time_txt]

    anim = FuncAnimation(fig, update, frames=frames, blit=True)
    anim.save(OUT / "hero.gif", writer=PillowWriter(fps=12))
    plt.close(fig)


def checks_overview() -> None:
    """Horizontal stacked bar chart of the 3-tier stratified validation report (docs/VALIDATION.md)."""
    use_style()
    val_path = ROOT / "docs" / "VALIDATION.md"
    text = val_path.read_text(encoding="utf-8")
    sections: dict[str, dict[str, int]] = {}
    current = None
    for line in text.splitlines():
        if line.startswith("## ") and line != "## Stratified Summary":
            current = line[3:].strip()
            sections[current] = {"T1": 0, "T2": 0, "T3": 0}
        elif current and line.startswith("| T") and "| pass |" in line:
            m = re.match(r"\|\s*(T[123])\s*\|", line)
            if m:
                sections[current][m.group(1)] += 1

    names = list(sections.keys())[::-1]
    t1 = np.array([sections[k]["T1"] for k in names])
    t2 = np.array([sections[k]["T2"] for k in names])
    t3 = np.array([sections[k]["T3"] for k in names])
    total = int(t1.sum() + t2.sum() + t3.sum())

    fig, ax = figure(1, 1, width=6.8, height=4.4)
    y = np.arange(len(names))
    ax.barh(y, t1, height=0.68, color=COLORS["indigo"], label=f"Tier 1: Analytical & orders ({int(t1.sum())})")
    ax.barh(y, t2, left=t1, height=0.68, color=COLORS["cerulean"], label=f"Tier 2: SciPy reference ({int(t2.sum())})")
    ax.barh(
        y,
        t3,
        left=t1 + t2,
        height=0.68,
        color=COLORS["coral"],
        label=f"Tier 3: MC, DES, MCMC & data ({int(t3.sum())})",
    )
    totals = t1 + t2 + t3
    for yi, tot in zip(y, totals):
        ax.text(tot + 0.35, yi, str(int(tot)), va="center", ha="left", fontsize=8.0, color="#333333")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.3)
    ax.set_xlim(0, int(totals.max()) + 12.0)
    ax.set_xlabel(f"Passing verification checks ({total} / {total} total)")
    ax.legend(loc="lower right", fontsize=7.9)
    fig.savefig(OUT / "checks_overview.png", dpi=200)
    plt.close(fig)


def randu() -> None:
    """Orthographic edge-on view revealing all 15 Marsaglia hyperplanes of RANDU vs Park-Miller."""
    use_style()
    u = rg.LCG.randu(1).random(18_000).reshape(-1, 3)
    p = rg.LCG.park_miller(1).random(18_000).reshape(-1, 3)
    fig = plt.figure(figsize=(6.8, 3.35), constrained_layout=True)
    specs = (
        ("(a) RANDU ($a = 65539,\\; m = 2^{31}$)", u, COLORS["crimson"]),
        ("(b) Park-Miller ($a = 16807,\\; m = 2^{31}-1$)", p, COLORS["cobalt"]),
    )
    for idx, (title, pts, col) in enumerate(specs, start=1):
        ax = fig.add_subplot(1, 2, idx, projection="3d")
        ax.set_proj_type("ortho")
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=1.1, c=col, alpha=0.65, linewidths=0)
        # View vector at elev = 16 deg, azim = 57.83 deg is strictly orthogonal to plane normal (9, -6, 1)
        ax.view_init(elev=16.0, azim=57.83)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_zlim(0, 1)
        ax.set_xticks([0.0, 0.5, 1.0])
        ax.set_yticks([0.0, 0.5, 1.0])
        ax.set_zticks([0.0, 0.5, 1.0])
        ax.tick_params(labelsize=7.2, pad=0)
        ax.set_xlabel("$u_k$", fontsize=8.5, labelpad=-3)
        ax.set_ylabel("$u_{k+1}$", fontsize=8.5, labelpad=-3)
        ax.set_zlabel("$u_{k+2}$", fontsize=8.5, labelpad=-3)
        ax.set_title(title, fontsize=9.2, pad=2)
    fig.savefig(OUT / "randu.png", dpi=200)
    plt.close(fig)


def qmc_points() -> None:
    """512 pseudo-random points vs 512 Sobol (0, 9, 2)-net points with exact L2-star discrepancies."""
    use_style()
    x_mc = np.random.default_rng(1).random((512, 2))
    x_sb = qmc.sobol(512, 2)
    d_mc = qmc.l2_star_discrepancy(x_mc)
    d_sb = qmc.l2_star_discrepancy(x_sb)

    fig, (ax1, ax2) = figure(1, 2, width=6.6, height=3.15)
    for ax, pts, col, lbl, title in (
        (ax1, x_mc, COLORS["crimson"], "(a)", f"Pseudo-random ($D_n^{{\\ast}} = {d_mc:.4f}$)"),
        (ax2, x_sb, COLORS["cobalt"], "(b)", f"Sobol net ($D_n^{{\\ast}} = {d_sb:.4f}$, {d_mc / d_sb:.1f}x lower)"),
    ):
        for g in np.linspace(0.25, 0.75, 3):
            ax.axhline(g, color=COLORS["ice"], lw=0.7, zorder=1)
            ax.axvline(g, color=COLORS["ice"], lw=0.7, zorder=1)
        ax.scatter(pts[:, 0], pts[:, 1], s=7.0, color=col, alpha=0.82, linewidths=0, zorder=3)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_xticks([0.0, 0.5, 1.0])
        ax.set_yticks([0.0, 0.5, 1.0])
        ax.set_xlabel("Coordinate $u_1$ (-)")
        ax.set_ylabel("Coordinate $u_2$ (-)")
        ax.set_title(title, fontsize=9.2)
        panel_label(
            ax,
            lbl,
            x=0.04,
            y=0.95,
            bbox={"boxstyle": "round,pad=0.16", "facecolor": "white", "edgecolor": "none", "alpha": 0.88},
        )
    fig.savefig(OUT / "qmc.png", dpi=200)
    plt.close(fig)


def sir() -> None:
    """Gillespie SIR trajectories highlighting minor stochastic fade-outs vs major outbreaks and final-size bimodal law."""
    use_style()
    N, beta, gamma, I0 = 500, 0.30, 0.10, 2
    model = models.sir(N=N, beta=beta, gamma=gamma, I0=I0)
    fig, (ax1, ax2) = figure(1, 2, width=6.8, height=3.0)

    minor_labeled, major_labeled = False, False
    for seed in range(45):
        r = ctmc.gillespie(model["x0"], model["stoich"], model["propensity"], 160.0, np.random.default_rng(seed))
        final_r = int(r["x"][-1, 2])
        if final_r < 40:
            lbl = "Minor fade-out ($R_{\\infty} < 40$)" if not minor_labeled else None
            ax1.step(r["t"], r["x"][:, 1], where="post", color=COLORS["cerulean"], lw=1.2, alpha=0.85, label=lbl, zorder=4)
            minor_labeled = True
        else:
            lbl = "Major epidemic" if not major_labeled else None
            ax1.step(r["t"], r["x"][:, 1], where="post", color=COLORS["crimson"], lw=0.85, alpha=0.45, label=lbl, zorder=2)
            major_labeled = True
    ax1.set_xlim(0.0, 130.0)
    ax1.set_ylim(0.0, 225.0)
    ax1.set_xlabel("Time $t$ (days)")
    ax1.set_ylabel("Infectious count $I(t)$ (-)")
    ax1.legend(loc="upper right", fontsize=7.8)
    panel_label(ax1, "(a)")

    finals = np.array(
        [
            ctmc.gillespie(model["x0"], model["stoich"], model["propensity"], 200.0, np.random.default_rng(200 + k))["x"][
                -1, 2
            ]
            / N
            for k in range(350)
        ]
    )
    r_inf = float(brentq(lambda z: 1.0 - z - (1.0 - I0 / N) * math.exp(-3.0 * z), 0.5, 1.0))
    ax2.hist(finals, bins=np.linspace(0.0, 1.0, 26), color=COLORS["cobalt"], edgecolor="white", lw=0.5, alpha=0.88)
    ax2.axvline(r_inf, color=COLORS["crimson"], ls="--", lw=1.4, label=f"Kermack-McKendrick $r_{{\\infty}} = {r_inf:.2f}$")
    ax2.set_xlim(0.0, 1.02)
    ax2.set_xlabel("Final outbreak fraction $R(\\infty) / N$ (-)")
    ax2.set_ylabel("Realisations (of 350)")
    ax2.legend(loc="upper center", fontsize=7.6)
    panel_label(ax2, "(b)")
    fig.savefig(OUT / "sir.png", dpi=200)
    plt.close(fig)


def strong_order() -> None:
    """Euler-Maruyama O(h^{1/2}) vs Milstein O(h^1) strong convergence on coupled Brownian paths."""
    use_style()
    a = lambda t, x: 0.1 * x  # noqa: E731
    b = lambda t, x: 0.5 * x  # noqa: E731
    bx = lambda t, x: 0.5 + 0.0 * x  # noqa: E731
    ex = lambda t, W: np.exp((0.1 - 0.125) * t + 0.5 * W)  # noqa: E731
    steps = [8, 16, 32, 64, 128, 256, 512]
    e = sde.strong_order(a, b, ex, 1.0, 1.0, steps, 4000, np.random.default_rng(2))
    m = sde.strong_order(a, b, ex, 1.0, 1.0, steps, 4000, np.random.default_rng(2), "milstein", bx)

    fig, ax = figure(1, 1, width=4.8, height=3.2)
    ax.loglog(
        e["h"], e["error"], "o-", color=COLORS["cobalt"], label=f"Euler-Maruyama (slope {e['order']:.2f})"
    )
    ax.loglog(m["h"], m["error"], "s-", color=COLORS["crimson"], label=f"Milstein (slope {m['order']:.2f})")
    slope_triangle(ax, 1.0 / 64.0, 0.0125, 0.5, width_decades=0.45, label=r"$O(h^{1/2})$", above=False)
    slope_triangle(ax, 1.0 / 64.0, 0.00042, 1.0, width_decades=0.45, label=r"$O(h^1)$", above=False)
    ax.set_ylim(6e-5, 1.2e-1)
    ax.set_xlabel("Step size $h = T / N$ (-)")
    ax.set_ylabel(r"Strong error $\mathbb{E}[|X_N - X(T)|]$ (-)")
    ax.legend(loc="upper left", fontsize=8.0)
    fig.savefig(OUT / "sde_order.png", dpi=200)
    plt.close(fig)


def ising() -> None:
    """2 x 2 Ising phase transition gallery: three spin lattices + Onsager-Yang spontaneous magnetisation curve."""
    use_style()
    spin_cmap = ListedColormap([COLORS["ice"], COLORS["indigo"]])
    fig, axes = figure(2, 2, width=6.6, height=5.4)
    configs = (
        (axes[0, 0], 0.32, "hot", "(a)", r"Disordered ($\beta = 0.32 < \beta_c$)"),
        (axes[0, 1], mcmc.BETA_C, "hot", "(b)", r"Critical ($\beta = \beta_c \approx 0.441$)"),
        (axes[1, 0], 0.55, "cold", "(c)", r"Ordered ($\beta = 0.55 > \beta_c$)"),
    )
    for ax, beta_val, init_mode, lbl, title in configs:
        r = mcmc.ising(80, beta_val, 600, np.random.default_rng(3), "heatbath", start=init_mode)
        # Align dominant spin sign for consistent visual comparison
        spins = r["spins"] if r["spins"].sum() >= 0 else -r["spins"]
        ax.imshow(spins, cmap=spin_cmap, vmin=-1, vmax=1, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=9.2)
        panel_label(
            ax,
            lbl,
            x=0.04,
            y=0.94,
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
        )

    ax4 = axes[1, 1]
    beta_fine = np.linspace(0.24, 0.64, 240)
    m_ons = np.array([mcmc.onsager_magnetisation(float(b)) for b in beta_fine])
    beta_mc = np.array([0.26, 0.32, 0.38, 0.42, 0.441, 0.46, 0.50, 0.56, 0.62])
    m_mc = []
    for k, b in enumerate(beta_mc):
        sim = mcmc.ising(32, float(b), 1200, np.random.default_rng(100 + k), "heatbath", start="cold")
        m_mc.append(float(np.mean(np.abs(sim["magnetisation"][300:]))))
    ax4.plot(beta_fine, m_ons, "-", color=COLORS["crimson"], lw=1.7, label="Onsager-Yang exact")
    ax4.plot(beta_mc, m_mc, "o", color=COLORS["cobalt"], ms=5.2, label="Heat-bath ($32\\times 32$)")
    ax4.axvline(mcmc.BETA_C, color="#666666", ls="--", lw=1.0, label=r"$\beta_c = \frac{1}{2}\ln(1+\sqrt{2})$")
    ax4.set_xlim(0.24, 0.64)
    ax4.set_ylim(-0.04, 1.06)
    ax4.set_xlabel(r"Inverse temperature $\beta$ (-)")
    ax4.set_ylabel(r"Magnetisation $\langle |m| \rangle$ (-)")
    ax4.legend(loc="lower right", fontsize=7.6)
    panel_label(ax4, "(d)", x=0.04, y=0.94)
    fig.savefig(OUT / "ising.png", dpi=200)
    plt.close(fig)


def call_centre() -> None:
    """Capstone summary: full-horizon [8, 20] arrival intensity stairs and hourly staffing requirement."""
    use_style()
    cc = pd.read_csv(datasets.path("call_centre.csv"), comment="#")
    edges = np.arange(8.0, 20.01, 0.5)
    # Keep all arrivals (including handle_min == 0 dropped calls); exclude Day 8 outage for Tue-Fri profile
    days = [g.arrival_h.to_numpy() for _, g in cc[(cc.weekday != "Mon") & (cc.day != 8)].groupby("day")]
    ie = pp.intensity_estimate(days, edges)

    fig, (ax1, ax2) = figure(1, 2, width=6.8, height=3.0)
    lo = ie["rate"] - 2.0 * ie["std_error"]
    hi = ie["rate"] + 2.0 * ie["std_error"]
    ax1.fill_between(
        edges,
        np.r_[lo, lo[-1]],
        np.r_[hi, hi[-1]],
        step="post",
        color=COLORS["ice"],
        alpha=0.9,
        label=r"Empirical $\pm 2\,\mathrm{SE}$",
    )
    ax1.stairs(ie["rate"], edges, baseline=None, color=COLORS["cobalt"], lw=1.7, label="15 clean Tue-Fri logs")
    tt = np.linspace(8.0, 20.0, 300)
    ax1.plot(tt, models.call_centre_rate(tt), "--", color=COLORS["crimson"], lw=1.3, label="True rate $\\lambda(t)$")
    ax1.set_xlim(8.0, 20.0)
    ax1.set_ylim(0.0, 175.0)
    ax1.set_xlabel("Time of day $t$ (h)")
    ax1.set_ylabel("Arrival rate $\\lambda(t)$ (calls/h)")
    ax1.legend(loc="upper right", fontsize=7.5)
    panel_label(ax1, "(a)")

    # Hourly SIPP Erlang-C vs offered load a(t) = lambda(t) / mu (mean handle 4 min -> mu = 15/h)
    h_edges = np.arange(8.0, 20.01, 1.0)
    ie_h = pp.intensity_estimate(days, h_edges)
    mu_hr = 15.0
    load = ie_h["rate"] / mu_hr
    c_sipp = np.array([queues.staffing(float(lam_h), mu_hr, 0.80, 20.0 / 3600.0)["c"] for lam_h in ie_h["rate"]])
    ax2.stairs(c_sipp, h_edges, baseline=None, color=COLORS["crimson"], lw=1.7, label="SIPP Erlang-C agents $c(t)$")
    ax2.stairs(load, h_edges, baseline=None, color=COLORS["cobalt"], lw=1.5, ls="--", label="Offered load $a(t) = \\lambda / \\mu$")
    ax2.set_xlim(8.0, 20.0)
    ax2.set_ylim(0.0, 16.0)
    ax2.set_xlabel("Time of day $t$ (h)")
    ax2.set_ylabel("Agents / offered load (Erlangs)")
    ax2.legend(loc="upper right", fontsize=7.5)
    panel_label(ax2, "(b)")
    fig.savefig(OUT / "call_centre.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    hero()
    checks_overview()
    randu()
    qmc_points()
    sir()
    strong_order()
    ising()
    call_centre()
    for f in sorted(OUT.iterdir()):
        print(f"{f.name:<22} {f.stat().st_size / 1024:7.1f} kB")
