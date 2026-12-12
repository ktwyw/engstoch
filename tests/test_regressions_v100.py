"""Atomic regression tests for all numerical, statistical, and packaging defects fixed in engstoch v1.0.0."""

from __future__ import annotations

import math

import numpy as np
import pytest

import engstoch
from engstoch import brownian as bm
from engstoch import ctmc, des, mcmc, models, qmc, queues, renewal, sde
from engstoch import gaussian as gp
from engstoch import markov as mk
from engstoch import montecarlo as mc
from engstoch import output as oa
from engstoch import poisson as pp
from engstoch import rng as rg
from engstoch import rngtests as rt
from engstoch import special as sf
from engstoch import timeseries as ts
from engstoch import walks as wk


def R(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def test_lazy_plotting_submodule():
    assert engstoch.__version__ == "1.0.0"
    assert hasattr(engstoch, "plotting")
    assert len(engstoch.plotting.JOSEY_COLORS) == 14


def test_special_vectorized_extreme_tails_and_bounds():
    q_chi = sf.chi2_ppf(np.array([0.0, 0.5, 1.0 - 1e-12]), 2.0)
    assert q_chi.shape == (3,)
    assert q_chi[0] == 0.0
    assert q_chi[1] == pytest.approx(2.0 * math.log(2.0), rel=1e-12)
    assert q_chi[2] == pytest.approx(-2.0 * math.log(1e-12), rel=1e-6)
    q_t = sf.t_ppf(np.array([1e-10, 0.5, 1.0 - 1e-10]), 1.0)
    assert q_t.shape == (3,)
    assert q_t[0] == pytest.approx(-q_t[2], rel=1e-10)
    assert q_t[2] == pytest.approx(1.0 / (math.pi * 1e-10), rel=1e-5)
    assert sf.gammainc(2.0, math.inf) == 1.0
    assert sf.gammaincc(2.0, math.inf) == 0.0
    assert sf.ks_sf(1.0, 20) == 0.0
    with pytest.raises(ValueError):
        sf.gammainc(-1.0, 2.0)
    with pytest.raises(ValueError):
        sf.betainc(0.0, 1.0, 0.5)


def test_rng_beta_small_shapes_and_validation():
    g = R(101)
    b = rg.beta(0.001, 0.001, g.standard_normal, g, 5000)
    assert np.all(np.isfinite(b))
    assert float(b.mean()) == pytest.approx(0.5, abs=0.03)
    assert np.all(rg.geometric(1.0, g, 8) == 1)
    p_big = rg.poisson(50000.0, g, 4000)
    assert float(p_big.mean()) == pytest.approx(50000.0, rel=0.01)
    with pytest.raises(ValueError):
        rg.LCG(16807, 0, 2**31 - 1, seed=0)


def test_rngtests_autocorrelation_large_lag_variance_and_domain_guards():
    z_vals = [rt.autocorrelation_test(R(1000 + k).random(400), lag=200)["z"] for k in range(600)]
    assert float(np.var(z_vals, ddof=1)) == pytest.approx(1.0, abs=0.15)
    with pytest.raises(ValueError):
        rt.autocorrelation_test(R(0).random(20), lag=20)
    with pytest.raises(ValueError):
        rt.chi_square_uniform(np.array([-0.1, 0.2, 0.5]))
    with pytest.raises(ValueError):
        rt.serial_test(np.array([0.1, 1.0, 0.3, 0.4]))


def test_montecarlo_two_stage_stratified_budget_and_is_overflow():
    g = R(202)
    st = mc.stratified(np.exp, 100, 3, g, "proportional")
    assert st["n_main"] == 100
    assert int(st["allocation"].sum()) == 100
    ny = mc.stratified(np.exp, 100, 3, g, "neyman", pilot=25)
    assert ny["n_main"] == 100
    assert ny["n_evaluations"] == 175
    isr = mc.importance_sampling(
        lambda x: np.ones_like(x),
        lambda x: np.full_like(x, 900.0),
        lambda n: R(303).normal(size=n),
        lambda x: np.zeros_like(x),
        200,
        self_normalised=True,
    )
    assert math.isfinite(isr["ess"])
    assert isr["ess"] == pytest.approx(200.0)


def test_qmc_high_dimension_halton_and_korobov_alpha4():
    h30 = qmc.halton(16, 30, scramble="permute")
    assert h30.shape == (16, 30)
    k4 = qmc.search_korobov(31, 3, alpha=4)
    assert 1 <= k4["a"] < 31
    assert k4["criterion"] > 0.0
    with pytest.raises(ValueError):
        qmc.search_korobov(31, 3, alpha=3)


def test_ctmc_uniformisation_no_subnormal_underflow_and_reducible_guards():
    Q = np.array([[-200.0, 150.0, 50.0], [80.0, -180.0, 100.0], [60.0, 90.0, -150.0]])
    c = ctmc.CTMC(Q)
    un = c.uniformisation(3.72, tol=1e-13)  # L * t = 744.0 (exp(-744) is subnormal)
    ref = c.transition_matrix(3.72)
    assert np.max(np.abs(un["P"] - ref)) < 1e-11
    assert np.allclose(un["P"].sum(axis=1), 1.0, atol=1e-12)
    c_abs = ctmc.CTMC([[0.0, 0.0], [2.0, -2.0]])
    assert c_abs.stationary().tolist() == [1.0, 0.0]
    assert c_abs.stationary_via_jump_chain().tolist() == [1.0, 0.0]
    c_two = ctmc.CTMC([[0.0, 0.0], [0.0, 0.0]])
    with pytest.raises(ValueError):
        c_two.stationary()
    tl = ctmc.tau_leap([5], [[1]], lambda x: np.array([1.0]), 1.2, 0.5, R(404))
    assert tl["t"][-1] == pytest.approx(1.2)


def test_markov_spectral_gap_periodic_and_single_state():
    eh = models.ehrenfest(6)["chain"]
    sg = eh.spectral_gap()
    assert sg["gap"] == pytest.approx(0.0, abs=1e-14)
    assert math.isinf(sg["relaxation_time"])
    s1 = mk.MarkovChain([[1.0]]).spectral_gap()
    assert s1["gap"] == 1.0


def test_walks_ruin_overflow_and_combinatorial_bounds():
    p_ruin = wk.ruin_probability(10, 1000, 0.01)
    assert 0.9999 < p_ruin <= 1.0
    dur = wk.ruin_duration(10, 1000, 0.01)
    assert dur == pytest.approx(10.0 / 0.98, rel=1e-4)
    assert wk.reflection_touching(4, 0, 2) == wk.paths_count(4, 2)
    assert wk.reflection_touching(4, 1, 2) == wk.paths_count(4, 2)
    assert wk.max_distribution(10, 0) == 1.0
    assert wk.max_distribution(10, -2) == 1.0
    assert wk.ballot(3, 5) == 0.0
    assert wk.ballot(4, 4) == 0.0


def test_queues_number_in_system_abandonment_and_heavy_mmck():
    arr = np.array([0.0, 0.2, 0.4, 0.6])
    srv = np.array([1.0, 1.0, 1.0, 1.0])
    pat = np.array([5.0, 0.05, 5.0, 0.05])
    sim = queues.simulate_ggc(arr, srv, 1, patience=pat)
    t_after = np.array([10.0, 20.0])
    assert queues.number_in_system(arr, sim["depart"], t_after).tolist() == [0, 0]
    assert queues.number_in_system(arr, sim["exit"], t_after).tolist() == [0, 0]
    heavy = queues.mmck(50.0, 2.0, 5, 1000)
    assert np.all(np.isfinite(heavy["p"]))
    assert heavy["p"].sum() == pytest.approx(1.0)
    assert queues.mmck(0.0, 2.0, 3, 10)["W"] == pytest.approx(0.5)
    assert queues.erlang_c(0, 0.0) == 0.0
    with pytest.raises(ValueError):
        queues.mmc_wait_cdf(1.0, 5.0, 1.0, 4)
    with pytest.raises(ValueError):
        queues.kingman(1.2, 1.0, 1.0, 1.0)


def test_des_call_centre_window_and_thinning_bound():
    with pytest.raises(ValueError):
        des.call_centre(lambda t: 10.0, 5.0, lambda r: 0.1, 4, 2.0, R(505))
    cc = des.call_centre(
        lambda t: 60.0,
        60.0,
        lambda r: r.exponential(1.0 / 15.0),
        6,
        20.0,
        R(506),
        t_start=8.0,
    )
    assert cc["mean_busy"] == pytest.approx(4.0, rel=0.25)


def test_output_iat_antithetic_ar1_and_constant_series():
    e = R(606).normal(size=20000)
    x = np.empty_like(e)
    x[0] = e[0]
    for k in range(1, len(e)):
        x[k] = -0.9 * x[k - 1] + e[k]
    res = oa.iat(x)
    assert res["tau"] > 0.0
    assert res["ess"] > 0.0
    assert res["std_error_tau"] >= 0.0
    g_res = oa.iat_geyer(x)
    assert g_res["tau"] > 0.0
    c_res = oa.iat(np.ones(200))
    assert c_res["tau"] == 1.0
    assert oa.gelman_rubin(np.ones((3, 50)))["R_hat"] == 1.0


def test_brownian_ou_zero_theta_overflow_free_fpt_and_barrier_above_strike():
    ou0 = bm.ou_exact(1.5, 0.0, 0.0, 0.8, 2.0, 20, 40000, R(707))
    mom0 = bm.ou_moments(1.5, 0.0, 0.0, 0.8, 2.0)
    assert mom0["mean"] == pytest.approx(1.5)
    assert mom0["var"] == pytest.approx(0.8**2 * 2.0)
    assert float(ou0[:, -1].var()) == pytest.approx(mom0["var"], rel=0.03)
    assert bm.max_cdf(-0.5, 1.0) == 1.0
    fpt = bm.first_passage_cdf(5.0, a=20.0, drift=5.0, sigma=0.5)  # 2*mu*a/sigma^2 = 800
    assert math.isfinite(fpt)
    assert 0.8 < fpt <= 1.0
    assert bm.down_and_out_call(85.0, 100.0, 90.0, 0.05, 0.2, 1.0) == 0.0
    # Barrier above strike: B = 105 > K = 90, S0 = 120
    c_rr = bm.down_and_out_call(120.0, 90.0, 105.0, 0.05, 0.2, 1.0)
    paths = bm.gbm(120.0, 0.05, 0.2, 1.0, 250, 30000, R(708))
    lw = np.log(paths)
    lb = math.log(105.0)
    dt = 1.0 / 250.0
    pcross = np.exp(-2.0 * np.maximum(lw[:, :-1] - lb, 0.0) * np.maximum(lw[:, 1:] - lb, 0.0) / (0.04 * dt))
    alive = np.all(paths > 105.0, axis=1) & np.all(R(709).random(pcross.shape) >= pcross, axis=1)
    c_mc = math.exp(-0.05) * float(np.mean(np.maximum(paths[:, -1] - 90.0, 0.0) * alive))
    assert c_mc == pytest.approx(c_rr, rel=0.03)


def test_sde_strong_order_lcm_grid_and_vector_sde():
    a = lambda t, x: 0.05 * x  # noqa: E731
    b = lambda t, x: 0.3 * x  # noqa: E731
    bx = lambda t, x: 0.3 + 0.0 * x  # noqa: E731
    exact = lambda t, W: np.exp((0.05 - 0.045) * t + 0.3 * W)  # noqa: E731
    so = sde.strong_order(a, b, exact, 1.0, 1.0, [10, 20, 50, 100], 3000, R(808), scheme="milstein", diffusion_dx=bx)
    assert so["order"] == pytest.approx(1.0, abs=0.12)
    # 2-D vector GBM with 2 Brownian drivers
    av = lambda t, x: 0.05 * x  # noqa: E731
    bv = lambda t, x: 0.2 * x  # noqa: E731
    exact_v = lambda t, W: np.exp((0.05 - 0.02) * t + 0.2 * W)  # noqa: E731
    sov = sde.strong_order(av, bv, exact_v, [1.0, 1.0], 1.0, [16, 32, 64, 128], 2000, R(809))
    assert sov["order"] == pytest.approx(0.5, abs=0.12)


def test_timeseries_select_p0_and_mcmc_nan_safety():
    white = R(0).normal(size=1000)
    sel = ts.select_ar_order(white, 6)
    assert sel["p"] == 0
    assert sel["orders"].tolist() == list(range(7))
    assert ts.select_ar_order(R(5).normal(size=1000), 6, criterion="bic")["p"] == 0
    p0_rate = np.mean([ts.select_ar_order(R(2000 + k).normal(size=600), 5)["p"] == 0 for k in range(60)])
    assert p0_rate > 0.55
    with pytest.raises(ValueError):
        ts.arma_acov([1.1], [], 5)
    assert mcmc.onsager_energy(0.0) == 0.0
    rw = mcmc.metropolis(
        lambda z: -0.5 * float(np.sum(z**2)) if abs(z[0]) < 2.5 else -math.inf,
        [0.0],
        2000,
        1.0,
        R(910),
        adapt_until=500,
    )
    assert np.all(np.isfinite(rw["chain"]))
    assert np.all(np.isfinite(rw["final_scale"]))


def test_poisson_renewal_and_gp_condition_guards():
    assert pp.nearest_neighbour_cdf(-1.0, 2.0) == 0.0
    assert pp.dispersion_test([0, 0, 0, 0])["p_value"] == 1.0
    with pytest.raises(ValueError):
        renewal.age_replacement_cost(0.0, lambda s: np.exp(-s), 1.0, 5.0)
    assert renewal.equilibrium_cdf(-1.0, lambda s: np.exp(-s), 1.0)[0] == 0.0
    xo = np.array([0.0, 1.0, 2.0])
    yo = np.array([0.5, -0.2, 0.8])
    post = gp.condition(gp.squared_exponential, xo, yo, np.array([0.7]), noise_var=0.02, ell=0.8)
    K_exact = gp.cov_matrix(gp.squared_exponential, xo, ell=0.8) + 0.02 * np.eye(3)
    Ks = gp.cov_matrix(gp.squared_exponential, xo, np.array([0.7]), ell=0.8)
    assert post["mean"][0] == pytest.approx(float((Ks.T @ np.linalg.solve(K_exact, yo))[0]), rel=1e-14)
