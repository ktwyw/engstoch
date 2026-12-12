"""Brownian motion and the processes built from it.

Paths by independent Gaussian increments; Levy's midpoint (Brownian-bridge) construction, which refines a
coarse path without changing it; the Brownian bridge; Donsker's scaled random walk; geometric Brownian
motion and the Ornstein-Uhlenbeck process sampled exactly on any grid; the reflection principle (the law of
the running maximum) and the first-passage time to a level (Levy's distribution; inverse Gaussian with drift);
quadratic and total variation along refining partitions; the Karhunen-Loeve expansion; and the
Brownian-bridge crossing probability that corrects discretely monitored barrier problems.

>>> import numpy as np
>>> from engstoch import brownian as bm
>>> W = bm.paths(1.0, 1000, 2000, np.random.default_rng(0))
>>> bool(abs(np.var(W[:, -1]) - 1.0) < 0.1)
True
"""

from __future__ import annotations

import math

import numpy as np

from .special import erfcx, norm_cdf


def paths(T: float, n_steps: int, n_paths: int, rng, sigma: float = 1.0, drift: float = 0.0) -> np.ndarray:
    """Brownian motion with drift on a uniform grid: array (n_paths, n_steps + 1) starting at 0."""
    if T < 0.0 or n_steps < 1 or sigma < 0.0:
        raise ValueError("require T >= 0, n_steps >= 1, and sigma >= 0")
    dt = T / n_steps
    inc = drift * dt + sigma * math.sqrt(dt) * rng.standard_normal((n_paths, n_steps))
    return np.hstack([np.zeros((n_paths, 1)), np.cumsum(inc, axis=1)])


def time_grid(T: float, n_steps: int) -> np.ndarray:
    return np.linspace(0.0, T, n_steps + 1)


def refine(W, T: float, rng) -> np.ndarray:
    """Levy's construction: insert a midpoint between each pair of grid values, W_mid = (W_a + W_b)/2 + N(0, dt/4),
    keeping the existing values. Repeating doubles the resolution of the same path."""
    W = np.atleast_2d(np.asarray(W, float))
    n = W.shape[1] - 1
    dt = T / n
    mid = 0.5 * (W[:, :-1] + W[:, 1:]) + math.sqrt(dt / 4.0) * rng.standard_normal((W.shape[0], n))
    out = np.empty((W.shape[0], 2 * n + 1))
    out[:, ::2] = W
    out[:, 1::2] = mid
    return out


def bridge_construction(T: float, levels: int, n_paths: int, rng) -> np.ndarray:
    """Brownian paths on 2^levels steps by successive midpoint refinement from W_0 = 0, W_T ~ N(0, T)."""
    W = np.column_stack([np.zeros(n_paths), math.sqrt(T) * rng.standard_normal(n_paths)])
    for _ in range(levels):
        W = refine(W, T, rng)
    return W


def bridge(T: float, n_steps: int, n_paths: int, rng, a: float = 0.0, b: float = 0.0) -> np.ndarray:
    """Brownian bridge from a at 0 to b at T: B_t = a + W_t - (t/T)(W_T - (b - a)); covariance s(T - t)/T."""
    if T <= 0.0:
        raise ValueError("T must be positive")
    W = paths(T, n_steps, n_paths, rng)
    t = time_grid(T, n_steps)
    return a + W - (t / T) * (W[:, -1:] - (b - a))


def donsker(n: int, n_paths: int, rng) -> np.ndarray:
    """Scaled simple random walk S_{floor(nt)} / sqrt(n) on t in [0, 1]: converges to Brownian motion."""
    if n < 1:
        raise ValueError("n must be at least 1")
    steps = rng.choice(np.array([-1.0, 1.0]), (n_paths, n))
    return np.hstack([np.zeros((n_paths, 1)), np.cumsum(steps, axis=1)]) / math.sqrt(n)


def gbm(S0: float, mu: float, sigma: float, T: float, n_steps: int, n_paths: int, rng) -> np.ndarray:
    """Geometric Brownian motion dS = mu S dt + sigma S dW, exactly: S_t = S0 exp((mu - sigma^2/2) t + sigma W_t)."""
    W = paths(T, n_steps, n_paths, rng)
    t = time_grid(T, n_steps)
    return S0 * np.exp((mu - 0.5 * sigma**2) * t + sigma * W)


def ou_exact(x0: float, theta: float, mu: float, sigma: float, T: float, n_steps: int, n_paths: int, rng) -> np.ndarray:
    """Ornstein-Uhlenbeck dX = theta (mu - X) dt + sigma dW sampled exactly: an AR(1) with coefficient
    e^{-theta dt} and innovation variance sigma^2 (1 - e^{-2 theta dt}) / (2 theta) (sigma^2 dt as theta -> 0)."""
    if T < 0.0 or n_steps < 1 or sigma < 0.0:
        raise ValueError("require T >= 0, n_steps >= 1, and sigma >= 0")
    dt = T / n_steps
    a = math.exp(-theta * dt)
    if abs(theta) > 1e-12:
        var_dt = sigma**2 * (-math.expm1(-2.0 * theta * dt)) / (2.0 * theta)
    else:
        var_dt = sigma**2 * dt * (1.0 - theta * dt)
    s = math.sqrt(max(var_dt, 0.0))
    X = np.empty((n_paths, n_steps + 1))
    X[:, 0] = x0
    z = rng.standard_normal((n_paths, n_steps))
    if abs(theta) > 1e-12:
        for k in range(n_steps):
            X[:, k + 1] = mu + a * (X[:, k] - mu) + s * z[:, k]
    else:
        for k in range(n_steps):
            X[:, k + 1] = X[:, k] + theta * (mu - X[:, k]) * dt + s * z[:, k]
    return X


def ou_moments(x0: float, theta: float, mu: float, sigma: float, t) -> dict:
    """Mean mu + (x0 - mu) e^{-theta t} and variance sigma^2 (1 - e^{-2 theta t}) / (2 theta) of the OU process."""
    t_arr = np.asarray(t, float)
    if abs(theta) > 1e-12:
        mean = mu + (x0 - mu) * np.exp(-theta * t_arr)
        var = sigma**2 * (-np.expm1(-2.0 * theta * t_arr)) / (2.0 * theta)
    else:
        mean = x0 + theta * (mu - x0) * t_arr
        var = sigma**2 * t_arr * (1.0 - theta * t_arr)
    return {"mean": mean, "var": var}


def max_cdf(a, t: float):
    """Reflection principle tail P(max_{s <= t} W_s >= a) = 2 (1 - Phi(a / sqrt t)) for a > 0, and 1 for a <= 0."""
    if t < 0.0:
        raise ValueError("t must be non-negative")
    a_arr = np.asarray(a, float)
    if t == 0.0:
        out = np.where(a_arr <= 0.0, 1.0, 0.0)
    else:
        out = np.where(a_arr <= 0.0, 1.0, 2.0 * norm_cdf(-np.maximum(a_arr, 0.0) / math.sqrt(t)))
    return out if a_arr.ndim else float(out)


def _scaled_norm_cdf(log_pref: float, z: float) -> float:
    """Evaluate exp(log_pref) * Phi(z) without intermediate overflow."""
    if z >= 0.0:
        return math.exp(log_pref) * float(norm_cdf(z))
    log_exponent = log_pref - 0.5 * z * z
    if log_exponent < -745.0:
        return 0.0
    return 0.5 * math.exp(log_exponent) * float(erfcx(-z / math.sqrt(2.0)))


def first_passage_cdf(t, a: float, drift: float = 0.0, sigma: float = 1.0):
    """P(T_a <= t) for X_t = drift t + sigma W_t and a > 0 (inverse Gaussian when drift > 0):
    Phi((drift t - a)/(sigma sqrt t)) + exp(2 drift a / sigma^2) Phi((-drift t - a)/(sigma sqrt t)),
    evaluated overflow-free via the scaled complementary error function."""
    if a <= 0.0 or sigma <= 0.0:
        raise ValueError("require a > 0 and sigma > 0")
    log_pref = 2.0 * drift * a / (sigma * sigma)

    def one(tv: float) -> float:
        if math.isnan(tv):
            return math.nan
        if tv <= 0.0:
            return 0.0
        if math.isinf(tv):
            return 1.0 if drift >= 0.0 else math.exp(log_pref)
        st = sigma * math.sqrt(tv)
        z1 = (drift * tv - a) / st
        z2 = (-drift * tv - a) / st
        return min(1.0, max(0.0, float(norm_cdf(z1)) + _scaled_norm_cdf(log_pref, z2)))

    t_arr = np.asarray(t, float)
    if t_arr.ndim == 0:
        return one(float(t_arr))
    return np.vectorize(one, otypes=[float])(t_arr)


def first_passage_pdf(t, a: float, drift: float = 0.0, sigma: float = 1.0):
    """Density a / (sigma sqrt(2 pi t^3)) exp(-(a - drift t)^2 / (2 sigma^2 t)) for t > 0, and 0 for t <= 0."""
    if a <= 0.0 or sigma <= 0.0:
        raise ValueError("require a > 0 and sigma > 0")
    t_arr = np.asarray(t, float)
    tp = np.where(t_arr > 0.0, t_arr, 1.0)
    val = a / (sigma * np.sqrt(2.0 * math.pi * tp**3)) * np.exp(-((a - drift * tp) ** 2) / (2.0 * sigma**2 * tp))
    out = np.where(t_arr <= 0.0, 0.0, val)
    return out if t_arr.ndim else float(out)


def first_passage_simulated(
    a: float,
    T: float,
    n_steps: int,
    n_paths: int,
    rng,
    drift: float = 0.0,
    sigma: float = 1.0,
    bridge_correction: bool = False,
) -> np.ndarray:
    """First grid time at which the simulated path reaches a (inf if not by T). With bridge_correction, a
    crossing between grid points is also detected with the Brownian-bridge probability
    exp(-2 (a - x_k)(a - x_{k+1}) / (sigma^2 dt)), which removes the discretisation bias."""
    W = paths(T, n_steps, n_paths, rng, sigma, drift)
    t = time_grid(T, n_steps)
    hit = W >= a
    if bridge_correction:
        dt = T / n_steps
        x0, x1 = W[:, :-1], W[:, 1:]
        dx0 = np.maximum(a - x0, 0.0)
        dx1 = np.maximum(a - x1, 0.0)
        p = np.where((x0 < a) & (x1 < a), np.exp(-2.0 * dx0 * dx1 / (sigma**2 * dt)), 0.0)
        hit[:, 1:] |= rng.random(p.shape) < p
    first = np.where(hit.any(axis=1), t[np.argmax(hit, axis=1)], np.inf)
    return first


def quadratic_variation(W) -> np.ndarray:
    """Sum of squared increments of each path (tends to T for Brownian motion as the mesh goes to zero)."""
    return np.sum(np.diff(np.atleast_2d(W), axis=1) ** 2, axis=1)


def total_variation(W) -> np.ndarray:
    """Sum of absolute increments (grows like sqrt(n): Brownian paths have unbounded variation)."""
    return np.sum(np.abs(np.diff(np.atleast_2d(W), axis=1)), axis=1)


def karhunen_loeve(T: float, n_terms: int, t, n_paths: int, rng) -> np.ndarray:
    """W_t = sum_k Z_k sqrt(2T) sin((k - 1/2) pi t / T) / ((k - 1/2) pi): the eigenfunction expansion of the
    covariance min(s, t); truncation leaves variance T/(pi^2 n) on average."""
    t = np.asarray(t, float)
    k = np.arange(1, n_terms + 1) - 0.5
    basis = math.sqrt(2.0 * T) * np.sin(np.outer(k, t) * math.pi / T) / (k[:, None] * math.pi)
    return rng.standard_normal((n_paths, n_terms)) @ basis


def arcsine_positive_time(W) -> np.ndarray:
    """Fraction of grid times at which each path is positive (arcsine-distributed in the limit)."""
    return np.mean(np.atleast_2d(W)[:, 1:] > 0, axis=1)


def black_scholes_call(S0: float, K: float, r: float, sigma: float, T: float) -> float:
    """The closed-form European call price - the reference value for the SDE and Monte Carlo notebooks."""
    if S0 <= 0.0 or K <= 0.0 or sigma <= 0.0 or T <= 0.0:
        raise ValueError("require S0, K, sigma, T > 0")
    d1 = (math.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return float(S0 * norm_cdf(d1) - K * math.exp(-r * T) * norm_cdf(d2))


def down_and_out_call(S0: float, K: float, B: float, r: float, sigma: float, T: float) -> float:
    """Continuously monitored down-and-out call for all barrier levels B >= 0 (Merton 1973 for B <= K;
    Reiner and Rubinstein 1991 for B > K; knocked out with value 0 when S0 <= B)."""
    if S0 <= 0.0 or K <= 0.0 or B < 0.0 or sigma <= 0.0 or T <= 0.0:
        raise ValueError("require S0, K, sigma, T > 0 and B >= 0")
    if B == 0.0:
        return black_scholes_call(S0, K, r, sigma, T)
    if S0 <= B:
        return 0.0
    sig_rt = sigma * math.sqrt(T)
    lam = (r + 0.5 * sigma**2) / sigma**2
    log_bs = math.log(B / S0)
    if B <= K:
        c = black_scholes_call(S0, K, r, sigma, T)
        y = math.log(B * B / (S0 * K)) / sig_rt + lam * sig_rt
        cdi = S0 * _scaled_norm_cdf(2.0 * lam * log_bs, y) - K * math.exp(-r * T) * _scaled_norm_cdf(
            (2.0 * lam - 2.0) * log_bs, y - sig_rt
        )
        return max(0.0, float(c - cdi))
    x1 = math.log(S0 / B) / sig_rt + lam * sig_rt
    y1 = log_bs / sig_rt + lam * sig_rt
    val = (
        S0 * float(norm_cdf(x1))
        - K * math.exp(-r * T) * float(norm_cdf(x1 - sig_rt))
        - S0 * _scaled_norm_cdf(2.0 * lam * log_bs, y1)
        + K * math.exp(-r * T) * _scaled_norm_cdf((2.0 * lam - 2.0) * log_bs, y1 - sig_rt)
    )
    return max(0.0, float(val))
