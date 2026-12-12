"""Poisson processes: homogeneous, non-homogeneous, compound, marked and spatial.

Homogeneous arrivals two ways (cumulative exponential gaps, and a Poisson count with sorted uniforms - the
order-statistics property); non-homogeneous arrivals by Lewis-Shedler thinning and by inversion of the
cumulative intensity; compound Poisson sums and their moments; splitting (thinning by marks) and
superposition; spatial Poisson processes on rectangles and discs; and inference: the rate MLE with its exact
(Garwood) confidence interval, the index of dispersion test of counts, the conditional-uniformity KS test of
arrival times, and a piecewise-constant intensity estimate from many days of arrivals.

>>> import numpy as np
>>> from engstoch import poisson as pp
>>> t = pp.homogeneous(2.0, 1000.0, np.random.default_rng(0))
>>> bool(abs(len(t) / 1000.0 - 2.0) < 0.15)
True
"""

from __future__ import annotations

import math

import numpy as np

from .rngtests import ks_test
from .special import chi2_cdf, chi2_ppf, chi2_sf


def homogeneous(rate: float, t_end: float, rng) -> np.ndarray:
    """Arrival times on [0, t_end] as cumulative sums of Exponential(rate) gaps."""
    if rate < 0.0 or t_end < 0.0:
        raise ValueError("rate and t_end must be non-negative")
    if rate == 0.0 or t_end == 0.0:
        return np.zeros(0, dtype=float)
    out = []
    t = 0.0
    batch = max(16, int(rate * t_end * 1.1) + 10)
    while True:
        gaps = rng.exponential(1.0 / rate, batch)
        times = t + np.cumsum(gaps)
        out.append(times[times <= t_end])
        if times[-1] > t_end:
            break
        t = times[-1]
    return np.concatenate(out)


def homogeneous_order_statistics(rate: float, t_end: float, rng) -> np.ndarray:
    """N ~ Poisson(rate t_end) points placed as sorted uniforms on [0, t_end] (the same law as `homogeneous`)."""
    if rate < 0.0 or t_end < 0.0:
        raise ValueError("rate and t_end must be non-negative")
    n = rng.poisson(rate * t_end)
    return np.sort(rng.random(n) * t_end)


def thinning(intensity, lam_max: float, t_end: float, rng) -> dict:
    """Lewis-Shedler thinning: candidates from a rate-lam_max process kept with probability lambda(t)/lam_max.
    Returns the arrivals and the acceptance fraction (the integral of lambda over lam_max t_end)."""
    if lam_max <= 0.0:
        raise ValueError("lam_max must be positive")
    cand = homogeneous(lam_max, t_end, rng)
    lam = np.asarray(intensity(cand), float)
    if np.any(lam < -1e-12) or np.any(lam > lam_max * (1.0 + 1e-12)):
        raise ValueError("intensity must satisfy 0 <= lambda(t) <= lam_max")
    lam = np.clip(lam, 0.0, lam_max)
    keep = rng.random(len(cand)) < lam / lam_max
    return {"times": cand[keep], "candidates": len(cand), "acceptance": float(keep.mean()) if len(cand) else 0.0}


def time_change(cumulative_intensity_inverse, total: float, rng) -> np.ndarray:
    """Inversion: if E_1 < E_2 < ... are unit-rate Poisson arrivals then Lambda^-1(E_k) has intensity lambda.
    `total` is Lambda(t_end); the inverse cumulative intensity is applied to the unit-rate arrivals below it."""
    e = homogeneous(1.0, total, rng)
    return np.asarray(cumulative_intensity_inverse(e), float)


def cumulative_intensity(intensity, t, n: int = 2001) -> float:
    """Lambda(t) = integral_0^t lambda(s) ds by the trapezoidal rule."""
    s = np.linspace(0.0, t, n)
    y = np.asarray(intensity(s), float)
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(s)))


def counts_in_windows(times, edges) -> np.ndarray:
    """Number of arrivals in each window [edges_k, edges_k+1)."""
    return np.histogram(np.asarray(times), bins=np.asarray(edges))[0]


def compound(rate: float, t_end: float, jump_sampler, rng) -> dict:
    """Compound Poisson S(t_end) = sum of N(t_end) i.i.d. jumps; returns the arrival times, jumps and the path."""
    t = homogeneous(rate, t_end, rng)
    y = np.asarray(jump_sampler(len(t), rng), float) if len(t) else np.zeros(0)
    return {"times": t, "jumps": y, "total": float(y.sum()), "path": np.cumsum(y)}


def compound_moments(rate: float, t: float, jump_mean: float, jump_second_moment: float) -> dict:
    """E[S] = lambda t E[Y] and Var[S] = lambda t E[Y^2] (Wald and the law of total variance)."""
    return {"mean": rate * t * jump_mean, "var": rate * t * jump_second_moment}


def split(times, probs, rng) -> list[np.ndarray]:
    """Mark each arrival independently with type k with probability probs[k]: the typed streams are independent
    Poisson processes of rates lambda p_k (Poisson splitting)."""
    p = np.asarray(probs, float)
    if np.any(p < 0.0) or p.sum() <= 0.0:
        raise ValueError("probs must be non-negative with positive sum")
    marks = rng.choice(len(p), size=len(times), p=p / p.sum())
    return [np.asarray(times)[marks == k] for k in range(len(p))]


def superpose(*streams) -> np.ndarray:
    """Union of independent arrival streams (a Poisson process of the summed rate if they are Poisson)."""
    return np.sort(np.concatenate([np.asarray(s, float) for s in streams]))


def spatial_rectangle(rate: float, width: float, height: float, rng) -> np.ndarray:
    """Homogeneous spatial Poisson process on [0, w] x [0, h]: Poisson count, uniform locations."""
    if rate < 0.0 or width < 0.0 or height < 0.0:
        raise ValueError("rate, width, and height must be non-negative")
    n = rng.poisson(rate * width * height)
    return rng.random((n, 2)) * [width, height]


def spatial_disc(rate: float, radius: float, rng) -> np.ndarray:
    """Spatial Poisson process on a disc: uniform points by r = R sqrt(U), theta = 2 pi V."""
    if rate < 0.0 or radius < 0.0:
        raise ValueError("rate and radius must be non-negative")
    n = rng.poisson(rate * math.pi * radius**2)
    r = radius * np.sqrt(rng.random(n))
    th = 2.0 * math.pi * rng.random(n)
    return np.column_stack([r * np.cos(th), r * np.sin(th)])


def nearest_neighbour_cdf(r, rate: float):
    """Distance from a typical point (or any fixed location) to the nearest point of a planar Poisson process:
    P(D <= r) = 1 - exp(-lambda pi r^2) for r >= 0, and 0 for r < 0."""
    if rate < 0.0:
        raise ValueError("rate must be non-negative")
    r_arr = np.asarray(r, float)
    rp = np.maximum(r_arr, 0.0)
    out = np.where(r_arr <= 0.0, 0.0, 1.0 - np.exp(-rate * math.pi * rp * rp))
    return out if r_arr.ndim else float(out)


def rate_mle(n_events: int, exposure: float, level: float = 0.95) -> dict:
    """Rate estimate N / T with the exact Garwood interval [chi2_{a/2}(2N) / 2T, chi2_{1-a/2}(2N + 2) / 2T]."""
    if n_events < 0 or exposure <= 0.0:
        raise ValueError("require n_events >= 0 and exposure > 0")
    a = 1.0 - level
    lo = 0.0 if n_events == 0 else float(chi2_ppf(a / 2.0, 2 * n_events)) / (2.0 * exposure)
    hi = float(chi2_ppf(1.0 - a / 2.0, 2 * n_events + 2)) / (2.0 * exposure)
    return {"rate": n_events / exposure, "ci": (lo, hi), "std_error": math.sqrt(max(n_events, 1)) / exposure}


def dispersion_test(counts) -> dict:
    """Index of dispersion D = (k - 1) s^2 / mean of counts in equal windows: chi-square with k - 1 df under the
    Poisson hypothesis; D/(k-1) well above 1 signals overdispersion (clustering or a varying rate)."""
    c = np.asarray(counts, float)
    k = len(c)
    if k < 2:
        raise ValueError("dispersion_test requires at least 2 window counts")
    m = float(c.mean())
    if m <= 0.0:
        return {"index": 0.0, "statistic": 0.0, "df": k - 1, "p_value": 1.0}
    d = float((k - 1) * c.var(ddof=1) / m)
    p_upper = float(chi2_sf(d, k - 1))
    p_lower = float(chi2_cdf(d, k - 1))
    return {"index": d / (k - 1), "statistic": d, "df": k - 1, "p_value": float(min(1.0, 2.0 * min(p_upper, p_lower)))}


def uniformity_test(times, t_end: float) -> dict:
    """Given N(t_end) = n, the arrival times of a homogeneous Poisson process are n sorted uniforms: KS test of
    times / t_end against U(0, 1)."""
    if t_end <= 0.0:
        raise ValueError("t_end must be positive")
    return ks_test(np.asarray(times) / t_end, lambda x: np.clip(x, 0.0, 1.0))


def intensity_estimate(days_of_times, edges) -> dict:
    """Piecewise-constant intensity from arrivals observed on several days (each a list of times within the day):
    the mean count per bin divided by the bin width, with Poisson standard errors."""
    edges = np.asarray(edges, float)
    counts = np.array([counts_in_windows(d, edges) for d in days_of_times])
    width = np.diff(edges)
    k = len(days_of_times)
    lam = counts.mean(axis=0) / width
    return {"edges": edges, "rate": lam, "std_error": np.sqrt(counts.sum(axis=0)) / (k * width), "counts": counts}


def interarrival_gaps(times) -> np.ndarray:
    """Gaps between consecutive arrivals (the first measured from 0)."""
    return np.diff(np.r_[0.0, np.asarray(times, float)])
