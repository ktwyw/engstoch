"""Output analysis of simulations and Markov chain Monte Carlo.

Autocovariance by FFT; the integrated autocorrelation time with Sokal's self-consistent window and the
initial-positive-sequence estimator of Geyer; the effective sample size; batch means (non-overlapping) and
the asymptotic variance they estimate; confidence intervals from independent replications; the initial
transient: Welch's moving-average plot data and the MSER-5 truncation rule; the regenerative method's ratio
estimator with its delta-method interval; and Gelman-Rubin's potential scale reduction for several chains.

>>> import numpy as np
>>> from engstoch import output as oa
>>> x = np.random.default_rng(0).normal(size=20_000)
>>> bool(abs(oa.iat(x)["tau"] - 1.0) < 0.2)
True
"""

from __future__ import annotations

import math

import numpy as np

from .montecarlo import mean_ci
from .special import norm_ppf, t_ppf


def autocovariance(x, max_lag: int | None = None) -> np.ndarray:
    """Biased sample autocovariance gamma(k) = (1/n) sum (x_t - xbar)(x_{t+k} - xbar), by FFT."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 1:
        raise ValueError("x must be non-empty")
    y = x - x.mean()
    m = 1 << int(math.ceil(math.log2(max(2, 2 * n))))
    f = np.fft.rfft(y, m)
    acov = np.fft.irfft(f * np.conj(f), m)[:n] / n
    return acov if max_lag is None else acov[: max_lag + 1]


def autocorrelation(x, max_lag: int | None = None) -> np.ndarray:
    a = autocovariance(x, max_lag)
    if a[0] <= 0.0:
        out = np.zeros_like(a)
        out[0] = 1.0
        return out
    return a / a[0]


def iat(x, c: float = 5.0) -> dict:
    """Integrated autocorrelation time tau = 1 + 2 sum_k rho(k) with Sokal's automatic window: the smallest M
    with tau(M) > 0 and M >= c tau(M). Var(xbar) ~ tau sigma^2 / n."""
    a = autocovariance(x)
    n = len(a)
    if a[0] <= 0.0:
        return {"tau": 1.0, "window": 0, "ess": float(n), "std_error_tau": 0.0}
    rho = a / a[0]
    tau = 1.0
    M = n - 1
    for m in range(1, n):
        tau_m = 1.0 + 2.0 * float(np.sum(rho[1 : m + 1]))
        if tau_m > 0.0 and m >= c * tau_m:
            tau = tau_m
            M = m
            break
        tau = tau_m
    tau = max(float(tau), 1.0 / n)
    return {
        "tau": tau,
        "window": M,
        "ess": float(n / tau),
        "std_error_tau": float(tau * math.sqrt(2.0 * (2 * M + 1) / n)),
    }


def iat_geyer(x) -> dict:
    """Geyer's initial positive sequence: sum pairs Gamma_m = rho(2m) + rho(2m+1) while positive."""
    a = autocovariance(x)
    n = len(a)
    if a[0] <= 0.0:
        return {"tau": 1.0, "ess": float(n)}
    rho = a / a[0]
    s = 0.0
    for m in range(0, n // 2):
        if 2 * m + 1 >= n:
            break
        g = float(rho[2 * m] + rho[2 * m + 1])
        if g <= 0.0:
            break
        s += g
    tau = max(2.0 * s - 1.0, 1.0 / n)
    return {"tau": float(tau), "ess": float(n / tau)}


def ess(x) -> float:
    """Effective sample size n / tau."""
    return iat(x)["ess"]


def batch_means(x, n_batches: int = 20, level: float = 0.95) -> dict:
    """Non-overlapping batch means: the batch averages are nearly independent when batches are long compared
    with the correlation time; the t interval uses n_batches - 1 degrees of freedom. Also returns the estimated
    asymptotic variance sigma^2_inf = b Var(batch means) and the lag-1 correlation of the batch means (should
    be near 0)."""
    if n_batches < 2:
        raise ValueError("n_batches must be at least 2")
    x = np.asarray(x, float)
    b = len(x) // n_batches
    if b < 1:
        raise ValueError("len(x) must be at least n_batches")
    means = x[: b * n_batches].reshape(n_batches, b).mean(axis=1)
    m = float(means.mean())
    s = float(means.std(ddof=1))
    q = float(t_ppf(0.5 + level / 2.0, n_batches - 1))
    se = s / math.sqrt(n_batches)
    r1 = float(np.corrcoef(means[:-1], means[1:])[0, 1]) if n_batches > 3 and s > 0.0 else math.nan
    return {
        "estimate": m,
        "std_error": se,
        "ci": (m - q * se, m + q * se),
        "batch_size": b,
        "asymptotic_var": b * s * s,
        "lag1_corr": r1,
    }


def replications(values, level: float = 0.95) -> dict:
    """Independent replications: the t interval of the replication averages."""
    return mean_ci(values, level, method="t")


def welch_moving_average(runs, window: int) -> np.ndarray:
    """Welch's procedure: average several replications pointwise, then smooth with a centred moving average of
    half-width `window`; the warm-up ends where the curve flattens."""
    avg = np.mean(np.asarray(runs, float), axis=0)
    n = len(avg)
    out = np.empty(n - window)
    for i in range(n - window):
        lo = max(0, i - window) if i >= window else 0
        hi = i + window if i >= window else 2 * i
        out[i] = avg[lo : hi + 1].mean()
    return out


def mser(x, batch: int = 5, max_fraction: float = 0.5) -> dict:
    """MSER-5 (White 1997): batch the output in groups of `batch` and choose the truncation point d minimising
    Var(remaining batch means) / (m - d), the estimated variance of the remaining sample mean."""
    x = np.asarray(x, float)
    m = len(x) // batch
    z = x[: m * batch].reshape(m, batch).mean(axis=1)
    best_d, best = 0, math.inf
    for d in range(max(1, int(max_fraction * m))):
        rest = z[d:]
        val = float(np.var(rest) / len(rest))
        if val < best:
            best, best_d = val, d
    return {"truncate": best_d * batch, "criterion": best}


def regenerative(cycle_rewards, cycle_lengths, level: float = 0.95) -> dict:
    """Regenerative ratio estimator r = sum Y_i / sum tau_i with the delta-method variance
    (S_YY - 2 r S_Ytau + r^2 S_tautau) / (n taubar^2)."""
    y = np.asarray(cycle_rewards, float)
    t = np.asarray(cycle_lengths, float)
    n = len(y)
    if n < 2 or len(t) != n or t.sum() <= 0.0:
        raise ValueError("require at least 2 cycles with positive total length")
    r = float(y.sum() / t.sum())
    v = float(np.var(y - r * t, ddof=1))
    se = math.sqrt(v / n) / float(t.mean())
    z = float(norm_ppf(0.5 + level / 2.0))
    return {"estimate": r, "std_error": se, "ci": (r - z * se, r + z * se), "cycles": n}


def gelman_rubin(chains) -> dict:
    """Potential scale reduction R-hat from m chains of length n (second halves recommended): compares the
    between-chain and within-chain variances; values near 1 (< 1.01 by current practice) indicate mixing."""
    c = np.asarray(chains, float)
    m, n = c.shape
    if m < 2 or n < 2:
        raise ValueError("gelman_rubin requires at least 2 chains of length >= 2")
    means = c.mean(axis=1)
    W = float(np.mean(c.var(axis=1, ddof=1)))
    B = float(n * means.var(ddof=1))
    if W <= 0.0:
        return {"R_hat": 1.0 if B == 0.0 else math.inf, "W": 0.0, "B": B}
    var_plus = (n - 1) / n * W + B / n
    return {"R_hat": math.sqrt(var_plus / W), "W": W, "B": B}


def coverage(lowers, uppers, truth: float) -> dict:
    """Fraction of intervals that contain the true value, with its binomial standard error."""
    lo, hi = np.asarray(lowers, float), np.asarray(uppers, float)
    hit = (lo <= truth) & (truth <= hi)
    p = float(hit.mean())
    return {"coverage": p, "std_error": math.sqrt(p * (1.0 - p) / len(hit))}
