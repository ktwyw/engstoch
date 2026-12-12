"""Random walks and branching processes.

Simple random walks in one and several dimensions; the gambler's ruin probability and expected duration in
closed form; the reflection principle (paths that touch a level, the distribution of the maximum) and the
ballot theorem; first return to the origin and the arcsine law for the last zero; Polya's recurrence in
d = 1, 2, 3 (return probability up to a horizon); and the Galton-Watson branching process: probability
generating functions of common offspring laws, the extinction probability as the smallest fixed point of the
pgf, the mean and variance of generation sizes, simulation and the total progeny.

>>> from engstoch import walks as wk
>>> round(wk.ruin_probability(3, 10, 0.5), 6)
0.7
>>> round(wk.extinction_probability(wk.pgf_poisson(1.5))["q"], 6)
0.417188
"""

from __future__ import annotations

import math

import numpy as np

# --------------------------------------------------------------------------------------------- random walks


def simple_walk(n_steps: int, rng, p: float = 0.5, n_paths: int = 1, start: int = 0) -> np.ndarray:
    """Paths of the simple random walk with up-probability p: array (n_paths, n_steps + 1)."""
    if not 0.0 <= p <= 1.0 or n_steps < 0:
        raise ValueError("require 0 <= p <= 1 and n_steps >= 0")
    steps = np.where(rng.random((n_paths, n_steps)) < p, 1, -1)
    return np.hstack([np.full((n_paths, 1), start), start + np.cumsum(steps, axis=1)])


def lattice_walk(n_steps: int, d: int, rng, n_paths: int = 1) -> np.ndarray:
    """Simple symmetric walk on Z^d: each step moves one coordinate by +-1. Array (n_paths, n_steps + 1, d)."""
    if d < 1 or n_steps < 0:
        raise ValueError("require d >= 1 and n_steps >= 0")
    axis = rng.integers(0, d, (n_paths, n_steps))
    sign = rng.choice([-1, 1], (n_paths, n_steps))
    steps = np.zeros((n_paths, n_steps, d), dtype=int)
    np.put_along_axis(steps, axis[..., None], sign[..., None], axis=2)
    return np.concatenate([np.zeros((n_paths, 1, d), dtype=int), np.cumsum(steps, axis=1)], axis=1)


def ruin_probability(i: int, N: int, p: float) -> float:
    """Probability that a gambler starting with i reaches 0 before N, winning each bet with probability p:
    ((q/p)^i - (q/p)^N) / (1 - (q/p)^N), and 1 - i/N for the fair game (evaluated with non-positive exponents)."""
    if N < 1 or not 0 <= i <= N or not 0.0 <= p <= 1.0:
        raise ValueError("require N >= 1, 0 <= i <= N, and 0 <= p <= 1")
    if i == 0:
        return 1.0
    if i == N:
        return 0.0
    if p == 0.0:
        return 1.0
    if p == 1.0:
        return 0.0
    q = 1.0 - p
    lr = math.log(q / p)
    if abs(N * lr) < 1e-8:
        # Series around lr = 0: (e^{i lr} - e^{N lr}) / (1 - e^{N lr})
        return float((1.0 - i / N) - 0.5 * (i / N) * (N - i) * lr)
    if lr < 0.0:  # q < p -> lr < 0, exponents <= 0
        return float((math.exp(i * lr) - math.exp(N * lr)) / (-math.expm1(N * lr)))
    # q > p -> s = p/q < 1, ls = -lr < 0: (1 - s^{N - i}) / (1 - s^N)
    ls = -lr
    return float((-math.expm1((N - i) * ls)) / (-math.expm1(N * ls)))


def ruin_duration(i: int, N: int, p: float) -> float:
    """Expected number of bets until the gambler reaches 0 or N: i (N - i) for the fair game, otherwise
    i/(q - p) - N/(q - p) (1 - (q/p)^i) / (1 - (q/p)^N), evaluated overflow-free for all N and p."""
    if N < 1 or not 0 <= i <= N or not 0.0 <= p <= 1.0:
        raise ValueError("require N >= 1, 0 <= i <= N, and 0 <= p <= 1")
    if i == 0 or i == N:
        return 0.0
    if p == 0.0:
        return float(i)
    if p == 1.0:
        return float(N - i)
    q = 1.0 - p
    lr = math.log(q / p)
    if abs(N * lr) < 1e-7:
        return float(i * (N - i))
    if lr < 0.0:
        ratio = (-math.expm1(i * lr)) / (-math.expm1(N * lr))
    else:
        ls = -lr
        ratio = math.exp((N - i) * ls) * (-math.expm1(i * ls)) / (-math.expm1(N * ls))
    return float(i / (q - p) - N / (q - p) * ratio)


def paths_count(n: int, k: int) -> int:
    """Number of n-step +-1 paths from 0 to k: C(n, (n + k)/2) (zero if the parity is wrong)."""
    if n < 0 or (n + k) % 2 or abs(k) > n:
        return 0
    return math.comb(n, (n + k) // 2)


def reflection_touching(n: int, a: int, b: int) -> int:
    """Number of n-step +-1 paths from 0 to b that touch or cross level a at least once."""
    if n < 0:
        raise ValueError("n must be non-negative")
    if min(0, b) <= a <= max(0, b):
        return paths_count(n, b)
    return paths_count(n, 2 * a - b)


def max_distribution(n: int, a: int) -> float:
    """P(max_{k <= n} S_k >= a) for the symmetric walk: P(S_n >= a) + P(S_n > a) for a >= 1, and 1 for a <= 0."""
    if n < 0:
        raise ValueError("n must be non-negative")
    if a <= 0:
        return 1.0
    if a > n:
        return 0.0
    tot = 1 << n
    ge = sum(paths_count(n, k) for k in range(a, n + 1))
    gt = sum(paths_count(n, k) for k in range(a + 1, n + 1))
    return (ge + gt) / tot


def ballot(a: int, b: int) -> float:
    """Probability that candidate A (a votes) stays strictly ahead of B (b votes) throughout the count:
    (a - b) / (a + b) when a > b, and 0 when a <= b."""
    if a < 0 or b < 0 or a + b == 0:
        raise ValueError("require a >= 0, b >= 0, and a + b > 0")
    return (a - b) / (a + b) if a > b else 0.0


def first_return_probability(n: int) -> float:
    """P(first return to 0 at step 2n) = C(2n, n) / ((2n - 1) 4^n) for the symmetric walk."""
    if n < 1:
        raise ValueError("n must be at least 1")
    return math.exp(math.lgamma(2 * n + 1) - 2 * math.lgamma(n + 1) - n * math.log(4.0)) / (2 * n - 1)


def arcsine_cdf(x):
    """Limit law of the fraction of time the walk is positive (or of the last zero before time n):
    (2 / pi) arcsin(sqrt(x)) on [0, 1]."""
    x_arr = np.asarray(x, float)
    xc = np.clip(x_arr, 0.0, 1.0)
    out = 2.0 / np.pi * np.arcsin(np.sqrt(xc))
    return out if x_arr.ndim else float(out)


def return_probability_by(d: int, n_steps: int, n_paths: int, rng) -> dict:
    """Fraction of walks on Z^d that revisit the origin within n_steps (Polya: tends to 1 for d <= 2 and to
    1 - 1/u_d ~ 0.3405 for d = 3, slowly)."""
    if d < 1 or n_steps < 0 or n_paths < 1:
        raise ValueError("require d >= 1, n_steps >= 0, and n_paths >= 1")
    hit = np.zeros(n_paths, dtype=bool)
    chunk = 2000
    pos = np.zeros((n_paths, d), dtype=np.int64)
    for start in range(0, n_steps, chunk):
        m = min(chunk, n_steps - start)
        axis = rng.integers(0, d, (n_paths, m))
        sign = rng.choice(np.array([-1, 1]), (n_paths, m))
        steps = np.zeros((n_paths, m, d), dtype=np.int64)
        np.put_along_axis(steps, axis[..., None], sign[..., None], axis=2)
        traj = pos[:, None, :] + np.cumsum(steps, axis=1)
        hit |= np.any(np.all(traj == 0, axis=2), axis=1)
        pos = traj[:, -1, :]
    p_hat = float(hit.mean())
    return {"fraction": p_hat, "std_error": float(math.sqrt(p_hat * (1.0 - p_hat) / n_paths))}


POLYA_3D = 0.340537329550999  # return probability of the simple walk on Z^3 (Watson's integral)

# --------------------------------------------------------------------------------------------- branching


def pgf_poisson(lam: float):
    """Offspring pgf of Poisson(lam): G(s) = exp(lam (s - 1)); also returns its mean and variance."""
    if lam < 0.0:
        raise ValueError("lam must be non-negative")
    return {
        "G": lambda s: np.exp(lam * (np.asarray(s, float) - 1.0)),
        "mean": lam,
        "var": lam,
        "pmf": lambda k: _pois_pmf(k, lam),
    }


def _pois_pmf(k, lam):
    k_arr = np.asarray(k)
    if lam == 0.0:
        out = np.where(k_arr == 0, 1.0, 0.0)
        return out if k_arr.ndim else float(out)
    kp = np.maximum(k_arr, 0)
    lg = np.vectorize(math.lgamma, otypes=[float])(kp + 1.0)
    out = np.where(k_arr < 0, 0.0, np.exp(-lam + kp * math.log(lam) - lg))
    return out if k_arr.ndim else float(out)


def pgf_geometric(p: float):
    """Offspring P(k) = p (1 - p)^k, k = 0, 1, ...: G(s) = p / (1 - (1 - p) s); extinction probability
    min(1, p / (1 - p))."""
    if not 0.0 < p <= 1.0:
        raise ValueError("p must lie in (0, 1]")
    q = 1.0 - p
    return {
        "G": lambda s: p / (1.0 - q * np.asarray(s, float)),
        "mean": q / p,
        "var": q / p**2,
        "pmf": lambda k: np.where(np.asarray(k) >= 0, p * q ** np.maximum(np.asarray(k), 0), 0.0),
    }


def pgf_discrete(probs):
    """Offspring law with P(k) = probs[k]."""
    pr = np.asarray(probs, float)
    if np.any(pr < 0.0) or not math.isclose(float(pr.sum()), 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("probs must be non-negative and sum to 1")
    k = np.arange(len(pr))
    mean = float(np.sum(k * pr))
    var = float(np.sum(k * k * pr) - mean**2)
    return {
        "G": lambda s: np.polyval(pr[::-1], np.asarray(s, float)),
        "mean": mean,
        "var": var,
        "pmf": lambda j: np.where(
            (np.asarray(j) >= 0) & (np.asarray(j) < len(pr)),
            pr[np.clip(np.asarray(j), 0, len(pr) - 1)],
            0.0,
        ),
    }


def extinction_probability(offspring, tol: float = 1e-14, max_iter: int = 1_000_000) -> dict:
    """Smallest root of G(s) = s in [0, 1], by the iteration q_{n+1} = G(q_n) from q_0 = 0, which is exactly
    P(extinct by generation n). Converges linearly at rate G'(q) (algebraically at criticality m = 1)."""
    G = offspring["G"]
    q = 0.0
    for n in range(1, max_iter + 1):
        q_new = float(G(q))
        if abs(q_new - q) < tol:
            return {"q": q_new, "iterations": n, "converged": True}
        q = q_new
    return {"q": q, "iterations": max_iter, "converged": False}


def extinction_by_generation(offspring, n: int) -> np.ndarray:
    """P(Z_k = 0) for k = 0..n: the iterates of the pgf at 0."""
    G = offspring["G"]
    out = [0.0]
    for _ in range(n):
        out.append(float(G(out[-1])))
    return np.array(out)


def generation_moments(offspring, n: int) -> dict:
    """E[Z_n] = m^n and Var[Z_n] = sigma^2 m^(n-1) (m^n - 1)/(m - 1) (n sigma^2 when m = 1), from Z_0 = 1."""
    m, s2 = offspring["mean"], offspring["var"]
    var = n * s2 if abs(m - 1.0) < 1e-12 else s2 * m ** (n - 1) * (m**n - 1.0) / (m - 1.0)
    return {"mean": m**n, "var": var}


def simulate_galton_watson(offspring_sampler, n_generations: int, rng, z0: int = 1, cap: int = 10_000) -> np.ndarray:
    """Generation sizes Z_0..Z_n; offspring_sampler(k, rng) returns the offspring counts of k individuals.
    Once the population exceeds `cap` it is frozen (extinction from there has probability q^cap, negligible for a
    supercritical process), which keeps simulation of rapidly growing lines fast."""
    z = [z0]
    for _ in range(n_generations):
        k = z[-1]
        if k == 0 or k > cap:
            z.append(0 if k == 0 else k)
            continue
        z.append(int(np.sum(offspring_sampler(k, rng))))
    return np.array(z)


def total_progeny_mean(offspring) -> float:
    """Expected total number of individuals ever born (including the ancestor) for a subcritical process:
    1 / (1 - m)."""
    m = offspring["mean"]
    return 1.0 / (1.0 - m) if m < 1.0 else math.inf
