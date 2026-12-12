"""Continuous-time Markov chains and stochastic simulation of reaction networks.

A ``CTMC`` holds a generator Q (non-negative off-diagonal rates, rows summing to zero) and computes the
transition function P(t) = exp(Qt) two ways - the matrix exponential by scaling and squaring with a [6/6]
Pade approximant, and uniformisation (Jensen's method) with mode-centred Poisson weights and truncation
bound - the stationary distribution, the embedded jump chain and holding rates, expected times to absorption,
simulation, and maximum-likelihood estimation of Q from an observed path (transition counts over occupation
times). ``birth_death`` builds the generator of a birth-death process and its product-form stationary law.
``gillespie`` and ``tau_leap`` simulate chemical reaction networks from stoichiometry and propensities.

>>> import numpy as np
>>> from engstoch import ctmc
>>> c = ctmc.CTMC([[-2.0, 2.0], [1.0, -1.0]])
>>> c.stationary().round(6).tolist()
[0.333333, 0.666667]
"""

from __future__ import annotations

import math

import numpy as np

from .markov import MarkovChain


def expm(A) -> np.ndarray:
    """exp(A) by scaling and squaring with the diagonal [6/6] Pade approximant (Moler and Van Loan, 'method 3')."""
    A = np.asarray(A, float)
    norm = np.linalg.norm(A, np.inf)
    s = max(0, int(math.ceil(math.log2(norm / 0.5))) + 1) if norm > 0.5 else 0
    X = A / 2.0**s
    c = 0.5
    n = len(A)
    E = np.eye(n) + c * X
    D = np.eye(n) - c * X
    Xk = X.copy()
    q = 6
    for k in range(2, q + 1):
        c = c * (q - k + 1) / (k * (2 * q - k + 1))
        Xk = X @ Xk
        E = E + c * Xk
        D = D + (c if k % 2 == 0 else -c) * Xk
    E = np.linalg.solve(D, E)
    for _ in range(s):
        E = E @ E
    return E


class CTMC:
    """Finite continuous-time Markov chain with generator Q."""

    def __init__(self, Q, states=None):
        Q = np.asarray(Q, float)
        if Q.ndim != 2 or Q.shape[0] != Q.shape[1] or len(Q) == 0:
            raise ValueError("Q must be a non-empty square matrix")
        off = Q - np.diag(np.diag(Q))
        if np.any(off < -1e-12) or not np.allclose(Q.sum(axis=1), 0.0, atol=1e-9):
            raise ValueError("Q needs non-negative off-diagonal rates and zero row sums")
        off = np.maximum(off, 0.0)
        self.Q = off - np.diag(off.sum(axis=1))
        self.n = len(Q)
        self.states = list(states) if states is not None else list(range(self.n))
        self.index = {s: i for i, s in enumerate(self.states)}

    def __repr__(self) -> str:
        return f"CTMC({self.n} states)"

    @property
    def rates(self) -> np.ndarray:
        """Total exit rate q_i = -Q_ii of each state (holding times are Exponential(q_i))."""
        return -np.diag(self.Q)

    def jump_chain(self) -> MarkovChain:
        """Embedded discrete chain: P_ij = Q_ij / q_i off the diagonal; absorbing states keep P_ii = 1."""
        q = self.rates
        P = np.zeros_like(self.Q)
        for i in range(self.n):
            if q[i] > 0.0:
                P[i] = self.Q[i] / q[i]
                P[i, i] = 0.0
            else:
                P[i, i] = 1.0
        return MarkovChain(P, self.states)

    def transition_matrix(self, t: float) -> np.ndarray:
        """P(t) = exp(Q t), the solution of Kolmogorov's forward and backward equations."""
        if t < 0.0:
            raise ValueError("t must be non-negative")
        return expm(self.Q * t)

    def uniformisation(self, t: float, tol: float = 1e-12) -> dict:
        """P(t) = sum_k e^{-Lt} (Lt)^k / k! R^k with R = I + Q/L and L >= max q_i. Poisson weights are computed
        outward from the mode floor(L t) (Fox-Glynn style), avoiding subnormal underflow of e^{-Lt} for large L t."""
        if t < 0.0 or tol <= 0.0:
            raise ValueError("require t >= 0 and tol > 0")
        L = float(np.max(self.rates))
        if t == 0.0 or L == 0.0:
            return {"P": np.eye(self.n), "terms": 1, "bound": 0.0}
        R = np.eye(self.n) + self.Q / L
        lt = L * t
        mode = int(math.floor(lt))
        w_mode = math.exp(-lt + mode * math.log(lt) - math.lgamma(mode + 1.0))
        lo = hi = mode
        w_lo = w_hi = w_mode
        weights = {mode: w_mode}
        acc = w_mode
        while 1.0 - acc > tol and (hi - lo) < 200_000:
            cand_dn = (w_lo * lo / lt) if lo > 0 else 0.0
            cand_up = w_hi * lt / (hi + 1)
            if cand_dn == 0.0 and cand_up == 0.0:
                break
            if cand_dn >= cand_up and lo > 0:
                lo -= 1
                w_lo = cand_dn
                weights[lo] = w_lo
                acc += w_lo
            else:
                hi += 1
                w_hi = cand_up
                weights[hi] = w_hi
                acc += w_hi
        Rk = np.linalg.matrix_power(R, lo) if lo > 0 else np.eye(self.n)
        P = weights[lo] * Rk
        for k in range(lo + 1, hi + 1):
            Rk = Rk @ R
            P = P + weights[k] * Rk
        return {"P": P, "terms": hi - lo + 1, "bound": max(0.0, 1.0 - acc)}

    def distribution(self, p0, t: float) -> np.ndarray:
        return np.asarray(p0, float) @ self.transition_matrix(t)

    def stationary(self) -> np.ndarray:
        """pi Q = 0, sum pi = 1 on the unique closed recurrent class (raises ValueError if multiple closed classes)."""
        rec = [c for c in self.jump_chain().classify()["classes"] if c["recurrent"]]
        if len(rec) != 1:
            raise ValueError("stationary distribution is not unique: CTMC has multiple closed recurrent classes")
        idx = [self.index[s] for s in rec[0]["states"]]
        pi = np.zeros(self.n)
        if len(idx) == 1:
            pi[idx[0]] = 1.0
            return pi
        Qc = self.Q[np.ix_(idx, idx)]
        A = Qc.T.copy()
        A[-1] = 1.0
        b = np.zeros(len(idx))
        b[-1] = 1.0
        pi[idx] = np.linalg.solve(A, b)
        return pi

    def stationary_via_jump_chain(self) -> np.ndarray:
        """pi_i proportional to nu_i / q_i, with nu the stationary law of the jump chain (time in a state is the
        visit frequency times the mean holding time)."""
        q = self.rates
        jc = self.jump_chain()
        rec = [c for c in jc.classify()["classes"] if c["recurrent"]]
        if len(rec) != 1:
            raise ValueError("stationary distribution is not unique: CTMC has multiple closed recurrent classes")
        nu = jc.stationary()
        if np.any((nu > 0.0) & (q <= 1e-15)):
            w = np.where((nu > 0.0) & (q <= 1e-15), nu, 0.0)
            return w / w.sum()
        w = np.where(nu > 0.0, nu / np.where(q > 0.0, q, 1.0), 0.0)
        return w / w.sum()

    def absorption_times(self) -> dict:
        """Expected time to absorption from each transient state: solve Q_TT m = -1."""
        absorbing = [i for i in range(self.n) if self.rates[i] <= 1e-12]
        if not absorbing:
            raise ValueError("CTMC has no absorbing states")
        transient = [i for i in range(self.n) if i not in absorbing]
        if transient:
            h = self.jump_chain().hitting_probabilities([self.states[i] for i in absorbing])
            if np.any(h[transient] <= 1e-15):
                raise ValueError("CTMC contains non-absorbing states that cannot reach any absorbing state")
        QT = self.Q[np.ix_(transient, transient)]
        m = np.linalg.solve(QT, -np.ones(len(transient)))
        B = np.linalg.solve(-QT, self.Q[np.ix_(transient, absorbing)])
        return {"transient": [self.states[i] for i in transient], "expected_time": m, "absorption_probabilities": B}

    def simulate(self, t_end: float, start, rng) -> dict:
        """Path by exponential holding times and jump-chain moves: event times (starting at 0) and states."""
        i = self.index[start]
        t = 0.0
        times, states = [0.0], [i]
        q = self.rates
        P = self.jump_chain().P
        cdf = np.cumsum(P, axis=1)
        cdf[:, -1] = 1.0
        while True:
            if q[i] <= 0.0:
                break
            t += rng.exponential(1.0 / q[i])
            if t > t_end:
                break
            i = min(int(np.searchsorted(cdf[i], rng.random(), side="right")), self.n - 1)
            times.append(t)
            states.append(i)
        return {"times": np.array(times), "states": np.array(states), "t_end": t_end}

    def occupation(self, path) -> np.ndarray:
        """Fraction of [0, t_end] spent in each state along a simulated path."""
        times = np.r_[path["times"], path["t_end"]]
        occ = np.zeros(self.n)
        np.add.at(occ, path["states"], np.diff(times))
        return occ / path["t_end"]


def estimate_generator(times, states, t_end: float, n_states: int) -> dict:
    """MLE of Q from a fully observed path: Q_ij = N_ij / T_i (transitions i -> j over total time in i), with
    standard errors sqrt(N_ij) / T_i. The last sojourn is right-censored at t_end and enters T_i only."""
    times, states = np.asarray(times, float), np.asarray(states, int)
    if len(times) != len(states) or len(times) == 0:
        raise ValueError("times and states must have equal non-zero length")
    if t_end < times[-1]:
        raise ValueError("t_end must be at least the final jump time")
    T = np.zeros(n_states)
    np.add.at(T, states, np.diff(np.r_[times, t_end]))
    N = np.zeros((n_states, n_states))
    np.add.at(N, (states[:-1], states[1:]), 1)
    Q = np.divide(N, T[:, None], out=np.zeros_like(N), where=T[:, None] > 0)
    np.fill_diagonal(Q, 0.0)
    np.fill_diagonal(Q, -Q.sum(axis=1))
    se = np.divide(np.sqrt(N), T[:, None], out=np.zeros_like(N), where=T[:, None] > 0)
    return {"Q": Q, "std_error": se, "counts": N, "occupation_time": T}


def birth_death(birth, death) -> dict:
    """Birth-death generator on 0..n with birth rates lambda_0..lambda_{n-1} and death rates mu_1..mu_n, and its
    stationary law pi_k proportional to prod_{i<k} lambda_i / mu_{i+1} (computed in log-space)."""
    lam, mu = np.asarray(birth, float), np.asarray(death, float)
    if len(lam) != len(mu) or np.any(lam < 0.0) or np.any(mu <= 0.0):
        raise ValueError("birth and death must have equal length with birth >= 0 and death > 0")
    n = len(lam)
    Q = np.zeros((n + 1, n + 1))
    for k in range(n):
        Q[k, k + 1] = lam[k]
        Q[k + 1, k] = mu[k]
    np.fill_diagonal(Q, -Q.sum(axis=1))
    log_w = np.full(n + 1, -np.inf)
    log_w[0] = 0.0
    for k in range(n):
        if lam[k] == 0.0:
            break
        log_w[k + 1] = log_w[k] + math.log(lam[k]) - math.log(mu[k])
    m = float(np.max(log_w))
    w = np.where(np.isfinite(log_w), np.exp(log_w - m), 0.0)
    return {"chain": CTMC(Q), "Q": Q, "stationary": w / w.sum()}


# --------------------------------------------------------------------------------------------- reaction networks


def gillespie(x0, stoich, propensity, t_end: float, rng, max_events: int = 10_000_000) -> dict:
    """Gillespie's direct method (1977): exact sample paths of a reaction network. stoich has one row per
    reaction (the change in each species); propensity(x) returns the reaction rates at state x."""
    x = np.array(x0, dtype=np.int64)
    S = np.asarray(stoich, dtype=np.int64)
    t = 0.0
    ts, xs = [0.0], [x.copy()]
    for _ in range(max_events):
        a = np.asarray(propensity(x), float)
        a0 = float(a.sum())
        if a0 <= 0.0:
            break
        t += rng.exponential(1.0 / a0)
        if t > t_end:
            break
        j = int(np.searchsorted(np.cumsum(a), rng.random() * a0, side="right"))
        x = x + S[min(j, len(a) - 1)]
        ts.append(t)
        xs.append(x.copy())
    return {"t": np.array(ts), "x": np.array(xs)}


def tau_leap(x0, stoich, propensity, t_end: float, tau: float, rng) -> dict:
    """Explicit tau-leaping (Gillespie 2001): each reaction fires Poisson(a_j dt) times per step; negative
    populations are clipped at zero (the method's known failure for small counts)."""
    if t_end < 0.0 or tau <= 0.0:
        raise ValueError("require t_end >= 0 and tau > 0")
    x = np.array(x0, dtype=np.int64)
    S = np.asarray(stoich, dtype=np.int64)
    n = int(math.ceil(t_end / tau - 1e-12)) if t_end > 0.0 else 0
    t_grid = np.minimum(np.arange(n + 1) * tau, t_end)
    xs = np.zeros((n + 1, len(x)), dtype=np.int64)
    xs[0] = x
    clipped = 0
    for k in range(n):
        dt = float(t_grid[k + 1] - t_grid[k])
        a = np.maximum(np.asarray(propensity(x), float), 0.0)
        fires = rng.poisson(a * dt)
        x = x + fires @ S
        if np.any(x < 0):
            clipped += 1
            x = np.maximum(x, 0)
        xs[k + 1] = x
    return {"t": t_grid, "x": xs, "clipped_steps": clipped}


def sample_path_at(t_events, x_events, t_grid) -> np.ndarray:
    """Values of a piecewise-constant path (jumps at t_events) on a time grid."""
    idx = np.searchsorted(t_events, t_grid, side="right") - 1
    return np.asarray(x_events)[np.maximum(idx, 0)]
