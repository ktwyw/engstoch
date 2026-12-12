# Mathematical Notation and Conventions

Consistent notation is maintained across all 20 chapters, 20 worked-solution notebooks, and the `engstoch` source modules.

## Probability, Expectation, and Special Functions

| Symbol | Definition | `engstoch` Routine |
|---|---|---|
| $\mathbb{P}(A)$, $\mathbb{E}[X]$, $\operatorname{Var}(X)$ | Probability of event $A$, expectation, and variance of $X$ | — |
| $\mathbf{1}_A$ | Indicator of event $A$ (equals $1$ on $A$, $0$ otherwise) | — |
| $\Phi(x)$, $\phi(x)$, $\Phi^{-1}(p)$ | Standard normal CDF, density, and quantile (Wichura AS 241) | `special.norm_cdf`, `norm_pdf`, `norm_ppf` |
| $\operatorname{erfcx}(u) = e^{u^2}\operatorname{erfc}(u)$ | Scaled complementary error function | `special.erfcx` |
| $P(a, x)$, $Q(a, x)$ | Regularised lower and upper incomplete gamma functions | `special.gammainc`, `gammaincc` |
| $I_x(a, b)$ | Regularised incomplete beta function | `special.betainc` |
| $t_{\nu, p}$, $\chi^2_{k, p}$, $F_{d_1, d_2, p}$ | Quantiles of the Student $t$, chi-square, and Fisher $F$ laws | `special.t_ppf`, `chi2_ppf`, `f_ppf` |

## Generators, Monte Carlo, and Quasi-Monte Carlo

| Symbol | Definition | Domain / Units |
|---|---|---|
| $x_{k+1} = (a x_k + c) \bmod m$ | Linear congruential recurrence; $u_k = x_k / m \in [0, 1)$ | $x_k \in \{0, \dots, m - 1\}$ |
| $\nu_2$, $1 / \nu_2$ | Dual-lattice shortest vector norm and 2-D spectral line spacing | Dimensionless (-) |
| $\hat{\mu}_n$, $\operatorname{SE}(\hat{\mu}_n) = s / \sqrt{n}$ | Monte Carlo sample mean and standard error | Output units |
| $\operatorname{VRF} = \operatorname{Var}_{\text{MC}} / \operatorname{Var}_{\text{VR}}$ | Cost-normalised variance-reduction factor at equal evaluations | Dimensionless ($\ge 1$ improves on MC) |
| $N_{\text{eff}} = (\sum_{i=1}^n w_i)^2 / \sum_{i=1}^n w_i^2$ | Importance-sampling effective sample size | $N_{\text{eff}} \in [1, n]$ |
| $D_n^{\ast}(\mathcal{P})$ | $L_2^{\ast}$ star discrepancy (Warnock's closed form) | Dimensionless (-) |

## Markov Chains, Point Processes, and Queueing Systems

| Symbol | Definition | Domain / Units |
|---|---|---|
| $\mathbf{P} = (P_{ij})$ | Discrete-time row-stochastic transition matrix ($\sum_j P_{ij} = 1$) | $P_{ij} \in [0, 1]$ |
| $\mathbf{Q} = (Q_{ij})$, $q_i = -Q_{ii}$ | Continuous-time generator ($\sum_j Q_{ij} = 0$) and state exit rate | $\text{time}^{-1}$ |
| $\boldsymbol{\pi}$ | Stationary probability row vector ($\boldsymbol{\pi}\mathbf{P} = \boldsymbol{\pi}$ or $\boldsymbol{\pi}\mathbf{Q} = \mathbf{0}$) | $\sum_i \pi_i = 1$ |
| $\gamma_{\star} = 1 - \lvert\lambda_2\rvert$ | Spectral gap of a reversible or ergodic transition matrix | $\gamma_{\star} \in [0, 1]$ |
| $\mathbf{N} = (\mathbf{I} - \mathbf{Q}_{TT})^{-1}$, $\mathbf{B} = \mathbf{N}\mathbf{R}$ | Fundamental matrix of expected transient visits and absorption matrix | Visits (-), probabilities (-) |
| $G(s) = \sum_{k \ge 0} p_k s^k$, $q$ | Offspring probability generating function and smallest fixed point $G(q) = q$ | $s, q \in [0, 1]$ |
| $\lambda(t)$, $\Lambda(t) = \int_0^t \lambda(s)\,ds$ | Instantaneous and cumulative Poisson arrival intensity | $\text{time}^{-1}$, count (-) |
| $m(t) = \mathbb{E}[N(t)]$ | Renewal function solving $m(t) = F(t) + \int_0^t m(t - s)\,dF(s)$ | Expected renewals (-) |
| $\lambda$, $\mu$, $c$, $a = \lambda / \mu$, $\rho = a / c$ | Arrival rate, service rate, server count, offered load (Erlangs), utilisation | $\rho < 1$ for stability |
| $L$, $L_q$, $W$, $W_q$ | Mean number and mean time in system and in queue ($L = \lambda W$, $L_q = \lambda W_q$) | Customers (-), time |
| $B(c, a)$, $C(c, a)$ | Erlang-B blocking probability and Erlang-C delay probability | $[0, 1]$ |
| $\tau_{\text{int}} = 1 + 2\sum_{k \ge 1} \rho_k$ | Integrated autocorrelation time ($N_{\text{eff}} = n / \tau_{\text{int}}$) | Steps (-) |

## Diffusions, SDEs, Gaussian Processes, Time Series, and MCMC

| Symbol | Definition | Domain / Units |
|---|---|---|
| $W_t$, $[W, W]_t = t$ | Standard Brownian motion and its quadratic variation | $[W, W]_t$ in time units |
| $dX_t = a(t, X_t)\,dt + b(t, X_t)\,dW_t$ | Itô stochastic differential equation | State units |
| $dX_t = \tilde{a}(t, X_t)\,dt + b(t, X_t) \circ dW_t$ | Stratonovich SDE ($\tilde{a} = a - \frac{1}{2} b\,\partial_x b$ in 1-D) | State units |
| $h = T / N$, $\gamma_{\text{strong}}$, $\gamma_{\text{weak}}$ | Time-step size, strong convergence order, and weak convergence order | $\gamma_{\text{strong}} \in \{1/2, 1\}$ |
| $k(s, t)$, $H \in (0, 1)$ | Positive-definite GP covariance kernel and Hurst exponent | Variance units, (-) |
| $\phi(B) X_t = \theta(B) \varepsilon_t$ | Causal/invertible $\operatorname{ARMA}(p, q)$ representation in backshift $B$ | Series units |
| $\beta = 1 / (k_{\text{B}} T)$, $\beta_c = \frac{1}{2}\ln(1 + \sqrt{2})$ | Inverse temperature and 2-D square-lattice Ising critical point ($\approx 0.440687$) | Dimensionless (-) |
