# Mathematical Reference and Algorithms (`THEORY.md`)

Concise mathematical derivations and algorithmic specifications for the 21 pure-NumPy modules in `src/engstoch/`. Primary literature citations are listed in [References](references.md).

## 1. Special Functions (`engstoch.special`)

To keep the runtime core dependent solely on NumPy, `engstoch.special` implements double-precision distribution and quantile primitives directly:

- **Normal law**: $\Phi(x) = \frac{1}{2}\operatorname{erfc}(-x / \sqrt{2})$ preserves full relative accuracy into the far left tail ($x \ll 0$); $\Phi^{-1}(p)$ uses Wichura's Algorithm AS 241 rational minimax approximation (`rel_err ~ 1e-16` across $p \in (0, 1)$).
- **Scaled complementary error function**: $\operatorname{erfcx}(u) = e^{u^2}\operatorname{erfc}(u)$ is evaluated directly for $u \le 4$ and via Laplace's continued fraction

  $$
  \operatorname{erfcx}(u) = \frac{1}{\sqrt{\pi}} \cfrac{1}{u + \cfrac{1/2}{u + \cfrac{1}{u + \cfrac{3/2}{u + \cdots}}}}
  $$

  for $u > 4$, preventing intermediate overflow when multiplying $\exp(\text{large})$ by $\Phi(-\text{large})$ in inverse-Gaussian first-passage and barrier-option formulas.
- **Regularised incomplete gamma and beta**: $P(a, x) = \gamma(a, x) / \Gamma(a)$ switches at $x = a + 1$ between the convergent power series and the modified Lentz continued fraction for $Q(a, x) = 1 - P(a, x)$. $I_x(a, b)$ uses the symmetry reflection $I_x(a, b) = 1 - I_{1-x}(b, a)$ around $(a + 1)/(a + b + 2)$ with Lentz's continued fraction.
- **Quantile inversion (`chi2_ppf`, `t_ppf`, `f_ppf`)**: For $p > 1/2$, root-finding solves $S(x) = 1 - p$ directly against the survival function (`chi2_sf`, `t_sf`, `f_sf`) with dynamic upper bracketing and bisection-safeguarded Newton steps so `1 - p = 1e-12` suffers zero `1 - CDF` cancellation.
- **Kolmogorov distribution**: $P(K > x) = 2\sum_{j \ge 1} (-1)^{j-1} e^{-2 j^2 x^2}$ for $x \ge 0.2$ and Jacobi's theta transformation $1 - \frac{\sqrt{2\pi}}{x}\sum_{j \ge 1} \exp\bigl(-(2j - 1)^2 \pi^2 / (8 x^2)\bigr)$ for $x < 0.2$, paired with Stephens' finite-sample correction $(\sqrt{n} + 0.12 + 0.11/\sqrt{n}) D_n$.

## 2. Pseudo-Random Generators and Spectral/Statistical Tests (`rng`, `rngtests`)

A linear congruential generator (LCG) advances $x_{k+1} = (a x_k + c) \bmod m$ and outputs $u_k = x_k / m \in [0, 1)$:

- **Hull–Dobell theorem** (Hull & Dobell 1962): When $c \ne 0$, the period equals $m$ if and only if $\gcd(c, m) = 1$, every prime divisor $q \mid m$ divides $a - 1$, and $4 \mid (a - 1)$ whenever $4 \mid m$.
- **Park–Miller minimal standard** (Park & Miller 1988): $a = 16807 = 7^5$, $c = 0$, $m = 2^{31} - 1$ (Mersenne prime), a primitive root achieving period $m - 1$ on $x_0 \not\equiv 0 \pmod m$ with $x_{10000} = 1043618065$ from $x_0 = 1$.
- **Marsaglia's hyperplanes and RANDU** (Marsaglia 1968): RANDU uses $a = 65539 = 2^{16} + 3$, $c = 0$, $m = 2^{31}$. Because $a^2 - 6a + 9 = (2^{16} + 3 - 3)^2 = 2^{32} \equiv 0 \pmod{2^{31}}$, every consecutive triple satisfies $x_{k+2} \equiv 6 x_{k+1} - 9 x_k \pmod{2^{31}}$, confining $(u_k, u_{k+1}, u_{k+2}) \in [0, 1)^3$ to the **15 parallel planes** $9 u_k - 6 u_{k+1} + u_{k+2} \in \{-5, -4, \dots, 9\}$.
- **2-D spectral test**: Pairs $(u_k, u_{k+1})$ of $x_{k+1} = a x_k \bmod m$ lie on parallel lines separated by $1 / \nu_2$, where $\nu_2 = \min_{(s_1, s_2) \ne (0,0)} \sqrt{s_1^2 + s_2^2}$ over the dual lattice $s_1 + a s_2 \equiv 0 \pmod m$, computed exactly by Gauss–Lagrange 2-D lattice reduction.
- **Modern generators**: `XorShift64Star` (64-bit xorshift state with Vigna's multiplicative scrambler, 53-bit mantissa output) and O'Neill's `PCG32` (64-bit LCG state with XSH-RR random rotation).
- **Autocorrelation standardization**: For centred uniforms $\tilde{u}_t = u_t - 1/2$ at lag $k$ ($1 \le k < n$), $\hat{r}_k = \sum_{t=1}^{n-k} \tilde{u}_t \tilde{u}_{t+k} / \sum_{t=1}^n \tilde{u}_t^2$ has exact numerator variance $(n - k)\sigma^4$ and denominator $n\sigma^2 + O_p(\sqrt{n})$, giving $\operatorname{Var}(\hat{r}_k) \approx (n - k)/n^2$ and $z = \hat{r}_k n / \sqrt{n - k} \xrightarrow{d} \mathcal{N}(0, 1)$.

## 3. Random Variates (`engstoch.rng`)

- **Inversion**: $X = F^{-1}(U)$ using `1 - U` inside $-\ln(1 - U)$ so $U = 0$ never triggers $\ln 0$.
- **Normal variates**: Box–Muller $\sqrt{-2\ln(1 - U_1)}(\cos 2\pi U_2, \sin 2\pi U_2)$, Marsaglia's polar method (acceptance $\pi / 4 \approx 0.7854$), and Kinderman–Monahan ratio of uniforms (acceptance $\sqrt{\pi e}/4 \approx 0.7306$).
- **Marsaglia–Tsang gamma and log-space beta**: For $\alpha \ge 1$, $d = \alpha - 1/3$, $c = (9d)^{-1/2}$, proposals $d(1 + c Z)^3$ with $Z \sim \mathcal{N}(0, 1)$ achieve acceptance $> 95\%$; for $0 < \alpha < 1$, $\operatorname{Gamma}(\alpha) \stackrel{d}{=} \operatorname{Gamma}(\alpha + 1)(1 - U)^{1/\alpha}$. For $\min(a, b) < 1$, `rng.beta` evaluates $\ln X - \ln Y$ directly in log-space so $\operatorname{Beta}(10^{-3}, 10^{-3})$ never underflows to `0 / 0`.
- **Walker–Vose alias method** (Vose 1991): Linear-time $O(K)$ two-worklist table construction followed by $O(1)$ one-comparison sampling per draw.

## 4. Monte Carlo, Variance Reduction, and Quasi-Monte Carlo (`montecarlo`, `qmc`)

For i.i.d. draws $Y_1, \dots, Y_n$ with mean $\mu$ and variance $\sigma^2$, $\hat{\mu}_n = \bar{Y}$ has error $\sigma / \sqrt{n}$ independent of dimension $d$:

- **Stein two-stage sequential sizing**: A pilot of $n_0$ draws estimates $s_0$ and selects $n = \max\bigl(n_0, \lceil (t_{n_0 - 1, 1 - \alpha/2} s_0 / h)^2 \rceil\bigr)$, using Student-$t$ quantiles to account for pilot variance uncertainty.
- **Control variates with OLS leverage**: Regressing $Y$ on $\mathbf{C}$ yields $\hat{\mu}_{\text{CV}} = \bar{Y} - \hat{\boldsymbol{\beta}}^{\top}(\bar{\mathbf{C}} - \boldsymbol{\mu}_C)$ with finite-sample standard error

  $$
  \operatorname{SE}(\hat{\mu}_{\text{CV}}) = \sqrt{\hat{s}_{\varepsilon}^2 \left(\frac{1}{n} + (\bar{\mathbf{C}} - \boldsymbol{\mu}_C)^{\top}\bigl(\mathbf{C}_c^{\top}\mathbf{C}_c\bigr)^{+}(\bar{\mathbf{C}} - \boldsymbol{\mu}_C)\right)}, \qquad \hat{s}_{\varepsilon}^2 = \frac{\operatorname{RSS}}{n - k - 1},
  $$

  and asymptotic variance reduction $1 / (1 - R^2)$.
- **Importance sampling**: Evaluates weights via $w_i \propto \exp(\ell_i - \max_j \ell_j)$ where $\ell_i = \ln f(X_i) - \ln g(X_i)$, reporting the Kong–Liu effective sample size $N_{\text{eff}} = 1 / \sum_{i=1}^n \tilde{w}_i^2$.
- **Quasi-Monte Carlo**: Unscrambled Gray-code Sobol points (Joe & Kuo 2008 direction numbers), prime-base Halton sequences with optional digit-permutation scrambling, and rank-1 Korobov lattices $\mathbf{x}_i = (i / n)(1, a, \dots, a^{d-1}) \bmod 1$ selected via Bernoulli-polynomial $P_2$ or $P_4$ worst-case error criteria. Cranley–Patterson random shifts $(\mathcal{P} + \boldsymbol{\Delta}) \bmod 1$ combine $O(n^{-1 + \varepsilon})$ smooth-integrand convergence with unbiased Student-$t$ confidence intervals.

## 5. Discrete-Time Chains, Random Walks, and Branching (`markov`, `walks`)

- **Structure and ergodic theory**: Communicating classes are extracted by iterative Tarjan strongly connected components; class periods are computed as $\gcd\{\ell(i) + 1 - \ell(j)\}$ over BFS tree edges. On an irreducible chain with stationary vector $\boldsymbol{\pi}$, the Kemeny–Snell fundamental matrix $\mathbf{Z} = (\mathbf{I} - \mathbf{P} + \mathbf{1}\boldsymbol{\pi})^{-1}$ gives mean first-passage times $m_{ij} = (Z_{jj} - Z_{ij}) / \pi_j$ ($i \ne j$), Kac return times $m_{ii} = 1 / \pi_i$, and Kemeny's constant $K = \sum_j \pi_j m_{ij} = \operatorname{tr}(\mathbf{Z}) - 1$.
- **Absorbing chains and non-positive-exponent gambler's ruin**: Partitioning transient states $T$ and absorbing states $A$ gives $\mathbf{N} = (\mathbf{I} - \mathbf{Q})^{-1}$, absorption probabilities $\mathbf{B} = \mathbf{N}\mathbf{R}$, expected absorption steps $\mathbf{t} = \mathbf{N}\mathbf{1}$, and variance $(2\mathbf{N} - \mathbf{I})\mathbf{t} - \mathbf{t} \odot \mathbf{t}$. For unfavourable ruin ($q = 1 - p > p$), factoring out $(q/p)^N$ rewrites the ruin probability in terms of $s = p / q < 1$:

  $$
  u_i = \frac{1 - s^{N - i}}{1 - s^N},
  $$

  keeping all exponents non-positive for arbitrarily large $N$.
- **Galton–Watson branching**: With offspring PGF $G(s) = \mathbb{E}[s^{\xi}]$ and mean $m = G'(1)$, the extinction probability $q = \lim_{n \to \infty} \mathbb{P}(Z_n = 0)$ is the smallest root of $G(s) = s$ in $[0, 1]$ ($q = 1$ for $m \le 1$ when $p_1 < 1$, and $q < 1$ for $m > 1$).

## 6. Point Processes, Renewal Equations, CTMCs, Queues, DES, and Output Analysis (`poisson`, `renewal`, `ctmc`, `queues`, `des`, `output`)

- **Poisson processes**: Lewis–Shedler thinning accepts rate-$\lambda_{\max}$ proposals with probability $\lambda(t) / \lambda_{\max}$ after verifying $0 \le \lambda(t) \le \lambda_{\max}$. Exact Garwood $(1 - \alpha)$ rate intervals for $N$ events over exposure $T$ are $\bigl[\chi^2_{2N, \alpha/2} / (2T),\; \chi^2_{2N+2, 1-\alpha/2} / (2T)\bigr]$.
- **Second-order renewal equation solver**: Discretising $m(t) = F(t) + \int_0^t m(t - s)\,dF(s)$ on $t_k = k h$ with trapezoidal cell averages yields the lower-triangular recursion

  $$
  m_k = \frac{F_k + \frac{1}{2}\sum_{j=1}^{k-1} (m_{k-j} + m_{k-j+1})\,\Delta F_j + \frac{1}{2} m_{k-1}\,\Delta F_1 + \cdots}{1 - \frac{1}{2}\Delta F_1},
  $$

  achieving $O(h^2)$ global accuracy and matching Smith's asymptote $m(t) \sim t/\mu + (\sigma^2 - \mu^2)/(2\mu^2)$.
- **Padé `[6/6]` $\exp(\mathbf{Q}t)$ and mode-centred uniformisation**: `CTMC.transition_matrix` scales $\|\mathbf{Q}t / 2^s\|_{\infty} \le 1/2$, solves the `[6/6]` diagonal Padé system, and squares $s$ times. `CTMC.uniformisation` writes $\mathbf{R} = \mathbf{I} + \mathbf{Q}/\Lambda$ ($\Lambda = \max_i q_i$) and computes Poisson weights outward from the mode $m = \lfloor \Lambda t \rfloor$ starting at $w_m = \exp\bigl(-\Lambda t + m\ln(\Lambda t) - \ln\Gamma(m + 1)\bigr)$, evaluating $\mathbf{R}^{k_{\min}}$ by repeated squaring so even $\Lambda t = 10^4$ avoids `exp(-Lambda t)` subnormal underflow.
- **Queueing and discrete-event simulation**: Stable Erlang-B recursion $B_k = a B_{k-1} / (k + a B_{k-1})$, Erlang-C delay probability $C = c B_c / \bigl(c - a(1 - B_c)\bigr)$, Pollaczek–Khinchine $M/G/1$ mean queue wait $W_q = \lambda \mathbb{E}[S^2] / \bigl(2(1 - \rho)\bigr)$, log-space $M/M/c/K$ balance weights, Halfin–Whitt square-root staffing $c = a + \beta\sqrt{a}$, and heap-scheduled event simulation with time-weighted integrals strictly over $[\max(t_{\text{start}}, t_{\text{warm}}), t_{\text{end}}]$.
- **Correlated output analysis**: FFT autocovariances feed Sokal's self-consistent window ($M \ge c\,\hat{\tau}(M)$ with $\hat{\tau}(M) > 0$) and Geyer's initial positive sequence, non-overlapping batch means, White's MSER-5 transient truncation, regenerative cycle ratios, and multi-chain Gelman–Rubin $\hat{R}$.

## 7. Diffusions, SDEs, Gaussian Processes, Time Series, and MCMC (`brownian`, `sde`, `gaussian`, `timeseries`, `mcmc`)

- **Brownian motion and barrier pricing**: Exact Ornstein–Uhlenbeck transition variance $\sigma^2 \bigl(1 - e^{-2\theta \Delta t}\bigr)/(2\theta)$ evaluated via `-expm1(-2*theta*dt)/(2*theta)` for smooth $\theta \to 0$ continuity; Brownian-bridge interval crossing probability $p_{\text{cross}} = \exp\bigl(-2(a - X_k)_{+}(a - X_{k+1})_{+} / (\sigma^2 \Delta t)\bigr)$; and closed-form down-and-out call pricing across both $B \le K$ (Merton 1973) and $B > K$ (Reiner & Rubinstein 1991).
- **Itô vs Stratonovich SDEs and multilevel Monte Carlo**: Euler–Maruyama achieves strong order $1/2$ and weak order $1$; Milstein adds $\frac{1}{2} b b'\bigl((\Delta W_k)^2 - \Delta t\bigr)$ to reach strong order $1$; predictor–corrector stochastic Heun converges to the Stratonovich solution of $dX = \tilde{a}\,dt + b \circ dW$. `sde.strong_order` couples arbitrary step lists on a single fine Brownian path of $N_{\max} = \operatorname{lcm}(\text{steps\_list})$ increments. Giles' multilevel Monte Carlo telescoping sum $\mathbb{E}[P_L] = \mathbb{E}[P_0] + \sum_{\ell=1}^L \mathbb{E}[P_\ell - P_{\ell-1}]$ reuses pilot draws and allocates $N_\ell \propto \sqrt{V_\ell / C_\ell}$.
- **Circulant embedding, kriging, and ARMA**: Wood–Chan FFT circulant embedding samples stationary Gaussian fields and Davies–Harte fractional Brownian motion in $O(n \log n)$ operations; Cholesky GP conditioning computes exact posterior means, covariances, and log marginal likelihoods; Durbin–Levinson solves Toeplitz Yule–Walker systems in $O(p^2)$; `select_ar_order` compares $p \in \{0, 1, \dots, p_{\max}\}$ on a common effective sample by AIC or BIC.
- **MCMC and 2-D Ising exact benchmarks**: Robbins–Monro adaptive random-walk Metropolis (targeting $0.234$ in high dimension), systematic Gibbs, symplectic leapfrog HMC ($O(\epsilon^2)$ Hamiltonian error), checkerboard-vectorised Metropolis and heat-bath updates on the $L \times L$ periodic Ising lattice benchmarked against Onsager's exact energy (via arithmetic–geometric mean elliptic integral $K(k)$) and the Onsager–Yang spontaneous magnetisation $\bigl(1 - \sinh^{-4}(2\beta)\bigr)^{1/8}$ for $\beta > \beta_c$.
