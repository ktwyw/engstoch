# Stochastic Processes and Simulation from Scratch in Python

*Learning by Computing — 20 Executed Chapters, 20 Worked-Solution Notebooks, and a Validated Pure-NumPy Library*

**Yanwei Wang** · School of Engineering, Nazarbayev University, Astana, Kazakhstan

```{figure} images/hero.gif
:width: 680px
:alt: Sample paths of standard Brownian motion growing over t in [0, 1] alongside the empirical exceedance curve of the running maximum converging to the reflection-principle tail 2(1 - Phi(a / sqrt(t))).

Brownian sample paths $W_t$ evolving on $[0, 1]$ toward the barrier $a = 1$ (left), while the empirical running-maximum tail $\mathbb{P}(\max_{0 \le s \le t} W_s \ge a)$ converges to the exact reflection-principle curve $2\bigl(1 - \Phi(a / \sqrt{t})\bigr)$ (right).
```

## Overview and Pedagogy

Stochastic models govern queueing networks, reliability and maintenance policies, chemical reaction kinetics, turbulent and diffusive transport, financial derivatives, signal processing, and Bayesian computation. Yet students frequently encounter probability formulas disconnected from simulation code, or treat stochastic simulators as black boxes whose outputs are reported without confidence intervals, autocorrelation diagnostics, warm-up analysis, or numerical failure checks.

This open textbook and its companion Python package `engstoch` teach stochastic processes and discrete-event simulation through **transparent computation from first principles**:

1. **Pure-NumPy Core (`src/engstoch/`)**: Every distribution function, generator, spectral test, variance-reduction estimator, low-discrepancy sequence, Markov-chain and CTMC solver, renewal integral solver, queueing formula, event-scheduling simulator, SDE integrator, circulant-embedding sampler, ARMA estimator, and MCMC kernel is written cleanly in NumPy without hiding the mathematics behind external black-box libraries.
2. **Inside the Algorithm & Numerical Watch-Outs**: Every chapter builds a 15–35 line NumPy prototype before calling `engstoch`, verifies agreement with `assert` statements, and deliberately exposes real numerical failure modes — Marsaglia's 15 RANDU hyperplanes, small-shape Beta underflow, naive uniformisation subnormal collapse at $\Lambda t = 744$, unfavourable gambler's ruin overflow, discrete barrier-monitoring bias, smooth-kernel Cholesky singularity, and naive i.i.d. confidence-interval undercoverage on correlated chains.
3. **Data with Documented Faults**: Four bundled synthetic engineering logs (`call_centre.csv`, `weather.csv`, `machine_log.csv`, and `prices.csv`) embed realistic data-hygiene hazards — a 90-minute logging outage, zero-duration dropped calls, seasonal non-stationarity, right-censored final sojourns, and volatility regime shifts — culminating in Chapter 19's end-to-end call-centre staffing design.
4. **3-Tier Stratified Validation (`328 / 328` Checks)**: Every routine is checked in continuous integration against exact analytical closed forms and convergence orders (**Tier 1**: 126 checks), `SciPy` reference solvers (**Tier 2**: 41 checks), and fixed-seed Monte Carlo coverage, discrete-event queueing, Onsager-Ising MCMC, and fault-injected dataset benchmarks (**Tier 3**: 161 checks); see [Validation Report](VALIDATION.md).

```{figure} images/checks_overview.png
:width: 680px
:alt: Horizontal stacked bar chart of 328 passing validation checks across 19 stochastic-process modules stratified into Tier 1 analytical closed forms, Tier 2 SciPy references, and Tier 3 Monte Carlo and DES benchmarks.

Stratified verification across all 19 sections of `docs/validate.py` (**328 / 328 passing checks** across Tier 1 analytical identities, Tier 2 `SciPy` reference solvers, and Tier 3 statistical and discrete-event benchmarks).
```

## Book Architecture

| Part | Chapters | Core Mathematical & Computational Themes |
|---|---|---|
| **Part I — Randomness, Variates & Monte Carlo** | `00–04` | LCGs, Hull–Dobell, Marsaglia planes, 2-D spectral test, PCG32, inversion, acceptance–rejection, Vose alias tables, Marsaglia–Tsang gamma, log-space beta, Stein two-stage intervals, antithetic/control/importance/stratified sampling, Common Random Numbers, Halton/Sobol/Korobov QMC, and Cranley–Patterson RQMC |
| **Part II — Discrete-Time Chains, Walks & Branching** | `05–08` | Tarjan communicating classes, periodicity, Perron stationarity, Anderson–Goodman order tests, Kac's return lemma, Kemeny's constant, spectral gap and TV cutoff, PageRank, absorbing fundamental matrix $\mathbf{N} = (\mathbf{I} - \mathbf{Q})^{-1}$, gambler's ruin, reflection principle, arcsine law, Pólya recurrence on $\mathbb{Z}^d$, and Galton–Watson branching fixed points |
| **Part III — Point Processes, CTMCs, Queues & DES** | `09–14` | Homogeneous/NHPP thinning and time rescaling, Garwood intervals, spatial Poisson void laws, Riemann–Stieltjes renewal solver, inspection paradox, age replacement, Padé `[6/6]` $\exp(\mathbf{Q}t)$, mode-centred Fox–Glynn uniformisation, Gillespie SSA and $\tau$-leaping, Erlang B/C, Pollaczek–Khinchine, Erlang-A, Halfin–Whitt staffing, Jackson networks, heap-based DES engine, Sokal/Geyer IAT, batch means, MSER-5, regenerative ratios, and Gelman–Rubin $\hat{R}$ |
| **Part IV — Diffusion, SDEs, Random Fields, Time Series & MCMC** | `15–19` | Lévy midpoint Brownian bridge, quadratic variation, `erfcx`-stabilised inverse-Gaussian first passage, Merton and Reiner–Rubinstein barrier calls, Euler–Maruyama, Milstein, Stratonovich Heun, LCM path-coupled strong order, Giles multilevel Monte Carlo, Wood–Chan circulant embedding, Davies–Harte fBM, kriging, Durbin–Levinson PACF, AIC/BIC AR order selection, Welch PSD, adaptive Metropolis, Gibbs, leapfrog HMC, 2-D Ising phase transition vs Onsager–Yang theory, and data-driven call-centre staffing |

## Running Locally

```bash
git clone https://github.com/ktwyw/engstoch.git
cd engstoch
pip install -e ".[dev,book]"
pytest -q
python docs/validate.py --no-write --strict
jupyter-book start
```

## Author & Licensing

- **Author**: Yanwei Wang — School of Engineering, Nazarbayev University, Astana, Kazakhstan ([NU Profile](https://research.nu.edu.kz/en/persons/yanwei-wang/) · [ORCID `0000-0002-8488-9833`](https://orcid.org/0000-0002-8488-9833) · [GitHub `@ktwyw`](https://github.com/ktwyw))
- **License**: Software under **MIT**; prose, figures, notebook outputs, and synthetic datasets under **CC BY 4.0**.
