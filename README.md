<div align="center">

# Stochastic Processes and Simulation from Scratch in Python (`engstoch`)

**A validated pure-NumPy stochastic-processes and discrete-event-simulation library paired with an open textbook of 20 executed chapters and 20 worked-solution notebooks.**

[![tests](https://github.com/ktwyw/engstoch/actions/workflows/tests.yml/badge.svg)](https://github.com/ktwyw/engstoch/actions/workflows/tests.yml)
[![book](https://github.com/ktwyw/engstoch/actions/workflows/book.yml/badge.svg)](https://ktwyw.github.io/engstoch/)
[![validation](https://img.shields.io/badge/validation-328%2F328%20checks-brightgreen)](docs/VALIDATION.md)
[![notebooks](https://img.shields.io/badge/notebooks-20%20chapters%20%2B%2020%20solutions-orange)](notebooks)
[![python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](pyproject.toml)
[![license](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![content](https://img.shields.io/badge/text%20%26%20figures-CC%20BY%204.0-lightgrey)](DATA_LICENSE.md)
[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--8488--9833-a6ce39)](https://orcid.org/0000-0002-8488-9833)

**Read the Open Textbook Online:** [https://ktwyw.github.io/engstoch/](https://ktwyw.github.io/engstoch/)

<img src="docs/images/hero.gif" width="680" alt="Brownian sample paths evolving on [0, 1] toward the level a = 1 alongside the empirical running-maximum tail converging to the instantaneous reflection-principle curve 2(1 - Phi(a / sqrt(t)))">

</div>

`engstoch` builds stochastic processes and discrete-event simulation from scratch in pure NumPy (`dependencies = ["numpy>=1.24"]`) and teaches every algorithm through verified computation:

- **Randomness, Variates & Monte Carlo (`00–04`)**: Linear congruential generators, Marsaglia's 15 RANDU hyperplanes, Gauss–Lagrange 2-D spectral test, `xorshift64*` and `PCG32`; inversion, acceptance–rejection, Box–Muller, Vose alias tables, Marsaglia–Tsang gamma, log-space beta, and Gaussian copulas; Stein two-stage confidence intervals, antithetic and control variates, log-stabilised importance sampling, proportional/Neyman stratified sampling, Common Random Numbers, Halton/Sobol/Korobov QMC, and Cranley–Patterson randomised QMC.
- **Discrete-Time Chains, Walks & Branching (`05–08`)**: Tarjan communicating classes and periodicity, Perron stationarity, Anderson–Goodman order tests, Kac's return lemma, Kemeny's constant, spectral gap and total-variation mixing, PageRank, absorbing fundamental matrix $\mathbf{N} = (\mathbf{I} - \mathbf{Q})^{-1}$, overflow-free gambler's ruin, reflection principle, arcsine law, Pólya recurrence on $\mathbb{Z}^d$, and Galton–Watson branching fixed points.
- **Point Processes, CTMCs, Queues & DES (`09–14`)**: Homogeneous and Lewis–Shedler thinned Poisson processes, Garwood intervals, spatial void laws; second-order Riemann–Stieltjes renewal solver, inspection paradox, and age-replacement optimisation; Padé `[6/6]` $\exp(\mathbf{Q}t)$, mode-centred Fox–Glynn uniformisation, birth–death chains, Gillespie SSA, and $\tau$-leaping; Erlang B/C, Pollaczek–Khinchine, Erlang-A abandonment, Halfin–Whitt staffing, Jackson networks, heap-scheduled discrete-event simulation, Sokal/Geyer integrated autocorrelation time, batch means, MSER-5, regenerative ratios, and Gelman–Rubin $\hat{R}$.
- **Diffusions, SDEs, Random Fields, Time Series & MCMC (`15–19`)**: Lévy midpoint Brownian bridge, `erfcx`-stabilised inverse-Gaussian first passage, Merton and Reiner–Rubinstein barrier pricing; Euler–Maruyama, Milstein, Stratonovich Heun, LCM path-coupled strong convergence, CIR full truncation, and Giles multilevel Monte Carlo; Wood–Chan circulant embedding, Davies–Harte fBM, kriging, Durbin–Levinson PACF, AIC/BIC AR order selection, and Welch spectra; adaptive random-walk Metropolis, Gibbs, leapfrog HMC, 2-D Ising phase transition vs Onsager–Yang exact theory, and an end-to-end call-centre staffing project on fault-injected operational logs.

```python
import numpy as np
from engstoch import ctmc, des, markov, queues, sde

# Exact Erlang-C delay vs discrete-event simulation
wq_exact = queues.mmc(lam=4.0, mu=1.0, c=6)["Wq"]                  # 0.142429...
sim = des.call_centre(lambda t: 4.0, 4.0, lambda g: g.exponential(1.0), 6, 20_000.0, np.random.default_rng(0))

# Mode-centred CTMC uniformisation at Lambda * t = 800 (no exp(-800) underflow)
P_t = ctmc.CTMC([[-200.0, 200.0], [100.0, -100.0]]).uniformisation(4.0)["P"]

# Mean first-passage matrix and Multilevel Monte Carlo option pricing
mfp = markov.MarkovChain([[0.9, 0.1], [0.5, 0.5]]).mean_first_passage()
price = sde.mlmc(lambda S: np.maximum(S - 100.0, 0.0), 100.0, 0.05, 0.2, 1.0, 0.02, np.random.default_rng(1))["estimate"]
```

## 3-Tier Stratified Validation (`328 / 328` Checks)

Every routine in `src/engstoch/` is verified in CI (`python docs/validate.py --no-write --strict`, with `RuntimeWarning` elevated to error) across three complementary tiers documented in [`docs/VALIDATION.md`](docs/VALIDATION.md):

<div align="center">
<img src="docs/images/checks_overview.png" width="660" alt="328 passing validation checks across 19 modules stratified into Tier 1 analytical closed forms, Tier 2 SciPy references, and Tier 3 Monte Carlo, DES, MCMC, and course-dataset benchmarks">
</div>

| Tier | Scope | Checks | Representative Benchmarks |
|---|---|---:|---|
| **Tier 1 (`T1`)** | Exact analytical closed forms, reference constants & convergence orders | **126 / 126** | Park–Miller $x_{10000} = 1043618065$, PCG32 reference stream, Knuth $\nu_2^2 = 282475250$, Marsaglia's 15 planes, Erlang C, Pollaczek–Khinchine, Kac & Kemeny identities, $O(h^2)$ renewal and leapfrog orders, $O(h^{1/2})$ Euler and $O(h^1)$ Milstein strong orders, Onsager energy $-\sqrt{2}$ at $\beta_c$, Held–Karp TSP optimum |
| **Tier 2 (`T2`)** | Independent `SciPy` numerical reference solvers | **41 / 41** | `scipy.special` (`erfcx`, `gammainc`, `gammaincc`, `betainc`, `lambertw`), `scipy.stats` (`norm`, `chi2`, `t`, `f`, `invgauss`, `kstwobign`), `scipy.stats.qmc` (`Sobol`, `Halton`, `L2-star`), `scipy.linalg` (`expm`, `solve_continuous_lyapunov`, `solve_toeplitz`), `scipy.signal` (`periodogram`, `welch`) |
| **Tier 3 (`T3`)** | Monte Carlo coverage, DES/queueing consistency, MCMC & datasets | **161 / 161** | Interval coverage (normal, Student-$t$, Garwood, batch means), Erlang-A abandonment vs birth–death CTMC, Kermack–McKendrick major SIR outbreak size, Merton & Reiner–Rubinstein bridge-corrected barrier pricing, Onsager–Yang $32 \times 32$ Ising recovery, and fault-injected dataset recovery |

## Open Textbook Curriculum (20 Chapters + 20 Worked Solutions)

Every chapter follows a consistent six-part *Learning by Computing* structure — learning objectives and notation table, probabilistic derivations, a from-scratch NumPy `"Inside the Algorithm"` verification and numerical watch-out, publication visuals, self-check questions, and three quantitative exercises solved in [`solutions/`](solutions/).

| Ch. | Chapter Notebook | Worked Solutions | Core Methods & Watch-Outs |
|:--:|---|:-:|---|
| `00` | [Randomness and Pseudo-Random Generators](notebooks/00_randomness_and_generators.ipynb) | [Solutions 00](solutions/00_solutions.ipynb) | Hull–Dobell, RANDU's 15 planes, 2-D spectral test, `PCG32`, Slutsky lag-$k$ correlation |
| `01` | [Generating Random Variates](notebooks/01_generating_random_variates.ipynb) | [Solutions 01](solutions/01_solutions.ipynb) | Inversion, rejection, Box–Muller/polar, Vose alias tables, Marsaglia–Tsang gamma, log-space beta |
| `02` | [Monte Carlo Estimation and Error](notebooks/02_monte_carlo_estimation.ipynb) | [Solutions 02](solutions/02_solutions.ipynb) | CLT & Student-$t$ intervals, skewness undercoverage, Stein two-stage sizing, Wilson rare-event CIs |
| `03` | [Variance Reduction](notebooks/03_variance_reduction.ipynb) | [Solutions 03](solutions/03_solutions.ipynb) | Antithetic pairs, OLS control variates, tilted importance sampling & ESS, Neyman stratification, CRN |
| `04` | [Quasi-Monte Carlo](notebooks/04_quasi_monte_carlo.ipynb) | [Solutions 04](solutions/04_solutions.ipynb) | Scrambled Halton, Joe–Kuo Sobol `(0, m, s)`-nets, Korobov lattices, Warnock $D_n^{\ast}$, Cranley–Patterson RQMC |
| `05` | [Discrete-Time Markov Chains](notebooks/05_discrete_time_markov_chains.ipynb) | [Solutions 05](solutions/05_solutions.ipynb) | Tarjan classes & periodicity, transition MLE, Anderson–Goodman order test, seasonal `weather.csv` |
| `06` | [Long-Run Behaviour and Mixing](notebooks/06_long_run_behaviour_and_mixing.ipynb) | [Solutions 06](solutions/06_solutions.ipynb) | Stationary laws, Kac return times, Kemeny's constant, spectral gap, periodic vs lazy Ehrenfest, PageRank |
| `07` | [Absorption, Hitting Times, and Random Walks](notebooks/07_absorption_hitting_and_random_walks.ipynb) | [Solutions 07](solutions/07_solutions.ipynb) | Fundamental matrix $\mathbf{N}$, overflow-free gambler's ruin, reflection, arcsine law, Dvoretzky–Erdős & Pólya |
| `08` | [Branching Processes](notebooks/08_branching_processes.ipynb) | [Solutions 08](solutions/08_solutions.ipynb) | Galton–Watson PGFs, extinction fixed point $G(q) = q$, critical $1/n$ survival, total progeny |
| `09` | [The Poisson Process](notebooks/09_the_poisson_process.ipynb) | [Solutions 09](solutions/09_solutions.ipynb) | Order statistics, Lewis–Shedler thinning, time rescaling, Garwood CIs, `call_centre.csv` outage diagnostics |
| `10` | [Renewal Processes](notebooks/10_renewal_processes.ipynb) | [Solutions 10](solutions/10_solutions.ipynb) | $O(h^2)$ renewal solver, Smith's asymptote, heavy-tailed inspection paradox, age-replacement policy |
| `11` | [Continuous-Time Markov Chains](notebooks/11_continuous_time_markov_chains.ipynb) | [Solutions 11](solutions/11_solutions.ipynb) | Padé $\exp(\mathbf{Q}t)$, mode-centred uniformisation ($\Lambda t = 744$), right-censored `machine_log.csv`, Gillespie SIR |
| `12` | [Queueing Theory](notebooks/12_queueing_theory.ipynb) | [Solutions 12](solutions/12_solutions.ipynb) | Erlang B/C, log-space $M/M/c/K$, Pollaczek–Khinchine, Allen–Cunneen, Halfin–Whitt staffing, Jackson networks |
| `13` | [Discrete-Event Simulation](notebooks/13_discrete_event_simulation.ipynb) | [Solutions 13](solutions/13_solutions.ipynb) | Heap event calendar, `[t_start, t_end]` time-weighted integrals, Erlang-A abandonment, `(s, S)` inventory |
| `14` | [Simulation Output Analysis](notebooks/14_output_analysis.ipynb) | [Solutions 14](solutions/14_solutions.ipynb) | Sokal & Geyer IAT, batch means vs naive i.i.d. CIs, Welch & MSER-5 warm-up, regenerative ratios, $\hat{R}$ |
| `15` | [Brownian Motion](notebooks/15_brownian_motion.ipynb) | [Solutions 15](solutions/15_solutions.ipynb) | Lévy bridge refinement, quadratic variation, `erfcx` first passage, Rao–Blackwell barrier calls, `prices.csv` |
| `16` | [Stochastic Differential Equations](notebooks/16_stochastic_differential_equations.ipynb) | [Solutions 16](solutions/16_solutions.ipynb) | Euler–Maruyama, Milstein, Stratonovich Heun, LCM strong order, CIR full truncation, Giles MLMC |
| `17` | [Gaussian Processes and Time Series](notebooks/17_gaussian_processes_and_time_series.ipynb) | [Solutions 17](solutions/17_solutions.ipynb) | Wood–Chan circulant embedding, Davies–Harte fBM, kriging, Durbin–Levinson PACF, AIC/BIC ($p \ge 0$), Welch PSD |
| `18` | [Markov Chain Monte Carlo](notebooks/18_markov_chain_monte_carlo.ipynb) | [Solutions 18](solutions/18_solutions.ipynb) | Robbins–Monro RWM $O(d)$ scaling vs leapfrog HMC, Gibbs ridges, 2-D Ising vs Onsager–Yang, annealing |
| `19` | [Capstone: Staffing a Call Centre from Data](notebooks/19_project_staffing_a_call_centre.ipynb) | [Solutions 19](solutions/19_solutions.ipynb) | Fault-aware NHPP & handle-time estimation, SIPP vs DES staffing verification, exact integer shift cover |

Mathematical derivations and references are collected in [`docs/notation.md`](docs/notation.md), [`docs/THEORY.md`](docs/THEORY.md), and [`docs/references.md`](docs/references.md).

## Visual Gallery

All gallery figures are generated deterministically from `engstoch` via `python tools/make_images.py`:

| | |
|:-:|:-:|
| <img src="docs/images/randu.png" width="430" alt="Orthographic edge-on 3D view showing RANDU triples on 15 parallel Marsaglia planes versus Park-Miller triples filling the unit cube"><br>Orthographic edge-on projection of RANDU's 15 Marsaglia planes vs Park–Miller | <img src="docs/images/ising.png" width="430" alt="2x2 panel showing 2D Ising spin configurations below, at, and above critical inverse temperature beta_c alongside Onsager-Yang spontaneous magnetisation"><br>2-D Ising spin configurations across $\beta_c$ and exact Onsager–Yang magnetisation |
| <img src="docs/images/qmc.png" width="430" alt="512 pseudo-random points compared with 512 Joe-Kuo Sobol low-discrepancy net points"><br>Pseudo-random vs Joe–Kuo Sobol $(0, 9, 2)$-net ($L_2^{\ast}$ discrepancy $5.3\times$ lower at $n = 512$) | <img src="docs/images/sde_order.png" width="360" alt="Log-log strong error convergence of Euler-Maruyama order 1/2 and Milstein order 1 on coupled Brownian paths"><br>Coupled-path strong convergence: Euler–Maruyama $O(h^{1/2})$ vs Milstein $O(h^1)$ |
| <img src="docs/images/sir.png" width="430" alt="Gillespie stochastic SIR trajectories separated into minor fade-outs and major epidemics alongside bimodal final outbreak size histogram"><br>Gillespie SIR minor fade-outs vs major Kermack–McKendrick epidemics | <img src="docs/images/call_centre.png" width="430" alt="Full-horizon 08:00-20:00 piecewise-constant arrival intensity stairs and SIPP Erlang-C hourly staffing profile"><br>Capstone call-centre arrival intensity $\lambda(t)$ and SIPP staffing requirement |

## Installation

```bash
# Pure-NumPy core library:
pip install "engstoch @ git+https://github.com/ktwyw/engstoch.git"

# With notebook & plotting dependencies (SciPy, Matplotlib, pandas, JupyterLab):
pip install "engstoch[notebooks] @ git+https://github.com/ktwyw/engstoch.git"

# Full development & Jupyter Book 2 environment:
git clone https://github.com/ktwyw/engstoch.git
cd engstoch
pip install -e ".[dev,book]"
```

## Companion Open Textbooks

- [Bayesian Optimization and Surrogate Modelling from Scratch in Python (`engbayesopt`)](https://github.com/ktwyw/engbayesopt) — [Live Book](https://ktwyw.github.io/engbayesopt/)
- [Regression Analysis from Scratch in Python (`engregress`)](https://github.com/ktwyw/engregress) — [Live Book](https://ktwyw.github.io/engregress/)
- [Computational Rheology Trilogy: Fundamentals](https://github.com/ktwyw/computational-rheology-fundamentals) · [Applied](https://github.com/ktwyw/computational-rheology-applied) · [Advanced](https://github.com/ktwyw/computational-rheology-advanced)
- [Polymer Physics: Learning by Computing (`polyphys`)](https://github.com/ktwyw/polyphys) · [Molecular Simulations I: Foundations](https://github.com/ktwyw/molecular-simulations-1-foundations) · [Computational Materials Science](https://github.com/ktwyw/computational-materials-science)

## Author

Yanwei Wang · School of Engineering, Nazarbayev University, Astana, Kazakhstan · [NU Researcher Profile](https://research.nu.edu.kz/en/persons/yanwei-wang/) · [wangyanwei@gmail.com](mailto:wangyanwei@gmail.com) · ORCID [0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833) · [GitHub @ktwyw](https://github.com/ktwyw)

## Citing

If you use this book or its code, please cite it via [`CITATION.cff`](CITATION.cff) or:

```bibtex
@software{Wang2026engstoch,
  author  = {Wang, Yanwei},
  title   = {Stochastic Processes and Simulation from Scratch in Python},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/ktwyw/engstoch}
}
```

## License

- Code (`src/engstoch/`, `tests/`, `tools/`): MIT ([`LICENSE`](LICENSE))
- Text, figures, notebook outputs, and synthetic course datasets (`src/engstoch/data/`): CC BY 4.0 ([`DATA_LICENSE.md`](DATA_LICENSE.md))
