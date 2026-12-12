# Chapters (`notebooks/`)

Twenty executed Jupyter chapters organized into four parts, built deterministically from `lessons/00_*.py` through `lessons/19_*.py` via `python tools/build_notebooks.py` and verified in fresh single-threaded IPython kernels via `python tools/check_notebooks.py --execute`.

- **Part I — Randomness, Variates & Monte Carlo (`00–04`)**: Pseudo-random generators and spectral/statistical testing, variate generation, Monte Carlo estimation, variance reduction, and quasi-Monte Carlo.
- **Part II — Discrete-Time Chains, Walks & Branching (`05–08`)**: Discrete-time Markov chains, stationary laws and mixing, absorbing chains and random walks, and Galton–Watson branching processes.
- **Part III — Point Processes, CTMCs, Queues & DES (`09–14`)**: Homogeneous/non-homogeneous/spatial Poisson processes, renewal theory and age replacement, continuous-time Markov chains and Gillespie simulation, queueing theory, discrete-event simulation, and simulation output analysis.
- **Part IV — Diffusion, SDEs, Random Fields, Time Series & MCMC (`15–19`)**: Brownian motion and barrier pricing, stochastic differential equations and multilevel Monte Carlo, Gaussian processes and ARMA time series, Markov chain Monte Carlo and the 2-D Ising phase transition, and an end-to-end call-centre staffing design project.

Worked quantitative solutions to all 60 chapter exercises are in [`../solutions/`](../solutions/).
