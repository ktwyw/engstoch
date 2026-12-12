# Changelog

All notable changes to `engstoch` are documented in this file.

## [1.0.0] — 2026-12-12

### Added
- **Jupyter Book 2 Open Textbook (`https://ktwyw.github.io/engstoch/`)**: Configured `myst.yml`, `.github/workflows/book.yml`, `docs/intro.md`, `docs/notation.md`, LaTeX-typeset `docs/THEORY.md`, primary-source `docs/references.md`, and `DATA_LICENSE.md` (`MIT` code + `CC BY 4.0` prose, figures, and synthetic datasets).
- **Publication Visual System (`engstoch.plotting`)**: Lazy-loaded 14-stop Josey et al. (*Nature* 2024) palette, 200-dpi boxed four-spine Matplotlib styling, in-axes `(a)`, `(b)` panel labels, and `slope_triangle` annotations, keeping runtime `engstoch` strictly NumPy-only.
- **Modular 40-Notebook Pipeline**: Percent-format canonical sources in `lessons/00..19_*.py` and `solution_lessons/00..19_solutions.py` synchronized via `tools/build_notebooks.py --check`, executed in fresh single-threaded BLAS IPython kernels (`tools/execute_inprocess.py`), and verified by `tools/check_notebooks.py`.
- **3-Tier Stratified Validation (`328 / 328`) & Atomic Regression Suite**: Expanded `docs/validate.py` (`--write`, `--no-write`, `--strict`) into Tier 1 (126 exact closed forms & convergence orders), Tier 2 (41 `SciPy` reference checks), and Tier 3 (161 Monte Carlo, queueing, DES, MCMC, and dataset checks), plus `tests/test_regressions_v100.py` and `tests/test_docs_and_hygiene.py`.
- **Scaled Complementary Error Function & Extended Barrier/Model Selection API**: Added `special.erfcx`, `special.t_sf`, `special.f_cdf/f_sf/f_ppf`, `queues.simulate_ggc` `"exit"` timestamps, `timeseries.select_ar_order` $p = 0$ white-noise candidate and BIC support, and `qmc.search_korobov` smoothness $\alpha = 4$.

### Fixed
- **SDE Strong-Order Coupling (`sde.strong_order`)**: Coarsens shared Brownian paths from $\operatorname{lcm}(\text{steps\_list})$ rather than `max(steps_list)`, eliminating path-truncation bias on non-divisible step grids and supporting vector SDEs.
- **CTMC Uniformisation (`ctmc.CTMC.uniformisation`)**: Replaces `exp(-L t)` forward recursion (which underflowed to subnormals around $\Lambda t \approx 744$) with mode-centred outward Poisson weights and repeated squaring for $R^{k_{\min}}$.
- **DES Operating Horizon (`des.call_centre`)**: Enforces $0 \le \lambda(t) \le \lambda_{\max}$ during thinning, supports `t_start`, and freezes `TimeWeighted` queue and occupancy statistics at `t_end` over $[\max(t_{\text{start}}, t_{\text{warm}}), t_{\text{end}}]$ before draining pre-closing callers.
- **Serial Autocorrelation Test (`rngtests.autocorrelation_test`)**: Uses the exact Slutsky standard error $\sqrt{n - k}/n$ (`z = r * n / sqrt(n - lag)`) and cancellation-free `2 * norm_cdf(-abs(z))`.
- **Special Functions & Variates**: Survival-safeguarded vectorized `chi2_ppf` and `t_ppf` into extreme upper tails, `gammainc(a, inf) == 1.0`, log-space `rng.beta` preventing `0/0 = NaN` for small shapes, mode-windowed vectorized `rng.poisson`, overflow-free `walks.ruin_probability`/`ruin_duration`, `brownian.ou_exact` smooth $\theta \to 0$ limit, `erfcx`-stabilised `brownian.first_passage_cdf`, Reiner–Rubinstein $B > K$ branch in `brownian.down_and_out_call`, symmetric `NaN` filtering in `queues.number_in_system`, log-space `queues.mmck` and `ctmc.birth_death`, positive-floor Sokal/Geyer `output.iat`, pilot-reusing `sde.mlmc`, exact noise-corrupted `gaussian.condition`, and `NaN`/`-inf`-safe `mcmc.metropolis`.

## [0.1.0] — 2026-11-20

- Initial baseline pure-NumPy stochastic-processes library, four synthetic CSV datasets, and 20-chapter course draft.
