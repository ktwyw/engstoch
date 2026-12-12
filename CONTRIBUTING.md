# Contributing to `engstoch`

Contributions that improve mathematical clarity, numerical stability, pedagogical explanations, or validation coverage are welcome via GitHub pull requests or issues.

## Core Design Principles

1. **Pure-NumPy runtime core**: `src/engstoch/` (excluding the lazy-loaded `engstoch.plotting` helper) depends solely on Python `>=3.10` and `numpy>=1.24`. `SciPy`, `Matplotlib`, and `pandas` belong only in `docs/validate.py`, `tools/`, and notebooks.
2. **Modular percent-format notebook sources**: Edit canonical sources in `lessons/00..19_*.py` and `solution_lessons/00..19_solutions.py`, rebuild `.ipynb` files via `python tools/build_notebooks.py`, and re-execute in fresh single-threaded BLAS kernels via `python tools/check_notebooks.py --execute`.
3. **Strict verification**: Every change to `src/engstoch/` must pass `ruff check .`, `pytest -q` (with `RuntimeWarning` elevated to error), and `python docs/validate.py --no-write --strict`.

## Local Development Workflow

```bash
pip install -e ".[dev,book]"
ruff check .
pytest -q
python docs/validate.py --no-write --strict
python tools/build_notebooks.py --check
python tools/check_notebooks.py
jupyter-book build --html
```
