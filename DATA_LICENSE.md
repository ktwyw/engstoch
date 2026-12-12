# Content and Data Licensing

This repository separates software licensing from educational text, figures, and bundled synthetic datasets:

1. **Software (`src/engstoch/`, `tests/`, `tools/`, `lessons/_preamble.py`, and code cells):**
   Licensed under the **MIT License** — see [`LICENSE`](LICENSE).

2. **Educational Prose, Figures, and Notebook Outputs (`docs/`, `notebooks/`, `solutions/`, `lessons/`, `solution_lessons/`, and `docs/images/`):**
   © 2026 Yanwei Wang, licensed under the **Creative Commons Attribution 4.0 International License (CC BY 4.0)** — https://creativecommons.org/licenses/by/4.0/.

3. **Bundled Course Datasets (`src/engstoch/data/*.csv`):**
   All four CSV files (`call_centre.csv`, `weather.csv`, `machine_log.csv`, and `prices.csv`) are reproducible synthetic engineering datasets generated deterministically by [`tools/make_course_data.py`](tools/make_course_data.py) with documented measurement faults (logging outage, zero-duration dropped calls, seasonal non-stationarity, right-censored final sojourn, and volatility regime shift). They contain no personal or third-party proprietary records and are released under **CC BY 4.0**.
