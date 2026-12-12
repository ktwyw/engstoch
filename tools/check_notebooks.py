"""Validate and optionally execute all 40 lesson and solution notebooks in fresh kernels."""

from __future__ import annotations

import argparse
import ast
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]

BAD_MATH_PATTERNS = [
    (re.compile(r"\(\$"), "adjacent opening paren before inline math '($'"),
    (re.compile(r"\$\)"), "adjacent closing paren after inline math '$)'"),
    (re.compile(r"\w-\$|\S\$-[A-Za-z0-9]"), "hyphen touching inline math delimiter (e.g. 'word-$x$' or '$x$-word')"),
    (re.compile(r"\^\*"), "unbraced superscript asterisk '^*' (use '^{\\ast}')"),
    (re.compile(r"\$[–—]|[–—]\$"), "en/em-dash touching math delimiter"),
    (re.compile(r"\\,|\\;|\\!"), "LaTeX thin/negative space '\\,', '\\;', or '\\!'"),
]

PROMO_RE = re.compile(
    r"\b(famous|infamous|astonishing|disastrous|explodes|exploding|amazing|awesome|magical|stunning)\b",
    flags=re.IGNORECASE,
)


def strip_code_fences_and_spans(md: str) -> str:
    text = re.sub(r"```.*?```", "", md, flags=re.DOTALL)
    text = re.sub(r"`[^`]*`", "", text)
    return text


def check_markdown_hygiene(md: str, label: str, nb_path: Path) -> None:
    cleaned = strip_code_fences_and_spans(md)
    for regex, description in BAD_MATH_PATTERNS:
        match = regex.search(cleaned)
        if match:
            raise AssertionError(f"MathJax hygiene violation in {label}: {description} near {match.group(0)!r}")
    for line in cleaned.splitlines():
        if line.lstrip().startswith("|"):
            for match in re.finditer(r"\$[^$]+\$", line):
                if "|" in match.group(0):
                    raise AssertionError(f"GFM table pipe inside inline math in {label}: {match.group(0)!r}")
    for m_link in re.finditer(r"(?<!!)\[[^\]]+\]\(([^)]+)\)", cleaned):
        href = m_link.group(1).strip()
        if href.startswith(("http://", "https://", "mailto:", "#")):
            continue
        target_rel = href.split("#", 1)[0]
        if target_rel and not (nb_path.parent / target_rel).resolve().exists():
            raise AssertionError(f"Broken relative link in {label}: {href!r}")

    no_images = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", cleaned)
    if re.search(r"(?<!\\)!(?!=)", no_images):
        raise AssertionError(
            f"Exclamation mark '!' in {label} (including raw factorials in math; use \\Gamma(n + 1) or 1\\cdot 2\\cdots n)"
        )
    promo = PROMO_RE.search(no_images)
    if promo:
        raise AssertionError(f"Promotional/hyperbolic word {promo.group(0)!r} in {label}")

    prose_no_math = re.sub(r"\$\$.*?\$\$", "", no_images, flags=re.DOTALL)
    prose_no_math = re.sub(r"\$[^$]*\$", "", prose_no_math)
    prose_no_links = re.sub(r"\[[^\]]*\]\([^)]*\)", "", prose_no_math)
    if "[...]" in prose_no_links or "TBD" in prose_no_links or "TODO" in prose_no_links:
        raise AssertionError(f"Placeholder token in prose of {label}")
    for line in prose_no_links.splitlines():
        s = line.strip()
        if s.startswith("|") and set(s) <= {"|", "-", ":", " "}:
            continue
        if "--" in line:
            raise AssertionError(
                f"ASCII double-hyphen '--' in prose of {label} (use em-dash '—' or en-dash '–'): {line!r}"
            )


def discover_notebooks(pattern: str) -> list[Path]:
    paths = sorted((ROOT / "notebooks").rglob(pattern)) + sorted((ROOT / "solutions").rglob(pattern))
    return [p for p in paths if ".ipynb_checkpoints" not in p.parts]


def check_one(path: Path, execute: bool) -> str:
    start = time.perf_counter()
    rel = path.relative_to(ROOT).as_posix()
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    for idx, cell in enumerate(notebook.cells):
        if cell.cell_type == "code":
            ast.parse(cell.source, filename=f"{rel}#cell-{idx}")
        elif cell.cell_type == "markdown":
            check_markdown_hygiene(cell.source, f"{rel}#cell-{idx}", path)

    if execute:
        env = os.environ.copy()
        for k in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ):
            env[k] = "1"
        subprocess.run(
            [sys.executable, str(ROOT / "tools" / "execute_inprocess.py"), str(path)],
            check=True,
            timeout=420,
            env=env,
        )
        notebook = nbformat.read(path, as_version=4)

    code_cells = [c for c in notebook.cells if c.cell_type == "code"]
    figures = 0
    asserts = 0
    for idx, cell in enumerate(code_cells):
        if "assert " in cell.source:
            asserts += 1
        if cell.get("execution_count") is None:
            raise AssertionError(f"Unexecuted code cell in {rel} (code cell {idx})")
        for out in cell.get("outputs", []):
            if out.get("output_type") == "error":
                raise AssertionError(f"Error output in {rel} (code cell {idx})")
            if out.get("output_type") == "stream" and out.get("name") == "stderr":
                txt = out.get("text", "")
                if "Warning" in txt:
                    raise AssertionError(f"Runtime/UserWarning in stderr of {rel} (code cell {idx}): {txt!r}")
            if "image/png" in out.get("data", {}):
                figures += 1
    if figures < 1:
        raise AssertionError(f"Expected at least 1 embedded PNG figure in {rel}")
    if asserts < 1:
        raise AssertionError(f"Expected at least 1 quantitative assert check in {rel}")
    elapsed = time.perf_counter() - start
    return f"PASS {rel}: {len(code_cells)} code cells, {figures} figures, {asserts} assert cells ({elapsed:.2f}s)"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--pattern", default="[0-9][0-9]_*.ipynb")
    parser.add_argument("--jobs", type=int, default=1, help="Parallel worker processes for --execute")
    args = parser.parse_args()

    os.environ["MPLBACKEND"] = "Agg"
    notebooks = discover_notebooks(args.pattern)
    if not notebooks:
        raise SystemExit(f"No notebooks matched pattern {args.pattern!r}")

    if args.jobs > 1 and args.execute:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = [pool.submit(check_one, p, True) for p in notebooks]
            for fut in futures:
                print(fut.result(), flush=True)
    else:
        for path in notebooks:
            print(check_one(path, args.execute), flush=True)

    print(f"Passed {len(notebooks)} notebooks.")


if __name__ == "__main__":
    main()
