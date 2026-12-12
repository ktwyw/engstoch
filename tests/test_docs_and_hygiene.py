"""Repository-wide metadata, affiliation, documentation, and gallery hygiene tests."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PROMO_RE = re.compile(
    r"\b(famous|infamous|astonishing|disastrous|explodes|exploding|amazing|awesome|magical|stunning)\b",
    flags=re.IGNORECASE,
)


def test_affiliation_and_author_metadata():
    for rel in ("README.md", "CITATION.cff", "myst.yml", "docs/intro.md"):
        txt = (ROOT / rel).read_text(encoding="utf-8")
        has_author = "Yanwei Wang" in txt or ("family-names: Wang" in txt and "given-names: Yanwei" in txt)
        assert has_author, f"Missing author name in {rel}"
        assert "School of Engineering, Nazarbayev University" in txt, f"Missing School of Engineering in {rel}"
        assert "School of Engineering and Digital Sciences" not in txt, f"Outdated school name in {rel}"
        assert "0000-0002-8488-9833" in txt, f"Missing ORCID in {rel}"
    pyproj = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "1.0.0"' in pyproj
    assert 'email = "wangyanwei@gmail.com"' in pyproj
    assert 'dependencies = ["numpy>=1.24"]' in pyproj


def test_validation_report_and_gallery_assets():
    val = (ROOT / "docs" / "VALIDATION.md").read_text(encoding="utf-8")
    assert "**328 / 328 checks pass.**" in val
    assert "| FAIL |" not in val
    for img in (
        "hero.gif",
        "checks_overview.png",
        "randu.png",
        "qmc.png",
        "sir.png",
        "sde_order.png",
        "ising.png",
        "call_centre.png",
    ):
        p = ROOT / "docs" / "images" / img
        assert p.is_file() and p.stat().st_size > 2000, f"Missing or empty gallery image: {img}"


def test_docs_and_source_editorial_tone():
    targets = [
        ROOT / "README.md",
        ROOT / "docs" / "intro.md",
        ROOT / "docs" / "notation.md",
        ROOT / "docs" / "THEORY.md",
        ROOT / "docs" / "references.md",
        *sorted((ROOT / "src" / "engstoch").glob("*.py")),
    ]
    for path in targets:
        txt = path.read_text(encoding="utf-8")
        m = PROMO_RE.search(txt)
        assert m is None, f"Promotional word {m.group(0)!r} found in {path.relative_to(ROOT)}"
    # Ensure README contains no links to private draft eng* repositories
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for priv in (
        "englincontrol",
        "engnumeric",
        "engmolines",
        "engmath",
        "engstat",
        "fluidmech",
        "engrheo",
        "engthermo",
        "engcolloid",
        "engdiscrete",
        "engreact",
        "engsep",
        "engbalance",
    ):
        assert priv not in readme, f"Private repository link {priv} still present in README.md"
