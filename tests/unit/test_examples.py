"""The `examples/` folder as a user gets it: every gpubox.toml still loads, and every refusal a README quotes is one
the product can still raise.

Nothing checked this folder before (2026-11-22). It is 30 configs a person copies and 23 READMEs that quote gpubox's
own output, and both rot silently: a config key that changes name leaves an example that cannot be planned, and a
refusal that is renamed leaves a README promising a message nobody will ever see. Both checks are pure and offline.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from gpubox.config import APP_FILE, load_app

REPO = Path(__file__).resolve().parents[2]
EXAMPLES = REPO / "examples"
SRC = REPO / "src" / "gpubox"
# `preflight/<code>` and the like, as an error document and gpubox's own stderr print them
QUOTED = re.compile(r"\b(?:preflight|invoke|model-load|internal|consent)/([a-z0-9-]+)\b")


def configs() -> list[Path]:
    return sorted(EXAMPLES.rglob(APP_FILE))


def readmes() -> list[Path]:
    return sorted(EXAMPLES.rglob("README.md"))


def test_the_examples_folder_is_what_the_readme_index_says_it_is():
    """A guard on the guards: if the folder empties or moves, the two tests below would pass by testing nothing."""
    assert len(configs()) >= 25, [str(p.relative_to(REPO)) for p in configs()]
    assert len(readmes()) >= 20, [str(p.relative_to(REPO)) for p in readmes()]


@pytest.mark.parametrize("path", configs(), ids=lambda p: str(p.parent.relative_to(EXAMPLES)))
def test_every_example_config_still_loads(path: Path):
    """`gpubox plan --dir <the example>` starts by loading this file, so an example that no longer parses is an
    example nobody can run. load_app raises GpuboxError with the key and the fix when it can't."""
    cfg = load_app(path)
    assert cfg.deployment and cfg.target, path.relative_to(REPO)


def test_every_refusal_an_example_quotes_is_one_the_product_can_raise():
    """A README that quotes `preflight/<code>` is promising the reader that message. The codes live as literals in
    src/, so a renamed or deleted one leaves the example promising something that never happens."""
    text = "\n".join(p.read_text(encoding="utf-8") for p in readmes())
    quoted = sorted(set(QUOTED.findall(text)))
    assert quoted, "no example quotes a refusal: this test would then check nothing"
    src = "\n".join(p.read_text(encoding="utf-8") for p in SRC.rglob("*.py"))
    assert [code for code in quoted if f'"{code}"' not in src] == []
