"""The dashboard app and its committed bundle (src/gpubox/ui/static/app) hold what the CSP needs (spec 6): no inline script,
the nonce placeholder on every script and link, nothing remote in the page or its CSS, and only the asset types gpubox ui
serves. That the bundle is frontend/'s build is make test-frontend's check (it builds again and compares); that the
app's sources hold no markup or code sink and no URL is frontend/eslint.config.mjs's (make lint)."""

import re
from pathlib import Path

from gpubox.ui.context import ASSET_TYPES

REPO = Path(__file__).resolve().parents[2]
APP = REPO / "src/gpubox/ui/static/app"


def test_the_page_runs_only_its_nonced_bundle_and_nothing_is_remote():
    page = (APP / "index.html").read_text(encoding="utf-8")
    scripts = re.findall(r"<script\b([^>]*)>(.*?)</script>", page, re.DOTALL)
    assert scripts and all(" src=" in attrs and not body.strip() for attrs, body in scripts), scripts  # none inline
    tags = re.findall(r"<(?:script|link)\b[^>]*>", page)
    assert all('nonce="{{nonce}}"' in tag for tag in tags), tags
    assert any('rel="stylesheet"' in tag for tag in tags)
    assets = sorted((APP / "assets").iterdir())
    assert {p.suffix for p in assets} == set(ASSET_TYPES), [p.name for p in assets]
    for text in [page, *(p.read_text(encoding="utf-8") for p in assets if p.suffix == ".css")]:
        assert "http" not in text and "url(" not in text
    licenses = (APP / "licenses.md").read_text(encoding="utf-8")
    assert "## react - " in licenses and "## react-dom - " in licenses and "## tailwindcss - " in licenses
