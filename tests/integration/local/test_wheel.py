"""The wheel a person installs holds every file gpubox reads at runtime.

`uv tool install <path-to-clone>` is the first step in README.md and in the skill, and every other test runs from the
source tree, where `resources.files("gpubox")` finds `src/gpubox` whatever the packaging says. So a data file dropped
from the wheel breaks every install while the whole suite stays green. This builds the real wheel (offline, hatchling
from the lockfile) and reads its member list.

The install itself (`uv tool install`, then `gpubox --version`, `init` and `plan`) is `scripts/install_check.sh`: it
takes a minute and reaches the Hub, so it is a release step, not a gate.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

from tests.conftest import REAL_HOME

REPO = Path(__file__).resolve().parents[3]
# The offline fixtures point HOME at a temp dir, where uv finds no cache and an --offline build can't resolve
# hatchling. uv's cache is the person's, under the real HOME (or UV_CACHE_DIR, which make setup may set).
CACHE = os.environ.get("UV_CACHE_DIR") or str(REAL_HOME / ".cache" / "uv")

# Each one is read through resources.files() or Path(_PKG) at runtime: a wheel without it fails at the first command
# that needs it, not at import. The comment names what breaks.
NEEDED = (
    "gpubox/instances.json",  # every plan: the instance catalog and its rates
    "gpubox/engines.lock.json",  # the engine images
    "gpubox/cfn/bootstrap.yaml",  # bootstrap print's template, for a new stack
    "gpubox/infra/package.json",  # cluster create's CDK app (synth.py's INFRA)
    "gpubox/infra/package-lock.json",
)

# Directories, by the prefix every member of them shares. A wheel keeps no empty directory, so one member is proof.
NEEDED_TREES = (
    "gpubox/ui/static/",  # gpubox ui's page
    "gpubox/infra/lib/",  # the cluster stack's TypeScript
    "gpubox/infra/bin/",
    "gpubox/templates/",  # init's skeletons
    "gpubox/serve_runtime/",  # what ship packs into a deployment
    "gpubox/contracts/examples/",  # the smoke bodies
    "gpubox/engines/freeze/",  # the pinned engine requirements
)


@pytest.fixture(scope="module")
def members(tmp_path_factory) -> frozenset[str]:
    out = tmp_path_factory.mktemp("wheel")
    uv = shutil.which("uv") or "uv"
    build = subprocess.run(
        [uv, "build", "--wheel", "--offline", "--out-dir", str(out)],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env={**os.environ, "UV_CACHE_DIR": CACHE},
    )
    if build.returncode != 0:
        pytest.skip(f"uv build --offline can't run here: {build.stderr.strip()[-200:]}")
    (wheel,) = out.glob("gpubox_cli-*.whl")  # the distribution is gpubox-cli; the package inside it is gpubox
    with zipfile.ZipFile(wheel) as z:
        return frozenset(z.namelist())


def test_the_wheel_holds_every_file_a_command_reads(members):
    assert [f for f in NEEDED if f not in members] == []


def test_the_wheel_holds_every_directory_a_command_walks(members):
    empty = [d for d in NEEDED_TREES if not any(m.startswith(d) and not m.endswith("/") for m in members)]
    assert empty == []


def test_the_wheel_installs_one_gpubox_command(members):
    """The entry point, and the package's own name: `uv tool install` puts `gpubox` on PATH from this."""
    assert any(m.endswith(".dist-info/entry_points.txt") for m in members)
    assert "gpubox/__init__.py" in members and "gpubox/cli/__init__.py" in members


def test_the_wheel_leaves_out_what_a_user_never_runs(members):
    """Tests, the frontend sources and infra's installed packages are not a user's business, and node_modules would
    weigh more than everything else together."""
    unwanted = [m for m in members if m.startswith(("tests/", "frontend/")) or "node_modules/" in m]
    assert unwanted == []
