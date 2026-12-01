import subprocess
import sys
import zipfile
from importlib.metadata import entry_points
from pathlib import Path

import gpubox
from gpubox.ship import uvbin


def test_version_constant():
    assert gpubox.__version__ == "0.1.0"


def test_console_script_is_registered():
    eps = {ep.name: ep.value for ep in entry_points(group="console_scripts")}
    assert eps["gpubox"] == "gpubox.cli:main"


def test_module_entry_prints_version():
    out = subprocess.run([sys.executable, "-m", "gpubox", "--version"], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "gpubox 0.1.0"


def test_the_built_wheel_carries_the_engine_freezes(tmp_path):
    """Vendoring reads engines/freeze/*.txt from the installed package: a wheel without them breaks every plan."""
    out = subprocess.run(
        [str(uvbin.binary()), "build", "--wheel", "--out-dir", str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=Path(__file__).resolve().parents[2],
    )
    assert out.returncode == 0, out.stderr[-500:]
    (wheel,) = tmp_path.glob("gpubox_cli-*.whl")  # the distribution is gpubox-cli; the package inside it is gpubox
    names = set(zipfile.ZipFile(wheel).namelist())
    assert {
        "gpubox/engines/freeze/ray-cpu.txt",
        "gpubox/engines/freeze/ray-cuda.txt",
        "gpubox/engines.lock.json",
        "gpubox/cfn/bootstrap.yaml",
        # the cluster synth's CDK app (targets/cluster/synth.py): its sources and lockfile, never its packages or tests
        "gpubox/infra/bin/synth-cluster.ts",
        "gpubox/infra/lib/cluster.ts",
        "gpubox/infra/package.json",
        "gpubox/infra/package-lock.json",
    } <= names
    assert not [
        n
        for n in names
        if n.startswith(("infra/", "gpubox/infra/test", "gpubox/infra/cdk.out"))
        or "node_modules" in n
        or n == "gpubox/cfn/cluster.yaml"
    ]
    app = Path(__file__).resolve().parents[2] / "src" / "gpubox" / "ui" / "static" / "app"  # the dashboard bundle
    bundle = ["index.html", *(f"assets/{f.name}" for f in (app / "assets").iterdir())]
    assert {f"gpubox/ui/static/app/{b}" for b in bundle} <= names


def test_the_sdist_leaves_out_the_frontends_node_modules():
    """hatchling's sdist takes every file the root .gitignore doesn't ignore, and reads no other .gitignore: a rule in
    frontend/.gitignore shipped node_modules (117 MB of the dev tree, native binaries included; final review, finding
    1). The rule is checked, not a build: an sdist build takes about a minute, and in a checkout under .worktrees/
    hatchling drops every rule (the root's own path matches .worktrees/), so it can't show this there."""
    repo = Path(__file__).resolve().parents[2]
    assert "frontend/node_modules/" in (repo / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert not (repo / "frontend" / ".gitignore").exists()


def test_the_sdist_takes_only_the_listed_paths_whatever_the_gitignore_says():
    """In a git worktree hatchling applies no .gitignore rule, and local tools leave untracked folders .gitignore doesn't
    name (graphify-out shipped 723 cache files): the sdist is an allowlist of top-level paths, with node_modules and any
    .env left out inside them."""
    import tomllib

    repo = Path(__file__).resolve().parents[2]
    sdist = tomllib.loads((repo / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["hatch"]["build"]["targets"][
        "sdist"
    ]
    assert {"src", "frontend", "skills", "infra", "README.md"} <= set(sdist["only-include"])
    assert not {"docs", "tests"} & set(sdist["only-include"])  # 22 MB no install reads
    assert not {".env", ".venv", ".integration", ".scratch", ".worktrees", "graphify-out"} & set(sdist["only-include"])
    assert {"frontend/node_modules", "**/.env", "**/.env.*"} <= set(sdist["exclude"])
