"""The cluster stack's template, synthesized at `gpubox cluster create` in the person's own account and region (human
2026-10-28: "can we make synth work in our favor. we have access to the account anyway"): infra/'s CDK app run with
Node.js, the zones the plan picked passed as CDK's own availability-zones context, so ec2.Vpc's defaults work as in
an environment-bound app. No CDK CLI, bootstrap, assets or lookups; gpubox deploys the result with plain
CloudFormation. Everything the synth writes stays under ~/.gpubox/cache/infra, never the working directory."""

from __future__ import annotations

import functools
import hashlib
import json
import re
import shutil
import subprocess  # noqa: S404  node and npm, argv only, never a shell
import tempfile
from pathlib import Path

from gpubox import state
from gpubox.errors import GpuboxError

_PKG = Path(__file__).resolve().parents[2]
# the wheel ships infra/ in the package (pyproject's force-include); a source checkout has it at the repo root
INFRA = _PKG / "infra" if (_PKG / "infra").is_dir() else _PKG.parents[1] / "infra"
VPC_CONTEXT = "gpubox:vpc"  # infra/lib/cluster.ts's: --vpc's {id, subnets}
RETENTION_CONTEXT = "gpubox:log-retention-days"  # infra/lib/cluster.ts's: --log-retention-days (absent: 30)
NODE_LINK = "https://nodejs.org/en/download"
RUN_S = 600  # npm ci fetches aws-cdk-lib (about 300 MB unpacked) once


def _run(cmd: list[str], cwd: Path, what: str) -> None:
    try:
        out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=RUN_S, check=False)  # noqa: S603
    except subprocess.TimeoutExpired as e:
        raise GpuboxError(
            "preflight", "synth-failed", f"{what} took over {RUN_S}s", "run gpubox cluster create again"
        ) from e
    if out.returncode:
        text = (out.stderr or out.stdout).strip()
        # Node's stack lines carry long file paths (a long TMPDIR or home): keep its Error line when the tail drops it
        error, tail = next((ln for ln in text.splitlines() if ln.startswith("Error")), ""), text[-800:]
        shown = tail if error in tail else error + "\n..." + tail
        raise GpuboxError(
            "preflight",
            "synth-failed",
            f"{what} failed: {shown}",
            "run gpubox cluster create again; if it fails the same way, report it",
        )


def check_node() -> None:
    """Node.js at infra/package.json's engines floor, and npm, on PATH; else a preflight tool-missing."""
    floor = tuple(
        int(x) for x in re.findall(r"\d+", json.loads((INFRA / "package.json").read_text())["engines"]["node"])
    )
    node = shutil.which("node")
    got = ""
    if node:
        v = subprocess.run([node, "--version"], capture_output=True, text=True, timeout=30, check=False)  # noqa: S603
        got = v.stdout.strip()
    if not shutil.which("npm") or tuple(int(x) for x in re.findall(r"\d+", got)[: len(floor)]) < floor:
        need = ".".join(map(str, floor))
        raise GpuboxError(
            "preflight",
            "tool-missing",
            f"gpubox cluster create synthesizes the cluster's stack with "
            f"Node.js {need} or later and npm on PATH; found {got or 'no node'}",
            f"install Node.js {need} or later (npm comes with it): {NODE_LINK}",
        )


def node_modules(infra: Path = INFRA) -> Path:
    """infra/'s runtime packages: a source checkout's own (make setup), else installed once into the cache, keyed by
    package-lock.json's hash, with npm ci (no dev packages, no install scripts)."""
    if (infra / "node_modules").is_dir():
        return infra / "node_modules"
    home = state.infra_cache_dir() / hashlib.sha256((infra / "package-lock.json").read_bytes()).hexdigest()[:16]
    if not (home / "node_modules").is_dir():
        work = Path(tempfile.mkdtemp(dir=home.parent))
        for f in ("package.json", "package-lock.json"):
            shutil.copy(infra / f, work)
        _run(
            ["npm", "ci", "--omit=dev", "--ignore-scripts", "--prefer-offline", "--no-audit", "--no-fund"],
            work,
            "installing the CDK packages",
        )
        try:
            work.rename(home)  # whole or not at all: a half install is never used
        except OSError:  # another gpubox installed it first
            shutil.rmtree(work, ignore_errors=True)
    return home / "node_modules"


def context(doc: dict, account: str) -> dict:
    """The synth's CDK context (pure): the plan's zones under CDK's own availability-zones key, --vpc's VPC, and
    --log-retention-days when not the default."""
    vpc = doc.get("vpc")
    return {
        f"availability-zones:account={account}:region={doc['region']}": doc["zones"],
        **({VPC_CONTEXT: {"id": vpc["id"], "subnets": vpc["subnets"]}} if vpc else {}),
        **({RETENTION_CONTEXT: doc["log_retention_days"]} if "log_retention_days" in doc else {}),
    }


def body(doc: dict, account: str) -> str:
    """CreateStack's TemplateBody for `doc` in `account`: the same text for the same doc and account, so the plan's
    hash holds when the approval renders it again."""
    if not doc.get("zones"):
        raise GpuboxError(
            "preflight",
            "bad-config",
            "this cluster's spec names no zones: an older gpubox planned it",
            "gpubox cluster delete, then gpubox cluster create again",
        )
    return _synth(account, doc["region"], json.dumps(context(doc, account), sort_keys=True))


@functools.cache  # the plan, its card and the approval's render in one process synthesize once
def _synth(account: str, region: str, ctx: str) -> str:
    check_node()
    modules = node_modules()
    with tempfile.TemporaryDirectory(dir=state.infra_cache_dir()) as tmp:
        work = Path(tmp)
        for d in ("bin", "lib"):
            shutil.copytree(INFRA / d, work / d)
        shutil.copy(INFRA / "package.json", work)  # "type": "module"
        (work / "node_modules").symlink_to(modules)
        arg = {"account": account, "region": region, "context": json.loads(ctx), "outdir": str(work / "cdk.out")}
        _run(["node", "bin/synth-cluster.ts", json.dumps(arg), "template.yaml"], work, "the cluster stack's synth")
        return (work / "template.yaml").read_text()
