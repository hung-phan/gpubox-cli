"""The cluster tiers' CLI steps, as the confined runner on a gpubox-made test cluster: deploy (needs-approval, then
`gpubox approve` on a pty, then `gpubox events --follow`), down, what a deployment left, the namespace's objects, the
loopback forward's listeners, and the full plan document. Moved here from the retired shared-cluster tier
(tests/integration/eks, human 2026-11-03: EKS tests run only on a gpubox-made private cluster in the test account)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

from gpubox import state
from gpubox.events import parse_ts, read_events
from tests.harness import kube_harness as kh
from tests.integration.k3d.test_k3d_deploy import get

KINDS = ("configmap", "rayservice", "pod", "service", "serviceaccount")  # what the runner lists in the namespace
APPLY_S = 3600  # the approved apply's own deadlines are shorter
DONE = {"Succeeded", "Failed"}
DRIVER_MIN = 580  # CUDA 13.0's, which the Ray LLM DLC runs (Fact D2)
MODEL = "Qwen/Qwen3-0.6B"  # tests/fixtures/models.json's t2 chat model
HARDENED = {"allowPrivilegeEscalation": False, "capabilities": {"drop": ["ALL"]}}
CUDA_PREDICT = """    import torch

    return {"cuda": torch.cuda.is_available(),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}"""


def _lines(r: subprocess.CompletedProcess) -> list[dict]:
    return [json.loads(x) for x in r.stdout.decode().splitlines() if x.strip()]


def _versions(cluster) -> dict[str, str]:
    """Every object of KINDS in the namespace, by kind/name, with its resourceVersion."""
    return {
        f"{k}/{i['metadata']['name']}": i["metadata"]["resourceVersion"]
        for k in KINDS
        for i in get(cluster, k)["items"]
    }


def _fresh(app) -> None:
    """A new one-hour token for the runner before a long gpubox call."""
    kh.confined_kubeconfig(app.cluster, app.cluster.kubeconfig.parent)


def _deploy(app, d: Path, dep: str) -> list[dict]:
    """deploy as the agent runs it (no TTY: exit 3, needs-approval), the person's `gpubox approve` on a pty, then the
    agent's `gpubox events --since <ts> --follow`; returns the events from the needs-approval line on."""
    g = app.g
    agent = g.cli("deploy", "--dir", str(d), "--json")
    assert agent.returncode == 3, agent.stdout.decode()[-3000:] + agent.stderr.decode()[-3000:]
    na = _lines(agent)[-1]
    assert (na["phase"], na["status"]) == ("result", "needs-approval"), na
    _fresh(app)
    code, out = g.on_pty("approve", "-d", dep, "--command", "deploy", timeout=APPLY_S)
    assert code == 0, out[-3000:]
    _fresh(app)
    ev = g.cli("events", "--dir", str(d), "--since", na["ts"], "--follow", "--json", timeout=600)
    assert ev.returncode == 0, ev.stderr.decode()
    last = _lines(ev)[-1]
    assert (last["phase"], last["status"]) == ("ready", "succeeded"), last
    return read_events(state.events_path(dep), parse_ts(na["ts"]))


def _down(app, d: Path, dep: str) -> dict:
    _fresh(app)
    code, out = app.g.pty("down", "--dir", str(d), timeout=1800)
    assert code == 0 and f"{dep} is down" in out, out[-3000:]
    return json.loads(state.receipt_path(dep).read_text())


def _left(cluster, dep: str) -> list[str]:
    sel = f"--selector=gpubox/deployment={dep}"
    return [
        f"{k}/{i['metadata']['name']}"
        for k in ("configmap", "rayservice", "pod")
        for i in get(cluster, k, sel)["items"]
    ]


def _ppid(pid: str) -> int:
    try:
        return int(Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").rsplit(")", 1)[1].split()[1])
    except (OSError, IndexError, ValueError):  # gone
        return 0


def _forwards(parent: int) -> set[str]:
    """The local addresses that a child of `parent` (gpubox invoke's kubectl port-forward) listens on (ss -ltnp)."""
    out = subprocess.run(["ss", "-Hltnp"], capture_output=True, text=True, check=True).stdout  # noqa: S607
    return {
        line.split()[3] for line in out.splitlines() if any(_ppid(p) == parent for p in re.findall(r"pid=(\d+)", line))
    }


def _rayservice(doc: dict) -> dict:
    return next(r["request"] for r in doc["requests"] if r["kind"] == "rayservice")


FULL_PLAN = """import json, sys
from pathlib import Path
from gpubox import targets
from gpubox.config import APP_FILE, UserConfig, load_app
d = Path(sys.argv[1])
print(json.dumps(targets.make_plan("deploy", load_app(d / APP_FILE), UserConfig.load(), region=None, app_dir=d)))"""


def _plan(gpu, d: Path) -> dict:
    """The full plan document, its requests too (`gpubox plan --json` prints the public view without them), made as the
    CLI makes it, in the CLI's own environment (k3d's full_plan, in a child)."""
    p = subprocess.run(
        [sys.executable, "-c", FULL_PLAN, str(d)], env=gpu.g.env, capture_output=True, timeout=600, check=False
    )
    assert p.returncode == 0, p.stdout.decode()[-3000:] + p.stderr.decode()[-3000:]
    return json.loads(p.stdout.decode().strip().splitlines()[-1])
