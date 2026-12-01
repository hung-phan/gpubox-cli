"""The LLM path on the real KubeRay operator (M4b plan Task 8, ruling 35). k3d has no GPU, so the render is proven by a
server-side dry run on the real CRD (it creates nothing), and the ray-llm image's tools by one pod on its digest with
no GPU request, whose answers go to docs/spikes/m4/k3d-m4b.json under `ray_llm` (GPUBOX_SPIKE=1 only: it pulls the
7 GB image into the k3d node). The real GPU run is Task 10's."""

from __future__ import annotations

import dataclasses
import json
import time

import pytest

from gpubox import config
from gpubox.config import APP_FILE, AppConfig, EksConfig, TargetName, UserConfig
from gpubox.engines import images
from gpubox.targets.base import PlanContext
from gpubox.targets.eks import kube, render
from gpubox.targets.eks.plan import deploy as deploy_plan
from tests.harness import kube_harness as kh, testenv
from tests.harness.eks_llm import DEP, FETCH, G6, prepared
from tests.integration.k3d.conftest import run
from tests.integration.k3d.test_k3d_deploy import full_plan, labelled
from tests.integration.k3d.test_spike_m4b import record

pytestmark = pytest.mark.network

NS = kh.NAMESPACE
HARDENED = {"allowPrivilegeEscalation": False, "capabilities": {"drop": ["ALL"]}}
# KubeRay starts its containers under `bash -lc`, and Debian's /etc/profile resets PATH, so the tools are looked up
# the same way here
TOOLS = 'which python ray hf aws bash; python -c "import vllm, ray; print(vllm.__version__, ray.__version__)"'


def test_the_llm_render_passes_the_server_dry_run(k3d_ns, monkeypatch):
    cluster, _run = k3d_ns
    monkeypatch.setenv("KUBECONFIG", str(cluster.kubeconfig))
    k = kube.Kube(cluster.admin_context, NS)
    cfg = AppConfig(
        DEP,
        "app",
        "org/m",
        FETCH["revision"],
        "chat",
        TargetName.EKS,
        v=3,
        eks=EksConfig(k.context, NS, node_selector=dict(G6)),
    )
    ctx = PlanContext(command="deploy", app=cfg, user=UserConfig(), region=None, detection=None)
    m, _lines = deploy_plan.llm_render(ctx, prepared(), image=images.engine("ray-llm").uri, fetch=FETCH)
    render.lint(m, DEP, NS)
    k.apply(m, dry_run=True)  # server-side, strict field validation: an unknown or mistyped field fails here
    assert k.items("rayservice", f"gpubox/deployment={DEP}") == []
    assert k.items("configmap", f"gpubox/deployment={DEP}") == []


def test_an_llm_plans_through_make_plan_with_its_contract_and_requests(k3d_ns, gpubox_home, tmp_path, monkeypatch):
    """The real plan path (Review I1): `gpubox init --on eks` of a chat model, a g6.xlarge [eks] node_selector, then
    targets.make_plan, which reads the Hub and only reads the cluster (k3d needs no GPU for a plan)."""
    cluster, _run = k3d_ns
    monkeypatch.setenv("KUBECONFIG", str(cluster.kubeconfig))
    d = tmp_path / "llm"
    # a test fixture model
    r = run(
        gpubox_home,
        "--json",
        "--dir",
        str(d),
        "--context",
        cluster.admin_context,
        "-n",
        NS,
        "init",
        "--on",
        "eks",
        "Qwen/Qwen3-0.6B",
    )
    assert r.exit_code == 0, r.stdout
    cfg = config.load_app(d / APP_FILE)
    assert cfg.eks is not None
    eks = dataclasses.replace(cfg.eks, node_selector=dict(G6), ship="configmap")  # k3d: no EKS ARN, no S3 mode
    (d / APP_FILE).write_text(config.dump_app(dataclasses.replace(cfg, eks=eks)))
    doc = full_plan(d)
    dep = doc["deployment"]
    assert [(r["kind"], r["action"]) for r in doc["requests"]] == [("rayservice", "create"), ("weights", "none")]
    rs = doc["requests"][0]["request"]
    assert rs["spec"]["rayClusterConfig"]["headGroupSpec"]["template"]["spec"]["containers"][0]["image"] == (
        images.engine("ray-llm").uri
    )  # k3d's ARN-less context plans in the lock's region
    assert "/v1/chat/completions" in [r["path"] for r in doc["contract"]["routes"]]
    assert doc["contract"]["models"] == [dep]  # Ray Serve LLM serves the deployment ID alone
    assert "eks-gpu" in [w["code"] for w in doc["warnings"]] and doc.get("excluded", []) == []
    assert labelled(cluster) == []  # the plan only read


@pytest.mark.skipif(testenv.get("GPUBOX_SPIKE") != "1", reason="pulls the 7 GB ray-llm image: GPUBOX_SPIKE=1 only")
def test_ray_llm_image_tools(k3d_ns):
    cluster, run_id = k3d_ns
    image = images.engine("ray-llm").uri
    kh.k3d_pull(image)
    name = "gpubox-ray-llm-tools"
    pod = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {"name": name, "namespace": NS, "labels": {kh.RUN_LABEL: run_id}},
        "spec": {
            "automountServiceAccountToken": False,
            "restartPolicy": "Never",
            "containers": [
                {
                    "name": "tools",
                    "image": image,
                    "securityContext": HARDENED,
                    "command": ["bash", "-lc", f"{TOOLS}; echo COMPAT; ls /usr/local/cuda/compat"],
                    "resources": {"requests": {"cpu": "250m", "memory": "1Gi"}, "limits": {"memory": "2Gi"}},
                }
            ],
        },
    }
    kh.kubectl(cluster, "create", "--filename=-", namespace=NS, input=json.dumps(pod).encode())
    try:
        end, phase = time.monotonic() + 600, ""
        while phase not in {"Succeeded", "Failed"}:
            assert time.monotonic() < end, f"the tools pod didn't finish in 600 s (phase {phase or 'none'})"
            time.sleep(2)
            got = json.loads(kh.kubectl(cluster, "get", f"pod/{name}", "--output=json", namespace=NS).stdout)
            phase = (got.get("status") or {}).get("phase", "")
        out = kh.kubectl(cluster, "logs", name, namespace=NS).stdout.decode()
    finally:
        kh.kubectl(cluster, "delete", f"pod/{name}", "--wait=false", "--ignore-not-found=true", namespace=NS)
    lines = out.splitlines()
    tools, compat = (
        (lines[: lines.index("COMPAT")], lines[lines.index("COMPAT") + 1 :]) if "COMPAT" in lines else (lines, [])
    )
    found = {t: next((x for x in tools if x.endswith(f"/{t}")), None) for t in ("python", "ray", "hf", "aws", "bash")}
    versions = next((x for x in tools if x.count(".") >= 4 and " " in x and "/" not in x), "")
    record(
        "ray_llm",
        {
            "image": image.split("/", 1)[1],
            "phase": phase,
            "which": found,
            "versions": versions,
            "cuda_compat": compat,
            "hf_missing": found["hf"] is None,
        },
    )
    print("RAY-LLM-TOOLS", json.dumps({"phase": phase, "which": found, "versions": versions, "compat": compat}))
    assert phase == "Succeeded", out[-2000:]
    assert versions == "0.26.0 2.58.0", out[-2000:]
