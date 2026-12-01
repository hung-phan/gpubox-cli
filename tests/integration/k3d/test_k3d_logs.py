"""`gpubox logs` and `gpubox doctor` on the real KubeRay operator (M4b Task 5, ruling 32): a replica's print reaches
`gpubox logs` and the UI's logs view through RAY_LOG_TO_STDERR without Ray's own records, which stay in `kubectl
logs` (one real `(raylet)` line is recorded in docs/spikes/m4/k3d-m4b.json under `logs`); a failed weights fetch shows
the init container's lines; and doctor checks the k3d context, its private-only quota and a right it lacks."""

from __future__ import annotations

import json
import secrets
import time

import pytest

from gpubox.targets.aws_session import scrub
from gpubox.targets.eks import logs, preflight
from gpubox.targets.eks.kube import Kube
from gpubox.ui.server import UiServer
from gpubox.views import log_line
from tests.harness import kube_harness as kh
from tests.harness.helpers import write_function
from tests.harness.ui_client import client
from tests.integration.k3d.conftest import run
from tests.integration.k3d.test_k3d_deploy import (
    NS,
    create,
    deploy,
    full_plan,
    get,
    ner,  # noqa: F401  the fixture, by its name
    refused,
)
from tests.integration.k3d.test_spike_m4b import EVIDENCE

pytestmark = pytest.mark.network


def record(answer: dict) -> None:
    doc = json.loads(EVIDENCE.read_text(encoding="utf-8")) if EVIDENCE.is_file() else {}
    doc["logs"] = {"kuberay": kh.KUBERAY_VERSION, **answer}
    EVIDENCE.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def logged(home, *args: str) -> list[dict]:
    r = run(home, "logs", *args, "--json")
    assert r.exit_code == 0, r.stdout + r.stderr
    return [json.loads(line) for line in r.stdout.splitlines() if line.strip()]


def test_logs_show_the_replicas_lines(echo, approve_plan):
    cluster, home, d, dep = echo
    marker = f"gpubox-logs-{secrets.token_hex(4)}"
    code = (d / "app" / "deployment.py").read_text()
    body = f'    print("{marker}", flush=True)\n    return {{"payload": call.doc}}'
    (d / "app" / "deployment.py").write_text(write_function(code, "predict", body))
    deploy(full_plan(d), approve_plan)
    deployed = time.time()  # every Ray process has started, and printed its stats once, by now
    inv = run(home, "invoke", "--data", '{"x": 1}', "--dir", str(d), "--json")
    assert inv.exit_code == 0, inv.stdout
    end, found = time.monotonic() + 30, []
    while time.monotonic() < end and not any(marker in e["message"] for e in found):
        found = logged(home, "--dir", str(d), "--since", "5m")
        time.sleep(2)
    printed = [e for e in found if e["message"] == marker and e["source"] == "worker"]  # the smoke's, then the invoke's
    assert printed, found[-20:]
    # --follow's loop on the same stream: polls every second for 8 s, and each marker line once across the overlaps
    stream, followed, end = (
        logs.entries(Kube(cluster.admin_context, NS), dep, int((time.time() - 300) * 1000), follow=True, poll_s=1),
        [],
        time.monotonic() + 8,
    )
    for e in stream:
        followed.append(e)
        if time.monotonic() > end:
            break
    stream.close()
    seen = [e["ts"] for e in followed if e["message"] == marker]
    assert {e["ts"] for e in printed} <= set(seen) and len(seen) == len(set(seen)), (seen, printed)
    assert not [e for e in found if "(raylet)" in e["message"] or "(dashboard)" in e["message"]]
    (worker,) = get(cluster, "pod", f"--selector=gpubox/deployment={dep},ray.io/node-type=worker")["items"]
    raw = kh.kubectl(cluster, "logs", "--container=ray-worker", f"pod/{worker['metadata']['name']}", namespace=NS)
    raylet = [line for line in raw.stdout.decode(errors="replace").splitlines() if "(raylet)" in line]
    assert raylet, "kubectl logs of the worker holds no (raylet) line"
    parsed = logs.parse(f"2026-10-23T10:00:00Z {raylet[0]}", "p", "ray-worker")  # the C++ header, on a real stream
    assert parsed is not None and parsed["component"] == "raylet", raylet[0]
    # Fix round 1, I1: five minutes on, the head printed no periodic stats dump (Event stats, Gcs Debug state) since
    # the deploy, and the UI's newest lines still hold the print
    time.sleep(max(0.0, deployed + 300 - time.time()))
    (head,) = get(cluster, "pod", f"--selector=gpubox/deployment={dep},ray.io/node-type=head")["items"]
    raw = (
        kh.kubectl(
            cluster,
            "logs",
            "--timestamps=true",
            "--container=ray-head",
            f"pod/{head['metadata']['name']}",
            namespace=NS,
        )
        .stdout.decode(errors="replace")
        .splitlines()
    )
    since = [x for x in raw if (e := logs.parse(x, "h", "ray-head")) and e["ms"] >= deployed * 1000]
    dumps = [x for x in since if "Event stats" in x or "Gcs Debug state" in x]
    assert since and not dumps, dumps[:5]
    kept = logged(home, "--dir", str(d), "--since", "5m")
    record({"raylet_line": raylet[0][:300], "kept_5m_after_deploy": len(kept), "head_lines_5m": len(since)})
    srv = UiServer(0).start_in_thread()
    try:
        page = client(srv).get(f"/api/d/{dep}/logs")
        # the page scrubs gpubox-* names (aws_session.scrub), the marker's too: the line is there as log_tail shows it
        shown = scrub(log_line({k: printed[-1][k] for k in ("ts", "source", "message")}))
        assert page.status_code == 200 and shown in page.json()["lines"], page.text[-2000:]
    finally:
        srv.stop()


def test_logs_of_a_failed_fetch_show_the_init_container(ner, gpubox_home, approve_plan):  # noqa: F811  the fixture
    """M4a's test_weights_fetch_failure_fails_fast setup: the worker's egress denied, so its fetch fails."""
    cluster, d, dep = ner
    deny = {
        "apiVersion": "networking.k8s.io/v1",
        "kind": "NetworkPolicy",
        "metadata": {"name": "deny-egress"},
        "spec": {"podSelector": {"matchLabels": {"ray.io/node-type": "worker"}}, "policyTypes": ["Egress"]},
    }
    create(cluster, deny)
    e = refused(full_plan(d), approve_plan)
    assert (e.cls, e.code) == ("ship", "weights-fetch-failed"), e.cause
    found = logged(gpubox_home, "-d", dep, "--since", "15m")
    weights = [x for x in found if x["source"] == "weights"]
    assert weights, [x["source"] for x in found]
    print("WEIGHTS-LINES", json.dumps([x["message"] for x in weights[-3:]]))


def doctor(home, context: str) -> tuple[int, dict]:
    r = run(home, "doctor", "--context", context, "-n", NS, "--json")
    return r.exit_code, {c["name"]: c for c in json.loads(r.stdout)["checks"]}


def test_doctor_on_k3d(k3d_ns, gpubox_home, monkeypatch):
    cluster, run_id = k3d_ns
    monkeypatch.setenv("KUBECONFIG", str(cluster.kubeconfig))
    code, by = doctor(gpubox_home, cluster.admin_context)
    assert code == 0, by
    # review M5: kubectl's own NotFound for a pod gone since the listing is no lines, not a failure
    gone = {
        "metadata": {"name": "gpubox-gone-0"},
        "status": {"containerStatuses": [{"name": "ray-worker", "state": {"running": {}}}]},
    }
    assert logs.fetch(Kube(cluster.admin_context, NS), [gone], 0, {}) == []
    assert [by[n]["status"] for n in ("kubectl", "context", "kuberay", "access")] == ["ok"] * 4, by
    assert by["kubernetes-version"]["status"] == "skip" and "isn't an EKS ARN" in by["kubernetes-version"]["detail"]
    assert (by["hyperpod"]["status"], by["autoscaling"]["status"]) == ("ok", "skip"), by  # no AWS call off an EKS ARN
    assert by["private-quota"]["status"] == "warn" and preflight.quota_yaml(NS) in by["private-quota"]["fix"]
    assert not {"credentials", "stack", "role"} & set(by)
    person = kh.confine(cluster, run_id, rules=kh.rules_of([r for r in preflight.RIGHTS if r != ("get", "pods/log")]))
    code, by = doctor(gpubox_home, cluster.admin_context)  # the harness's private-only quota is there now
    assert code == 0 and by["private-quota"]["status"] == "ok", by["private-quota"]
    monkeypatch.setenv("KUBECONFIG", str(person.confined))
    code, by = doctor(gpubox_home, kh.CONFINED_CONTEXT)
    assert code == 10 and by["access"]["status"] == "fail", by["access"]
    assert by["access"]["detail"] == f"your kube identity lacks get pods/log in {NS}"
