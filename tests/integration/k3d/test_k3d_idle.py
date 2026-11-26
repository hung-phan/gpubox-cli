"""EKS idle on the real KubeRay operator (M4b plan Task 2, Step 6): the blank echo app deploys with its worker under
KubeRay's in-tree autoscaler, scales to zero after Serve's 900 s and the autoscaler's 60 s, refuses an invoke at zero
without opening anything, and comes back in place on an approved `gpubox idle off`. `gpubox idle` runs through the
CLI and files its plan (exit 3); the person's approval is consent.PendingPlan.approve, then EksTarget.apply as gpubox approve runs
it. The autoscaler's kube token is in its own container only (ruling 28). The measured seconds go into
docs/spikes/m4/k3d-m4b.json under `idle`."""

from __future__ import annotations

import json
import time

import pytest
import yaml

from gpubox import consent, state, targets
from gpubox.events import Emitter, parse_ts, read_events
from gpubox.ledger import Ledger
from gpubox.targets.eks import rayservice, render
from tests.harness import kube_harness as kh
from tests.integration.k3d.conftest import run
from tests.integration.k3d.test_k3d_deploy import NS, deploy, full_plan, get, kuberays_own
from tests.integration.k3d.test_k3d_down import down, nothing_left
from tests.integration.k3d.test_k3d_invoke import listeners
from tests.integration.k3d.test_spike_m4b import EVIDENCE

pytestmark = pytest.mark.network

TO_ZERO_S = render.IDLE_DELAY_S + render.AUTOSCALER_IDLE_S + 120  # the plan's bound: Serve's, the autoscaler's, slack
BACK_S = 300
RBAC = ("serviceaccount", "role", "rolebinding")


def status(home, d) -> dict:
    r = run(home, "status", "--dir", str(d), "--json")
    assert r.exit_code == 0, r.stdout + r.stderr
    return json.loads(r.stdout)


def until(read, done, deadline_s: float, every_s: float = 10):
    """read() until done(it), within deadline_s: (it, seconds taken); fails past the deadline with the last one."""
    start = time.monotonic()
    while not done(got := read()):
        assert time.monotonic() - start < deadline_s, got
        time.sleep(every_s)
    return got, round(time.monotonic() - start, 1)


def filed(home, d, dep: str, verb: str) -> dict:
    """`gpubox idle <verb>` as the agent runs it: exit 3 and a pending plan, which this returns."""
    r = run(home, "idle", verb, "--dir", str(d), "--json")
    assert r.exit_code == 3, r.stdout + r.stderr
    recs = [p for p in consent.list_pending() if p["deployment"] == dep and p["plan"]["idle"] == verb]
    return recs[-1]["plan"]


def approved(doc: dict) -> dict:
    """The person approves the filed plan; its apply runs as gpubox approve runs it."""
    dep = doc["deployment"]
    em = Emitter(dep, path=state.events_path(dep), json_out=False, echo=False)
    return targets.get("eks").apply(doc, consent.PendingPlan(dep, doc["plan_hash"]).approve(via="fixture"), em)


def raycluster(cluster) -> dict:
    (rc,) = get(cluster, "raycluster")["items"]
    return rc


def workers(cluster, dep: str) -> list[dict]:
    pods = get(cluster, "pod", f"--selector=gpubox/deployment={dep},ray.io/node-type=worker")["items"]
    return [p for p in pods if p["status"].get("phase") == "Running" and not p["metadata"].get("deletionTimestamp")]


def scaling_of(doc: dict) -> dict:
    (rs,) = [r for r in doc["requests"] if r["kind"] == "rayservice"]
    apps = yaml.safe_load(rs["request"]["spec"]["serveConfigV2"])["applications"]
    (d,) = apps[0]["deployments"]
    return d["autoscaling_config"]


def smoke_done(dep: str) -> float:
    (e,) = [e for e in read_events(state.events_path(dep)) if e["phase"] == "smoke" and e["status"] == "succeeded"]
    return parse_ts(e["ts"]).timestamp()


def landed(dep: str, idle: dict, deployed: dict) -> None:
    """plan.json after an idle apply: the idle plan, whose RayService request is the idle one and whose bundle record
    is the deploy's; the ledger's last plan record holds its idle."""
    on_disk = state.last_plan(dep) or {}
    assert (on_disk.get("command"), on_disk.get("plan_hash")) == ("idle", idle["plan_hash"])
    for kind in ("rayservice", "bundle"):
        want = idle if kind == "rayservice" else deployed
        assert [r["request"] for r in on_disk["requests"] if r["kind"] == kind] == [
            r["request"] for r in want["requests"] if r["kind"] == kind
        ]
    plans = Ledger(state.ledger_path(dep)).replay().plans
    assert (plans[-1]["command"], plans[-1]["idle"]) == ("idle", idle["idle"])


def record(answer: dict) -> None:
    doc = json.loads(EVIDENCE.read_text(encoding="utf-8")) if EVIDENCE.is_file() else {}
    doc["idle"] = {"kuberay": kh.KUBERAY_VERSION, **answer}
    EVIDENCE.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def rbac(cluster) -> dict[str, set[str]]:
    return {k: {i["metadata"]["name"] for i in get(cluster, k)["items"]} for k in RBAC}


def indexed(dep: str) -> str | None:
    return (state.get_deployment(dep) or {}).get("state")


def test_idle_cycle(echo, approve_plan):
    cluster, home, d, dep = echo
    assert rbac(cluster) == {"serviceaccount": {"default"}, "role": set(), "rolebinding": set()}
    # 1. the deploy serves, and status and the index say so
    deployed = full_plan(d)
    deploy(deployed, approve_plan)
    serving, _ = until(lambda: status(home, d), lambda s: s.get("workers") == {"ready": 1, "desired": 1}, 60, 2)
    assert (serving["state"], indexed(dep)) == ("serving", "serving")
    rc = raycluster(cluster)
    name = rc["metadata"]["name"]
    # 2. the only RBAC objects besides the namespace's default ServiceAccount are KubeRay's own, for the autoscaler
    assert rbac(cluster) == {"serviceaccount": {"default", name}, "role": {name}, "rolebinding": {name}}
    assert {k: kuberays_own(cluster, k) for k in RBAC} == {k: {name} for k in RBAC}
    # 3. scaled to zero within Serve's delay, the autoscaler's idle timeout and slack of the smoke, written down
    since = time.time() - smoke_done(dep)
    zero, took = until(lambda: status(home, d), lambda s: s["state"] == "scaled-to-zero", TO_ZERO_S - since, 15)
    to_zero_s = round(since + took, 1)
    assert (zero["workers"]["desired"], indexed(dep)) == (0, "scaled-to-zero")
    states = [e["detail"]["state"] for e in read_events(state.events_path(dep)) if e["phase"] == "state"]
    assert states[-1] == "scaled-to-zero", states
    _, gone_s = until(lambda: workers(cluster, dep), lambda w: w == [], 300)
    # 4. an invoke at zero sends nothing and opens nothing
    before = listeners()
    r = run(home, "invoke", "--data", "{}", "--dir", str(d), "--json")
    err = json.loads(r.stdout)["error"]
    assert r.exit_code != 0 and (err["class"], err["code"]) == ("invoke", "zero-copies"), r.stdout
    assert "gpubox idle off" in err["fix"] and listeners() <= before
    # 5. idle off: one worker again, with no call made, on the same RayCluster (in place)
    off = filed(home, d, dep, "off")
    assert scaling_of(off)["min_replicas"] == 1
    (rs,) = [r for r in off["requests"] if r["kind"] == "rayservice"]
    assert rs["live"] == rayservice.identity(get(cluster, "rayservice", f"gpubox-{dep}"))
    approved(off)
    _, back_s = until(lambda: workers(cluster, dep), lambda w: len(w) == 1, BACK_S, 5)
    again = raycluster(cluster)
    assert (again["metadata"]["name"], again["metadata"]["uid"]) == (name, rc["metadata"]["uid"])
    landed(dep, off, deployed)
    # 6. idle on, then down: nothing is left, and the namespace delete finds nothing to wait for
    on = filed(home, d, dep, "on")
    assert scaling_of(on)["min_replicas"] == 0
    approved(on)
    landed(dep, on, deployed)
    assert down(dep, approve_plan)["receipt"]["leftovers"] == []
    nothing_left(cluster, dep)
    record(
        {
            "smoke_to_scaled_to_zero_s": to_zero_s,
            "scaled_to_zero_to_no_worker_pod_s": gone_s,
            "idle_off_to_worker_running_s": back_s,
            "bound_s": TO_ZERO_S,
        }
    )
    print("IDLE", json.dumps({"to_zero_s": to_zero_s, "gone_s": gone_s, "back_s": back_s}))


def test_the_autoscaler_token_is_only_in_the_autoscaler(echo, approve_plan):
    """Ruling 28: the head runs with automountServiceAccountToken false; the projected token is mounted into the
    autoscaler container only, so Ray jobs in ray-head hold no kube token."""
    cluster, _home, d, dep = echo
    deploy(full_plan(d), approve_plan)
    (head,) = get(cluster, "pod", f"--selector=gpubox/deployment={dep},ray.io/node-type=head")["items"]
    name = head["metadata"]["name"]
    exits = {
        c: kh.kubectl(
            cluster,
            "exec",
            f"pod/{name}",
            f"--container={c}",
            "--",
            "test",
            "-e",
            f"{render.SA_PATH}/token",
            namespace=NS,
            check=False,
        ).returncode
        for c in ("ray-head", "autoscaler")
    }
    assert exits == {"ray-head": 1, "autoscaler": 0}, exits
    assert (
        Ledger(state.ledger_path(dep)).replay().settings[rayservice.GENERATION]["uid"]
        == get(cluster, "rayservice", f"gpubox-{dep}")["metadata"]["uid"]
    )
