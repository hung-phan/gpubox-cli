"""First-user trials 15 and 16's path for real, as the person who made the cluster (the frame's own HOME and admin
profile): on a fresh gpubox-made Auto Mode cluster, a small CPU embedding model in the default S3 mode, in `gpubox-test`,
a namespace the cluster doesn't have. The plan lists `create namespace` (doctor says the plan will), the approved
deploy makes it, labelled as gpubox's; down leaves it; the frame's `gpubox cluster delete` plan names the helm release,
the kubeconfig entry and the namespace, and the cluster's status after it is `deleted` with no context (trial 16, fixes 1,
3 and 5).
No admin step for S3 mode (trial 15 A1, human 2026-11-15: option 1): the plan lists the Pod Identity role, its policy
and association as creates, and the gated probe pod the apply makes and deletes (2026-11-16), the approved deploy makes them under the person's session, a plan after it lists them
unchanged, and down deletes all three (its receipt counts them; IAM and EKS have none left). Then the frame's `gpubox
cluster tunnel` is stopped, and every command opens its own tunnel (kube.reach): plan, the deploy approved on a pty,
status, invoke, down; none is left listening after each.
Runs only on purpose, alone, with the plain Auto Mode frame (no GPU switch):

    GPUBOX_TEST_HYPERPOD=1 GPUBOX_TEST_CLUSTER=auto GPUBOX_AWS_REGION=us-east-1 AWS_REGION=us-east-1 \
        uv run --group dev --group spike pytest -n 0 -m hyperpod tests/integration/hyperpod/test_first_deploy.py -s

Cost (an estimate: on-demand EC2): a small gpubox-cpu node for the head and the worker, about 15 min, under $0.50;
plus the frame's own cluster for the session. Then python -m tests.reaper.reap --verify."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

from gpubox.targets.cluster import tunnel
from tests.harness import kube_harness as kh
from tests.integration.aws.test_t2_local_weights import DIM, EMBED
from tests.integration.hyperpod.steps import _lines
from tests.integration.hyperpod.test_hp_cpu import NS, drop_association
from tests.integration.hyperpod.test_train_eks import outputs

pytestmark = [pytest.mark.network, pytest.mark.hyperpod]
ROLE_KINDS = ["iam-role", "iam-role-policy", "pod-identity-association"]


def _roles(doc: dict) -> list[tuple[str, str]]:
    return [(r["kind"], r["action"]) for r in doc["resources"] if r["kind"] in ROLE_KINDS]


def _namespaces(f) -> list[dict]:
    """The cluster's namespaces named `gpubox-test`, as the admin reads them through the frame's own tunnel (started
    for the read when the test has stopped it, and stopped again: each gpubox command is to open its own)."""
    held = f.tunnel is not None and f.tunnel.poll() is None
    if not held:
        f._tunnel()
    try:
        return [i for i in f._kubectl("get", "namespaces")["items"] if i["metadata"]["name"] == NS]
    finally:
        if not held:
            f._stop_tunnel()


def _ok(r) -> None:
    assert r.returncode == 0, r.stdout.decode()[-3000:] + r.stderr.decode()[-3000:]


def test_a_first_deploy_on_a_fresh_gpubox_cluster(auto_frame):
    f, found = auto_frame, {}
    g, port, ctx = f.g, f.out["Port"], f.out["EksArn"]
    app = SimpleNamespace(g=g, frame=f, run=f.run)
    d = g.tmp / "first"
    r = g.cli("init", EMBED, "--on", "eks", "--context", ctx, "-n", NS, "--dir", str(d), "--json", timeout=300)
    _ok(r)
    dep = _lines(r)[-1]["deployment"]
    tried, role = False, f"gpubox-eks-{dep}"
    f.s3_roles.append(role)  # the frame's drop takes it if a failure leaves it
    try:
        # trial 16: no namespace yet, on a cluster gpubox made: doctor says the plan lists its create, no refusal
        assert _namespaces(f) == [], "the fresh cluster has no namespace of the run's"
        doc = json.loads(g.cli("doctor", "--context", ctx, "-n", NS, "--json", timeout=600).stdout)
        checks = {c["name"]: c for c in doc["checks"]}
        assert checks["namespace"]["status"] == "ok" and "lists its create" in checks["namespace"]["detail"], checks
        assert checks["tunnel"]["status"] == "ok", checks
        f.facts["gpubox_made_namespaces"] = [NS]  # the frame's cluster delete plan must name it
        # B: nothing holds the tunnel open; each command opens its own and ends it
        f._stop_tunnel()
        assert not tunnel.up(port)
        t0 = time.monotonic()
        p = g.cli("plan", "--dir", str(d), "--json", timeout=900)
        _ok(p)
        doc = json.loads(p.stdout)
        assert doc["ship_mode"] == "s3" and not tunnel.up(port)
        assert _roles(doc) == [(k, "create") for k in ROLE_KINDS], _roles(doc)  # no admin step (A1, option 1)
        assert [(r["kind"], r["name"], r["action"]) for r in doc["resources"] if r["kind"] == "namespace"] == [
            ("namespace", NS, "create")
        ], doc["resources"]
        assert "namespace-create" in [w["code"] for w in doc["warnings"]]
        assert _namespaces(f) == [], "a plan wrote nothing"
        probe = f"gpubox-{dep}-identity-probe"
        assert ("pod", probe, "create") in [(r["kind"], r["name"], r["action"]) for r in doc["resources"]], doc
        note = next(w for w in doc["warnings"] if w["code"] == "pod-identity-role")
        assert probe in note["message"] and "never runs" in note["message"], note
        found["plan_s"] = round(time.monotonic() - t0)
        agent = g.cli("deploy", "--dir", str(d), "--json")
        assert agent.returncode == 3, agent.stdout.decode()[-3000:] + agent.stderr.decode()[-3000:]
        na = _lines(agent)[-1]
        tried, t0 = True, time.monotonic()
        code, out = g.on_pty("approve", "-d", dep, "--command", "deploy", timeout=3600)
        assert code == 0, out[-3000:]
        ev = g.cli("events", "--dir", str(d), "--since", na["ts"], "--follow", "--json", timeout=600)
        last = _lines(ev)[-1]
        assert (last["phase"], last["status"]) == ("ready", "succeeded"), last
        found["deploy_s"] = round(time.monotonic() - t0)
        assert not tunnel.up(port)
        (made,) = _namespaces(f)  # the approved deploy made it, labelled as gpubox's (and none of the harness's)
        assert made["metadata"]["labels"].get("app.kubernetes.io/managed-by") == "gpubox", made["metadata"]
        assert kh.OWNER_LABEL not in made["metadata"]["labels"]
        st = g.cli("status", "--dir", str(d), "--json", timeout=300)
        _ok(st)
        found["status"] = json.loads(st.stdout)["state"]
        assert found["status"] == "serving", st.stdout.decode()[-1000:]
        t0 = time.monotonic()
        data = json.dumps({"inputs": ["Ada Lovelace wrote the first program"]})
        inv = g.cli("invoke", "--data", data, "--dir", str(d), "--json", timeout=600)
        _ok(inv)
        body = json.loads(inv.stdout)["body"]
        assert len(body) == 1 and len(body[0]) == DIM, str(body)[:300]
        found["invoke_s"] = round(time.monotonic() - t0, 1)
        assert not tunnel.up(port)
        again = g.cli("plan", "--dir", str(d), "--json", timeout=900)  # what IAM holds now is the approved shape
        _ok(again)
        redo = json.loads(again.stdout)
        assert _roles(redo) == [(k, "none") for k in ROLE_KINDS], again.stdout.decode()[-2000:]
        assert "pod" not in [r["kind"] for r in redo["resources"]], redo  # nothing written: no probe
        assert "namespace" not in [r["kind"] for r in redo["resources"]], redo  # it is there now
        tags = {t["Key"]: t["Value"] for t in f.s.client("iam").list_role_tags(RoleName=role)["Tags"]}
        assert tags.get("gpubox:deployment") == dep, tags
    finally:
        t0 = time.monotonic()
        if tried:
            code, out = g.pty("down", "--dir", str(d), timeout=1800)
            found["down_s"] = round(time.monotonic() - t0)
            assert code == 0 and f"{dep} is down" in out, out[-3000:]
            rec = json.loads((g.home / ".gpubox" / "deployments" / dep / "receipt.json").read_text(encoding="utf-8"))
            gone = {x["kind"] for x in rec["deleted"]}
            found["receipt_roles"] = sorted(gone & set(ROLE_KINDS))
            assert set(ROLE_KINDS) <= gone, rec
            iam = f.s.client("iam")
            with pytest.raises(iam.exceptions.NoSuchEntityException):
                iam.get_role(RoleName=role)
            assert [
                a
                for a in f.s.client("eks").list_pod_identity_associations(clusterName=f.name, namespace=NS)[
                    "associations"
                ]
                if a["serviceAccount"] == f"gpubox-{dep}"
            ] == []
            assert len(_namespaces(f)) == 1, "down never deletes the namespace (others share it)"
        drop_association(app, dep)  # a failed run's, by the harness
        print(json.dumps({"first_deploy": found}))  # the run's timings, in the session log
        if f.tunnel is None or f.tunnel.poll() is not None:
            f._tunnel()  # the frame's own reads and teardown go through it again
    # as the admin, in the frame's own AWS environment (run 2: the test process has no test profile for kubectl)
    left = f._kubectl("get", "configmap,rayservice,pod", "-n", NS, f"--selector=gpubox/deployment={dep}")
    assert left["items"] == [] and outputs(app, f"bundles/eks/{dep}/") == []
    probes = f._kubectl("get", "pod", "-n", NS, f"--selector=gpubox/identity-probe={dep}")
    assert probes["items"] == [], probes  # the apply deleted its probe
