"""A CPU training run on EKS for real (spec 2026-11-06 B): the cheap rung of test_train_eks.py, one m5.2xlarge worker
on the session's gpubox-made Auto Mode cluster (the Ray CPU image, gloo, the vendored pyarrow). Runs only on purpose,
alone, with the plain Auto Mode frame (no GPU switch):

    GPUBOX_TEST_HYPERPOD=1 GPUBOX_TEST_CLUSTER=auto GPUBOX_AWS_REGION=us-east-1 AWS_REGION=us-east-1 \
        uv run --group dev --group spike pytest -n 0 -m hyperpod tests/integration/hyperpod/test_train_eks_cpu.py

(a) The echo train.py trains, the gate passes, model.json is under runs/<id>/<job>/output/model/, then a blank S3-mode
app deployed --from-run that run serves the run's file from GPUBOX_RUN (the CPU image's S3 copies: the xargs bug of
2026-11-07 would fail here). (b) A second run whose fit saves a file, then sleeps: the driver's periodic sync puts the
file in S3 while the run goes, `gpubox stop` deletes the RayJob, the file stays, and status says stopped and what it
kept. No admin step (human 2026-11-16, Option 1 for runs): the run's plan carries its own Pod Identity role, policy,
association and gated probe pod, the approved run makes them under the person's session, and the run's down deletes
them (its receipt counts them; IAM has no role left); the serving app's deploy makes and its down deletes its own.
Then both downs (the run's with --purge), drop_association for both (a failure's), nothing left.

Cost (an estimate: on-demand EC2, the cluster's own nodes): the m5.2xlarge worker at $0.384/h and a small gpubox-cpu
node for each head and the serving app's worker, about 40 min in all: under $2; plus the frame's own cluster (its
control plane, NAT gateways and Auto Mode fee) for the session. Then python -m tests.reaper.reap --verify."""

from __future__ import annotations

import dataclasses
import json
import time
from types import SimpleNamespace

import pytest

from gpubox import config, train_driver
from gpubox.config import APP_FILE
from gpubox.targets.eks.hardware import INSTANCE_LABEL
from tests.harness.helpers import echo_data, echo_train, write_function
from tests.integration.aws import t2
from tests.integration.hyperpod.conftest import record, why
from tests.integration.hyperpod.steps import APPLY_S, _deploy, _down, _left, _lines
from tests.integration.hyperpod.test_first_deploy import ROLE_KINDS
from tests.integration.hyperpod.test_hp_cpu import drop_association, init, namespace, refresh
from tests.integration.hyperpod.test_train_eks import CTX, NS, READ_RUN, SERVE_RUN, TRAIN_RULES, outputs, wait_run
from tests.integration.k3d.test_k3d_deploy import get

pytestmark = [pytest.mark.network, pytest.mark.hyperpod]

ON_M5 = {INSTANCE_LABEL: "m5.2xlarge"}  # a CPU type in the gpubox-cpu pool's families
MAX_RUNTIME_S = 2400
# (b)'s fit: a file saved first, then a sleep the stop cuts short
SAVE_THEN_SLEEP = (
    "    import time\n\n"
    '    (out / "partial.txt").write_text("saved before the stop")\n'
    '    print("step=0 loss=1.0 saved partial.txt", flush=True)\n'
    "    time.sleep(1800)\n"
    '    return {"tuned": True}'
)
SYNC_WAIT_S = 1500  # the node's launch, the image pull, then one sync (train_driver.SYNC_S)


@pytest.fixture(scope="module")
def app(auto_frame, tmp_path_factory):
    gen = namespace(auto_frame, tmp_path_factory.mktemp("train-eks-cpu"), 0, TRAIN_RULES)
    a = next(gen)
    try:
        yield a
    finally:
        record("train_eks_cpu", a.found)
        gen.close()


def submit(app, d) -> None:
    """`gpubox train run` as the agent runs it (exit 3, needs-approval), then the person's approve on a pty."""
    filed = app.g.cli("train", "run", "--dir", str(d), "--json", timeout=900)
    assert filed.returncode == 3, filed.stdout.decode()[-3000:] + filed.stderr.decode()[-3000:]
    refresh(app)
    rc, out = app.g.on_pty(
        "approve", "-d", config.load_app(d / APP_FILE).deployment, "--command", "train", timeout=APPLY_S
    )
    assert rc == 0 and "training job started" in " ".join(out.split()), out[-3000:]


def planned_roles(app, dep: str) -> list[tuple[str, str]]:
    """The applied plan's Pod Identity requests and its probe, as (kind, action)."""
    plan = json.loads((app.g.home / ".gpubox" / "deployments" / dep / "plan.json").read_text(encoding="utf-8"))
    return [(r["kind"], r["action"]) for r in plan["requests"] if r["kind"] in {*ROLE_KINDS, "pod"}]


def test_a_cpu_run_trains_serves_from_run_and_a_stop_keeps_what_was_synced(app):
    r = app.g.cli(
        "train",
        "init",
        "--on",
        "eks",
        "--context",
        CTX,
        "-n",
        NS,
        "--dir",
        str(app.g.tmp / "tune"),
        "--json",
        timeout=300,
    )
    assert r.returncode == 0, r.stdout.decode()[-3000:] + r.stderr.decode()[-3000:]
    run = SimpleNamespace(d=app.g.tmp / "tune", dep=_lines(r)[-1]["deployment"])
    cfg = config.load_app(run.d / APP_FILE)
    assert cfg.eks and cfg.train
    t2.rewrite_app(
        run.d,
        dataclasses.replace(
            cfg,
            eks=dataclasses.replace(cfg.eks, node_selector=ON_M5),
            train=dataclasses.replace(cfg.train, max_runtime_s=MAX_RUNTIME_S),
        ),
    )
    script = run.d / "train" / "train.py"
    skeleton = script.read_text(encoding="utf-8")
    script.write_text(echo_train(skeleton))
    echo_data(run.d / "data")
    serve = None
    app.frame.s3_roles.append(f"gpubox-eks-{run.dep}")  # the frame's drop takes it if a failure leaves it
    try:
        # (a) trained, the gate passed, the output in S3, then served from it on the CPU image; no admin step
        submit(app, run.d)
        assert planned_roles(app, run.dep) == [*((k, "create") for k in ROLE_KINDS), ("pod", "create")]
        assert get(app.cluster, "pod", f"--selector=gpubox/identity-probe={run.dep}")["items"] == []
        st = wait_run(app, run.dep)
        app.found["run"] = {k: st.get(k) for k in ("state", "job", "fix")}
        assert st["state"] == "trained" and st["gate"]["verdict"] == "passed", json.dumps(st)
        first = st["job"]["name"]
        assert {"model.json", "eval.json"} <= set(outputs(app, f"runs/{run.dep}/{first}/output/model/"))
        d, dep = init(app, "serve", "--blank", edit={"load": READ_RUN, "predict": SERVE_RUN}, top={"from_run": run.dep})
        serve = SimpleNamespace(d=d, dep=dep)
        app.frame.s3_roles.append(f"gpubox-eks-{dep}")
        plan = app.g.cli("plan", "--dir", str(d), "--json", timeout=600)
        assert plan.returncode == 0, plan.stdout.decode()[-3000:] + plan.stderr.decode()[-3000:]
        assert json.loads(plan.stdout)["gate"]["verdict"] == "passed"
        evs = _deploy(app, d, dep)
        assert [e for e in evs if e["status"] == "failed"] == []
        inv = app.g.cli("invoke", "--data", '{"x": 1}', "--dir", str(d), "--json", timeout=600)
        assert inv.returncode == 0 and json.loads(inv.stdout)["body"] == {"tuned": True, "x": 1}, inv.stdout.decode()[
            -3000:
        ]
        rec = _down(app, d, dep)
        assert rec["leftovers"] == [] and _left(app.cluster, dep) == [], rec
        drop_association(app, dep)
        serve = None

        # (b) a second run (new code, so a new name): its file synced while it runs, then stopped
        script.write_text(write_function(echo_train(skeleton), "fit", SAVE_THEN_SLEEP))
        submit(app, run.d)
        assert planned_roles(app, run.dep) == [(k, "none") for k in ROLE_KINDS]  # the run's role, kept: no probe
        refresh(app)
        second = json.loads(app.g.cli("status", "-d", run.dep, "--json", timeout=300).stdout)["job"]["name"]
        assert second != first
        prefix = f"runs/{run.dep}/{second}/output/model/"
        end = time.monotonic() + SYNC_WAIT_S
        while "partial.txt" not in outputs(app, prefix):
            assert time.monotonic() < end, f"no sync of partial.txt within {SYNC_WAIT_S} s"
            time.sleep(30)
        app.found["synced_s"] = round(SYNC_WAIT_S - (end - time.monotonic()))
        refresh(app)
        rc, out = app.g.pty("stop", "--dir", str(run.d), timeout=900)
        assert rc == 0, out[-3000:]
        jobs = get(app.cluster, "rayjob", f"--selector=gpubox/deployment={run.dep}")["items"]
        assert second not in {j["metadata"]["name"] for j in jobs}  # the first run's RayJob stays until down
        assert "partial.txt" in outputs(app, prefix)  # what the stop kept
        refresh(app)
        st = json.loads(app.g.cli("status", "-d", run.dep, "--json", timeout=300).stdout)
        app.found["stopped"] = st
        assert st["state"] == "stopped" and prefix in st["kept"] and f"{int(train_driver.SYNC_S)} s" in st["kept"], st
    except BaseException:
        app.found["failed"] = why(app, f"--selector=gpubox/deployment={run.dep}")
        raise
    finally:
        if serve is not None:
            rec = _down(app, serve.d, serve.dep)
            assert rec["leftovers"] == [] and _left(app.cluster, serve.dep) == [], rec
            drop_association(app, serve.dep)
        refresh(app)
        rc, out = app.g.pty("down", "--purge", "--dir", str(run.d), timeout=1800)
        assert rc == 0, out[-3000:]
        rec = json.loads(
            (app.g.home / ".gpubox" / "deployments" / run.dep / "receipt.json").read_text(encoding="utf-8")
        )
        app.found["receipt_roles"] = sorted({x["kind"] for x in rec["deleted"]} & set(ROLE_KINDS))
        iam = app.frame.s.client("iam")
        with pytest.raises(iam.exceptions.NoSuchEntityException):
            iam.get_role(RoleName=f"gpubox-eks-{run.dep}")
        assert app.found["receipt_roles"] == sorted(ROLE_KINDS), rec
        drop_association(app, run.dep)
        assert (
            _left(app.cluster, run.dep) == []
            and get(app.cluster, "rayjob", f"--selector=gpubox/deployment={run.dep}")["items"] == []
        )
        assert outputs(app, f"runs/{run.dep}/") == [] and outputs(app, f"bundles/eks/{run.dep}/") == []
