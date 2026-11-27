"""The EKS target through the CLI, offline (M4 plan Task 4): the --context/-n rules (ruling 7), a context the
kubeconfig lacks, the commands M4a doesn't serve on EKS, and `key rotate`'s removal (ruling 9). The real kubectl, a
temp kubeconfig, no cluster. `deploy <model-id> --on eks` reads the Hub: tests/integration/hub/test_cli_core.py."""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import signal
import subprocess
import sys

import pytest
from typer.testing import CliRunner

from gpubox import state
from gpubox.cli import app
from gpubox.config import load_app, write_app
from gpubox.errors import EXIT, EXIT_USAGE, GpuboxError
from gpubox.events import validate_doc, validate_event
from gpubox.invoke import MAX_BODY
from gpubox.ledger import Ledger
from gpubox.targets.eks import ship as eks_ship
from gpubox.targets.eks.plan import deploy as deploy_plan
from tests.harness.helpers import BLANK_LOAD, BLANK_PREDICT, write_function

runner = CliRunner()
CTX, NS = "team-ctx", "team-a"


def run(home, *args, **env):
    return runner.invoke(app, list(args), env={"HOME": str(home), "COLUMNS": "400", **env})  # one line per error line


@pytest.fixture
def eks_app(gpubox_home, tmp_path):
    d = tmp_path / "echo"
    r = run(gpubox_home, "init", "--blank", "--on", "eks", "--context", CTX, "-n", NS, "--dir", str(d), "--json")
    assert r.exit_code == 0, r.stderr
    toml = d / "gpubox.toml"  # a kubeconfig here names no EKS cluster ARN, so no S3 mode (the default)
    toml.write_text(toml.read_text().replace("[eks]\n", '[eks]\nship = "configmap"\n'))
    cfg = load_app(toml)
    assert cfg.target == "eks" and cfg.eks is not None and (cfg.eks.context, cfg.eks.namespace) == (CTX, NS)
    return gpubox_home, d, json.loads(r.stdout)["deployment"]


def kubeconfig(tmp_path, *contexts: str, cluster: str = "c", user: dict | None = None) -> str:
    """A kubeconfig holding `contexts`, each on the cluster entry `cluster`, whose server nothing listens on. The user
    has a token unless `user` says otherwise: one with no credentials makes kubectl prompt for a login."""
    path = tmp_path / "kubeconfig"
    path.write_text(
        json.dumps(
            {
                "apiVersion": "v1",
                "kind": "Config",
                "clusters": [{"name": cluster, "cluster": {"server": "https://127.0.0.1:1"}}],
                "users": [{"name": "u", "user": {"token": "never-read"} if user is None else user}],
                "contexts": [{"name": n, "context": {"cluster": cluster, "user": "u"}} for n in contexts],
            }
        )
    )
    return str(path)


def written(d) -> None:
    """The skeleton's load and predict written, as an agent writes them (the plan refuses unwritten ones)."""
    code = (d / "app" / "deployment.py").read_text()
    (d / "app" / "deployment.py").write_text(
        write_function(write_function(code, "load", BLANK_LOAD), "predict", BLANK_PREDICT)
    )


def test_init_on_eks_writes_the_named_ec2_node_type_as_the_node_selector(gpubox_home, tmp_path):
    """2026-11-10 (examples run): --instance-type on a serving init --on eks is the node type, written as [eks]
    node_selector's instance-type label as train init writes it (never gpubox.toml's instance_type); an ml.* name or
    a type gpubox doesn't know is a usage error before anything is written."""
    d = tmp_path / "gpu"
    eks = ["--on", "eks", "--context", CTX, "-n", NS, "--json"]
    r = run(gpubox_home, "init", "--blank", *eks, "--instance-type", "p4d.24xlarge", "--dir", str(d))
    assert r.exit_code == 0, r.output
    assert json.loads(r.stdout)["accelerator"] == "gpu"
    cfg = load_app(d / "gpubox.toml")
    assert cfg.eks is not None and cfg.eks.node_selector == {"node.kubernetes.io/instance-type": "p4d.24xlarge"}
    assert cfg.instance_type is None
    for bad in ("ml.p4d.24xlarge", "zz9.huge"):
        r = run(gpubox_home, "init", "--blank", *eks, "--instance-type", bad, "--dir", str(tmp_path / "bad"))
        assert r.exit_code == EXIT_USAGE and "must be an EC2" in r.output and not (tmp_path / "bad").exists()


@pytest.mark.parametrize("flags", [["--context", "other"], ["-n", "team-b"]])
def test_deploy_of_an_existing_eks_app_refuses_a_context_that_differs(eks_app, flags):
    home, d, _dep = eks_app
    r = run(home, "deploy", "--dir", str(d), *flags)
    assert r.exit_code == 10, r.stderr
    cause = f"--context or -n names another context or namespace than gpubox.toml's [eks] ({CTX}, {NS})"
    assert r.stderr.splitlines() == [f"preflight/context-differs: {cause}", "fix: edit [eks] in gpubox.toml"]


@pytest.mark.skipif(shutil.which("kubectl") is None, reason="kubectl is not installed")
def test_plan_of_an_eks_app_whose_context_is_not_in_the_kubeconfig_is_bad_context(eks_app, tmp_path):
    home, d, dep = eks_app
    config = kubeconfig(tmp_path, "other")
    r = run(home, "plan", "--dir", str(d), "--json", KUBECONFIG=config)
    assert r.exit_code == 10, r.stdout
    doc = json.loads(r.stdout)
    assert (doc["deployment"], doc["target"], doc["error"]["code"]) == (dep, "eks", "bad-context")
    assert "gpubox status -d <cluster> --json" in doc["error"]["fix"]
    # [eks]'s own values on deploy pass the flag check, on to the same check
    r = run(home, "deploy", "--dir", str(d), "--context", CTX, "-n", NS, "--json", KUBECONFIG=config)
    assert r.exit_code == 10 and json.loads(r.stdout.splitlines()[-1])["error"]["code"] == "bad-context"


@pytest.mark.skipif(shutil.which("kubectl") is None, reason="kubectl is not installed")
def test_init_on_eks_refuses_a_context_the_kubeconfig_lacks_and_writes_nothing(gpubox_home, tmp_path):
    """Trial 17: an agent took the status word ACTIVE for the context. A name in the kubeconfig and an EKS cluster ARN
    pass (an ARN is a gpubox-made cluster's context, read at the first kubectl call)."""
    d = tmp_path / "x"
    eks = ["init", "--blank", "--on", "eks", "-n", NS, "--dir", str(d), "--json"]
    r = run(gpubox_home, *eks, "--context", "ACTIVE")
    assert r.exit_code == 10, r.stdout
    err = json.loads(r.stdout)["error"]
    assert err["code"] == "bad-context" and "`context` value" in err["fix"] and not d.exists()
    r = run(gpubox_home, "train", "init", "--on", "eks", "--context", "ACTIVE", "-n", NS, "--dir", str(d), "--json")
    assert json.loads(r.stdout)["error"]["code"] == "bad-context" and not d.exists()
    arn = f"arn:aws:eks:us-west-2:{'0' * 12}:cluster/c"
    assert run(gpubox_home, *eks, "--context", arn).exit_code == 0


@pytest.mark.skipif(shutil.which("kubectl") is None, reason="kubectl is not installed")
def test_the_render_refuses_before_any_cluster_read_and_then_the_cluster_must_answer(eks_app, tmp_path):
    """Every refusal that needs no cluster comes first: a config.yaml that installs at start is refused with EKS's
    own fix (SageMaker's names requirements.txt, which ConfigMap mode refuses). Then the first cluster read: a server
    nothing listens on is cluster-unreachable."""
    home, d, _dep = eks_app
    written(d)
    config = kubeconfig(tmp_path, CTX)
    (d / "app" / "config.yaml").write_text(
        "applications:\n  - name: app\n    import_path: deployment:app\n    runtime_env: {pip: [x]}\n"
    )
    err = json.loads(run(home, "plan", "--dir", str(d), "--json", KUBECONFIG=config).stdout)["error"]
    assert (err["code"], err["fix"]) == ("config-installs-at-start", deploy_plan.INSTALLS_FIX)
    assert "pip" in err["cause"] and "requirements.txt" not in err["fix"]
    (d / "app" / "config.yaml").unlink()
    (d / "app" / "big.txt").write_text("a" * 1_100_000)  # over the ConfigMap's 1 MiB: the render's own refusal
    err = json.loads(run(home, "plan", "--dir", str(d), "--json", KUBECONFIG=config).stdout)["error"]
    assert err["code"] == "bundle-too-large" and "in both EKS modes" in err["fix"]
    (d / "app" / "big.txt").unlink()
    err = json.loads(run(home, "plan", "--dir", str(d), "--json", KUBECONFIG=config).stdout)["error"]
    assert err["code"] == "cluster-unreachable" and "kubectl --context" in err["fix"]


@pytest.mark.skipif(shutil.which("kubectl") is None, reason="kubectl is not installed")
def test_a_cluster_in_a_region_aws_publishes_no_dlc_image_in_is_refused(eks_app, tmp_path):
    """The region comes from an EKS ARN-shaped cluster entry name (ruling 8); any region AWS's DLC list names plans
    (human 2026-10-29), and one it doesn't stops before anything else is read or rendered."""
    home, d, _dep = eks_app
    config = kubeconfig(tmp_path, CTX, cluster=f"arn:aws:eks:mars-north-1:{'0' * 12}:cluster/c")
    err = json.loads(run(home, "plan", "--dir", str(d), "--json", KUBECONFIG=config).stdout)["error"]
    assert (
        err["code"] == "image-not-in-region" and "AWS publishes no ray image (ray-cpu) in mars-north-1" in err["cause"]
    )


@pytest.mark.skipif(shutil.which("kubectl") is None, reason="kubectl is not installed")
def test_a_kubeconfig_user_with_no_credentials_fails_classified_and_never_waits_on_a_prompt(eks_app, tmp_path):
    """kubectl prompts for a login when the context's user has no credentials. gpubox gives it no stdin (kube._spawn),
    so on a terminal (a pty here, which kubectl would read from) the plan still ends at once, kube-credentials."""
    home, d, _dep = eks_app
    written(d)
    env = {**os.environ, "HOME": str(home), "KUBECONFIG": kubeconfig(tmp_path, CTX, user={}), "COLUMNS": "400"}
    master, slave = os.openpty()
    p = subprocess.Popen(
        [sys.executable, "-m", "gpubox", "plan", "--dir", str(d), "--json"],
        stdin=slave,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        out, errs = p.communicate(timeout=60)
    except subprocess.TimeoutExpired:  # review M9: a regression must leave no kubectl waiting on its prompt
        os.killpg(p.pid, signal.SIGKILL)
        p.communicate()
        pytest.fail("gpubox plan waited on kubectl's login prompt")
    finally:
        os.close(slave)
        os.close(master)
    assert p.returncode == 10, errs.decode()[-2000:]
    err = json.loads(out)["error"]
    assert err["code"] == "kube-credentials" and "no terminal" in err["fix"]


def test_logs_of_an_eks_deployment_never_deployed_is_not_deployed(eks_app):
    home, d, _dep = eks_app
    r = run(home, "logs", "--dir", str(d))
    assert r.exit_code == 10, r.stderr
    assert r.stderr.splitlines()[0].startswith("preflight/not-deployed: ")


def test_logs_with_no_kubectl_on_path_is_kubectl_missing(eks_app, tmp_path):
    """M4b ruling 32: gpubox logs on EKS reads the pods with the person's kubectl, so without one it says so."""
    home, _d, dep = eks_app
    Ledger(state.ledger_path(dep)).append(
        "header",
        deployment=dep,
        target="eks",
        plan_hash="1" * 64,
        command="deploy",
        context=CTX,
        cluster_arn="c",
        cluster_server="https://c",
        cluster_ca_sha256="0" * 64,
        namespace=NS,
    )
    (tmp_path / "bin").mkdir()
    r = run(home, "logs", "-d", dep, "--json", PATH=str(tmp_path / "bin"))
    assert r.exit_code == 10, r.stdout + r.stderr
    err = json.loads(r.stdout.strip().splitlines()[-1])["error"]
    assert (err["class"], err["code"], err["fix"]) == (
        "preflight",
        "kubectl-missing",
        "install kubectl and put it on PATH",
    )


@pytest.mark.skipif(shutil.which("kubectl") is None, reason="kubectl is not installed")
def test_doctor_of_a_context_the_kubeconfig_lacks_fails_the_context_check(gpubox_home, tmp_path):
    r = run(gpubox_home, "doctor", "--context", "nope", "-n", "ns", "--json", KUBECONFIG=kubeconfig(tmp_path, "other"))
    assert r.exit_code == EXIT["preflight"], r.stdout + r.stderr
    doc = json.loads(r.stdout)
    validate_doc("doctor", doc)
    by = {c["name"]: c for c in doc["checks"]}
    assert doc["ok"] is False and by["kubectl"]["status"] == "ok"
    assert by["context"]["status"] == "fail" and "aws eks update-kubeconfig" in by["context"]["fix"]
    assert {
        by[n]["status"] for n in ("kuberay", "kubernetes-version", "hyperpod", "autoscaling", "access", "private-quota")
    } == {"skip"}
    assert not {"credentials", "stack", "role"} & set(by)  # its cluster entry is no EKS ARN: no AWS checks


@pytest.mark.skipif(shutil.which("kubectl") is None, reason="kubectl is not installed")
def test_doctor_of_an_eks_cluster_runs_s3_modes_aws_checks_in_its_region(gpubox_home, tmp_path):
    """Trial 23: on a context whose cluster entry is an EKS ARN, doctor also runs plain doctor's credentials, stack
    and role checks in the ARN's region, each failure a warning for S3 mode (ConfigMap mode needs none): this HOME has
    no AWS credentials, so credentials warns and the stack and role skip."""
    arn = "arn:aws:eks:us-west-2:123456789012:cluster/team"
    config = kubeconfig(tmp_path, "team", cluster=arn)
    r = run(gpubox_home, "doctor", "--context", "team", "-n", "ns", "--json", KUBECONFIG=config)
    doc = json.loads(r.stdout)
    validate_doc("doctor", doc)
    by = {c["name"]: c for c in doc["checks"]}
    assert by["credentials"]["status"] == "warn", by["credentials"]
    assert by["credentials"]["detail"].startswith("S3 mode (the default) needs this: ")
    assert (by["stack"]["status"], by["role"]["status"]) == ("skip", "skip")


def test_doctor_with_no_kubectl_on_path_fails_kubectl_and_skips_the_rest(gpubox_home, tmp_path):
    (tmp_path / "bin").mkdir()
    r = run(gpubox_home, "doctor", "--context", CTX, "-n", NS, "--json", PATH=str(tmp_path / "bin"))
    by = {c["name"]: c for c in json.loads(r.stdout)["checks"]}
    assert r.exit_code == EXIT["preflight"] and by["kubectl"]["fix"] == "install kubectl and put it on PATH"
    assert {
        by[n]["status"]
        for n in ("context", "kuberay", "kubernetes-version", "hyperpod", "autoscaling", "access", "private-quota")
    } == {"skip"}


@pytest.mark.skipif(shutil.which("kubectl") is None, reason="kubectl is not installed")
def test_doctor_in_an_eks_app_checks_its_context_and_a_lone_flag_is_refused(eks_app, tmp_path):
    home, d, _dep = eks_app
    config = kubeconfig(tmp_path, "other")
    r = run(home, "doctor", "--dir", str(d), "--json", KUBECONFIG=config)
    by = {c["name"]: c for c in json.loads(r.stdout)["checks"]}
    assert r.exit_code == 10 and by["context"]["status"] == "fail" and CTX in by["context"]["detail"]
    r = run(home, "doctor", "--context", "other", "--json", KUBECONFIG=config)
    assert r.exit_code == EXIT_USAGE and "both --context and -n" in r.stdout + r.stderr


@pytest.mark.parametrize("command", ["stop", "start"])
def test_stop_or_start_of_an_eks_app_never_deployed_ends_with_a_result_event(eks_app, command):
    home, d, _dep = eks_app
    r = run(home, command, "--dir", str(d), "--json")
    assert r.exit_code == 10
    last = json.loads(r.stdout.strip().splitlines()[-1])
    validate_event(last)
    assert (last["phase"], last["status"], last["error"]["code"]) == ("result", "failed", "not-deployed")


def test_key_rotate_is_gone(gpubox_home):
    r = run(gpubox_home, "key", "rotate")
    assert r.exit_code == 2 and "No such command" in r.stderr


def test_invoke_of_an_eks_deployment_taken_down_is_not_deployed_with_no_kubectl_call(eks_app, tmp_path):
    from gpubox import state

    home, d, dep = eks_app
    state.update_deployment(dep, state="deleted")
    bare = tmp_path / "bare"  # kubectl isn't on this PATH: a call would end as kubectl-missing instead
    bare.mkdir()
    r = run(home, "invoke", "--data", "{}", "--dir", str(d), "--json", PATH=str(bare))
    assert (r.exit_code, json.loads(r.stdout)["error"]["code"]) == (10, "not-deployed")


def deployed(dep: str) -> None:
    """A deploy's ledger and plan.json as the approving process writes them, with nothing in any cluster."""
    from gpubox import state
    from gpubox.ledger import Ledger

    led = Ledger(state.ledger_path(dep))
    led.append(
        "header",
        deployment=dep,
        target="eks",
        plan_hash="1" * 64,
        command="deploy",
        context=CTX,
        cluster_arn="c",
        cluster_server="https://127.0.0.1:1",
        cluster_ca_sha256="0" * 64,
        namespace=NS,
        wake="start",
        warm_s=None,
        idle="on",
    )
    reqs = [
        {"kind": k, "name": n, "action": "create", "api": "kubectl:apply", "request": {}}
        for k, n in (("configmap", f"gpubox-{dep}-code"), ("rayservice", f"gpubox-{dep}"))
    ]
    for r in reqs:
        led.append("intent", resource_kind=r["kind"], name=r["name"])
        led.append("created", resource_kind=r["kind"], name=r["name"], uid="u")
    state.atomic_write_json(state.plan_path(dep), {"deployment": dep, "command": "deploy", "requests": reqs})


def test_idle_off_plans_from_what_is_deployed_and_stops_at_the_first_kubectl_call(eks_app, tmp_path):
    """`gpubox idle` reaches EKS (M4b): with no kubectl on PATH its one live read stops it, kubectl-missing, and no
    plan is filed. The k3d tier approves one (tests/integration/k3d/test_k3d_idle.py)."""
    from gpubox import consent

    home, d, dep = eks_app
    deployed(dep)
    bare = tmp_path / "bare"  # kubectl isn't on this PATH
    bare.mkdir()
    r = run(home, "idle", "off", "--dir", str(d), "--json", PATH=str(bare))
    assert r.exit_code == 10, r.stdout + r.stderr
    last = json.loads(r.stdout.strip().splitlines()[-1])
    assert (last["error"]["class"], last["error"]["code"]) == ("preflight", "kubectl-missing"), last
    assert consent.list_pending() == []


@pytest.mark.parametrize("indexed", ["deleted", "stopped"])
def test_status_of_a_deleted_or_stopped_eks_deployment_makes_no_kubectl_call(eks_app, tmp_path, indexed):
    """Ruling 29: the index's state comes back before any cluster read, and stays as it was."""
    from gpubox import state

    home, d, dep = eks_app
    deployed(dep)
    state.update_deployment(dep, state=indexed)
    bare = tmp_path / "bare"  # kubectl isn't on this PATH: a call would end as kubectl-missing instead
    bare.mkdir()
    r = run(home, "status", "--dir", str(d), "--json", PATH=str(bare))
    assert r.exit_code == 0 and json.loads(r.stdout)["state"] == indexed, r.stdout + r.stderr
    assert (state.get_deployment(dep) or {})["state"] == indexed


def test_down_plan_lists_the_ledgers_deletes_with_no_kubectl_and_refuses_a_planted_name(eks_app, tmp_path):
    from gpubox import state
    from gpubox.ledger import Ledger

    home, d, dep = eks_app
    led = Ledger(state.ledger_path(dep))
    led.append(
        "header",
        deployment=dep,
        target="eks",
        plan_hash="1" * 64,
        command="deploy",
        context=CTX,
        cluster_arn="c",
        cluster_server="https://127.0.0.1:1",
        cluster_ca_sha256="0" * 64,
        namespace=NS,
    )
    for kind, name in (("configmap", f"gpubox-{dep}-code"), ("rayservice", f"gpubox-{dep}")):
        led.append("intent", resource_kind=kind, name=name)  # a killed deploy's: nothing created yet
    bare = tmp_path / "bare"  # kubectl isn't on this PATH: a call would end as kubectl-missing instead
    bare.mkdir()
    r = run(home, "down", "--plan", "--dir", str(d), "--json", PATH=str(bare))
    assert r.exit_code == 0, r.stdout + r.stderr
    doc = json.loads(r.stdout)
    assert (doc["command"], doc["target"], doc["context"], doc["namespace"]) == ("down", "eks", CTX, NS)
    assert [(x["kind"], x["name"], x["action"]) for x in doc["resources"]] == [
        ("rayservice", f"gpubox-{dep}", "delete"),
        ("configmap", f"gpubox-{dep}-code", "delete"),
    ]
    assert doc["warnings"] == []  # a down has no scaling to warn about (first-user trial 4)
    led.append("intent", resource_kind="rayservice", name="gpubox-other-a1b2c3")
    r = run(home, "down", "--plan", "--dir", str(d), "--json", PATH=str(bare))
    assert r.exit_code == 10 and json.loads(r.stdout)["error"]["code"] == "lint"


def _header(dep: str) -> None:
    from gpubox import state
    from gpubox.ledger import Ledger

    Ledger(state.ledger_path(dep)).append(
        "header",
        deployment=dep,
        target="eks",
        plan_hash="1" * 64,
        command="deploy",
        context=CTX,
        cluster_arn="c",
        cluster_server="https://127.0.0.1:1",
        cluster_ca_sha256="0" * 64,
        namespace=NS,
    )


@pytest.mark.parametrize("flags", [["--context", "other"], ["-n", "team-b"]])
@pytest.mark.parametrize("command", [["status"], ["invoke", "--data", "{}"], ["down", "--plan"]])
def test_status_invoke_and_down_refuse_a_context_other_than_where_the_deployment_lives(
    eks_app, tmp_path, flags, command
):
    """Review M1 (ruling 7): they act where the ledger header says the deployment is; a flag naming anywhere else is
    context-differs before any kubectl call (none is on PATH here), not silently ignored. The same values pass."""
    home, d, dep = eks_app
    _header(dep)
    bare = tmp_path / "bare"
    bare.mkdir()
    r = run(home, *command, "--dir", str(d), *flags, "--json", PATH=str(bare))
    err = json.loads(r.stdout.splitlines()[-1])["error"]
    assert (r.exit_code, err["code"]) == (10, "context-differs"), r.stdout
    assert err["fix"] == f"drop --context and -n: gpubox acts on {dep} where it lives"
    r = run(home, "down", "--plan", "--dir", str(d), "--context", CTX, "-n", NS, "--json", PATH=str(bare))
    assert r.exit_code == 0, r.stdout


@pytest.mark.skipif(shutil.which("kubectl") is None, reason="kubectl is not installed")
def test_a_failure_during_the_rayservices_own_apply_already_says_what_still_runs(gpubox_home, tmp_path, monkeypatch):
    """Review M5: once the server takes the RayService, a Ctrl-C (or any failure) inside its kubectl apply must carry
    the still-runs note, so the note is set before the call. Here the call fails (nothing listens on the cluster's
    server), after the pin passed, with the RayService's intent in the ledger."""
    from gpubox import state
    from gpubox.ledger import Ledger
    from gpubox.phases import Phases
    from gpubox.targets.eks import rayservice
    from gpubox.targets.eks.kube import Kube, cluster_of

    monkeypatch.setenv("KUBECONFIG", kubeconfig(tmp_path, CTX))
    dep = "app-a1b2c3"
    _header(dep)
    plan = {"deployment": dep, "context": CTX, "namespace": NS, **cluster_of(CTX)}
    req = {
        "kind": "rayservice",
        "name": f"gpubox-{dep}",
        "request": {"apiVersion": "ray.io/v1", "kind": "RayService", "metadata": {"name": f"gpubox-{dep}"}},
    }
    phases, ledger = Phases(None), Ledger(state.ledger_path(dep))
    with pytest.raises(GpuboxError) as e:
        rayservice.apply_objects(Kube(CTX, NS), ledger, plan, [req], {(req["kind"], req["name"]): None}, True, phases)
    assert e.value.code == "cluster-unreachable"
    assert phases.on_failure is not None and "still run" in phases.on_failure(e.value).cause


@pytest.mark.skipif(shutil.which("kubectl") is None, reason="kubectl is not installed")
@pytest.mark.parametrize(
    ("indexed", "after", "phase"), [("stopped", "stopped", "start"), ("scaled-to-zero", "failed", "smoke")]
)
def test_a_failed_start_leaves_stopped_only_before_its_first_write(
    gpubox_home, tmp_path, monkeypatch, indexed, after, phase
):
    """Nothing listens on the cluster's server. A stopped deployment's start fails at its first read, before any
    write, so the index stays `stopped`; an at-zero start (no request) fails at its smoke's port-forward and is
    `failed`, as a failed deploy is (status reads the cluster again)."""
    from gpubox import state
    from gpubox.events import Emitter, read_events
    from gpubox.targets.eks import rayservice
    from gpubox.targets.eks.kube import Kube, cluster_of

    monkeypatch.setenv("KUBECONFIG", kubeconfig(tmp_path, CTX))
    dep = "app-a1b2c3"
    _header(dep)
    state.update_deployment(dep, target="eks", state=indexed)
    rs = {
        "kind": "rayservice",
        "name": f"gpubox-{dep}",
        "action": "create",
        "api": "kubectl:apply",
        "request": {},
        "live": None,
    }
    plan = {
        "deployment": dep,
        "command": "start",
        "plan_hash": "1" * 64,
        "context": CTX,
        "namespace": NS,
        **cluster_of(CTX),
        "idle": "on",
        "requests": [rs] if indexed == "stopped" else [],
    }
    em = Emitter(dep, path=state.events_path(dep), json_out=False, echo=False)
    with pytest.raises(GpuboxError) as e:
        rayservice.RayServiceWorkload(plan).start(em, lambda: Kube(CTX, NS))
    assert e.value.code == ("cluster-unreachable" if phase == "start" else "port-forward-failed")
    assert (state.get_deployment(dep) or {})["state"] == after
    assert [x["phase"] for x in read_events(state.events_path(dep)) if x["status"] == "failed"] == [phase]


# ---- S3 mode (M4b Task 9, ruling 36) ---------------------------------------------------------------------------

PLACEHOLDER_ARN = f"arn:aws:eks:us-east-1:{'0' * 12}:cluster/c"  # the twelve-zero placeholder account


@pytest.mark.skipif(shutil.which("kubectl") is None, reason="kubectl is not installed")
def test_bootstrap_print_eks_prints_the_pod_identity_role_with_no_aws_call(eks_app, tmp_path):
    """The bucket comes from the stack's name rule and the account from the context's cluster ARN: the offline tier
    has no AWS config at all, so any AWS call would fail."""
    home, _d, dep = eks_app
    config = kubeconfig(tmp_path, CTX, cluster=PLACEHOLDER_ARN)
    r = run(home, "bootstrap", "print", "--eks", "-d", dep, "--json", KUBECONFIG=config)
    assert r.exit_code == 0, r.stdout + r.stderr
    doc = json.loads(r.stdout)
    assert (doc["account"], doc["region"], doc["cluster"], doc["namespace"]) == ("0" * 12, "us-east-1", "c", NS)
    assert doc["service_account"] == f"gpubox-{dep}" and len(doc["commands"]) == 3
    assert f"arn:aws:s3:::gpubox-000000000000-us-east-1/bundles/eks/{dep}/*" in json.dumps(doc["permissions_policy"])
    text = run(home, "bootstrap", "print", "--eks", "-d", dep, KUBECONFIG=config)
    assert text.exit_code == 0 and "aws eks create-pod-identity-association" in text.stdout
    (tmp_path / "k").mkdir()
    r = run(home, "bootstrap", "print", "--eks", "-d", dep, "--json", KUBECONFIG=kubeconfig(tmp_path / "k", CTX))
    assert r.exit_code == 10 and json.loads(r.stdout)["error"]["code"] == "s3-mode-unavailable"  # no ARN, no account


def test_configmap_mode_reads_no_aws(eks_app):
    _home, _d, dep = eks_app
    assert (
        eks_ship.PodIdentity.read("configmap", PLACEHOLDER_ARN, profile=None, stack="gpubox", namespace=NS, dep=dep)
        == eks_ship.PodIdentity()
    )


@pytest.mark.skipif(shutil.which("kubectl") is None, reason="kubectl is not installed")
def test_a_plan_with_ship_unset_is_s3_mode_and_stops_at_preflight_naming_the_aws_credentials(eks_app, tmp_path):
    """2026-11-10: unset ship is S3 mode for an app that copies from S3 (here a run's output; a blank app copies
    nothing, so ConfigMap mode); with no AWS session to read (the offline tier's) the plan stops."""
    home, d, _dep = eks_app
    written(d)
    toml = d / "gpubox.toml"
    toml.write_text(toml.read_text().replace('ship = "configmap"\n', ""))
    config = kubeconfig(tmp_path, CTX, cluster=PLACEHOLDER_ARN)
    err = json.loads(run(home, "plan", "--dir", str(d), "--json", KUBECONFIG=config).stdout)["error"]
    assert err["code"] == "cluster-unreachable", err  # the blank app: no AWS read, on to the cluster's
    toml.write_text('from_run = "tune-0a1b2c"\n' + toml.read_text())
    err = json.loads(run(home, "plan", "--dir", str(d), "--json", KUBECONFIG=config).stdout)["error"]
    assert (err["class"], err["code"]) == ("preflight", "no-credentials"), err
    assert err["cause"].startswith("S3 mode reads your AWS session") and "credentials" in err["fix"]


def test_invoke_of_an_eks_deployment_checks_its_flags_then_calls_through_kubectl(eks_app, tmp_path):
    """gpubox invoke on EKS (cli/invoke.py's _eks_invoke and its --job): --stream and a bad --route are refused before
    any kubectl call, --job only on SGLang's contract; a call that passes reaches kubectl, which isn't on PATH here."""
    from gpubox.contracts import catalog

    home, d, dep = eks_app
    deployed(dep)
    bare = tmp_path / "bare"
    bare.mkdir()

    def code(*args):
        r = run(home, "invoke", "--dir", str(d), "--json", *args, PATH=str(bare))
        return r.exit_code, json.loads(r.stdout.splitlines()[-1])["error"]["code"]

    job = ("--job", "--data", '{"prompt": "a fox"}', "--output", str(tmp_path / "fox.mp4"))
    assert code("--data", "{}", "--stream") == (10, "not-implemented")
    assert code("--data", "{}", "--route", "predict") == (15, "bad-request")
    assert code("--data", "{}") == (10, "kubectl-missing")
    cfg = load_app(d / "gpubox.toml")
    assert cfg.invoke is not None
    cfg.invoke = dataclasses.replace(cfg.invoke, content_type="text/plain")  # not JSON: only the size is checked
    (d / "gpubox.toml").unlink()
    write_app(d / "gpubox.toml", cfg)
    assert code("--data", "x" * (MAX_BODY + 1)) == (15, "body-too-large")  # --file's own cap would refuse it first
    assert code(*job) == (15, "no-jobs")
    plan = json.loads(state.plan_path(dep).read_text())
    sglang = catalog.load().contract("image-to-video", "sglang", deployment=dep).to_dict()
    state.atomic_write_json(state.plan_path(dep), {**plan, "contract": sglang})
    assert code(*job) == (10, "kubectl-missing")


def test_a_benchmark_of_a_stopped_eks_deployment_is_refused_from_the_index_with_no_kubectl_call(eks_app, tmp_path):
    """R7: recommend --benchmark reads the state before it files a plan; a stopped copy is never measured."""
    home, d, dep = eks_app
    deployed(dep)
    state.atomic_write_json(state.plan_path(dep), {"deployment": dep, "command": "stop", "requests": []})  # a stop's
    state.update_deployment(dep, state="stopped")
    bare = tmp_path / "bare"
    bare.mkdir()
    r = run(home, "recommend", "--dir", str(d), "--benchmark", "--json", PATH=str(bare))
    assert (r.exit_code, json.loads(r.stdout)["error"]["code"]) == (10, "not-serving"), r.stdout
    assert (state.last_plan(dep) or {})["command"] == "stop"  # nothing filed


def test_bootstrap_print_eks_of_an_app_not_on_eks_and_doctor_beside_a_broken_gpubox_toml(gpubox_home, tmp_path):
    """bootstrap print --eks needs an EKS app (exit 2); doctor beside a gpubox.toml that doesn't load checks as it
    does anywhere (the account's checks), never failing on that file."""
    d = tmp_path / "sm"
    assert run(gpubox_home, "init", "--blank", "--dir", str(d)).exit_code == 0
    r = run(gpubox_home, "bootstrap", "print", "--eks", "--dir", str(d))
    assert r.exit_code == EXIT_USAGE and "isn't on EKS" in r.stderr, r.stderr
    (d / "gpubox.toml").write_text("not toml [")
    none = str(tmp_path / "none")
    r = run(
        gpubox_home,
        "doctor",
        "--dir",
        str(d),
        "--json",
        AWS_CONFIG_FILE=none,
        AWS_SHARED_CREDENTIALS_FILE=none,
        AWS_EC2_METADATA_DISABLED="true",
    )
    doc = json.loads(r.stdout)
    validate_doc("doctor", doc)
    assert r.exit_code == EXIT["preflight"] and "kubectl" not in {c["name"] for c in doc["checks"]}, r.stdout
