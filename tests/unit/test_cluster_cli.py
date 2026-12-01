"""gpubox cluster create | delete | tunnel (M4d Task 8): every refusal here comes before any AWS read."""

import pytest
from typer.testing import CliRunner

from gpubox import state
from gpubox.cli import app
from gpubox.targets.cluster import spec
from gpubox.targets.cluster.view import ClusterView

DEP = "hyperpod-3f9a1c"


@pytest.fixture
def cli(gpubox_home):
    def run(args, **env):
        return CliRunner().invoke(app, args, env={"HOME": str(gpubox_home), "COLUMNS": "400", **env})

    return run


@pytest.fixture
def cluster_index(gpubox_home, monkeypatch):
    monkeypatch.setenv("HOME", str(gpubox_home))
    state.put_deployment(DEP, {"target": "cluster", "app": "hyperpod", "state": "initialized"})
    spec.save(DEP, spec.doc_of("hyperpod", "us-east-1", True, [], False))
    return DEP


def test_hyperpod_command_is_gone(cli):
    assert cli(["hyperpod", "create"]).exit_code == 2  # unknown command (M4e ruling 61: removed, not aliased)


def test_create_refuses_profile(cli):
    r = cli(["cluster", "create", "--profile", "x"])
    assert r.exit_code == 2 and "drop --profile" in r.stderr


def test_create_names_missing_tools(cli):
    r = cli(["cluster", "create", "--region", "us-east-1"], PATH="/nonexistent")
    assert "session-manager-plugin" in r.stderr and "tool-missing" in r.stderr
    assert "session-manager-working-with-install-plugin" in r.stderr
    assert "git" not in r.stderr  # only --hyperpod clones the HyperPod chart
    assert not state.load_index()["deployments"]  # nothing filed
    r = cli(["cluster", "create", "--region", "us-east-1", "--hyperpod", "ml.g5.xlarge:1"], PATH="/nonexistent")
    assert "tool-missing" in r.stderr and "git" in r.stderr


def test_bad_gpu_flags(cli):
    for gpu in (["--gpu", "1"], ["--gpu", "g6:1"], ["--no-gpu", "--gpu", "1"]):  # gone (human 2026-10-28: no cap)
        r = cli(["cluster", "create", *gpu])
        assert r.exit_code == 2 and "the GPU pools have no cap; the account's EC2 quotas bound them" in r.stderr, gpu
    r = cli(["cluster", "create", "--hyperpod", "ml.g5.xlarge:0"])
    assert r.exit_code == 2 and "--hyperpod" in r.stderr
    r = cli(["cluster", "create", "--region", "us-east-1", "--task-governance"])
    assert r.exit_code == 2 and "--task-governance" in r.stderr


def test_vpc_flags(cli, cluster_index, gpubox_home):
    r = cli(["cluster", "create", "--subnets", "subnet-0123456789abcdef0,subnet-0123456789abcdef1"])
    assert r.exit_code == 2 and "--subnets works only with --vpc" in r.stderr
    r = cli(["cluster", "create", "--region", "us-east-1", "--vpc", "my-vpc"])
    assert r.exit_code == 2 and "--vpc vpc-<id>" in r.stderr
    r = cli(
        [
            "cluster",
            "create",
            "--region",
            "us-east-1",
            "--vpc",
            "vpc-0123456789abcdef0",
            "--subnets",
            "subnet-0123456789abcdef0",
        ]
    )
    assert r.exit_code == 2 and "two or more different subnets" in r.stderr
    r = cli(["cluster", "create", "-d", DEP, "--vpc", "vpc-0123456789abcdef0"])  # a resume elsewhere
    assert r.exit_code == 2 and "where it was first planned" in r.stderr


def test_a_region_aws_doesnt_list_is_refused(cli):
    r = cli(["cluster", "create", "--region", "mars-north-1"])
    assert r.exit_code == 10 and "region-unsupported" in r.stdout + r.stderr


@pytest.mark.parametrize("args", [["deploy"], ["stop"], ["start"], ["logs"], ["invoke", "--data", "{}"]])
def test_app_verbs_on_a_cluster_refused(cli, cluster_index, args):
    r = cli([*args, "-d", cluster_index])
    assert "not-for-cluster" in r.stderr and "gpubox cluster delete" in r.stderr


def test_delete_needs_the_cluster(cli):
    r = cli(["cluster", "delete"])
    assert r.exit_code == 2 and "pass -d" in r.stderr
    assert cli(["cluster", "delete", "--profile", "x"]).exit_code == 2


def test_tunnel_before_create_is_not_deployed(cli, cluster_index):
    r = cli(["cluster", "tunnel", "-d", cluster_index])
    assert "not-deployed" in r.stderr and f"gpubox cluster create -d {DEP}" in r.stderr


def test_missing_tools_and_the_hint():
    assert spec.missing_tools(lambda t: None if t == "helm" else "/x") == ["helm"]
    assert "helm.sh" in spec.install_hint(["helm"])


def test_an_unfinished_create_of_the_name_is_resumed(cluster_index):
    from gpubox.cli.cluster import _cluster_of

    assert _cluster_of("hyperpod") == DEP and _cluster_of("other") is None
    state.update_deployment(DEP, state="ready")
    assert _cluster_of("hyperpod") is None  # a finished one: a new create makes another


def test_the_results_say_what_bills_and_what_is_next(capsys):
    from gpubox.cli.base import Globals
    from gpubox.cli.lifecycle import _done

    arn = "arn:aws:eks:us-east-1:123456789012:cluster/gpubox-hyperpod-3f9a1c"
    _done(Globals(), ClusterView(), {"deployment": DEP, "command": "deploy", "target": "cluster", "context": arn})
    out = capsys.readouterr().out
    assert "bills until gpubox cluster delete" in out and arn in out and "the deploy makes it if it is missing" in out
    assert "gpubox cluster tunnel" not in out  # trial 15: each command opens its own tunnel
    _done(
        Globals(),
        ClusterView(),
        {
            "deployment": DEP,
            "command": "down",
            "target": "cluster",
            "receipt": {
                "deleted": ["stack x"],
                "kept": ["ecr-repository y (not-owned)"],
                "leftovers": [],
                "billable": 0,
                "errors": [],
            },
        },
    )
    out = capsys.readouterr().out
    assert "deleted 1, kept 1 not gpubox's, 0 left; billing stopped" in out and "kept ecr-repository y" in out


def test_delete_and_tunnel_refuse_another_target(cli, gpubox_home, monkeypatch):
    monkeypatch.setenv("HOME", str(gpubox_home))
    state.put_deployment("web-aaaaaa", {"target": "eks", "app": "web", "state": "serving"})
    for args in (["cluster", "delete", "-d", "web-aaaaaa"], ["cluster", "tunnel", "-d", "web-aaaaaa"]):
        r = cli(args)
        assert "not-cluster" in r.stderr, r.stderr


@pytest.mark.skipif(bool(spec.missing_tools()), reason="create refuses tool-missing before it saves the spec")
def test_a_resume_keeps_the_saved_spec(cli, cluster_index, gpubox_home):
    """Review item 2: `create -d <id>` (every create failure's fix) with no flags leaves cluster.json as saved; the
    plan then needs AWS, which this offline test hasn't (it stops there, after the spec is kept)."""
    spec.save(DEP, spec.doc_of("hyperpod", "us-east-1", True, [("ml.g5.xlarge", 1)], True))
    before = spec.load(DEP)
    cli(
        ["cluster", "create", "-d", DEP],
        AWS_CONFIG_FILE=str(gpubox_home / "none"),
        AWS_SHARED_CREDENTIALS_FILE=str(gpubox_home / "none"),
        AWS_EC2_METADATA_DISABLED="true",
    )
    assert spec.load(DEP) == before
    cli(
        ["cluster", "create", "-d", DEP, "--no-task-governance"],
        AWS_CONFIG_FILE=str(gpubox_home / "none"),
        AWS_SHARED_CREDENTIALS_FILE=str(gpubox_home / "none"),
        AWS_EC2_METADATA_DISABLED="true",
    )
    assert spec.load(DEP) == before  # review item 7: changed only once approved
    assert spec.load(DEP, "deploy") == {**before, "task_governance": False}


def test_tunnel_needs_no_hyperpod_tools(cli, cluster_index):
    """Review item 6: the tunnel names the tools it lacks, never git (only --hyperpod's create clones)."""
    from gpubox.ledger import Ledger

    led = Ledger(state.ledger_path(DEP))
    led.append(
        "header", deployment=DEP, target="cluster", plan_hash="0" * 64, account="123456789012", region="us-east-1"
    )
    for k, v in {"tunnel_port": 4443, "ssm_instance": "i-1", "eks_host": "h"}.items():
        led.append("setting", key=k, value=v)
    r = cli(["cluster", "tunnel", "-d", DEP], PATH="/nonexistent")
    assert "tool-missing" in r.stderr and "session-manager-plugin" in r.stderr and "git" not in r.stderr


def test_delete_takes_an_m4d_cluster(cli, gpubox_home, monkeypatch):
    """Review item 3: an M4d cluster's index says `hyperpod`; delete (no -d: the only one) renames it `cluster` and plans it."""
    monkeypatch.setenv("HOME", str(gpubox_home))
    state.put_deployment("hp-111111", {"target": "hyperpod", "app": "hp", "state": "failed"})
    assert "not-cluster" in cli(["cluster", "tunnel", "-d", "hp-111111"]).stderr  # only delete takes it
    cli(
        ["cluster", "delete"],
        AWS_CONFIG_FILE=str(gpubox_home / "none"),
        AWS_SHARED_CREDENTIALS_FILE=str(gpubox_home / "none"),
        AWS_EC2_METADATA_DISABLED="true",
    )
    assert state.get_deployment("hp-111111")["target"] == "cluster"  # pyrefly: ignore[unsupported-operation]


def test_delete_is_refused_at_the_plan_while_eks_deployments_run(cli, cluster_index, gpubox_home):
    """cluster-in-use before any AWS read (human 2026-10-28: each deploy --on eks is its own RayService, so a cluster
    can hold several): the plan names every one still up, so the person never approves a delete apply refuses."""
    from gpubox.ledger import Ledger

    arn = "arn:aws:eks:us-east-1:123456789012:cluster/gpubox-hyperpod-3f9a1c"
    led = Ledger(state.ledger_path(DEP))
    led.append(
        "header", deployment=DEP, target="cluster", plan_hash="0" * 64, account="123456789012", region="us-east-1"
    )
    led.append("setting", key="eks_arn", value=arn)
    for d in ("echo-aaaaaa", "ner-bbbbbb"):
        state.put_deployment(d, {"target": "eks", "app": d[:-7], "state": "ready"})
        Ledger(state.ledger_path(d)).append(
            "header",
            deployment=d,
            target="eks",
            plan_hash="0" * 64,
            context="c",
            cluster_arn=arn,
            cluster_server="https://s",
            cluster_ca_sha256="0" * 64,
            namespace="gpubox-test",
        )
    none = {k: str(gpubox_home / "none") for k in ("AWS_CONFIG_FILE", "AWS_SHARED_CREDENTIALS_FILE")}
    r = cli(["cluster", "delete", "-d", DEP], **none, AWS_EC2_METADATA_DISABLED="true")
    assert "cluster-in-use" in r.stderr and "echo-aaaaaa, ner-bbbbbb" in r.stderr, r.stderr
    assert "gpubox down -d echo-aaaaaa; gpubox down -d ner-bbbbbb, then delete again" in r.stderr
    assert state.last_plan(DEP) is None  # refused before a plan was filed


def test_a_cluster_steps_event_line_names_the_step():
    """Trial 8: a cluster's create showed `apply succeeded` lines with no step, and nothing while one ran."""
    from gpubox.events import render

    e = {"ts": "2026-11-03T17:31:35.000Z", "phase": "apply", "status": "started", "detail": {"step": "stack"}}
    assert render(e).endswith("apply                    started  stack")
    assert render({**e, "detail": {}}).endswith("started")


def test_a_cluster_receipt_prices_its_own_parts_from_creation_to_delete():
    """First-user trial 8: the cluster's delete receipt gave counts only. Its own parts bill from the ledger header's
    time at the plan's $/h; no header or no rate, no figure."""
    from datetime import datetime

    from gpubox.targets.cluster.target import fixed_cost

    start = datetime.fromisoformat("2026-11-03T17:32:20+00:00").timestamp()
    got = fixed_cost({"ts": "2026-11-03T17:32:20.000Z"}, {"usd": 0.3975}, start + 3300)
    assert got == {"hours": 0.92, "usd_fixed": 0.36}
    assert (
        fixed_cost(None, {"usd": 0.3975}, start) == fixed_cost({"ts": "2026-11-03T17:32:20Z"}, "unknown", start) == {}
    )


def no_aws(home) -> dict:
    """An environment with no AWS credentials anywhere: the first AWS read stops at no-credentials."""
    none = str(home / "none")
    return {"AWS_CONFIG_FILE": none, "AWS_SHARED_CREDENTIALS_FILE": none, "AWS_EC2_METADATA_DISABLED": "true"}


def test_a_create_of_a_new_name_files_its_cluster_then_plans_it(cli, gpubox_home):
    r = cli(["cluster", "create", "--region", "us-east-1", "--no-gpu", "--json"], **no_aws(gpubox_home))
    ((dep, entry),) = state.load_index()["deployments"].items()
    assert entry == {"app": "cluster", "state": "initialized", "target": "cluster"}
    assert spec.load(dep)["region"] == "us-east-1"  # saved before the plan's first AWS read
    assert r.exit_code == 10 and "no-credentials" in r.stdout, r.stdout


def test_a_tunnel_checks_whose_account_it_reaches_before_it_starts(cli, cluster_index, gpubox_home):
    """With the cluster's settings in the ledger, the tunnel reads the caller's account (to match the ledger's) before
    it starts anything: with no credentials that read is no-credentials."""
    from gpubox.ledger import Ledger

    led = Ledger(state.ledger_path(DEP))
    led.append(
        "header", deployment=DEP, target="cluster", plan_hash="0" * 64, account="123456789012", region="us-east-1"
    )
    for k, v in {"tunnel_port": 4443, "ssm_instance": "i-1", "eks_host": "h"}.items():
        led.append("setting", key=k, value=v)
    r = cli(["cluster", "tunnel", "-d", DEP], **no_aws(gpubox_home))
    assert r.exit_code == 10 and "no-credentials" in r.stderr and "sts get-caller-identity" in r.stderr, r.stderr
