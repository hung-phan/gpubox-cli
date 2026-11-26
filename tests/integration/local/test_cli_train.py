import json

import pytest
from typer.testing import CliRunner

from gpubox import consent, state, targets
from gpubox.cli import app
from gpubox.config import PYARROW, TRAIN_PYARROW, TargetName, load_app
from gpubox.events import validate_doc
from tests.harness.helpers import TRAIN_BUCKET, echo_data, echo_train, seed_training
from tests.harness.stand_in import PlannedTarget, TrainStandIn
from tests.integration.local.test_approve import YES, _approve_on_pty, _flat

runner = CliRunner()
# gpubox in the approving process with the TrainStandIn registered, as the test registers it in its own
TRAIN_CHILD = (
    "import sys; from gpubox import targets; from gpubox.cli import app; from tests.harness.stand_in import TrainStandIn; "
    "targets.register(TrainStandIn()); app(sys.argv[1:], prog_name='gpubox')"
)


def run(home, *args):
    return runner.invoke(app, list(args), env={"HOME": str(home)})


def test_train_init_writes_the_generic_run(gpubox_home, tmp_path):
    r = run(gpubox_home, "train", "init", "--dir", str(tmp_path / "tune"), "--json")
    assert r.exit_code == 0, r.output
    doc = json.loads(r.stdout)
    validate_doc("init", doc)
    cfg = load_app(tmp_path / "tune" / "gpubox.toml")
    assert cfg.code and cfg.train
    assert (cfg.target, cfg.instance_type, cfg.code.dir, cfg.train.spot) == (
        TargetName.SAGEMAKER_TRAINING,
        "ml.c5.xlarge",
        "train",
        True,
    )
    assert doc["edit"] == ["train/train.py", "requirements.txt"] and doc["target"] == TargetName.SAGEMAKER_TRAINING
    assert doc["task"] is None and doc["accelerator"] == "cpu"
    for f in ("train/train.py", "requirements.txt"):
        assert (tmp_path / "tune" / f).is_file(), f
    assert not (tmp_path / "tune" / "examples").exists() and not (tmp_path / "tune" / "data").exists()
    entry = state.get_deployment(doc["deployment"]) or {}
    assert entry["target"] == TargetName.SAGEMAKER_TRAINING


def test_train_init_refuses_no_dir_a_serving_type_and_a_second_init(gpubox_home, tmp_path):
    assert run(gpubox_home, "train", "init").exit_code == 2
    r = run(gpubox_home, "train", "init", "--dir", str(tmp_path / "a"), "--instance-type", "ml.c5d.xlarge")
    assert r.exit_code != 0 and "training" in r.output
    assert run(gpubox_home, "train", "init", "--dir", str(tmp_path / "b")).exit_code == 0
    assert run(gpubox_home, "train", "init", "--dir", str(tmp_path / "b")).exit_code != 0


def test_train_init_on_eks_writes_an_s3_mode_run_that_vendors_pyarrow(gpubox_home, tmp_path):
    d = tmp_path / "tune"
    r = run(
        gpubox_home,
        "train",
        "init",
        "--on",
        "eks",
        "--context",
        "ctx",
        "-n",
        "team-a",
        "--instance-type",
        "p4d.24xlarge",
        "--dir",
        str(d),
        "--json",
    )
    assert r.exit_code == 0, r.output
    doc = json.loads(r.stdout)
    validate_doc("init", doc)
    cfg = load_app(d / "gpubox.toml")
    assert cfg.eks and cfg.train
    assert (cfg.target, cfg.eks.ship, cfg.eks.node_selector, cfg.train.spot, cfg.instance_type) == (
        TargetName.EKS_TRAINING,
        None,
        {"node.kubernetes.io/instance-type": "p4d.24xlarge"},
        False,
        None,
    )
    assert (doc["target"], doc["instance_type"], doc["accelerator"]) == (TargetName.EKS_TRAINING, "p4d.24xlarge", "gpu")
    assert PYARROW not in (d / "requirements.txt").read_text()  # a GPU run's ray-llm image has it
    r = run(
        gpubox_home, "train", "init", "--on", "eks", "--context", "ctx", "-n", "team-a", "--dir", str(tmp_path / "cpu")
    )
    assert r.exit_code == 0 and f"{PYARROW}=={TRAIN_PYARROW}" in (tmp_path / "cpu" / "requirements.txt").read_text()
    for args in (
        ("--dir", str(tmp_path / "a")),
        ("--context", "ctx", "-n", "team-a", "--instance-type", "c5.xlarge", "--dir", str(tmp_path / "b")),
    ):
        r = run(gpubox_home, "train", "init", "--on", "eks", *args)
        assert r.exit_code == 2, r.output
    assert run(gpubox_home, "train", "init", "--on", "bedrock", "--dir", str(tmp_path / "c")).exit_code == 2


@pytest.fixture
def train_stand_in():
    targets.register(TrainStandIn())
    yield
    targets.unregister(TargetName.SAGEMAKER_TRAINING)


def test_train_plan_reads_and_train_run_files_a_plan_gpubox_approve_applies(gpubox_home, tmp_path, train_stand_in):
    """M1c Task 7: `train plan` is plan with the command named; `train run` files the plan (exit 3, needs-approval)
    and never applies it; `gpubox approve --command train` renders it again, shows its card and, on yes, applies it
    on the one apply path (the stand-in: no AWS), which ends at create-training-job."""
    d = tmp_path / "tune"
    r = run(gpubox_home, "train", "init", "--dir", str(d), "--json")
    assert r.exit_code == 0, r.output
    dep = json.loads(r.stdout)["deployment"]
    script = d / "train" / "train.py"
    script.write_text(echo_train(script.read_text()))
    echo_data(d / "data")

    r = run(gpubox_home, "train", "plan", "--dir", str(d), "--json")
    assert r.exit_code == 0, r.output
    doc = json.loads(r.stdout)
    validate_doc("plan", doc)
    assert (doc["command"], doc["target"], doc["app_dir"]) == ("train", TargetName.SAGEMAKER_TRAINING, str(d))
    assert {x["kind"] for x in doc["resources"]} == {"model-dir", "dataset", "training-job"}  # the real render's
    text = run(gpubox_home, "train", "plan", "--dir", str(d))
    assert (
        text.exit_code == 0
        and f"for {dep} ({TargetName.SAGEMAKER_TRAINING}, train): ml.c5.xlarge, $0.204/h" in text.output
    )

    r = run(gpubox_home, "train", "run", "--dir", str(d))
    assert r.exit_code == 3 and f"the train of {dep} waits" in _flat(r.stderr), r.output
    (rec,) = consent.list_pending()
    assert (rec["deployment"], rec["command"], rec["plan_hash"]) == (dep, "train", doc["plan_hash"])

    rc, out = _approve_on_pty(gpubox_home, [YES], "approve", "--command", "train", code=TRAIN_CHILD)
    flat = _flat(out)
    assert rc == 0, out
    assert "this run's compute costs at most $0.42" in flat and "held-out test test.jsonl" in flat, out
    assert (
        f"{dep}: training job started on ml.c5.xlarge (spot); it bills at most $0.42. Follow it: gpubox status -d "
        f"{dep}, gpubox logs -d {dep} --follow; gpubox stop -d {dep} stops it." in flat
    ), out
    assert consent.list_pending() == []  # used up
    r = run(gpubox_home, "events", "-d", dep, "--json")
    last = json.loads(r.stdout.strip().splitlines()[-1])
    assert (last["phase"], last["status"], last["detail"]) == (
        "create-training-job",
        "succeeded",
        {"instance_type": "ml.c5.xlarge"},
    )


def test_an_instance_type_for_a_training_run_is_checked_against_the_training_types(gpubox_home, tmp_path):
    """Controller ruling (Task 7): --instance-type on a training run's plan is one of the training types; anything
    else is instance-not-allowed, naming them. A training type gets past the check to the target's own refusal of an
    endpoint's plan (the real TrainingTarget, before any AWS call)."""
    d = tmp_path / "tune"
    assert run(gpubox_home, "train", "init", "--dir", str(d)).exit_code == 0

    def error(itype: str) -> dict:
        r = run(gpubox_home, "plan", "--dir", str(d), "--instance-type", itype, "--json")
        return json.loads(r.stdout.strip().splitlines()[-1])["error"]

    serving = error("ml.c5d.xlarge")  # a hosting type with no training rate
    assert serving["code"] == "instance-not-allowed" and serving["fix"].startswith("use one of: ml.")
    assert "did you mean ml.c5.xlarge" in serving["fix"]
    assert error("ml.g6.xlarge")["code"] == "not-for-training"


def test_down_purge_is_a_training_runs_and_its_re_render_keeps_it(gpubox_home):
    """M1c Task 10 (R16): --purge on an endpoint's down is a usage error before any plan. A training run's down
    --plan --purge (from the ledger alone, the real TrainingTarget) lists the delete of the run's outputs, and the
    approval's re-render (targets.rerender) keeps it: the same hash. A plain down keeps them, so it hashes apart."""
    state.put_deployment("chat-a1b2c3", {"target": "sagemaker", "state": "serving", "app_dir": ""})
    for args in (("down", "--purge"), ("down", "--plan", "--purge")):
        r = run(gpubox_home, *args, "-d", "chat-a1b2c3")
        assert r.exit_code == 2 and "--purge deletes a training run's outputs" in _flat(r.output), r.output
    dep = "tune-0a1b2c"
    seed_training(dep, jobs=[f"gpubox-{dep}-00000001"])
    r = run(gpubox_home, "down", "--plan", "--purge", "-d", dep, "--json")
    assert r.exit_code == 0, r.output
    doc = json.loads(r.stdout)
    runs = {"kind": "runs", "name": f"s3://{TRAIN_BUCKET}/runs/{dep}/", "action": "delete"}
    assert doc["purge"] is True and runs in doc["resources"]
    assert targets.rerender({"deployment": dep, "command": "down", "plan": doc})["plan_hash"] == doc["plan_hash"]
    plain = json.loads(run(gpubox_home, "down", "--plan", "-d", dep, "--json").stdout)
    assert "purge" not in plain and runs not in plain["resources"] and plain["plan_hash"] != doc["plan_hash"]


@pytest.fixture
def planned_stand_in():
    targets.register(PlannedTarget())
    yield
    targets.unregister("sagemaker")


def test_deploy_from_run_sets_from_run_then_files_the_deploy(gpubox_home, tmp_path, planned_stand_in):
    """M1c Task 11b: deploy --from-run <id> writes from_run into the app's v 3 gpubox.toml (as init --upgrade
    rewrites it), then plans and files the deploy (exit 3). A model ID, --image or a malformed ID is a usage error, and
    a v 2 gpubox.toml is told to upgrade first, with nothing written."""
    d = tmp_path / "serve"
    assert run(gpubox_home, "init", "--blank", "--dir", str(d)).exit_code == 0
    (gpubox_home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\n')
    r = run(gpubox_home, "deploy", "--from-run", "tune-0a1b2c", "--dir", str(d))
    assert r.exit_code == 3 and "waits" in _flat(r.stderr), r.output
    assert load_app(d / "gpubox.toml").from_run == "tune-0a1b2c"
    before = (d / "gpubox.toml").read_bytes()
    for extra in (["org/m"], ["--image", "x"], ["--model", "org/m"]):  # refused before gpubox.toml is written
        assert run(gpubox_home, "deploy", *extra, "--from-run", "other-0a1b2c", "--dir", str(d)).exit_code == 2, extra
        assert (d / "gpubox.toml").read_bytes() == before, extra
    assert run(gpubox_home, "deploy", "--from-run", "not an id", "--dir", str(d)).exit_code == 2
    v2 = (d / "gpubox.toml").read_text().replace("v = 3", "v = 2").replace("warm_window =", "warm =")
    (d / "gpubox.toml").write_text(v2.replace('from_run = "tune-0a1b2c"\n', ""))
    r = run(gpubox_home, "deploy", "--from-run", "tune-0a1b2c", "--dir", str(d))
    assert r.exit_code == 10 and "init --upgrade" in _flat(r.output), r.output
    assert "from_run" not in (d / "gpubox.toml").read_text()


def test_deploy_from_run_keeps_the_comments_in_gpubox_toml(gpubox_home, tmp_path, planned_stand_in):
    """Audit 13: from_run is added above the first table (or replaced in its own line), and every comment stays."""
    d = tmp_path / "serve"
    assert run(gpubox_home, "init", "--blank", "--dir", str(d)).exit_code == 0
    (gpubox_home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\n')
    f = d / "gpubox.toml"
    lines = [x for x in f.read_text().splitlines() if not x.startswith("from_run")]
    # a comment above the top keys, one on a key, one above the first table, one inside it
    first = next(i for i, x in enumerate(lines) if x.startswith("["))
    lines.insert(first, "# my own note above the first table")
    lines[0:0] = ["# top-of-file note"]
    f.write_text("\n".join(lines) + "\n")
    comments = [x for x in f.read_text().splitlines() if x.lstrip().startswith("#")]
    assert comments
    assert run(gpubox_home, "deploy", "--from-run", "tune-0a1b2c", "--dir", str(d)).exit_code == 3
    after = f.read_text().splitlines()
    assert load_app(f).from_run == "tune-0a1b2c" and after.count('from_run = "tune-0a1b2c"') == 1
    assert [x for x in after if x.lstrip().startswith("#")] == comments
    assert after.index('from_run = "tune-0a1b2c"') < next(i for i, x in enumerate(after) if x.startswith("["))
    assert run(gpubox_home, "deploy", "--from-run", "tune-0d4e5f", "--dir", str(d)).exit_code == 3
    again = f.read_text().splitlines()
    assert load_app(f).from_run == "tune-0d4e5f" and again.count('from_run = "tune-0d4e5f"') == 1
    assert [x for x in again if x.lstrip().startswith("#")] == comments and len(again) == len(after)


def test_deploy_from_run_with_a_bracket_line_in_a_string_before_the_first_table(
    gpubox_home, tmp_path, planned_stand_in
):
    """The key is never lost inside a multi-line string: the written file's from_run is the id."""
    d = tmp_path / "serve"
    assert run(gpubox_home, "init", "--blank", "--dir", str(d)).exit_code == 0
    (gpubox_home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\n')
    f = d / "gpubox.toml"
    lines = [x for x in f.read_text().splitlines() if not x.startswith("from_run")]
    at = lines.index('revision = ""')
    lines[at : at + 1] = ['revision = """', "[not a table]", '"""']
    f.write_text("\n".join(lines) + "\n")
    run(gpubox_home, "deploy", "--from-run", "tune-0a1b2c", "--dir", str(d))
    assert load_app(f).from_run == "tune-0a1b2c"


def test_recommend_on_a_training_run_is_not_for_training(gpubox_home, tmp_path):
    d = tmp_path / "tune"
    assert run(gpubox_home, "train", "init", "--dir", str(d)).exit_code == 0
    r = run(gpubox_home, "recommend", "--dir", str(d), "--json")
    err = json.loads(r.stdout.strip().splitlines()[-1])["error"]
    assert err["code"] == "not-for-training" and "gpubox train run" in err["fix"]
