import dataclasses

import pytest

from gpubox import state, targets
from gpubox.config import AppConfig, CodeConfig, TargetName, TrainConfig, UserConfig, dump_app, duration_s
from gpubox.detect import Detection
from gpubox.detect.hub import HubMeta
from gpubox.errors import GpuboxError
from gpubox.ledger import Ledger, LedgerState
from gpubox.ship.dataset import Dataset
from gpubox.targets.base import PlanContext
from gpubox.targets.sagemaker import preflight, render, train
from gpubox.targets.sagemaker.aws import Stack
from tests.harness.helpers import echo_data

CFG = AppConfig(
    "tune-0a1b2c",
    "tune",
    "",
    "",
    "",
    TargetName.SAGEMAKER_TRAINING,
    instance_type="ml.c5.xlarge",
    v=3,
    code=CodeConfig(dir="train"),
    train=TrainConfig(),
)
DS = Dataset("d" * 64, (("test.jsonl", 9, "a" * 64), ("train.jsonl", 9, "b" * 64)), "test.jsonl", "a" * 64)
STACK = Stack(
    "gpubox",
    "arn:op",
    "arn:rt",
    "gpubox-123456789012-us-east-1",
    "0.11.0-draft",
    {"TrainInstanceTypes": "ml.c5.xlarge", "TrainMaxRuntimeSeconds": "21600"},
    train_role_arn="arn:aws:iam::123456789012:role/gpubox-train",
)


def with_train(**kw) -> AppConfig:
    return dataclasses.replace(CFG, train=dataclasses.replace(CFG.train or TrainConfig(), **kw))


def entry(cfg=CFG, **kw):
    instance = cfg.instance_type or ""
    env = train.job_env(cfg, revision="", instance=instance, has_deps=True)
    return train.job_entry(
        cfg,
        bucket=STACK.bucket,
        role_arn=STACK.train_role_arn,
        image_uri="img@sha256:" + "0" * 64,
        code_prefix="bundles/models/" + "c" * 64 + "/",
        data_prefix=DS.prefix,
        env=env,
        instance=instance,
        input_bytes=10**9,
        **kw,
    )


def test_the_job_is_isolated_spot_keepalive_zero_and_runs_train_py_as_pid_1():
    e = entry()
    q = e["request"]
    assert e["name"] == q["TrainingJobName"] and e["name"].startswith("gpubox-tune-0a1b2c-") and len(e["name"]) <= 47
    assert q["EnableNetworkIsolation"] is True and q["ResourceConfig"]["KeepAlivePeriodInSeconds"] == 0
    assert q["ResourceConfig"]["InstanceCount"] == 1
    assert q["AlgorithmSpecification"]["ContainerEntrypoint"] == ["python", "/opt/ml/input/data/code/train.py"]
    assert q["EnableManagedSpotTraining"] is True
    assert q["StoppingCondition"] == {"MaxRuntimeInSeconds": 7200, "MaxWaitTimeInSeconds": 14400}
    assert q["OutputDataConfig"] == {
        "S3OutputPath": f"s3://{STACK.bucket}/runs/tune-0a1b2c/",
        "CompressionType": "NONE",
    }
    assert "CheckpointConfig" not in q and "MetricDefinitions" not in q["AlgorithmSpecification"]
    assert {c["ChannelName"] for c in q["InputDataConfig"]} == {"code", "data"}
    env = q["Environment"]
    assert env["PYTHONPATH"] == "/opt/ml/input/data/code/gpubox-deps"
    assert env["GPUBOX_DATA"] == "/opt/ml/input/data/data" and env["GPUBOX_OUT"] == "/opt/ml/model"
    assert env["GPUBOX_TEST"] == "/opt/ml/input/data/data/test.jsonl"
    assert env["HF_HUB_OFFLINE"] == "1"
    render.validate([e])  # botocore's own CreateTrainingJob shape


def test_the_dataset_entry_states_the_request_shapes_task_7_consumes():
    e = train.dataset_entry(CFG, DS, bucket=STACK.bucket)
    r = e["request"]
    assert e["kind"] == "dataset" and r["Prefix"] == DS.prefix and r["Digest"] == DS.digest
    assert r["Files"] == ["test.jsonl", "train.jsonl"]  # relative paths
    assert r["Sizes"] == {"test.jsonl": 9, "train.jsonl": 9}  # rel -> bytes
    assert (r["Test"], r["TestSha256"], r["Dir"]) == ("test.jsonl", "a" * 64, "data")
    assert r["Lease"].endswith(CFG.deployment) and r["Bucket"] == STACK.bucket


def test_the_same_inputs_name_the_same_job_and_a_change_another():
    a, b, c = entry(), entry(), entry(with_train(spot=False))
    assert a["name"] == b["name"] != c["name"]


@pytest.mark.parametrize(
    ("cfg", "code"),
    [
        (with_train(max_runtime_s=21601), "train-runtime-over-cap"),
        (with_train(max_cost_usd=0.01), "train-over-budget"),
        (with_train(max_cost_usd=0.408), "train-over-budget"),  # final review 3: 2h is $0.408, the 120 s stop more
    ],
)
def test_the_caps_refuse_before_any_create(cfg, code):
    with pytest.raises(GpuboxError) as e:
        train.check_caps(STACK, instance="ml.c5.xlarge", cfg=cfg, price_usd=0.204)
    assert e.value.code == code
    if code == "train-runtime-over-cap":  # final review 8: the key gpubox.toml has, as a duration it parses
        assert e.value.fix.startswith("lower [train] max_runtime to 360m or less") and duration_s("360m") == 21600


def test_a_type_the_stack_doesnt_allow_and_an_old_stack_are_refused():
    with pytest.raises(GpuboxError, match="TrainInstanceTypes") as e:
        train.check_caps(STACK, instance="ml.g6.xlarge", cfg=CFG, price_usd=1.127)
    assert e.value.code == "instance-not-allowed" and "one it allows (ml.c5.xlarge)" in e.value.fix
    for cap, ok in (("ml.*", True), ("ml.c5.*, ml.g6.*", True), ("ml.c5.*", False), ("ml.[g]6.xlarge", False)):
        caps = dataclasses.replace(
            STACK, version="0.14.0-draft", parameters={**STACK.parameters, "TrainInstanceTypes": cap}
        )
        if ok:
            train.check_caps(caps, instance="ml.g6.xlarge", cfg=CFG, price_usd=1.127)
        else:
            with pytest.raises(GpuboxError, match="TrainInstanceTypes"):
                train.check_caps(caps, instance="ml.g6.xlarge", cfg=CFG, price_usd=1.127)
    old = dataclasses.replace(STACK, parameters={**STACK.parameters, "TrainInstanceTypes": "ml.*"})  # 0.11: exact
    with pytest.raises(GpuboxError, match="TrainInstanceTypes"):
        train.check_caps(old, instance="ml.g6.xlarge", cfg=CFG, price_usd=1.127)
    with pytest.raises(GpuboxError) as e:
        train.check_caps(
            dataclasses.replace(STACK, version="0.10.0-draft", train_role_arn=""),
            instance="ml.c5.xlarge",
            cfg=CFG,
            price_usd=0.204,
        )
    assert e.value.code == "stack-too-old" and "0.11.0-draft" in e.value.cause


def test_spot_reads_the_spot_quota_and_zero_refuses_in_training_words():
    q = train.quota_of("ml.g6.xlarge", "us-east-1", 0.0, spot=True)
    assert (q["quota_code"], q["ok"]) == ("L-A886A53A", False) and "spot training" in q["name"]
    err = preflight.quota_error([q])
    assert "too little training quota left" in err.cause and "endpoint" not in err.cause + err.fix
    assert "set spot = false in [train]" in err.fix and "[scale]" not in err.fix  # skill check 2026-11-08
    two = preflight.quota_error([{**q, "needed": 2}])
    assert "lower `nodes` in [train]" in two.fix and "[scale]" not in two.fix
    on_demand = train.quota_of("ml.g6.xlarge", "us-east-1", 0.0, spot=False)
    assert "spot = false" not in preflight.quota_error([on_demand]).fix


def test_env_adds_weights_gpus_and_the_users_own_names_after_gpubox_s_and_never_over_them():
    cfg = dataclasses.replace(CFG, model="org/base", instance_type="ml.g6.xlarge", env={"MY_FLAG": "1"})
    env = train.job_env(cfg, revision="r1", instance="ml.g6.xlarge", has_deps=False)
    assert env["GPUBOX_WEIGHTS"] == "/opt/ml/input/data/code/gpubox-weights" and env["GPUBOX_REVISION"] == "r1"
    assert env["GPUBOX_GPUS"] == "1" and env["MY_FLAG"] == "1" and "PYTHONPATH" not in env
    with pytest.raises(ValueError, match="GPUBOX_OUT"):
        train.job_env(
            dataclasses.replace(cfg, env={"GPUBOX_OUT": "x"}), revision="", instance="ml.g6.xlarge", has_deps=False
        )
    assert train.output_prefix("d1", "j1") == "runs/d1/j1/output/model/"


def test_the_on_demand_job_has_no_wait_and_spot_off_and_reads_the_on_demand_quota():
    q = entry(with_train(spot=False))["request"]
    assert q["EnableManagedSpotTraining"] is False and q["StoppingCondition"] == {"MaxRuntimeInSeconds": 7200}
    for instance, code in (("ml.c5.xlarge", "L-E2BB44FE"), ("ml.g6.xlarge", "L-56AE9D73")):
        quota = train.quota_of(instance, "us-east-1", 1.0, spot=False)
        assert (quota["quota_code"], quota["ok"]) == (code, True)
        assert quota["name"] == f"{instance} for training job usage"


def test_a_config_without_train_is_refused_not_asserted():
    with pytest.raises(GpuboxError) as e:
        train.job_env(dataclasses.replace(CFG, train=None), revision="", instance="ml.c5.xlarge", has_deps=False)
    assert e.value.code == "bad-config" and "[train]" in e.value.cause


def test_a_training_run_refuses_endpoint_commands(gpubox_home):
    for command in ("start", "idle", "deploy"):
        with pytest.raises(GpuboxError) as e:
            train.TrainingTarget().plan(
                PlanContext(command=command, app=CFG, user=UserConfig(), region="us-east-1", detection=None)
            )
        assert e.value.code == "not-for-training" and "gpubox train" in e.value.fix
    with pytest.raises(GpuboxError) as e:
        train.TrainingTarget().config_for("invoke", CFG.deployment)
    assert e.value.code == "not-for-training"
    state.put_deployment(
        CFG.deployment, {"target": TargetName.SAGEMAKER_TRAINING, "state": "initialized", "app_dir": ""}
    )
    for command in ("start", "idle", "invoke"):  # the CLI's and the UI's route: the index names the target
        with pytest.raises(GpuboxError) as e:
            targets.config_for(command, CFG.deployment)
        assert e.value.code == "not-for-training" and "gpubox train run" in e.value.fix


def test_train_plans_gpubox_toml_and_stop_and_down_what_is_deployed(gpubox_home, tmp_path):
    app = app_dir(tmp_path)
    (app / "gpubox.toml").write_text(dump_app(CFG))
    assert train.TrainingTarget().config_for("train", CFG.deployment).train == CFG.train
    Ledger(state.ledger_path(CFG.deployment)).append(
        "header",
        deployment=CFG.deployment,
        target=TargetName.SAGEMAKER_TRAINING,
        account="123456789012",
        region="us-east-1",
        plan_hash="0" * 64,
        command="train",
    )
    for command in ("stop", "down"):
        cfg = train.TrainingTarget().config_for(command, CFG.deployment)
        assert (cfg.target, cfg.region, cfg.train) == (TargetName.SAGEMAKER_TRAINING, "us-east-1", TrainConfig())
    assert isinstance(targets.get(TargetName.SAGEMAKER_TRAINING), train.TrainingTarget)


def app_dir(tmp_path, *, script="train.py", data=None):
    """A training app dir the index records: train/<script>, and data/ (echo_data's, or `data`: rel -> bytes)."""
    app = tmp_path / "tune"
    (app / "train").mkdir(parents=True)
    (app / "train" / script).write_text("print('fit')\n")
    if data is None:
        echo_data(app / "data")
    else:
        for rel, body in data.items():
            (app / "data" / rel).parent.mkdir(parents=True, exist_ok=True)
            (app / "data" / rel).write_bytes(body)
    state.put_deployment(
        CFG.deployment, {"target": TargetName.SAGEMAKER_TRAINING, "state": "initialized", "app_dir": str(app)}
    )
    return app


def ctx(cfg=CFG, detection=None):
    return PlanContext("train", cfg, UserConfig(), "us-east-1", detection)


def test_prepare_picks_the_ray_image_by_instance_and_warns_spot(gpubox_home, tmp_path):
    app_dir(tmp_path)
    p = train.prepare(ctx())
    assert (p.instance, p.engine.key, p.deps, p.selected) == ("ml.c5.xlarge", "ray-cpu", None, [])
    assert p.ds.test == "test.jsonl" and "train.py" in p.bundle.files
    assert [w["code"] for w in p.warnings] == ["image-packages", "spot-restarts"]
    # first-user trial 6: with no requirements.txt, the plan says how to learn what the image has
    assert p.warnings[0]["message"].startswith(
        "requirements.txt is missing or lists no packages: train.py gets the image's packages only"
    )
    assert p.warnings[0]["message"].endswith("what it imports that the image lacks")  # trial 13: one rule, as an app's
    gpu = train.prepare(ctx(dataclasses.replace(CFG, instance_type="ml.g6.xlarge")))
    assert gpu.engine.key == "ray-cuda"  # R3: the pinned Ray Serve DLC for the instance, as a deploy picks it
    default = train.prepare(ctx(dataclasses.replace(CFG, instance_type=None)))
    assert default.instance == "ml.c5.xlarge"


def test_a_requirements_file_the_image_fully_provides_says_so(tmp_path):
    """Skill check 2026-11-08: a pin the image has showed "no requirements.txt" and no deps line."""
    import os

    from gpubox.engines import images
    from gpubox.ship import vendor

    eng, code = images.engine("ray-cuda"), CodeConfig(dir="train")
    assert train.no_deps_line(tmp_path, code, eng) == train.IMAGE_PACKAGES  # no requirements.txt
    (tmp_path / "requirements.txt").write_text("# only a comment\n")
    assert train.no_deps_line(tmp_path, code, eng) == train.IMAGE_PACKAGES  # none listed
    (tmp_path / "requirements.txt").write_text("Numpy==2.5.3\n")
    inp, freeze = vendor.find_requirements(tmp_path, code), vendor.engine_freeze(eng)
    assert inp is not None and train.no_deps_line(tmp_path, code, eng) == train.IMAGE_PACKAGES  # no lock yet
    lock = vendor.Lock(
        inp.rel,
        inp.sha256,
        freeze.key,
        freeze.digest,
        freeze.sha256,
        freeze.python,
        freeze.platform,
        (),
        ("numpy==2.5.3", "six==1.0"),
        vendor.index_source(os.environ),
    )
    vendor.write_lock(tmp_path, lock, "")  # as vendor leaves it when the image has everything
    line = train.no_deps_line(tmp_path, code, eng)
    assert line["code"] == "image-provides" and "(numpy==2.5.3): nothing ships" in line["message"], line


def test_a_binary_test_file_warns_that_only_copies_were_checked(gpubox_home, tmp_path):
    app_dir(tmp_path, data={"test.bin": b"\xff\xfe\x00", "train.bin": b"\xff\x00"})
    cfg = with_train(test="test.bin", spot=False)
    assert [w["code"] for w in train.prepare(ctx(cfg)).warnings] == ["image-packages", "overlap-binary"]


def test_a_test_row_repeated_in_the_training_data_is_refused(gpubox_home, tmp_path):
    app_dir(tmp_path, data={"test.jsonl": b'{"id": "a"}\n{"id": "b"}\n', "train.jsonl": b'{"id": "c"}\n{"id": "b"}\n'})
    with pytest.raises(GpuboxError) as e:
        train.prepare(ctx())
    assert e.value.code == "train-test-overlap" and "train.jsonl:2" in e.value.cause
    assert "split by document or user" in e.value.fix


def test_a_code_dir_without_train_py_is_refused(gpubox_home, tmp_path):
    app_dir(tmp_path, script="other.py")
    with pytest.raises(GpuboxError) as e:
        train.prepare(ctx())
    assert e.value.code == "train-script-missing" and "gpubox train init" in e.value.fix


def test_an_env_value_over_512_characters_is_refused_before_any_read(gpubox_home):
    with pytest.raises(GpuboxError) as e:  # no app dir needed: it refuses first
        train.prepare(ctx(dataclasses.replace(CFG, env={"MY_FLAG": "x" * 513})))
    assert e.value.code == "train-env-too-long" and "MY_FLAG" in e.value.cause and "512" in e.value.cause


def test_a_running_last_job_is_refused_and_a_finished_one_is_not():
    for status in ("InProgress", "Stopping"):
        with pytest.raises(GpuboxError) as e:
            train.check_running({"TrainingJobName": "gpubox-tune-0a1b2c-00000001", "TrainingJobStatus": status})
        assert e.value.code == "train-running" and status in e.value.cause and "gpubox stop" in e.value.fix
    for status in (*train.RUN_DONE, "Failed"):
        train.check_running({"TrainingJobName": "gpubox-tune-0a1b2c-00000001", "TrainingJobStatus": status})
    train.check_running(None)  # gone
    train.refuse_running(None, LedgerState())  # no job yet: no AWS read


def test_the_same_exact_run_is_refused_and_a_new_one_is_not():
    with pytest.raises(GpuboxError) as e:
        train.check_new({"TrainingJobName": "gpubox-tune-0a1b2c-00000001", "TrainingJobStatus": "Failed"})
    assert e.value.code == "run-exists" and "gpubox down --purge" in e.value.fix  # final review 2: a plain down keeps
    assert "max_cost_usd" not in e.value.fix and "[train] test, spot or max_runtime" in e.value.fix
    train.check_new(None)


def test_the_last_job_is_the_newest_live_one(gpubox_home):
    led = Ledger(state.ledger_path(CFG.deployment))
    led.append(
        "header",
        deployment=CFG.deployment,
        target=TargetName.SAGEMAKER_TRAINING,
        account="123456789012",
        region="us-east-1",
        plan_hash="0" * 64,
        command="train",
    )
    assert train.last_job(led.replay()) is None
    for job in ("gpubox-tune-0a1b2c-00000001", "gpubox-tune-0a1b2c-00000002"):
        led.append("intent", resource_kind="training-job", name=job)
    assert train.last_job(led.replay()) == "gpubox-tune-0a1b2c-00000002"
    led.append("deleted", resource_kind="training-job", name="gpubox-tune-0a1b2c-00000002")
    assert train.last_job(led.replay()) == "gpubox-tune-0a1b2c-00000001"


HUB = HubMeta(
    repo="org/base",
    sha="b" * 40,
    library_name=None,
    pipeline_tag=None,
    architectures=(),
    tags=(),
    gated=False,
    files=(("config.json", 5), ("model.safetensors", 100), ("README.md", 3)),
    oids=(("config.json", "git-blob:" + "1" * 40), ("model.safetensors", "sha256:" + "2" * 64)),
)


def test_the_run_stages_its_blobs_then_the_data_then_the_job_on_one_code_prefix(gpubox_home, tmp_path):
    app_dir(tmp_path)
    cfg = dataclasses.replace(CFG, model="org/base", revision="b" * 40)
    p = train.prepare(ctx(cfg, Detection(meta=HUB, task=None, accelerator="cpu")))
    reqs = train.requests(cfg, p, bucket=STACK.bucket, role_arn=STACK.train_role_arn)
    assert [r["kind"] for r in reqs] == ["weights", "model-dir", "dataset", "training-job"]
    assert {r["action"] for r in reqs} == {"create"}
    weights, code, data, job = (r["request"] for r in reqs)
    assert weights["Files"] == ["config.json", "model.safetensors"] and weights["Revision"] == "b" * 40
    assert code["Weights"] == weights["Prefix"] and code["Dir"] == "train" and code["Deps"] is None
    channels = {c["ChannelName"]: c["DataSource"]["S3DataSource"]["S3Uri"] for c in job["InputDataConfig"]}
    assert channels == {
        "code": f"s3://{STACK.bucket}/{code['Prefix']}",
        "data": f"s3://{STACK.bucket}/{data['Prefix']}",
    }
    assert job["AlgorithmSpecification"]["TrainingImage"] == p.engine.uri and job["RoleArn"] == STACK.train_role_arn
    assert job["Environment"]["GPUBOX_REVISION"] == "b" * 40 and "PYTHONPATH" not in job["Environment"]
    render.lint(reqs)
    render.validate(reqs)
    assert train.requests(cfg, p, bucket=STACK.bucket, role_arn=STACK.train_role_arn) == reqs  # the same run, again


@pytest.mark.parametrize(
    ("command", "cfg", "code"),
    [
        ("deploy", CFG, "not-for-training"),
        ("deploy", dataclasses.replace(CFG, model="org/base", revision="b" * 40), "not-for-training"),
        (
            "train",
            dataclasses.replace(CFG, target=TargetName.SAGEMAKER, train=None, model="org/base"),
            "not-implemented",
        ),
    ],
)
def test_the_wrong_verb_is_refused_by_the_target_before_any_hub_read(gpubox_home, tmp_path, command, cfg, code):
    """make_plan as the CLI calls it (gpubox plan|deploy, and train plan): a deploy of a training app and a train of an
    endpoint app reach their target's refusal with no Hub read (unit tests can't reach the network at all)."""
    app = app_dir(tmp_path)
    state.put_deployment(cfg.deployment, {"target": cfg.target, "state": "initialized", "app_dir": str(app)})
    with pytest.raises(GpuboxError) as e:
        targets.make_plan(command, cfg, UserConfig(), region="us-east-1", app_dir=app)
    assert e.value.code == code


def test_prepare_refuses_a_training_type_with_no_rate_in_the_region_before_any_aws_call(gpubox_home, tmp_path):
    app_dir(tmp_path)
    with pytest.raises(GpuboxError) as e:
        train.prepare(PlanContext("train", CFG, UserConfig(), "eu-west-1", None))
    assert (e.value.cls, e.value.code) == ("preflight", "instance-not-offered") and "eu-west-1" in e.value.cause


def test_a_run_within_its_caps_says_the_most_it_bills():
    """First-user trial 6: the plan names the most the run bills, so the agent can show it before the approval."""
    w = train.check_caps(STACK, instance="ml.c5.xlarge", cfg=with_train(max_cost_usd=1.0), price_usd=0.204)
    assert w["code"] == "train-max-cost" and w["message"].startswith("the most this run bills: $")
    assert "ml.c5.xlarge for max_runtime " in w["message"] and w["message"].endswith("cap $1.00)")


def test_the_max_cost_warning_and_the_card_round_the_most_a_run_bills_up_alike():
    """A real run: the card said $0.22 and the warning $0.21 for one number; both now round it up, from one place."""
    from gpubox.card.cost import train_max_usd

    w = train.check_caps(STACK, instance="ml.c5.xlarge", cfg=with_train(max_runtime_s=3600), price_usd=0.204)
    assert train_max_usd(0.204, 3600) == 0.22  # 0.2108 at the rate for 1 h and the 120 s stop window
    assert w["message"].startswith("the most this run bills: $0.22 ")


def test_a_run_on_several_instances_launches_torchrun_on_each_and_bills_them_all():
    """Distributed training (spec 2026-11-06 A): [train] nodes = 2 on p4d asks 2 instances, runs gpubox's launcher
    (shipped in the code bundle only past one node), says the node count, and prices and quotas both instances; a
    type without EFA, or a CPU type, is refused; one node is today's job byte for byte."""
    from gpubox import train_launch

    cfg = dataclasses.replace(with_train(nodes=2), instance_type="ml.p4d.24xlarge")
    q = entry(cfg)["request"]
    assert q["ResourceConfig"]["InstanceCount"] == 2 and q["Environment"]["GPUBOX_NODES"] == "2"
    assert q["AlgorithmSpecification"]["ContainerEntrypoint"] == ["python", "/opt/ml/input/data/code/gpubox_launch.py"]
    assert entry()["request"] == entry(with_train(nodes=1))["request"]
    two = train.launch_extra(2)
    assert train.launch_extra(1) is None and two is not None and b"torchrun" in two[train.LAUNCH]
    train.check_nodes("ml.p4d.24xlarge", 2)
    train.check_nodes("ml.c5.xlarge", 1)
    for itype in ("ml.c5.xlarge", "ml.g6.xlarge"):
        with pytest.raises(GpuboxError) as e:
            train.check_nodes(itype, 2)
        assert e.value.code == "train-nodes-need-efa" and itype in e.value.cause
    rate = {"usd": 25.5, "source": "AWS us-east-1 training rate", "as_of": "x"}
    assert train.run_price(rate, 1) is rate
    assert train.run_price(rate, 2) == {
        "usd": 51.0,
        "source": "AWS us-east-1 training rate, x 2 instances",
        "as_of": "x",
    }
    spot = train.run_price(rate, 1, spot=True)  # trial 19: a spot plan's rate says it is the on-demand one
    assert spot == {**rate, "source": "AWS us-east-1 training rate, on-demand; spot bills less"}
    assert train.run_price(rate, 2, spot=True)["source"].endswith("x 2 instances, on-demand; spot bills less")
    assert train.quota_of("ml.p4d.24xlarge", "us-east-1", 1, spot=False, count=2)["ok"] is False
    rec = train.job_record(
        {
            "TrainingJobStatus": "Completed",
            "BillableTimeInSeconds": 100,
            "TrainingTimeInSeconds": 120,
            "ResourceConfig": {"InstanceType": "ml.p4d.24xlarge", "InstanceCount": 2},
        },
        "us-east-1",
    )
    assert (rec["billable_s"], rec["training_s"]) == (200, 240)  # both instances' seconds
    argv = train_launch.torchrun_argv({"current_host": "algo-2", "hosts": ["algo-1", "algo-2"]}, "/c/train.py")
    assert argv == [
        "torchrun",
        "--nnodes=2",
        "--node-rank=1",
        "--master-addr=algo-1",
        "--master-port=29500",
        "--nproc-per-node=gpu",
        "/c/train.py",
    ]


def test_a_run_on_several_nodes_uses_the_image_with_efa():
    """The 2026-11-06 2 x p4d run: ray-cuda has no libfabric or aws-ofi-nccl, so NCCL fell back to TCP; past one GPU
    node a run takes ray-llm, which has both (and ray.train and pyarrow); one node keeps the serving Ray image."""
    assert train.train_engine(True, 2).key == train.EFA_IMAGE == "ray-llm"
    assert train.train_engine(True, 1).key == "ray-cuda" and train.train_engine(False, 1).key == "ray-cpu"
    assert train.train_engine(True, 2).freeze  # vendoring resolves against its measured freeze
