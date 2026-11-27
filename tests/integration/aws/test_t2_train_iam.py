"""T2: the operator role's CreateTrainingJob bounds bite on gpubox's own request (S2 again, over train.job_entry's
body), and its reads of the shared training log group are gpubox-* streams only (R18). As the operator, each request
differs from what `gpubox train run` sends in one field (network isolation off, the stack's runtime cap + 1, a type off
TrainInstanceTypes, KeepAlive left out, no gpubox:app tag), and IAM refuses each before anything is made, so nothing
is (`leftovers == []`); the request itself is created in test_t2_train_cli.py. GetLogEvents on a made-up stream of
/aws/sagemaker/TrainingJobs: another team's is AccessDeniedException, a gpubox-* one ResourceNotFoundException
(allowed, and nothing is there), as test_t2_scaling_iam.py reads the endpoints' groups. Cost: $0 (denials are free)."""

import copy

import pytest
from botocore.exceptions import ClientError

from gpubox import instances
from gpubox.config import AppConfig, TargetName, TrainConfig
from gpubox.engines import images
from gpubox.ship import model_dir
from gpubox.targets.sagemaker import teardown, train
from gpubox.targets.sagemaker.aws import read_stack
from tests.integration.aws import t2 as harness
from tests.reaper import reap

pytestmark = pytest.mark.aws
OFF_LIST = "ml.c5.2xlarge"  # a training type TrainInstanceTypes leaves out


def _variants(good: dict, cap: int) -> dict[str, dict]:
    """label -> `good` with one field changed, each under a name of its own (an allowed one would be a real job, which
    t2.reap stops and deletes)."""

    def over_cap(r: dict) -> None:
        r["StoppingCondition"] = {"MaxRuntimeInSeconds": cap + 1, "MaxWaitTimeInSeconds": 2 * (cap + 1)}

    def no_app_tag(r: dict) -> None:
        r["Tags"] = [t for t in r["Tags"] if t["Key"] != "gpubox:app"]

    changes = {
        "isolation_off": lambda r: r.update(EnableNetworkIsolation=False),
        "runtime_over_cap": over_cap,
        "instance_off_list": lambda r: r["ResourceConfig"].update(InstanceType=OFF_LIST),
        "keepalive_absent": lambda r: r["ResourceConfig"].pop("KeepAlivePeriodInSeconds"),
        "no_app_tag": no_app_tag,
    }
    out = {}
    for i, (label, change) in enumerate(changes.items()):
        r = copy.deepcopy(good)
        r["TrainingJobName"] = f"{good['TrainingJobName'][:-8]}{i:08x}"  # gpubox-<id>-<hash8>, as a job's own
        change(r)
        out[label] = r
    return out


def test_the_operator_refuses_a_training_job_off_its_bounds_and_another_teams_log_stream(t2):
    dep = harness.run_id("train-iam")
    made: list[str] = []  # jobs IAM let through: no_app_tag's has no test tag, so only its name finds it
    try:
        stack = read_stack(t2.admin, "gpubox", harness.REGION)
        itype = instances.DEFAULT_TRAINING
        cfg = AppConfig(
            deployment=dep,
            app=f"test-{dep}",
            model="",
            revision="",
            template="",
            target=TargetName.SAGEMAKER_TRAINING,
            instance_type=itype,
            train=TrainConfig(),
        )
        good = train.job_entry(
            cfg,
            bucket=stack.bucket,
            role_arn=stack.train_role_arn,
            image_uri=images.in_region(images.variant("ray", "cpu"), harness.REGION).uri,
            code_prefix=model_dir.prefix("0" * 64),  # made up: a refused request reads nothing
            data_prefix=f"datasets/{'0' * 64}/",
            env=train.job_env(cfg, revision="", instance=itype, has_deps=False),
            instance=itype,
            input_bytes=0,
        )["request"]
        assert OFF_LIST not in stack.parameters["TrainInstanceTypes"].split(","), stack.parameters
        op = harness.operator(dep)
        codes = {}
        for label, req in _variants(good, int(stack.parameters["TrainMaxRuntimeSeconds"])).items():
            try:
                op.client("sagemaker").create_training_job(**req)
                made.append(req["TrainingJobName"])
                codes[label] = "allowed"
            except ClientError as e:
                codes[label] = e.response["Error"]["Code"]
        assert codes == dict.fromkeys(codes, "AccessDeniedException"), (codes, made)  # `made`: reaped in finally
        for stream, code in (
            (f"theirs-{dep}/algo-1-1700000000", "AccessDeniedException"),
            (f"gpubox-{dep}-00000000/algo-1-1700000000", "ResourceNotFoundException"),
        ):
            with pytest.raises(ClientError) as raised:
                op.client("logs").get_log_events(logGroupName=train.LOG_GROUP, logStreamName=stream, limit=1)
            assert raised.value.response["Error"]["Code"] == code, (stream, raised.value.response["Error"])
        assert t2.leftovers(dep) == []  # refusal-only: nothing was made
    finally:
        jobs = [{"kind": "training-job", "name": n, "arn": n} for n in made]
        jobs += [{"kind": "trial-component", "name": n + reap.TRIAL_COMPONENT_SUFFIX, "arn": ""} for n in made]
        left = [reap.reap(t2.admin, jobs, apply=True), t2.reap(dep)]  # by name: a job with no gpubox:app tag too
        assert left == [[], []], left


def test_a_job_s_streams_in_a_missing_group_are_nothing_to_delete(t2):
    """down's stream delete in an account where no training job ever ran (no /aws/sagemaker/TrainingJobs group yet):
    DescribeLogStreams' ResourceNotFoundException is nothing to do. The shared group exists in the test account, so
    the admin names one that doesn't (the operator may read only the shared one)."""
    group = f"/aws/sagemaker/{harness.run_id('test-nogroup')}"
    req = {"request": {"logGroupName": group, "logStreamNamePrefix": "gpubox-x/"}}
    assert teardown.delete_streams(t2.admin, req) is False
