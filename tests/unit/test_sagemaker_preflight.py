import dataclasses

import pytest
from botocore.exceptions import ClientError

from gpubox import state
from gpubox.config import AppConfig, TargetName, UserConfig
from gpubox.detect import Detection
from gpubox.detect.hub import HubMeta
from gpubox.errors import GpuboxError
from gpubox.ship.weights import has_weights, select, weight_formats
from gpubox.targets.base import PlanContext
from gpubox.targets.sagemaker import aws, render
from gpubox.targets.sagemaker.aws import Stack
from gpubox.targets.sagemaker.instance_walk import allowed_by_stack
from gpubox.targets.sagemaker.preflight import alarm_periods_of, choose, count_instances, quota_check, tally
from gpubox.targets.sagemaker.resources import is_gone
from gpubox.targets.sagemaker.target import SageMakerTarget

GLINER2_FILES = [
    (".gitattributes", 1693),
    ("GitHub_new.jpg", 858002),
    ("README.md", 6784),
    ("SKILL.md", 6511),
    ("added_tokens.json", 230),
    ("config.json", 236),
    ("encoder_config/config.json", 823),
    ("image/GLiNER-2-Base-HF-Banner.png", 654344),
    ("image/GitHub.png", 4408751),
    ("model.safetensors", 833938108),
    ("special_tokens_map.json", 2414),
    ("spm.model", 2464616),
    ("tokenizer.json", 8650701),
    ("tokenizer_config.json", 3240),
]  # the Hub listing at f963421


def checks(c6i, g6):
    return {
        "ml.c6i.xlarge": quota_check("ml.c6i.xlarge", "us-east-1", c6i, 0),
        "ml.g6.xlarge": quota_check("ml.g6.xlarge", "us-east-1", g6, 0),
    }


def test_a_live_alarms_periods_are_read_and_a_plain_one_reads_minus_1():
    """Task 0's F2: a FILL alarm (Metrics) gives its EvaluationPeriods; a plain one, from before F2, gives -1."""
    fill = {"EvaluationPeriods": 60, "Metrics": [{"Id": "m1"}, {"Id": "e1"}]}
    assert alarm_periods_of(fill) == 60
    assert alarm_periods_of({"EvaluationPeriods": 15, "MetricName": "ConcurrentRequestsPerCopy"}) == -1
    assert alarm_periods_of({"EvaluationPeriods": 15, "Metrics": []}) == -1


def test_quota_check_shape():
    c = quota_check("ml.c6i.xlarge", "us-east-1", 2, 1)
    assert c == {
        "quota_code": "L-28FF72CA",
        "name": "ml.c6i.xlarge for endpoint usage",
        "needed": 1,
        "available": 1,
        "ok": True,
        "request_url": "https://us-east-1.console.aws.amazon.com/servicequotas/home/services/sagemaker/quotas/L-28FF72CA",
        "raise_to": 2,  # used 1 elsewhere + needed 1
    }


def test_choose_takes_the_first_candidate_with_quota():
    # choose is generic over candidates; the allowlist ships one CPU type now, so c6i and g6 are the two
    both = ["ml.c6i.xlarge", "ml.g6.xlarge"]
    assert choose(both, checks(8, 0), None) == "ml.c6i.xlarge"
    assert choose(both, checks(0, 2), None) == "ml.g6.xlarge"


def test_no_quota_stops_with_every_code_and_link():
    with pytest.raises(GpuboxError) as e:
        choose(["ml.c6i.xlarge", "ml.g6.xlarge"], checks(0, 0), None)
    assert e.value.code == "quota" and "L-28FF72CA" in e.value.cause and "L-D470D954" in e.value.cause
    assert "servicequotas/home/services/sagemaker/quotas/L-D470D954" in e.value.fix
    assert "most endpoint instance types default to 0 in a new AWS account" in e.value.fix  # research change 27


def test_an_explicit_type_never_falls_back():
    with pytest.raises(GpuboxError) as e:
        choose(["ml.c6i.xlarge"], checks(0, 8), "ml.c6i.xlarge")
    assert e.value.code == "quota" and "L-28FF72CA" in e.value.cause


def stack(**params):
    return Stack(
        "gpubox",
        "arn:aws:iam::123456789012:role/gpubox",
        "arn:aws:iam::123456789012:role/gpubox-runtime",
        "gpubox-123456789012-us-east-1",
        "0.10.0-draft",
        parameters=dict(params),
    )


def test_plan_picks_only_types_the_stacks_allowed_instance_types_lets_iam_create():
    """Audit render.0: IAM caps CreateEndpointConfig at the stack's AllowedInstanceTypes, so plan drops the candidates
    it leaves out (an admin narrowed it to g6: plan picks g6, never c6i) and refuses a type none of them is, before
    any read, instead of an apply that stages the weights and makes the Model to be refused AccessDenied. A stack
    without the parameter has no cap."""
    both = ["ml.c6i.xlarge", "ml.g6.xlarge"]
    assert allowed_by_stack(stack(), both) == both
    assert allowed_by_stack(stack(AllowedInstanceTypes=" ml.g6.xlarge"), both) == ["ml.g6.xlarge"]
    with pytest.raises(GpuboxError) as e:
        allowed_by_stack(stack(AllowedInstanceTypes="ml.c6i.xlarge, ml.g6.xlarge"), ["ml.p4d.24xlarge"])
    assert (e.value.cls, e.value.code) == ("preflight", "instance-not-allowed")
    assert "ml.p4d.24xlarge" in e.value.cause and "AllowedInstanceTypes" in e.value.fix
    assert "ml.c6i.xlarge, ml.g6.xlarge" in e.value.fix  # the types it may set instead
    assert "123456789012" not in e.value.cause + e.value.fix


def test_the_stack_cap_is_iams_stringlike_patterns():
    """Decision A: from 0.14.0-draft the caps are StringLike patterns, ml.* by default; an admin narrows them
    (ml.g6.*). gpubox matches them as IAM does (allowlist.stack_allows; test_template holds the two equal), so `[` is
    literal. An older stack's StringEquals reads each item exactly, and so does gpubox (review M5): a pattern there
    is refused at plan, not after the weights are staged."""

    def new(cap: str) -> Stack:
        return dataclasses.replace(stack(AllowedInstanceTypes=cap), version="0.14.0-draft")

    wide = ["ml.c6i.xlarge", "ml.g6.12xlarge", "ml.p5.48xlarge"]
    assert allowed_by_stack(new("ml.*"), wide) == wide
    assert allowed_by_stack(new("ml.c6i.xlarge, ml.g6.*"), wide) == wide[:2]
    with pytest.raises(GpuboxError) as e:
        allowed_by_stack(new("ml.g6.*"), ["ml.p5.48xlarge"])
    assert e.value.code == "instance-not-allowed" and "ml.g6.xlarge" in e.value.fix  # one the pattern allows
    with pytest.raises(GpuboxError):
        allowed_by_stack(new("ml.[gp]6.xlarge"), ["ml.g6.xlarge"])
    old = stack(AllowedInstanceTypes="ml.c6i.xlarge, ml.g6.*")  # 0.10.0-draft: StringEquals
    assert allowed_by_stack(old, wide) == ["ml.c6i.xlarge"]
    for version, like in (("0.13.0-draft", False), ("0.14.0-draft", True), ("0.15.2-draft", True), ("garbage", False)):
        assert aws.caps_are_patterns(dataclasses.replace(old, version=version)) is like, version


def test_plan_refuses_a_stack_that_allows_none_of_its_types_before_any_quota_read():
    """The walk's stack split (instance_walk.InstanceWalk.pick, step 6) comes before its quota reads: plan_deploy runs the walk."""
    from gpubox.targets.sagemaker.instance_walk import InstanceWalk

    reads: list[str] = []
    with pytest.raises(GpuboxError) as e:
        InstanceWalk(["ml.g6.xlarge"], region="us-east-1").pick(
            stack=stack(AllowedInstanceTypes="ml.c6i.xlarge"), quota_of=lambda t: reads.append(t) or {}
        )
    assert e.value.code == "instance-not-allowed" and reads == []


def test_usage_counts_running_and_creating_endpoints():
    """The pure count behind preflight.usage, on DescribeEndpoint and DescribeEndpointConfig shapes."""
    config = {
        "ProductionVariants": [
            {"VariantName": "AllTraffic", "InstanceType": "ml.c6i.xlarge", "InitialInstanceCount": 1}
        ]
    }
    running = {
        "EndpointStatus": "InService",
        "ProductionVariants": [{"VariantName": "AllTraffic", "CurrentInstanceCount": 1, "DesiredInstanceCount": 2}],
    }
    assert count_instances(running, config) == {"ml.c6i.xlarge": 2}  # scaling out counts what it wants
    assert count_instances({"EndpointStatus": "Creating"}, config) == {"ml.c6i.xlarge": 1}  # no variants listed yet
    assert count_instances(running, None) == {}  # its endpoint config is gone: type unknown


def test_usage_counts_each_instance_pool():
    """A variant with instance pools: each pool's instances (DescribeEndpoint's per-pool counts), the ones still
    launching against its first pool, and a Creating endpoint's first instance there too."""
    config = {
        "ProductionVariants": [
            {
                "VariantName": "AllTraffic",
                "InstancePools": [
                    {"InstanceType": "ml.g6.2xlarge", "Priority": 2},
                    {"InstanceType": "ml.g6.xlarge", "Priority": 1},
                ],
                "InitialInstanceCount": 1,
            }
        ]
    }
    pools = [
        {"InstanceType": "ml.g6.xlarge", "CurrentInstanceCount": 0},
        {"InstanceType": "ml.g6.2xlarge", "CurrentInstanceCount": 1},
    ]
    live = {
        "ProductionVariants": [
            {"VariantName": "AllTraffic", "CurrentInstanceCount": 1, "DesiredInstanceCount": 2, "InstancePools": pools}
        ]
    }
    assert count_instances(live, config) == {"ml.g6.xlarge": 1, "ml.g6.2xlarge": 1}
    assert count_instances({"EndpointStatus": "Creating"}, config) == {"ml.g6.xlarge": 1}


HERO_FILES = [
    "added_tokens.json",
    "config.json",
    "encoder_config/config.json",
    "model.safetensors",
    "special_tokens_map.json",
    "spm.model",
    "tokenizer.json",
    "tokenizer_config.json",
]


def test_weights_selection_for_the_hero():
    assert [n for n, _ in select(GLINER2_FILES)] == HERO_FILES


def test_safetensors_win_over_other_weight_formats():
    files = [
        ("config.json", 1),
        ("model.safetensors", 9),
        ("pytorch_model.bin", 9),
        ("tf_model.h5", 9),
        ("onnx/model.onnx", 9),
    ]
    assert [n for n, _ in select(files)] == ["config.json", "model.safetensors"]
    assert [n for n, _ in select([("config.json", 1), ("pytorch_model.bin", 9)])] == [
        "config.json",
        "pytorch_model.bin",
    ]


def test_a_blank_app_selects_custom_on_ray_by_its_instance_type():
    import dataclasses

    from gpubox.targets.prepare import blank_selection

    cfg = AppConfig(
        deployment="my-app-0a1b2c", app="my-app", model="", revision="", template="", target=TargetName.SAGEMAKER
    )
    sel = blank_selection(cfg)
    assert (sel.task, sel.engine, sel.accelerator) == ("custom", "ray", "cpu")
    gpu = blank_selection(dataclasses.replace(cfg, instance_type="ml.g6.xlarge"))
    assert gpu.accelerator == "gpu"


def hero_detection():
    meta = HubMeta(
        repo="fastino/gliner2-base-v1",
        sha="f9634218e53580c56edf0de97ca1a7d3f1c2354e",
        library_name="gliner2",
        pipeline_tag=None,
        architectures=(),
        tags=(),
        gated=False,
        files=tuple(GLINER2_FILES),
    )
    return Detection(meta=meta, task=None, accelerator="cpu")


def test_an_instance_type_off_the_allowlist_is_refused_before_any_render_or_aws_call():
    cfg = AppConfig(
        deployment="my-app-0a1b2c",
        app="my-app",
        model="fastino/gliner2-base-v1",
        revision="main",
        template="gliner2",
        target=TargetName.SAGEMAKER,
        instance_type="ml.inf2.xlarge",  # a type the catalog leaves out, with its reason
    )
    ctx = PlanContext(command="deploy", app=cfg, user=UserConfig(), region="us-east-1", detection=hero_detection())
    with pytest.raises(GpuboxError) as e:
        SageMakerTarget().plan(ctx)
    assert (e.value.cls, e.value.code) == (
        "preflight",
        "instance-not-allowed",
    ) and "no Neuron or Habana engine" in e.value.fix


def err(code, message=""):
    return ClientError({"Error": {"Code": code, "Message": message}}, "DescribeEndpoint")


def test_is_gone_reads_sagemakers_not_found_shape():
    assert is_gone(err("ValidationException", 'Could not find endpoint "arn:aws:sagemaker:us-east-1:1:endpoint/x".'))
    assert is_gone(err("ResourceNotFoundException"))
    assert not is_gone(err("ValidationException", "1 validation error detected"))
    assert not is_gone(err("AccessDeniedException", "not authorized"))


def test_is_gone_reads_describe_training_jobs_not_found():
    """DescribeTrainingJob of a name not made yet (train plan's run-exists read), as AWS answered it (2026-10-19)."""
    gone = ClientError(
        {"Error": {"Code": "ValidationException", "Message": "Requested resource not found."}}, "DescribeTrainingJob"
    )
    assert is_gone(gone)
    assert not is_gone(err("ValidationException", "Requested resource is invalid."))


def test_unreadable_endpoints_are_counted_not_named():
    config = {
        "ProductionVariants": [
            {"VariantName": "AllTraffic", "InstanceType": "ml.c6i.xlarge", "InitialInstanceCount": 1}
        ]
    }
    running = {
        "EndpointName": "someone-elses",
        "EndpointStatus": "InService",
        "ProductionVariants": [{"VariantName": "AllTraffic", "CurrentInstanceCount": 1, "DesiredInstanceCount": 1}],
    }
    counts, unreadable = tally([(running, config), (running, None)])
    assert counts == {"ml.c6i.xlarge": 1} and unreadable == 1


def test_weights_never_stage_onnx_or_export_folders():
    cfg = ("config.json", 1)
    assert [n for n, _ in select([cfg, ("model.onnx", 9)])] == ["config.json"]
    assert [n for n, _ in select([cfg, ("model.onnx", 9), ("pytorch_model.bin", 9)])] == [
        "config.json",
        "pytorch_model.bin",
    ]
    nested = [
        cfg,
        ("onnx/model.onnx", 9),
        ("onnx/config.json", 1),
        ("openvino/m.xml", 1),
        ("encoder/onnx/config.json", 1),
        ("encoder/model.onnx", 9),
        ("model.safetensors", 9),
    ]
    assert [n for n, _ in select(nested)] == ["config.json", "model.safetensors"]


def test_training_leftovers_are_never_staged():
    """Task 13 review M9: TensorBoard runs (a runs/ folder at any depth, and its event files wherever they are) and
    logs, which no engine or pipeline reads; staged, they inflate weights_bytes, which sizes TEI's batch and in-flight
    cap. The T1 fixtures had both (an anserini_run.log, a runs/<date>/events.out.tfevents.* tree). Every weight,
    config and tokenizer file is kept, whatever its folder."""
    keep = [
        "1_Pooling/config.json",
        "chat_template.jinja",
        "config.json",
        "merges.txt",
        "model.safetensors",
        "special_tokens_map.json",
        "sub/runs.json",
        "tokenizer.json",
        "tokenizer.model",
        "vocab.json",
    ]
    leftovers = [
        "anserini_run.log",
        "TRAIN.LOG",
        "runs/Sep16_18-26/events.out.tfevents.1631.host.77.0",
        "runs/Sep16_18-26/1631.0/events.out.tfevents.1631.host.77.1",
        "logs/events.out.tfevents.1.host",
        "checkpoint/Runs/x.json",
    ]
    repo = [(n, 1) for n in keep + leftovers]
    assert [n for n, _ in select(repo)] == keep
    assert [n for n, _ in select(repo, code=False)] == keep


def test_an_engine_model_dir_gets_no_file_the_image_runs_as_code():
    """R53: the vLLM image's hosting library imports model.py from the model dir and its supervisor pip-installs
    requirements.txt (--find-links requirements/), so a vLLM or TEI deployment stages no *.py and no requirements*
    (code=False), under its own prefix, so a Ray app's staging of the same revision (which keeps them) is never served
    to an engine."""
    repo = [
        ("config.json", 1),
        ("model.safetensors", 9),
        ("model.py", 1),
        ("modeling_x.py", 1),
        ("sub/util.PY", 1),
        ("requirements.txt", 1),
        ("Requirements-dev.txt", 1),
        ("requirements/pkg.whl", 1),
        ("tokenizer.json", 1),
    ]
    assert [n for n, _ in select(repo, code=False)] == ["config.json", "model.safetensors", "tokenizer.json"]
    assert "model.py" in [n for n, _ in select(repo)] and "requirements.txt" in [n for n, _ in select(repo)]
    assert render.weights_prefix("org/m", "a" * 40, code=False) == f"weights/org--m/{'a' * 40}-nocode/"
    assert render.weights_prefix("org/m", "a" * 40) == f"weights/org--m/{'a' * 40}/"


def test_nothing_importable_is_staged_with_an_engines_weights():
    """Task 10 review M5 (R53: nor any other file the library loads as code): sourceless bytecode and extension
    modules are code too."""
    from gpubox.ship.weights import is_code

    for name in (
        "__pycache__/model.cpython-312.pyc",
        "ext.so",
        "ext.cpython-312-x86_64-linux-gnu.so",
        "EXT.PYD",
        "lib/x.PyC",
    ):
        assert is_code(name), name
    assert not any(is_code(n) for n in ("model.safetensors", "config.json", "tokenizer.json", "spiece.model"))
    repo = [("config.json", 1), ("model.safetensors", 9), ("model.pyc", 1), ("x.so", 1), ("y.pyd", 1)]
    assert [n for n, _ in select(repo, code=False)] == ["config.json", "model.safetensors"]


def test_weight_selection_ignores_case_and_never_stages_onnx_external_data():
    """Minor 11: Hub file names can be any case; ONNX external tensors (model.onnx_data) follow the .onnx rule."""
    cfg = ("config.json", 1)
    assert [n for n, _ in select([cfg, ("ONNX/Model.safetensors", 9), ("model.safetensors", 9)])] == [
        "config.json",
        "model.safetensors",
    ]
    assert [n for n, _ in select([cfg, ("Encoder/OpenVINO/m.xml", 1), ("CoreML/m.bin", 1), ("Model.ONNX", 9)])] == [
        "config.json"
    ]
    assert [n for n, _ in select([cfg, ("Images/a.bin", 1), ("ASSETS/x.json", 1), ("README.MD", 1)])] == ["config.json"]
    assert [n for n, _ in select([cfg, ("MODEL.BIN", 9), ("Tf_Model.H5", 9), ("MODEL.PT", 9)])] == [
        "MODEL.BIN",
        "config.json",
    ]
    assert [n for n, _ in select([cfg, ("Model.SafeTensors", 9), ("pytorch_model.bin", 9)])] == [
        "Model.SafeTensors",
        "config.json",
    ]
    external = ["model.onnx_data", "model.onnx.data", "MODEL.ONNX_DATA", "model.onnx_data_1", "encoder/Model.Onnx.Data"]
    assert [n for n, _ in select([cfg, ("model.safetensors", 9), *[(n, 9) for n in external]])] == [
        "config.json",
        "model.safetensors",
    ]
    assert has_weights(select([cfg, ("MODEL.BIN", 9)])) and weight_formats([("MODEL.BIN", 1), ("a.PT", 1)]) == [
        ".bin",
        ".pt",
    ]


def test_without_safetensors_exactly_one_pickled_format_is_kept():
    files = [
        ("config.json", 1),
        ("pytorch_model.bin", 9),
        ("tf_model.h5", 9),
        ("flax_model.msgpack", 9),
        ("model.pt", 9),
    ]
    assert [n for n, _ in select(files)] == ["config.json", "pytorch_model.bin"]
    assert [n for n, _ in select([("config.json", 1), ("model.pt", 9), ("model.ckpt", 9)])] == [
        "config.json",
        "model.pt",
    ]
    assert [n for n, _ in select([("config.json", 1), ("model.ckpt", 9), ("tf_model.h5", 9)])] == [
        "config.json",
        "model.ckpt",
    ]


def test_a_model_folder_without_safetensors_keeps_its_own_pickle():
    """Final review F1: the weight format is chosen per model folder (the root, or a folder with its own config.json,
    as a sentence-transformers Dense layer has). A Dense folder holding only a pickle beside root safetensors keeps it,
    so vLLM loads the layer instead of skipping it; the reverse layout keeps the root's pickle. A folder that is no
    model's (no config.json of its own) follows the repo-wide rule, so a second copy of the weights there is never
    staged beside safetensors."""
    root = [("config.json", 1), ("model.safetensors", 9), ("modules.json", 1), ("1_Pooling/config.json", 1)]
    dense = [*root, ("2_Dense/config.json", 1), ("2_Dense/pytorch_model.bin", 9), ("2_Dense/model.pt", 9)]
    kept = [n for n, _ in select(dense, code=False)]
    assert "2_Dense/pytorch_model.bin" in kept and "2_Dense/model.pt" not in kept, kept
    both = [*dense, ("2_Dense/model.safetensors", 9)]
    assert [n for n in [n for n, _ in select(both)] if n.startswith("2_Dense/")] == [
        "2_Dense/config.json",
        "2_Dense/model.safetensors",
    ]
    reverse = [
        ("config.json", 1),
        ("pytorch_model.bin", 9),
        ("2_Dense/config.json", 1),
        ("2_Dense/model.safetensors", 9),
    ]
    assert [n for n, _ in select(reverse)] == [
        "2_Dense/config.json",
        "2_Dense/model.safetensors",
        "config.json",
        "pytorch_model.bin",
    ]
    copy = [("config.json", 1), ("model.safetensors", 9), ("original/params.json", 1), ("original/consolidated.pth", 9)]
    assert [n for n, _ in select(copy)] == ["config.json", "model.safetensors", "original/params.json"]
    # final re-review SEL-RR-2: a Trainer's checkpoint folders (each with its own config.json and pickles) beside
    # root safetensors are training leftovers, as runs/ is, and so is training_args.bin wherever it is
    trained = [("config.json", 1), ("model.safetensors", 9), ("training_args.bin", 1)]
    for folder in ("last-checkpoint", "checkpoint-500", "Checkpoint-1500", "nested/checkpoint-1000"):
        trained += [
            (f"{folder}/config.json", 1),
            (f"{folder}/pytorch_model.bin", 9),
            (f"{folder}/optimizer.pt", 9),
            (f"{folder}/training_args.bin", 1),
        ]
    assert [n for n, _ in select(trained, code=False)] == ["config.json", "model.safetensors"]
    named = [("config.json", 1), ("model.safetensors", 9), ("checkpoints/config.json", 1)]
    assert "checkpoints/config.json" in [n for n, _ in select(named)]  # only the Trainer's own folder names


def test_fit_is_sized_from_the_kept_files():
    kept = select(GLINER2_FILES)
    assert sum(s for _, s in kept) == 833938108 + 236 + 230 + 823 + 2414 + 2464616 + 8650701 + 3240


def test_policy_resource_id_is_one_helper():
    assert render.policy_resource_id("gpubox-my-app-0a1b2c-tt") == "inference-component/gpubox-my-app-0a1b2c"
    assert (
        render.delete_request("scaling-policy", "gpubox-x-wake")["request"]["ResourceId"]
        == "inference-component/gpubox-x"
    )


def test_plan_refuses_a_moved_app_directory(gpubox_home, tmp_path):
    state.put_deployment(
        "my-app-0a1b2c", {"target": "sagemaker", "state": "initialized", "app_dir": str(tmp_path / "old")}
    )
    assert state.indexed_app_dir("my-app-0a1b2c", tmp_path / "old") == tmp_path / "old"
    with pytest.raises(GpuboxError) as e:
        state.indexed_app_dir("my-app-0a1b2c", tmp_path / "new")
    assert e.value.code == "app-dir-moved" and str(tmp_path / "new") in e.value.cause and "gpubox init" in e.value.fix


@pytest.mark.parametrize(
    "files, found",
    [([("config.json", 1), ("model.onnx", 9)], ".onnx"), ([("config.json", 1), ("tf_model.h5", 9)], ".h5")],
)
def test_a_repo_without_stageable_weights_is_refused_before_any_aws_call(files, found):
    cfg = AppConfig(
        deployment="my-app-0a1b2c",
        app="my-app",
        model="fastino/gliner2-base-v1",
        revision="main",
        template="gliner2",
        target=TargetName.SAGEMAKER,
    )
    meta = HubMeta(
        repo=cfg.model,
        sha="f" * 40,
        library_name="gliner2",
        pipeline_tag=None,
        architectures=(),
        tags=(),
        gated=False,
        files=tuple(files),
    )
    ctx = PlanContext(
        command="deploy",
        app=cfg,
        user=UserConfig(),
        region="us-east-1",
        detection=Detection(meta=meta, task=None, accelerator="cpu"),
    )
    with pytest.raises(GpuboxError) as e:
        SageMakerTarget().plan(ctx)
    assert (e.value.cls, e.value.code) == ("preflight", "weights-format-dropped") and found in e.value.cause
    named = next(n for n, _ in files if n.endswith(found))  # one file of the format, the config kept beside it
    assert "model_files" in e.value.fix and f'"*.json", "{named}"' in e.value.fix  # the cause names them too


def test_a_hosting_type_with_no_rate_in_the_region_is_refused_instance_not_offered_before_any_aws_call():
    cfg = AppConfig(
        deployment="my-app-0a1b2c",
        app="my-app",
        model="fastino/gliner2-base-v1",
        revision="main",
        template="gliner2",
        target=TargetName.SAGEMAKER,
        instance_type="ml.g6.xlarge",
    )
    ctx = PlanContext(command="deploy", app=cfg, user=UserConfig(), region="eu-west-1", detection=hero_detection())
    with pytest.raises(GpuboxError) as e:
        SageMakerTarget().plan(ctx)
    assert (e.value.cls, e.value.code) == ("preflight", "instance-not-offered")
    assert "not offered in eu-west-1" in e.value.cause and "deploy in a region that offers ml.g6.xlarge" in e.value.fix


def test_a_type_the_region_lacks_names_the_ones_it_offers_of_the_same_hardware():
    """Cold-start trial, 2026-11-19: the fix said "pick a type offered in <region>" and named none, while the one
    command that lists them is itself refused in a region gpubox has no rates for -- each refusal pointed at the
    other. It names the cheapest few of the same accelerator, and only what it knows: a region with no rates at all
    gets the old wording, because then gpubox knows neither the rates nor the types."""
    from gpubox import instances
    from gpubox.targets.prepare import not_offered, offered_like

    gpu = not_offered("ml.g6.xlarge", "us-west-2")
    named = offered_like("ml.g6.xlarge", "us-west-2")
    assert named and len(named) <= 3 and "ml.g6.xlarge" not in named
    assert all(instances.gpu_count(t) > 0 for t in named), named  # same hardware as the one asked for
    assert all(t in gpu.fix for t in named) and "gpubox recommend" in gpu.fix

    cpu = offered_like("ml.c6i.xlarge", "us-west-2")
    assert cpu and all(instances.gpu_count(t) == 0 for t in cpu), cpu

    unpriced = not_offered("ml.g6.xlarge", "eu-west-1")  # no shipped rates: nothing to name
    assert offered_like("ml.g6.xlarge", "eu-west-1") == []
    assert "pick a type offered in eu-west-1" in unpriced.fix


def test_refusals_over_a_long_candidate_list_name_at_most_three_types():
    """A catalog of ~200 types must not fill the cause or fix: allowed_by_stack and usable shortlist the candidates."""
    from gpubox.instances import Instance
    from gpubox.targets.sagemaker.instance_walk import usable

    many = [f"ml.x{i}.large" for i in range(200)]
    with pytest.raises(GpuboxError) as e:
        allowed_by_stack(stack(AllowedInstanceTypes="ml.c6i.xlarge, ml.g6.xlarge"), many)
    with pytest.raises(GpuboxError) as u:
        usable(many, "us-east-1", named=False, catalog={t: Instance(t, "x86", 4, 8, None, "L-1") for t in many})
    for err in (e.value, u.value):
        assert (err.cause + err.fix).count("ml.x") <= 6  # cause and fix each name at most 3
        assert err.fix.count("ml.x") <= 3 and err.cause.count("ml.x") <= 3


def test_every_fix_text_over_the_generated_catalog_names_at_most_three_types(tmp_path):
    """Task 2's deferred check, now that the shipped catalog is long: each refusal that names catalog types (a stack's
    `others`, select's CPU, GPU and off-list lists, the config, init, train init, plan --instance-type and prepare)
    names at most 3 of them in each list. A made-up name has no close match, so no suggestion adds a list."""
    import re

    from gpubox import engines, instances
    from gpubox.config import load_app
    from gpubox.contracts.select import tei
    from gpubox.errors import UsageError
    from gpubox.scaffold.initializers import TrainInit, init_type
    from gpubox.scaffold.request import InitRequest
    from gpubox.targets.prepare import prepare
    from tests.unit.test_config import GOOD, _write
    from tests.unit.test_select import LLM, pick, repo

    assert len(instances.load()) > 100 and len(instances.training()) > 100  # the check means something
    lists = re.compile(r"ml\.[a-z0-9-]+\.[a-z0-9]+(?:(?:, | or )ml\.[a-z0-9-]+\.[a-z0-9]+)*")
    wide = ",".join(t for t in instances.load() if t != "ml.g6.xlarge")
    texts = []
    for raises in (
        lambda: allowed_by_stack(stack(AllowedInstanceTypes=wide), ["ml.g6.xlarge"]),
        lambda: pick("chat", repo(LLM), instance_type="ml.zz9.huge"),
        lambda: pick("chat", repo(LLM), instance_type="ml.c6i.xlarge"),  # vLLM needs a GPU: a GPU list
        lambda: load_app(_write(tmp_path, GOOD.replace("ml.c6i.xlarge", "ml.zz9.huge"))),
        lambda: prepare(
            PlanContext(
                "deploy",
                AppConfig(
                    deployment="my-app-0a1b2c",
                    app="my-app",
                    model="org/m",
                    revision="r",
                    template="",
                    target=TargetName.SAGEMAKER,
                    instance_type="ml.zz9.huge",
                ),
                UserConfig(),
                "us-east-1",
                None,
            )
        ),
    ):
        with pytest.raises(GpuboxError) as e:
            raises()
        texts += [e.value.cause, e.value.fix]
    caps = engines.TeiCaps.load()
    head = sorted(caps.classifiers("cpu") - caps.classifiers("gpu"))  # data from tei.json, not a model name
    files = repo({"architectures": ["XForSequenceClassification"], "model_type": head[0], "id2label": {"0": "a"}})
    with pytest.raises(GpuboxError) as e:
        tei._tei_classifier(files, "gpu")  # names the CPU types that load it
    texts += [e.value.cause, e.value.fix]
    for usage in (
        lambda: init_type("ml.zz9.huge", "sagemaker"),
        lambda: TrainInit().write(InitRequest(instance_type="ml.zz9.huge")),
    ):
        with pytest.raises(UsageError) as u:
            usage()
        texts.append(str(u.value))
    found = [m.count("ml.") for t in texts for m in lists.findall(t)]
    assert found and max(found) == 3, [t for t in texts if any(m.count("ml.") > 3 for m in lists.findall(t))]
    assert found.count(3) >= 7  # the lists are there, each cut to 3


def test_the_generic_fix_lists_name_only_types_an_engine_runs(tmp_path):
    """Review I2: a fix that lists catalog types for a name gpubox doesn't know names only ones an engine runs
    (instances.picks: an x86 host, a GPU of compute capability 8.0 or more), cheapest first, never the catalog's
    cheapest rows, ml.c7g.xlarge (arm64) and ml.g4dn.xlarge (7.5). Config, init, select, prepare and the stack's
    `others`; plan --instance-type is tests/integration/local/test_cli_core.py's."""
    import re

    from gpubox import instances
    from gpubox.config import load_app
    from gpubox.errors import UsageError
    from gpubox.scaffold.initializers import init_type
    from gpubox.targets.prepare import prepare
    from tests.unit.test_config import GOOD, _write
    from tests.unit.test_select import LLM, pick, repo

    first = {
        acc: next(t for t, i in instances.load().items() if (i.gpu is not None) == (acc == "gpu"))
        for acc in ("cpu", "gpu")
    }
    assert instances.load()[first["cpu"]].arch == "arm64" and not instances.auto(instances.load()[first["gpu"]])
    app = AppConfig(
        deployment="my-app-0a1b2c",
        app="my-app",
        model="org/m",
        revision="r",
        template="",
        target=TargetName.SAGEMAKER,
        instance_type="ml.zz9.huge",
    )
    wide = stack(AllowedInstanceTypes=",".join(t for t in instances.load() if t != "ml.g6.xlarge"))
    texts = []
    for raises in (
        lambda: load_app(_write(tmp_path, GOOD.replace("ml.c6i.xlarge", "ml.zz9.huge"))),
        lambda: pick("chat", repo(LLM), instance_type="ml.zz9.huge"),
        lambda: prepare(PlanContext("deploy", app, UserConfig(), "us-east-1", None)),
        lambda: allowed_by_stack(wide, ["ml.g6.xlarge"]),
    ):
        with pytest.raises(GpuboxError) as e:
            raises()
        texts.append(e.value.cause + " " + e.value.fix)
    with pytest.raises(UsageError) as u:
        init_type("ml.zz9.huge", "sagemaker")
    texts.append(str(u.value))
    picks = instances.picks()
    for text in texts:
        named = [t for t in re.findall(r"ml\.[a-z0-9-]+\.[a-z0-9]+", text) if t != "ml.zz9.huge"]
        assert named and set(named) <= set(picks) and set(first.values()).isdisjoint(named), text
        assert picks[0] in named, text  # the cheapest an engine runs: ml.c6i.xlarge
