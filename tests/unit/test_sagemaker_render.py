import copy
import dataclasses
import re
from typing import Any

import pytest

from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.targets.sagemaker.render import (
    SECRET_ENV,
    SECRET_VALUE,
    WAKE_POLICY_ARN,
    Inputs,
    Live,
    ResourceNames,
    deploy_requests,
    lint,
    reconcile,
    validate,
)

DEP = "gliner2-base-v1-3fa9c2"
SHA = "f9634218e53580c56edf0de97ca1a7d3f1c2354e"
ROLE = "arn:aws:iam::123456789012:role/gpubox-runtime"


def inputs(**kw) -> Inputs:
    base: dict[str, Any] = {
        "deployment": DEP,
        "app": "test-run",
        "model": "fastino/gliner2-base-v1",
        "revision": SHA,
        "instance_type": "ml.c6i.xlarge",
        "engine": images.for_instance("ml.c6i.xlarge"),
        "bucket": "gpubox-123456789012-us-east-1",
        "runtime_role_arn": ROLE,
        "weights_files": ("config.json", "model.safetensors"),
        "bundle_sha256": "ab" * 32,
        "bundle_files": ("config.yaml", "deployment.py"),
    }
    return Inputs(**{**base, **kw})


def kinds(reqs):
    return [(r["kind"], r["action"]) for r in reqs]


def test_requests_validate_against_the_botocore_models():
    reqs = deploy_requests(inputs(wake="traffic"))  # the traffic wake path: the wake policy and its alarm
    validate(reqs)
    lint(reqs)
    assert kinds(reqs) == [
        ("weights", "create"),
        ("bundle", "create"),
        ("model", "create"),
        ("endpoint-config", "create"),
        ("endpoint", "create"),
        ("inference-component", "create"),
        ("scalable-target", "create"),
        ("scaling-policy", "create"),
        ("scaling-policy", "create"),
        ("alarm", "create"),
        ("scalable-target", "update"),  # the hold through the idle tail (render.tail_hold, 2026-10-17)
        ("scalable-target", "update"),
        ("scheduled-action", "update"),
    ]
    # wake = "start" (P6 design 3.6): no wake path
    assert kinds(deploy_requests(inputs())) == kinds(reqs)[:-5] + kinds(reqs)[-3:]


def test_names_fit_and_are_content_addressed():
    reqs = deploy_requests(inputs())
    by = {r["kind"]: r for r in reqs}
    assert by["endpoint"]["name"] == by["inference-component"]["name"] == f"gpubox-{DEP}"
    assert re.fullmatch(rf"gpubox-{DEP}-[0-9a-f]{{8}}", by["model"]["name"])
    assert re.fullmatch(rf"gpubox-{DEP}-[0-9a-f]{{8}}", by["endpoint-config"]["name"])
    assert all(len(r["name"]) <= 63 for r in reqs if r["api"].startswith("sagemaker:"))
    assert deploy_requests(inputs())[2]["name"] == by["model"]["name"]  # stable
    assert deploy_requests(inputs(bundle_sha256="cd" * 32))[2]["name"] != by["model"]["name"]  # code changes the Model
    assert deploy_requests(inputs(app="other"))[2]["name"] == by["model"]["name"]  # tags don't
    assert deploy_requests(inputs(instance_type="ml.g6.xlarge"))[3]["name"] != by["endpoint-config"]["name"]


def test_endpoint_metrics_are_on_by_default_and_metrics_detailed_false_sends_both_off():
    """Spec 2026-11-09: every endpoint config sends MetricsConfig with enhanced metrics and detailed observability on,
    a Ray app's too; [metrics] detailed = false (Inputs.metrics) sends both as false, never left out (SageMaker's
    default for a new config is detailed on). Either is in the config's name, so a change is a new endpoint config."""
    from gpubox.targets.sagemaker.render import METRICS_CONFIG, METRICS_OFF
    from tests.unit.test_render_engines import engine_inputs, get

    assert METRICS_CONFIG == {
        "EnableEnhancedMetrics": True,
        "EnableDetailedObservability": True,
        "MetricPublishFrequencyInSeconds": 60,
    }
    assert METRICS_OFF == {"EnableEnhancedMetrics": False, "EnableDetailedObservability": False}
    rendered = deploy_requests(engine_inputs("vllm"))
    validate(rendered)  # botocore's model takes it
    on = get(rendered, "endpoint-config")
    assert on["MetricsConfig"] == METRICS_CONFIG
    turned_off = deploy_requests(dataclasses.replace(engine_inputs("vllm"), metrics=False))
    validate(turned_off)
    off = get(turned_off, "endpoint-config")
    assert off["MetricsConfig"] == METRICS_OFF and on["EndpointConfigName"] != off["EndpointConfigName"]
    assert get(turned_off, "endpoint")["EndpointConfigName"] == off["EndpointConfigName"]
    assert get(deploy_requests(inputs()), "endpoint-config")["MetricsConfig"] == METRICS_CONFIG  # a Ray app's too


def test_log_retention_makes_both_log_groups_tagged_before_the_endpoint_config():
    """[logs] retention_days (Inputs.log_retention_days): the endpoint's and the IC's groups, CreateLogGroup with the
    deployment's tags and the retention in the entry (hashed), before the endpoint config; None renders none (a stack
    before LOGS_MIN_VERSION). reconcile marks a live group `none` at the same retention and `update` at another."""
    from gpubox import ids

    plain = deploy_requests(inputs())
    assert not [r for r in plain if r["kind"] == "log-group"]
    reqs = deploy_requests(dataclasses.replace(inputs(), log_retention_days=7))
    validate(reqs)
    lint(reqs)
    groups = [r for r in reqs if r["kind"] == "log-group"]
    assert [r["name"] for r in groups] == list(ResourceNames.of(inputs().deployment).log_groups)
    tags = {t["Key"]: t["Value"] for t in ids.aws_tags(inputs().app, inputs().deployment)}
    for r in groups:
        assert r["api"] == "logs:CreateLogGroup" and r["action"] == "create" and r["retention_days"] == 7
        assert r["request"] == {"logGroupName": r["name"], "tags": tags}
    kinds = [r["kind"] for r in reqs]
    assert kinds.index("model") < kinds.index("log-group") < kinds.index("endpoint-config")
    config = next(r for r in reqs if r["kind"] == "endpoint-config")["name"]
    endpoint, ic = ResourceNames.of(inputs().deployment).log_groups
    live = Live(
        endpoint_configs={config},
        endpoint_config=config,
        endpoint_status="InService",
        log_retention={endpoint: 7, ic: None},
    )
    marks = {r["name"]: r["action"] for r in reconcile(reqs, live) if r["kind"] == "log-group"}
    assert marks == {endpoint: "none", ic: "update"}  # SageMaker's own group never expires: its retention is put


def test_detailed_observability_off_is_one_stable_name_so_an_unchanged_plan_changes_no_endpoint():
    """C1's fix keeps reconcile consistent: METRICS_OFF is in the endpoint config's body before its name is hashed, so
    the same inputs render the same name every time, the endpoint request names it, and a plan against the endpoint
    that name made is no endpoint replace: its endpoint config and endpoint are kept (`none`)."""
    from tests.unit.test_render_engines import engine_inputs

    first, again = deploy_requests(engine_inputs("vllm")), deploy_requests(engine_inputs("vllm"))
    by = {r["kind"]: r for r in first}
    name = by["endpoint-config"]["name"]
    config, endpoint = by["endpoint-config"]["request"], by["endpoint"]["request"]
    assert name == config["EndpointConfigName"] == endpoint["EndpointConfigName"]
    assert name == {r["kind"]: r for r in again}["endpoint-config"]["name"]
    live = Live(endpoint_configs={name}, endpoint_config=name, endpoint_status="InService")
    kept = {r["kind"]: r["action"] for r in reconcile(first, live)}
    assert (kept["endpoint-config"], kept["endpoint"]) == ("none", "none")


def test_the_bundle_request_names_each_file_s_sha256():
    """Task 17: consent diffs the code by file against the deployed plan's bundle request, so the request (and with
    it the plan hash) carries {path: sha256}; without per-file hashes it carries an empty map."""
    files = (("config.yaml", "1" * 64), ("deployment.py", "2" * 64))
    (bundle,) = [r for r in deploy_requests(inputs(bundle_file_sha256=files)) if r["kind"] == "bundle"]
    assert bundle["request"]["FileSha256"] == {"config.yaml": "1" * 64, "deployment.py": "2" * 64}
    assert list(bundle["request"]) == ["Bucket", "Key", "Sha256", "Files", "FileSha256", "Lease"]
    (bare,) = [r for r in deploy_requests(inputs()) if r["kind"] == "bundle"]
    assert bare["request"]["FileSha256"] == {}


def test_the_hero_container_mounts_staged_weights_and_the_bundle():
    model = deploy_requests(inputs())[2]["request"]
    c = model["PrimaryContainer"]
    assert c["Image"] == images.for_instance("ml.c6i.xlarge").uri and "@sha256:" in c["Image"]
    assert c["Environment"] == {
        "GPUBOX_MODEL_ID": "fastino/gliner2-base-v1",
        "GPUBOX_REVISION": SHA,
        "GPUBOX_WEIGHTS": "/opt/ml/additional-model-data-sources/weights",
        "GPUBOX_CPUS": "2",  # CPU_IC's reserved cores: the replica's num_cpus and torch's threads (PS4)
        "RAY_prestart_worker_first_driver": "0",  # research change 17
        "RAYSERVE_BACKEND_TIMEOUT": "58",  # R68: the adapter's own 504 two seconds inside SageMaker's 60 s
    }
    assert c["ModelDataSource"]["S3DataSource"]["S3Uri"].endswith(f"bundles/{'ab' * 32}.tar.gz")
    assert (
        c["AdditionalModelDataSources"][0]["S3DataSource"]["S3Uri"]
        == f"s3://gpubox-123456789012-us-east-1/weights/fastino--gliner2-base-v1/{SHA}/"
    )
    assert model["ExecutionRoleArn"] == ROLE


def test_a_runs_output_rides_the_one_prefix_as_gpubox_run_and_nothing_else_changes():
    """M1c Task 11b (R15, R19): deploy --from-run's run is one more source of the one prefix. Its model-dir request
    names the run's output prefix and each file's ETag (the apply copies only those bytes), and the app reads it at
    GPUBOX_RUN. Without a run, neither appears."""
    run = "runs/tune-0a1b2c/gpubox-tune-0a1b2c-0a1b2c3d/output/model/"
    plain = deploy_requests(inputs(one_prefix="cd" * 32))
    ran = deploy_requests(inputs(one_prefix="cd" * 32, run_prefix=run, run_files=(("a.bin", '"e1"'),)))
    (md, env), (plain_md, plain_env) = (
        (
            next(r for r in reqs if r["kind"] == "model-dir")["request"],
            next(r for r in reqs if r["kind"] == "model")["request"]["PrimaryContainer"]["Environment"],
        )
        for reqs in (ran, plain)
    )
    assert (md["Run"], md["RunFiles"], env["GPUBOX_RUN"]) == (run, [["a.bin", '"e1"']], "/opt/ml/model/gpubox-run")
    assert {"Run", "RunFiles"}.isdisjoint(plain_md) and "GPUBOX_RUN" not in plain_env
    assert {k: v for k, v in md.items() if k not in {"Run", "RunFiles"}} == plain_md


def test_a_gpu_copy_runs_ray_cuda_on_its_ami_and_is_told_its_gpu():
    """Every app's GPU path (human, 2026-10-13: one generic app; the instance family picks the engine): Ray CUDA with
    gpu-3-1 (M0 (e)), the M0 GPU IC shape, and GPUBOX_GPUS so the app's Ray replica asks for the GPU."""
    reqs = deploy_requests(inputs(instance_type="ml.g6.xlarge", engine=images.for_instance("ml.g6.xlarge")))
    validate(reqs)
    lint(reqs)
    by = {r["kind"]: r["request"] for r in reqs}
    c = by["model"]["PrimaryContainer"]
    assert c["Image"] == images.engine("ray-cuda").uri and c["Environment"]["GPUBOX_GPUS"] == "1"
    variant = by["endpoint-config"]["ProductionVariants"][0]
    assert variant["InferenceAmiVersion"] == "al2-ami-sagemaker-inference-gpu-3-1"
    assert by["inference-component"]["Specification"]["ComputeResourceRequirements"] == {
        "NumberOfCpuCoresRequired": 1,
        "MinMemoryRequiredInMb": 512,
        "NumberOfAcceleratorDevicesRequired": 1,
    }


def test_a_ray_container_gets_its_cores_the_adapter_timeout_and_plans_env():
    """PS4 and R68: GPUBOX_CPUS is the IC's reserved cores (a GPU copy's GPU_IC holds 1), RAYSERVE_BACKEND_TIMEOUT 58,
    and plan's own env (GPUBOX_BATCH) is merged last."""
    env = get(deploy_requests(inputs(env={"GPUBOX_BATCH": "8"})), "model")["PrimaryContainer"]["Environment"]
    assert env["GPUBOX_CPUS"] == "2" and env["RAYSERVE_BACKEND_TIMEOUT"] == "58" and env["GPUBOX_BATCH"] == "8"
    gpu = inputs(instance_type="ml.g6.xlarge", engine=images.for_instance("ml.g6.xlarge"))
    assert get(deploy_requests(gpu), "model")["PrimaryContainer"]["Environment"]["GPUBOX_CPUS"] == "1"


def test_an_isolated_ray_app_is_told_the_hub_is_unreachable():
    """Task 16: a network-isolated Ray container has no egress, so the Hub library is told so (HF_HUB_OFFLINE=1) and
    never waits on a connection that can't open; an app with the network keeps the library's default."""
    iso = deploy_requests(inputs(isolated=True))
    env = next(r for r in iso if r["kind"] == "model")["request"]["PrimaryContainer"]["Environment"]
    assert env["HF_HUB_OFFLINE"] == "1"
    open_ = deploy_requests(inputs())
    assert "HF_HUB_OFFLINE" not in get(open_, "model")["PrimaryContainer"]["Environment"]


def get(reqs: list[dict], kind: str) -> dict:
    return next(r["request"] for r in reqs if r["kind"] == kind)


def test_cpu_ic_reserves_the_m0_shape_and_scales_to_zero():
    by = {(r["kind"], r["name"]): r for r in deploy_requests(inputs(wake="traffic")) if not r.get("step")}
    n = ResourceNames.of(DEP)
    assert ("alarm", n.alarm) not in {(r["kind"], r["name"]) for r in deploy_requests(inputs())}  # wake = "start"
    ic = by["inference-component", n.ic]["request"]
    assert ic["Specification"]["ComputeResourceRequirements"] == {
        "NumberOfCpuCoresRequired": 2,
        "MinMemoryRequiredInMb": 4096,
    }
    # No IC caches (spike K2: the cache breaks a one-copy update in place). This v1 bundle has
    # AdditionalModelDataSources, where SageMaker refuses caching (Task 8), so no block is sent at all
    model = next(r for (kind, _), r in by.items() if kind == "model")["request"]["PrimaryContainer"]
    assert "AdditionalModelDataSources" in model and "DataCacheConfig" not in ic["Specification"]
    target = by["scalable-target", n.resource_id]["request"]
    assert (target["MinCapacity"], target["MaxCapacity"]) == (0, 1)
    assert by["alarm", n.alarm]["request"]["AlarmActions"] == [WAKE_POLICY_ARN]
    variant = by["endpoint-config", deploy_requests(inputs())[3]["name"]]["request"]["ProductionVariants"][0]
    assert variant["ManagedInstanceScaling"]["MinInstanceCount"] == 0 and "InferenceAmiVersion" not in variant


def test_every_create_is_tagged():
    for r in deploy_requests(inputs()):
        if r["kind"] in {"weights", "bundle", "scaling-policy"} or r["action"] != "create":  # updates carry none
            continue
        tags = r["request"]["Tags"]
        keys = set(tags) if isinstance(tags, dict) else {t["Key"] for t in tags}
        assert keys == {"gpubox:app", "gpubox:deployment", "gpubox:version"}, r["kind"]


def test_linter_rejects_gpu_without_ami_and_secrets_in_env():
    reqs = deploy_requests(inputs())
    cfg = next(r for r in reqs if r["kind"] == "endpoint-config")
    cfg["request"]["ProductionVariants"][0]["InstanceType"] = "ml.g6.xlarge"
    with pytest.raises(GpuboxError) as e:
        lint(reqs)
    assert e.value.code == "lint" and "InferenceAmiVersion" in e.value.cause
    reqs = deploy_requests(inputs())
    model = next(r for r in reqs if r["kind"] == "model")
    model["request"]["PrimaryContainer"]["Environment"]["HF_TOKEN"] = "x"
    with pytest.raises(GpuboxError) as e:
        lint(reqs)
    assert "HF_TOKEN" in e.value.cause
    reqs = deploy_requests(inputs())
    model = next(r for r in reqs if r["kind"] == "model")
    model["request"]["PrimaryContainer"]["Environment"]["NOTE"] = "AKIA" + "A" * 16
    with pytest.raises(GpuboxError):
        lint(reqs)
    # CreateInferenceComponent has no tag condition in bootstrap.yaml, so only the linter stops an untagged IC, which
    # ChangeOnlyOwnNamedTagged then couldn't delete and the reaper's tag sweep would miss.
    reqs = deploy_requests(inputs())
    ic = next(r for r in reqs if r["kind"] == "inference-component")
    del ic["request"]["Tags"]
    with pytest.raises(GpuboxError) as e:
        lint(reqs)
    assert e.value.code == "lint" and "missing gpubox tags" in e.value.cause
    reqs = deploy_requests(inputs())
    tgt = next(r for r in reqs if r["kind"] == "scalable-target")
    tgt["request"]["Tags"].pop("gpubox:deployment")
    with pytest.raises(GpuboxError) as e:
        lint(reqs)
    assert e.value.code == "lint" and "missing gpubox tags" in e.value.cause
    reqs = deploy_requests(inputs())
    next(r for r in reqs if r["kind"] == "model")["name"] = "other-x"
    with pytest.raises(GpuboxError) as e:
        lint(reqs)
    assert e.value.code == "lint" and "isn't a gpubox-* name" in e.value.cause


def test_malformed_requests_fail_validation():
    reqs = deploy_requests(inputs())
    reqs[5]["request"]["RuntimeConfig"]["CopyCount"] = "one"
    with pytest.raises(ValueError, match="malformed"):
        validate(reqs)


def serving_traffic(reqs, **kw) -> Live:
    """A traffic deploy's `reqs` all live: the endpoint on their config, the IC InService on their Model, its scaling."""
    by, n = {r["kind"]: r for r in reqs}, ResourceNames.of(DEP)
    scaling = {
        ("scalable-target", n.resource_id),
        ("scaling-policy", n.tt_policy),
        ("scaling-policy", n.wake_policy),
        ("alarm", n.alarm),
    }
    fields: dict[str, Any] = {
        "blobs": {by["weights"]["name"], by["bundle"]["name"]},
        "models": {by["model"]["name"]},
        "endpoint_configs": {by["endpoint-config"]["name"]},
        "endpoint_config": by["endpoint-config"]["name"],
        "endpoint_status": "InService",
        "ic_model": by["model"]["name"],
        "ic_status": "InService",
        "scaling": scaling,
    }
    return Live(**{**fields, **kw})


def test_reconcile_keeps_whats_there_and_recreates_the_ic_on_a_new_model():
    reqs = deploy_requests(inputs(wake="traffic"))
    by = {r["kind"]: r for r in reqs}
    same = serving_traffic(reqs)
    kept = reconcile(reqs, same)
    assert {r["action"] for r in kept if not r.get("step")} == {"none"}
    # the hold through the idle tail (2026-10-17): an unchanged deploy keeps its copy until done + the tail
    assert [(r["step"], r["action"]) for r in kept if r.get("step")] == [
        ("hold", "update"),
        ("release", "update"),
        ("release-at", "update"),
    ]
    old_fields: dict[str, Any] = {
        **same.__dict__,
        "ic_model": f"gpubox-{DEP}-00000000",
        "models": {f"gpubox-{DEP}-00000000"},
        "blobs": {by["weights"]["name"]},
    }
    old = Live(**old_fields)
    out = reconcile(reqs, old)
    assert kinds(out) == [
        ("weights", "none"),
        ("bundle", "create"),
        ("model", "create"),
        ("endpoint-config", "none"),
        ("endpoint", "none"),
        ("alarm", "delete"),
        ("scaling-policy", "delete"),
        ("scaling-policy", "delete"),
        ("scalable-target", "delete"),
        ("inference-component", "delete"),
        ("inference-component", "create"),
        ("scalable-target", "create"),
        ("scaling-policy", "create"),
        ("scaling-policy", "create"),
        ("alarm", "create"),
        ("scalable-target", "update"),  # the hold through the idle tail (render.tail_hold, 2026-10-17)
        ("scalable-target", "update"),
        ("scheduled-action", "update"),
    ]
    validate(out)
    # wake = "start" over the same live traffic deploy: the recreated IC's scaling is the target and target tracking,
    # and the live wake path the render doesn't name goes after them (G11), not with the IC.
    start = reconcile(deploy_requests(inputs()), old, wake="start")
    assert kinds(start)[5:] == [
        ("scaling-policy", "delete"),
        ("scalable-target", "delete"),
        ("inference-component", "delete"),
        ("inference-component", "create"),
        ("scalable-target", "create"),
        ("scaling-policy", "create"),
        ("scalable-target", "update"),  # the hold through the idle tail (render.tail_hold, 2026-10-17)
        ("scalable-target", "update"),
        ("scheduled-action", "update"),
        ("alarm", "delete"),
        ("scaling-policy", "delete"),
    ]
    validate(start)


def endpoint_create(reqs) -> int:
    return kinds(reqs).index(("endpoint", "create"))


def test_reconcile_replaces_endpoint_changes_and_refuses_busy_deployments():
    """d1: a serving deploy whose endpoint config changed deletes its scaling, the IC and the endpoint, in teardown
    order, right before the new endpoint's create; what already exists is still reused, and it never rolls."""
    traffic = deploy_requests(inputs(wake="traffic"))
    moved = serving_traffic(traffic, endpoint_config=f"gpubox-{DEP}-ffffffff")
    out = reconcile(traffic, moved)
    at, deletes = endpoint_create(out), [r for r in out if r["action"] == "delete"]
    assert out[at - len(deletes) : at] == deletes
    assert kinds(deletes) == [
        ("alarm", "delete"),
        ("scaling-policy", "delete"),
        ("scaling-policy", "delete"),
        ("scalable-target", "delete"),
        ("inference-component", "delete"),
        ("endpoint", "delete"),
    ]
    recreated = {"inference-component", "scalable-target", "scaling-policy", "alarm"}
    assert {r["action"] for r in out[at:] if r["kind"] in recreated and not r.get("step")} == {"create"}
    assert {r["kind"]: r["action"] for r in out if r["kind"] in {"model", "weights"}} == {
        "model": "none",
        "weights": "none",
    }
    validate(out)
    lint(out)
    rolled = reconcile(traffic, moved, can_roll=True)
    assert rolled == out and not any(r["api"] == "sagemaker:UpdateInferenceComponent" for r in rolled)
    reqs = deploy_requests(inputs())
    with pytest.raises(GpuboxError) as e:
        reconcile(
            reqs, Live(endpoint_config=reqs[3]["name"], endpoint_status="InService", ic_model="x", ic_status="Creating")
        )
    assert (
        e.value.code == "busy" and "65 min" in e.value.fix and "gpubox down" in e.value.fix
    )  # a crash loop never settles
    # final review S1: the minutes are this IC's own startup timeout plus the start watch's margin (an engine's is
    # shorter than Ray's), and a deploy that stopped with engine-start-failed goes down at once
    vllm = copy.deepcopy(reqs)
    ic = next(r for r in vllm if r["kind"] == "inference-component")
    for k in ("ModelDataDownloadTimeoutInSeconds", "ContainerStartupHealthCheckTimeoutInSeconds"):
        ic["request"]["Specification"]["StartupParameters"][k] = 1200  # both timeouts add up (R6)
    with pytest.raises(GpuboxError) as e:
        reconcile(
            vllm, Live(endpoint_config=reqs[3]["name"], endpoint_status="InService", ic_model="x", ic_status="Creating")
        )
    assert "more than 45 min" in e.value.fix and "engine-start-failed" in e.value.fix, e.value.fix
    with pytest.raises(GpuboxError) as e:
        reconcile(
            reqs, Live(endpoint_config=reqs[3]["name"], endpoint_status="InService", ic_model="x", ic_status="Updating")
        )
    assert e.value.code == "busy" and "settle" in e.value.fix


def test_a_replace_creates_the_new_endpoint_config_before_it_deletes_the_old_endpoint():
    """Audit 15, the plan's order (apply.deploy runs its own; the T2 replace test checks the ledger): the new config
    comes before the old endpoint goes, so a replace killed in between never leaves the name with no config."""
    reqs = deploy_requests(inputs())
    out = reconcile(reqs, Live(endpoint_config=f"gpubox-{DEP}-ffffffff", endpoint_status="InService"))
    k = kinds(out)
    assert k.index(("endpoint-config", "create")) < k.index(("endpoint", "delete")) < k.index(("endpoint", "create"))


def test_reconcile_replaces_an_endpoint_whose_ic_is_already_gone():
    """d1: a replace killed after its IC delete. The re-plan's only delete is the endpoint, right before its create."""
    out = reconcile(
        deploy_requests(inputs()), Live(endpoint_config=f"gpubox-{DEP}-ffffffff", endpoint_status="InService")
    )
    assert [k for k in kinds(out) if k[1] == "delete"] == [("endpoint", "delete")]
    assert kinds(out)[endpoint_create(out) - 1] == ("endpoint", "delete")


def test_the_weights_file_list_has_the_bundles_name_caps():
    """Task 17 re-review N2-1: the weights request lists the Hub repo's files (a repo the project names) by name, into
    the pending record as the bundle's names are, so the same caps hold at render: a path of at most MAX_PATH_BYTES
    (1024 bytes of UTF-8) and MAX_NAMES_BYTES (256 KiB) in all. At each cap it renders; one byte over is refused."""
    from gpubox.ship.bundle import MAX_NAMES_BYTES, MAX_PATH_BYTES

    assert deploy_requests(inputs(weights_files=("w" * MAX_PATH_BYTES,)))[0]["request"]["Files"] == ["w" * 1024]
    full = tuple(f"{i:04d}".ljust(256, "x") for i in range(MAX_NAMES_BYTES // 256))  # 1024 names, 256 KiB exactly
    assert len(deploy_requests(inputs(weights_files=full))[0]["request"]["Files"]) == 1024
    for files, says in (
        (("w" * 1025,), "a path of 1025 bytes (the cap is 1024)"),
        ((*full, "e"), "more than 262144 bytes of file names"),
    ):
        with pytest.raises(GpuboxError) as e:
            deploy_requests(inputs(weights_files=files))
        assert (e.value.cls, e.value.code) == ("preflight", "weights-too-large") and says in e.value.cause, e.value


def test_the_weights_file_list_has_the_bundles_file_count_cap():
    """Task 17 re-review N3-1: a Hub repo the project names can hold tens of thousands of short names, under both byte
    caps, and each one goes into the pending record (Files and Oids), onto the card and onto a line `gpubox approve`
    prints. So the weights take the bundle's MAX_FILES (2000) too: 2000 names render, the 2001st is refused."""
    from gpubox.ship.bundle import MAX_FILES

    assert MAX_FILES == 2000
    names = tuple(f"{i:04d}" for i in range(MAX_FILES))  # 4 bytes each: far under the name caps
    assert len(deploy_requests(inputs(weights_files=names))[0]["request"]["Files"]) == 2000
    with pytest.raises(GpuboxError) as e:
        deploy_requests(inputs(weights_files=(*names, "2000")))
    assert (e.value.cls, e.value.code) == ("preflight", "weights-too-large"), e.value
    assert "more than 2000 files" in e.value.cause and "fewer files" in e.value.fix, e.value


@pytest.mark.parametrize(
    ("name", "secret"),
    [
        ("TOKENIZERS_PARALLELISM", False),  # scope map A0: the three benign shapes main's substring rule took
        ("TOKENIZER_PATH", False),
        ("MAX_TOKENS", False),
        ("MAX_NEW_TOKENS", False),
        ("SECRETARY_MODE", False),
        ("LOG_LEVEL", False),
        ("HF_TOKEN", True),
        ("TOKEN", True),
        ("AWS_SECRET_ACCESS_KEY", True),
        ("DB_PASSWORD", True),
        ("MY_API_KEY", True),
        ("OPENAI_APIKEY", True),
        ("GOOGLE_CREDENTIALS", True),
        ("CREDENTIAL_FILE", True),
        ("HFTOKEN", True),  # today's substring regex catches these run-together names; the new one must too
        ("GITHUBTOKEN", True),
        ("ACCESSTOKEN", True),
        ("APITOKEN", True),
        ("AUTHTOKEN", True),
        ("DBPASSWORD", True),
        ("MYPASSWORD", True),
        ("PASSWD", True),
        ("MYSECRET", True),
        ("CLIENTSECRET", True),
        ("SECRETKEY", True),  # the word first, run together: a suffix rule misses it
        ("SECRETS_PATH", True),
        ("PRIVATE_KEY", True),  # new: main matched neither
        ("SSH_PRIVATEKEY", True),
    ],
)
def test_secret_env_names_match_the_secret_words_anywhere_but_three_benign_shapes(name, secret):
    assert bool(SECRET_ENV.search(name)) is secret


@pytest.mark.parametrize("value", ["sk-" + "a" * 40, "ghp_" + "A" * 36, "github_pat_" + "A" * 30, "xoxb-" + "1" * 20])
def test_secret_values_include_the_common_token_shapes(value):
    assert SECRET_VALUE.search(value)


def test_an_older_stack_makes_no_log_groups_and_the_plan_warns():
    """LOGS_MIN_VERSION (bootstrap 0.16.0-draft): below it plan renders no log group (Inputs.log_retention_days None)
    and warns logs-retention-needs-stack with the update; an unreadable version counts as older."""
    from gpubox.targets.sagemaker.aws import TEMPLATE_VERSION, Stack
    from gpubox.targets.sagemaker.plan_warnings import logs_ok, logs_warning

    def stack(v: str) -> Stack:
        return Stack("gpubox", "arn:aws:iam::123456789012:role/gpubox", ROLE, "b", v, region="us-west-2")

    assert logs_ok(stack(TEMPLATE_VERSION)) and logs_ok(stack("0.16.0-draft"))
    assert not logs_ok(stack("0.15.0-draft")) and not logs_ok(stack("unknown"))
    w = logs_warning(stack("0.15.0-draft"))
    assert w["code"] == "logs-retention-needs-stack"
    assert "never expire" in w["message"] and "0.16.0-draft (gpubox bootstrap print --region us-west-2)" in w["message"]


def test_prefix_aware_routing_carries_its_parameters_and_no_other_strategy_does():
    """PREFIX_AWARE is the one strategy with a sub-object, and the API refuses that sub-object beside another, so it
    rides only with that strategy. Its two parameters are derived, not knobs (one best setup): the prefix length is
    fixed at AWS's documented example, and the overflow threshold is the copy's own in-flight target with the same
    1.5x headroom Ray's max_ongoing_requests takes over that target, clamped to the API's 1-1024."""
    from gpubox.targets.sagemaker.render import PREFIX_AWARE, prefix_aware_config

    for routing, strategy in (("least-outstanding", "LEAST_OUTSTANDING_REQUESTS"), ("random", "RANDOM")):
        reqs = deploy_requests(inputs(routing=routing))
        cfg = get(reqs, "endpoint-config")["ProductionVariants"][0]["RoutingConfig"]
        assert cfg == {"RoutingStrategy": strategy}
        validate(reqs)
    reqs = deploy_requests(inputs(routing=PREFIX_AWARE, target=12.0))
    assert get(reqs, "endpoint-config")["ProductionVariants"][0]["RoutingConfig"] == {
        "RoutingStrategy": "PREFIX_AWARE",
        "PrefixAwareRoutingConfig": {"PrefixLength": 4096, "ConcurrencyThreshold": 18},
    }
    validate(reqs)  # botocore's own bounds: PrefixLength 1024-65536, ConcurrencyThreshold 1-1024
    assert prefix_aware_config(2.0)["ConcurrencyThreshold"] == 3  # a Ray app's target of 2 in flight
    assert prefix_aware_config(0.4)["ConcurrencyThreshold"] == 1  # never under the API's minimum
    assert prefix_aware_config(5000.0)["ConcurrencyThreshold"] == 1024  # never over its maximum
