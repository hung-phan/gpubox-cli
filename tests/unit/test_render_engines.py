"""Engine containers in the render (Task 10): env-only, weights at /opt/ml/model, isolated, cached, linted. Pure."""

import dataclasses
import json
from pathlib import Path

import pytest

from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.targets.sagemaker.render import (
    CPU_IC,
    GPU_IC,
    STARTUP_BY_ENGINE,
    STARTUP_S,
    deploy_requests,
    gpu_ic,
    ic_settings,
    lint,
    validate,
)
from tests.unit.test_sagemaker_render import inputs

V = Path(__file__).resolve().parents[2] / "docs/spikes/te/v.json"
VLLM_ENV = {"SM_VLLM_MODEL": "/opt/ml/model", "SM_VLLM_MAX_MODEL_LEN": "8192"}


def engine_inputs(family: str, instance: str = "ml.g6.xlarge", **kw):
    """`kw` overrides any default (env, isolated, engine), so a test can change one of them."""
    fields = {
        "instance_type": instance,
        "engine": images.for_instance(instance, family),
        "bundle_sha256": None,
        "bundle_files": (),
        "env": dict(VLLM_ENV if family == "vllm" else {"HF_MODEL_ID": "/opt/ml/model"}),
        "isolated": True,
    }
    return inputs(**{**fields, **kw})


def get(reqs, kind):
    return next(r["request"] for r in reqs if r["kind"] == kind)


@pytest.mark.parametrize(("family", "instance"), [("vllm", "ml.g6.xlarge"), ("tei", "ml.c6i.xlarge")])
def test_an_engine_container_is_env_only_and_isolated(family, instance):
    reqs = deploy_requests(engine_inputs(family, instance))
    validate(reqs)
    lint(reqs, engine=images.for_instance(instance, family))
    assert [r["kind"] for r in reqs][:2] == ["weights", "model"]  # no bundle
    model, config = get(reqs, "model"), get(reqs, "endpoint-config")
    c = model["PrimaryContainer"]
    source = c["ModelDataSource"]["S3DataSource"]
    assert (source["S3DataType"], source["CompressionType"]) == ("S3Prefix", "None")
    assert source["S3Uri"].endswith("-nocode/")  # R53: the revision's code-free staging
    prefix = get(reqs, "weights")["Prefix"]
    assert prefix.endswith("-nocode/") and source["S3Uri"].endswith(prefix)
    assert "AdditionalModelDataSources" not in c and c["Image"] == images.for_instance(instance, family).uri
    assert model["EnableNetworkIsolation"] is True and config["EnableNetworkIsolation"] is True
    assert get(reqs, "inference-component")["Specification"]["DataCacheConfig"] == {"EnableCaching": False}  # spike K2


def test_lint_refuses_a_security_setting_an_open_engine_an_unlisted_name_and_an_old_vllm():
    vllm = images.engine("vllm")
    reqs = deploy_requests(engine_inputs("vllm", env={**VLLM_ENV, "SM_VLLM_TRUST_REMOTE_CODE": "true"}))
    with pytest.raises(GpuboxError, match="SM_VLLM_TRUST_REMOTE_CODE"):
        lint(reqs, engine=vllm)
    with pytest.raises(GpuboxError, match="SM_VLLM_TRUST_REMOTE_CODE"):
        lint(reqs)  # the security names are refused on every container, with or without the engine
    with pytest.raises(GpuboxError, match="isolation"):
        lint(deploy_requests(engine_inputs("vllm", isolated=False)), engine=vllm)
    with pytest.raises(GpuboxError, match="VLLM_ATTENTION_BACKEND isn't an engine env name"):  # R58: allowlist only
        lint(deploy_requests(engine_inputs("vllm", env={**VLLM_ENV, "VLLM_ATTENTION_BACKEND": "x"})), engine=vllm)
    # Task 10 review M13: the endpoint config is isolated too (one flag sets both today; lint holds each)
    reqs = deploy_requests(engine_inputs("vllm"))
    ec = next(r for r in reqs if r["kind"] == "endpoint-config")
    ec["request"] = {k: v for k, v in ec["request"].items() if k != "EnableNetworkIsolation"}
    with pytest.raises(GpuboxError, match=r"endpoint config .* without network isolation"):
        lint(reqs, engine=vllm)
    old = dataclasses.replace(vllm, version="0.11.0")
    with pytest.raises(GpuboxError, match=r"0\.14\.1"):
        lint(deploy_requests(engine_inputs("vllm", engine=old)), engine=old)


def test_a_ray_app_is_unchanged_and_isolates_only_when_asked():
    reqs = deploy_requests(inputs())
    assert "EnableNetworkIsolation" not in get(reqs, "model")
    assert get(reqs, "weights")["Prefix"].endswith(f"{inputs().revision}/")  # a Ray app keeps the repo's code
    iso = deploy_requests(inputs(isolated=True))
    assert get(iso, "model")["EnableNetworkIsolation"] is True and get(iso, "endpoint-config")["EnableNetworkIsolation"]
    lint(deploy_requests(inputs()), engine=images.for_instance("ml.c6i.xlarge"))  # a Ray engine: no engine rules
    with pytest.raises(ValueError, match="no container render"):
        deploy_requests(inputs(engine=images.Engine("x", "u", "t", "cpu", None, family="x")))


def test_lint_passes_the_env_gpubox_itself_writes():
    """MAX_BATCH_TOKENS and SM_VLLM_MAX_NUM_BATCHED_TOKENS hold "TOKEN": the secret-name check exempts every name
    engine_env writes (ENGINE_ENV_NAMES) and nothing else."""
    from gpubox.contracts.select import Selection
    from gpubox.contracts.sizing import Sizing
    from gpubox.targets.sagemaker.engine_env import tei_env, vllm_env

    tei = tei_env(
        Selection("embeddings", "tei", "cpu", "r", "t", pooling="cls"),
        args={"max_batch_tokens": "8192"},
        weights_bytes=133_000_000,
        dtype="float32",
    )
    lint(deploy_requests(engine_inputs("tei", "ml.c6i.xlarge", env=tei)), engine=images.engine("tei-cpu"))
    vllm = vllm_env(
        Selection("chat", "vllm", "gpu", "r", "t"),
        Sizing(8192, 40960, 1, 1, 1.0, 1),
        deployment="d",
        model="m",
        goal="throughput",
        args={"max_num_batched_tokens": "8192"},
        dtype="",
        max_new_tokens=900,
    )
    lint(deploy_requests(engine_inputs("vllm", env=vllm)), engine=images.engine("vllm"))
    with pytest.raises(GpuboxError, match="looks like a secret"):
        lint(deploy_requests(engine_inputs("tei", "ml.c6i.xlarge", env={**tei, "MY_API_TOKEN": "x"})))


@pytest.mark.parametrize(
    "name", ["GPUBOX_MODEL_ID", "GPUBOX_SGLANG_ARGV", "GPUBOX_WEIGHTS", "HF_HUB_DISABLE_TELEMETRY"]
)
def test_a_vllm_or_tei_container_refuses_the_sglang_only_env(name):
    """Final review #3: the adapter's names and SGLang's telemetry opt-out pass on sglang's container only; vLLM's own
    OPT_OUT_TRACKING (the same name SGLang reads) still passes on vLLM's."""
    from gpubox.targets.sagemaker.engine_env import SGLANG_ONLY

    assert name in SGLANG_ONLY and "OPT_OUT_TRACKING" not in SGLANG_ONLY
    tei = {"HF_MODEL_ID": "/opt/ml/model"}
    for family, instance, env, engine in (
        ("vllm", "ml.g6.xlarge", VLLM_ENV, "vllm"),
        ("tei", "ml.c6i.xlarge", tei, "tei-cpu"),
    ):
        reqs = deploy_requests(engine_inputs(family, instance, env={**env, "OPT_OUT_TRACKING": "true"}))
        lint(reqs, engine=images.engine(engine))
        with pytest.raises(GpuboxError, match=f"{name} isn't an engine env name"):
            lint(deploy_requests(engine_inputs(family, instance, env={**env, name: "1"})), engine=images.engine(engine))


def test_engine_ics_get_their_own_reservation_startup_and_target():
    ic = deploy_requests(
        engine_inputs(
            "vllm",
            ic={"NumberOfCpuCoresRequired": 3, "MinMemoryRequiredInMb": 512, "NumberOfAcceleratorDevicesRequired": 1},
            startup_s=STARTUP_BY_ENGINE["vllm"],
            target=8.0,
        )
    )
    spec = get(ic, "inference-component")["Specification"]
    assert spec["ComputeResourceRequirements"]["NumberOfCpuCoresRequired"] == 3
    assert spec["StartupParameters"] == {
        "ModelDataDownloadTimeoutInSeconds": STARTUP_BY_ENGINE["vllm"],
        "ContainerStartupHealthCheckTimeoutInSeconds": STARTUP_BY_ENGINE["vllm"],
    }
    policy = get(ic, "scaling-policy")
    assert policy["TargetTrackingScalingPolicyConfiguration"]["TargetValue"] == 8.0
    ray = get(deploy_requests(inputs()), "scaling-policy")
    assert ray["TargetTrackingScalingPolicyConfiguration"]["TargetValue"] == 5.0  # today's Ray render unchanged
    assert get(deploy_requests(inputs()), "inference-component")["Specification"]["ComputeResourceRequirements"] == (
        CPU_IC
    )


def test_startup_timeouts_are_about_three_times_m0s_measured_starts():
    """Opinion: about three times spike V's measured IC starts on the L4 (vLLM 397 s, v.json a.ic_s; TEI CUDA 290 s,
    c.ic_s: M0 (g)'s 41 s was a warm copy's start, not a whole IC's), and a Ray app's own load keeps today's 1800 s.
    SageMaker allows up to 3600 s for both timeouts."""
    starts = json.loads(V.read_text(encoding="utf-8"))
    assert 2.5 * starts["a"]["ic_s"] <= STARTUP_BY_ENGINE["vllm"] <= 3600
    assert 3 * starts["c"]["ic_s"] <= STARTUP_BY_ENGINE["tei"] <= 3600
    assert STARTUP_BY_ENGINE["ray"] == STARTUP_S


def test_a_one_gpu_copy_keeps_spike_vs_reservation():
    """R43: a vLLM copy on spike V's ml.g6.xlarge (gpu_ic: one GPU's share) would reserve 3 CPU cores only where
    spike V's a2 (3 reserved cores) placed and helped against a (1 core): at 8 streams it measured 989.3 against
    1017.5 tokens/s, no help, so it keeps M0's 1 (v.json a, a2)."""
    v = json.loads(V.read_text(encoding="utf-8"))
    a, a2 = v["a"], v["a2"]
    helped = a2["placed"] and a2["decode"]["c8_tok_s"] > 1.05 * a["decode"]["c8_tok_s"]
    assert (a["cpus"], a2["cpus"]) == (1, 3)
    assert gpu_ic("ml.g6.xlarge", 1) == GPU_IC
    assert GPU_IC["NumberOfCpuCoresRequired"] == (a2["cpus"] if helped else a["cpus"])


def test_ic_settings_are_per_engine():
    """The IC's startup timeout and scaling target, by engine and accelerator (its reservation is gpu_ic's)."""
    assert ic_settings("vllm", "gpu", 6) == (STARTUP_BY_ENGINE["vllm"], 6.0)
    assert ic_settings("tei", "cpu", 0) == (STARTUP_BY_ENGINE["tei"], 12.0)
    assert ic_settings("tei", "gpu", 0) == (STARTUP_BY_ENGINE["tei"], 12.0)
    assert ic_settings("ray", "gpu", 0) == (STARTUP_S, 2.0)  # PS4; plan sets 8 with batching (Task 15)


def test_sglang_weights_take_the_code_free_prefix_and_the_engine_lint():
    """I1: an sglang Model runs gpubox's adapter bundle (S3Object, Gzip) with the code-free weights on their channel,
    no data cache (SageMaker refuses it beside AdditionalModelDataSources), network isolated, its env linted as an
    engine's; one copy reserves the instance's 8 GPUs."""
    from gpubox.ship.bundle import adapter_bundle
    from tests.harness.helpers import WAN22_ID, WAN22_STAGED, wan22_render

    eng, bundle = wan22_render(), adapter_bundle()
    inp = inputs(
        model=WAN22_ID,
        instance_type="ml.p4d.24xlarge",
        engine=eng.engine,
        env=eng.env,
        ic=eng.ic,
        startup_s=eng.startup_s,
        target=eng.target,
        isolated=True,
        bundle_sha256=bundle.sha256,
        bundle_files=bundle.files,
        weights_files=tuple(n for n, _ in WAN22_STAGED),
    )
    reqs = deploy_requests(inp)
    validate(reqs)
    lint(reqs, engine=eng.engine)
    weights, model, config = get(reqs, "weights"), get(reqs, "model"), get(reqs, "endpoint-config")
    c = model["PrimaryContainer"]
    assert weights["Prefix"].endswith("-nocode/") and not inp.code
    assert c["ModelDataSource"] == {
        "S3DataSource": {
            "S3Uri": f"s3://{inp.bucket}/bundles/{bundle.sha256}.tar.gz",
            "S3DataType": "S3Object",
            "CompressionType": "Gzip",
        }
    }
    assert c["AdditionalModelDataSources"] == [
        {
            "ChannelName": "weights",
            "S3DataSource": {
                "S3Uri": f"s3://{inp.bucket}/{weights['Prefix']}",
                "S3DataType": "S3Prefix",
                "CompressionType": "None",
            },
        }
    ]
    assert get(reqs, "bundle")["Sha256"] == bundle.sha256
    ic = get(reqs, "inference-component")["Specification"]
    assert "DataCacheConfig" not in ic and ic["ComputeResourceRequirements"]["NumberOfAcceleratorDevicesRequired"] == 8
    assert model["EnableNetworkIsolation"] is True and config["EnableNetworkIsolation"] is True
    assert c["Image"] == images.lock()["sagemaker"]["sglang"]["uri"] and inp.per_instance == 1
    assert config["ProductionVariants"][0]["InferenceAmiVersion"] == images.GPU_4_1
    with pytest.raises(GpuboxError, match="without network isolation"):
        lint(deploy_requests(dataclasses.replace(inp, isolated=False)), engine=eng.engine)
    for extra in ("GPUBOX_SGLANG_BIND", "GPUBOX_SGLANG_PORT"):
        with pytest.raises(GpuboxError, match=f"{extra} isn't an engine env name"):
            lint(deploy_requests(dataclasses.replace(inp, env={**eng.env, extra: "1"})), engine=eng.engine)
    for name, value in (("PYTHONPATH", "/opt/ml/model:/srv"), ("SGLANG_PLUGINS", "gpubox,other")):  # gpubox's only
        with pytest.raises(GpuboxError, match=f"{name} isn't an engine env name"):
            lint(deploy_requests(dataclasses.replace(inp, env={**eng.env, name: value})), engine=eng.engine)
    with pytest.raises(GpuboxError, match="PYTHONPATH isn't an engine env name"):  # and on sglang's container only
        lint(
            deploy_requests(engine_inputs("vllm", env={**VLLM_ENV, "PYTHONPATH": "/opt/ml/model"})),
            engine=images.engine("vllm"),
        )
    with pytest.raises(ValueError, match="adapter bundle"):
        deploy_requests(dataclasses.replace(inp, bundle_sha256=None))


def test_ray_deps_pythonpath_still_lints():
    """I2: no forbidden() change: a v 3 Ray app's vendored deps (PYTHONPATH under its one prefix) still lint with the
    plan's engine, which holds no engine env rules for Ray."""
    from tests.harness.helpers import BLANK
    from tests.harness.stand_in import shared_inputs
    from tests.unit.test_model_dir import DIGEST

    inp = shared_inputs(
        "hero-0a1b2c",
        engine=BLANK.engine,
        deps=("cd" * 32, 1_000, "ef" * 32),
        one_prefix=DIGEST,
        instance_type=BLANK.instance_type,
    )
    reqs = deploy_requests(inp)
    assert get(reqs, "model")["PrimaryContainer"]["Environment"]["PYTHONPATH"] == "/opt/ml/model/gpubox-deps"
    lint(reqs, engine=inp.engine)
