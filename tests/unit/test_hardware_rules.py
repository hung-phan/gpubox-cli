"""Engine rules by GPU hardware (research 2026-10-22-instance-types section 4): the lock's compute-capability sets, the
AMI by instance family, an x86 host, vLLM's bf16 rule and TEI's flash attention on Turing. Made-up rows stand in for
one size of each family, each with its GPU's real compute capability (the report's sections 3.2 and 4), and for p5e,
which the catalog leaves out (no rate). Where a rule reads the catalog (select, for_instance, own_image.engine_for),
the `catalog` fixture serves the shipped instances.json with those rows in place of its own, as module data, the way
other tests set a module's constants."""

import copy

import botocore.session
import pytest

from gpubox import engines, instances
from gpubox.config import GPU_AMIS
from gpubox.contracts import sizing
from gpubox.contracts.select import Selection, quant_scheme
from gpubox.contracts.select.quant import _bf16
from gpubox.detect.configs import RepoFiles
from gpubox.engines import images
from gpubox.engines.images import GPU_3_1, GPU_4_1, ami_for, hardware_problem
from gpubox.errors import GpuboxError
from gpubox.instances import Instance
from gpubox.targets.sagemaker import engine_env, own_image as oi, render
from gpubox.targets.sagemaker.instance_walk import InstanceWalk, engine_error
from gpubox.targets.sagemaker.plan_warnings import ami_warnings
from tests.unit.test_multi_gpu import SMALL
from tests.unit.test_own_image import D1, URI, config
from tests.unit.test_plan_engine_lines import cfg
from tests.unit.test_render_engines import engine_inputs
from tests.unit.test_select import LLM, MODULES, POOL, encoder, meta, pick, repo


def row(t: str, cc: str, gb: int = 24, arch: str = "amd64") -> Instance:
    return Instance(t, arch, 8, 32, {"count": 1, "model": "X", "memory_gb": gb, "compute_capability": cc}, "L-0")


P3 = row("ml.p3.2xlarge", "7.0", 16)  # V100: below every engine's floor, and in no AMI row
G4DN = row("ml.g4dn.xlarge", "7.5", 16)  # T4
G5 = row("ml.g5.xlarge", "8.6")  # A10G
P5 = row("ml.p5.48xlarge", "9.0", 80)  # H100
P6_B300 = row("ml.p6-b300.48xlarge", "10.3", 288)  # B300
G7E = row("ml.g7e.2xlarge", "12.0", 96)  # RTX PRO 6000 Blackwell
ROWS = (P3, G4DN, G5, P5, P6_B300, G7E)
CATALOG = {r.type: r for r in ROWS}
RATES = {r.type: 1.0 + i for i, r in enumerate(ROWS)}
TEI = Selection("embeddings", "tei", "gpu", "r", "t", pooling="cls")
TEI_CPU = Selection("embeddings", "tei", "cpu", "r", "t", pooling="cls")
P5E = row("ml.p5e.48xlarge", "9.0", 141)  # H200: AWS lists gpu-3-1 and gpu-4-1 for it, not gpu-2
GRAVITON = Instance("ml.c7g.xlarge", "arm64", 4, 8, None, "L-0")  # cheaper than ml.c6i.xlarge here


@pytest.fixture
def catalog(monkeypatch):
    """instances.json with ROWS, P5E and GRAVITON in place of its own rows of those types, each with a us-east-1 rate."""
    data = copy.deepcopy(instances.data())
    rows = {i["type"]: i for i in data["instances"]}
    for r, usd in [*((r, RATES[r.type]) for r in ROWS), (P5E, 4.5), (GRAVITON, 0.1)]:
        rows[r.type] = {
            "type": r.type,
            "arch": r.arch,
            "vcpu": r.vcpu,
            "cores": r.cores,
            "memory_gib": r.memory_gib,
            "gpu": r.gpu,
            "endpoint_quota_code": r.quota_code,
        }
        data["rates"]["us-east-1"]["hosting"][r.type] = {"usd": usd, "as_of": "2026-10-22"}
    data["instances"] = list(rows.values())
    monkeypatch.setattr(instances, "data", lambda: data)


def test_the_ami_table_holds_only_names_sagemaker_takes_and_every_gpu_ami_gpubox_accepts():
    shape = (
        botocore.session.get_session().get_service_model("sagemaker").shape_for("ProductionVariantInferenceAmiVersion")
    )
    assert set(images.AMI_FAMILIES) <= set(shape.metadata["enum"])
    assert set(images.AMI_FAMILIES) == set(GPU_AMIS)  # gpu_ami's values each have a row
    assert {images.engine(k).ami for k in images.lock()["sagemaker"]} - {None} <= set(images.AMI_FAMILIES)


def test_the_family_is_the_name_between_ml_and_the_size():
    assert [images.instance_family(t) for t in ("ml.p6-b300.48xlarge", "ml.g7e.2xlarge", "ml.g6.xlarge")] == [
        "p6-b300",
        "g7e",
        "g6",
    ]


def test_ray_cuda_keeps_gpu_3_1_where_aws_allows_it_and_takes_gpu_4_1_untested_on_p6_g7_and_g7e():
    ray = images.engine("ray-cuda")
    for t in ("ml.g6.xlarge", "ml.p4d.24xlarge", G4DN.type, G5.type, P5.type):
        assert ami_for(ray, t) == (GPU_3_1, True) and ami_warnings(ray, t) == []
    for t in ("ml.p6-b200.48xlarge", P6_B300.type, "ml.g7.2xlarge", G7E.type):
        assert ami_for(ray, t) == (GPU_4_1, False)
        (w,) = ami_warnings(ray, t)
        assert w["code"] == "ami-untested" and GPU_4_1 in w["message"] and "hasn't run" in w["message"]
    assert hardware_problem(ray, P6_B300) is None and hardware_problem(ray, G7E) is None  # no cc rule: the AMI's
    e = hardware_problem(ray, P3)  # p3 is in no AMI row
    assert e is not None and e.code == "instance-not-allowed" and e.cause == "no SageMaker AMI for p3 runs ray-cuda"
    assert ami_for(images.engine("ray-cpu"), "ml.c6i.xlarge") == (None, True)  # a CPU image has none


def test_the_endpoint_config_takes_the_ami_by_family():
    def ami(t: str) -> str:
        inp = engine_inputs("tei", instance_type=t, engine=images.engine("tei-cuda"), ic=dict(render.GPU_IC))
        config = next(r["request"] for r in render.deploy_requests(inp) if r["kind"] == "endpoint-config")
        return config["ProductionVariants"][0]["InferenceAmiVersion"]

    assert ami(G7E.type) == GPU_4_1
    with pytest.raises(GpuboxError, match="no SageMaker AMI for p3 runs tei-cuda"):
        ami(P3.type)  # never the lock's AMI on a family AWS doesn't list for it


def test_tei_cuda_is_refused_on_b300_and_runs_on_the_other_families():
    tei = images.engine("tei-cuda")
    with pytest.raises(GpuboxError) as e:
        images.on_host(tei, P6_B300)
    assert e.value.code == "instance-not-allowed" and "compute capability 10.3" in e.value.cause
    assert all(hardware_problem(tei, r) is None for r in (G4DN, G5, P5, G7E))
    assert ami_for(tei, G7E.type) == (GPU_4_1, True)


def test_vllm_is_never_offered_below_compute_capability_7_5():
    vllm = images.engine("vllm")
    e = hardware_problem(vllm, P3)
    assert e is not None and "compute capability 7.0" in e.cause
    assert all(hardware_problem(vllm, r) is None for r in (G4DN, G5, P5, P6_B300, G7E))

    def ranked(e: images.Engine, explicit: str | None = None) -> list[str]:
        return InstanceWalk(
            list(CATALOG),
            region="r",
            engine_check=lambda t: hardware_problem(e, CATALOG[t]),
            explicit=explicit,
            catalog=CATALOG,
            rates=RATES,
        ).ranked()

    # the walk drops what the engine can't run, and g4dn (CC 7.5) unless named (decision B)
    assert ranked(vllm) == [G5.type, P5.type, P6_B300.type, G7E.type]
    assert ranked(vllm, G4DN.type)[0] == G4DN.type
    with pytest.raises(GpuboxError, match=r"compute capability 7\.0"):
        ranked(vllm, P3.type)  # named, still refused
    assert ranked(images.engine("tei-cuda")) == [G5.type, P5.type, G7E.type]


def test_every_image_but_vllm_cpu_needs_an_x86_host():
    own = images.Engine("image", "u", "t", "cpu", None, family="image")
    for e in (images.engine("ray-cpu"), images.engine("tei-cpu"), own):
        problem = hardware_problem(e, GRAVITON)
        assert problem is not None and problem.code == "engine-unavailable"
        assert "x86 only (linux/amd64); ml.c7g.xlarge has an arm64 host" in problem.cause
        assert problem.fix.startswith("pick an x86 CPU type")
    mine = hardware_problem(own, GRAVITON)
    assert mine is not None and mine.cause.startswith("your image is x86 only")  # never "pinned"
    gb200 = hardware_problem(images.engine("vllm"), row("ml.p6e-gb200.36xlarge", "10.0", arch="arm64"))
    assert gb200 is not None and gb200.fix.startswith("pick an x86 GPU type")
    cpu = images.engine("vllm-cpu")  # the arm64 image: Graviton only, no AMI
    assert hardware_problem(cpu, GRAVITON) is None
    x86 = hardware_problem(cpu, Instance("ml.c6i.xlarge", "amd64", 4, 8, None, "L-0"))
    assert x86 is not None and "Graviton only (linux/arm64)" in x86.cause and x86.fix.startswith("pick a Graviton")


def test_an_own_cuda_12_image_takes_gpu_4_1_where_gpu_3_1_isnt_allowed():
    for env in (["NVIDIA_REQUIRE_CUDA=cuda>=12.4"], ["CUDA_VERSION=12.2.0"]):
        assert oi.cuda_ami(env, G7E.type) == GPU_4_1
        assert oi.cuda_ami(env, "ml.g6.xlarge") == GPU_3_1  # the proven AMI where AWS allows it
    assert oi.cuda_ami(["NVIDIA_REQUIRE_CUDA=cuda>=12.4"], P3.type) is None  # no AMI: plan asks for gpu_ami
    assert hardware_problem(images.Engine("image", "u", "t", "gpu", GPU_4_1, family="image"), G7E) is None


def test_a_gpu_ami_aws_doesnt_list_for_the_family_is_refused_naming_what_the_images_cuda_needs(catalog):
    def refusal(env: list[str], t: str, gpu_ami: str) -> GpuboxError:
        with pytest.raises(GpuboxError) as e:
            oi.engine_for(oi.Pinned(oi.parse(URI), D1, 1, None, config(Env=env), ()), t, gpu_ami)
        return e.value

    e = refusal(["NVIDIA_REQUIRE_CUDA=cuda>=12.4"], G7E.type, GPU_3_1)  # never swapped for the user
    assert (e.code, e.cause) == (
        "instance-not-allowed",
        f"gpu_ami {GPU_3_1} isn't one AWS lists for g7e: it lists {GPU_4_1}",
    )
    assert e.fix == f"set gpu_ami in gpubox.toml to {GPU_4_1}, the one the image's CUDA needs there"
    # a CUDA 13 image named gpu-2 on p5e: the fix is its CUDA's AMI, not the first AWS lists (gpu-3-1)
    assert GPU_4_1 in refusal(["NVIDIA_REQUIRE_CUDA=cuda>=12.8"], P5E.type, "al2-ami-sagemaker-inference-gpu-2").fix
    blind = refusal(["PATH=/x"], P5E.type, "al2-ami-sagemaker-inference-gpu-2")  # no CUDA hint: the family's AMIs
    assert blind.fix == f"set gpu_ami in gpubox.toml to one of {GPU_3_1}, {GPU_4_1}"
    p = oi.Pinned(oi.parse(URI), D1, 1, None, config(Env=["PATH=/x"]), ())
    assert oi.engine_for(p, G7E.type, GPU_4_1).ami == GPU_4_1  # one it lists: kept


@pytest.mark.parametrize("dtype", ["", "auto", "bfloat16"])
def test_vllm_below_8_0_refuses_bfloat16_and_never_suggests_it(dtype):
    bf16 = repo({**LLM, "torch_dtype": "bfloat16"})
    with pytest.raises(GpuboxError) as e:
        _bf16(bf16, dtype, (7, 5), G4DN.type, "0.31.1")
    assert e.value.code == "gpu-no-bf16" and f"{G4DN.type}'s GPU has 7.5" in e.value.cause
    assert ("refuses to start" in e.value.cause) == (dtype == "bfloat16")  # an explicit one fails at start
    assert 'dtype = "float16"' in e.value.fix and '"float32"' in e.value.fix and "bfloat16" not in e.value.fix
    _bf16(bf16, dtype, (8, 0), "ml.p4d.24xlarge", "0.31.1")  # from 8.0: served as asked
    with pytest.raises(GpuboxError, match=r"the GPU types plan may pick have at most 7\.5"):
        _bf16(bf16, dtype, (7, 5), "", "0.31.1")  # none named: the best of the candidates


def test_vllm_on_a_t4_serves_bf16_only_as_the_user_sets_and_sizes_float32_at_4_bytes():
    bf16 = repo({**LLM, "torch_dtype": "bfloat16"})
    for dtype in ("float16", "float32"):
        _bf16(bf16, dtype, (7, 5), G4DN.type, "0.31.1")  # the user's quality change: allowed
    _bf16(repo({**LLM, "torch_dtype": "float16"}), "", (7, 5), G4DN.type, "0.31.1")
    stored = 1_500_000_000  # a bfloat16 checkpoint's bytes: 2 a weight
    as_is = sizing.size_vllm(SMALL, stored, 16)  # a T4's 16 GB
    full = sizing.size_vllm(SMALL, stored, 16, dtype="float32")
    assert (as_is.gpu_weights_bytes, full.gpu_weights_bytes) == (stored, 2 * stored)  # float32: 4 bytes a weight


def test_fp8_is_not_refused_on_a_t4():
    """vLLM loads FP8 weight-only through Marlin from 7.5 (research 4(a)): no FP4 floor, and the bf16 rule reads the
    activations' dtype, which the user may set."""
    fp8 = {**LLM, "quantization_config": {"quant_method": "fp8"}}
    assert quant_scheme(repo(fp8)) == ""
    _bf16(repo({**fp8, "torch_dtype": "float16"}), "", (7, 5), G4DN.type, "0.31.1")
    _bf16(repo({**fp8, "torch_dtype": "bfloat16"}), "float16", (7, 5), G4DN.type, "0.31.1")
    assert hardware_problem(images.engine("vllm"), G4DN) is None


def test_tei_on_a_t4_keeps_its_dtype_and_turns_flash_attention_off():
    tei = images.engine("tei-cuda")
    assert hardware_problem(tei, G4DN) is None  # TEI never serves bf16, so no bf16 rule drops it
    env = engine_env.tei_env(TEI, args={}, weights_bytes=133_000_000, dtype="bfloat16", cc=(7, 5))
    assert (env["DTYPE"], env["USE_FLASH_ATTENTION"]) == ("float32", "false")
    for cc in ((8, 0), (8, 9), ()):
        assert "USE_FLASH_ATTENTION" not in engine_env.tei_env(
            TEI, args={}, weights_bytes=133_000_000, dtype="bfloat16", cc=cc
        )
    assert "USE_FLASH_ATTENTION" in engine_env.ENGINE_ENV_NAMES  # render.lint passes it on an engine container


def test_tei_refuses_a_cuda_only_model_type_below_8_0_and_the_walk_drops_g4dn_for_it(catalog):
    """tei.json's CUDA-only model types (its GPU list minus its CPU list) run only with flash attention, which
    engine_env.NO_FLASH turns off below 8.0, so they would fail at start there. The walk runs plan's select and the
    image rules per type (engine_error: select, then for_instance), so it drops those types, and p6-b300 by TEI's cc."""
    caps = engines.TeiCaps.load()
    cuda_only = sorted(caps.model_types("gpu") - caps.model_types("cpu"))[0]
    files = repo(
        {"architectures": ["XModel"], "model_type": cuda_only, "torch_dtype": "float16"},
        modules_dot_json=MODULES,
        **{"1_Pooling__config_dot_json": POOL},
    )
    app = cfg(task="embeddings", engine="tei")

    def check(f: RepoFiles):
        return lambda t: engine_error(app, TEI, meta(), f, 100_000_000, True, "us-east-1", t)

    def ranked(f: RepoFiles, explicit: str | None = None) -> list[str]:
        return InstanceWalk(
            instances.of_accelerator("gpu"), region="us-east-1", engine_check=check(f), explicit=explicit
        ).ranked()

    e = check(files)(G4DN.type)
    assert e is not None and e.code == "instance-not-allowed" and "only with flash attention" in e.cause
    assert "ml.g4dn.xlarge's GPU has 7.5" in e.cause and "compute capability 8.0 or more" in e.fix
    b300 = check(files)(P6_B300.type)  # for_instance -> on_host, on a fixture row
    assert b300 is not None and "compute capability 10.3" in b300.cause
    kept = ranked(files)  # every GPU row but the T4s (no flash attention) and the B300 (TEI's cc), cheapest first
    assert {"ml.g6.xlarge", G5.type, P5.type, P5E.type, G7E.type} <= set(kept)
    assert not [t for t in kept if images.instance_family(t) in {"g4dn", "p6-b300"}]
    rates = instances.rates("us-east-1")
    assert [rates[t] for t in kept] == sorted(rates[t] for t in kept)
    with pytest.raises(GpuboxError, match="only with flash attention"):
        ranked(files, G4DN.type)  # named: refused at plan, not at container start
    assert G4DN.type in ranked(encoder(), G4DN.type)  # a type TEI also runs on CPU: no flash needed, kept when named


def test_the_walk_drops_an_arm64_type_for_an_own_image(catalog):
    image = Selection("custom", "image", "cpu", "your own image", "image = in gpubox.toml")
    app = cfg(image=URI)

    def check(t: str) -> GpuboxError | None:
        return engine_error(app, image, None, RepoFiles.EMPTY, 0, True, "us-east-1", t)

    arm = check(GRAVITON.type)
    assert arm is not None and "arm64 host" in arm.cause and check("ml.c6i.xlarge") is None
    kept = InstanceWalk(instances.of_accelerator("cpu"), region="us-east-1", engine_check=check).ranked()
    assert kept[0] == "ml.c6i.xlarge" and {instances.load()[t].arch for t in kept} == {"amd64"}


@pytest.mark.parametrize("sel", [Selection("custom", "ray", "cpu", "r", "t"), TEI_CPU])
def test_the_walk_drops_graviton_for_ray_and_tei_so_their_pick_doesnt_move(catalog, sel):
    """Their pinned CPU images are x86 only: the walk's image rules (engine_error -> for_instance) drop the Graviton
    row, here the cheapest CPU type, so the pick stays ml.c6i.xlarge."""

    def check(t: str) -> GpuboxError | None:
        return engine_error(cfg(), sel, None, RepoFiles.EMPTY, 0, True, "us-east-1", t)

    arm = check(GRAVITON.type)
    assert arm is not None and arm.code == "engine-unavailable"
    kept = InstanceWalk(instances.of_accelerator("cpu"), region="us-east-1", engine_check=check).ranked()
    assert kept[0] == "ml.c6i.xlarge" and {instances.load()[t].arch for t in kept} == {"amd64"}


def test_select_reads_the_best_candidate_gpu_not_the_first(catalog):
    """With no type named, select refuses only what no candidate runs (W4A4 FP4 needs 10.0); the walk then drops each
    type that can't, running select for it."""
    first = instances.load()[instances.of_accelerator("gpu")[0]].gpu  # the cheapest GPU row: a T4
    assert first is not None and first["compute_capability"] == "7.5" and instances.compute_capability("") == (12, 0)
    w4a4 = repo(
        {**LLM, "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}},
        chat_template_dot_jinja=b"x",
    )
    assert pick("chat", w4a4).engine == "vllm"
    with pytest.raises(GpuboxError, match=r"compute capability 10\.0"):
        pick("chat", w4a4, instance_type=G5.type)
