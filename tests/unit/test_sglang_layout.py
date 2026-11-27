"""SGLang's sizing, layout and env at plan (plan Task 4): stored bytes per folder, a replica's GPUs and the replicas
that fill the instance, FSDP, the Ulysses x ring split, offload and model-too-large, the walk, the one-instance rule,
the component folders staged, and the adapter bundle the apply uploads. Pure, on the Hub-copied fixtures
(tests/harness/helpers.py); `memory_gb` and `memory_gib` are instances.json's (A100 42.94967296, L40S 47.999614976, L4
23.999807488 GB)."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from gpubox import instances, state
from gpubox.config import AppConfig, UserConfig
from gpubox.contracts import catalog, sizing
from gpubox.contracts.diffusion_layout import sglang_layout
from gpubox.contracts.select import Selection, unstaged_components
from gpubox.detect import Detection
from gpubox.detect.configs import parse
from gpubox.detect.hub import HubMeta
from gpubox.engines.planners import engine_render
from gpubox.errors import GpuboxError
from gpubox.events import Emitter
from gpubox.ledger import Ledger
from gpubox.phases import Phases
from gpubox.ship.bundle import adapter_bundle
from gpubox.targets.base import PlanContext
from gpubox.targets.prepare import DeployPrepared, prepare
from gpubox.targets.sagemaker import engine_env, render
from gpubox.targets.sagemaker.apply import bundle_phases
from gpubox.targets.sagemaker.instance_walk import SGLANG_NOTE, InstanceWalk, copy_fit, recommended_rows
from gpubox.targets.sagemaker.plan_warnings import plan_warnings, quality_risk, update_warning
from gpubox.targets.sagemaker.target import availability, fit_error, walk_prefer
from gpubox.targets.sagemaker.update import UPDATE_DOWN_MIN
from tests.harness.helpers import (
    DIT56_COMBINED_144GB,
    SGLANG_DEP,
    WAN21,
    WAN22,
    WAN22_ID,
    WAN22_STAGED,
    ZIMAGE,
    ZIMAGE_STAGED,
    pipeline_files,
    sglang_render,
    wan22_render,
)

P4D, G6E, G6E8, G6 = "ml.p4d.24xlarge", "ml.g6e.xlarge", "ml.g6e.8xlarge", "ml.g6.xlarge"
DEP, WAN, ZIM = SGLANG_DEP, WAN22_ID, "Tongyi-MAI/Z-Image-Turbo"
# SGLang registers this model by name with DiT layerwise offload in auto and memory modes (engines/sglang.json
# dit_layerwise): [engine_args] model_id gives the hand-built combined shape its settings
STREAMED = {"model_id": "MiniMax-H3"}
VIDEO = Selection("text-to-video", "sglang", "gpu", "SGLang serves the repo's WanPipeline natively", "")
IMAGE = Selection("text-to-image", "sglang", "gpu", "SGLang serves the repo's ZImagePipeline natively", "")
COMBINED = sizing.diffusion_size(*DIT56_COMBINED_144GB)
WAN_FILES = parse({n for n, _ in WAN22_STAGED}, pipeline_files(WAN22))
ZIM_FILES = parse({n for n, _ in ZIMAGE_STAGED}, pipeline_files(ZIMAGE))
COMBINED_FILES = parse(
    {"part/diffusion_pytorch_model.safetensors"},
    {"transformer/config.json": json.dumps(DIT56_COMBINED_144GB[1]).encode()},
)


def cfg(model: str = WAN, **kw: Any) -> AppConfig:
    base: dict[str, Any] = {
        "deployment": DEP,
        "app": "wan",
        "model": model,
        "revision": "b8fff73",
        "template": "",
        "target": "sagemaker",
    }
    return AppConfig(**{**base, **kw})


def video(instance: str = P4D, **kw):
    return wan22_render(instance=instance, **kw)


def image(instance: str = P4D, **kw):
    return sglang_render("text-to-image", ZIM, ZIM_FILES, ZIMAGE_STAGED, instance=instance, **kw)


def combined(instance: str = P4D, **kw):
    return sglang_render(
        "text-to-video", "org/combined", COMBINED_FILES, DIT56_COMBINED_144GB[0], instance=instance, **kw
    )


def argv(eng) -> list[str]:
    return json.loads(eng.env["GPUBOX_SGLANG_ARGV"])


def refused(fn, *a, **kw) -> GpuboxError:
    with pytest.raises(GpuboxError) as e:
        fn(*a, **kw)
    assert e.value.cls == "preflight" and e.value.fix
    return e.value


def warned(eng, instance: str = P4D, sel: Selection = VIDEO) -> dict[str, str]:
    """plan_warnings' messages by code, for an sglang render with no request planned yet."""
    contract = catalog.load().contract(sel.task, "sglang", deployment=DEP)
    out = plan_warnings(DEP, sel, eng, instance, [], contract, {}, region="us-east-1", goal="balanced")
    return {w["code"]: w["message"] for w in out}


def meta(repo: str = WAN, staged=WAN22_STAGED, tag: str = "text-to-video") -> HubMeta:
    return HubMeta(
        repo=repo,
        sha="0" * 40,
        library_name="diffusers",
        pipeline_tag=tag,
        architectures=(),
        tags=(),
        gated=False,
        files=tuple(staged),
    )


def test_the_sizes_are_stored_safetensors_bytes_per_folder():
    wan = sizing.diffusion_size(WAN22_STAGED, WAN_FILES.dit_config)
    assert (wan.total, wan.dit, wan.heads) == (34_179_863_648, 19_999_234_632, 24)
    assert sizing.diffusion_size(ZIMAGE_STAGED, ZIM_FILES.dit_config).heads == 30  # n_heads
    assert (COMBINED.total, COMBINED.dit, COMBINED.heads) == (144_016_376_436, 72_008_188_218, 56)  # no transformer*
    two = [
        ("transformer/a.safetensors", 4),
        ("transformer_2/b.safetensors", 6),
        ("transformer.safetensors", 1),
        ("vae/c.safetensors", 3),
        ("transformer/d.bin", 100),
    ]
    assert sizing.diffusion_size(two, {"num_heads": True, "n_heads": 0, "num_attention_heads": "x"}) == (
        sizing.DiffusionSize(14, 10, None)
    )


def test_fit_error_sizes_sglang_by_its_own_layout():
    """C1: the generic check holds the weights to one GPU (34.18 GB x 1.5 against one A100); sglang's own layout
    spreads them over the type's GPUs."""
    wan = DeployPrepared(VIDEO, WAN_FILES, Path(), {}, None, list(WAN22_STAGED), 34_179_863_648)
    assert not copy_fit(P4D, wan.size, cpu_size=wan.size, family="sglang")["ok"]
    layouts: dict = {}
    assert fit_error(cfg(), wan, meta(), P4D, cpu_size=0, accept=False, layouts=layouts) is None
    assert layouts[P4D].gpus == 8
    zim = DeployPrepared(IMAGE, ZIM_FILES, Path(), {}, None, list(ZIMAGE_STAGED), 32_832_339_790)
    assert fit_error(cfg(ZIM), zim, meta(ZIM, ZIMAGE_STAGED), G6E, cpu_size=0, accept=False) is None
    big = DeployPrepared(VIDEO, COMBINED_FILES, Path(), {}, None, list(DIT56_COMBINED_144GB[0]), COMBINED.total)
    e = fit_error(cfg("org/combined"), big, meta("org/combined"), G6E, cpu_size=0, accept=False)
    assert e is not None and e.code == "model-too-large"
    # a type with fewer GPUs than gpus asks is skipped, not a refusal of the plan
    e = fit_error(cfg(gpus=4), wan, meta(), G6E, cpu_size=0, accept=False)
    assert e is not None and e.code == "too-many-gpus"


def test_wan_5b_on_p4d_runs_one_replica_over_every_gpu(gpubox_home):
    eng = video()
    lay = eng.sglang
    assert (lay.gpus, lay.replicas, lay.split, lay.fsdp, lay.fits, lay.mode) == (8, 1, None, False, True, "auto")
    assert 19_999_234_632 <= sizing.FSDP_SHARE * 42.94967296e9 == 21_474_836_480  # no FSDP
    per = sizing.per_gpu(sizing.diffusion_size(WAN22_STAGED, WAN_FILES.dit_config), 8, False)
    assert int(per) == 21_771_813_259 and per <= sizing.RESIDENT_SHARE * 42.94967296e9 == 36_507_222_016
    assert argv(eng) == ["--num-gpus", "8", "--performance-mode", "auto", "--served-model-name", DEP]
    assert lay.why == "video: each job over every GPU of its replica"
    assert eng.env["GPUBOX_SGLANG_OUTPUT"] == "video" and eng.ic["NumberOfAcceleratorDevicesRequired"] == 8
    assert render.per_instance(P4D, eng.ic) == 1 and eng.layout is None and warned(eng) == {}


def test_the_env_is_the_adapters_and_lints():
    """I1: every name is an engine env name render.lint allows; the bind and port are the adapter's test overrides,
    never written; the repo's own case names the link SGLang's rules read."""
    env = video().env
    assert env == {
        "GPUBOX_MODEL_ID": WAN,
        "GPUBOX_REVISION": "b8fff73",
        "GPUBOX_WEIGHTS": render.WEIGHTS_MOUNT,
        "GPUBOX_SGLANG_OUTPUT": "video",
        "GPUBOX_SGLANG_ARGV": env["GPUBOX_SGLANG_ARGV"],
        "PYTHONPATH": "/opt/ml/model",
        "SGLANG_PLUGINS": "gpubox",
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "OPT_OUT_TRACKING": "true",
    }
    plugin = set(engine_env.SGLANG_PLUGIN)  # render.lint passes these on sglang's container only, at these values
    assert set(env) - plugin <= engine_env.ENGINE_ENV_NAMES and not plugin & engine_env.ENGINE_ENV_NAMES
    assert engine_env.forbidden(env) == [] and {k: env[k] for k in plugin} == engine_env.SGLANG_PLUGIN
    assert not {"GPUBOX_SGLANG_BIND", "GPUBOX_SGLANG_PORT"} & engine_env.ENGINE_ENV_NAMES
    assert image().env["GPUBOX_SGLANG_OUTPUT"] == "image"


def test_the_speed_keys_reach_sglang_serve_and_the_card_as_accepted_risks():
    """spec 2026-11-09: [engine_args] enable_torch_compile and attention_backend are `sglang serve` flags, cache_dit is
    SGLANG_CACHE_DIT_ENABLED in its env (not a flag); all three wait for --accept-quality-risk, and the plan's warning
    names each."""
    app = cfg(ZIM, engine_args={"enable_torch_compile": True, "attention_backend": "fa3", "cache_dit": True})
    kw: dict[str, Any] = {"instance": P4D, "weights_bytes": 0, "staged": ZIMAGE_STAGED}
    assert refused(engine_render, IMAGE, app, ZIM_FILES, **kw).code == "eval-gate-required"
    eng = engine_render(IMAGE, app, ZIM_FILES, accept_quality_risk=True, **kw)
    assert argv(eng)[-4:] == ["--attention-backend", "fa3", "--enable-torch-compile", "true"], argv(eng)
    assert "--cache-dit" not in argv(eng) and eng.env["SGLANG_CACHE_DIT_ENABLED"] == "true"
    assert (
        set(eng.env) - set(engine_env.SGLANG_PLUGIN) <= engine_env.ENGINE_ENV_NAMES
    )  # what render.lint allows (the 2026-11-09 run's refusal)
    off = engine_render(IMAGE, cfg(ZIM, engine_args={"cache_dit": False}), ZIM_FILES, **kw)
    assert "SGLANG_CACHE_DIT_ENABLED" not in off.env
    risks = ("attention_backend", "cache_dit=true", "enable_torch_compile=true")
    assert quality_risk(IMAGE, app.engine_args) == risks
    contract = catalog.load().contract(IMAGE.task, "sglang", deployment=DEP)
    out = plan_warnings(DEP, IMAGE, eng, P4D, [], contract, app.engine_args, region="us-east-1", goal="balanced")
    assert {w["code"]: w["message"] for w in out}["quality-risk"] == "accepted unevaluated: " + ", ".join(risks)


def test_sp_split():
    assert [sizing.sp_split(h, n) for h, n in ((12, 8), (30, 8), (30, 4), (7, 8))] == [(4, 2), (2, 4), (2, 2), (1, 8)]
    assert {sizing.sp_split(h, n) for h, n in ((24, 8), (56, 8), (None, 8), (12, 1))} == {None}


def test_twelve_heads_get_ulysses_four_ring_two():
    files = parse({n for n, _ in WAN22_STAGED}, {**pipeline_files(WAN22), **pipeline_files(WAN21)})
    assert files.dit_config["num_attention_heads"] == 12
    eng = video(files=files)
    assert eng.sglang.split == (4, 2)
    assert argv(eng)[:6] == ["--num-gpus", "8", "--ulysses-degree", "4", "--ring-degree", "2"]
    assert "Ulysses 4 x ring 2: the DiT's 12 heads don't split 8 ways" in eng.sglang.why


def test_z_image_on_p4d_fills_the_node_with_replicas():
    eng = image()
    lay = eng.sglang
    assert (lay.gpus, lay.replicas, lay.split, lay.fsdp, lay.fits) == (1, 8, None, False, True)
    assert sizing.per_gpu(sizing.diffusion_size(ZIMAGE_STAGED, {}), 1, False) == 32_832_339_790
    assert argv(eng)[:6] == ["--num-gpus", "8", "--dp-size", "8", "--use-fsdp-inference", "false"]
    assert lay.why == "images: a replica on the fewest GPUs that hold it, replicas fill the instance"


@pytest.mark.parametrize(
    ("instance", "replicas"),
    [("ml.g6e.12xlarge", 4), ("ml.g6e.48xlarge", 8), ("ml.p4de.24xlarge", 8), ("ml.p5.48xlarge", 8)],
)
def test_replicas_say_no_fsdp_so_sglangs_auto_mode_cant_turn_it_on(instance, replicas):
    """I5 (review I1): on these types each GPU has the 40 GiB Z-Image's pipeline asks before SGLang's auto mode turns
    FSDP (and CFG parallel) on by itself, whatever --dp-size says (auto_tune.py:345-363); a set flag stops it
    (_has_explicit_dit_residency, :850-854)."""
    eng = image(instance)
    assert (eng.sglang.gpus, eng.sglang.replicas, eng.sglang.fsdp) == (1, replicas, False)
    args = argv(eng)
    assert args[args.index("--use-fsdp-inference") + 1] == "false" and args.count("--use-fsdp-inference") == 1
    four = argv(video(gpus=4))  # video replicas too
    assert four[four.index("--use-fsdp-inference") + 1] == "false"
    assert "--use-fsdp-inference" not in argv(video())  # one replica: SGLang's own choice


def test_fsdp_runs_one_replica(gpubox_home):
    """I5: SGLang's FSDP mesh spans the world, so FSDP never runs beside replicas."""
    eng = image(gpus=8)
    lay = eng.sglang
    assert (lay.gpus, lay.replicas, lay.split, lay.fsdp) == (8, 1, (2, 4), True)
    assert sizing.diffusion_size(ZIMAGE_STAGED, {}).dit == 24_619_690_888 > sizing.FSDP_SHARE * 42.94967296e9
    assert sizing.per_gpu(sizing.diffusion_size(ZIMAGE_STAGED, {}), 8, True) == 4_104_042_473.75
    args = argv(eng)
    assert args[:2] == ["--num-gpus", "8"] and "--dp-size" not in args
    assert args[args.index("--use-fsdp-inference") + 1] == "true"
    assert "FSDP shards the 24.6 GB DiT over the 8 GPUs, one replica" in lay.why and "gpus = 8" in lay.why
    # a 30 GB DiT fits only from 2 GPUs, and only with FSDP: one FSDP replica over the node
    dit30 = sizing.DiffusionSize(40 * 10**9, 30 * 10**9, 24)
    assert not sizing.per_gpu(dit30, 1, False) <= sizing.RESIDENT_SHARE * 42.94967296e9
    lay = sglang_layout(P4D, dit30, video=False, goal="balanced", gpus=None, raw_args={})
    assert (lay.gpus, lay.replicas, lay.fsdp, lay.fits) == (8, 1, True, True)
    assert lay.why.startswith("images: one replica over every GPU, as no fewer GPUs hold it without FSDP; ")
    lay = sglang_layout(P4D, dit30, video=False, goal="balanced", gpus=2, raw_args={})
    assert (lay.gpus, lay.replicas, lay.fsdp) == (2, 1, True)
    billed = warned(replace(image(), sglang=lay), sel=IMAGE)["instance-billed-whole"]
    assert "SGLang uses 2 of its 8 GPUs, and the other 6 sit idle and are billed too" in billed


def test_the_combined_shape_shards_its_dit_on_p4d():
    eng = combined()
    lay = eng.sglang
    assert (lay.gpus, lay.replicas, lay.split, lay.fsdp, lay.fits) == (8, 1, None, True, True)
    assert sizing.per_gpu(COMBINED, 8, True) == 18_002_047_054.5
    assert argv(combined(engine_args={"model_variant": "fl2va"}))[-2:] == ["--model-variant", "fl2va"]


def test_ring_needs_flash_attention_for_the_head_dim():
    """cuda.py:748-793: FlashAttention is the default only on sm80 to sm90 and for head dims 32 to 256 in steps of 32;
    layer.py:866-873 refuses ring on the SDPA fallback, so a ring split there fails at start."""
    cases = (((8, 0), 128), ((8, 0), 16), ((9, 0), 64), ((8, 9), 96), ((7, 5), 128), ((10, 0), 128), ((12, 0), 128))
    assert [sizing.ring_backend(cc, d) for cc, d in cases] == [True, False, True, True, False, False, False]


def test_the_head_dim_is_read_like_the_heads():
    assert sizing.diffusion_size([], {"num_attention_heads": 12, "attention_head_dim": 128}).head_dim == 128
    assert sizing.diffusion_size([], {"n_heads": 30, "dim": 3840}).head_dim == 128
    assert sizing.diffusion_size([], {"num_heads": 2, "hidden_size": 30}).head_dim == 15
    assert sizing.diffusion_size([], {"num_heads": 4, "hidden_size": 30}).head_dim is None
    assert sizing.diffusion_size([], {}).head_dim is None


def test_a_head_dim_without_flash_attention_splits_ulysses_only():
    """T2 2026-11-17 on p4d: 2 heads of head dim 16 set Ulysses 2 x ring 4 over 8 GPUs, which SGLang refuses at start.
    Ulysses only (2 GPUs a replica) and the rest as replicas; a 12-head, head dim 128 model keeps Ulysses 4 x ring 2."""
    tiny = sizing.DiffusionSize(3 * 10**9, 2 * 10**9, 2, 16)
    lay = sglang_layout(P4D, tiny, video=True, goal="balanced", gpus=None, raw_args={})
    assert (lay.gpus, lay.replicas, lay.split, lay.fits) == (2, 4, None, True)
    assert lay.why.endswith("no ring kernel for head dim 16 on ml.p4d.24xlarge: Ulysses only")
    real = sizing.DiffusionSize(3 * 10**9, 2 * 10**9, 12, 128)
    lay = sglang_layout(P4D, real, video=True, goal="balanced", gpus=None, raw_args={})
    assert (lay.gpus, lay.replicas, lay.split) == (8, 1, (4, 2))
    twelve = sizing.DiffusionSize(3 * 10**9, 2 * 10**9, 12, 16)
    lay = sglang_layout(P4D, twelve, video=True, goal="balanced", gpus=None, raw_args={})
    assert (lay.gpus, lay.replicas, lay.split) == (4, 2, None)


def test_an_unknown_head_dim_keeps_the_split():
    unknown = sizing.DiffusionSize(3 * 10**9, 2 * 10**9, 2, None)
    lay = sglang_layout(P4D, unknown, video=True, goal="balanced", gpus=None, raw_args={})
    assert (lay.gpus, lay.replicas, lay.split) == (8, 1, (2, 4))


def test_a_ring_split_without_flash_attention_is_refused_when_the_user_fixes_it():
    tiny = sizing.DiffusionSize(3 * 10**9, 2 * 10**9, 2, 16)
    err = refused(sglang_layout, P4D, tiny, video=False, goal="balanced", gpus=8, raw_args={})
    assert err.code == "ring-unsupported" and "ring 4" in err.cause and "gpus" in err.fix
    err = refused(
        sglang_layout,
        P4D,
        tiny,
        video=True,
        goal="balanced",
        gpus=None,
        raw_args={"ulysses_degree": 2, "ring_degree": 4},
    )
    assert err.code == "ring-unsupported" and "ring_degree" in err.fix


def test_speed_and_manual_keep_a_reserve_on_each_gpu():
    """T2 2026-10-24: the 144 GB audio+video shape under FSDP at speed held its 18 GB a 40 GB A100, and NCCL's buffers
    and the VAE decode ran out; auto offloads, and an 80 GB A100 keeps the reserve."""
    for mode in ("speed", "manual"):
        e = refused(combined, engine_args={"performance_mode": mode})
        assert e.code == "headroom-too-small" and e.fix.startswith(
            '[engine_args] performance_mode = "auto" or "memory"'
        )
        assert f"in SGLang's {mode} mode" in e.cause and "about 18.0 GB of weights on each GPU" in e.cause
        assert "leaving 24.9 GB, under the 25.8 GB" in e.cause  # 0.6 of 42.95 GB
    assert combined(engine_args={"performance_mode": "auto"}).sglang.fsdp
    assert combined("ml.p4de.24xlarge", engine_args={"performance_mode": "speed"}).sglang.mode == "speed"
    # without FSDP every GPU holds every component: Z-Image's 32.8 GB on one L40S leaves 15.2 GB of 48 GB
    e = refused(image, G6E, engine_args={"performance_mode": "speed"})
    assert e.code == "headroom-too-small" and "about 32.8 GB of weights on each GPU" in e.cause
    big = DeployPrepared(VIDEO, COMBINED_FILES, Path(), {}, None, list(DIT56_COMBINED_144GB[0]), COMBINED.total)
    speed = cfg("org/combined", engine_args={"performance_mode": "speed"})
    e = fit_error(speed, big, meta("org/combined"), P4D, cpu_size=0, accept=False)  # the walk skips the type
    assert e is not None and e.code == "headroom-too-small"


def test_offload_when_only_host_memory_holds_it(gpubox_home):
    """Review I2: SGLang streams a DiT too big for a GPU layer by layer only for the models it registers for that mode
    (engines.SglangCaps.layerwise_modes); a DiT that fits a GPU whole is moved on whole for any model."""
    eng = combined(G6E8, engine_args=STREAMED)
    lay = eng.sglang
    assert (lay.gpus, lay.fits, lay.streams, lay.mode) == (1, False, True, "auto")
    assert sizing.per_gpu(COMBINED, 1, False) > sizing.RESIDENT_SHARE * 47.999614976e9  # 40_799_672_729.6
    assert COMBINED.total <= sizing.HOST_SHARE * 256 * 2**30  # 219_902_325_555.2: one rank, one pinned copy
    msg = warned(eng, G6E8)["sglang-offload"]
    assert msg.startswith(
        "the model (about 144.0 GB as stored) doesn't fit the instance's GPUs; SGLang streams the "
        "DiT from host memory layer by layer each step"
    )
    assert "name a type with more GPU memory (instance_type)" in msg
    whole = video("ml.g6.4xlarge")  # the 20 GB DiT fits an L4 whole (20.4 GB), the 34.2 GB model doesn't
    assert (whole.sglang.fits, whole.sglang.streams) == (False, False)
    assert "moves each component onto the GPUs as it runs" in warned(whole, "ml.g6.4xlarge")["sglang-offload"]
    # a model SGLang streams only in memory mode: plan says so at auto, and plans it at goal cost (memory)
    memory_only = {"model_id": "Wan2.2-TI2V-5B-Diffusers"}
    e = refused(combined, G6E8, engine_args=memory_only)
    assert e.code == "model-too-large" and 'or [engine_args] performance_mode = "memory"' in e.fix
    assert combined(G6E8, engine_args=memory_only, goal="cost").sglang.streams


def test_nothing_holds_it_is_model_too_large():
    e = refused(combined, G6E8)  # a DiT too big for a GPU, of a model SGLang doesn't stream
    assert e.code == "model-too-large" and e.cause.startswith(
        "its DiT is about 72.0 GB as stored, over the 40.8 GB a GPU of ml.g6e.8xlarge holds"
    )
    assert "gpubox can't confirm that SGLang streams this model's DiT from host memory in auto mode" in e.cause
    assert "one SGLang knows only by family may" in e.cause and "performance_mode" not in e.fix
    e = refused(combined, G6E, engine_args=STREAMED)  # streamed, but the host's 32 GiB don't hold it
    assert "about 144.0 GB as stored" in e.cause and "1 SGLang rank(s) pins its own copy" in e.cause
    assert "over the host's 27.5 GB" in e.cause
    e = refused(combined, gpus=1, engine_args=STREAMED)  # 8 replicas of 1 GPU: 8 pinned copies, over 1152 GiB
    assert "each of its 8 SGLang rank(s) pins its own copy in host memory, about 1152.1 GB" in e.cause
    e = refused(image, G6)  # Z-Image's 24.6 GB DiT is over an L4's 20.4 GB, and SGLang doesn't stream it
    assert e.code == "model-too-large" and "its DiT is about 24.6 GB as stored, over the 20.4 GB" in e.cause


def test_the_walk_picks_the_cheapest_type_that_holds_it():
    """Z-Image with no instance_type: the cheaper types' GPUs are too small for its DiT (SGLang streams no Z-Image
    DiT), and an offload type would rank after every type that holds it on its GPUs."""
    p = DeployPrepared(IMAGE, ZIM_FILES, Path(), {}, None, list(ZIMAGE_STAGED), 32_832_339_790)
    layouts: dict = {}
    ranked = InstanceWalk(
        instances.of_accelerator("gpu"),
        region="us-east-1",
        fit_check=lambda t: fit_error(
            cfg(ZIM), p, meta(ZIM, ZIMAGE_STAGED), t, cpu_size=0, accept=False, layouts=layouts
        ),
        prefer=walk_prefer(IMAGE, "balanced", layouts),
    ).ranked()
    rates = instances.rates("us-east-1")
    assert G6 not in ranked
    holding = [t for t in ranked if layouts[t].fits]
    assert (
        ranked[0] == min(holding, key=rates.__getitem__) and (instances.load()[ranked[0]].gpu or {})["model"] == "L40S"
    )
    assert ranked[0] == G6E  # no cheaper catalog row holds it: their GPUs don't hold its DiT, which SGLang won't stream
    assert not [t for t in ranked if rates[t] < rates[G6E]]


def test_gpus_sets_a_replicas_gpus(gpubox_home):
    four = video(gpus=4)
    assert (four.sglang.gpus, four.sglang.replicas) == (4, 2)
    assert argv(four)[:4] == ["--num-gpus", "8", "--dp-size", "2"]
    three = video(gpus=3)
    assert (three.sglang.gpus, three.sglang.replicas) == (3, 2)
    assert argv(three)[:4] == ["--num-gpus", "6", "--dp-size", "2"]
    assert "instance-billed-whole" not in warned(four)
    billed = warned(three)["instance-billed-whole"]
    assert "gpubox runs 2 SGLang replicas on it, 3 GPUs each, and the other 2 sit idle" in billed
    every = image(gpus="all")
    assert (every.sglang.gpus, every.sglang.replicas) == (8, 1) and 'gpus = "all" in gpubox.toml' in every.sglang.why
    assert refused(video, gpus=9).code == "too-many-gpus"


def test_goal_picks_auto_except_cost():
    """I9: SGLang's auto for every goal but cost, which gets memory; [engine_args] performance_mode wins."""
    assert [video(goal=g).sglang.mode for g in ("balanced", "latency", "throughput", "cost")] == [
        "auto",
        "auto",
        "auto",
        "memory",
    ]
    assert combined(G6E8, goal="balanced", engine_args=STREAMED).sglang.mode == "auto"  # the offload layout too
    speed = video("ml.p5en.48xlarge", goal="cost", engine_args={"performance_mode": "speed"})  # keeps the reserve
    assert speed.sglang.mode == "speed" and argv(speed).count("--performance-mode") == 1
    assert argv(speed)[argv(speed).index("--performance-mode") + 1] == "speed"


def test_the_users_split_and_fsdp_win():
    """M1, M9: [engine_args] as the TOML gives them: ints, and a TOML bool."""
    both = video(engine_args={"ulysses_degree": 2, "ring_degree": 4})
    assert both.sglang.split == (2, 4) and "Ulysses 2 x ring 4: [engine_args]" in both.sglang.why
    args = argv(both)
    assert args.count("--ulysses-degree") == args.count("--ring-degree") == 1 and args[2:6] == [
        "--ulysses-degree",
        "2",
        "--ring-degree",
        "4",
    ]
    assert video(engine_args={"ulysses_degree": 2}).sglang.split == (2, 4)
    assert video(engine_args={"ring_degree": 2}).sglang.split == (4, 2)
    e = refused(video, engine_args={"ulysses_degree": 3})
    assert e.code == "gpus-dont-split" and "ulysses_degree = 3" in e.cause
    e = refused(video, engine_args={"ulysses_degree": 2, "ring_degree": 2})
    assert e.code == "gpus-dont-split" and "ulysses_degree = 2 and ring_degree = 2" in e.cause
    # FSDP off leaves the 72 GB DiT whole on each A100: SGLang streams it for no such model, and where it would, each
    # of the 8 ranks pins its own 144 GB copy, over the host's 1152 GiB (review I2: model-too-large either way)
    assert refused(combined, engine_args={"use_fsdp_inference": False}).cause.startswith("its DiT is about 72.0 GB")
    e = refused(combined, engine_args={"use_fsdp_inference": False, **STREAMED})
    assert "each of its 8 SGLang rank(s) pins its own copy" in e.cause
    fsdp_off = argv(video(gpus=4, engine_args={"use_fsdp_inference": False}))  # the user's false, said once
    assert (
        fsdp_off.count("--use-fsdp-inference") == 1 and fsdp_off[fsdp_off.index("--use-fsdp-inference") + 1] == "false"
    )


def test_sglang_plans_its_availability_and_update_lines():
    """I3, final review #2: the p4d T2's measured start (730.2 s, rounded up to a 5-minute mark), no longer an estimate."""
    a = availability("sglang", "gpu", instance=P4D)
    assert a["update_down_min"] == UPDATE_DOWN_MIN["sglang", "gpu"] and "update_down_estimate" not in a
    w = update_warning([{"kind": "inference-component", "action": "delete"}], "sglang", "gpu", None, P4D)
    sglang_min = UPDATE_DOWN_MIN["sglang", "gpu"]
    assert w is not None and f"about {sglang_min} min while" in w["message"] and "estimate" not in w["message"]
    w = update_warning([{"kind": "inference-component", "action": "delete"}], "sglang", "gpu", None, G6E8)
    assert w is not None and f"about {sglang_min} min (an estimate, carried over from ml.p4d.24xlarge)" in w["message"]


@pytest.mark.parametrize("mode", ["speed", "manual"])
def test_speed_and_manual_never_plan_an_offload(mode):
    """Re-review N1: SGLang's speed keeps every component on the GPUs, and manual offloads none, so a model that doesn't
    fit is refused (the walk skips the type), naming the modes that offload."""
    whole = video("ml.g6.4xlarge")  # auto: its DiT fits an L4 whole, so SGLang moves each component on as it runs
    assert (whole.sglang.fits, whole.sglang.streams) == (False, False)
    e = refused(video, "ml.g6.4xlarge", engine_args={"performance_mode": mode})
    assert e.code == "model-too-large" and f"SGLang's {mode} mode keeps it all on the GPUs" in e.cause
    assert 'performance_mode = "auto" or "memory"' in e.fix
    assert video("ml.p5en.48xlarge", engine_args={"performance_mode": mode}).sglang.fits  # holds it and the reserve


def test_goal_cost_ranks_an_offload_type_by_price_alone():
    """Review M7: as vLLM's, goal cost (SGLang's memory mode) never walks past a cheaper type for speed."""
    offload = combined(G6E8, engine_args=STREAMED).sglang
    assert offload is not None and not walk_prefer(IMAGE, "balanced", {G6E8: offload})(G6E8)
    assert walk_prefer(IMAGE, "cost", {G6E8: offload})(G6E8)


def test_the_recommender_leaves_sglang_to_plan():
    assert recommended_rows(cfg(), VIDEO, WAN_FILES, 1, 1, region="us-east-1") == ([], SGLANG_NOTE)


def test_unstaged_components_follow_sglangs_start_check():
    assert unstaged_components(WAN_FILES, WAN22_STAGED) == []
    no_vae = [(n, s) for n, s in WAN22_STAGED if not n.startswith("vae/")]
    assert unstaged_components(WAN_FILES, no_vae) == ["vae"]
    modular = parse(
        set(),
        {
            "modular_model_index.json": json.dumps(
                {
                    "_blocks_class_name": "X",
                    "transformer": ["diffusers", "T", {"subfolder": "transformer"}],
                    "vae": ["diffusers", "V", {}],
                    "guider": [None, None, {}],
                }
            ).encode()
        },
    )
    assert unstaged_components(modular, [("transformer/a.safetensors", 1)]) == ["vae"]  # guider names no class
    bare = parse(set(), {"model_index.json": b'{"_class_name": "XPipeline", "_diffusers_version": "0.38.0"}'})
    assert unstaged_components(bare, [("vae/c.json", 1)]) == ["transformer"]  # no component: SGLang's two
    assert unstaged_components(parse(set(), {"config.json": b"{}"}), []) == []  # no model index: one model


def ctx(gpubox_home, tmp_path, staged=WAN22_STAGED, **kw) -> PlanContext:
    app = cfg(revision="0" * 40, **kw)
    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": str(tmp_path)})
    files = parse({n for n, _ in staged}, pipeline_files(WAN22))
    return PlanContext(
        "deploy",
        app,
        UserConfig(),
        "us-east-1",
        Detection(meta(staged=staged), "text-to-video", "gpu", files),
        app_dir=tmp_path,
    )


def test_more_than_one_instance_is_refused(gpubox_home, tmp_path):
    """R2: a job's state lives in its copy, so at most one instance; prepare (plan_deploy's first step, no AWS
    call) holds it. The plan's bundle is gpubox's adapter."""
    e = refused(prepare, ctx(gpubox_home, tmp_path, preset="auto", scale_max=2))
    assert (e.code, e.fix) == ("jobs-one-instance", "remove [scale] max") and "[scale] max = 2" in e.cause
    for kw in ({}, {"preset": "auto", "scale_max": 1}, {"preset": "fixed", "scale_max": 2, "target": "eks"}):
        p = prepare(ctx(gpubox_home, tmp_path, **kw))
        assert p.sel.engine == "sglang" and p.bundle is not None and p.bundle.sha256 == adapter_bundle().sha256


def test_a_component_folder_plan_doesnt_stage_is_refused(gpubox_home, tmp_path):
    no_vae = [(n, s) for n, s in WAN22_STAGED if not n.startswith("vae/")]
    e = refused(prepare, ctx(gpubox_home, tmp_path, staged=no_vae))
    assert e.code == "sglang-component-not-staged" and "vae" in e.cause and "model_files" in e.fix


def test_a_model_index_without_its_diffusers_version_is_refused(gpubox_home, tmp_path):
    """Review M5: SGLang refuses it at start (runtime/utils/hf_*_utils.py:701-702), so plan does."""
    index = {k: v for k, v in WAN_FILES.model_index.items() if k != "_diffusers_version"}
    texts = {**pipeline_files(WAN22), "model_index.json": json.dumps(index).encode()}
    c = ctx(gpubox_home, tmp_path)
    assert c.detection is not None
    e = refused(prepare, replace(c, detection=replace(c.detection, files=parse(set(c.detection.files.present), texts))))
    assert (e.code, e.fix) == ("bad-repo-file", "pick another revision")
    assert (
        e.cause
        == "the repo's model_index.json has no _diffusers_version, and SGLang 0.5.22 refuses to start without one"
    )


def test_the_apply_builds_the_adapter_bundle_not_the_app_dir(gpubox_home):
    """An sglang plan's bundle request is gpubox's own adapter (no app dir to read): a gpubox whose adapter changed
    since the plan is refused before any upload."""
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    plan = {"deployment": DEP, "plan_hash": "h", "contract": {"engine": "sglang"}}
    req = {"kind": "bundle", "name": "b", "action": "create", "request": {"Sha256": "0" * 64}}
    with pytest.raises(GpuboxError) as e:
        bundle_phases(Phases(em), plan, [req], aws=None, s3=None, ledger=Ledger(state.ledger_path(DEP)), app_dir=None)
    assert e.value.code == "plan-changed" and "gpubox's SGLang adapter changed" in e.value.cause
