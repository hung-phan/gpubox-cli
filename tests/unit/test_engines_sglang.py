"""The SGLang pin (engines.lock.json) and its contract file (engines/sglang.json, scripts/probe_engines.py read_sglang):
the image, its hardware rules, and SGLang's own name rules as engines.SglangCaps.pipeline_of, by_name and needs_overlay apply them
to a repo ID."""

import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import pytest

from gpubox import engines
from gpubox.engines import images
from gpubox.errors import GpuboxError

REPO = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location("probe_engines", REPO / "scripts" / "probe_engines.py")
assert _SPEC is not None and _SPEC.loader is not None
probe = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(probe)

DIGEST = "sha256:a06e65cab2acbc14fbede521a8b2939a3504849ae7fe2c6e6526810d6967daad"


def test_the_lock_pins_sglang_by_digest():
    e = images.lock()["sagemaker"]["sglang"]
    assert images.DIGEST_URI.match(e["uri"]) and e["uri"].endswith("/sglang@" + DIGEST)
    assert (e["family"], e["version"], e["accelerator"]) == ("sglang", "0.5.22", "gpu")
    assert e["tag"] == "0.5.22-gpu-py312-cu130-ubuntu24.04-sagemaker"
    assert e["public_mirror"] == "public.ecr.aws/deep-learning-containers/sglang"
    assert images.engine("sglang").ami == images.GPU_4_1
    assert images.engine("sglang").cc == ("8.0", "8.6", "8.9", "9.0", "10.0", "10.3", "12.0")
    assert images.for_instance("ml.p4d.24xlarge", "sglang").key == "sglang"


def test_sglang_has_no_cpu_variant_and_needs_cc_8():
    with pytest.raises(GpuboxError) as e:
        images.variant("sglang", "cpu")
    assert e.value.code == "engine-unavailable"
    with pytest.raises(GpuboxError) as e:
        images.for_instance("ml.g4dn.xlarge", "sglang")
    assert e.value.code == "instance-not-allowed" and "compute capability 7.5" in e.value.cause


def test_sglang_json_is_sealed_and_names_the_locked_image():
    doc = json.loads((REPO / "src/gpubox/engines/sglang.json").read_text(encoding="utf-8"))
    assert probe.seal(doc) == doc  # the seal recomputes: no hand edit
    assert doc["image"] == images.engine("sglang").uri and doc["version"] == images.engine("sglang").version
    assert "SGLANG_BUILD_COMMIT" in doc["source"] and probe.SGLANG_KEYS == ("sglang",)


def test_the_pinned_pipelines():
    caps = engines.SglangCaps.load()
    assert {"WanPipeline", "ZImagePipeline", "StableDiffusion3Pipeline", "MiniMaxH3Pipeline"} <= caps.pipelines
    assert "DiffusersPipeline" not in caps.pipelines  # the generic fallback is not a native pipeline
    assert caps.version == "0.5.22" and len(caps.overlay_ids) == 6
    assert caps.telemetry_opt_out == "OPT_OUT_TRACKING"
    assert set(caps.patterns.values()) <= caps.pipelines  # every table entry is native (a bump that breaks this shows)
    assert all(h == h.lower() for h in caps.hub_ids) and engines.SglangCaps.load() is caps  # read once, then cached


def test_pipeline_of_follows_sglangs_order():
    caps = engines.SglangCaps.load()
    assert caps.pipeline_of("Wan-AI/Wan2.2-TI2V-5B-Diffusers", "WanPipeline") == "WanPipeline"
    first = next(k for k in caps.patterns if "/" in k)
    assert caps.pipeline_of(first.upper(), "XModularPipeline") == caps.patterns[first]  # the table first
    short = first.rsplit("/", 1)[1]
    assert caps.pipeline_of("acme/" + short, "") == caps.patterns[first]  # a "/" pattern's short name
    bare = next(k for k in caps.patterns if "/" not in k)
    assert caps.pipeline_of(f"acme/my-{bare}-ft", "") == caps.patterns[bare]  # a substring
    assert caps.pipeline_of("acme/x", "StableDiffusionPipeline") is None
    gone = replace(caps, patterns={"acme/x": "GonePipeline"})  # a table entry SGLang has no native pipeline for
    assert gone.pipeline_of("acme/x", "WanPipeline") is None  # its fallback: model_index.json isn't read
    assert caps.pipeline_of("acme/x", "") is None


def test_layerwise_modes_follow_sglangs_name_steps():
    """The modes SGLang streams a DiT in, by the ID registry._get_config_info's name steps pick (engines/sglang.json
    dit_layerwise): model_id's short name first, else the longest registered ID inside the repo's short name; none by
    family, and only what tied IDs agree on."""
    caps = engines.SglangCaps.load()
    assert caps.layerwise_modes("Wan-AI/Wan2.2-TI2V-5B-Diffusers") == {"memory"}
    assert caps.layerwise_modes("acme/Wan2.2-T2V-A14B-Diffusers-ft") == {"auto", "memory"}
    assert caps.layerwise_modes("Tongyi-MAI/Z-Image-Turbo") == frozenset()  # registered, not streamed
    assert caps.layerwise_modes("acme/my-wan-ft") == frozenset()  # by family only
    assert caps.layerwise_modes("acme/x", "MiniMax-H3") == {"auto", "memory"}  # model_id's registered name
    two = replace(
        caps,
        hub_ids=frozenset({"a/m-x", "b/m-x"}),
        name_excluded=frozenset(),
        dit_layerwise={"a/m-x": frozenset({"auto", "memory"}), "b/m-x": frozenset({"memory"})},
    )
    assert two.layerwise_modes("acme/m-x-ft") == {"memory"}  # an equal-length tie: what both say
    longer = replace(two, hub_ids=frozenset({"a/m-x", "bb/m-x"}), dit_layerwise={"a/m-x": frozenset({"memory"})})
    assert longer.layerwise_modes("acme/m-x") == frozenset()  # the longest ID wins: bb/m-x, not streamed


def test_by_name_matches_sglangs_short_names():
    caps = engines.SglangCaps.load()
    assert caps.by_name("Wan-AI/Wan2.2-TI2V-5B-Diffusers")
    assert caps.by_name("acme/Wan2.2-TI2V-5B-Diffusers-ft")  # a registered short name inside
    assert not caps.by_name("acme/my-video-model")


def test_needs_overlay_matches_ids_and_short_names():
    caps = engines.SglangCaps.load()
    for source in caps.overlay_ids:
        assert caps.needs_overlay(source)
        assert caps.needs_overlay("acme/" + source.rsplit("/", 1)[1])  # model_overlay.py's basename rule
        assert caps.needs_overlay(source.upper())  # the Hub's IDs ignore case: the same repo
    assert not caps.needs_overlay("acme/x")
    mixed = next(short for s in sorted(caps.overlay_ids) if (short := s.rsplit("/", 1)[1]) != short.lower())
    assert not caps.needs_overlay("acme/" + mixed.lower())  # the basename rule compares with case, as SGLang


def write(root: Path, files: dict[str, str]) -> Path:
    for rel, src in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(src, encoding="utf-8")
    return root


GEN = "multimodal_gen"


def test_the_probe_reads_source_text_only(tmp_path):
    t = write(
        tmp_path,
        {
            f"{GEN}/runtime/pipelines/a.py": (
                "class Base:\n    pipeline_name: str\n\n\n"
                'class A(Base):\n    pipeline_name = "APipeline"\n\n\n'
                'class Fallback(Base):\n    pipeline_name = "DiffusersPipeline"\n'
            ),
            f"{GEN}/registry.py": (
                'KNOWN_NON_DIFFUSERS_DIFFUSION_MODEL_PATTERNS: dict = {"org/c-model": "CPipeline", "b-model": "BPipeline"}\n'
            ),
            f"{GEN}/runtime/utils/model_overlay.py": (
                'BUILTIN_MODEL_OVERLAY_REGISTRY = {"Org/D-Model": {"overlay_repo_id": "x/D-overlay"}}\n'
            ),
            f"{GEN}/configs/pipeline_configs/base.py": (
                "class Base:\n    dmd_denoising_steps: list | None = field(default=None)\n\n"
                "    def get_model_deployment_config(self):\n        return ModelDeploymentConfig()\n"
            ),
            f"{GEN}/configs/pipeline_configs/a.py": (
                "from sglang.multimodal_gen.configs.pipeline_configs.d import is_d\n\n"
                "class P(Base):\n    def get_model_deployment_config(self):\n"
                "        return ModelDeploymentConfig(dit_layerwise_offload_modes=('memory',), x=1)\n\n"
                "class Q(P):\n    dmd_denoising_steps: list | None = field(default_factory=lambda: [1])\n\n"
                'PATHS = ["Org/E-Model"]\n\n\ndef register():\n'
                '    register_configs(sampling_param_cls=S, pipeline_config_cls=P, hf_model_paths=["Org/A-Model"])\n'
                "    register_configs(sampling_param_cls=S, pipeline_config_cls=P, hf_model_paths=PATHS)\n"
                '    register_configs(sampling_param_cls=S, pipeline_config_cls=Q, hf_model_paths=["Org/F-Dmd"])\n'
                '    register_configs(sampling_param_cls=S, pipeline_config_cls=Base, hf_model_paths=["Org/G-Plain"])\n'
                "    register_configs(sampling_param_cls=S, pipeline_config_cls=P, model_detectors=[\n"
                "        lambda hf_id: 'a-model' in hf_id.lower() and 'edit' not in hf_id.lower(),\n"
                "        lambda p: p.lower() == 'apipeline' or any(k in p.lower() for k in ('b1', 'b2')),\n"
                "        is_c,\n"
                "    ])\n\n\n"
                "def is_c(model_id):\n"
                "    squashed = model_id.lower().replace('-', '').replace('_', '')\n"
                "    return re.search('c[0-9]', squashed) is not None and not is_d(model_id)\n"
            ),
            f"{GEN}/configs/pipeline_configs/d.py": "def is_d(m):\n    return 'd' in m.lower().rstrip('/').split('/')[-1]\n",
            f"{GEN}/configs/sensenova_u1.py": 'SENSENOVA_U1_MODEL_IDS = {"Org/Look-Alike"}\n',
        },
    )
    assert probe.read_sglang(t) == {
        "pipelines": ["APipeline"],
        "patterns": [["org/c-model", "CPipeline"], ["b-model", "BPipeline"]],  # SGLang's order, not sorted
        "overlay_ids": ["Org/D-Model"],
        "hub_ids": ["Org/A-Model", "Org/E-Model", "Org/F-Dmd", "Org/G-Plain"],
        "detectors": [  # a lambda, any() over a tuple, a function of the file calling one imported from a sibling
            ["all", ["in", "lower", "a-model"], ["not", ["in", "lower", "edit"]]],
            ["any", ["eq", "lower", "apipeline"], ["any", ["in", "lower", "b1"], ["in", "lower", "b2"]]],
            ["all", ["re", "squash", "c[0-9]"], ["not", ["in", "short", "d"]]],
        ],
        # the nearest class's modes along its bases, lower-cased IDs; none for a DMD-distilled config or SGLang's default
        "dit_layerwise": {"org/a-model": ["memory"], "org/e-model": ["memory"]},
        "name_excluded": ["org/look-alike"],  # lower-cased
        "flags": [],
        "telemetry_opt_out": "",
    }
    for source, why in (
        (
            (
                "class R(Base):\n    def get_model_deployment_config(self):\n        return replace(super().x())\n\n"
                "register_configs(pipeline_config_cls=R, hf_model_paths=['x/y'])\n"
            ),
            r"get_model_deployment_config isn't one ModelDeploymentConfig",
        ),
        (
            "register_configs(pipeline_config_cls=Missing, hf_model_paths=[])\n",
            r"pipeline_config_cls Missing isn't a class of the pipeline configs",
        ),
        (
            "register_configs(pipeline_config_cls=Base, hf_model_paths=['Org/A-Model'])\n",
            r"Org/A-Model is registered with two DiT layerwise answers",
        ),
    ):
        write(tmp_path, {f"{GEN}/configs/pipeline_configs/broken.py": source})
        with pytest.raises(SystemExit, match=r"broken\.py: .*" + why):
            probe.read_sglang(t)
    write(tmp_path, {f"{GEN}/configs/pipeline_configs/broken.py": "def register(:\n"})
    with pytest.raises(SystemExit, match=r"broken\.py.*doesn't parse"):
        probe.read_sglang(t)
    write(tmp_path, {f"{GEN}/configs/pipeline_configs/broken.py": "register_configs(hf_model_paths=paths())\n"})
    with pytest.raises(SystemExit, match=r"broken\.py: paths\(\) isn't a literal"):
        probe.read_sglang(t)
    write(
        tmp_path, {f"{GEN}/configs/pipeline_configs/broken.py": "from x import P\nregister_configs(hf_model_paths=P)\n"}
    )
    with pytest.raises(SystemExit, match=r"broken\.py: hf_model_paths=P isn't assigned in this file"):
        probe.read_sglang(t)
    for detector, why in (
        ("lambda m: m.startswith('x')", r"can't read as data: m\.startswith"),  # not a test gpubox reads
        ("lambda m: 'x' in m", r"can't read as data: 'x' in m"),  # not lower-cased: not one of SGLang's texts
        ("undefined", r"can't read as data: undefined"),  # neither a lambda nor a function of the file
        ("lambda m: re.search('x', m.lower(), re.I) is not None", r"can't read as data: re\.search"),  # its flags
        ("f", r"the model detector f isn't text assignments and a return"),
    ):
        source = f"def f(m):\n    print(m)\n    return True\n\n\nregister_configs(model_detectors=[{detector}])\n"
        write(tmp_path, {f"{GEN}/configs/pipeline_configs/broken.py": source})
        with pytest.raises(SystemExit, match=r"broken\.py: .*" + why):
            probe.read_sglang(t)


def test_the_name_steps_skip_sglangs_excluded_ids():
    """registry._get_config_info steps 2 and 2b skip SENSENOVA_U1_MODEL_IDS: a repo holding such an ID's short name
    gets its settings by family, as one SGLang doesn't register (the look-alike case, Task 2's concern 1)."""
    caps = engines.SglangCaps.load()
    excluded = next(iter(caps.name_excluded))
    assert excluded in caps.hub_ids
    assert not caps.by_name("acme/" + excluded.rsplit("/", 1)[1] + "-ft")
    assert replace(caps, name_excluded=frozenset()).by_name("acme/" + excluded.rsplit("/", 1)[1] + "-ft")


def test_by_family_runs_sglangs_detectors_on_the_path_and_the_pipeline():
    caps = engines.SglangCaps.load()
    assert caps.by_family("/m/acme/my-video-model", "WanPipeline")  # "wanpipeline" in the pipeline's name
    assert not caps.by_family("/m/acme/my-image-model", "StableDiffusion3Pipeline")
    assert caps.by_family("/m/acme/stable-diffusion-3-medium-ft", "StableDiffusion3Pipeline")  # in the path
    one = replace(caps, detectors=(["all", ["re", "squash", "ab[0-9]"], ["not", ["in", "short", "edit"]]],))
    assert one.by_family("/m/acme/A-B_7", "")  # "-" and "_" squashed out
    assert not one.by_family("/m/acme/a-b7-edit", "")  # the short name holds "edit"
    assert replace(caps, detectors=(["eq", "lower", "xpipeline"],)).by_family("/m/a/b", "XPipeline")
