"""SGLang's selection (plan Task 2): a diffusion task's repo, its model_index.json class or SGLang's repo-name table, the
overlay and quantized refusals, the GPU, and the settings-by-family warning. Pure, on the Hub-copied fixtures
(tests/harness/helpers.py) and the vendored engines/sglang.json."""

import json
from collections import defaultdict

import pytest

from gpubox import engines, instances
from gpubox.contracts import catalog
from gpubox.contracts.select import SelectionRefused, select
from gpubox.detect.configs import parse
from gpubox.detect.hub import HubMeta
from gpubox.detect.rules import choose_task, staged_bytes
from tests.harness.helpers import WAN21, WAN22, WAN22_STAGED, ZIMAGE, ZIMAGE_STAGED, pipeline_files

CAPS = engines.SglangCaps.load()
WAN = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"


def plan(repo=WAN, tag="text-to-video", texts=None, staged=WAN22_STAGED, **kw):
    """select on a repo with the Wan2.2 fixture's files (or `texts`, by repo path), as plan reads them."""
    texts = pipeline_files(WAN22) if texts is None else texts
    files = parse({n for n, _ in staged} | set(texts), texts)
    m = HubMeta(
        repo=repo,
        sha="0" * 40,
        library_name="diffusers",
        pipeline_tag=tag,
        architectures=(),
        tags=(),
        gated=False,
        files=staged,
    )
    return select(m, files, choice=choose_task(m, files), weights_bytes=staged_bytes(m), **kw)


def refused(**kw) -> SelectionRefused:
    with pytest.raises(SelectionRefused) as e:
        plan(**kw)
    assert e.value.cls == "preflight" and e.value.fix
    return e.value


def with_dit(extra: dict) -> dict[str, bytes]:
    texts = pipeline_files(WAN22)
    dit = {**json.loads(texts["transformer/config.json"]), **extra}
    return {**texts, "transformer/config.json": json.dumps(dit).encode()}


def test_the_fixtures_staged_sizes_are_the_researchs():
    def per_folder(staged):
        out = defaultdict(int)
        for path, size in staged:
            if path.endswith(".safetensors"):
                out[path.split("/")[0]] += size
        return dict(out)

    assert per_folder(WAN22_STAGED) == {
        "transformer": 19_999_234_632,
        "text_encoder": 11_361_851_208,
        "vae": 2_818_777_808,
    }
    assert per_folder(ZIMAGE_STAGED) == {
        "transformer": 24_619_690_888,
        "text_encoder": 8_044_982_000,
        "vae": 167_666_902,
    }
    heads = {n: json.loads(pipeline_files(n)["transformer/config.json"]) for n in (WAN22, WAN21, ZIMAGE)}
    assert (heads[WAN22]["num_attention_heads"], heads[WAN22]["num_layers"]) == (24, 30)
    assert (heads[WAN21]["num_attention_heads"], heads[ZIMAGE]["n_heads"]) == (12, 30)


def test_a_native_video_pipeline_selects_sglang():
    sel = plan()
    assert (sel.task, sel.engine, sel.accelerator) == ("text-to-video", "sglang", "gpu")
    assert "WanPipeline" in sel.reason and sel.warnings == ()
    image = plan(
        repo="Tongyi-MAI/Z-Image-Turbo", tag="text-to-image", texts=pipeline_files(ZIMAGE), staged=ZIMAGE_STAGED
    )
    assert (image.task, image.engine) == ("text-to-image", "sglang") and "ZImagePipeline" in image.reason


@pytest.mark.parametrize("path", ["model_index.json", "modular_model_index.json", "transformer/config.json"])
def test_a_broken_diffusion_file_refuses_only_an_sglang_repo(path):
    """Final review #4: a diffusion file that isn't valid JSON refuses a repo that routes to SGLang (bad-repo-file);
    a vLLM-shaped repo that carries one plans as before the branch, the file ignored."""
    from gpubox.errors import GpuboxError
    from tests.unit.test_select import LLM, pick, repo

    with pytest.raises(GpuboxError) as e:
        plan(texts={**pipeline_files(WAN22), path: b"{nope"})
    assert e.value.code == "bad-repo-file" and path in e.value.cause
    chat = pick("chat", repo(LLM, tokenizer_config_dot_json={"chat_template": "{{ m }}"}, **{path: b"{nope"}))
    assert chat.engine == "vllm"


def test_the_image_text_to_video_tag_is_image_to_video():
    sel = plan(tag="image-text-to-video")
    assert (sel.task, sel.engine) == ("image-to-video", "sglang")


def test_a_pattern_repo_selects_its_pipeline():
    """SGLang's repo-name table comes before model_index.json (registry.get_model_info): the table's pipeline."""
    first = next(p for p in CAPS.patterns if "/" in p and not CAPS.needs_overlay(p))
    sel = plan(repo=first, texts={"model_index.json": b'{"_class_name": "XModularPipeline"}'})
    assert sel.engine == "sglang" and CAPS.patterns[first] in sel.reason


def test_an_overlay_repo_is_refused():
    """I6: SGLang would fetch the overlay repo at start. Its local-directory rule compares short names with case; the
    Hub's IDs ignore case, so the source under any case is refused too, and another org's lower-cased copy isn't."""
    for source in sorted(CAPS.overlay_ids):
        for repo in (source, source.lower(), "acme/" + source.rsplit("/", 1)[1]):
            e = refused(repo=repo)
            assert e.code == "sglang-needs-overlay" and 'task = "custom"' in e.fix, repo
        short = source.rsplit("/", 1)[1]
        if short != short.lower():
            assert plan(repo="acme/" + short.lower()).engine == "sglang", source
    # a direct overlay repo (SGLang's model_overlay.py): its manifest names the source model SGLang fetches at start
    direct = refused(repo="acme/my-video-model", staged=(*WAN22_STAGED, ("_overlay/overlay_manifest.json", 468)))
    assert direct.code == "sglang-needs-overlay"


def test_a_pipeline_sglang_lacks_is_refused_with_the_custom_fix():
    e = refused(
        repo="acme/x", tag="text-to-image", texts={"model_index.json": b'{"_class_name": "StableDiffusionPipeline"}'}
    )
    assert (e.code, e.engine) == ("engine-not-for-model", "sglang") and "StableDiffusionPipeline" in e.cause
    assert 'task = "custom"' in e.fix and "on a GPU" in e.fix and "requirements.txt" in e.fix
    assert e.fix[1:] in catalog.load().refused["image-to-image"]  # the catalog's sentence, in one place
    none = refused(repo="acme/x", texts={})
    assert none.code == "engine-not-for-model" and "no model_index.json (or" in none.cause


def test_a_modular_model_index_names_the_pipeline_when_there_is_no_model_index():
    """SGLang reads modular_model_index.json when model_index.json is absent (hf_diffusers_utils.py
    _local_model_index_path), and model_index.json when both are there."""
    modular = {"modular_model_index.json": b'{"_class_name": "WanPipeline"}'}
    sel = plan(repo="acme/x", texts=modular)
    assert sel.engine == "sglang" and "WanPipeline" in sel.reason
    both = {**modular, "model_index.json": b'{"_class_name": "StableDiffusionPipeline"}'}
    assert refused(repo="acme/x", texts=both).code == "engine-not-for-model"


def modular(spec: dict) -> dict[str, bytes]:
    """A hand-built modular_model_index.json whose vae component loads from `spec`."""
    doc = {"_class_name": "WanPipeline", "vae": ["diffusers", "AutoencoderKLWan", spec]}
    return {"modular_model_index.json": json.dumps(doc).encode()}


def test_a_modular_component_in_another_subfolder_is_refused():
    """SGLang's _read_model_index refuses, at start, a component whose subfolder isn't its own name."""
    e = refused(repo="acme/x", texts=modular({"pretrained_model_name_or_path": "acme/x", "subfolder": "vae_2"}))
    assert e.code == "engine-not-for-model" and "subfolder" in e.cause and "vae_2" in e.cause
    assert plan(repo="acme/x", texts=modular({"pretrained_model_name_or_path": "acme/x"})).engine == "sglang"  # its own


def test_a_modular_component_from_another_repo_is_refused():
    """SGLang loads each component from this repo's folder of its name: another repo's is never fetched."""
    e = refused(repo="acme/x", texts=modular({"pretrained_model_name_or_path": "other/y", "subfolder": "vae"}))
    assert e.code == "engine-not-for-model" and "other/y" in e.cause and 'task = "custom"' in e.fix
    same = modular({"pretrained_model_name_or_path": "ACME/X", "subfolder": "vae"})  # the Hub's IDs ignore case
    assert plan(repo="acme/x", texts=same).engine == "sglang"


def test_a_quantized_diffusion_checkpoint_is_refused():
    assert refused(repo="acme/x-4bit").code == "sglang-quantized"  # SGLang's own name test
    dit = refused(texts=with_dit({"quantization_config": {"quant_method": "fp8"}}))  # M12: the DiT's config
    assert dit.code == "sglang-quantized" and "fp8" in dit.cause and "unquantized" in dit.fix
    assert "gpubox hasn't checked SGLang" in dit.cause and "serves only unquantized" in dit.cause
    root = {**pipeline_files(WAN22), "config.json": b'{"quantization_config": {"quant_method": "awq"}}'}
    assert refused(texts=root).code == "sglang-quantized"  # not select's vLLM-only refusal: SGLang's rule


def test_a_cpu_type_is_refused():
    e = refused(instance_type=instances.picks("cpu")[0])
    assert e.code == "engine-needs-gpu" and "GPU type" in e.fix


def test_a_fine_tune_under_another_name_warns():
    sel = plan(repo="acme/my-video-model")
    assert [w["code"] for w in sel.warnings] == ["sglang-settings-by-family"]
    assert "WanPipeline" in sel.warnings[0]["message"] and "model_id" in sel.warnings[0]["message"]
    assert plan(repo="acme/my-video-model", engine_args={"model_id": "Wan2.2-TI2V-5B-Diffusers"}).warnings == ()
    e = refused(repo="acme/my-video-model", engine_args={"model_id": "Wan2.2-TI2V-5B"})  # SGLang would ignore it
    assert e.code == "engine-arg-bad-value" and "Wan2.2-TI2V-5B" in e.cause
    assert refused(engine_args={"num_gpus": 2}).code == "engine-arg-forbidden"  # the engine's [engine_args] check


def test_image_to_image_stays_refused():
    e = refused(tag="image-to-image")
    assert (e.code, e.engine) == ("task-refused", "")


SD3 = {"model_index.json": b'{"_class_name": "StableDiffusion3Pipeline"}'}


def test_a_repo_no_family_detector_matches_is_refused():
    """Neither registered by name nor matched by a family detector (registry._get_config_info step 3), on the path the
    adapter gives SGLang or the pipeline's name: SGLang finds no settings and won't start under --backend sglang."""
    e = refused(repo="acme/my-image-model", tag="text-to-image", texts=SD3)
    assert e.code == "engine-not-for-model" and "StableDiffusion3Pipeline" in e.cause and "wouldn't start" in e.cause
    assert "model_id" in e.fix and 'task = "custom"' in e.fix
    named = plan(
        repo="acme/my-image-model",
        tag="text-to-image",
        texts=SD3,
        engine_args={"model_id": "stable-diffusion-3-medium"},
    )
    assert named.engine == "sglang" and named.warnings == ()  # SGLang's --model-id step comes first


def test_a_look_alike_of_an_id_sglangs_name_steps_skip_is_picked_by_family():
    """SGLang's name steps skip its excluded IDs (SENSENOVA_U1_MODEL_IDS): a repo holding one's short name gets its
    settings by family, so it is warned, or refused when no family matches (Task 2's concern 1)."""
    short = next(iter(CAPS.name_excluded)).rsplit("/", 1)[1]
    assert [w["code"] for w in plan(repo=f"acme/{short}-ft").warnings] == ["sglang-settings-by-family"]
    assert refused(repo=f"acme/{short}-ft", tag="text-to-image", texts=SD3).code == "engine-not-for-model"
