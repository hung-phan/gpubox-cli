"""The repo files detection reads (Task 6), parsed from bytes: no Hub here (the Hub path is in integration/hub)."""

import json

import pytest

from gpubox.detect.configs import RepoFiles, parse
from gpubox.detect.hub import HubMeta
from gpubox.errors import GpuboxError


def j(obj) -> bytes:
    return json.dumps(obj).encode()


def test_it_parses_the_files_and_finds_module_configs():
    files = parse(
        {"config.json", "modules.json", "1_Pooling/config.json", "tokenizer_config.json"},
        {
            "config.json": j({"architectures": ["XForSequenceClassification"], "id2label": {"0": "LABEL_0"}}),
            "modules.json": j(
                [
                    {"idx": 0, "path": "", "type": "sentence_transformers.models.Transformer"},
                    {"idx": 1, "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
                ]
            ),
            "1_Pooling/config.json": j({"pooling_mode_cls_token": True}),
            "tokenizer_config.json": j({"chat_template": "{{ messages }}", "mask_token": "[MASK]"}),
        },
    )
    assert files.config["architectures"] == ["XForSequenceClassification"]
    assert files.module_config("Pooling") == {"pooling_mode_cls_token": True}
    assert files.chat_template == "{{ messages }}" and files.tokenizer_config["mask_token"] == "[MASK]"
    assert files.has("modules.json") and not files.has("2_Normalize")


def test_a_chat_template_comes_from_any_of_its_three_homes():
    assert parse({"chat_template.jinja"}, {"chat_template.jinja": b"{{ x }}"}).chat_template == "{{ x }}"
    assert (
        parse({"chat_template.json"}, {"chat_template.json": j({"chat_template": "{{ y }}"})}).chat_template
        == "{{ y }}"
    )
    listed = parse(
        {"tokenizer_config.json"},
        {
            "tokenizer_config.json": j(
                {"chat_template": [{"name": "default", "template": "{{ z }}"}, {"name": "tool_use", "template": "t"}]}
            )
        },
    )
    assert listed.chat_template == "{{ z }}"


def test_bad_json_is_a_preflight_error_naming_the_file():
    with pytest.raises(GpuboxError) as e:
        parse({"config.json"}, {"config.json": b"{nope"})
    assert e.value.code == "bad-repo-file" and "config.json" in e.value.cause


def test_empty_is_empty():
    assert RepoFiles.EMPTY.config == {} and RepoFiles.EMPTY.modules == [] and RepoFiles.EMPTY.chat_template == ""


def meta(files) -> HubMeta:
    return HubMeta(
        repo="org/m",
        sha="0" * 40,
        library_name=None,
        pipeline_tag=None,
        architectures=(),
        tags=(),
        gated=False,
        files=tuple(files),
    )


def test_the_small_files_vllm_also_reads_are_fetched_when_listed():
    """Re-review N2: vLLM 0.31.1 reads hf_quant_config.json (ModelOpt 0.29 and before) when config.json has no
    quantization_config, so the reader fetches it, capped like the others, when the listing has it."""
    from gpubox.detect.configs import _wanted

    listed = meta([("config.json", 10), ("hf_quant_config.json", 10), ("model.safetensors", 100)])
    assert _wanted(listed, []) == ["config.json", "hf_quant_config.json"]
    assert "hf_quant_config.json" not in _wanted(meta([("config.json", 10)]), [])


def test_the_sentence_encoder_config_is_the_first_vllm_finds():
    """Re-review N4: vLLM 0.31.1 tries each sentence-encoder config name in its order (vllm.json max_len
    encoder_config_files) and takes the first that isn't empty; the reader fetches each when listed."""
    from gpubox import engines
    from gpubox.detect.configs import _wanted

    first, second = engines.VllmCaps.load().encoder_config_files[:2]
    assert _wanted(meta([("config.json", 10), (second, 10)]), []) == ["config.json", second]
    files = parse({first, second}, {first: j({}), second: j({"max_seq_length": 128, "do_lower_case": False})})
    assert files.encoder_config == {"max_seq_length": 128, "do_lower_case": False}
    assert parse({first}, {first: j({"max_seq_length": 64})}).encoder_config == {"max_seq_length": 64}
    assert RepoFiles.EMPTY.encoder_config == {}


def test_a_listed_file_over_the_cap_is_refused_before_any_download():
    from gpubox.detect.configs import MAX_FILE, _download

    with pytest.raises(GpuboxError) as e:
        _download(meta([("config.json", MAX_FILE + 1)]), "config.json")
    assert e.value.code == "repo-file-too-large"


def test_an_unreachable_hub_is_hub_unavailable(tmp_path):
    """HF_HUB_OFFLINE with an empty cache, in a child process (the library reads the variable at import): the real
    hf_hub_download refuses the read with no network call, as it does for a user offline. Coverage follows the child
    (pyproject: patch = ["subprocess"]). Final review F4: one code and one fix rule with hub.fetch (hub.hub_failure)."""
    import os
    import subprocess
    import sys

    code = (
        "from gpubox.detect.configs import _download\n"
        "from gpubox.detect.hub import HubMeta\n"
        "from gpubox.errors import GpuboxError\n"
        "m = HubMeta(repo='org/m', sha='0' * 40, library_name=None, pipeline_tag=None, architectures=(), tags=(),"
        " gated=False, files=(('config.json', 10),))\n"
        "try:\n    _download(m, 'config.json', tries=1)\nexcept GpuboxError as e:\n    print(e.code)\n    print(e.fix)\n"
    )
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_HOME": str(tmp_path)}
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=60, check=True)
    assert r.stdout.strip().splitlines() == ["hub-unavailable", "check your network, or retry in a minute"]


def test_bytes_over_the_cap_are_refused_without_being_parsed():
    """Cap + 1 bytes that would be a bad-repo-file if parsed are refused as too large instead; at the cap they parse."""
    from gpubox.detect.configs import MAX_FILE

    bad = b"{nope" + b" " * (MAX_FILE - 5)
    assert len(bad) == MAX_FILE
    with pytest.raises(GpuboxError) as e:
        parse({"config.json"}, {"config.json": bad})
    assert e.value.code == "bad-repo-file"  # at the cap it is parsed (and fails as JSON)
    with pytest.raises(GpuboxError) as e:
        parse({"config.json"}, {"config.json": bad + b" "})
    assert e.value.code == "repo-file-too-large"


def test_a_file_name_and_json_error_are_escaped():
    with pytest.raises(GpuboxError) as e:
        parse({"x"}, {"x\x1b[31m.json": b"{nope"})
    assert "\x1b" not in e.value.cause and "\\u{001B}" in e.value.cause


def test_a_link_out_of_the_cache_is_refused(tmp_path):
    from gpubox.detect.configs import _inside

    cache, outside = tmp_path / "cache", tmp_path / "outside.json"
    cache.mkdir()
    outside.write_text("{}")
    (cache / "inside.json").write_text("{}")
    (cache / "link.json").symlink_to(outside)
    assert _inside(cache / "inside.json", cache) == (cache / "inside.json").resolve()
    with pytest.raises(GpuboxError) as e:
        _inside(cache / "link.json", cache)
    assert e.value.code == "bad-repo-file"


def test_module_config_in_a_subfolder_and_default_pooling():
    files = parse(
        {"modules.json", "2_Dense/config.json", "1_Pooling/config.json"},
        {
            "modules.json": j([{"path": "2_Dense", "type": "x.Dense"}, "junk"]),
            "2_Dense/config.json": j({"out_features": 3}),
            "1_Pooling/config.json": j({"pooling_mode_mean_tokens": True}),
        },
    )
    assert files.module_config("Dense") == {"out_features": 3} and files.module_config("Normalize") == {}
    assert files.module_config("Pooling")["pooling_mode_mean_tokens"] is True  # TEI's default place, no Pooling module
    assert files.has("2_Dense") and files.generation_config == {} and files.st_config == {}


def test_a_module_path_with_a_dot_slash_or_a_trailing_slash_is_still_read():
    """audit 2026-11-17: a model's own modules.json writes its module path any of these ways, and gpubox asked the Hub
    for the raw path, so a "./2_Pooling" module's config.json was asked for under a name the Hub does not list and
    never came back (1_Pooling/config.json is the one exception: JSON_FILES asks for it by name regardless). Both the
    ask and the later lookup now name the file the Hub lists."""
    from gpubox.detect.configs import _wanted

    listed = meta([("config.json", 10), ("2_Pooling/config.json", 10)])
    for path in ("2_Pooling", "./2_Pooling", "2_Pooling/"):
        modules = [{"idx": 0, "path": path, "type": "sentence_transformers.models.Pooling"}]
        assert "2_Pooling/config.json" in _wanted(listed, modules)
        files = parse(
            {"modules.json", "2_Pooling/config.json"},
            {"modules.json": j(modules), "2_Pooling/config.json": j({"pooling_mode_cls_token": True})},
        )
        assert files.module_config("Pooling") == {"pooling_mode_cls_token": True}


def test_a_small_deeply_nested_file_is_bad_repo_file_not_a_crash():
    """About 200 KB, far under the cap: the JSON parser's recursion limit, not the size cap, stops it."""
    with pytest.raises(GpuboxError) as e:
        parse({"config.json"}, {"config.json": b"[" * 200_000})
    assert e.value.code == "bad-repo-file" and "config.json" in e.value.cause


def test_a_config_without_a_dtype_reads_the_weights_dtype_as_vllm_does():
    """Task 9 re-review 2 M-d: plan and init read config.json as vLLM reads its dtype: with the weights' dtype from
    the Hub's per-dtype parameter counts when it names none (sizing.with_weights_dtype). A named dtype, an unread
    config.json and counts that name no float dtype leave the files as they are."""
    from gpubox.detect.configs import with_weights_dtype

    bare = parse({"config.json"}, {"config.json": j({"model_type": "bert"})})
    filled = with_weights_dtype(bare, {"I64": 512, "F32": 33_360_000})
    assert filled.config == {"model_type": "bert", "torch_dtype": "float32"} and bare.config == {"model_type": "bert"}
    assert filled.present == bare.present
    named = parse({"config.json"}, {"config.json": j({"torch_dtype": "bfloat16"})})
    assert with_weights_dtype(named, {"F32": 1}) is named and with_weights_dtype(bare, {"I8": 1}) is bare
    assert with_weights_dtype(RepoFiles.EMPTY, {"F32": 1}) is RepoFiles.EMPTY  # no config.json: nothing to fill


def test_a_cached_file_over_the_cap_is_refused_from_its_size_before_any_read(tmp_path):
    """A sparse cap + 1 file in the real Hub cache layout, offline, in a child process (the cache path is read at
    import). The listing says 10 bytes, so the first check passes; the open file's size refuses it before any read,
    and json.loads is rigged to fail the child if anything is parsed."""
    import os
    import subprocess
    import sys

    from gpubox.detect.configs import MAX_FILE

    sha = "a" * 40
    snap = tmp_path / "models--org--m" / "snapshots" / sha
    snap.mkdir(parents=True)
    with (snap / "config.json").open("wb") as f:
        f.seek(MAX_FILE)
        f.write(b"\0")  # a sparse file of cap + 1 bytes
    code = (
        "import json\n"
        "json.loads = lambda *a, **k: (_ for _ in ()).throw(AssertionError('parsed'))\n"
        "from gpubox.detect.configs import _download\n"
        "from gpubox.detect.hub import HubMeta\n"
        "from gpubox.errors import GpuboxError\n"
        f"m = HubMeta(repo='org/m', sha='{sha}', library_name=None, pipeline_tag=None, architectures=(), tags=(),"
        " gated=False, files=(('config.json', 10),))\n"
        "try:\n    _download(m, 'config.json', tries=1)\nexcept GpuboxError as e:\n    print(e.code)\n"
    )
    env = {**os.environ, "HF_HUB_CACHE": str(tmp_path), "HF_HUB_OFFLINE": "1"}
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=60, check=True)
    assert r.stdout.strip() == "repo-file-too-large"


def test_every_file_transformers_reads_an_auto_map_from_is_read():
    """trust_remote_code's other-repo check sees each auto_map transformers' Auto classes resolve: the model's,
    tokenizer's, processor's, feature extractor's, image and video processor's config files."""
    hf = pytest.importorskip("transformers.utils")  # the Ray-Python suite has no transformers
    from transformers.tokenization_utils_base import TOKENIZER_CONFIG_FILE

    from gpubox.detect.configs import _wanted

    names = {
        hf.CONFIG_NAME,
        TOKENIZER_CONFIG_FILE,
        hf.PROCESSOR_NAME,
        hf.FEATURE_EXTRACTOR_NAME,
        hf.IMAGE_PROCESSOR_NAME,
        hf.VIDEO_PROCESSOR_NAME,
    }
    meta = HubMeta("o/m", "0" * 40, None, None, (), (), False, files=tuple((n, 1) for n in sorted(names)))
    assert set(_wanted(meta, [])) == names


def test_the_label_count_is_the_hub_config_rule():
    def labels(config: dict) -> int:
        return RepoFiles(docs={"config.json": config}).label_count

    assert labels({"id2label": {"0": "a", "1": "b", "2": "c"}}) == 3
    assert labels({"num_labels": 1}) == 1 and labels({}) == 2 and labels({"num_labels": "x"}) == 2
    assert labels({"id2label": {}, "num_labels": 4}) == 4 and labels({"num_labels": True}) == 2
