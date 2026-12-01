"""scripts/bump_engines.py's pure parts on literal tags and the real lock: the tag-series parser and "newer" ordering for
the lock's tag shapes (Ray's and vLLM's `-v<version>`, TEI's and HF vLLM's `<version>-<engine><version>-<suffix>`), the
CUDA major, the AMI rule, the per-entry verdict, and propose's version, thirdparty, freeze header and lock edit. The
registry reads and the docker probe are checked by real runs of `check` and `propose`, not here (no network in unit
tests)."""

import importlib.util
import json
from pathlib import Path

import botocore.session

REPO = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location("bump_engines", REPO / "scripts" / "bump_engines.py")
assert _SPEC is not None and _SPEC.loader is not None
bump = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bump)

RAY = "serve-ml-sagemaker-cpu-v1.5.0"
VLLM = "server-sagemaker-cuda-v2.6"
TEI = "2.0.1-tei1.9.4-gpu-py310-cu129-ubuntu24.04"
HF_VLLM = "0.30.0-transformers5.15.0-gpu-py312-cu130-ubuntu24.04"
GPU3, GPU4 = "al2-ami-sagemaker-inference-gpu-3-1", "al2023-ami-sagemaker-inference-gpu-4-1"


def test_series_shape_and_version_of_each_tag_shape():
    assert bump.series(RAY) == ("serve-ml-sagemaker-cpu-v#3", ((1, 5, 0),))
    assert bump.series(VLLM) == ("server-sagemaker-cuda-v#2", ((2, 6),))
    assert bump.series(TEI) == ("#3-tei#3-gpu-py#1-cu#1-ubuntu#2", ((2, 0, 1), (1, 9, 4), (310,), (129,), (24, 4)))


def test_newest_of_the_ray_series_is_numeric_and_skips_other_shapes():
    tags = [
        "serve-ml-sagemaker-cpu-v1.10.0",
        "serve-ml-sagemaker-cpu-v1.9.9",
        "serve-ml-sagemaker-cpu-v1.11",
        "serve-ml-sagemaker-cpu-v1.12.0-soci",
        "serve-ml-sagemaker-cuda-v1.13.0",
        "serve-ml-cpu-v1.14.0",
    ]
    assert bump.newest(RAY, tags) == "serve-ml-sagemaker-cpu-v1.10.0"  # 10 > 9, not "1.9.9" > "1.10.0"
    assert bump.newest(RAY, ["serve-ml-sagemaker-cpu-v1.4.13", RAY]) == RAY
    assert bump.newest(RAY, []) == RAY  # the pinned tag itself when nothing in the series is higher


def test_newest_of_the_vllm_series_keeps_two_parts():
    tags = ["server-sagemaker-cuda-v2.7", "server-sagemaker-cuda-v2.6.1", "server-sagemaker-cuda-v2.8-soci", VLLM]
    assert bump.newest(VLLM, tags) == "server-sagemaker-cuda-v2.7"


def test_newest_of_the_sglang_series_keeps_the_sagemaker_suffix():
    sglang = json.loads(bump.LOCK.read_text(encoding="utf-8"))["sagemaker"]["sglang"]["tag"]
    tags = [
        "0.5.23-gpu-py312-cu130-ubuntu24.04-sagemaker",
        "0.5.24-gpu-py312-cu130-ubuntu24.04-sagemaker-soci",
        "0.5.24-gpu-py312-cu130-ubuntu24.04-ec2",
        "0.5.21-gpu-py312-cu130-ubuntu24.04-sagemaker",
        sglang,
    ]
    assert bump.newest(sglang, tags) == "0.5.23-gpu-py312-cu130-ubuntu24.04-sagemaker"
    assert bump.LABELS["sglang"] == "sglang"  # propose reads the version from the image's framework label


def test_newest_of_the_tei_series_orders_left_to_right():
    tags = [
        "2.0.1-tei1.10.0-gpu-py310-cu129-ubuntu24.04",
        "2.0.1-tei1.9.5-gpu-py310-cu130-ubuntu24.04",
        "2.0.1-tei1.11.0-cpu-py310-ubuntu24.04",
        "2.0.1-tei1.12.0-gpu-py310-cu129-ubuntu24.04-sagemaker",
    ]
    assert bump.newest(TEI, tags) == "2.0.1-tei1.10.0-gpu-py310-cu129-ubuntu24.04"
    assert bump.newest(TEI, ["2.0.1-tei1.8.0-gpu-py312-cu130-ubuntu24.04"]) == TEI  # an older TEI on a newer Python


def test_a_new_keys_series_is_its_v_tags_alone():
    """M4b ruling 35: ray-llm's first pin is the newest serve-llm-cuda-v tag of the ray repository: never the rolling
    serve-llm-cuda, a -soci index, or another shape."""
    spec = bump.NEW["ray-llm"]
    tags = [
        "serve-llm-cuda",
        "serve-llm-cuda-v1",
        "serve-llm-cuda-v1.0",
        "serve-llm-cuda-v1.0.9",
        "serve-llm-cuda-v1.0.11",
        "serve-llm-cuda-v1.0.11-soci",
        "serve-ml-sagemaker-cuda-v1.5.2",
    ]
    assert bump.newest(spec["series"], tags) == "serve-llm-cuda-v1.0.11"
    assert (spec["repo"], spec["entry"]["family"], spec["entry"]["ami"]) == ("ray", "ray-llm", None)
    assert set(bump.NEW) & set(bump.json.loads(bump.LOCK.read_text())["sagemaker"]) == {"ray-llm"}  # pinned since


def test_cuda_major_from_the_tag_else_the_env():
    assert bump.cuda_major(TEI, {"CUDA_VERSION": "13.0.2"}) == "12"
    assert bump.cuda_major(HF_VLLM, {}) == "13"
    assert bump.cuda_major(VLLM, {"CUDA_VERSION": "13.0.2"}) == "13"
    assert bump.cuda_major(VLLM, {}) is None


def test_verdicts():
    old, new, newer, cpu = "sha256:a", "sha256:b", "sha256:c", (None, None)
    assert bump.verdict(old, RAY, old, RAY, old, None, cpu) == {"verdict": "unchanged", "tag": RAY, "digest": old}
    assert bump.verdict(old, RAY, new, RAY, new, None, cpu) == {
        "verdict": "tag rebuilt",
        "tag": RAY,
        "digest": new,
        "ami": None,
    }
    top = "serve-ml-sagemaker-cpu-v1.6.0"
    assert bump.verdict(old, RAY, old, top, newer, None, cpu) == {
        "verdict": "newer tag available",
        "tag": top,
        "digest": newer,
        "ami": None,
    }
    both = bump.verdict(old, RAY, new, top, newer, None, cpu)
    assert both["verdict"] == "newer tag available"
    assert both["rebuilt"] == new


def test_ami_for_keeps_the_pinned_ami_while_the_cuda_major_holds_else_takes_the_table_row():
    assert bump.ami_for(GPU4, "12", "12") == GPU4  # tei-cuda: cu129 on gpu-4-1 stays
    assert bump.ami_for(GPU3, "12", "13") == GPU4
    assert bump.ami_for(GPU4, "13", "12") == GPU3
    assert bump.ami_for(GPU4, "13", "14") is None  # no row: an AMI check by hand
    assert bump.ami_for(None, "12", "13") is None  # CPU


def test_the_verdict_proposes_the_ami_and_asks_for_a_check_only_for_a_major_with_no_row():
    old, new, v27 = "sha256:a", "sha256:b", "server-sagemaker-cuda-v2.7"
    held = bump.verdict(old, VLLM, old, v27, new, GPU4, ("13", "13"))
    assert held["ami"] == GPU4 and "ami_check" not in held
    moved = bump.verdict(old, RAY, old, "serve-ml-sagemaker-cuda-v2.0.0", new, GPU3, ("12", "13"))
    assert moved["ami"] == GPU4 and "ami_check" not in moved
    assert bump.verdict(old, VLLM, old, v27, new, GPU4, ("13", "14"))["ami_check"] == "AMI check needed (CUDA 13 -> 14)"
    assert "ami_check" in bump.verdict(old, VLLM, new, VLLM, new, GPU4, (None, None))  # unknown CUDA is checked
    assert "ami" not in bump.verdict(old, VLLM, old, VLLM, old, GPU4, ("13", "14"))  # unchanged: nothing to bump


def test_every_ami_is_one_sagemaker_takes():
    shape = (
        botocore.session.get_session().get_service_model("sagemaker").shape_for("ProductionVariantInferenceAmiVersion")
    )
    known = set(shape.metadata["enum"])
    assert set(bump.AMIS.values()) <= known
    lock = json.loads(bump.LOCK.read_text(encoding="utf-8"))
    assert {e["ami"] for e in lock["sagemaker"].values()} - {None} <= known


def test_version_from_tag_reads_the_run_at_the_old_versions_index():
    assert bump.version_from_tag(TEI, "1.9.4", "2.0.1-tei1.10.2-gpu-py310-cu129-ubuntu24.04") == "1.10.2"  # the 2nd
    assert bump.version_from_tag(HF_VLLM, "0.30.0", "0.31.1-transformers5.16.0-gpu-py312-cu130-ubuntu24.04") == "0.31.1"


def test_thirdparty_names_the_dist_infos():
    names = ["psutil-7.2.2.dist-info", "Typing_Extensions-4.0.dist-info"]
    assert bump.thirdparty(names) == ["psutil==7.2.2", "typing-extensions==4.0"]


def test_the_freeze_header_names_the_digest_where_the_lock_test_looks():
    digest = "sha256:" + "d" * 64
    text = bump.freeze_text("ray-cpu", digest, ["ray==2.59.0", "Jinja2==3.1.6", "aiohttp==3.0"], "2026-10-21")
    lines = text.splitlines()
    assert digest in lines[0] and "scripts/bump_engines.py propose, 2026-10-21" in lines[0]  # test_engines_lock's check
    assert (
        lines[1].startswith("# ")
        and lines[2:] == ["aiohttp==3.0", "Jinja2==3.1.6", "ray==2.59.0"]
        and text.endswith("\n")
    )


def test_lock_edit_changes_only_that_entrys_lines_and_edits_back_byte_for_byte():
    text = bump.LOCK.read_text(encoding="utf-8")
    lock = json.loads(text)
    was = lock["sagemaker"]["ray-cuda"]
    new = {
        **was,
        "uri": was["uri"].split("@")[0] + "@sha256:" + "e" * 64,
        "tag": "serve-ml-sagemaker-cuda-v9.9.9",
        "thirdparty": ["colorama==0.4.7", "psutil==7.2.2"],
    }
    edited = bump.lock_edit(text, "ray-cuda", new, "2099-01-01")  # a date the lock never has
    lines, after = text.splitlines(), edited.splitlines()
    assert len(lines) == len(after)
    first = next(i for i, line in enumerate(lines) if '"ray-cuda": {' in line)
    end = next(i for i, line in enumerate(lines) if '"vllm": {' in line)
    as_of = next(i for i, line in enumerate(lines) if '"as_of"' in line)
    changed = [i for i, (a, b) in enumerate(zip(lines, after, strict=True)) if a != b]
    assert changed[0] == as_of and len(changed) == 4 and all(first <= i < end for i in changed[1:])
    assert json.loads(edited)["sagemaker"]["ray-cuda"] == new
    assert bump.lock_edit(edited, "ray-cuda", was, lock["as_of"]) == text


def test_propose_keeps_an_entrys_cc_and_a_tag_or_version_move_reminds_to_re_read_the_arch_list():
    text = bump.LOCK.read_text(encoding="utf-8")
    was = json.loads(text)["sagemaker"]["vllm"]
    new = {
        **was,
        "uri": was["uri"].split("@")[0] + "@sha256:" + "e" * 64,
        "tag": "server-sagemaker-cuda-v9.9",
        "version": "9.9.9",
    }  # propose's `new`: the entry with what moved
    edited = bump.lock_edit(text, "vllm", new, "2099-01-01")
    cc = [line for line in text.splitlines() if line.strip().startswith('"cc"')]
    assert json.loads(edited)["sagemaker"]["vllm"]["cc"] == was["cc"] and all(line in edited for line in cc)
    note = bump.cc_reminder("vllm", was, new["tag"], "9.9.9")
    assert note.startswith(
        f"vllm: {was['tag']} -> {new['tag']} (vllm {was['version']} -> 9.9.9): re-read the new image's CUDA arch list"
    )
    assert bump.cc_reminder("vllm", was, new["tag"], was["version"]).startswith("vllm: ")  # a new tag may move the CUDA
    assert bump.cc_reminder("vllm", was, was["tag"], was["version"]) == ""  # a rebuilt tag: the same image line
    ray = json.loads(text)["sagemaker"]["ray-cuda"]
    assert bump.cc_reminder("ray-cuda", ray, "serve-ml-sagemaker-cuda-v9.9.9", "9.9.9") == ""  # no cc: its AMI's
