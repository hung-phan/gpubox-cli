"""The SGLang adapter's pure half (plan Task 3): the allowlist SGLang's request is built from, the images, extra's
placeholders and refusals, the job states, fetch, the queue cap, the sweep, the command and the repo-named link, its
bundle and its plugin hook. No SGLang here: an image job's state is the adapter's own table, and nothing below reaches
SGLang's port (tests/integration/local and the container tier do)."""

import ast
import base64
import importlib.metadata
import io
import json
import os
import re
import struct
import sys
import tarfile
import threading
import time
import zlib
from pathlib import Path

import pytest
from PIL import Image

from gpubox import engines
from gpubox.contracts import catalog
from gpubox.contracts.select import SGLANG_QUANT_NAMES
from gpubox.sglang_adapter import adapter, hook
from gpubox.sglang_adapter.adapter import PART, Jobs, Refused, request, status_of
from gpubox.ship.bundle import adapter_bundle

WAN = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
PNG = base64.b64encode(catalog.load().example("image.png")).decode()


def refused(call, *args, **kw) -> Refused:
    with pytest.raises(Refused) as e:
        call(*args, **kw)
    return e.value


def b64(fmt: str, size: tuple[int, int]) -> str:
    buf = io.BytesIO()
    Image.new("RGB", size).save(buf, fmt)
    return base64.b64encode(buf.getvalue()).decode()


def test_submit_builds_sglangs_body_from_the_allowlist():
    fields = {"prompt": "a cat", "size": "1280x704", "num_frames": 25, "num_inference_steps": 8, "seed": 7}
    assert request({"op": "submit", **fields}, "video") == (fields, [])
    e = refused(request, {**fields, "output_path": "/etc"}, "video")
    assert e.status == 400 and "output_path" in e.message
    for bad in (
        {"n": 2},
        {"seed": True},
        {"size": "99999x2"},
        {"size": "8192x8"},
        {"size": "10x10"},
        {"prompt": ""},
        {"width": 8},
        {"guidance_scale": True},
        {"guidance_scale": 51},
        {"task_type": 3},
        {"images": "x"},
        {"extra": []},
    ):
        assert refused(request, {**fields, **bad}, "video").status == 400, bad
    assert request({"guidance_scale": 4.5, "negative_prompt": ""}, "video")[0] == {
        "guidance_scale": 4.5,
        "negative_prompt": "",
    }
    e = refused(request, {"prompt": "a cat", "num_frames": 25}, "image")  # SGLang's image route would drop it
    assert "num_frames" in e.message


def test_images_become_the_adapters_own_files(tmp_path):
    body, files = request({"prompt": "a cat", "images": [PNG]}, "video", tmp_path)
    ((path, data),) = files
    assert body["input_reference"] == str(path) and path.parent == tmp_path and path.suffix == ".png"
    assert Image.open(io.BytesIO(data)).format == "PNG"
    jpeg = request({"images": [b64("JPEG", (8, 8))]}, "video", tmp_path)[1][0][1]
    assert Image.open(io.BytesIO(jpeg)).format == "PNG"  # re-encoded
    for bad in ([b64("GIF", (8, 8))], ["not base64!"], [b64("PNG", (5000, 10))], [PNG] * 5, [3]):
        assert refused(request, {"images": bad}, "video", tmp_path).status == 400
    assert "images" in refused(request, {"images": [PNG]}, "image", tmp_path).message


def test_extra_takes_placeholders_and_refuses_paths_and_urls(tmp_path):
    extra = {
        "task": "fl2va",
        "conditions": [{"type": "image", "uri": "gpubox:image:0", "role": "keyframe", "frame_index": 0}],
        "target": {"duration_seconds": 14.4},
    }
    body, files = request({"prompt": "a cat", "images": [PNG], "extra": extra}, "video", tmp_path)
    assert body["conditions"][0]["uri"] == str(files[0][0]) and body["target"] == {"duration_seconds": 14.4}
    assert "input_reference" not in body  # extra names image 0 itself
    for uri in ("/etc/passwd", "./x", "etc/hosts", "a/../b", "file:x", "https://x", "s3://b/k", "~x", "gpubox:image:3"):
        bad = {**extra, "conditions": [{"uri": uri}]}
        e = refused(request, {"prompt": "a cat", "images": [PNG], "extra": bad}, "video", tmp_path)
        assert e.status == 400 and "extra.conditions[0].uri" in e.message, uri
    for key, value in (("num_outputs_per_prompt", 4), ("output_format", "jpeg"), ("output_path", "x")):
        e = refused(request, {"extra": {"a": {"b": {key: value}}}}, "video")  # nested at depth 3
        assert f"extra.a.b.{key}" in e.message
    deep: dict = {}
    for _ in range(16):
        deep = {"a": deep}
    assert "nested" in refused(request, {"extra": deep}, "video").message  # 17 deep with extra itself
    assert request({"extra": deep["a"]}, "video")[0] == deep["a"]  # 16
    assert "prompt" in refused(request, {"extra": {"prompt": "x"}}, "video").message  # a generic key
    jobs = Jobs("video", out=tmp_path / "out", inp=tmp_path / "in")
    assert adapter.answer(jobs, "POST", "/invocations", b"[" * 100000)[0] == 400  # not a crash


def test_image_jobs_ask_for_png():
    assert adapter.image_body({"prompt": "a cat", "seed": 1}) == {
        "prompt": "a cat",
        "seed": 1,
        "response_format": "b64_json",
        "output_format": "png",
        "n": 1,
    }


def test_status_maps_sglangs_job(tmp_path):
    f = tmp_path / "v.mp4"
    f.write_bytes(b"x" * (PART + 1))
    assert status_of({"status": "queued", "file_path": str(f)}, "video/mp4") == ({"status": "running"}, "")
    done = {"status": "completed", "file_path": str(f), "inference_time_s": 3.5}
    assert status_of(done, "video/mp4") == (
        {"status": "done", "parts": 2, "bytes": PART + 1, "media_type": "video/mp4", "inference_time_s": 3.5},
        str(f),
    )
    st, _ = status_of({"status": "failed", "error": {"message": "x" * 5000}}, "video/mp4")
    assert st == {"status": "failed", "error": "x" * 2000}
    assert refused(status_of, None, "video/mp4").error == "job-gone"
    gone = refused(status_of, {**done, "file_path": str(tmp_path / "swept.mp4")}, "video/mp4")
    assert (gone.status, gone.error) == (404, "job-gone") and "submit again" in gone.message
    for jid in ("../health", "", "a" * 129, 7):
        assert refused(adapter.job_id, {"id": jid}).status == 400


def finished(jobs: Jobs, jid: str, path: Path) -> None:
    jobs.table[jid] = {"status": "completed", "file_path": str(path), "inputs": [], "ended": time.time()}


def test_fetch_rebuilds_the_file(tmp_path):
    jobs = Jobs("image", out=tmp_path / "out", inp=tmp_path / "in")
    jobs.out.mkdir()
    data = os.urandom(9 * 2**20)
    (jobs.out / "img_a.png").write_bytes(data)
    finished(jobs, "img_a", jobs.out / "img_a.png")
    st = jobs.status({"id": "img_a"})
    assert (st["status"], st["parts"], st["bytes"], st["media_type"]) == ("done", 3, len(data), "image/png")
    got = [jobs.fetch({"id": "img_a", "part": i}) for i in range(st["parts"])]
    assert b"".join(base64.b64decode(g["b64"]) for g in got) == data and {g["parts"] for g in got} == {3}
    assert refused(jobs.fetch, {"id": "img_a", "part": 3}).status == 400
    assert refused(jobs.fetch, {"id": "img_a", "part": True}).status == 400
    jobs.table["img_r"] = {"status": "queued", "inputs": []}
    assert (refused(jobs.fetch, {"id": "img_r", "part": 0}).status, jobs.status({"id": "img_r"})) == (
        409,
        {"id": "img_r", "status": "running"},
    )
    outside = tmp_path / "elsewhere.png"
    outside.write_bytes(b"x")
    finished(jobs, "img_o", jobs.out / "link.png")
    (jobs.out / "link.png").symlink_to(outside)  # its real path is outside the output directory
    assert refused(jobs.fetch, {"id": "img_o", "part": 0}).status == 400
    assert refused(jobs.status, {"id": "img_a", "wait": 51}).status == 400
    assert refused(jobs.status, {"id": "img_x"}).error == "job-gone"


def test_the_queue_caps_unfinished_jobs(tmp_path):
    jobs = Jobs("image", replicas=1)
    jobs.table = {"img_1": {"status": "queued", "inputs": []}, "img_2": {"status": "queued", "inputs": []}}
    e = refused(jobs.admit)
    assert (e.status, e.error) == (429, "busy")
    jobs.table["img_1"]["status"] = "completed"
    jobs.admit()  # one ended: the next is accepted
    assert refused(jobs.admit, False).message.startswith("1 jobs")  # queue false: no replica is free
    assert refused(jobs.submit, {"op": "submit", "prompt": "x", "queue": "no"}).status == 400
    cmd = adapter.argv('["--num-gpus", "8", "--dp-size", "8"]', "/m")
    assert Jobs("image", adapter.replicas(cmd)).cap == 16 and adapter.replicas(adapter.argv("[]", "/m")) == 1


def test_the_sweep_removes_every_old_file(tmp_path):
    jobs = Jobs("image", out=tmp_path / "out", inp=tmp_path / "in")
    old, now = time.time() - adapter.KEEP_S - 60, time.time()
    files = {
        n: tmp_path / n
        for n in (
            "out/img_old.png",
            "out/sglangs-own.jpg",
            "in/x.png",
            "in/held.png",
            "out/img_new.png",
            "out/sub/nested.png",
        )
    }
    for name, path in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
        if "new" not in name:
            os.utime(path, (old, old))
    finished(jobs, "img_old", files["out/img_old.png"])
    jobs.table["img_old"]["ended"] = old
    finished(jobs, "img_new", files["out/img_new.png"])
    jobs.table["img_run"] = {"status": "queued", "inputs": [str(files["in/held.png"])]}
    jobs.sweep(now)
    assert sorted(n for n, p in files.items() if p.exists()) == ["in/held.png", "out/img_new.png"]  # N5: held stays
    assert sorted(jobs.table) == ["img_new", "img_run"]  # the job whose file went
    assert jobs.delete({"id": "img_new"}) == {"id": "img_new", "deleted": True}
    assert not files["out/img_new.png"].exists() and "img_new" not in jobs.table
    assert refused(jobs.delete, {"id": "img_run"}).status == 409  # SGLang can't stop a running job
    Jobs("image", out=tmp_path / "none", inp=tmp_path / "none").sweep()  # no directories yet


def test_argv_and_the_repo_named_link(tmp_path, monkeypatch, capsys):
    link = str(adapter.MODEL_ROOT.joinpath(*WAN.split("/")))
    assert link == "/tmp/gpubox-model/Wan-AI/Wan2.2-TI2V-5B-Diffusers"  # noqa: S108  the copy's own /tmp
    assert adapter.argv('["--num-gpus","8"]', link) == [
        "sglang",
        "serve",
        "--model-type",
        "diffusion",
        "--model-path",
        link,
        "--backend",
        "sglang",
        "--strict-ports",
        "true",
        "--host",
        "127.0.0.1",
        "--port",
        "30010",
        "--output-path",
        str(adapter.OUT),
        "--input-save-path",
        str(adapter.IN),
        "--num-gpus",
        "8",
    ]
    weights = tmp_path / "weights"
    weights.mkdir()
    made = Path(adapter.model_link(WAN, str(weights), tmp_path / "root"))
    assert made == tmp_path / "root/Wan-AI/Wan2.2-TI2V-5B-Diffusers" and made.resolve() == weights  # its own case
    assert Path(adapter.model_link(WAN, str(weights), tmp_path / "root")).resolve() == weights  # a restart links again
    for raw in ('{"a": 1}', '["--num-gpus", 8]', "not json"):
        with pytest.raises(ValueError):
            adapter.argv(raw, link)
    for bad in ("../x", "a/b/c", "/etc"):
        with pytest.raises(ValueError):
            adapter.model_link(bad, str(weights), tmp_path / "root")
    env = {
        "GPUBOX_SGLANG_TMP": str(tmp_path),
        "GPUBOX_SGLANG_OUTPUT": "video",
        "GPUBOX_MODEL_ID": WAN,
        "GPUBOX_WEIGHTS": str(weights),
        "GPUBOX_SGLANG_ARGV": '{"a": 1}',
    }
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert adapter.main() == 1  # refused at start, before sglang serve
    assert capsys.readouterr().err.startswith("gpubox-sglang: sglang serve exited 2: ValueError: GPUBOX_SGLANG_ARGV")
    monkeypatch.setenv("GPUBOX_SGLANG_OUTPUT", "audio")
    assert adapter.main() == 1 and "not video or image" in capsys.readouterr().err


def test_the_link_root_hides_nothing_from_sglangs_name_rules():
    """SGLang matches its name rules on the lower-cased full path (registry.py:432-443, :716-720; model_overlay.py:189):
    the link's root holds none of their strings, so each rule sees the repo as it would see its Hub ID."""
    caps, root = engines.SglangCaps.load(), str(adapter.MODEL_ROOT).lower()
    strings: list[str] = []

    def leaves(node: list) -> None:
        if node[0] in {"all", "any", "not"}:
            for n in node[1:]:
                leaves(n)
        elif node[0] == "re":
            assert not re.search(node[2], root) and not re.search(node[2], root.replace("-", "").replace("_", ""))
        else:
            strings.append(node[2])

    for d in caps.detectors:
        leaves(d)
    strings += [*caps.patterns, *SGLANG_QUANT_NAMES, *(h.rsplit("/", 1)[1] for h in caps.hub_ids | caps.overlay_ids)]
    assert [s for s in strings if s.lower() in root or s.lower() in root.replace("-", "").replace("_", "")] == []
    for repo in [*caps.patterns, *sorted(caps.hub_ids)[:20], "acme/my-video-model"]:
        linked = f"{adapter.MODEL_ROOT}/{repo}"
        assert caps.pipeline_of(linked, "WanPipeline") == caps.pipeline_of(repo, "WanPipeline")
        assert caps.by_family(linked, "") == caps.by_family(repo, "")


def test_the_adapters_limits_match_the_catalog():
    route = catalog.load().contract("text-to-video", "sglang", deployment="d").primary
    assert route.limits == {
        "part_bytes": adapter.PART,
        "max_wait_s": adapter.WAIT_MAX_S,
        "max_inputs": adapter.MAX_INPUTS,
    }


def test_the_adapter_parses_as_python_3_12():
    for name in adapter_bundle_sources():
        ast.parse(name.read_text(encoding="utf-8"), feature_version=(3, 12))


def adapter_bundle_sources() -> list[Path]:
    return sorted(Path(adapter.__file__).parent.glob("*.py"))


def test_the_hook_returns_in_the_child(monkeypatch):
    monkeypatch.setenv("GPUBOX_SGLANG_CHILD", "1")
    assert hook.main() is None


def test_the_bundle_is_deterministic_and_registers_the_plugin(tmp_path, monkeypatch):
    one, two = adapter_bundle(), adapter_bundle()
    assert one.sha256 == two.sha256 and one.data == two.data
    assert one.files == (
        "gpubox_sglang/__init__.py",
        "gpubox_sglang/adapter.py",
        "gpubox_sglang/hook.py",
        "gpubox_sglang-1.dist-info/METADATA",
        "gpubox_sglang-1.dist-info/entry_points.txt",
    )
    assert [p.name for p in adapter_bundle_sources()] == ["__init__.py", "adapter.py", "hook.py"]
    with tarfile.open(fileobj=io.BytesIO(one.data)) as tar:
        tar.extractall(tmp_path, filter="data")
    assert (tmp_path / "gpubox_sglang/adapter.py").read_bytes() == Path(adapter.__file__).read_bytes()
    assert (tmp_path / "gpubox_sglang-1.dist-info/entry_points.txt").read_text().splitlines() == [
        "[sglang.srt.plugins]",
        "gpubox = gpubox_sglang.hook:main",
    ]
    monkeypatch.setattr(sys, "path", [str(tmp_path), *sys.path])
    (ep,) = importlib.metadata.entry_points(group="sglang.srt.plugins")
    assert (ep.name, ep.value, ep.dist and ep.dist.name) == ("gpubox", "gpubox_sglang.hook:main", "gpubox-sglang")


def test_answer_routes_and_refuses_before_sglang(tmp_path):
    jobs = Jobs("image", out=tmp_path / "out", inp=tmp_path / "in")
    assert adapter.answer(jobs, "GET", "/invocations", b"")[0] == 404
    assert adapter.answer(jobs, "POST", "/foo", b"{}")[0] == 404
    for raw, word in (
        (b"not json", "JSON"),
        (b"[1]", "object"),
        (b'{"op": "x"}', "op"),
        (b'{"op": "status", "id": "a", "part": 1}', "part"),
        (b'{"op": "submit", "pront": "x"}', "pront"),
    ):
        status, doc = adapter.answer(jobs, "POST", "/invocations", raw)
        assert status == 400 and doc["error"] == "bad-request" and word in doc["message"], raw
    assert adapter.answer(jobs, "POST", "/invocations", json.dumps({"op": "status", "id": "img_x"}).encode()) == (
        404,
        {"error": "job-gone", "message": adapter.GONE},
    )


def test_status_waits_until_the_job_changes(tmp_path):
    """wait long-polls the adapter's own table: it answers once the job ends, before wait passes."""
    jobs = Jobs("image", out=tmp_path / "out", inp=tmp_path / "in")
    jobs.out.mkdir()
    (jobs.out / "img_w.png").write_bytes(b"x")
    jobs.table["img_w"] = {"status": "queued", "inputs": []}
    threading.Timer(0.5, finished, (jobs, "img_w", jobs.out / "img_w.png")).start()
    started = time.monotonic()
    assert jobs.status({"id": "img_w", "wait": 10})["status"] == "done" and time.monotonic() - started < 5
    jobs.table["img_q"] = {"status": "queued", "inputs": []}
    assert jobs.status({"id": "img_q", "wait": 0.1}) == {"id": "img_q", "status": "running"}  # wait passed


def broken_png() -> str:
    """A PNG with a chunk whose type isn't letters between its two IDATs: Pillow raises SyntaxError on load (review 3)."""
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (1, 2, 3)).save(buf, "PNG", compress_level=0)
    good = buf.getvalue()
    i = good.index(b"IDAT") - 4
    n = struct.unpack(">I", good[i : i + 4])[0]
    data = good[i + 8 : i + 8 + n]

    def chunk(kind: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload))

    half = len(data) // 2
    bad = good[:i] + chunk(b"IDAT", data[:half]) + chunk(b"\x9dEND", b"") + chunk(b"IDAT", data[half:])
    return base64.b64encode(bad + good[i + 12 + n :]).decode()


def test_review_fix_round_1_refusals(tmp_path):
    """Task 3 review: SGLang's fourth extra container, a non-string op, Pillow's SyntaxError, an image nothing uses."""
    smuggle = {
        "op": "submit",
        "prompt": "a cat",
        "extra": {
            "extra_args": json.dumps(
                {"video_path": "/etc/passwd", "reference_url": "http://169.254.169.254/x.png"}
            ).replace("/", "\\u002f")
        },
    }
    assert "/" not in smuggle["extra"]["extra_args"]  # placeholders' path rule alone wouldn't see it
    assert "extra.extra_args" in refused(request, smuggle, "video").message
    jobs = Jobs("image", out=tmp_path / "out", inp=tmp_path / "in")
    for op in ([], {}, 3):
        status, doc = adapter.answer(jobs, "POST", "/invocations", json.dumps({"op": op}).encode())
        assert (status, doc["error"]) == (400, "bad-request"), op
    assert refused(request, {"images": [broken_png()]}, "video", tmp_path).status == 400
    e = refused(request, {"images": [PNG, PNG]}, "video", tmp_path)  # image 1: nothing names it
    assert "images[1]" in e.message and "gpubox:image:1" in e.message
    body, files = request({"images": [PNG, PNG], "extra": {"last": "gpubox:image:1"}}, "video", tmp_path)
    assert (body["input_reference"], body["last"]) == (str(files[0][0]), str(files[1][0]))


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file whatever its mode")
def test_a_file_the_copy_cannot_read_is_a_500_not_sglangs(tmp_path):
    jobs = Jobs("image", out=tmp_path / "out", inp=tmp_path / "in")
    jobs.out.mkdir()
    (jobs.out / "img_p.png").write_bytes(b"x")
    finished(jobs, "img_p", jobs.out / "img_p.png")
    (jobs.out / "img_p.png").chmod(0)
    raw = json.dumps({"op": "fetch", "id": "img_p", "part": 0}).encode()
    assert adapter.answer(jobs, "POST", "/invocations", raw) == (
        500,
        {"error": "adapter-error", "message": "the copy couldn't read or write a file: PermissionError"},
    )


def test_the_hook_ends_the_process_whatever_main_raised(tmp_path, monkeypatch, capsys):
    """An exception out of adapter.main() would be swallowed by load_plugins, and the LLM server would then parse the
    DLC's flags (review 4): the hook ends the process with the exit line instead. A port out of range is one."""
    weights = tmp_path / "weights"
    weights.mkdir()
    env = {
        "GPUBOX_SGLANG_TMP": str(tmp_path),
        "GPUBOX_SGLANG_OUTPUT": "image",
        "GPUBOX_MODEL_ID": WAN,
        "GPUBOX_WEIGHTS": str(weights),
        "GPUBOX_SGLANG_BIND": "127.0.0.1",
        "GPUBOX_SGLANG_PORT": "99999",
    }
    monkeypatch.delenv("GPUBOX_SGLANG_CHILD", raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(SystemExit) as e:
        hook.main()
    assert e.value.code == 1
    assert capsys.readouterr().err.startswith("gpubox-sglang: sglang serve exited 2: OverflowError")


MP4 = base64.b64encode(b"\0\0\0\x20ftypisom" + b"\0" * 32).decode()
WAV = base64.b64encode(b"RIFF\0\0\0\0WAVEfmt " + b"\0" * 32).decode()
MP3 = base64.b64encode(b"ID3\x04" + b"\0" * 32).decode()


def test_videos_and_audios_go_where_the_models_own_request_names_them(tmp_path):
    """montage's ask (2026-11-05), any model: each video and audio is written as its kind's file and replaces its
    "gpubox:<kind>:<i>" anywhere in extra (here a list of conditions); none is SGLang's input_reference; one extra
    doesn't name is refused; a file of the wrong kind is refused; the image route takes neither."""
    extra = {
        "conditions": [
            {"type": "video", "uri": "gpubox:video:0"},
            {"type": "audio", "uri": "gpubox:audio:1"},
            {"type": "audio", "uri": "gpubox:audio:0"},
            {"type": "image", "uri": "gpubox:image:0"},
        ]
    }
    body, files = request(
        {"prompt": "a dance", "images": [PNG], "videos": [MP4], "audios": [WAV, MP3], "extra": extra}, "video", tmp_path
    )
    paths = [str(p) for p, _ in files]
    assert [c["uri"] for c in body["conditions"]] == [paths[1], paths[3], paths[2], paths[0]]
    assert "input_reference" not in body and [p.rsplit(".", 1)[1] for p in paths] == ["png", "mp4", "wav", "mp3"]
    assert files[1][1] == base64.b64decode(MP4)  # passed as sent: the model reads it
    e = refused(request, {"prompt": "a", "videos": [MP4]}, "video", tmp_path)
    assert "videos[0]" in e.message and "gpubox:video:0" in e.message
    assert "audio 2" in refused(request, {"audios": [WAV], "extra": {"a": "gpubox:audio:2"}}, "video", tmp_path).message
    assert "isn't a base64 video" in refused(request, {"videos": [WAV]}, "video", tmp_path).message
    assert "isn't a base64 audio" in refused(request, {"audios": ["@@"]}, "video", tmp_path).message
    assert "videos" in refused(request, {"videos": [MP4]}, "image", tmp_path).message
    many = {"images": [PNG] * 8, "videos": [MP4] * 9}
    assert "at most 16 together" in refused(request, many, "video", tmp_path).message


def test_node_args_give_each_pod_its_rank_above_one_node():
    """[eks] nodes > 1 (EKS): each StatefulSet pod's rank is its name's ordinal, every rank meets at pod 0."""
    env = {"GPUBOX_SGLANG_NODES": "2", "GPUBOX_SGLANG_DIST": "gpubox-x-{head}.gpubox-x.ns.svc.cluster.local:5000"}
    assert adapter.node_args({}, "anything") == []
    assert adapter.node_args(env, "gpubox-x-1") == [
        "--nnodes",
        "2",
        "--node-rank",
        "1",
        "--dist-init-addr",
        "gpubox-x-0.gpubox-x.ns.svc.cluster.local:5000",
    ]
    # [scale] copies: pod 3 is copy 1's rank 1, which meets at pod 2
    assert adapter.node_args(env, "gpubox-x-3")[3:] == [
        "1",
        "--dist-init-addr",
        "gpubox-x-2.gpubox-x.ns.svc.cluster.local:5000",
    ]
    for host in ("gpubox-x", "pod-a"):  # no ordinal
        with pytest.raises(ValueError, match="give no rank"):
            adapter.node_args(env, host)


def test_peer_urls_name_the_other_pods_of_this_copy(tmp_path):
    """Where a job's input files go (Jobs.fanout): every OTHER pod of this copy, on the adapter's own port, from the
    same pod name and DIST template node_args reads. One node has none, and a copy's peers are its own."""
    env = {
        "GPUBOX_SGLANG_NODES": "2",
        "GPUBOX_SGLANG_DIST": "gpubox-x-{head}.gpubox-x.ns.svc.cluster.local:5000",
        "GPUBOX_SGLANG_PORT": "8000",
    }
    svc = "gpubox-x.ns.svc.cluster.local:8000"
    assert adapter.peer_urls(env, "gpubox-x-0") == (f"http://gpubox-x-1.{svc}",)
    assert adapter.peer_urls(env, "gpubox-x-1") == (f"http://gpubox-x-0.{svc}",)
    assert adapter.peer_urls(env, "gpubox-x-3") == (f"http://gpubox-x-2.{svc}",)  # copy 1 is pods 2 and 3
    assert adapter.peer_urls({**env, "GPUBOX_SGLANG_NODES": "4"}, "gpubox-x-2") == tuple(
        f"http://gpubox-x-{k}.{svc}" for k in (0, 1, 3)
    )
    assert adapter.peer_urls({**env, "GPUBOX_SGLANG_PORT": "8099"}, "gpubox-x-0")[0].endswith(":8099")
    del env["GPUBOX_SGLANG_PORT"]  # SageMaker and the tests: the adapter's default port
    assert adapter.peer_urls(env, "gpubox-x-0")[0].endswith(f":{adapter.PORT}")
    assert adapter.peer_urls({}, "gpubox-x-0") == () and adapter.peer_urls(env, "gpubox-x") == ()  # one node, no rank


def test_an_input_too_big_to_copy_to_the_other_pods_is_refused_before_the_job(tmp_path):
    """A file whose base64 would not fit another pod's body limit is refused with the limit as a file size, rather
    than failing halfway through the copy with the job already half-placed."""
    jobs = Jobs("video", out=tmp_path / "out", inp=tmp_path / "in", peers=("http://127.0.0.1:1",))
    big = (tmp_path / "in" / f"{'0f' * 16}.png", b"x" * (adapter.BODY_MAX // 4 * 3))
    message = refused(jobs.fanout, [big]).message
    assert "too big to copy to the other nodes" in message and "nodes = 1" in message


def test_a_node_rank_above_0_pings_ready_without_sglangs_http(tmp_path):
    """Only pod 0's SGLang serves HTTP: a higher rank's adapter answers /ping 200 (its readiness), pod 0's 503 while
    SGLang loads (nothing listens on its port here)."""
    assert adapter.answer(Jobs("video", out=tmp_path, inp=tmp_path, rank=1), "GET", "/ping", b"") == (
        200,
        {"ok": True, "node_rank": 1, "replicas": 1, "output": "video"},
    )
    assert adapter.answer(Jobs("video", out=tmp_path, inp=tmp_path), "GET", "/ping", b"")[0] == 503
