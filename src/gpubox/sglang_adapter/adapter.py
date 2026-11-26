"""gpubox's front end for `sglang serve` in AWS's SGLang SageMaker DLC (plan Task 3): SageMaker's /ping and
/invocations on 8080, calls as jobs (ping, submit, status, fetch, delete), over SGLang's diffusion API on
127.0.0.1:30010. It runs in the DLC's Python 3.12 as gpubox_sglang (hook.py starts it in the launch_server process),
and as gpubox.sglang_adapter in gpubox's tests: the standard library only, Pillow inside the image function, no gpubox
import. SGLang's request is built from an allowlist; no caller path, URL or unknown field reaches it.

SGLang 0.5.22's API (multimodal_gen/runtime/entrypoints): POST /v1/videos answers a queued job at once
(openai/video_api.py create_video); GET /v1/videos/{id} is queued, then completed (file_path) or failed (error);
POST /v1/images/generations answers once the image is made (openai/image_api.py generations); GET /health is 200 once
warm (http_server.py); GET /v1/models names the pipeline and its task types (openai/common_api.py)."""

from __future__ import annotations

import base64
import binascii
import contextlib
import http.client
import io
import json
import math
import os
import re
import signal
import socket
import subprocess  # noqa: S404  sglang serve, an argv list, never a shell
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

PART = 4 * 2**20  # the raw bytes of one fetch: base64 keeps a reply under SageMaker's 6 MB
WAIT_MAX_S = 50  # the longest status long-poll: SageMaker answers a call within 60 s
MAX_INPUTS = 16  # the body's images, videos and audios together; the body cap bounds their bytes
BODY_MAX = 6 * 2**20  # SageMaker's payload limit
KEEP_S = 3600  # how long a file stays after it was written, unless delete removes it first (opinion)
QUEUE_PER_REPLICA = 2  # unfinished jobs per SGLang replica (opinion)
# After SIGTERM, how long sglang serve gets to stop before the adapter kills it: inside SageMaker's 30 s before its
# SIGKILL (your-algorithms-inference-code.html, "How SageMaker AI Runs Your Inference Image")
GRACE_S = 25
VIDEO_POST_S = 300  # the longest a video submit waits for SGLang's queued reply, holding the submit lock (opinion)
STOPPING = "gpubox-sglang: stopping on SIGTERM"  # not the exit line: the start watch reads that as a crash
# In the SageMaker container only, which publishes no port: SigV4 on InvokeEndpoint is the gate
BIND = "0.0.0.0"  # noqa: S104
PORT = 8080
SGLANG = "http://127.0.0.1:30010"
# The copy's own /tmp (/opt/ml/model is read-only); GPUBOX_SGLANG_TMP moves it, in tests only
TMP = Path("/tmp")  # noqa: S108


def paths(tmp: Path = TMP) -> tuple[Path, Path, Path, Path]:
    """The repo-named link's root, SGLang's output and upload directories and its empty working directory."""
    return tmp / "gpubox-model", tmp / "gpubox-sglang/out", tmp / "gpubox-sglang/in", tmp / "gpubox-sglang/cwd"


# SGLang matches its name rules on the lower-cased full model path, so the link's root holds none of their strings
MODEL_ROOT, OUT, IN, CWD = paths()
MEDIA = {"video": "video/mp4", "image": "image/png"}
TEXT_MAX = 10000
SIZE = re.compile(r"(\d{2,5})x(\d{2,5})")
SIDE_MAX = 4096
INTS = {
    "width": (16, SIDE_MAX),
    "height": (16, SIDE_MAX),
    "seconds": (1, 60),
    "num_frames": (1, 1000),
    "fps": (1, 120),
    "seed": (0, 2**31 - 1),
    "num_inference_steps": (1, 200),
}
GENERIC = ("prompt", "negative_prompt", "size", *INTS, "guidance_scale", "task_type")
VIDEO_ONLY = ("seconds", "num_frames", "fps", "images", "videos", "audios")  # SGLang's image route drops them
KEYS = {
    "ping": (),
    "submit": (*GENERIC, "images", "videos", "audios", "extra", "queue"),
    "status": ("id", "wait"),
    "fetch": ("id", "part"),
    "delete": ("id",),
    "place": ("name", "b64"),  # one job input file, from the pod of this copy that took the job (Jobs.fanout)
}
# A job input file's name as request() makes it: uuid4().hex and a suffix of MAGIC's or ".png". `place` takes no other
# name, so a caller can write nothing but a file of that shape, under the input directory.
PLACE_NAME = re.compile(r"[0-9a-f]{32}\.[a-z0-9]{3,4}")
HEAD = "{head}"  # GPUBOX_SGLANG_DIST's placeholder for a copy's rank 0 ordinal (node_args, peer_urls)
ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
REPO = re.compile(r"(?:[A-Za-z0-9][A-Za-z0-9._-]*/)?[A-Za-z0-9][A-Za-z0-9._-]*")
EXTRA_DEPTH = 16
PLACEHOLDER = re.compile(r"gpubox:(image|video|audio):(\d{1,3})")
# A video's or an audio's kinds by their first bytes (no decode: SGLang's model reads them), each as the file's suffix
MAGIC = {
    "video": ((lambda b: b[4:8] == b"ftyp", ".mp4"), (lambda b: b[:4] == b"\x1aE\xdf\xa3", ".webm")),
    "audio": (
        (lambda b: b[:4] == b"RIFF" and b[8:12] == b"WAVE", ".wav"),
        (lambda b: b[:3] == b"ID3", ".mp3"),
        (lambda b: b[:1] == b"\xff" and b[1:2] >= b"\xe0", ".mp3"),
        (lambda b: b[:4] == b"fLaC", ".flac"),
        (lambda b: b[:4] == b"OggS", ".ogg"),
        (lambda b: b[4:8] == b"ftyp", ".m4a"),
    ),
}
# SGLang's fields that name a path or a URL it reads or writes, set an output or a count, or carry other fields
# (research section 4's hazard list, and extra_args: utils.py:107-112 reads all four containers, a string as JSON):
# refused anywhere in extra
REFUSED_KEYS = frozenset(
    {
        "output_path",
        "input_reference",
        "reference_url",
        "video_path",
        "video_url",
        "perf_dump_path",
        "upscaling_model_path",
        "frame_interpolation_model_path",
        "diffusers_kwargs",
        "model",
        "n",
        "num_outputs_per_prompt",
        "response_format",
        "output_format",
        "background",
        "extra_body",
        "extra_json",
        "extra_params",
        "extra_args",
        "profile",
        "output_file_name",
    }
)
ENDED = ("completed", "failed")
GONE = "the copy restarted or the job expired: submit again"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # the copy's own SGLang: never a proxy


class Refused(Exception):  # noqa: N818  an answer, not a failure
    """An answer other than 200: its HTTP status, error code and message."""

    def __init__(self, status: int, error: str, message: str):
        super().__init__(message)
        self.status, self.error, self.message = status, error, message


class Unanswered(Refused):  # SGLang gave no reply: it may still have acted on the call
    def __init__(self, e: Exception):
        super().__init__(502, "sglang-error", f"SGLang didn't answer: {type(e).__name__}")


def bad(message: str) -> Refused:
    return Refused(400, "bad-request", message)


def _png(text: object, where: str) -> bytes:
    """A base64 JPEG or PNG that Pillow opens, at most SIDE_MAX on each side, as PNG bytes. Pillow is imported here
    only: the rest of the adapter is the standard library."""
    from PIL import Image

    if not isinstance(text, str):
        raise bad(f"{where} must be a base64 string")
    try:
        with Image.open(io.BytesIO(base64.b64decode(text, validate=True))) as im:
            if im.format not in {"JPEG", "PNG"}:
                raise bad(f"{where} is {im.format}: send a JPEG or a PNG")
            if max(im.size) > SIDE_MAX:
                raise bad(f"{where} is {im.width} x {im.height}: at most {SIDE_MAX} x {SIDE_MAX}")
            buf = io.BytesIO()
            (im if im.mode in {"RGB", "RGBA", "L"} else im.convert("RGB")).save(buf, "PNG")
            return buf.getvalue()
    except (
        binascii.Error,
        ValueError,
        OSError,
        SyntaxError,
        Image.DecompressionBombError,
    ) as e:  # SyntaxError: a broken PNG
        raise bad(f"{where} isn't a base64 JPEG or PNG ({type(e).__name__})") from None


def _media(text: object, where: str, kind: str) -> tuple[bytes, str]:
    """A base64 video or audio (MAGIC's kinds by their first bytes) as its bytes and file suffix; SGLang's model reads
    it, so the adapter decodes nothing else."""
    try:
        data = base64.b64decode(text, validate=True) if isinstance(text, str) else b""
    except (binascii.Error, ValueError):
        data = b""
    suffix = next((sfx for test, sfx in MAGIC[kind] if test(data)), None)
    if not data or suffix is None:
        kinds = ", ".join(dict.fromkeys(sfx.lstrip(".") for _, sfx in MAGIC[kind]))
        raise bad(f"{where} isn't a base64 {kind} gpubox knows ({kinds})")
    return data, suffix


def placeholders(
    value: Any, inputs: dict[str, list[str]], used: set[tuple[str, int]], where: str = "extra", depth: int = 1
) -> Any:
    """`extra` with each "gpubox:<kind>:<i>" (image, video or audio) replaced by that kind's i-th file path (kind and
    index go into `used`), anywhere a model's own request names an input; refused,
    naming its JSON path, past EXTRA_DEPTH, at a key in REFUSED_KEYS, or at any other string that could be a path or a
    URL (a bare relative path holds a "/")."""
    if depth > EXTRA_DEPTH:
        raise bad(f"{where} is nested more than {EXTRA_DEPTH} deep")
    if isinstance(value, dict):
        refused = next((k for k in value if k in REFUSED_KEYS), None)
        if refused is not None:
            raise bad(f"{where}.{refused}: gpubox doesn't pass {refused} to SGLang")
        return {k: placeholders(v, inputs, used, f"{where}.{k}", depth + 1) for k, v in value.items()}
    if isinstance(value, list):
        return [placeholders(v, inputs, used, f"{where}[{i}]", depth + 1) for i, v in enumerate(value)]
    if not isinstance(value, str):
        return value
    m = PLACEHOLDER.fullmatch(value)
    if m:
        kind, i = m.group(1), int(m.group(2))
        if i >= len(inputs[kind]):
            raise bad(f"{where} names {kind} {i}, and the body has {len(inputs[kind])}")
        used.add((kind, i))
        return inputs[kind][i]
    if value.startswith(("/", ".", "~", "file:")) or ".." in value or "/" in value:
        raise bad(f"{where} looks like a path or a URL, which gpubox never passes to SGLang")
    return value


def request(body: dict, output: str, inp: Path = IN) -> tuple[dict, list[tuple[Path, bytes]]]:
    """SGLang's request for a submit, built from the allowlist, and the input images to write first (a path under
    `inp`, PNG bytes): the first image is input_reference unless extra names it. Refused (400) at the first field out
    of range, naming it; task_type's value is checked against the server's own types later (Jobs.submit)."""
    unknown = sorted(set(body) - {"op", *KEYS["submit"]})
    if unknown:
        raise bad(f"unknown fields: {', '.join(unknown)}")
    video_only = next((k for k in VIDEO_ONLY if k in body), None) if output == "image" else None
    if video_only:
        raise bad(f"this deployment makes images: it takes no {video_only}")
    out: dict = {}
    for key, least, most in (("prompt", 1, TEXT_MAX), ("negative_prompt", 0, TEXT_MAX), ("task_type", 1, 32)):
        if key in body:
            if not (isinstance(body[key], str) and least <= len(body[key]) <= most):
                raise bad(f"{key} must be text of {least} to {most} characters")
            out[key] = body[key]
    if "size" in body:
        m = SIZE.fullmatch(body["size"]) if isinstance(body["size"], str) else None
        if not (m and all(16 <= int(n) <= SIDE_MAX for n in m.groups())):
            raise bad(f"size must be WIDTHxHEIGHT, each from 16 to {SIDE_MAX}")
        out["size"] = body["size"]
    for key, (lo, hi) in INTS.items():
        if key in body:
            if type(body[key]) is not int or not lo <= body[key] <= hi:
                raise bad(f"{key} must be a whole number from {lo} to {hi}")
            out[key] = body[key]
    if "guidance_scale" in body:
        g = body["guidance_scale"]
        if isinstance(g, bool) or not isinstance(g, int | float) or not 0 <= g <= 50:
            raise bad("guidance_scale must be a number from 0 to 50")
        out["guidance_scale"] = g
    lists = {kind: body.get(f"{kind}s", []) for kind in ("image", "video", "audio")}
    if not all(isinstance(v, list) for v in lists.values()) or sum(map(len, lists.values())) > MAX_INPUTS:
        raise bad(f"images, videos and audios must be lists of base64 files, at most {MAX_INPUTS} together")
    files = [(inp / f"{uuid.uuid4().hex}.png", _png(s, f"images[{i}]")) for i, s in enumerate(lists["image"])]
    inputs: dict[str, list[str]] = {"image": [str(p) for p, _ in files]}
    for kind in ("video", "audio"):
        inputs[kind] = []
        for i, text in enumerate(lists[kind]):
            data, suffix = _media(text, f"{kind}s[{i}]", kind)
            files.append((path := inp / f"{uuid.uuid4().hex}{suffix}", data))
            inputs[kind].append(str(path))
    extra, used = body.get("extra", {}), set()
    if not isinstance(extra, dict):
        raise bad("extra must be a JSON object")
    generic = sorted(set(extra) & set(GENERIC))
    if generic:
        raise bad(f"extra.{generic[0]} is a field of its own: set it at the top level")
    extra = placeholders(extra, inputs, used)
    if inputs["image"] and ("image", 0) not in used:  # SGLang's own image input
        out["input_reference"] = inputs["image"][0]
        used.add(("image", 0))
    unused = next(((k, i) for k, paths in inputs.items() for i in range(len(paths)) if (k, i) not in used), None)
    if unused is not None:  # SGLang would never read it
        raise bad(f"{unused[0]}s[{unused[1]}] isn't used: name it in extra as gpubox:{unused[0]}:{unused[1]}")
    return {**out, **extra}, files


def image_body(sg: dict) -> dict:
    """The image route's request: PNG (SGLang's default is JPEG, entrypoints/openai/utils.py:221-229), as base64, one."""
    return {**sg, "response_format": "b64_json", "output_format": "png", "n": 1}


def inside(path: str, root: Path) -> bool:
    """Whether `path`'s real path is under `root`'s."""
    return os.path.realpath(path).startswith(os.path.realpath(root) + os.sep)


def parts(size: int) -> int:
    return math.ceil(size / PART)


def status_of(job: dict | None, media_type: str) -> tuple[dict, str]:
    """A job as status answers it, from SGLang's video job or the adapter's image job (the same shape), and its file:
    queued is running, completed with its file done, failed failed (its message cut to 2000 characters). None, or a
    completed job whose file the sweep removed, is job-gone."""
    if job is None:
        raise Refused(404, "job-gone", GONE)
    if job.get("status") == "failed":
        return {"status": "failed", "error": str((job.get("error") or {}).get("message", ""))[:2000]}, ""
    if job.get("status") != "completed":
        return {"status": "running"}, ""
    path = str(job.get("file_path") or "")
    if not (path and Path(path).is_file()):
        raise Refused(404, "job-gone", GONE)
    size = Path(path).stat().st_size
    return {
        "status": "done",
        "parts": parts(size),
        "bytes": size,
        "media_type": media_type,
        "inference_time_s": job.get("inference_time_s"),
    }, path


def job_id(body: dict) -> str:
    jid = body.get("id")
    if not (isinstance(jid, str) and ID.fullmatch(jid)):
        raise bad("id must be 1 to 128 letters, digits, '_' or '-'")
    return jid


def argv(raw: str, model: str, out: Path = OUT, inp: Path = IN) -> list[str]:
    """`sglang serve` for `model` (the repo-named link) with gpubox's flags (GPUBOX_SGLANG_ARGV, a JSON array of
    strings): diffusion and SGLang's own backend pinned, so a detection gap fails at start (M3), on 127.0.0.1 only."""
    flags = json.loads(raw)
    if not (isinstance(flags, list) and all(isinstance(f, str) for f in flags)):
        raise ValueError("GPUBOX_SGLANG_ARGV isn't a JSON array of strings")
    host, port = SGLANG.removeprefix("http://").split(":")
    return [
        "sglang",
        "serve",
        "--model-type",
        "diffusion",
        "--model-path",
        model,
        "--backend",
        "sglang",
        "--strict-ports",
        "true",
        "--host",
        host,
        "--port",
        port,
        "--output-path",
        str(out),
        "--input-save-path",
        str(inp),
        *flags,
    ]


def node_args(env: dict[str, str], host: str) -> list[str]:
    """Above one node (GPUBOX_SGLANG_NODES, EKS's [eks] nodes): torch.distributed's flags for this pod. The ordinal its
    StatefulSet ends `host` (the pod's name) with is copy x nodes + rank; the address is its copy's rank 0's
    (GPUBOX_SGLANG_DIST, that pod's ordinal for {head})."""
    nodes = env.get("GPUBOX_SGLANG_NODES", "1")
    if nodes == "1":
        return []
    ordinal = host.rsplit("-", 1)[-1]
    if not (nodes.isdigit() and int(nodes) > 1 and ordinal.isdigit()):
        raise ValueError(f"GPUBOX_SGLANG_NODES {nodes[:8]!r} and the pod name {host[:80]!r} give no rank")
    rank = int(ordinal) % int(nodes)
    head = env["GPUBOX_SGLANG_DIST"].replace(HEAD, str(int(ordinal) - rank))
    return ["--nnodes", nodes, "--node-rank", str(rank), "--dist-init-addr", head]


def peer_urls(env: dict[str, str], host: str) -> tuple[str, ...]:
    """The adapter URLs of the OTHER pods of this copy (pure; empty on one node), from the same pod name and
    GPUBOX_SGLANG_DIST template node_args reads.

    A job's input files must exist on every rank of the copy: SGLang is handed the input's PATH (request() writes it
    and sets input_reference), and each rank opens that path on its own disk. A StatefulSet gives every pod its own
    /tmp, so a conditioned job used to reach SGLang with a file that only the pod which took the request had, and the
    other ranks waited for a collective they never entered -- 16 GPUs at 0% for 30 minutes, billing, with no error
    anywhere (2026-11-17, measured in the pods). Jobs.fanout copies the files here before the job starts."""
    nodes, dist = env.get("GPUBOX_SGLANG_NODES", "1"), env.get("GPUBOX_SGLANG_DIST", "")
    ordinal = host.rsplit("-", 1)[-1]
    if not (nodes.isdigit() and int(nodes) > 1 and ordinal.isdigit() and HEAD in dist):
        return ()
    me, count = int(ordinal), int(nodes)
    head = me - me % count
    pod = dist.rsplit(":", 1)[0]  # the pod's DNS name, without torch.distributed's port
    port = env.get("GPUBOX_SGLANG_PORT", str(PORT))  # the adapter's own port, which the StatefulSet sets
    return tuple(f"http://{pod.replace(HEAD, str(k))}:{port}" for k in range(head, head + count) if k != me)


def replicas(cmd: list[str]) -> int:
    """The SGLang replicas a command runs: its --dp-size, else 1."""
    i = cmd.index("--dp-size") if "--dp-size" in cmd else -1
    return int(cmd[i + 1]) if 0 <= i < len(cmd) - 1 else 1


def model_link(model_id: str, weights: str, root: Path = MODEL_ROOT) -> str:
    """The path SGLang is given: <root>/<org>/<name>, a link to the weights named exactly as the repo (its own case),
    so SGLang's name rules see what they would see for a Hub download (research section 2). A restart links again."""
    if not REPO.fullmatch(model_id):
        raise ValueError(f"GPUBOX_MODEL_ID {model_id[:200]!r} isn't a Hub repo ID")
    link = root.joinpath(*model_id.split("/"))
    link.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(FileNotFoundError):
        link.unlink()
    link.symlink_to(weights, target_is_directory=True)
    return str(link)


# SGLang's routes, one small function each


def _call(
    method: str, path: str, body: dict | None = None, timeout: float | None = 30, base: str = SGLANG
) -> tuple[int, dict]:
    """One request to SGLang: its HTTP status and its JSON reply ({"detail": text} when it isn't a JSON object);
    Unanswered when no whole reply came (an error reply whose body breaks off too). `base` is another pod's adapter
    for Jobs.fanout (peer_urls, in the cluster only)."""
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data, {"Content-Type": "application/json"}, method=method)  # noqa: S310  an http URL: SGLANG, or a pod of this copy
    try:
        try:
            with OPENER.open(req, timeout=timeout) as r:
                status, raw = r.status, r.read()
        except urllib.error.HTTPError as e:
            with e:
                status, raw = e.code, e.read()
    except (OSError, http.client.HTTPException) as e:
        raise Unanswered(e) from None
    try:
        reply = json.loads(raw or b"{}")
    except ValueError:
        reply = raw.decode("utf-8", "replace")
    return status, reply if isinstance(reply, dict) else {"detail": reply}


def ready() -> bool:
    """SGLang's /health answers 200 within 1 s: warm and serving."""
    try:
        return _call("GET", "/health", timeout=1)[0] == 200
    except Unanswered:
        return False


def models() -> dict:
    """What SGLang resolved: its pipeline, task types and GPUs (GET /v1/models)."""
    status, reply = _call("GET", "/v1/models", timeout=5)
    card = (reply.get("data") or [{}])[0] if status == 200 else {}
    return {
        "pipeline": card.get("pipeline_name"),
        "task_types": card.get("supported_task_types") or [],
        "num_gpus": card.get("num_gpus"),
    }


def _refused_by_sglang(status: int, reply: dict) -> Refused:
    detail = str(reply.get("detail", reply))[:2000]
    return (
        Refused(400, "bad-request", f"SGLang refused it: {detail}")
        if 400 <= status < 500
        else Refused(502, "sglang-error", f"SGLang answered {status}: {detail}")
    )


def video_post(body: dict) -> str:
    """A video job queued in SGLang (POST /v1/videos): its ID. SGLang queues it and answers at once; a late reply
    within VIDEO_POST_S still gets the job tracked (its inputs held until it ends), and past it the submit lock is
    let go, Unanswered keeping the inputs for the sweep."""
    status, reply = _call("POST", "/v1/videos", body, timeout=VIDEO_POST_S)
    if status != 200 or not (isinstance(reply.get("id"), str) and ID.fullmatch(reply["id"])):
        raise _refused_by_sglang(status, reply)
    return reply["id"]


def video_get(jid: str) -> dict | None:
    """SGLang's video job (GET /v1/videos/{id}); None when it doesn't know the ID."""
    status, reply = _call("GET", f"/v1/videos/{jid}")
    if status == 404:
        return None
    if status != 200:
        raise _refused_by_sglang(status, reply)
    return reply


def video_delete(jid: str) -> None:
    """SGLang forgets the job (DELETE /v1/videos/{id}: its entry, not its file)."""
    _call("DELETE", f"/v1/videos/{jid}")


def image_post(body: dict) -> dict:
    """An image made by SGLang (POST /v1/images/generations, which answers when it is done)."""
    status, reply = _call("POST", "/v1/images/generations", body, timeout=3600)
    if status != 200:
        raise _refused_by_sglang(status, reply)
    return reply


class Jobs:
    """The copy's jobs: each one it accepted (SGLang's video ID, or its own img_<hex> for an image), in SGLang's video
    job shape ({"status", "file_path", "error", "inference_time_s"}) plus the input images it holds ("inputs") and when
    it ended ("ended"); the queue cap; the sweep. A video's state is SGLang's, read on each call."""

    def __init__(
        self,
        output: str,
        replicas: int = 1,
        out: Path = OUT,
        inp: Path = IN,
        rank: int = 0,
        peers: tuple[str, ...] = (),
    ):
        self.output, self.replicas, self.out, self.inp, self.rank = output, replicas, out, inp, rank
        self.peers = peers  # the copy's other pods (peer_urls): a job's input files go to each before it starts
        self.cap = QUEUE_PER_REPLICA * replicas
        self.table: dict[str, dict] = {}
        self.lock, self.submitting = threading.Lock(), threading.Lock()
        self.info: dict = {}

    def loaded(self) -> dict:
        """SGLang's pipeline, task types and GPUs, once it is ready (read once); 503 loading before. A node rank above
        0 serves no HTTP of SGLang's (pod 0 does): it is ready while its sglang serve runs, which the watch ends."""
        if self.rank:
            return {"node_rank": self.rank}
        if not ready():
            raise Refused(503, "loading", "SGLang is loading the model")
        if not self.info.get("pipeline"):
            self.info = models()
        return self.info

    def ping(self, body: dict) -> dict:
        return {"ok": True, **self.loaded(), "replicas": self.replicas, "output": self.output}

    def seen(self, jid: str, job: dict | None) -> dict | None:
        """Record what SGLang said of a video job; returns it."""
        with self.lock:
            entry = self.table.get(jid)
            if entry is not None and job is not None:
                entry["status"] = job.get("status")
                if entry["status"] in ENDED:
                    entry.setdefault("ended", time.time())
            elif entry is not None:  # SGLang lost it: the job is gone
                del self.table[jid]
        return job

    def read(self, jid: str) -> tuple[dict, str]:
        if self.output == "video":
            return status_of(self.seen(jid, video_get(jid)), MEDIA["video"])
        with self.lock:
            job = dict(self.table[jid]) if jid in self.table else None
        return status_of(job, MEDIA["image"])

    def unfinished(self) -> int:
        with self.lock:
            return sum(e["status"] not in ENDED for e in self.table.values())

    def admit(self, queue: bool = True) -> None:
        """429 busy at the cap, once the unfinished video jobs' states are SGLang's again (M11); with `queue` false
        (a caller choosing among copies) once every replica has a job."""
        if self.output == "video":
            with self.lock:
                running = [j for j, e in self.table.items() if e["status"] not in ENDED]
            for jid in running:
                self.seen(jid, video_get(jid))
        cap = self.cap if queue else self.replicas
        if self.unfinished() >= cap:
            raise Refused(429, "busy", f"{cap} jobs are waiting or running: try again when one ends")

    def place(self, body: dict) -> dict:
        """Write one input file of a job another pod of this copy took (op place, Jobs.fanout): the same name under the
        same input directory, so every rank opens the same path. The name must be one request() makes (PLACE_NAME), so
        this writes nothing outside that directory and overwrites nothing else."""
        name, b64 = body.get("name"), body.get("b64")
        if not isinstance(name, str) or not PLACE_NAME.fullmatch(name):
            raise bad("name must be a job input file's name")
        if not isinstance(b64, str):
            raise bad("b64 must be the file as base64")
        try:
            data = base64.b64decode(b64, validate=True)
        except binascii.Error:
            raise bad("b64 isn't base64") from None
        path = self.inp / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return {"placed": name, "bytes": len(data)}

    def fanout(self, files: list[tuple[Path, bytes]]) -> None:
        """Copy a job's input files to the copy's other pods before the job starts (peer_urls says why). A pod that
        does not take a file refuses the job, because submitting anyway is the deadlock: the ranks that can read the
        input spin, the rest wait, no GPU does anything and the nodes bill until someone stops them."""
        for path, data in files:
            b64 = base64.b64encode(data).decode()
            if len(b64) + 128 > BODY_MAX:
                raise bad(
                    f"{path.name} is too big to copy to the other nodes "
                    f"({len(data)} bytes; the limit is {(BODY_MAX - 128) // 4 * 3} as a file): send a smaller input, "
                    "or deploy with nodes = 1 in [eks]"
                )
            for url in self.peers:
                try:
                    status, reply = _call(
                        "POST", "/invocations", {"op": "place", "name": path.name, "b64": b64}, base=url
                    )
                except Unanswered:
                    raise Refused(503, "nodes-not-ready", f"{url} didn't answer with the job's input") from None
                if status != 200:
                    said = reply.get("message") or reply.get("detail") or status
                    raise Refused(503, "nodes-not-ready", f"{url} didn't take {path.name}: {said}")

    def submit(self, body: dict) -> dict:
        sg, files = request(body, self.output, self.inp)
        queue = body.get("queue", True)
        if not isinstance(queue, bool):
            raise bad("queue must be true or false")
        types = self.loaded()["task_types"]
        if "task_type" in sg and sg["task_type"].upper() not in types:
            raise bad(f"task_type must be one of the model's: {', '.join(types)}")
        with self.submitting:
            self.admit(queue)
            for path, data in files:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            self.fanout(files)  # every rank opens the input by path, so it must exist on every pod before the job
            entry = {"status": "queued", "inputs": [str(p) for p, _ in files]}
            if self.output == "image":
                jid = f"img_{uuid.uuid4().hex}"
                with self.lock:
                    self.table[jid] = entry
                threading.Thread(target=self.make_image, args=(jid, image_body(sg)), daemon=True).start()
                return {"id": jid, "status": "queued"}
            try:
                jid = video_post(sg)
            except Refused as e:
                if not isinstance(e, Unanswered):  # SGLang refused it; with no reply it may hold them: the sweep's
                    for path, _ in files:
                        path.unlink(missing_ok=True)
                raise
            with self.lock:
                self.table[jid] = entry
        return {"id": jid, "status": "queued"}

    def make_image(self, jid: str, body: dict) -> None:
        """An image job's worker: SGLang's image, written to <out>/<id>.png; any failure is the job's."""
        try:
            reply = image_post(body)
            path = self.out / f"{jid}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(base64.b64decode(reply["data"][0]["b64_json"]))
            done = {"status": "completed", "file_path": str(path), "inference_time_s": reply.get("inference_time_s")}
        except Exception as e:  # the job reports it
            said = e.message if isinstance(e, Refused) else f"{type(e).__name__}: {e}"
            done = {"status": "failed", "error": {"message": said}}
        with self.lock:
            if jid in self.table:
                self.table[jid].update(done, ended=time.time())

    def status(self, body: dict) -> dict:
        jid, wait = job_id(body), body.get("wait", 0)
        if isinstance(wait, bool) or not isinstance(wait, int | float) or not 0 <= wait <= WAIT_MAX_S:
            raise bad(f"wait must be 0 to {WAIT_MAX_S} seconds")
        deadline = time.monotonic() + wait
        st, _ = self.read(jid)
        while st["status"] == "running" and time.monotonic() < deadline:
            time.sleep(max(0.0, min(2.0, deadline - time.monotonic())))
            st, _ = self.read(jid)
        return {"id": jid, **st}

    def fetch(self, body: dict) -> dict:
        jid, part = job_id(body), body.get("part")
        if type(part) is not int or part < 0:
            raise bad("part must be a whole number from 0")
        st, path = self.read(jid)
        if st["status"] != "done":
            raise Refused(409, "not-done", f"the job is {st['status']}: fetch it once status says done")
        if not inside(path, self.out):
            raise bad("the job's file isn't in the adapter's output directory")
        if part >= st["parts"]:
            raise bad(f"part must be below {st['parts']}")
        with Path(path).open("rb") as f:
            f.seek(part * PART)
            data = f.read(PART)
        return {
            "id": jid,
            "part": part,
            "parts": st["parts"],
            "media_type": st["media_type"],
            "b64": base64.b64encode(data).decode(),
        }

    def delete(self, body: dict) -> dict:
        jid = job_id(body)
        st, path = self.read(jid)
        if st["status"] == "running":  # SGLang 0.5.22 can't stop a job (video_api.py: "TODO: support aborting a job")
            raise Refused(409, "not-done", "the job is running, and SGLang can't stop it: delete it once it ends")
        if path and inside(path, self.out):
            Path(path).unlink(missing_ok=True)
        if self.output == "video":
            video_delete(jid)
        with self.lock:
            self.table.pop(jid, None)
        return {"id": jid, "deleted": True}

    def sweep(self, now: float | None = None) -> None:
        """Remove every file under the output and upload directories (SGLang's own copies too) written more than
        KEEP_S ago, except an unfinished job's inputs (N5), and the jobs that ended that long ago."""
        cutoff = (time.time() if now is None else now) - KEEP_S
        with self.lock:
            keep = {p for e in self.table.values() if e["status"] not in ENDED for p in e["inputs"]}
            self.table = {j: e for j, e in self.table.items() if e.get("ended", cutoff) >= cutoff}
        for root in (self.out, self.inp):
            for f in root.rglob("*") if root.is_dir() else ():
                with contextlib.suppress(FileNotFoundError):
                    if f.is_file() and str(f) not in keep and f.stat().st_mtime < cutoff:
                        f.unlink()


def answer(jobs: Jobs, method: str, path: str, raw: bytes) -> tuple[int, dict]:
    """One call: /ping (GET or POST) and POST /invocations, whose JSON object's op (default ping) runs on `jobs`."""
    try:
        if path == "/ping":
            return 200, jobs.ping({})
        if (method, path) != ("POST", "/invocations"):
            raise Refused(404, "not-found", "the adapter answers GET or POST /ping and POST /invocations")
        try:
            body = json.loads(raw)
        except (ValueError, RecursionError):
            raise bad("the body isn't JSON") from None
        if not isinstance(body, dict):
            raise bad("the body must be a JSON object")
        op = body.get("op", "ping")
        if not isinstance(op, str) or op not in KEYS:
            raise bad(f"op must be one of {', '.join(KEYS)}")
        unknown = sorted(set(body) - {"op", *KEYS[op]})
        if unknown and op != "submit":  # request() names a submit's
            raise bad(f"unknown fields for {op}: {', '.join(unknown)}")
        jobs.sweep()
        return 200, getattr(jobs, op)(body)
    except Refused as e:
        return e.status, {"error": e.error, "message": e.message}
    except OSError as e:  # the copy's own files (SGLang's silence is Unanswered)
        return 500, {"error": "adapter-error", "message": f"the copy couldn't read or write a file: {type(e).__name__}"}


class Handler(BaseHTTPRequestHandler):
    server: Server

    def do_GET(self) -> None:
        self.reply(*answer(self.server.jobs, "GET", self.path, b""))

    def do_POST(self) -> None:
        size = self.headers.get("Content-Length", "0")
        n = int(size) if size.isascii() and size.isdigit() else -1  # audit 2026-11-17: isdigit() alone takes '\xb2'
        if n < 0:
            self.reply(400, {"error": "bad-request", "message": "Content-Length isn't a byte count"})
        elif n > BODY_MAX:
            self.rfile.read(min(n, 4 * BODY_MAX))  # read first: a socket closed on unread bytes resets the call
            self.reply(413, {"error": "too-large", "message": f"the body is over {BODY_MAX} bytes"})
        else:
            self.reply(*answer(self.server.jobs, "POST", self.path, self.rfile.read(n)))

    def reply(self, status: int, doc: dict) -> None:
        data = json.dumps(doc).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - SageMaker pings every few seconds
        pass


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], jobs: Jobs):
        self.jobs = jobs
        super().__init__(address, Handler)


def serve(host: str, port: int, jobs: Jobs | None = None) -> Server:
    """The HTTP half alone, bound and not yet serving (serve_forever): with no SGLang, every call that needs it is 503
    loading (I10)."""
    return Server((host, port), jobs or Jobs("video"))


def exited(code: int, last: str) -> int:
    """The line the start watch stops at (logs.ENGINE_FATAL["sglang"]); main's return."""
    print(f"gpubox-sglang: sglang serve exited {code}: {last.strip()[:300]}", file=sys.stderr, flush=True)
    return 1


def relay(child: subprocess.Popen, last: list[str]) -> None:
    """Re-emit SGLang's stderr, keeping its last line in last[0]."""
    for line in child.stderr or ():
        sys.stderr.write(line)
        sys.stderr.flush()
        last[0] = line if line.strip() else last[0]


def watch(child: subprocess.Popen, httpd: Server, stopping: threading.Event) -> None:
    """When sglang serve exits, its exit line (STOPPING when SIGTERM stopped it), then stop the server: SageMaker
    replaces a copy whose process exits, never one whose ping fails (inference components, N6). It waits for the
    process, not for stderr's end, which a grandchild holding the pipe could keep open."""
    last = [""]
    reader = threading.Thread(target=relay, args=(child, last), daemon=True)
    reader.start()
    code = child.wait()
    reader.join(5)
    if stopping.is_set():
        print(STOPPING, file=sys.stderr, flush=True)
    else:
        exited(code, last[0])
    httpd.shutdown()


def stop(child: subprocess.Popen, stopping: threading.Event) -> None:
    """SIGTERM (SageMaker's scale-in, update or delete; the adapter is PID 1, which gets no signal it doesn't handle):
    stop sglang serve, killing it after GRACE_S. Never httpd.shutdown() here: the handler runs on serve_forever's
    thread. watch ends the server, and main returns."""
    stopping.set()
    child.terminate()
    timer = threading.Timer(GRACE_S, child.kill)
    timer.daemon = True  # no wait at exit once the child is gone
    timer.start()


def main() -> int:
    """Start `sglang serve` on the repo-named link, then serve 8080 until it exits: 1, or 0 after SIGTERM. The process
    exits through sys.exit, so atexit runs, and SageMaker replaces the copy."""
    env = os.environ
    root, out, inp, cwd = paths(Path(env.get("GPUBOX_SGLANG_TMP", str(TMP))))
    output = env.get("GPUBOX_SGLANG_OUTPUT", "")
    try:
        if output not in MEDIA:
            raise ValueError(f"GPUBOX_SGLANG_OUTPUT is {output[:20]!r}, not video or image")
        cmd = argv(
            env.get("GPUBOX_SGLANG_ARGV", "[]"),
            model_link(env["GPUBOX_MODEL_ID"], env["GPUBOX_WEIGHTS"], root),
            out,
            inp,
        )
        host = socket.gethostname()
        nodes = node_args(dict(env), host)
        cmd += nodes
        for d in (out, inp, cwd):
            d.mkdir(parents=True, exist_ok=True)
        rank = int(nodes[3]) if nodes else 0
        jobs = Jobs(output, replicas(cmd), out, inp, rank=rank, peers=peer_urls(dict(env), host))
        httpd = serve(env.get("GPUBOX_SGLANG_BIND", BIND), int(env.get("GPUBOX_SGLANG_PORT", str(PORT))), jobs)
    except (KeyError, ValueError, OSError) as e:
        return exited(2, f"{type(e).__name__}: {e}")
    print(f"gpubox-sglang: starting sglang serve {json.dumps(cmd)}", file=sys.stderr, flush=True)
    child_env = {k: v for k, v in env.items() if k != "PYTHONPATH"} | {"GPUBOX_SGLANG_CHILD": "1"}
    try:
        child = subprocess.Popen(cmd, cwd=cwd, env=child_env, stderr=subprocess.PIPE, text=True, errors="replace")  # noqa: S603
    except OSError as e:
        httpd.server_close()
        return exited(127, f"{type(e).__name__}: {e}")
    stopping = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop(child, stopping))
    threading.Thread(target=watch, args=(child, httpd, stopping), daemon=True).start()
    httpd.serve_forever()
    httpd.server_close()
    return 0 if stopping.is_set() else 1


if __name__ == "__main__":
    sys.exit(main())
