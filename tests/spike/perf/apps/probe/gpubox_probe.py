# ruff: noqa: INP001  shipped into containers as a plain module, not a package
"""PS3 probe: what an inference component's container really gets. Stdlib only, so it imports in any image.

`collect()` reads the CPU count, affinity, cgroup limits, CPU topology, thread env and the processes' affinities.
`burn()` spins N busy subprocesses for a few seconds and reports the CPU time they got, which tells a cgroup cap
(about 2 cores of CPU time from 4 spinners) from a reservation that's only a placement rule (about 4).

In the vLLM image, `ProbeMiddleware` is added with `SM_VLLM_MIDDLEWARE=gpubox_probe.ProbeMiddleware` (vLLM's
`--middleware`, an append flag) and answers `/invocations` when CustomAttributes carry `gpubox-probe=1` (or
`gpubox-probe=burn`). Every other request passes through untouched. Importing the module also logs one
`GPUBOX-PS3-PROBE {...}` line, so the facts reach CloudWatch even if no probe request is ever sent.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

CGROUP_FILES = (
    "cpu.max",
    "cpu.weight",
    "cpuset.cpus.effective",
    "memory.max",
    "memory.high",
    "memory.current",
    "cpu/cpu.cfs_quota_us",
    "cpu/cpu.cfs_period_us",
    "cpu/cpu.shares",
    "cpuset/cpuset.cpus",
    "memory/memory.limit_in_bytes",
)
ENV_KEYS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "TORCH_NUM_THREADS",
    "CUDA_VISIBLE_DEVICES",
    "NVIDIA_VISIBLE_DEVICES",
    "RAY_SERVE_RUN_USER_CODE_IN_SEPARATE_THREAD",
    "SM_VLLM_MODEL",
    "GPUBOX_THREADS",
    "GPUBOX_NUM_CPUS",
    "GPUBOX_BATCH",
    "GPUBOX_OFFLOAD",
)
BUSY = "import time\nt=time.time()\nwhile time.time()-t<{s}:\n    pass\nprint(time.process_time())"


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _status(pid: str) -> dict:
    keep = ("Name", "Cpus_allowed_list", "Threads", "VmRSS")
    out = {}
    for line in (_read(f"/proc/{pid}/status") or "").splitlines():
        key, _, value = line.partition(":")
        if key in keep:
            out[key] = value.strip()
    return out


def _environ(pid: str) -> dict:
    try:
        raw = Path(f"/proc/{pid}/environ").read_bytes()
    except OSError:
        return {}
    pairs = (item.split(b"=", 1) for item in raw.split(b"\0") if b"=" in item)
    env = {k.decode(errors="replace"): v.decode(errors="replace") for k, v in pairs}
    return {k: env[k] for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS") if k in env}


def processes() -> list[dict]:
    """Every python or vllm process: its command, the CPUs it may run on, its threads and its thread env."""
    out = []
    for entry in sorted(Path("/proc").iterdir(), key=lambda p: p.name):
        if not entry.name.isdigit():
            continue
        cmd = (_read(f"/proc/{entry.name}/cmdline") or "").replace("\0", " ").strip()
        if not cmd or not any(word in cmd for word in ("python", "vllm", "ray", "raylet")):
            continue
        out.append({"pid": int(entry.name), "cmd": cmd[:160], **_status(entry.name), **_environ(entry.name)})
    return out[:40]


def topology() -> dict:
    info: dict = {}
    for line in (_read("/proc/cpuinfo") or "").splitlines():
        key, _, value = line.partition(":")
        key = key.strip()
        if key in {"model name", "siblings", "cpu cores"} and key not in info:
            info[key] = value.strip()
    info["thread_siblings_cpu0"] = _read("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list")
    info["online"] = _read("/sys/devices/system/cpu/online")
    for line in (_read("/proc/meminfo") or "").splitlines():
        if line.startswith("MemTotal"):
            info["mem_total"] = line.split(":", 1)[1].strip()
    return info


def burn(procs: int = 4, seconds: float = 4.0) -> dict:
    """Spin `procs` busy subprocesses for `seconds` of wall time; report the CPU time each got."""
    t0 = time.time()
    children = [
        subprocess.Popen([sys.executable, "-c", BUSY.format(s=seconds)], stdout=subprocess.PIPE, text=True)
        for _ in range(procs)
    ]
    cpu: list[float | None] = []
    for c in children:
        out, _ = c.communicate(timeout=seconds + 60)
        try:
            cpu.append(round(float(out.strip().splitlines()[-1]), 2))
        except (ValueError, IndexError):
            cpu.append(None)
    wall = round(time.time() - t0, 2)
    got = sum(x for x in cpu if x is not None)
    return {
        "procs": procs,
        "seconds": seconds,
        "wall_s": wall,
        "cpu_s": cpu,
        "effective_cores": round(got / seconds, 2),
    }


def _nproc(*args: str, env: dict | None = None) -> str:
    try:
        return subprocess.run(
            ["nproc", *args],  # noqa: S607  coreutils nproc on the container's PATH
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            env=env,
        ).stdout.strip()
    except OSError as e:
        return f"error: {e}"


def collect(with_burn: bool = False) -> dict:
    out: dict = {"pid": os.getpid(), "time": time.time()}
    # GNU nproc honors OMP_NUM_THREADS / OMP_THREAD_LIMIT, so inside a Ray replica plain `nproc` echoes num_cpus.
    no_omp = {k: v for k, v in os.environ.items() if k not in {"OMP_NUM_THREADS", "OMP_THREAD_LIMIT"}}
    out["nproc"] = _nproc()
    out["nproc_without_omp_env"] = _nproc(env=no_omp)
    out["nproc_all"] = _nproc("--all", env=no_omp)
    out["os_cpu_count"] = os.cpu_count()
    out["sched_getaffinity"] = sorted(os.sched_getaffinity(0))
    out["cgroup"] = {f: v for f in CGROUP_FILES if (v := _read(f"/sys/fs/cgroup/{f}")) is not None}
    out["proc_self_cgroup"] = _read("/proc/self/cgroup")
    out["topology"] = topology()
    out["env"] = {k: os.environ.get(k) for k in ENV_KEYS}
    torch = sys.modules.get("torch")
    out["torch_num_threads"] = torch.get_num_threads() if torch is not None else None
    out["torch_num_interop_threads"] = torch.get_num_interop_threads() if torch is not None else None
    out["processes"] = processes()
    if with_burn:
        out["burn"] = burn()
    return out


def _probe_mode(scope: dict) -> str | None:
    for key, value in scope.get("headers", []):
        if key.lower() == b"x-amzn-sagemaker-custom-attributes":
            for part in value.decode(errors="replace").split(";"):
                name, _, mode = part.strip().partition("=")
                if name == "gpubox-probe":
                    return mode or "1"
    return None


class ProbeMiddleware:
    """ASGI middleware for vLLM: answer probe requests, pass every other request through."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        mode = _probe_mode(scope) if scope.get("type") == "http" and scope.get("path") == "/invocations" else None
        if mode is None:
            await self.app(scope, receive, send)
            return
        facts = await asyncio.to_thread(collect, mode == "burn")
        body = json.dumps(facts, default=str).encode()
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": body})


def _log_once() -> None:
    try:
        print("GPUBOX-PS3-PROBE " + json.dumps(collect(), default=str), file=sys.stderr, flush=True)
    except Exception as e:  # never break the server that imported this module
        print(f"GPUBOX-PS3-PROBE error {e!r}", file=sys.stderr, flush=True)


if os.environ.get("GPUBOX_PROBE_LOG", "1") == "1":
    _log_once()
