"""Spike A's in-image probe: run with the image's own Python (`docker run --network none ... python /probe.py`).
Prints one JSON object. Stdlib only, plus `packaging`, which the Ray DLC installs."""

import hashlib
import importlib.util
import json
import os
import platform
import re
import site
import subprocess
import sys
import sysconfig
from pathlib import Path


def sha256(path: str) -> str | None:
    p = Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def first_line(cmd: list[str]) -> str:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
        return ((p.stdout or p.stderr).strip().splitlines() or [""])[0]
    except OSError as e:
        return f"error: {e}"


def try_import(name: str) -> dict:
    try:
        mod = __import__(name)
        return {"ok": True, "version": getattr(mod, "__version__", None), "file": getattr(mod, "__file__", None)}
    except Exception as e:  # recorded, not raised: the import result is the finding
        return {"ok": False, "error": f"{type(e).__name__}: {e}"[:300]}


def main() -> None:
    out: dict = {"python": platform.python_version(), "executable": sys.executable, "arch": platform.machine()}
    out["glibc"] = os.confstr("CS_GNU_LIBC_VERSION")
    out["ldd"] = first_line(["ldd", "--version"])
    rel = Path("/etc/os-release").read_text(encoding="utf-8") if Path("/etc/os-release").exists() else ""
    m = re.search(r'^PRETTY_NAME="?([^"\n]+)', rel, re.M)
    out["os"] = m.group(1) if m else None
    out["sysconfig_platform"] = sysconfig.get_platform()
    from packaging import tags

    sys_tags = [str(t) for t in tags.sys_tags()]
    out["platform_tags_top"] = sys_tags[:3]
    many = sorted({int(x) for x in re.findall(r"manylinux_2_(\d+)_x86_64", " ".join(sys_tags))})
    out["manylinux_max"] = f"manylinux_2_{many[-1]}_x86_64" if many else None
    sp = site.getsitepackages()
    out["site_packages"] = sp
    out["site_packages_writable"] = {p: os.access(p, os.W_OK) for p in sp}
    out["pth_files"] = sorted(str(p) for d in sp for p in Path(d).glob("*.pth"))
    out["sitecustomize"] = getattr(importlib.util.find_spec("sitecustomize"), "origin", None)
    out["usercustomize"] = getattr(importlib.util.find_spec("usercustomize"), "origin", None)
    ray = importlib.util.find_spec("ray")  # found, not imported
    third = Path(ray.origin).parent / "thirdparty_files" if ray and ray.origin else None
    out["thirdparty"] = sorted(p.name for p in third.glob("*.dist-info")) if third else []  # Ray's vendored packages
    out["uid"] = os.getuid()
    out["env"] = {k: v for k, v in os.environ.items() if k.startswith(("NVIDIA_", "CUDA_", "PYTHON", "LD_", "SM_"))}
    freeze = subprocess.run(
        [sys.executable, "-m", "pip", "freeze", "--all"], capture_output=True, text=True, timeout=300, check=True
    ).stdout.split()
    lines = sorted(line for line in freeze if line)
    out["freeze"] = lines
    out["freeze_sha256"] = hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest()
    out["pip"] = first_line([sys.executable, "-m", "pip", "--version"])
    out["uv"] = first_line(["uv", "--version"])
    out["cv2"] = try_import("cv2")
    out["torch"] = try_import("torch")
    if out["torch"]["ok"]:
        import torch

        out["torch"]["cuda"] = torch.version.cuda
    out["entrypoint_sha256"] = sha256("/usr/local/bin/sagemaker_entrypoint.sh")
    out["serve_py_sha256"] = sha256("/app/sagemaker_serve.py")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
