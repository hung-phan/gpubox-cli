"""Spike A (local only, $0, no AWS account): what is inside the pinned Ray images?

Pulls the pinned CPU and CUDA digests of `src/gpubox/engines.lock.json` anonymously from public ECR, checks the
registry's manifest digest against the lock, and runs a probe with the image's own Python under `--network none`:
Python, glibc (so the manylinux platform tag for vendoring), `pip freeze` and its hash, `import cv2`, `sitecustomize`,
`.pth` files and whether site-packages is writable. The freeze is compared with `docker/ray/uv.lock` on the DLC repo's
main branch (spec 4.2 step 2). Extra, still $0: whether a vendored `opencv-python-headless` on PYTHONPATH shadows the
image's broken `cv2` (spec 3.8's OpenCV question). Images this test pulled are removed afterwards; references that were
already on this host are left alone.

Evidence: docs/spikes/ds/a.json, plus a-freeze-<key>.txt (the per-digest constraints file spike B vendors against).
"""

import hashlib
import json
import re
import shutil
import time
import urllib.request
from pathlib import Path

import pytest

from tests.spike.ds import ds

KEYS = ("ray-cpu", "ray-cuda")
REGISTRY = "https://public.ecr.aws"
REPO = "deep-learning-containers/ray"
DLC_RAW = "https://raw.githubusercontent.com/aws/deep-learning-containers/main/"
SOURCES = {
    "uv_lock": "docker/ray/uv.lock",
    "pyproject": "docker/ray/pyproject.toml",
    "entrypoint": "scripts/docker/ray/sagemaker_entrypoint.sh",
    "serve_py": "scripts/docker/ray/sagemaker_serve.py",
}
PROBE = Path(__file__).with_name("image_probe.py")
# Installed by pip outside the image's `uv sync --frozen`, so not in docker/ray/uv.lock (attempt 1, 2026-10-12): the
# per-digest constraints must be the image's measured freeze, not the repo's lock.
UNLOCKED = {
    "uv": "scripts/docker/common/install_python.sh: `python -m pip install --no-cache-dir uv`, unpinned",
    "prettytable": "the OSS-compliance step (setup_oss_compliance.sh runs a downloaded generator; inferred)",
    "wcwidth": "a dependency of prettytable (pip show: Required-by prettytable)",
}


def _get(url: str, headers: dict | None = None) -> bytes:
    req = urllib.request.Request(url, headers=headers or {})  # noqa: S310  fixed https URLs
    with urllib.request.urlopen(req, timeout=120) as r:  # noqa: S310
        return r.read()


def anonymous_manifest(digest: str) -> dict:
    """The registry's view, with an anonymous pull token: the manifest's own sha256 must be the pinned digest."""
    token = json.loads(_get(f"{REGISTRY}/token/?scope=repository:{REPO}:pull"))["token"]
    auth = {"Authorization": f"Bearer {token}", "Accept": ", ".join(ds.MEDIA)}
    raw = _get(f"{REGISTRY}/v2/{REPO}/manifests/{digest}", auth)
    manifest = json.loads(raw)
    config = json.loads(_get(f"{REGISTRY}/v2/{REPO}/blobs/{manifest['config']['digest']}", auth))
    c = config.get("config", {})
    env = dict(e.split("=", 1) for e in c.get("Env") or [])
    return {
        "manifest_sha256": "sha256:" + hashlib.sha256(raw).hexdigest(),
        "digest_matches_lock": "sha256:" + hashlib.sha256(raw).hexdigest() == digest,
        "media_type": manifest.get("mediaType"),
        "compressed_bytes": sum(layer["size"] for layer in manifest.get("layers", [])),
        "layers": len(manifest.get("layers", [])),
        "architecture": config.get("architecture"),
        "os": config.get("os"),
        "User": c.get("User", ""),
        "Entrypoint": c.get("Entrypoint"),
        "Cmd": c.get("Cmd"),
        "ExposedPorts": sorted((c.get("ExposedPorts") or {}).keys()),
        "NVIDIA_REQUIRE_CUDA": env.get("NVIDIA_REQUIRE_CUDA"),
        "CUDA_VERSION": env.get("CUDA_VERSION"),
        "labels": c.get("Labels") or {},
    }


def lock_packages(text: str) -> dict[str, set[str]]:
    """uv.lock's [[package]] name/version pairs (a lock lists every platform's and extra's packages)."""
    out: dict[str, set[str]] = {}
    for m in re.finditer(r'^\[\[package\]\]\nname = "([^"]+)"\nversion = "([^"]+)"', text, re.M):
        out.setdefault(ds.norm(m.group(1)), set()).add(m.group(2))
    return out


def compare(freeze: list[str], lock: dict[str, set[str]]) -> dict:
    matched, absent, differs = 0, [], []
    for name, version in ds.parse_freeze(freeze).items():
        if version in lock.get(name, set()):
            matched += 1
        elif name in lock:
            differs.append({"package": name, "image": version, "uv_lock": sorted(lock[name])})
        else:
            absent.append(f"{name}=={version}")
    return {"matched": matched, "not_in_lock": absent, "version_differs": differs}


def probe(ref: str) -> dict:
    p = ds.docker(
        "run", "--rm", "--network", "none", "--entrypoint", "python", "-v", f"{PROBE}:/probe.py:ro", ref, "/probe.py"
    )
    return json.loads(p.stdout.strip().splitlines()[-1])


def headless_cv2(ref: str, version: str, platform: str, work: Path) -> dict:
    """Vendor opencv-python-headless (same version as the image's opencv-python) on this host and put it first on
    PYTHONPATH, the way a `deps` channel would: does `import cv2` then work without the image's libGL/libxcb?"""
    target = work / "cv2deps"
    uv = shutil.which("uv") or "uv"
    rec = ds.run_tool(
        [
            *(uv, "pip", "install", "--target", str(target), "--python-platform", platform, "--python-version", "3.13"),
            *("--no-deps", "--only-binary", ":all:", "--link-mode", "copy", f"opencv-python-headless=={version}"),
        ]
    )
    code = "import cv2, json, numpy; print(json.dumps({'file': cv2.__file__, 'version': cv2.__version__, 'resize': list(cv2.resize(numpy.zeros((4, 4), 'uint8'), (2, 2)).shape)}))"
    p = ds.docker(
        "run",
        "--rm",
        "--network",
        "none",
        "-v",
        f"{target}:/deps:ro",
        "-e",
        "PYTHONPATH=/deps",
        "--entrypoint",
        "python",
        ref,
        "-c",
        code,
        check=False,
    )
    out = p.stdout.strip().splitlines()
    return {
        "install": rec,
        "wheel_bytes": sum(f.stat().st_size for f in target.rglob("*") if f.is_file()),
        "ok": p.returncode == 0,
        "result": json.loads(out[-1]) if p.returncode == 0 and out else None,
        "error": None if p.returncode == 0 else p.stderr.strip().splitlines()[-1:],
    }


@pytest.mark.local_docker
def test_a_ray_images_contents(tmp_path):
    result: dict = {"passed": False, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "images": {}}
    added: list[str] = []
    try:
        src = {k: _get(DLC_RAW + v) for k, v in SOURCES.items()}
        result["dlc_main"] = {k: {"path": SOURCES[k], "sha256": hashlib.sha256(v).hexdigest()} for k, v in src.items()}
        lock = lock_packages(src["uv_lock"].decode())
        for key in KEYS:
            entry = ds.lock_entry(key)
            digest = ds.digest_of(entry["uri"])
            ref = f"{ds.PUBLIC_RAY}@{digest}"
            rec: dict = {"lock_uri": entry["uri"], "lock_tag": entry["tag"], "public_ref": ref}
            rec["registry"] = anonymous_manifest(digest)
            rec["present_before"] = ds.image_present(ref)
            if not rec["present_before"]:
                t0 = time.time()
                ds.docker("pull", ref, timeout=3600)
                rec["pull_s"] = round(time.time() - t0, 1)
                added.append(ref)
            p = probe(ref)
            freeze = p.pop("freeze")
            ds.write_json(f"a-freeze-{key}.json", {"digest": digest, "sha256": p["freeze_sha256"], "freeze": freeze})
            rec["probe"] = p
            rec["freeze_count"] = len(freeze)
            rec["freeze_vs_uv_lock_main"] = compare(freeze, lock)
            rec["entrypoint_equals_main"] = p["entrypoint_sha256"] == result["dlc_main"]["entrypoint"]["sha256"]
            rec["serve_py_equals_main"] = p["serve_py_sha256"] == result["dlc_main"]["serve_py"]["sha256"]
            rec["platform_tag"] = p["manylinux_max"]
            rec["uv_python_platform"] = f"x86_64-{p['manylinux_max'].removesuffix('_x86_64')}"
            if key == "ray-cpu":
                version = ds.parse_freeze(freeze).get("opencv-python", "")
                rec["cv2_headless_on_pythonpath"] = headless_cv2(ref, version, rec["uv_python_platform"], tmp_path)
            result["images"][key] = rec
        for key, rec in result["images"].items():
            assert rec["registry"]["digest_matches_lock"], (key, rec["registry"])
            assert rec["probe"]["python"].startswith("3.13"), rec["probe"]["python"]
            assert rec["probe"]["glibc"], rec["probe"]
            assert "ok" in rec["probe"]["cv2"], rec["probe"]["cv2"]  # recorded either way
        # Every locked package at the lock's version, and nothing else but the known pip-installed extras.
        result["freeze_matches_uv_lock_main"] = {
            k: not r["freeze_vs_uv_lock_main"]["version_differs"]
            and {p.split("==")[0] for p in r["freeze_vs_uv_lock_main"]["not_in_lock"]} <= set(UNLOCKED)
            for k, r in result["images"].items()
        }
        result["unlocked_extras"] = UNLOCKED
        result["same_freeze_both_images"] = len({r["probe"]["freeze_sha256"] for r in result["images"].values()}) == 1
        result["passed"] = all(result["freeze_matches_uv_lock_main"].values())
        assert result["passed"], result["freeze_matches_uv_lock_main"]
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"[:2000]
        raise
    finally:
        removed = []
        for ref in added:
            if ds.docker("image", "rm", ref, check=False).returncode == 0:
                removed.append(ref)
        result["images_removed"] = removed
        result["images_left_as_found"] = [r["public_ref"] for r in result["images"].values() if r.get("present_before")]
        ds.write_json("a.json", result)
