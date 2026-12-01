"""The T1's child process: vendor GPU_DEPS against the Ray CUDA image's freeze into one app dir and print one JSON
line. Spike E vendors the same pins (GPU_DEPS), so the two measure one tree."""

import json
import sys
import time
from pathlib import Path

from gpubox.config import CodeConfig
from gpubox.engines import images
from gpubox.ship import deps, vendor

# diffusers 0.41.0: tests/spike/apps/sd15/code/requirements.txt's pin, held against the Ray 2.59 image's torch 2.10.0
# (M0 spike E); accelerate 1.15.0: spike B resolved it for Python 3.13 manylinux_2_34 (docs/spikes/ds/b.json). Both
# are pure-Python wheels; spike E changes them only with its evidence in e.json, and this test follows.
GPU_DEPS = ("diffusers==0.41.0", "accelerate==1.15.0")


def main(app: Path) -> None:
    (app / "requirements.txt").write_text("\n".join(GPU_DEPS) + "\n", encoding="utf-8")
    t0 = time.monotonic()
    v = vendor.vendor(app, CodeConfig(), images.engine("ray-cuda"))
    assert v is not None
    print(
        json.dumps(
            {
                "seconds": round(time.monotonic() - t0, 1),
                "bytes": v.packed.size,
                "files": v.packed.files,
                "shipped": [f"{p.name}=={p.version}" for p in v.lock.vendored],
                "provided": list(v.lock.provided),
                "warn_bytes": deps.WARN_BYTES,
            }
        )
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
