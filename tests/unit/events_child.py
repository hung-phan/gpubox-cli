"""Writer process for the concurrent-append test: python -m tests.unit.events_child <path> <writer> <count>."""

import sys
from pathlib import Path

from gpubox.events import Emitter

path, writer, count = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
em = Emitter("gliner2-base-v1-3fa9c2", path=path, json_out=False, echo=False)
for seq in range(count):
    em.emit("plan", "started", {"command": "deploy", "writer": writer, "seq": seq, "pad": "x" * 2000})
