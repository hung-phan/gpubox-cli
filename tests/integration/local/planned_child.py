"""gpubox in this process with the PlannedTarget stand-in (tests/harness/stand_in.py), which plans offline from the fields in a
JSON file: python -m tests.integration.local.planned_child <fields.json> <gpubox args>. A plan the test filed from a
PlannedTarget with the same fields renders again to itself here, as gpubox approve renders every plan it shows (P6
salvage section 3); other fields render another plan. Run it on a pty to answer gpubox approve's prompt. No AWS call,
no Hub call."""

import json
import sys
from pathlib import Path

from gpubox import targets
from gpubox.cli import app
from tests.harness.stand_in import PlannedTarget

if __name__ == "__main__":
    fields = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    targets.register(PlannedTarget(**fields))
    app(sys.argv[2:], prog_name="gpubox")
