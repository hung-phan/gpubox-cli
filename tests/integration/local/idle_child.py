"""gpubox in this process with the IdleTarget stand-in (tests/harness/stand_in.py): python -m tests.integration.local.idle_child
<gpubox args>. A plan filed from an IdleTarget renders again to itself here, as gpubox approve renders every plan it
shows. No AWS call, no Hub call."""

import sys

from gpubox import targets
from gpubox.cli import app
from tests.harness.stand_in import IdleTarget

if __name__ == "__main__":
    targets.register(IdleTarget(sys.argv[1]))
    app(["approve", *sys.argv[2:]], prog_name="gpubox")
