"""gpubox in this process with the RecordsTarget stand-in (tests/harness/stand_in.py), whose apply and teardown write
gpubox's records as SageMaker's do, over a cloud of local files: python -m tests.integration.local.records_child
<cloud dir> [--kill-after <n>] <gpubox args>. Run it on a pty to answer gpubox approve's prompt. No AWS call; a
Hub call only when gpubox.toml names a model (make_plan's detect)."""

import sys

from gpubox import targets
from gpubox.cli import app
from tests.harness.stand_in import LocalCloud, RecordsTarget

if __name__ == "__main__":
    cloud, rest, kill = sys.argv[1], sys.argv[2:], None
    if rest[:1] == ["--kill-after"]:
        kill, rest = int(rest[1]), rest[2:]
    targets.register(RecordsTarget(LocalCloud(cloud), kill_after=kill))
    app(rest, prog_name="gpubox")
