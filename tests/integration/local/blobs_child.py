"""gpubox in this process with the SharedBlobsTarget stand-in (tests/harness/stand_in.py), which plans with the real render
against a cloud of local files (a blob held there renders `none`, else `create`) and applies each shared blob through
blobs.blob_step: python -m tests.integration.local.blobs_child <cloud dir> <gpubox args>. Run it on a pty to answer
gpubox approve's prompt. No AWS call, no Hub call."""

import sys

from gpubox import targets
from gpubox.cli import app
from tests.harness.stand_in import LocalCloud, SharedBlobsTarget

if __name__ == "__main__":
    targets.register(SharedBlobsTarget(LocalCloud(sys.argv[1])))
    app(sys.argv[2:], prog_name="gpubox")
