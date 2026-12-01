"""Deployment-spec spikes A-D (docs/research/2026-10-12-deployment-spec.md section 9).

The shared `gpubox` stack (bucket + `gpubox` + `gpubox-runtime`) is kept between sessions (human 2026-10-11), and a
parallel Part B session may own its template. So these spikes never create, update or delete it: this module's
`aws_stack` only checks that it exists, and holds tests/spike's stack-users lock shared so no other session's
last-one-out sweep runs under it. At the end it reaps only this session's own runs (`ds.RUNS`), never another
session's `test-*` resources (the shared account rule: never touch what you didn't create). The draft 0.7 IAM lives in
the separate `gpubox-ds-spike` stack (ds-spike.yaml), which `spike_stack` creates and deletes.

Spike A is local only: it's marked `local_docker`, never `aws`, and runs only with GPUBOX_SPIKE=1 and a working docker,
because it pulls about 11 GB of public images.
"""

import fcntl
import os
import time
from pathlib import Path

import pytest

from tests.harness import testenv

READY = {"CREATE_COMPLETE", "UPDATE_COMPLETE", "UPDATE_ROLLBACK_COMPLETE"}


def pytest_configure(config):
    config.addinivalue_line("markers", "local_docker: pulls and runs images with the local docker (no AWS)")


def pytest_collection_modifyitems(config, items):
    from tests.spike.ds import ds

    marked = [i for i in items if i.get_closest_marker("local_docker")]
    if not marked:
        return
    if os.environ.get("GPUBOX_SPIKE") != "1":
        reason = "local docker spike (pulls public images): set GPUBOX_SPIKE=1"
    elif not ds.docker_ok():
        reason = "docker is not available"
    else:
        return
    for item in marked:
        item.add_marker(pytest.mark.skip(reason=reason))


@pytest.fixture(scope="session")
def aws_stack():
    """The shared stack, used as it is (never created, updated or deleted here), and the bucket's own tags checked
    once before any test (bucket_stop, fix round 4, R3-2)."""
    from tests.reaper import reap as reaper
    from tests.spike import sm
    from tests.spike.conftest import bucket_stop
    from tests.spike.ds import ds

    locks = testenv.locks_dir()  # tests/spike's lock folder: .integration/locks in the main checkout
    s = sm.session()
    setup, users = (
        Path(locks / "stack-setup.lock").open("w", encoding="utf-8"),  # noqa: SIM115  held open for the session: the flock lives as long as the fd
        Path(locks / "stack-users.lock").open("w", encoding="utf-8"),  # noqa: SIM115  held open for the session
    )
    fcntl.flock(setup, fcntl.LOCK_EX)
    try:
        status = s.client("cloudformation").describe_stacks(StackName=sm.STACK)["Stacks"][0]["StackStatus"]
        if status not in READY:
            raise RuntimeError(f"the shared {sm.STACK} stack is {status}; the ds spikes never create or update it")
        # the bucket's own tags, once, before any test (fix round 4, R3-2)
        if why := bucket_stop(reaper._bucket_refusal(s.client("s3"), reaper.harness_bucket(sm.ACCOUNT))):
            raise RuntimeError(why)
        fcntl.flock(users, fcntl.LOCK_SH)
    finally:
        fcntl.flock(setup, fcntl.LOCK_UN)
    try:
        yield s
    finally:
        try:
            left = []
            for run_id in ds.RUNS:
                found = reaper.find(s, run_id, s3_prefixes=(f"bundles/test-{run_id}/", f"weights/test-{run_id}/"))
                left += reaper.reap(s, found, apply=True)
            assert left == [], left
        finally:
            fcntl.flock(users, fcntl.LOCK_UN)
            setup.close()
            users.close()


class SpikeStack:
    """The draft 0.7 IAM stack for this session: `ensure()` creates it (or updates it to the session's parameters)."""

    def __init__(self, admin):
        self.admin, self.events = admin, []
        self.outputs: dict[str, str] = {}

    def ensure(self) -> dict[str, str]:
        from tests.spike.ds import ds

        if not self.outputs:
            t0 = time.time()
            self.outputs = ds.ensure_spike_stack(self.admin, **ds.SESSION_PARAMS)
            self.events.append({"ensure": ds.SESSION_PARAMS, "seconds": round(time.time() - t0, 1)})
        return self.outputs


@pytest.fixture(scope="session")
def spike_stack(aws_stack):
    """The `gpubox-ds-spike` stack, deleted and verified gone when the session ends, pass or fail. It's set up after
    aws_stack, so it's torn down first, while the shared-stack lock is still held."""
    from tests.spike.ds import ds

    st = SpikeStack(aws_stack)
    try:
        yield st
    finally:
        t0 = time.time()
        gone = ds.delete_spike_stack(aws_stack)
        entry = {
            "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "events": st.events,
            "delete": gone,
            "delete_s": round(time.time() - t0, 1),
        }
        log = ds.read_json("spike-stack.json")
        prior = log if isinstance(log, list) else []
        ds.write_json("spike-stack.json", [*prior, entry])
        assert gone["stack"] in {"deleted", "absent"}, gone
