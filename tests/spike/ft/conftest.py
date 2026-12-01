"""Fine-tuning spikes S0-S3 (docs/research/2026-10-12-finetuning-options.md section 5).

The shared `gpubox` stack (bucket + `gpubox` + `gpubox-runtime`) is kept between sessions (human 2026-10-11), and a
parallel Part B session may own its template. So these spikes never create, update or delete it: this module's
`aws_stack` only checks that it exists. The draft training IAM lives in the separate `gpubox-ft-spike` stack
(tests/spike/ft/train-spike.yaml), which the spikes create and delete themselves.
"""

import fcntl
import json
import time
from pathlib import Path

import pytest

from tests.harness import testenv

READY = {"CREATE_COMPLETE", "UPDATE_COMPLETE", "UPDATE_ROLLBACK_COMPLETE"}
STACK_LOG = Path("docs/spikes/ft/spike-stack.json")


class SpikeStack:
    """The draft training IAM stack for this session: `ensure(**params)` creates it or updates it to exactly these
    parameters (the rest take the template defaults)."""

    def __init__(self, admin):
        self.admin, self.events = admin, []

    def ensure(self, **params: str) -> dict[str, str]:
        from tests.spike.ft import ft

        t0 = time.time()
        outputs = ft.ensure_spike_stack(self.admin, **params)
        self.events.append({"ensure": params, "seconds": round(time.time() - t0, 1)})
        return outputs


@pytest.fixture(scope="session")
def aws_stack():
    """The shared stack, used as it is. Same lock protocol as tests/spike's aws_stack: stack-users.lock is held shared
    while this session runs (so no other session's last-one-out reap or template update runs under it), and the last
    session out reaps every per-run test resource (gpubox:app=test-*, never the fixtures) and verifies none is left."""
    from tests.reaper import reap as reaper
    from tests.spike import sm
    from tests.spike.conftest import bucket_stop

    locks = testenv.locks_dir()  # tests/spike's lock folder: .integration/locks in the main checkout
    s = sm.session()
    setup, users = (
        Path(locks / "stack-setup.lock").open("w", encoding="utf-8"),  # noqa: SIM115  held open for the session: the flock lives as long as the fd
        Path(locks / "stack-users.lock").open("w", encoding="utf-8"),  # noqa: SIM115  held open for the session
    )
    fcntl.flock(setup, fcntl.LOCK_EX)
    try:
        cfn = s.client("cloudformation")
        status = cfn.describe_stacks(StackName=sm.STACK)["Stacks"][0]["StackStatus"]
        if status not in READY:
            raise RuntimeError(f"the shared {sm.STACK} stack is {status}; the ft spikes never create or update it")
        # the bucket's own tags, once, before any test (fix round 4, R3-2)
        if why := bucket_stop(reaper._bucket_refusal(s.client("s3"), reaper.harness_bucket(sm.ACCOUNT))):
            raise RuntimeError(why)
        fcntl.flock(users, fcntl.LOCK_SH)
    finally:
        fcntl.flock(setup, fcntl.LOCK_UN)
    try:
        yield s
    finally:
        fcntl.flock(users, fcntl.LOCK_UN)
        fcntl.flock(setup, fcntl.LOCK_EX)
        try:
            try:
                fcntl.flock(users, fcntl.LOCK_EX | fcntl.LOCK_NB)
                last = True
            except BlockingIOError:
                last = False  # another session is still running; it cleans up when it ends
            if last:
                left = reaper.reap(s, reaper.find(s, None, include_fixtures=False), apply=True)
                assert left == [], left
        finally:
            fcntl.flock(setup, fcntl.LOCK_UN)
            setup.close()
            users.close()


@pytest.fixture(scope="session")
def spike_stack(aws_stack):
    """The `gpubox-ft-spike` stack (draft training IAM), deleted and verified gone when the session ends, pass or
    fail. It's set up after aws_stack, so it's torn down first, while the shared-stack locks are still held."""
    from tests.spike.ft import ft

    st = SpikeStack(aws_stack)
    try:
        yield st
    finally:
        t0 = time.time()
        gone = ft.delete_spike_stack(aws_stack)
        entry = {
            "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "events": st.events,
            "delete": gone,
            "delete_s": round(time.time() - t0, 1),
        }
        log = json.loads(STACK_LOG.read_text(encoding="utf-8")) if STACK_LOG.exists() else []
        STACK_LOG.parent.mkdir(parents=True, exist_ok=True)
        STACK_LOG.write_text(json.dumps([*log, entry], indent=2) + "\n", encoding="utf-8")
        assert gone["stack"] in {"deleted", "absent"}, gone
