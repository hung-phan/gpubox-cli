"""T2: targets/sagemaker/logs.py on a real CloudWatch log group, read as the operator role (LogsOwnNames). As admin,
the test makes the IC log group a deployment of its own would have (gpubox:app=test-<id>), writes lines to it, then
reads them the three ways gpubox does: the start-up probe (stream_started), an error's logs_tail (tail) and
`gpubox logs --follow` (lines). It also checks that a refusal and a bad parameter are raised, not taken for a missing
group. No endpoint: cost $0 (one log group holding a few bytes, deleted at the end; the reaper's log-group sweep is the
backstop)."""

import signal
import time
from contextlib import contextmanager

import pytest
from botocore.exceptions import ClientError

from gpubox.targets.sagemaker.logs import fetch, lines, stream_started, tail
from gpubox.targets.sagemaker.render import ResourceNames
from tests.integration.aws import t2 as harness

STREAM = "t2/0"
WAIT_S = 180  # CloudWatch indexes new events with a lag, usually seconds
OTHER_GROUP = "/aws/sagemaker/ProcessingJobs"  # a group outside the operator's reads (M1c granted it TrainingJobs)


class DeadlineError(Exception):  # not TimeoutError: see deadline
    """The deadline passed."""


@contextmanager
def deadline(seconds: int, what: str):
    """Fail instead of hanging: a follow loop polls forever by design, so a line that never arrives would block next().
    The alarm may fire inside a CloudWatch call, so it raises an exception botocore doesn't retry: TimeoutError is
    socket.timeout, which urllib3 turns into a read timeout that botocore retries, and the loop would go on polling
    with no alarm left."""

    def expire(signum, frame):
        raise DeadlineError(f"{what}: nothing within {seconds}s")

    old = signal.signal(signal.SIGALRM, expire)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def until(read, want: object, what: str):
    """Read until it returns `want` (GetLogEvents and DescribeLogStreams can lag a put by a few seconds)."""
    stop, got = time.time() + WAIT_S, None
    while time.time() < stop:
        got = read()
        if got == want:
            return got
        time.sleep(3)
    raise AssertionError(f"{what}: still {got!r} after {WAIT_S}s, want {want!r}")


@pytest.mark.aws
def test_logs_reads_a_real_group_as_the_operator(t2):
    dep = harness.run_id("t2-logs")
    endpoint_group, ic_group = ResourceNames.of(dep).log_groups
    logs, following = t2.admin.client("logs"), None

    def put(*messages: str) -> int:
        ms = int(time.time() * 1000)
        events = [{"timestamp": ms + i, "message": m} for i, m in enumerate(messages)]
        logs.put_log_events(logGroupName=ic_group, logStreamName=STREAM, logEvents=events)
        return ms

    try:
        logs.create_log_group(logGroupName=ic_group, tags={"gpubox:app": f"test-{dep}", "gpubox:deployment": dep})
        logs.put_retention_policy(logGroupName=ic_group, retentionInDays=1)
        logs.create_log_stream(logGroupName=ic_group, logStreamName=STREAM)
        t0 = put("first line\n", f"second line from gpubox-{dep}")
        reader = harness.operator(dep)  # the probe and the tail run inside an apply: DescribeLogStreams, GetLogEvents

        # The start-up probe: the IC group has a stream, none created after a later start; no endpoint group exists.
        assert until(lambda: stream_started(reader, ic_group, 0), True, "the new stream")
        assert stream_started(reader, ic_group, t0 + 3_600_000) is False
        assert stream_started(reader, endpoint_group, 0) is False

        # An error's logs_tail: the newest lines, oldest first, scrubbed of names; the missing endpoint group is
        # skipped.
        both = "first line\nsecond line from <name>"
        assert until(lambda: tail(reader, dep), both, "the tail") == both
        assert tail(reader, dep, lines=1) == "second line from <name>"

        # `gpubox logs --follow`: the lines so far, then, after a poll interval, one written while it follows.
        following = lines(reader, dep, t0, follow=True, poll_s=2)
        with deadline(WAIT_S, "the first two lines"):
            got = [next(following), next(following)]
        put("third line")
        with deadline(WAIT_S, "a line written while following"):
            got.append(next(following))
        assert [(x["source"], x["message"]) for x in got] == [
            ("ic", "first line"),
            ("ic", f"second line from gpubox-{dep}"),
            ("ic", "third line"),
        ]
        assert [x["ms"] for x in got] == sorted(x["ms"] for x in got)

        # Only a missing group means "no lines yet"; anything else is raised. IAM refuses the operator a group
        # outside gpubox-* names (the probe), and a log group name with a space is a bad parameter (`gpubox logs`).
        with pytest.raises(ClientError) as denied:
            stream_started(reader, OTHER_GROUP, 0)
        assert denied.value.response["Error"]["Code"].startswith("AccessDenied"), denied.value
        with pytest.raises(ClientError) as bad:
            fetch(reader, f"{dep} x", t0, {})
        assert bad.value.response["Error"]["Code"] != "ResourceNotFoundException", bad.value
    finally:
        if following is not None:
            following.close()
        assert t2.reap(dep) == []
