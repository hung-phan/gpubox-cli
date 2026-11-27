import contextlib
import fcntl
import os
from pathlib import Path

import pytest

from tests.harness import testenv

HERE = Path(__file__).resolve().parent
TEMPLATE = Path(__file__).parents[2] / "src" / "gpubox" / "cfn" / "bootstrap.yaml"


SERIAL = (
    "spikes run serially: run them without -n (the perf spikes time latency and throughput, which tests running "
    "beside them on this host and in the account would skew)"
)


def serial(env=os.environ) -> str | None:
    """The skip reason for a spike under more than one xdist worker (pure, from the environment xdist gives each
    worker). `make test-aws` runs T2 in parallel; the spikes stay serial (docs/verification.md, The locks that serialize paid runs)."""
    count = env.get("PYTEST_XDIST_WORKER_COUNT", "")
    return SERIAL if count.isdigit() and int(count) > 1 else None


def pytest_collection_modifyitems(config, items):
    if os.environ.get("GPUBOX_SPIKE") != "1":
        reason = "real AWS test: set GPUBOX_SPIKE=1"
    else:
        # The account, profiles (in your AWS config) and role, from .env; and one worker at most.
        reason = testenv.missing(testenv.SPIKE_NEEDS) or serial()
    if reason is None:
        return
    skip = pytest.mark.skip(reason=reason)
    for item in items:
        if item.get_closest_marker("aws") and Path(item.path).resolve().is_relative_to(HERE):
            item.add_marker(skip)


STACK_TAGS = [{"Key": "gpubox:app", "Value": "test-fixtures"}, {"Key": "gpubox:version", "Value": "spike"}]
WAIT = {"Delay": 15, "MaxAttempts": 80}
BUSY_STACK = "another session is using the gpubox test stack at a different template; wait for it to finish"


def claim_update(users) -> None:
    """Before an update_stack (call it holding stack-setup.lock): refuse while another session holds stack-users.lock,
    so a live session's operator policy never changes under it. On success this session holds stack-users.lock
    exclusively; aws_stack downgrades it to shared once the stack is ready."""
    try:
        fcntl.flock(users, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError(BUSY_STACK) from None


def same_template(stored: str, body: str) -> bool:
    """Equal but for comments and blank lines. CloudFormation answers a comment-only edit with "No updates
    are to be performed" and keeps the old text, so such an edit (a whole line's, or one at a line's end) is the same
    template here."""

    def uncommented(line: str) -> str:  # YAML: "#" after a space (or first) starts a comment, outside quoted values
        quote = None
        for i, ch in enumerate(line):
            if quote:
                quote = None if ch == quote else quote
            elif ch in "\"'" and (i == 0 or line[i - 1] in " [{,:"):
                quote = ch
            elif ch == "#" and (i == 0 or line[i - 1].isspace()):
                return line[:i].rstrip()
        return line.rstrip()

    def significant(t: str) -> list[str]:
        return [kept for line in t.splitlines() if (kept := uncommented(line)).strip()]

    return significant(stored) == significant(body)


def wanted_parameters(admin: str, region: str) -> list[dict]:
    """The test stack's parameters: the admin role as its one principal, and AllowedInstanceTypes and
    TrainInstanceTypes overrides with the test account's types only (testenv.TEST_TYPES, TEST_TRAIN_TYPES; the human,
    2026-10-15: the LLM and embedding T2s may run on the 8-GPU type, GPUBOX_AWS_LLM_INSTANCE), never the template's
    default ml.* (decision A). The session's region is its AllowedRegions and the Region of its in-region Bedrock
    ARNs."""
    account = admin.split(":")[4]  # the admin role's, read at run time: never written here
    llama = "meta.llama3-1-8b-instruct-v1:0"
    return [
        {"ParameterKey": "DeployPrincipals", "ParameterValue": admin},
        {"ParameterKey": "AllowedInstanceTypes", "ParameterValue": ",".join(testenv.TEST_TYPES)},
        {"ParameterKey": "TrainInstanceTypes", "ParameterValue": ",".join(testenv.TEST_TRAIN_TYPES)},
        {"ParameterKey": "AllowedRegions", "ParameterValue": region},
        # W11, C6: B8's test model stays allowed, so every T2 session's kept stack serves it (a1: its ARN suffices);
        # a LEGACY on-demand text model (AUTHORIZED and AVAILABLE on 2026-10-20) whose plan warns; and the us. Llama
        # system profile, by its own ARN in this account (a2, a3), with its three destination models
        {
            "ParameterKey": "BedrockModelArns",
            "ParameterValue": ",".join(
                [
                    f"arn:aws:bedrock:{region}::foundation-model/openai.gpt-oss-20b-1:0",
                    f"arn:aws:bedrock:{region}::foundation-model/ai21.jamba-1-5-mini-v1:0",
                    f"arn:aws:bedrock:{region}:{account}:inference-profile/us.{llama}",
                    *(
                        f"arn:aws:bedrock:{r}::foundation-model/{llama}"
                        for r in ("us-east-1", "us-east-2", "us-west-2")
                    ),
                ]
            ),
        },
    ]


def up_to_date(stored: str, body: str, kept: list[dict], wanted: list[dict]) -> bool:
    """Whether a kept stack needs no update: the same template (same_template) and every wanted parameter at its
    value (a stack made before the override has the template's default AllowedInstanceTypes)."""
    have = {p.get("ParameterKey"): p.get("ParameterValue") for p in kept}
    return same_template(stored, body) and all(have.get(p["ParameterKey"]) == p["ParameterValue"] for p in wanted)


def require_test_stack(described: dict) -> None:
    """Refuse (RuntimeError, naming it) to change a kept stack that doesn't carry gpubox:app=test-fixtures, the tag
    the harness creates its stack with (STACK_TAGS): in a shared account a stack of that name may be someone else's,
    and the human's rule there is to touch, modify or delete nothing we don't know (fix round 1, stack-t2-3). The
    check is the reaper's (reap.foreign_stack), which `--delete-stack` makes too."""
    from tests.reaper import reap as reaper

    if why := reaper.foreign_stack(described):
        raise RuntimeError(why)


BUCKET_FIX = (
    "fix: if the bucket is the harness's (its gpubox stack carries gpubox:app=test-fixtures, and CloudFormation "
    "copies a stack's tags onto the bucket it makes), give it that tag, or give the admin profile s3:GetBucketTagging "
    "when the read failed; otherwise use an account whose gpubox stack the harness made"
)


def bucket_stop(refused: str | None) -> str | None:
    """Why a session stops before its first test (pure, fix round 4, R3-2), given the reaper's _bucket_refusal of the
    harness's bucket, or None. A bucket the reaper refuses (untagged, or its tags couldn't be read) is one it never
    lists, so every T2 check of what `down` left in it (T2.standing) would pass without looking, and only the verify
    at the end of the run would say so. None (tagged, or not there yet: the stack step makes it) goes on."""
    if refused is None:
        return None
    return (
        f"stopping before any test: {refused}. The reaper would find nothing in the bucket, so every check of "
        f"what a test left there (T2.standing) would pass without looking; {BUCKET_FIX}"
    )


def kept_stack_needs_update(described: dict, stored: object, body: str, wanted: list[dict]) -> bool:
    """_ensure_stack's decision on a kept stack: refuse one the harness didn't make (require_test_stack) before
    anything else, so an up-to-date stranger is refused too (fix round 2, N-2); then whether its template or
    parameters differ from this checkout's (up_to_date)."""
    require_test_stack(described)
    return not (isinstance(stored, str) and up_to_date(stored, body, described.get("Parameters", []), wanted))


def _ensure_stack(s, sm, users) -> None:
    """Create the gpubox stack from this checkout's template, or use a kept one, which must be the harness's own
    (kept_stack_needs_update), updating it when its template or parameters differ (only when no other session is
    using it: claim_update)."""
    cfn, body = s.client("cloudformation"), TEMPLATE.read_text()
    try:
        status = cfn.describe_stacks(StackName=sm.STACK)["Stacks"][0]["StackStatus"]
    except cfn.exceptions.ClientError:
        status = None
    if status == "DELETE_IN_PROGRESS":
        cfn.get_waiter("stack_delete_complete").wait(StackName=sm.STACK, WaiterConfig=WAIT)
        status = None
    admin = sm.ADMIN_ROLE_ARN
    kw = {
        "StackName": sm.STACK,
        "TemplateBody": body,
        "Capabilities": ["CAPABILITY_NAMED_IAM"],
        "Parameters": wanted_parameters(admin, sm.REGION),
        "Tags": STACK_TAGS,
    }
    if status is None:
        cfn.create_stack(**kw)
        cfn.get_waiter("stack_create_complete").wait(StackName=sm.STACK, WaiterConfig=WAIT)
        return
    if status == "CREATE_IN_PROGRESS":  # another session's create: checked like any kept stack once it's done
        cfn.get_waiter("stack_create_complete").wait(StackName=sm.STACK, WaiterConfig=WAIT)
    if status.startswith("UPDATE_") and status.endswith("_IN_PROGRESS"):
        cfn.get_waiter("stack_update_complete").wait(StackName=sm.STACK, WaiterConfig=WAIT)
    stored = cfn.get_template(StackName=sm.STACK)["TemplateBody"]
    described = cfn.describe_stacks(StackName=sm.STACK)["Stacks"][0]
    if not kept_stack_needs_update(described, stored, body, kw["Parameters"]):  # never one it didn't make (N-2)
        return
    claim_update(users)
    try:
        cfn.update_stack(**kw)
    except cfn.exceptions.ClientError as e:
        if "No updates are to be performed" in e.response["Error"].get("Message", ""):
            return
        raise
    cfn.get_waiter("stack_update_complete").wait(StackName=sm.STACK, WaiterConfig=WAIT)


@pytest.fixture(scope="session")
def aws_stack():
    """All AWS tests run in the test account in `.env` (human 2026-10-11). The gpubox stack (bucket + both roles) and
    its weights/ and bundles/ caches are kept between test sessions (human 2026-10-11: "Just keep it and continuously run your
    test. clean up stack we can do after"). A session that finds no stack creates it from this checkout's template; one
    that finds a stack with another template updates it to this one, but only when no other session is using it. The
    last session out reaps every per-run test resource (gpubox:app=test-*, and the leases of the test deployments it
    finds; never test-fixtures, the weights/ cache, bundles/ or another deployment's lease) and verifies none is
    left, so nothing billable survives; it never deletes the stack. stack-users.lock is held shared while a session runs;
    stack-setup.lock serializes create, update and the last-one-out check. Once the stack is there, the session checks
    once that the bucket carries gpubox:app=test-fixtures, and stops before any test if it doesn't (bucket_stop)."""
    from gpubox.targets.sagemaker import aws
    from tests.reaper import reap as reaper
    from tests.spike import sm

    if sm.REGION not in aws.offered_in(
        "sagemaker"
    ):  # a mistyped region would make a full kept stack in the shared account
        raise RuntimeError(f"GPUBOX_AWS_REGION={sm.REGION} isn't a region AWS offers SageMaker in")
    locks = testenv.locks_dir()  # .integration/locks in the main checkout, shared by every worktree
    s = sm.session()
    setup, users = (
        Path(locks / "stack-setup.lock").open("w", encoding="utf-8"),  # noqa: SIM115  held open for the session: the flock lives as long as the fd
        Path(locks / "stack-users.lock").open("w", encoding="utf-8"),  # noqa: SIM115  held open for the session
    )
    fcntl.flock(setup, fcntl.LOCK_EX)
    try:
        _ensure_stack(s, sm, users)
        # after the stack step (on a fresh account it makes the bucket, with the stack's tags): R3-2
        if why := bucket_stop(reaper._bucket_refusal(s.client("s3"), reaper.harness_bucket(sm.ACCOUNT))):
            raise RuntimeError(why)
        fcntl.flock(users, fcntl.LOCK_SH)  # shared while this session runs (a downgrade after an update)
    except BaseException:
        users.close()  # frees an exclusive claim_update took, so no other session waits on a failed one
        raise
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


@pytest.hookimpl(optionalhook=True)  # an xdist hook: no error in a run without xdist
def pytest_testnodedown(node, error):
    """On the xdist controller, when a worker goes down: one that died (`error` set) leaves this run's crash marker
    (testenv.mark_crash) before xdist hands its unfinished tests to another worker, so none of them, nor any other
    real-AWS test of the run, starts after it (crash_check; fix round 4, R3-1). The aws conftest has the same hook."""
    if error:
        testenv.mark_crash(testenv.locks_dir(), node.workerinput["testrunuid"], node.gateway.id, error)


def pytest_unconfigure(config):
    if not hasattr(config, "workerinput"):  # the controller (or a run without xdist): its markers end with it
        testenv.clear_crashes()


def crash_check(request, locks: Path):
    """The check t2_lock and aws_lock make before a real-AWS test's stack and locks, and hold and spike_locks again
    after their waits: skip, naming the crash, once a worker of this xdist run has crashed (testenv.crash_refusal;
    fix round 4, R3-1). Outside xdist it never skips."""
    workerinput = getattr(request.config, "workerinput", None)

    def check() -> None:
        if why := testenv.crash_refusal(locks, workerinput):
            pytest.skip(why)

    return check


@contextlib.contextmanager
def spike_locks(
    locks: Path, module: str, gpu: bool, instances: int, cap: int | None = None, wait: dict | None = None, check=None
):
    """A spike's locks, in order: its module's lock (one process at a time per spike module: unique run ids), gpu.lock
    for a GPU spike (aws_gpu: one GPU endpoint at a time anywhere, T2 included), then its instance slots
    (testenv.instance_slots: the account's cap, shared with T2 and every worktree; fix round 2, N-1). `check`
    (crash_check) runs before the slots and after them: a crash while the spike waited stops it."""
    with contextlib.ExitStack() as stack:  # each wait has a deadline that names its lock (fix round 3, R2-5)
        fh = stack.enter_context(Path(locks / f"{module}.lock").open("a", encoding="utf-8"))
        testenv.wait_flock(fh, f"{module}.lock", "another session runs this spike module", wait)
        if gpu:
            g = stack.enter_context(Path(locks / testenv.GPU_LOCK).open("a", encoding="utf-8"))
            testenv.wait_flock(g, testenv.GPU_LOCK, "another GPU test or GPU spike runs", wait)
            testenv.HELD[locks / testenv.GPU_LOCK] = fcntl.LOCK_EX
            stack.callback(testenv.HELD.pop, locks / testenv.GPU_LOCK, None)  # before the file closes (LIFO)
        if check is not None:
            check()
        stack.enter_context(testenv.instance_slots(locks, instances, cap, wait))
        if check is not None:
            check()
        yield


@pytest.fixture(autouse=True)
def aws_lock(request):
    """Every AWS test gets the session stack, then its spike_locks for its whole run: its module's lock, gpu.lock when
    it's marked aws_gpu, and a slot for each instance it can hold at once (aws_instances(n), else 1). After a worker
    of this xdist run crashed, it skips instead, before any of them (crash_check; a spike run under -n 1 starts a
    replacement worker, which gets the dead one's tests)."""
    if "aws" not in request.keywords:
        yield
        return
    locks = testenv.locks_dir()
    crashed = crash_check(request, locks)
    crashed()
    request.getfixturevalue("aws_stack")
    marks = list(request.node.iter_markers())
    gpu = any(m.name == "aws_gpu" for m in marks)
    with spike_locks(locks, request.module.__name__, gpu, testenv.instance_count(marks), check=crashed):
        yield
