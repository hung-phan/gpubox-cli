"""T2: the real SageMaker test account (docs/verification.md). Gated by GPUBOX_T2=1, account pinned. `make test-aws` runs it
in parallel (pytest-xdist): an ordinary test runs beside others, an aws_exclusive one alone, aws_gpu ones one at a time
(docs/verification.md, The locks that serialize paid runs)."""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from botocore.exceptions import ClientError
from coverage.config import CoverageConfig

from tests.harness import testenv
from tests.integration.aws import t2 as harness
from tests.spike.conftest import aws_stack, crash_check, require_test_stack  # noqa: F401  aws_stack: the shared session stack (docs/verification.md, Verifying in the real cloud)

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

HERE = Path(__file__).resolve().parent
# The tests that hold an endpoint for 10 minutes or more (docs/verification.md, Cost): started first, each on its
# own worker, so they overlap, rather than one queued on a worker behind another.
LONG = (
    # test_t2_vllm_layout.py: two ml.p4d.24xlarge at once, one a fixture (aws_instances(4): each endpoint's ceiling
    # allows a surge instance; gpu.lock shared) for about 75-80 min (4 layouts each by recreate, each with its bench,
    # about 134 endpoint min in all; GPUBOX_AWS_LAYOUT_BUDGET_USD caps it)
    "test_the_layout_benchmark_measures_every_split_then_down_leaves_nothing",
    "test_stop_refuses_invoke_without_waking_then_start_serves",
    # test_t2_redeploy.py: two ml.c6i.xlarge (aws_instances(2): the fixed code's update in place) for about 40 min
    "test_a_failed_smoke_arms_scale_to_zero_then_a_redeploy_and_an_unchanged_deploy_serve",
    # test_cli_end_to_end_hero is aws_exclusive (its consent re-renders, 2026-10-16), so it runs last, alone
    "test_killed_deploys_resume_then_down_takes_a_creating_ic_with_its_endpoint",
    # test_t2_explicit_wake.py: one ml.c6i.xlarge for about 40 min, about $0.14 (the 15 min tail, the wake, a stop,
    # a second stop with a late wake undone)
    "test_a_traffic_wake_deployment_wakes_from_invoke_and_a_stopped_one_stays_down",
    # test_t2_idle_wake.py: one ml.c6i.xlarge for about 60-75 min (at most about 100), about $0.25-0.35 (keep-warm
    # Task 0: two wakes from zero under the idle alarm, 15 min each)
    "test_a_wake_from_zero_under_the_idle_alarm",
    # test_t2_keep_warm.py: one ml.c6i.xlarge each for about 70-85 min (at most 135), about $0.25-0.30 each (the 25 min
    # hold, a start's 20 min hold, a plain start; idle_after's 22 min past a call, then a wake from 0 copies)
    "test_a_hold_keeps_the_copy_past_the_idle_tail_and_a_plain_start_does_not_hold",
    "test_idle_after_keeps_the_copy_that_long_after_a_call_and_a_wake_from_zero_stands",
    "test_the_generic_skeleton_written_deploys_waits_for_its_load_and_serves_json_and_bytes",
    # test_t2_fill_node.py: one ml.p4d.24xlarge (aws_instances(2): the update's surge instance) for about 155 min (8
    # copies: deploy, idle off until the idle alarm, idle on and its release to 0 instances, the wake, stop, start, an
    # update in place, down)
    "test_k_copies_pack_one_instance_each_on_its_own_gpu_then_down_leaves_nothing",
    # test_t2_vllm.py: one GPUBOX_AWS_LLM_INSTANCE (default ml.p4d.24xlarge; two slots, the surge GPU of a rolled swap) for
    # about 85 min (Task 11's stream T2 in)
    "test_vllm_serves_every_llm_route_then_down_leaves_nothing",
    # test_t2_sglang.py: one ml.p4d.24xlarge (aws_instances(2): the plan's ceiling allows a surge instance) for about
    # 31 min (the video leg: Wan2.2 jobs over 8 GPUs), then about 23 (the image leg, only after the video leg passed)
    "test_sglang_video_jobs_on_every_gpu_then_down_leaves_nothing",
    "test_sglang_image_replicas_fill_the_node_then_down_leaves_nothing",
    # test_t2_sglang_speed.py: one ml.p4d.24xlarge (aws_instances(2): the update's surge instance) for about 45 min
    "test_sglang_speed_settings_deploy_and_answer_then_down_leaves_nothing",
    # test_t2_tei.py: two ml.c6i.xlarge (aws_instances(2): the reranker update holds the surge instance) for about 30
    # min (an embedder, then a reranker), one GPUBOX_AWS_LLM_INSTANCE about 30
    "test_tei_on_cpu_embeds_and_reranks_through_the_proxy_and_boto3",
    "test_tei_on_gpu_matches_the_reference_with_the_throughput_goal",
    # test_t2_vllm_tp.py: TP of a multi-GPU GPUBOX_AWS_LLM_INSTANCE for about 30-45 min (skipped on a one-GPU type)
    "test_vllm_tensor_parallel_serves_through_the_proxy_and_invoke_then_down_leaves_nothing",
    # test_t2_ray_tasks.py: two ml.c6i.xlarge (aws_instances(2): each retarget updates in place) for about 65-70 min
    # (four Ray task apps in turn, two waits for a surge instance's release)
    "test_ray_task_apps_serve_their_contracts_then_down_leaves_nothing",
    # test_t2_one_prefix.py: one ml.c6i.xlarge for about 20 min (deploy, stop, start, down)
    "test_a_start_on_the_kept_instance_serves_within_its_measured_start_time",
    # test_t2_dashboard.py: one ml.c6i.xlarge for about 20 min (deploy, the dashboard's reads and pages, down)
    "test_the_dashboard_shows_a_real_deployment",
    # test_t2_warm.py: one ml.c6i.xlarge for about 20-25 min (16 min past the idle tail)
    "test_warm_keeps_its_copy_past_the_idle_tail_then_idle_on_releases_it",
    # test_t2_auto.py: two ml.c6i.xlarge (aws_instances(2)) for about 50-55 min
    # (20-25 plus up to 30 min for the scale-in check)
    "test_auto_serves_a_second_copy_under_load_then_down_leaves_nothing",
    # test_t2_rolling.py: two ml.c6i.xlarge (aws_instances(2)) for about 75 min (three updates in place, two stopped
    # before acceptance, a rollback, an own image's failed start)
    "test_updates_keep_serving_roll_back_a_failed_smoke_and_keep_the_old_version_on_a_failed_start",
    # test_t2_ray_cuda.py: one ml.p4d.24xlarge for about 20-25 min (own code on Ray CUDA, in the gpu chain)
    "test_own_code_on_ray_cuda_sees_the_gpu_then_down_leaves_nothing",
    # test_t2_mig.py: one ml.p4d.24xlarge for about 30-40 min (two models on MIG partitions, in the gpu chain)
    "test_two_models_on_mig_partitions_answer_then_down_leaves_nothing",
    # test_t2_train_from_scratch.py: one ml.c5.xlarge job, then one ml.c6i.xlarge endpoint, 17 min (2026-11-14)
    "test_the_from_scratch_example_trains_serves_its_run_and_goes",
    # test_t2_train_from_run.py (about 45-60 min) is aws_exclusive (gpubox approve re-renders its hero plan), so it
    # runs last, alone
)


def run_order(item) -> tuple[int, int]:
    """Where a test goes in the run (pure, from its name and markers): the aws_gpu ones first (one xdist group, "gpu":
    they run in turn on one worker from the start, the run's longest chain, and no other worker idles on gpu.lock; fix
    round 2, N-6), longest first (LONG's order, then the plan-only ones: its worker asks xdist for more work only when
    the short ones are left; fix round 3, R2-3), then the other long tests, then the other shared ones, and the
    aws_exclusive ones last, so each waits for one drain at the end rather than stopping the run while long tests
    still have most of their time to go. No test is both aws_exclusive and aws_gpu (the order test refuses one)."""
    name = getattr(item, "originalname", item.name)
    if item.get_closest_marker("aws_exclusive") is not None:
        return 3, 0
    if item.get_closest_marker("aws_gpu") is not None:
        return 0, LONG.index(name) if name in LONG else len(LONG)
    return (1 if name in LONG else 2), 0


def pytest_configure(config):
    """Fix round 1, stack-t2-4: a real-AWS session (GPUBOX_T2=1) refuses to start when its xdist workers could hold
    more SageMaker instances at once than GPUBOX_AWS_MAX_INSTANCES (harness.worker_cap_error), before any test or AWS
    call. The offline tooling suite (no GPUBOX_T2) runs however many workers it likes."""
    if os.environ.get("GPUBOX_T2") != "1":
        return
    workers = harness.xdist_workers(dict(os.environ), config.getoption("numprocesses", None))
    err = harness.worker_cap_error(workers, harness.max_instances())
    if err:
        raise pytest.UsageError(err)


@pytest.hookimpl(optionalhook=True)  # an xdist hook: no error in a run without xdist
def pytest_testnodedown(node, error):
    """Fix round 4, R3-1, on the xdist controller: a worker that died (`error` set) leaves this run's crash marker
    (testenv.mark_crash) before xdist hands its unfinished tests, the crashed one too, to the workers left
    (--max-worker-restart 0 starts no replacement, but the re-sent tests would still run), so t2_lock skips every
    T2 test that starts after it. The spike conftest has the same hook."""
    if error:
        testenv.mark_crash(testenv.locks_dir(), node.workerinput["testrunuid"], node.gateway.id, error)


def outcome_line(nodeid: str, when: str, outcome: str, text: str, *, at: str) -> str:
    """One `outcomes.ndjson` line (pure): the node id, which phase it was, the outcome, and the tail of the error.

    The tail, not the head: pytest's long repr ends with the assertion or exception that actually stopped the test,
    while it starts with the fixture chain. Capped, because a T2 failure can carry a whole consent card."""
    return (
        json.dumps(
            {"at": at, "nodeid": nodeid, "when": when, "outcome": outcome, "error": text.strip()[-1200:]},
            ensure_ascii=False,
        )
        + "\n"
    )


CRASH_WHEN = "???"  # xdist's own `when` for the report it makes for a worker that died (dsession, _failed_worker)


def writes_line(*, from_worker: bool, when: str) -> bool:
    """Whether this process writes the line for a failed report (pure).

    Under xdist the controller re-fires every worker's report (`dsession.worker_testreport` sets `report.node` on it),
    so the 2026-11-19 GPU run wrote each failure twice, once from the worker and once from the controller. The worker
    writes its own; the controller writes only the report it makes itself, for a worker that died before it could,
    whose `when` is xdist's "???" -- the one failure most worth seeing while a long run goes."""
    return not from_worker or when == CRASH_WHEN


def pytest_runtest_logreport(report):
    """Append every FAILING phase to outcomes.ndjson as it happens, on the worker that ran it, so a run that takes
    hours can be read while it goes (testenv.outcomes_path). One short line, written with one os.write to an
    O_APPEND handle, so three workers interleave whole lines rather than halves.

    `report.failed`, not `not report.passed`: a skip is also not a passed report, and the first version of this hook
    logged every gated-off test (`set GPUBOX_T2=1`), which is most of this directory in an offline run. An error in
    setup or teardown is a failed report with `when` naming the phase, so this one guard covers both. `writes_line`
    then keeps one line per failure under xdist."""
    if not report.failed or not writes_line(from_worker=getattr(report, "node", None) is not None, when=report.when):
        return
    line = outcome_line(
        report.nodeid,
        report.when,
        report.outcome,
        str(getattr(report, "longrepr", "") or ""),
        at=time.strftime("%Y-%m-%dT%H:%M:%S"),
    )
    with contextlib.suppress(OSError):  # observability must never be what fails a paid run
        fd = os.open(testenv.outcomes_path(), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.write(fd, line.encode("utf-8"))
        finally:
            os.close(fd)


def pytest_unconfigure(config):
    if not hasattr(config, "workerinput"):  # the controller (or a run without xdist): its markers end with it
        testenv.clear_crashes()


@pytest.hookimpl(tryfirst=True)  # before xdist's own hook, which reads xdist_group into the node ids (loadgroup)
def pytest_collection_modifyitems(config, items):
    for item in items:
        if item.get_closest_marker("aws_gpu") is not None and Path(item.path).resolve().is_relative_to(HERE):
            item.add_marker(pytest.mark.xdist_group("gpu"))
    if os.environ.get("GPUBOX_T2") != "1":
        reason = "real AWS test: set GPUBOX_T2=1"
    else:
        # The account, admin profile (in your AWS config) and role, from .env.
        reason = harness.missing(testenv.T2_NEEDS)
    ours = [i for i in items if Path(i.path).resolve().is_relative_to(HERE)]
    # A stable sort of this directory's tests only, in place: every xdist worker collects the same order.
    slots = [n for n, i in enumerate(items) if Path(i.path).resolve().is_relative_to(HERE)]
    for n, item in zip(slots, sorted(ours, key=run_order), strict=True):
        items[n] = item
    if reason is None:
        return
    skip = pytest.mark.skip(reason=reason)
    for item in ours:
        if item.get_closest_marker("aws"):
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def coverage_context(request, monkeypatch):
    """In a run with coverage, every child this test starts (t2.env reads the environment at call time) records its
    lines under the test's node id, as --cov-context=test labels the test process (docs/verification.md, Where the
    detail lives): coverage's patch = ["subprocess"] hands each child the config serialized in COVERAGE_PROCESS_CONFIG, read
    once, so its [run] context is set here. Without coverage, nothing."""
    if serialized := os.environ.get("COVERAGE_PROCESS_CONFIG"):
        config = CoverageConfig.deserialize(serialized)
        config.context = request.node.nodeid
        monkeypatch.setenv("COVERAGE_PROCESS_CONFIG", config.serialize())


@pytest.fixture(autouse=True)
def t2_lock(request):
    """Every T2 test holds the session stack (aws_stack: stack-users.lock shared, so no worker's last-one-out sweep runs
    under it), then its T2 locks for its whole run: t2.lock shared, or exclusive for aws_exclusive, gpu.lock for
    aws_gpu (harness.locks_for), then one instance slot (testenv.instance_slots, the account's cap shared with the
    spikes and every worktree: fix round 2, N-1) (harness.hold). Once a worker of this xdist run has crashed, it
    skips the test instead, naming the crash, before the stack and any lock, and again after the waits (crash_check;
    fix round 4, R3-1)."""
    if request.node.get_closest_marker("aws") is None:  # `in request.keywords` would match this directory's name
        yield
        return
    locks = testenv.locks_dir()
    crashed = crash_check(request, locks)
    crashed()
    request.getfixturevalue("aws_stack")
    marks = list(request.node.iter_markers())
    with harness.hold(
        locks, harness.locks_for(m.name for m in marks), instances=testenv.instance_count(marks), check=crashed
    ):
        yield


@pytest.fixture
def t2(aws_stack, gpubox_home, tmp_path, monkeypatch) -> harness.T2:  # noqa: F811  pytest fixture request by parameter name (imported fixture)
    """`aws_stack` is session-scoped, so pytest sets it up before `gpubox_home` moves HOME: the stack's admin session
    runs your credential helper under the real HOME. The `gpubox` stack is kept between sessions: a session (each xdist
    worker is one) creates it, or updates it to this checkout's template, and the last one out reaps every per-run test
    resource but keeps the stack and caches."""
    return harness.setup(gpubox_home, tmp_path, monkeypatch.setenv, monkeypatch.delenv)


STACK = "gpubox"
UPDATE_WAIT = {"Delay": 10, "MaxAttempts": 90}


class StackNotRestored(RuntimeError):  # noqa: N818  the plan's name for it (P6 Task 10)
    """The kept stack still holds a test's extra parameters. Keep every role they name: deleting one would make
    every later stack update fail on an invalid principal (the reaper keeps and reports it too)."""


def _update(cfn, params: dict[str, str]) -> None:
    """An in-place update of the kept stack to exactly these parameter values, on its own template."""
    try:
        cfn.update_stack(
            StackName=STACK,
            UsePreviousTemplate=True,
            Capabilities=["CAPABILITY_NAMED_IAM"],
            Parameters=[{"ParameterKey": k, "ParameterValue": v} for k, v in params.items()],
        )
    except ClientError as e:
        if "No updates are to be performed" not in e.response["Error"].get("Message", ""):
            raise
        return
    # A failed update rolls back first: the waiter returns only at UPDATE_COMPLETE, or raises once the rollback is done.
    cfn.get_waiter("stack_update_complete").wait(StackName=STACK, WaiterConfig=UPDATE_WAIT)


def _settle(cfn) -> str:
    """The kept stack's status once nothing is in flight. A waiter that raised (a dropped connection, retries spent, a
    Ctrl-C) can leave an update or its rollback running, and an update can't start until it ends."""
    for _ in range(UPDATE_WAIT["MaxAttempts"]):
        status = cfn.describe_stacks(StackName=STACK)["Stacks"][0]["StackStatus"]
        if not status.endswith("_IN_PROGRESS"):
            return status
        time.sleep(UPDATE_WAIT["Delay"])
    raise TimeoutError(
        f"the gpubox stack is still {status} after {UPDATE_WAIT['MaxAttempts'] * UPDATE_WAIT['Delay']} s"
    )


@contextlib.contextmanager
def stack_parameters(admin, extra: dict[str, str]) -> Generator[Callable[[dict[str, str]], None], None, None]:
    """Re-deploy the kept gpubox stack with extra parameter values (P6's trust test put its role in the trust list),
    then restore the values it had. An in-place update of the trust policy: no deployed resource is replaced (11.3-1).
    Yields `change(other)`, which re-deploys with the base values plus `other` instead; the restore on exit is the
    base values whatever was applied last, once the stack has settled (`_settle`). A failed restore raises
    StackNotRestored, naming the keys the test changed.

    It changes the operator trust every T2 test uses, so it runs only inside an aws_exclusive test
    (harness.require_exclusive): t2.lock exclusive lives in the main checkout's .integration/locks, shared by every
    worktree, so no T2 test anywhere runs while the stack holds the test values. It takes stack-setup.lock for the
    whole change, as aws_stack does for its own create and update, so no session's setup or last-one-out sweep and no
    reaper sweep runs under it. It does not claim stack-users.lock: every session (each idle xdist worker of this run
    too) holds that shared for its whole life, so an exclusive claim would always be BUSY_STACK."""
    locks = testenv.locks_dir()
    harness.require_exclusive(locks)
    cfn = admin.client("cloudformation")
    with (locks / "stack-setup.lock").open("a", encoding="utf-8") as setup:
        fcntl.flock(setup, fcntl.LOCK_EX)  # released when the file closes
        stack = cfn.describe_stacks(StackName=STACK)["Stacks"][0]
        require_test_stack(stack)  # never change a stack the harness didn't make (fix round 2, N-2)
        base = {p["ParameterKey"]: p["ParameterValue"] for p in stack["Parameters"]}

        changed = set(extra)

        def change(other: dict[str, str]) -> None:
            changed.update(other)
            _update(cfn, {**base, **other})

        try:
            change(extra)  # inside the try: an update that times out mid-way still gets the restore
            yield change
        finally:
            try:
                _settle(cfn)
                _update(cfn, base)
            except Exception as e:
                raise StackNotRestored(
                    f"the gpubox stack may still hold test values of {sorted(changed)}: restore the values it had "
                    "before the test (update-stack --use-previous-template with those parameters), then reap the "
                    "gpubox-test-* role they named"
                ) from e
