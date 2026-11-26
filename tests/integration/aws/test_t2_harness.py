import fcntl
import json
import os
import queue
import re
import shlex
import stat
import subprocess
import sys
import threading
from pathlib import Path

import botocore.session
import pytest

from gpubox.config import TargetName
from gpubox.targets.cluster import spec
from tests.harness import testenv
from tests.integration.aws import t2 as harness
from tests.reaper import reap

REPO = Path(__file__).resolve().parents[3]
CONFIG = """[profile test-admin]
credential_process = sso-helper credentials print --account=1 --role=R --format=json
region = us-east-1
"""
# A credential helper's profile, a role chained from it, and the rest of what a config holds (a default profile, other
# sections), as a config can have them.
PROFILES = """# my profiles
[default]
region = us-west-2

[profile helper]
credential_process = sso-helper credentials print --role=R
region = us-east-1
output = json

[profile chained]
role_arn = arn:aws:iam::123456789012:role/Admin
source_profile = helper
s3 =
  max_concurrent_requests = 4

[services extra]
s3 =
  endpoint_url = http://localhost:4566
"""


def _profiles(copy: Path, credentials: Path) -> dict[str, dict]:
    """The profiles botocore itself reads from a rendered copy (its real parser; no call to AWS)."""
    bs = botocore.session.Session()
    bs.set_config_variable("config_file", str(copy))
    bs.set_config_variable("credentials_file", str(credentials))
    return bs.full_config["profiles"]


def test_a_credential_process_runs_under_the_real_home_and_every_other_profile_is_copied_as_it_is(tmp_path):
    """The CLI children run under a temp HOME. A profile's own credential_process is wrapped to run under the real HOME;
    a role profile, a profile with no credentials of its own and every other section stay as they are. Your file and the
    real home are only read."""
    yours, credentials, home = tmp_path / "your-config", tmp_path / "your-credentials", tmp_path / "real-home"
    yours.write_text(PROFILES, encoding="utf-8")
    home.mkdir()
    copy = harness.write_config(tmp_path / "copy", config=yours, real_home=home)
    text, profiles = copy.read_text(encoding="utf-8"), _profiles(copy, credentials)

    assert shlex.split(profiles["helper"]["credential_process"]) == [
        "/usr/bin/env",
        f"HOME={home}",
        *("sso-helper", "credentials", "print", "--role=R"),
    ]
    assert profiles["helper"]["region"] == "us-east-1" and profiles["helper"]["output"] == "json"
    assert profiles["chained"] == {
        "role_arn": "arn:aws:iam::123456789012:role/Admin",
        "source_profile": "helper",
        "s3": {"max_concurrent_requests": "4"},
    }
    assert profiles["default"] == {"region": "us-west-2"}
    assert "[services extra]" in text and "endpoint_url = http://localhost:4566" in text and "# my profiles" in text
    assert [ln for ln in text.splitlines() if ln.startswith("credential_process")] == [
        f"credential_process = /usr/bin/env HOME={home} sso-helper credentials print --role=R"
    ]
    assert stat.S_IMODE(copy.stat().st_mode) == 0o600 and yours.read_text(encoding="utf-8") == PROFILES
    assert list(home.iterdir()) == []
    assert harness.wrap(PROFILES, home) == text


HOLDER = """import json, sys
from pathlib import Path
from tests.integration.aws import t2
plan = [tuple(x) for x in json.loads(sys.argv[2])]
instances, cap = json.loads(sys.argv[3])
print("waiting", flush=True)
with t2.hold(Path(sys.argv[1]), plan, instances=instances, cap=cap, wait={"Delay": 0.05, "MaxAttempts": 2400}):
    print("held", flush=True)
    sys.stdin.readline()   # until the parent says so, or closes our stdin
print("released", flush=True)
"""
# A spike's locks, through the spikes' own aws_lock step (spike_locks), as a serial spike run holds them.
SPIKE_HOLDER = """import json, sys
from pathlib import Path
from tests.spike.conftest import spike_locks
gpu, instances, cap = json.loads(sys.argv[2])
print("waiting", flush=True)
with spike_locks(Path(sys.argv[1]), "tests.spike.test_x", gpu=gpu, instances=instances, cap=cap,
                 wait={"Delay": 0.05, "MaxAttempts": 2400}):
    print("held", flush=True)
    sys.stdin.readline()
print("released", flush=True)
"""


class Holder:
    """One test's locks, held by a real process through harness.hold, as an xdist worker holds them (or, with
    `spike`, through the spikes' spike_locks)."""

    def __init__(
        self, locks: Path, plan: list[tuple[str, int]], instances: int = 0, cap: int = 3, spike: bool | None = None
    ):
        argv = (
            [SPIKE_HOLDER, str(locks), json.dumps([spike, instances, cap])]
            if spike is not None
            else [HOLDER, str(locks), json.dumps(plan), json.dumps([instances, cap])]
        )
        self.proc = subprocess.Popen(
            [sys.executable, "-c", *argv],
            cwd=REPO,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        self.lines: queue.Queue[str] = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        assert self.next(60) == "waiting"

    def _read(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self.lines.put(line.strip())

    def next(self, timeout: float) -> str | None:
        try:
            return self.lines.get(timeout=timeout)
        except queue.Empty:
            return None

    def holds(self, timeout: float = 60) -> bool:
        return self.next(timeout) == "held"

    def waits(self, seconds: float = 1.5) -> bool:
        """Still waiting after `seconds`: a lock it shouldn't get yet would have printed `held` by then."""
        return self.next(seconds) is None

    def release(self) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write("\n")
        self.proc.stdin.flush()
        assert self.next(60) == "released"

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait(30)


@pytest.fixture
def holders(tmp_path):
    made: list[Holder] = []

    def start(*plan: tuple[str, int], instances: int = 0, cap: int = 3, spike: bool | None = None) -> Holder:
        h = Holder(tmp_path, list(plan), instances, cap, spike)
        made.append(h)
        return h

    yield start
    for h in made:
        h.close()


SHARED, EXCLUSIVE = (harness.T2_LOCK, harness.SHARED), (harness.T2_LOCK, harness.EXCLUSIVE)
GPU, GPU_SHARED = (harness.GPU_LOCK, harness.EXCLUSIVE), (harness.GPU_LOCK, harness.SHARED)


def test_shared_holders_run_together(holders):
    a = holders(SHARED)
    assert a.holds()
    b = holders(SHARED)
    assert b.holds()  # while a still holds it: two ordinary T2 tests run side by side


def test_an_exclusive_test_waits_for_the_shared_ones_to_finish(holders):
    a, b = holders(SHARED), holders(SHARED)
    assert a.holds() and b.holds()
    x = holders(EXCLUSIVE)
    assert x.waits()
    a.release()
    assert x.waits()  # b still runs
    b.release()
    assert x.holds()


def test_shared_tests_wait_for_an_exclusive_one(holders):
    x = holders(EXCLUSIVE)
    assert x.holds()
    a, b = holders(SHARED), holders(SHARED)
    assert a.waits() and b.waits()
    x.release()
    assert a.holds() and b.holds()


def _turnstile_taken(locks: Path) -> bool:
    fd = os.open(locks / harness.TURNSTILE, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return False
    except BlockingIOError:
        return True
    finally:
        os.close(fd)


def test_a_waiting_exclusive_test_goes_before_shared_tests_that_come_after_it(holders, tmp_path):
    """Writer preference: once an exclusive test waits, a shared test arriving later waits behind it, so a stream of
    shared tests (six workers' worth) can't keep it waiting until the run ends."""
    a = holders(SHARED)
    assert a.holds()
    x = holders(EXCLUSIVE)
    deadline = threading.Event()
    for _ in range(600):  # until x holds the turnstile, waiting on t2.lock behind a
        if _turnstile_taken(tmp_path):
            break
        deadline.wait(0.1)
    assert _turnstile_taken(tmp_path) and x.waits()
    late = holders(SHARED)
    assert late.waits()  # it would share with a, but x is ahead of it
    a.release()
    assert x.holds() and late.waits()
    x.release()
    assert late.holds()


def test_gpu_tests_run_one_at_a_time_beside_the_shared_ones(holders):
    g1 = holders(SHARED, GPU)
    assert g1.holds()
    g2, cpu = holders(SHARED, GPU), holders(SHARED)
    assert cpu.holds() and g2.waits()  # an ordinary test runs beside a GPU one; a second GPU test doesn't
    g1.release()
    assert g2.holds()


def test_the_instance_cap_holds_across_processes_and_a_crashed_holders_slot_frees(holders, tmp_path):
    """Fix round 2, N-1: the cap bounds the instances the account holds, not one run's workers. Each test holds one
    of GPUBOX_AWS_MAX_INSTANCES slot files (instance-slot-<i>.lock in the shared locks dir, flock) for each instance
    it can hold at once; past the cap the next one waits, whatever process (worker, run or worktree) it's in. A
    holder that dies frees its slot with its process (flock), and the waiter goes on."""
    a, b = holders(SHARED, instances=1, cap=2), holders(SHARED, instances=1, cap=2)
    assert a.holds() and b.holds()
    c = holders(SHARED, instances=1, cap=2)
    assert c.waits()
    a.proc.kill()  # a crashed worker: no release, no finally
    assert c.holds()
    assert sorted(p.name for p in tmp_path.glob("instance-slot-*.lock")) == [
        "instance-slot-0.lock",
        "instance-slot-1.lock",
    ]


def test_a_test_takes_a_slot_for_each_instance_and_waiters_go_in_turn(holders):
    """A test that holds two instances at once (a spike's MaxInstanceCount 2) takes two slots, all together or none:
    behind it, a one-slot test that arrives later waits its turn (the slot turnstile), so neither starves and none
    deadlocks on half a set."""
    a = holders(SHARED, instances=1, cap=2)
    assert a.holds()
    two = holders(SHARED, instances=2, cap=2)
    assert two.waits()
    late = holders(SHARED, instances=1, cap=2)
    assert late.waits()  # one slot is free, but the two-slot test is ahead of it
    a.release()
    assert two.holds() and late.waits()
    two.release()
    assert late.holds()


def test_a_gpu_test_waits_for_gpu_lock_before_it_takes_a_slot(holders):
    """gpu.lock comes before the slot: a second GPU test waiting on gpu.lock holds no slot, so a CPU test still gets
    the one left."""
    g1 = holders(SHARED, GPU, instances=1, cap=2)
    assert g1.holds()
    g2 = holders(SHARED, GPU, instances=1, cap=2)
    assert g2.waits()
    cpu = holders(SHARED, instances=1, cap=2)
    assert cpu.holds()  # g2 holds no slot while it waits
    more = holders(SHARED, instances=1, cap=2)
    assert more.waits()  # g1 and cpu hold both
    g1.release()
    assert g2.waits() and more.holds()  # g1's slot went to the first in turn; g2 got gpu.lock, then waits its slot
    cpu.release()
    assert g2.holds()


def test_spikes_and_t2_tests_share_the_cap_and_gpu_lock(holders):
    """The spikes' aws_lock takes the same slots (and gpu.lock for a GPU spike) as T2's t2_lock, so a spike run beside
    a T2 run, or in another worktree, counts against the same cap, and one GPU endpoint (one p4d) runs anywhere."""
    spike = holders(spike=False, instances=2, cap=3)  # test_i_multi_instance: MaxInstanceCount 2
    assert spike.holds()
    t2 = holders(SHARED, instances=1, cap=3)
    assert t2.holds()
    over = holders(SHARED, instances=1, cap=3)
    assert over.waits()
    spike.release()
    assert over.holds()
    gpu_spike = holders(spike=True, instances=1, cap=3)
    assert gpu_spike.holds()
    gpu_t2 = holders(SHARED, GPU, instances=1, cap=3)
    assert gpu_t2.waits()  # one slot is free, but gpu.lock is the spike's
    gpu_spike.release()
    assert gpu_t2.holds()


def test_a_slot_wait_has_a_deadline_and_a_test_past_the_cap_is_refused(holders, tmp_path):
    """The wait polls, as the stack waits do (a Delay and MaxAttempts, SLOT_WAIT), and ends in a TimeoutError naming
    the cap; a test that needs more instances than the cap can never run, so it's refused at once."""
    from tests.harness import testenv

    a = holders(SHARED, instances=1, cap=1)
    assert a.holds()
    quick = {"Delay": 0.05, "MaxAttempts": 3}
    with pytest.raises(TimeoutError, match="GPUBOX_AWS_MAX_INSTANCES"), testenv.instance_slots(tmp_path, 1, 1, quick):
        pass
    with pytest.raises(RuntimeError, match="GPUBOX_AWS_MAX_INSTANCES"), testenv.instance_slots(tmp_path, 3, 2):
        pass
    with testenv.instance_slots(tmp_path, 0, 1):  # a test that holds no instance takes no slot
        pass
    assert testenv.SLOT_WAIT["Delay"] * testenv.SLOT_WAIT["MaxAttempts"] >= 2 * 85 * 60  # twice the longest T2


def test_gpu_lock_and_a_spike_modules_lock_wait_with_a_deadline_that_names_them(holders, tmp_path):
    """Fix round 3, R2-5: a GPU spike that hangs in another worktree must not block T2's GPU group forever without a
    word. gpu.lock (T2's hold and the spikes' spike_locks) and a spike module's lock poll like the slot wait
    (SLOT_WAIT's Delay and MaxAttempts), then raise a TimeoutError that names the lock."""
    from tests.spike.conftest import spike_locks

    quick = {"Delay": 0.05, "MaxAttempts": 3}
    g = holders(spike=True, instances=0)  # a GPU spike holding gpu.lock (and its module's lock)
    assert g.holds()
    with pytest.raises(TimeoutError, match=r"gpu\.lock"), harness.hold(tmp_path, [SHARED, GPU], wait=quick):
        pass
    module = spike_locks(tmp_path, "tests.spike.test_x", gpu=False, instances=0, wait=quick)
    with pytest.raises(TimeoutError, match=r"tests\.spike\.test_x\.lock"), module:
        pass
    g.release()
    with harness.hold(tmp_path, [SHARED, GPU], wait=quick):  # free again: taken at once
        pass


def test_t2_lock_and_its_turnstile_wait_with_a_deadline_that_names_them(holders, tmp_path):
    """Fix round 4, R3-6: a T2 session that hangs in another worktree while it holds t2.lock must not block this run
    forever without a word. t2.lock (shared or exclusive) and its turnstile poll like the slot wait (SLOT_WAIT's Delay
    and MaxAttempts), then raise a TimeoutError naming the lock and who holds it."""
    quick = {"Delay": 0.05, "MaxAttempts": 3}
    x = holders(EXCLUSIVE)
    assert x.holds()
    with (
        pytest.raises(TimeoutError, match=r"t2\.lock is still held .*aws_exclusive"),
        harness.hold(tmp_path, [SHARED], wait=quick),
    ):
        pass
    x.release()
    a = holders(SHARED)
    assert a.holds()
    with (
        pytest.raises(TimeoutError, match=r"t2\.lock is still held .*T2 tests"),
        harness.hold(tmp_path, [EXCLUSIVE], wait=quick),
    ):
        pass
    w = holders(EXCLUSIVE)  # waits on t2.lock behind a, holding the turnstile
    for _ in range(600):
        if _turnstile_taken(tmp_path):
            break
        threading.Event().wait(0.1)
    assert _turnstile_taken(tmp_path) and w.waits()
    with (
        pytest.raises(TimeoutError, match=r"t2-turnstile\.lock is still held"),
        harness.hold(tmp_path, [SHARED], wait=quick),
    ):
        pass
    a.release()
    assert w.holds()
    w.release()
    with harness.hold(tmp_path, [SHARED], wait=quick):  # free again: taken at once
        pass


def test_a_tests_slots_come_from_its_markers():
    """One slot for each instance a test can hold at once: aws_instances(n), else 1."""
    from tests.harness import testenv

    assert testenv.instance_count([]) == 1
    assert testenv.instance_count([pytest.mark.aws.mark, pytest.mark.aws_instances(2).mark]) == 2
    assert testenv.instance_count([pytest.mark.aws_instances(0).mark]) == 0


def test_a_shared_stack_change_runs_only_while_this_process_holds_t2_lock_exclusive(holders, tmp_path):
    """stack_parameters changes what every T2 test shares (the kept stack's trust lists), so it runs only inside an
    aws_exclusive test: this process holds t2.lock exclusive (through `hold`), which no other T2 test in any worktree
    can share. Holding nothing, holding it shared, another lock folder's t2.lock, or another process's exclusive hold
    is refused; and after the hold ends, so is the next call."""
    other = tmp_path / "elsewhere"
    other.mkdir()
    for locks, plan in ((tmp_path, []), (tmp_path, [SHARED]), (other, [EXCLUSIVE])):
        with harness.hold(tmp_path, plan), pytest.raises(RuntimeError, match="aws_exclusive"):
            harness.require_exclusive(locks)
    with harness.hold(tmp_path, [EXCLUSIVE]):
        harness.require_exclusive(tmp_path)
        assert {tmp_path / harness.T2_LOCK: harness.EXCLUSIVE} == testenv.HELD
    assert not testenv.HELD
    with pytest.raises(RuntimeError, match="aws_exclusive"):
        harness.require_exclusive(tmp_path)
    x = holders(EXCLUSIVE)
    assert x.holds()
    with pytest.raises(RuntimeError, match="aws_exclusive"):
        harness.require_exclusive(tmp_path)  # another process's exclusive hold isn't this test's
    x.release()


def test_the_fixture_takes_its_locks_from_the_markers():
    assert harness.locks_for(["aws"]) == [SHARED]
    assert harness.locks_for(["aws", "integration", "aws_exclusive"]) == [EXCLUSIVE]
    assert harness.locks_for(["aws", "aws_gpu"]) == [SHARED, GPU]
    assert harness.locks_for(["aws", "aws_gpu", "aws_exclusive"]) == [EXCLUSIVE, GPU]  # t2.lock first, always
    assert harness.locks_for(["aws", "aws_gpu", "aws_gpu_shared"]) == [SHARED, GPU_SHARED]
    assert harness.locks_for(["aws", "aws_gpu_shared"]) == [SHARED]  # only with aws_gpu


PLUGIN = """import json
from tests.integration.aws import t2


def pytest_collection_finish(session):
    for item in session.items:
        locks = t2.locks_for(m.name for m in item.iter_markers())
        groups = [m.args[0] for m in item.iter_markers("xdist_group")]
        print("LOCKS " + json.dumps([item.nodeid, item.originalname, locks, groups]))
"""
EXCLUSIVE_TESTS = {
    "test_t2_cli_text.py::test_plan_prints_the_hero_plan_as_text",
    "test_t2_deploy.py::test_deploy_serves_then_down_leaves_nothing",
    "test_t2_deploy.py::test_apply_refuses_a_changed_plan",
    "test_t2_e2e_cli.py::test_cli_end_to_end_hero",
    "test_t2_p6_warm_window.py::test_the_window_ends_a_deployment_under_traffic",
    "test_t2_own_image.py::test_an_own_image_is_pinned_deployed_and_never_deleted_by_down",
    "test_t2_plan.py::test_plan_is_read_only_and_prices_the_hero",
    "test_t2_plan.py::test_zero_quota_type_stops_with_the_quota_code",
    "test_t2_preflight_paths.py::test_plan_counts_another_deployments_endpoint_and_warns_when_its_config_is_gone",
    "test_t2_train_from_run.py::test_a_lora_run_deploys_from_run_past_its_failed_gate_and_replays_its_golden",
}


def test_the_collected_suite_runs_long_tests_first_exclusive_ones_last_each_with_its_locks(tmp_path):
    """What the fixture gets for every real T2 test, from a real collection (collect-only: nothing runs): the
    aws_exclusive tests (EXCLUSIVE_TESTS) take t2.lock exclusive and come last; every other test takes it shared (an aws_gpu one, and
    there is none yet, gpu.lock after it); the long tests come first (conftest.LONG names only real tests).

    Fix round 2, N-6: the aws_gpu tests come before them, all in the xdist group "gpu", so `--dist loadgroup` runs
    them in turn on one worker from the start, and no other worker idles on gpu.lock; the Makefile keeps this order
    (--no-loadscope-reorder: xdist would otherwise sort its work units by size)."""
    from tests.integration.aws.conftest import LONG

    (tmp_path / "locks_probe.py").write_text(PLUGIN, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GPUBOX_T2", "GPUBOX_SPIKE", "COV", "PYTEST_"))}
    env["PYTHONPATH"] = os.pathsep.join([str(tmp_path), str(REPO)])
    collect = (
        "--collect-only",
        "-q",
        "-p",
        "no:cacheprovider",
        "-p",
        "locks_probe",
        "-m",
        "aws",
        "tests/integration/aws",
    )
    r = subprocess.run(
        [sys.executable, "-m", "pytest", *collect],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    got = [json.loads(line[len("LOCKS ") :]) for line in r.stdout.splitlines() if line.startswith("LOCKS ")]
    order = [nodeid.split("/")[-1] for nodeid, *_ in got]
    locks = {nodeid.split("/")[-1]: [tuple(x) for x in plan] for nodeid, _, plan, _ in got}
    assert {n for n, plan in locks.items() if plan == [EXCLUSIVE]} == EXCLUSIVE_TESTS
    # Fix round 3, R2-6 (refused, not ordered): no test is both aws_exclusive and aws_gpu. The gpu group would put it
    # at the start, where its exclusive t2.lock would stop the run behind it; a test that needs both is a design change.
    assert all(plan in ([SHARED], [EXCLUSIVE], [SHARED, GPU], [SHARED, GPU_SHARED]) for plan in locks.values()), locks
    assert set(order[-len(EXCLUSIVE_TESTS) :]) == EXCLUSIVE_TESTS
    gpu = [name for nodeid, name, _, _ in got if {GPU, GPU_SHARED} & set(locks[nodeid.split("/")[-1]])]
    assert len(gpu) >= 4 and [name for _, name, _, _ in got[: len(gpu)]] == gpu, order
    # R2-3: the GPU group longest first (the layout benchmark first, about 80 min on two p4d, as it sets the layout
    # rule; fill the node about 140, vLLM about 85, TEI GPU about 30, vLLM tensor parallel 30-45, as LONG lists them),
    # the plan-only ones after, so its worker asks xdist for more work only when the short ones are left
    long_gpu = [n for n in LONG if n in gpu]
    assert long_gpu == [
        "test_the_layout_benchmark_measures_every_split_then_down_leaves_nothing",
        "test_k_copies_pack_one_instance_each_on_its_own_gpu_then_down_leaves_nothing",
        "test_vllm_serves_every_llm_route_then_down_leaves_nothing",
        "test_sglang_video_jobs_on_every_gpu_then_down_leaves_nothing",
        "test_sglang_image_replicas_fill_the_node_then_down_leaves_nothing",
        "test_sglang_speed_settings_deploy_and_answer_then_down_leaves_nothing",
        "test_tei_on_gpu_matches_the_reference_with_the_throughput_goal",
        "test_vllm_tensor_parallel_serves_through_the_proxy_and_invoke_then_down_leaves_nothing",
        "test_own_code_on_ray_cuda_sees_the_gpu_then_down_leaves_nothing",
        "test_two_models_on_mig_partitions_answer_then_down_leaves_nothing",
    ], long_gpu
    assert gpu[: len(long_gpu)] == long_gpu, gpu
    assert all(("gpu" in groups) is (name in gpu) for _, name, _, groups in got), got
    rest = got[len(gpu) :]
    others = sorted(set(LONG) - set(gpu))
    assert sorted(name for _, name, _, _ in rest[: len(others)]) == others
    assert "--no-loadscope-reorder" in (REPO / "Makefile").read_text(encoding="utf-8")


def test_a_crashed_worker_ends_the_aws_run_so_the_verify_sweep_runs():
    """Fix round 3, R2-2: a worker that dies frees its instance slot (flock) but leaves its endpoint up, and a
    replacement worker would take the slot: past the cap until the session's last one out. So the aws target runs
    xdist with --max-worker-restart 0 (no replacement starts) and the verify sweep follows whatever pytest did. That
    alone doesn't stop the run (fix round 4, R3-1): xdist 3.8 hands the dead worker's unfinished tests, the crashed one
    too, to the workers left before it shuts down, so the crash marker stops them (the probe below). The spikes have no
    make target."""
    text = (REPO / "Makefile").read_text(encoding="utf-8")
    aws = next(line for line in text.splitlines() if line.startswith("AWS :="))
    assert "-n $(GPUBOX_AWS_WORKERS)" in aws and "--max-worker-restart 0" in aws, aws
    assert not any("tests/spike" in line and " -n " in line for line in text.splitlines() if " -m aws" in line)


def test_a_failed_t2_can_be_rerun_into_the_aws_data_and_the_gate_still_runs():
    text = (REPO / "Makefile").read_text(encoding="utf-8")
    head = re.search(r"^coverage-rerun:.*$", text, re.MULTILINE)  # by name: the target takes a prerequisite
    assert head, "coverage-rerun"
    rerun = text[head.end() :].split("\n\n", 1)[0]
    assert "$(call verified," in rerun and "COVERAGE_FILE=$(COV_AWS)" in rerun and "--cov-append" in rerun
    assert "-m aws $(T)" in rerun and 'test -n "$(T)"' in rerun  # never the whole suite by accident
    # By name: `coverage` takes the directory TMPDIR points at as an order-only prerequisite (2026-11-19).
    whole = text.split("\ncoverage: coverage-offline", 1)[1].split("\n\n", 1)[0]
    assert "$(MAKE) coverage-finish" in whole and "$(MAKE) covgate" in text.split("\ncoverage-finish:\n", 1)[1]


# A real xdist run with a worker that dies (fix round 4, R3-1, the reviewer's probe as a test). The first test of the
# gpu group kills its worker the first time it runs; xdist then hands the group, that test included, to another
# worker. The two aws tests behind it stand for the GPU deploys: after the crash they must skip, never reach the
# session stack (aws_stack here fails the test instead: nothing in this run can reach AWS).
CRASH_PROBE = """import os
import time

import pytest


@pytest.fixture
def aws_stack():
    pytest.fail("aws_stack reached after a worker crash: the crash check didn't stop this test")


@pytest.mark.xdist_group("gpu")
def test_a_crash():
    try:
        fd = os.open(os.environ["CRASH_FLAG"], os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return  # xdist runs it again on another worker: it passes there
    os.write(fd, os.environ["PYTEST_XDIST_WORKER"].encode())
    os.close(fd)
    os._exit(1)


@pytest.mark.aws
@pytest.mark.xdist_group("gpu")
def test_b_would_deploy():
    pass


@pytest.mark.aws
@pytest.mark.xdist_group("gpu")
def test_c_would_deploy():
    pass


@pytest.mark.parametrize("n", range(5))
def test_short(n):
    time.sleep(float(os.environ["SHORT_S"]))
"""
# The controller's view of every report, one JSON line each: [nodeid, phase, outcome, skip reason].
OUTCOMES = """import json
import os


def pytest_runtest_logreport(report):
    if os.environ.get("PYTEST_XDIST_WORKER"):
        return  # each worker's reports reach the controller too: it writes them all, once
    why = report.longrepr[2] if report.skipped and isinstance(report.longrepr, tuple) else ""
    with open(os.environ["OUTCOMES"], "a", encoding="utf-8") as fh:
        fh.write(json.dumps([report.nodeid, report.when, report.outcome, why]) + "\\n")
"""


def _aws_xdist_flags() -> list[str]:
    """The aws target's xdist flags, as the Makefile has them, at the default GPUBOX_AWS_WORKERS (3)."""
    text = (REPO / "Makefile").read_text(encoding="utf-8")
    aws = next(line for line in text.splitlines() if line.startswith("AWS :="))
    return shlex.split(aws.split(" pytest ", 1)[1].split(" -m aws", 1)[0].replace("$(GPUBOX_AWS_WORKERS)", "3"))


@pytest.mark.parametrize(
    ("plugin", "flags", "short"),
    [
        ("tests.integration.aws.conftest", None, "5"),  # make test-aws's flags: 3 workers, no replacement
        # a serial spike run under xdist: a replacement worker starts (xdist 3.8's loadgroup stalls on one, so --dist
        # load, the default: it re-sends what the dead worker had left, the crashed test aside)
        ("tests.spike.conftest", ["-n", "1"], "0.2"),
    ],
)
def test_after_a_worker_crash_no_later_aws_test_of_that_run_starts(tmp_path, plugin, flags, short):
    """Fix round 4, R3-1: xdist 3.8 puts a dead worker's unfinished tests back on the queue (the crashed one first)
    and gives them to the workers left (or, for a spike run, to the replacement it starts), so a crash mid-way through
    the GPU group would deploy a second GPU endpoint beside the dead worker's. The conftests' controller-side
    pytest_testnodedown writes a crash marker for the run (testenv.mark_crash, keyed by xdist's testrunuid) before
    xdist reschedules, and t2_lock and the spikes' aws_lock skip every aws test that starts after it, naming the crash,
    before the session stack or any lock. A real xdist run, real os._exit, real files: the re-sent aws tests are
    skipped with the reason, none errors on aws_stack, and the controller removes its marker when it ends."""
    probe, local, flag, outcomes = tmp_path / "probe", tmp_path / "local", tmp_path / "crashed-on", tmp_path / "out"
    probe.mkdir()
    (probe / "test_probe.py").write_text(CRASH_PROBE, encoding="utf-8")
    (probe / "probe_outcomes.py").write_text(OUTCOMES, encoding="utf-8")
    (probe / "pytest.ini").write_text("[pytest]\nmarkers =\n    aws: stands for a real AWS test\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GPUBOX_", "PYTEST_", "COV", "AWS_"))}
    nothing = str(tmp_path / "no-aws-here")
    env.update(
        {
            "PYTHONPATH": os.pathsep.join([str(probe), str(REPO)]),
            "GPUBOX_TEST_LOCAL": str(local),
            "CRASH_FLAG": str(flag),
            "SHORT_S": short,
            "OUTCOMES": str(outcomes),
            "AWS_CONFIG_FILE": nothing,
            "AWS_SHARED_CREDENTIALS_FILE": nothing,
            "AWS_EC2_METADATA_DISABLED": "true",
        }
    )
    args = ["-p", "no:cacheprovider", "-p", plugin, "-p", "probe_outcomes", *(flags or _aws_xdist_flags()), "-rs"]
    r = subprocess.run(
        [sys.executable, "-m", "pytest", *args, "test_probe.py"],
        cwd=probe,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    out = r.stdout[-4000:] + r.stderr[-2000:]
    assert r.returncode != 0 and flag.is_file(), out  # a worker died in the gpu group
    crashed_on = flag.read_text(encoding="utf-8")
    reports: dict[str, list] = {}
    for line in outcomes.read_text(encoding="utf-8").splitlines():
        nodeid, phase, outcome, why = json.loads(line)
        name = nodeid.split("::", 1)[1].split("[")[0].split("@")[0]  # loadgroup adds @gpu
        reports.setdefault(name, []).append((phase, outcome, why))
    for name in ("test_b_would_deploy", "test_c_would_deploy"):
        got = [(phase, outcome) for phase, outcome, _ in reports.get(name, [])]
        assert ("setup", "skipped") in got and ("call", "passed") not in got, (name, got, out)  # re-sent, then stopped
        assert not [o for o in got if o[1] == "failed"], (name, got, out)  # never reached aws_stack
        why = next(w for phase, outcome, w in reports[name] if outcome == "skipped")
        assert f"an xdist worker crashed in this run ({crashed_on}: " in why, (name, why)
    assert ("???", "failed") in [(p, o) for p, o, _ in reports["test_a_crash"]], out  # xdist's report of the crash
    assert [o for p, o, _ in reports["test_short"] if p == "call"] == ["passed"] * 5, out  # not aws tests: they ran
    assert list(local.glob("locks/xdist-crashed-*")) == [], out  # the controller's marker went with it


def test_wrap_runs_the_credential_helper_under_the_real_home():
    out = harness.wrap(CONFIG, Path("/home/someone"))
    assert "credential_process = /usr/bin/env HOME=/home/someone sso-helper credentials print" in out
    assert out.count("/usr/bin/env") == 1 and "region = us-east-1" in out


def test_write_config_copies_your_config_with_the_wrap_and_only_reads_yours(tmp_path):
    """The harness's private copy (mode 600) of your AWS config: tests may change or delete it, never your file. A
    config that doesn't exist (the profile is in the credentials file) copies as empty."""
    yours = tmp_path / "your-config"
    yours.write_text(CONFIG, encoding="utf-8")
    copy = harness.write_config(tmp_path / "copy", config=yours, real_home=Path("/home/someone"))
    assert copy.read_text(encoding="utf-8") == harness.wrap(CONFIG, Path("/home/someone"))
    assert stat.S_IMODE(copy.stat().st_mode) == 0o600 and yours.read_text(encoding="utf-8") == CONFIG
    empty = harness.write_config(tmp_path / "empty", config=tmp_path / "absent", real_home=Path("/home/someone"))
    assert empty.read_text(encoding="utf-8") == ""


def test_reaper_matches_gpubox_deployment_names():
    dep = "gliner2-base-v1-3fa9c2"
    assert reap.matches_run(f"gpubox-{dep}", dep) and reap.matches_run(f"gpubox-{dep}-0a1b2c3d", dep)
    assert reap.matches_run(f"/aws/sagemaker/InferenceComponents/gpubox-{dep}", dep)
    assert not reap.matches_run("gpubox-gliner2-base-v1-ffffff", dep)


def test_the_reaper_classifies_an_application_inference_profile():
    arn = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123def456"
    assert reap._classify(arn) == ("inference-profile", arn)
    assert reap._classify("arn:aws:bedrock:us-east-1::foundation-model/vendor.model-a-v1:0")[0] is None
    mapping = {
        "ResourceARN": arn,
        "Tags": [{"Key": "gpubox:app", "Value": "test-run1"}, {"Key": "gpubox:deployment", "Value": "run1"}],
    }
    (item,) = reap.tagged([mapping], "run1", include_fixtures=False)
    assert (item["kind"], item["arn"], item["deployment"]) == ("inference-profile", arn, "run1")
    assert reap.tagged([{**mapping, "Tags": [{"Key": "gpubox:app", "Value": "chat"}]}], None, False) == []
    assert reap.ORDER[:2] == ["hyperpod-cluster", "inference-profile"]  # the HyperPod cluster first (M4c)


def test_frame_kinds_are_classified_and_ordered():
    hp = "arn:aws:sagemaker:us-east-1:123456789012:cluster/abcdefghijkl"
    assert reap._classify(hp) == ("hyperpod-cluster", hp)
    stack = "arn:aws:cloudformation:us-east-1:123456789012:stack/gpubox-test-r1-0a1b2c/0000"
    assert reap._classify(stack) == ("stack", "gpubox-test-r1-0a1b2c")
    order = [reap.ORDER.index(k) for k in ("hyperpod-cluster", "stack", "log-group", "ecr-repository", "iam-role")]
    assert order[0] < order[1]  # HyperPod's DeleteCluster before the frame (AWS: HyperPod first, then EKS)
    assert order[1] < min(order[2:])  # the frame before its leftovers' sweeps
    assert order[-1] == max(order)  # roles last, as today


def test_a_frame_item_needs_its_exact_name_and_its_tag_together():
    """The safety rule for the shared account: a HyperPod cluster or a stack is a test run's gpubox-made cluster only
    when its name is exactly gpubox-<deployment> for its gpubox:app=test-<run> and gpubox:deployment=test-<run>-<hex6>
    tags. Another cluster, tagged test-* or not, is dropped; a gpubox-test-* stack that isn't one stays a plain stack
    (no pre-step)."""
    arn = "arn:aws:sagemaker:us-east-1:123456789012:cluster/"
    dep = "test-r1-0a1b2c"
    items = [
        {"kind": "hyperpod-cluster", "name": f"{arn}aaaa", "arn": f"{arn}aaaa", "app": "test-r1", "deployment": dep},
        {"kind": "hyperpod-cluster", "name": f"{arn}bbbb", "arn": f"{arn}bbbb", "app": "test-r1", "deployment": dep},
        {"kind": "hyperpod-cluster", "name": f"{arn}cccc", "arn": f"{arn}cccc", "app": "test-r1", "deployment": dep},
        {"kind": "hyperpod-cluster", "name": f"{arn}dddd", "arn": f"{arn}dddd", "app": "test-r1", "deployment": dep},
        {"kind": "stack", "name": f"gpubox-{dep}", "arn": "s1", "app": "test-r1", "deployment": dep},
        {"kind": "stack", "name": "gpubox-test-r2-0a1b2c", "arn": "s2", "app": "test-r1", "deployment": dep},
        {"kind": "stack", "name": "gpubox-test-perf-l-0a0a0a", "arn": "s3", "app": "test-perf-l-0a0a0a"},
    ]
    names = {
        f"{arn}aaaa": f"gpubox-{dep}",
        f"{arn}bbbb": "team-prod",
        f"{arn}cccc": "gpubox-test-r2-0a1b2c",
        f"{arn}dddd": None,
    }
    out = reap.frame_items(items, names)
    assert [(i["kind"], i["arn"], i.get("frame", False)) for i in out] == [
        ("hyperpod-cluster", f"{arn}aaaa", True),
        ("stack", "s1", True),
        ("stack", "s2", False),
        ("stack", "s3", False),
    ]
    tags = {"gpubox:app": "test-r1", "gpubox:deployment": dep}
    assert reap.frame_owned(f"gpubox-{dep}", tags) and reap.frame_owned(f"sagemaker-gpubox-{dep}", tags)
    assert not reap.frame_owned(f"gpubox-{dep}", {"gpubox:app": "test-r1"})  # the deployment tag too
    assert not reap.frame_owned(f"gpubox-{dep}", {**tags, "gpubox:app": "test-r10"})
    assert not reap.frame_owned("gpubox-prod-0a1b2c", {"gpubox:app": "prod", "gpubox:deployment": "prod-0a1b2c"})
    assert not reap.frame_owned("gpubox-test--0a1b2c", {"gpubox:app": "test-", "gpubox:deployment": "test--0a1b2c"})
    assert not reap.frame_owned(f"gpubox-{dep}x", tags)


def test_the_frame_stack_and_the_hyperpod_cluster_get_long_deadlines():
    assert reap.deadline_of({"kind": "hyperpod-cluster", "name": "x"}) == 1800
    assert reap.deadline_of({"kind": "stack", "name": "gpubox-test-r1-0a1b2c", "frame": True}) == 2700
    assert reap.deadline_of({"kind": "stack", "name": "gpubox-test-bench-r1"}) == reap.DEADLINE_S


def test_role_and_log_group_sweeps_take_only_test_names():
    g = "/aws/sagemaker/Clusters/"
    one_run = [
        f"{g}gpubox-test-r1-0a1b2c/abcdefghijkl",
        f"{g}team-prod/abcdefghijkl",
        f"{g}gpubox-test-r2-0a1b2c/zzzzzzzzzzzz",
    ]
    assert reap.hyperpod_log_groups(one_run, "r1") == ([f"{g}gpubox-test-r1-0a1b2c/abcdefghijkl"], [])
    assert reap.hyperpod_log_groups(
        [f"{g}team-prod/a", f"{g}gpubox-test-r10-0a1b2c/b", f"{g}gpubox-test-r1-0a1b2cd/c"], "r1"
    ) == ([], [])
    assert reap.hyperpod_log_groups([f"{g}team-prod/a"], None) == ([], [])
    assert all(p.startswith("gpubox-") for p in reap.ROLE_PREFIXES) and "gpubox-eks-" in reap.ROLE_PREFIXES


def test_the_session_sweep_takes_a_hyperpod_log_group_only_with_a_frame_it_proved():
    """--all-test and --verify (Task 6 review, Important 1): a gpubox-test-* group is taken only when its <id> is a
    cluster frame_items kept, or its <name> a stack marked frame; any other is unproven (stuck, never deleted)."""
    g = "/aws/sagemaker/Clusters/"
    by_id, by_stack = f"{g}gpubox-test-r1-0a1b2c/abcdefghijkl", f"{g}gpubox-test-r2-0a1b2c/zzzzzzzzzzzz"
    orphan, theirs = f"{g}gpubox-test-x-0a1b2c/qqqqqqqqqqqq", f"{g}team-prod/abcdefghijkl"
    take, unproven = reap.hyperpod_log_groups(
        [by_id, by_stack, orphan, theirs], None, proven={"abcdefghijkl", "gpubox-test-r2-0a1b2c"}
    )
    assert (take, unproven) == ([by_id, by_stack], [orphan])
    assert reap.hyperpod_log_groups([by_id, by_stack], None) == ([], [by_id, by_stack])  # no frame found: none proven
    arn = "arn:aws:sagemaker:us-east-1:123456789012:cluster/abcdefghijkl"
    kept = [
        {"kind": "hyperpod-cluster", "arn": arn, "name": arn, "frame": True},
        {"kind": "stack", "name": "gpubox-test-r2-0a1b2c", "arn": "s", "frame": True},
        {"kind": "stack", "name": "gpubox-test-perf-l-0a0a0a", "arn": "p"},
    ]
    assert reap.frame_proof(kept) == {"abcdefghijkl", "gpubox-test-r2-0a1b2c"}


def test_the_cloudwatch_log_groups_go_by_the_same_rules():
    """The CloudWatch add-on's /aws/containerinsights/<cluster>/<kind> groups (Fluent Bit may make one again after the
    stack took its own): one run's by its exact frame name, the session sweep's only with a frame that proves it."""
    g = reap.CW_LOGS
    mine, other = f"{g}gpubox-test-r1-0a1b2c/application", f"{g}gpubox-test-r10-0a1b2c/application"
    hp = f"{reap.HYPERPOD_LOGS}gpubox-test-r1-0a1b2c/abcdefghijkl"
    assert reap.hyperpod_log_groups([mine, other, f"{g}team-prod/host", hp], "r1", prefix=g) == ([mine], [])
    assert reap.hyperpod_log_groups([mine, other], None, {"gpubox-test-r1-0a1b2c"}, prefix=g) == ([mine], [other])
    assert spec.cw_log_groups("gpubox-test-r1-0a1b2c")[0] == mine


def test_a_returned_log_group_is_a_finished_runs_once_it_is_old_enough():
    """2026-11-19: two inference-component log groups were standing in the test account, one since 31 October, while
    every `reap --verify` said nothing was left. The session sweep took a gpubox- group only while its endpoint or
    component still existed, so one CloudWatch made again after a `down` belonged to nobody. The age is the only
    guard the rule needs, because the sweep asks AWS whether the deployment is there."""
    hour = reap.ORPHAN_LOG_AGE_S * 1000
    now = 1_795_000_000_000
    assert reap.old_enough(now - hour, now)  # exactly an hour old: a finished run's
    assert reap.old_enough(now - 19 * 24 * 3600 * 1000, now)  # the 31 October one
    assert not reap.old_enough(now - 60_000, now)  # a minute old: its run may still be making the component
    assert not reap.old_enough(now, now)


def test_a_failed_pre_step_delete_never_stops_the_others():
    """Task 6 review, Important 2: each Pod Identity association and each ENI is deleted on its own; one that raises is
    logged and kept as an error, and the rest still go (and _delete's finally still sends DeleteStack)."""
    from botocore.exceptions import ClientError

    resources = [
        {"ResourceType": "AWS::EKS::Cluster", "PhysicalResourceId": "gpubox-test-hp-r1"},
        {"ResourceType": "AWS::EC2::VPC", "PhysicalResourceId": "vpc-0a"},
        {"ResourceType": "AWS::EC2::SecurityGroup", "PhysicalResourceId": "sg-0a"},
    ]
    enis = [
        {"NetworkInterfaceId": n, "Status": s}
        for n, s in (("eni-1", "available"), ("eni-2", "available"), ("eni-3", "in-use"))
    ]
    done = []

    def delete(kind: str, owner: str, ident: str) -> None:
        done.append((kind, owner, ident))
        if ident in {"a-1", "eni-1"}:
            raise ClientError({"Error": {"Code": "InvalidNetworkInterface.InUse", "Message": "busy"}}, "Delete")

    errors = reap.frame_prestep(resources, lambda _c: ["a-1", "a-2"], lambda _v: enis, delete, lambda _f: [])
    assert done == [
        ("pod-identity-association", "gpubox-test-hp-r1", "a-1"),
        ("pod-identity-association", "gpubox-test-hp-r1", "a-2"),
        ("network-interface", "vpc-0a", "eni-1"),
        ("network-interface", "vpc-0a", "eni-2"),
    ]
    assert len(errors) == 2 and "a-1" in errors[0] and "eni-1" in errors[1], errors

    def gone(cluster: str) -> list[str]:
        raise ClientError({"Error": {"Code": "ResourceNotFoundException", "Message": "gone"}}, "List")

    done.clear()
    assert reap.frame_prestep(resources, gone, lambda _v: enis, delete, lambda _f: []) == [errors[1]]  # EKS gone: fine
    assert [d[2] for d in done] == ["eni-1", "eni-2"]


def test_only_available_enis_go():
    enis = [{"NetworkInterfaceId": "eni-1", "Status": "available"}, {"NetworkInterfaceId": "eni-2", "Status": "in-use"}]
    assert reap.frame_vpc_enis(enis) == ["eni-1"]


def test_the_reaper_never_takes_a_profile_by_name_alone():
    test, real = {"gpubox:app": "test-run1"}, {"gpubox:app": "chat"}
    assert reap.profile_wanted("gpubox-run1-abc", test, "run1", False)
    assert reap.profile_wanted("gpubox-run1-abc", test, None, False)
    assert not reap.profile_wanted("gpubox-run1-abc", real, "run1", False)  # a real deployment's profile
    assert not reap.profile_wanted("gpubox-run1-abc", {}, None, False)
    assert not reap.profile_wanted("gpubox-run2-abc", test, "run1", False)
    assert not reap.profile_wanted("other-run1", test, None, False)


class _Offline(harness.T2):
    """The harness with no AWS config or credentials at all (never your own files): gpubox's AWS steps would stop at
    no-credentials, offline."""

    @property
    def env(self) -> dict:
        nothing = str(self.tmp / "no-aws-here")
        return {
            **super().env,
            "AWS_CONFIG_FILE": nothing,
            "AWS_SHARED_CREDENTIALS_FILE": nothing,
            "AWS_EC2_METADATA_DISABLED": "true",
        }


def test_pty_files_the_plan_then_answers_gpubox_approve(gpubox_home, tmp_path):
    """T2.pty against the real CLI, offline: `gpubox stop` files its plan and exits 3 (R10), the harness reads the
    needs-approval line and drives gpubox approve on a pty, which gets the answer at its prompt ("no": refused, nothing
    applied, nothing left waiting). --json would hide that line, so the harness refuses it."""
    import boto3

    from gpubox import consent, state
    from tests.harness.helpers import DEP, deployed

    (gpubox_home / ".gpubox").mkdir(mode=0o700, exist_ok=True)
    (gpubox_home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\n')
    state.put_deployment(DEP, {"target": "sagemaker", "state": "serving", "app_dir": str(gpubox_home / DEP)})
    deployed(DEP)
    t2 = _Offline(home=gpubox_home, tmp=tmp_path, config=tmp_path / "unused", admin=boto3.Session())
    rc, out = t2.pty("stop", "-d", DEP, answer=b"no\n", timeout=120)
    flat = " ".join(out.split())
    assert f"Needs approval: the stop of {DEP} waits until" in flat, out[-2000:]
    assert rc == 10 and "preflight/refused: you refused the plan" in flat, out[-2000:]
    assert consent.list_pending() == []
    with pytest.raises(AssertionError, match="--json"):
        t2.pty("stop", "-d", DEP, "--json")


def test_the_instance_cap_bounds_the_workers(monkeypatch):
    """Fix round 1, stack-t2-4: a shared account allows only a few SageMaker instances at once. Every T2 test holds
    at most one endpoint at a time, of one instance, or of two when it updates a serving IC in place (Task 17A: the
    surge instance) or scales past one copy (Task 17), marked aws_instances(2) (no test runs two deployments'
    endpoints at once), so the cap is a cap on xdist workers: GPUBOX_AWS_MAX_INSTANCES, 3 when unset."""
    monkeypatch.delenv("GPUBOX_AWS_MAX_INSTANCES", raising=False)
    assert harness.max_instances() == 3
    monkeypatch.setenv("GPUBOX_AWS_MAX_INSTANCES", "2")
    assert harness.max_instances() == 2
    for bad in ("0", "-1", "two"):
        monkeypatch.setenv("GPUBOX_AWS_MAX_INSTANCES", bad)
        with pytest.raises(AssertionError, match="GPUBOX_AWS_MAX_INSTANCES"):
            harness.max_instances()
    assert harness.worker_cap_error(3, 3) is None and harness.worker_cap_error(1, 3) is None
    err = harness.worker_cap_error(6, 3)
    assert err is not None and "6 xdist workers" in err and "GPUBOX_AWS_WORKERS=3" in err and "MAX_INSTANCES" in err
    assert harness.xdist_workers({"PYTEST_XDIST_WORKER_COUNT": "4"}, None) == 4
    assert harness.xdist_workers({}, 6) == 6 and harness.xdist_workers({}, 0) == 1
    assert harness.xdist_workers({}, None) == 1


def test_an_aws_session_with_more_workers_than_the_cap_refuses_to_start(tmp_path):
    """The aws tier's conftest refuses the session (a usage error, exit 4) before any test or AWS call when its
    worker count is past the cap, with the fix; under the cap, or without GPUBOX_T2=1 (the offline tooling suite),
    it starts."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST_")}
    args = [
        sys.executable,
        "-m",
        "pytest",
        "-p",
        "no:cacheprovider",
        "-n",
        "4",
        "--collect-only",
        "-q",
        str(Path(__file__).parent / "test_t2_doctor.py"),
    ]
    refused = subprocess.run(
        args,
        env={**env, "GPUBOX_T2": "1", "GPUBOX_AWS_MAX_INSTANCES": "3"},
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert refused.returncode == 4, refused.stdout[-2000:] + refused.stderr[-2000:]
    assert "GPUBOX_AWS_WORKERS=3" in refused.stdout + refused.stderr
    ok = subprocess.run(
        args,
        env={**env, "GPUBOX_T2": "1", "GPUBOX_AWS_MAX_INSTANCES": "4"},
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert ok.returncode == 0, ok.stdout[-2000:] + ok.stderr[-2000:]
    offline = subprocess.run(
        args,
        env={**env, "GPUBOX_T2": "0", "GPUBOX_AWS_MAX_INSTANCES": "1"},
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert offline.returncode == 0, offline.stdout[-2000:] + offline.stderr[-2000:]


def test_rewrite_app_replaces_the_gpubox_toml_init_wrote(tmp_path):
    """Merge review init-1: write_app is create-only (R2), so every T2 edit of gpubox.toml goes through
    harness.rewrite_app, which replaces the file (and makes it when there is none)."""
    import dataclasses

    from gpubox.config import APP_FILE, AppConfig, load_app, write_app

    cfg = AppConfig(
        deployment="hero-a1b2c3", app="a", model="org/m", revision="r", template="", target=TargetName.SAGEMAKER
    )
    write_app(tmp_path / APP_FILE, cfg)
    harness.rewrite_app(tmp_path, dataclasses.replace(cfg, app="test-hero-a1b2c3"))
    assert load_app(tmp_path / APP_FILE).app == "test-hero-a1b2c3"
    (tmp_path / APP_FILE).unlink()
    harness.rewrite_app(tmp_path, cfg)
    assert load_app(tmp_path / APP_FILE).app == "a"


def test_the_llm_t2s_instance_comes_from_env_and_must_be_a_test_account_gpu_type(monkeypatch, tmp_path):
    """GPUBOX_AWS_LLM_INSTANCE (the human, 2026-10-15): the LLM and embedding T2s' GPU type, ml.p4d.24xlarge unless
    .env names another of the test account's GPU types (testenv.TEST_TYPES); a CPU type, or a catalog GPU type the test
    stack doesn't allow, is refused before anything runs. It is read only while gpu.lock is held: a T2 on it that isn't
    marked aws_gpu stops at its first read, before it makes anything (testenv.require_held)."""
    monkeypatch.delenv("GPUBOX_AWS_LLM_INSTANCE", raising=False)
    with pytest.raises(RuntimeError, match="mark the test aws_gpu"):
        harness.llm_instance()
    with harness.hold(tmp_path, [SHARED, GPU_SHARED]):  # the layout benchmark's shared hold counts
        assert harness.llm_instance() == "ml.p4d.24xlarge"
        monkeypatch.setenv("GPUBOX_AWS_LLM_INSTANCE", "ml.p4d.24xlarge")
        assert harness.llm_instance() == "ml.p4d.24xlarge"
        monkeypatch.delenv("GPUBOX_AWS_LLM_INSTANCE")
        assert harness.llm_gpu() == {
            "count": 8,
            "model": "A100",
            "memory_gb": 40960 * 2**20 / 1e9,
            "bandwidth_gbs": 1555,
            "compute_capability": "8.0",
        }
        for bad in ("ml.c6i.xlarge", "ml.p5.48xlarge", "ml.g6.xlarge"):  # g6: off the test lists since 2026-11-17
            monkeypatch.setenv("GPUBOX_AWS_LLM_INSTANCE", bad)
            with pytest.raises(AssertionError, match="GPUBOX_AWS_LLM_INSTANCE"):
                harness.llm_instance()


def test_a_create_on_a_gpu_or_on_more_instances_needs_the_markers_locks(tmp_path):
    """Fix round 2, N-1, held at the create (sm.create_endpoint_config, perf's endpoint_config, spike K2's): a GPU type
    spike or T2 before it makes anything. A CPU type on one instance needs neither."""
    from tests.harness import testenv
    from tests.spike import sm
    from tests.spike.conftest import spike_locks

    testenv.require_held([sm.CPU_INSTANCE])
    with pytest.raises(RuntimeError, match="aws_gpu"):
        testenv.require_held([sm.CPU_INSTANCE, sm.GPU_INSTANCE])
    with pytest.raises(RuntimeError, match=r"aws_instances\(2\)"), harness.hold(tmp_path, [SHARED], instances=1, cap=3):
        testenv.require_held([sm.CPU_INSTANCE], 2)
    with harness.hold(tmp_path, [SHARED, GPU], instances=2, cap=3):
        testenv.require_held([sm.GPU_INSTANCE], 2)
    with spike_locks(tmp_path, "spike", gpu=True, instances=2, cap=3):  # a spike's aws_gpu and aws_instances(2)
        testenv.require_held([sm.GPU_INSTANCE], 2)
    assert not testenv.HELD  # each entry is dropped with its flock


def test_a_t2s_gpubox_command_line_is_parsed_by_click_before_it_runs():
    """test_t2_own_image approved with `gpubox approve --plan <hash>`, an option approve never had, so on real AWS it
    stopped at click's usage error, not at the plan-changed it checks (2026-10-17): every command line T2.cli and
    T2.on_pty run is parsed by gpubox's own click command first."""
    from typer._click.exceptions import NoSuchOption  # typer's own click, which gpubox's commands are built on

    argv = harness.gpubox_argv(("approve", "-d", "dep-1", "--command", "deploy"))
    assert argv[1:] == ["-m", "gpubox", "approve", "-d", "dep-1", "--command", "deploy"]
    with pytest.raises(NoSuchOption, match="No such option: --plan"):
        harness.gpubox_argv(("approve", "-d", "dep-1", "--plan", "abc"))
    with pytest.raises(AssertionError, match="no command 'aprove'"):
        harness.gpubox_argv(("aprove", "-d", "dep-1"))


def test_a_t2_inits_an_app_only_through_init_app_which_tags_it(gpubox_home, tmp_path, monkeypatch):
    """The reapers match gpubox:app == test-<id>. An app made by `gpubox init` keeps init's directory-name app unless
    the test retags it, so its resources would be invisible to t2.reap and the --verify sweep: T2.cli refuses a
    SageMaker init, init_app (which init_hero, init_blank, init_model, init_image and init_train call) runs it and
    sets gpubox:app = test-<id>. An EKS init (the cluster tiers) is its frame's: tagged test-<run> there."""
    import boto3

    from gpubox.config import APP_FILE, load_app

    monkeypatch.setenv("GPUBOX_TEST_LOCAL", str(tmp_path / "local"))  # T2.cli marks deployments for the reaper there
    (gpubox_home / ".gpubox").mkdir(mode=0o700, exist_ok=True)
    (gpubox_home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\n')
    for args in (("init", "--blank"), ("train", "init")):
        with pytest.raises(RuntimeError, match=r"T2\.init_app"):
            harness.gpubox_argv((*args, "--dir", "x", "--json"))
    harness.gpubox_argv(("init", "--blank", "--on", "eks", "--context", "c", "-n", "ns", "--dir", "x", "--json"))
    g = harness.T2(home=gpubox_home, tmp=tmp_path, config=tmp_path / "aws-config", admin=boto3.Session())
    dep, app_dir = g.init_blank()
    assert load_app(app_dir / APP_FILE).app == f"test-{dep}" and g.deployments == [dep]


@pytest.mark.aws
def test_t2_pins_the_test_account_and_gpubox_runs_under_a_temp_home(t2):
    assert t2.admin.client("sts").get_caller_identity()["Account"] == harness.ACCOUNT
    assert (t2.home / ".gpubox" / "config.toml").read_text().count(f'profile = "{harness.PROFILE}"') == 1
    r = t2.cli("ls", "--json")
    assert r.returncode == 0 and r.stdout.strip() == b'{"v":1,"deployments":[]}'


def test_a_crash_marker_belongs_to_its_own_run(tmp_path):
    """Prerun re-review 4, N4-2: the marker is keyed by xdist's testrunuid. A marker for run A must not stop run B, or
    one SIGKILLed controller would make every later run skip all of its aws tests."""
    from tests.harness import testenv

    try:
        testenv.mark_crash(tmp_path, "run-a", "gw0", "worker crashed")
        assert "gw0" in (testenv.crash_refusal(tmp_path, {"testrunuid": "run-a"}) or "")
        assert testenv.crash_refusal(tmp_path, {"testrunuid": "run-b"}) is None
        assert testenv.crash_marker(tmp_path, "run-a") != testenv.crash_marker(tmp_path, "run-b")
    finally:
        testenv.clear_crashes()


def _crash_while_waiting_for_the_slot(tmp_path, holders, enter) -> list:
    """A holder takes the only instance slot; `enter(locks, check)` (hold or spike_locks) waits for it in a thread; a
    crash marker is written while it waits; the holder lets go. Returns what the waiter ended with (its outcomes)."""
    from tests.harness import testenv

    seen: list = []

    def check() -> None:
        if why := testenv.crash_refusal(tmp_path, {"testrunuid": "run-a"}):
            pytest.skip(why)

    def waiter() -> None:
        try:
            with enter(tmp_path, check):
                seen.append("ran")
        except pytest.skip.Exception as e:
            seen.append(("skipped", str(e)))

    slot = holders(instances=1, cap=1)
    assert slot.holds()
    thread = threading.Thread(target=waiter)
    thread.start()
    try:
        assert not thread.join(1.5) and thread.is_alive() and seen == []  # waiting for the slot, past the first check
        testenv.mark_crash(tmp_path, "run-a", "gw1", "worker crashed")
        slot.release()
        thread.join(60)
    finally:
        testenv.clear_crashes()
    assert not thread.is_alive()
    return seen


def test_hold_checks_for_a_crash_again_after_the_slot_wait(holders, tmp_path):
    """N4-2: a test that waited for a slot while a worker crashed must not take the dead worker's freed slot."""
    wait = {"Delay": 0.05, "MaxAttempts": 2400}
    seen = _crash_while_waiting_for_the_slot(
        tmp_path, holders, lambda locks, check: harness.hold(locks, [], 1, 1, wait, check)
    )
    assert len(seen) == 1 and seen[0][0] == "skipped" and "gw1" in seen[0][1], seen


def test_spike_locks_checks_for_a_crash_again_after_the_slot_wait(holders, tmp_path):
    from tests.spike.conftest import spike_locks

    wait = {"Delay": 0.05, "MaxAttempts": 2400}
    seen = _crash_while_waiting_for_the_slot(
        tmp_path,
        holders,
        lambda locks, check: spike_locks(locks, "tests.spike.test_x", False, 1, 1, wait, check),
    )
    assert len(seen) == 1 and seen[0][0] == "skipped" and "gw1" in seen[0][1], seen


def test_the_simulator_helpers_read_the_template_and_name_the_stacks_roles():
    """Task 12: the isolation deny as a policy document with its guard resolved, the allow-all that sits beside it in
    a custom-policy simulation, and the ids a simulation names. Offline."""
    doc = harness.rendered_deny("RequireNetworkIsolation")
    (st,) = doc["Statement"]
    assert doc["Version"] == "2012-10-17" and st["Effect"] == "Deny" and st["Resource"] == "*"
    assert st["Action"] == ["sagemaker:CreateModel", "sagemaker:CreateEndpointConfig"]
    assert st["Condition"] == {"BoolIfExists": {"sagemaker:NetworkIsolation": "false"}}
    with pytest.raises(KeyError):
        harness.rendered_deny("NoSuchStatement")
    assert harness.ALLOW_ALL["Statement"] == [{"Effect": "Allow", "Action": "*", "Resource": "*"}]
    ids = harness.StackIds("123456789012", "us-east-1", "op", "rt")
    assert (ids.account, ids.region, ids.operator, ids.runtime) == ("123456789012", "us-east-1", "op", "rt")


def test_an_offline_test_finds_no_real_aws_profile():
    """tests/conftest.py offline_tier, in the tooling tier (which has no socket guard): .env's GPUBOX_AWS_* files and
    the copies the harness modules resolved at import point at nothing, so the read-only session refuses before any
    call and no profile's credential_process runs."""
    from tests.harness import testenv
    from tests.spike import sm

    nothing = Path(os.environ["AWS_CONFIG_FILE"])
    assert not nothing.exists() and os.environ["GPUBOX_AWS_SHARED_CREDENTIALS_FILE"] == str(nothing)
    assert testenv.aws_config() == testenv.aws_credentials_file() == nothing
    assert {m.AWS_CONFIG for m in (sm, harness, reap)} | {m.AWS_CREDENTIALS for m in (sm, harness, reap)} == {nothing}
    with pytest.raises(RuntimeError, match="identity pin"):  # only now: the files above are empty
        sm.session(read_only=True)


def test_a_frame_cluster_is_found_by_its_exact_name_and_tag_without_the_tagging_api():
    """Task 7 review I1: reap --run R also lists gpubox-test-R-* by name, so a HyperPod cluster the tagging API doesn't
    list is still found; the session sweep (--verify) does it for every gpubox-test-* name. The name and both tags must
    agree; nothing else is taken."""
    arn = "arn:aws:sagemaker:us-east-1:123456789012:cluster/"

    def tags(app, dep):
        return {"gpubox:app": app, "gpubox:deployment": dep}

    found = [
        ("gpubox-test-r1-0a1b2c", f"{arn}aaaa", tags("test-r1", "test-r1-0a1b2c")),
        ("gpubox-test-r2-0a1b2c", f"{arn}bbbb", tags("test-r1", "test-r1-0a1b2c")),  # name and tags disagree
        ("gpubox-test-r3-0a1b2c", f"{arn}cccc", {}),  # untagged: never taken
        ("gpubox-test-r4-0a1b2c", f"{arn}dddd", tags("test-r4", "test-r4-0a1b2c")),
    ]
    one = reap.named_frame_clusters(found, "r1")
    assert one == [
        {
            "kind": "hyperpod-cluster",
            "name": f"{arn}aaaa",
            "arn": f"{arn}aaaa",
            "app": "test-r1",
            "deployment": "test-r1-0a1b2c",
        }
    ]
    assert [i["arn"] for i in reap.named_frame_clusters(found, None)] == [f"{arn}aaaa", f"{arn}dddd"]
    assert reap.named_frame_clusters(found, "r9") == []
    listed = ["team-prod", "gpubox-test-r1-0a1b2c", "gpubox-test-r10-0a1b2c", "gpubox-test-"]
    assert reap.frame_names("r1", listed) == ["gpubox-test-r1-0a1b2c"]
    assert reap.frame_names(None, listed) == ["gpubox-test-r1-0a1b2c", "gpubox-test-r10-0a1b2c"]


def test_a_frame_lifecycle_bucket_needs_its_exact_name_and_tag():
    """Run 1 try 2: the cluster's own lifecycle bucket sagemaker-gpubox-<deployment> (HyperPod's sagemaker- prefix
    rule). reap lists sagemaker-gpubox-test-<run>-* (or every sagemaker-gpubox-test-* for the session sweep); the
    name and both tags must agree; it is emptied and deleted before the stack."""
    t1 = {"gpubox:app": "test-r1", "gpubox:deployment": "test-r1-0a1b2c"}
    found = [
        ("sagemaker-gpubox-test-r1-0a1b2c", t1),
        ("sagemaker-gpubox-test-r2-0a1b2c", t1),  # name and tags disagree
        ("sagemaker-gpubox-test-r3-0a1b2c", {}),  # untagged
        ("sagemaker-gpubox-test-r4-0a1b2c", {"gpubox:app": "test-r4", "gpubox:deployment": "test-r4-0a1b2c"}),
    ]
    assert reap.named_frame_buckets(found, "r1") == [
        {
            "kind": "frame-bucket",
            "name": "sagemaker-gpubox-test-r1-0a1b2c",
            "arn": "arn:aws:s3:::sagemaker-gpubox-test-r1-0a1b2c",
            "app": "test-r1",
            "deployment": "test-r1-0a1b2c",
        }
    ]
    assert [i["name"] for i in reap.named_frame_buckets(found, None)] == [
        "sagemaker-gpubox-test-r1-0a1b2c",
        "sagemaker-gpubox-test-r4-0a1b2c",
    ]
    listed = ["sagemaker-us-east-1-123456789012", "sagemaker-gpubox-test-r1-0a1b2c", "sagemaker-gpubox-test-"]
    assert reap.frame_bucket_names("r1", listed) == ["sagemaker-gpubox-test-r1-0a1b2c"]
    assert reap.frame_bucket_names(None, listed) == ["sagemaker-gpubox-test-r1-0a1b2c"]
    order = reap.ORDER
    assert order.index("hyperpod-cluster") < order.index("frame-bucket") < order.index("stack")
    assert (
        reap.s3_bucket({"kind": "frame-bucket", "name": "sagemaker-gpubox-test-r1-0a1b2c"}) is None
    )  # not the harness's


def test_the_s3_mode_test_roles_are_reaped_by_the_harness_marker_and_the_run_tag():
    """The S3-mode test apps run as gpubox-eks-<deployment>, an ID init picks (2026-10-30: the old exact names
    gpubox-eks-hp-<run>-s3/-llm never matched one, and 58 roles leaked): the reaper takes such a role only with both
    the tag test-<run> and pod_identity's marker, so a person's own gpubox-eks-<id> role is never taken."""
    arn = "arn:aws:iam::123456789012:role/"
    names = ["gpubox-eks-distilbert-ner-0a1b2c", "gpubox-eks-qwen3-0-6b-3d4e5f", "gpubox-eks-chat-6a7b8c"]
    roles = [{"RoleName": n, "Arn": arn + n} for n in names]
    marker = {reap.TEST_ROLE[0]: reap.TEST_ROLE[1]}
    tags = {
        names[0]: {"gpubox:app": "test-r1", **marker},
        names[1]: {"gpubox:app": "test-r2", **marker},
        names[2]: {"gpubox:app": "test-r1"},
    }
    take, keep = reap.test_roles(roles, tags, set(), "r1")
    assert [i["name"] for i in take] == names[:1] and keep == []
    assert [i["name"] for i in reap.test_roles(roles, tags, set(), None)[0]] == names[:2]


def test_a_frames_prometheus_workspace_and_observability_role_are_reaped():
    """M4e observability: a leftover Prometheus workspace is an `amp-workspace`, kept only when both its tags are a
    frame's, deleted after the frame's stack and before the roles; the observability role gpubox-<dep>-obs is the role
    sweep's, by its test tag."""
    ws = "arn:aws:aps:us-east-1:123456789012:workspace/ws-0a1b2c3d-0000-4000-8000-000000000000"
    assert reap._classify(ws) == ("amp-workspace", "ws-0a1b2c3d-0000-4000-8000-000000000000")
    dep = "test-r1-0a1b2c"
    items = [
        {"kind": "amp-workspace", "name": "ws-a", "arn": ws, "app": "test-r1", "deployment": dep},
        {"kind": "amp-workspace", "name": "ws-b", "arn": ws, "app": "test-r1", "deployment": "test-r2-0a1b2c"},
        {"kind": "amp-workspace", "name": "ws-c", "arn": ws, "app": "test-r1"},
    ]
    assert [(i["name"], i["frame"]) for i in reap.frame_items(items, {})] == [("ws-a", True)]
    order = [reap.ORDER.index(k) for k in ("stack", "amp-workspace", "iam-role")]
    assert order == sorted(order)
    role = f"gpubox-{dep}-obs"
    take, keep = reap.test_roles(
        [{"RoleName": role, "Arn": f"arn:aws:iam::123456789012:role/{role}"}],
        {role: {"gpubox:app": "test-r1"}},
        set(),
        "r1",
    )
    assert [i["name"] for i in take] == [role] and keep == []


def test_a_frames_nat_gateways_and_elastic_ips_are_reaped_after_its_stack():
    """The NAT network: a frame's NAT gateway and Elastic IP (both bill) are reaped by tag, only when both tags are a
    frame's, after its stack's delete (which normally takes them) and the NAT before its IP."""
    nat = "arn:aws:ec2:us-east-1:123456789012:natgateway/nat-0123456789abcdef0"
    eip = "arn:aws:ec2:us-east-1:123456789012:elastic-ip/eipalloc-0123456789abcdef0"
    assert reap._classify(nat) == ("nat-gateway", "nat-0123456789abcdef0")
    assert reap._classify(eip) == ("elastic-ip", "eipalloc-0123456789abcdef0")
    assert reap._classify("arn:aws:ec2:us-east-1:123456789012:vpc/vpc-1") == (
        None,
        "arn:aws:ec2:us-east-1:123456789012:vpc/vpc-1",
    )
    items = [
        {"kind": "nat-gateway", "name": "nat-a", "arn": nat, "app": "test-r1", "deployment": "test-r1-0a1b2c"},
        {"kind": "elastic-ip", "name": "eip-b", "arn": eip, "app": "test-r1", "deployment": "test-r2-0a1b2c"},
    ]
    assert [i["name"] for i in reap.frame_items(items, {})] == ["nat-a"]
    order = [reap.ORDER.index(k) for k in ("stack", "nat-gateway", "elastic-ip", "iam-role")]
    assert order == sorted(order)


def test_a_frames_gcs_cache_is_reaped_after_its_stack_only_when_its_tags_are_a_frames():
    """M4g: a frame's ElastiCache Serverless cache (gpubox-<deployment>) bills by the hour; reaped by tag after its
    stack's delete, only a frame's."""
    arn = "arn:aws:elasticache:us-east-1:123456789012:serverlesscache:gpubox-test-r1-0a1b2c"
    assert reap._classify(arn) == ("serverless-cache", "gpubox-test-r1-0a1b2c")
    items = [
        {
            "kind": "serverless-cache",
            "name": "gpubox-test-r1-0a1b2c",
            "arn": arn,
            "app": "test-r1",
            "deployment": "test-r1-0a1b2c",
        },
        {"kind": "serverless-cache", "name": "other", "arn": arn, "app": "someone"},
    ]
    assert [i["name"] for i in reap.frame_items(items, {})] == ["gpubox-test-r1-0a1b2c"]
    order = [reap.ORDER.index(k) for k in ("stack", "serverless-cache", "iam-role")]
    assert order == sorted(order)


def test_an_outcome_line_keeps_the_end_of_the_error_and_stays_one_line():
    """pytest-xdist hands a worker's output to the controller only at the end, so a suite that takes most of a day
    keeps its errors to itself until it finishes: two reproducible setup errors stayed unreadable through two launches
    that way (2026-11-19). The worker appends this line itself. It keeps the TAIL of the long repr, because that is
    where the exception that stopped the test is; the head is the fixture chain."""
    import json

    from tests.integration.aws.conftest import outcome_line

    line = outcome_line("f.py::t", "setup", "error", "  chain\n" + "x" * 2000 + "\nE  ValueError: boom", at="T")
    assert line.endswith("\n") and line.count("\n") == 1  # one record a line, whatever the error held
    doc = json.loads(line)
    assert doc == {
        "at": "T",
        "nodeid": "f.py::t",
        "when": "setup",
        "outcome": "error",
        "error": doc["error"],
    }
    assert doc["error"].endswith("E  ValueError: boom") and len(doc["error"]) == 1200
    short = json.loads(outcome_line("f.py::t", "call", "failed", "  assert 1 == 2  ", at="T"))
    assert short["error"] == "assert 1 == 2"  # stripped, and nothing lost when it is short


def test_only_a_failing_phase_is_written_never_a_skip():
    """The first version of the hook guarded on `not report.passed`, which is also true of a skip, so an offline run
    of this directory logged every gated-off test (`set GPUBOX_T2=1`) instead of nothing. An error in setup or
    teardown is a failed report whose `when` names the phase, so one guard covers both."""
    import inspect

    from tests.integration.aws import conftest

    source = inspect.getsource(conftest.pytest_runtest_logreport)
    assert "if not report.failed" in source and "report.passed" not in source.split('"""')[-1]


def test_one_line_per_failure_under_xdist_but_never_lose_a_dead_workers_report():
    """The 2026-11-19 GPU run wrote `test_t2_sglang`'s staging refusal twice: the worker logged it, and the controller
    logged xdist's re-fire of the same report. The worker's copy is the one kept, except for the report a controller
    makes for a worker that died, which no worker could have written."""
    from tests.integration.aws.conftest import CRASH_WHEN, writes_line

    assert writes_line(from_worker=False, when="call")  # the worker's own, or a run without xdist
    assert not writes_line(from_worker=True, when="call")  # the controller's re-fire of that same report
    assert writes_line(from_worker=True, when=CRASH_WHEN)  # the worker died; only the controller has this one
