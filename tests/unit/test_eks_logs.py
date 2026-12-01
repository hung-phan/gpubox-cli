"""`gpubox logs` on EKS (M4b Task 5, ruling 32), pure: kubectl's --timestamps lines as SageMaker's entries, Ray's own
records (a `(component)` after either of its headers) dropped and every other line kept, the follower's dedup across
its overlap, redaction, the reads a pod's statuses make, and doctor's EKS checks. The k3d tier reads real pods
(tests/integration/k3d/test_k3d_logs.py)."""

import os
import shutil
from datetime import datetime, timezone

import pytest

from gpubox import doctor
from gpubox.errors import GpuboxError
from gpubox.events import validate_doc
from gpubox.targets.eks import logs, preflight
from gpubox.targets.sagemaker.logs import advance
from tests.harness.helpers import NO_AWS

POD, C = "gpubox-app-a1b2c3-worker-x", "ray-worker"
T = "2026-10-23T10:00:00.123456789Z"
DASHBOARD = "2026-10-23 10:00:00,123\tINFO (dashboard) head.py:200 -- Dashboard head started"
RAYLET = "[2026-10-23 10:00:00,123 I 42 43] (raylet) node_manager.cc:100: Raylet started"
PRINT = "gpubox-logs-r1"
JSON_LINE = '{"level": "INFO", "message": "loaded", "deployment": "app"}'
AFTER_RAYLET = "    at some frame"


def ms(text: str) -> int:
    return int(datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp() * 1000)


def entry(line: str, container: str = C) -> dict:
    e = logs.parse(line, POD, container)
    assert e is not None
    return e


def test_a_nanosecond_line_is_an_entry_in_sagemakers_shape():
    e = logs.parse(f"{T} {PRINT}\n", POD, C)
    assert e is not None
    assert (e["ts"], e["source"], e["message"], e["component"]) == ("2026-10-23T10:00:00.123Z", "worker", PRINT, None)
    assert e["ms"] == ms("2026-10-23T10:00:00.123")
    assert entry(f"2026-10-23T10:00:00Z {PRINT}", C)["ts"] == "2026-10-23T10:00:00.000Z"  # no fraction


def test_a_line_with_no_timestamp_is_none():
    assert logs.parse(PRINT, POD, C) is None
    assert logs.parse("", POD, C) is None


def test_the_runtimes_json_line_is_kept_as_its_message():
    assert entry(f"{T} {JSON_LINE}", C)["message"] == JSON_LINE


def test_rays_two_headers_give_the_component_and_nothing_else_does():
    assert entry(f"{T} {DASHBOARD}", "ray-head")["component"] == "dashboard"
    assert entry(f"{T} {RAYLET}", C)["component"] == "raylet"
    core = "[2026-10-24 15:41:28,518 I 224 252] (python-core-worker-" + "9" * 56 + ") actor_manager.cc:1: x"
    assert entry(f"{T} {core}", C)["component"] == "python-core-worker-" + "9" * 56  # k3d: a worker's own C++ lines
    for line in (PRINT, JSON_LINE, AFTER_RAYLET, "(raylet) not after a header", "INFO (dashboard) no time"):
        assert entry(f"{T} {line}", C)["component"] is None, line


def test_the_reader_drops_rays_two_lines_and_keeps_the_other_three():
    text = "\n".join(f"{T} {x}" for x in (DASHBOARD, PRINT, RAYLET, AFTER_RAYLET, JSON_LINE))
    got = logs.take(text, POD, C, 0, {})
    assert [e["message"] for e in got] == [PRINT, AFTER_RAYLET.rstrip(), JSON_LINE]


def stamped(second: int, text: str) -> str:
    return f"2026-10-23T10:00:{second:02d}.000000001Z {text}"


def test_the_follower_reads_each_line_once_across_its_overlap():
    """kubectl's --since-time keeps whole seconds, and each poll starts OVERLAP_MS before the last line: the lines read
    again are dropped, the new ones kept, and so are two equal lines at different times."""
    seen: dict[str, int] = {}
    first = "\n".join(stamped(s, f"line {s}") for s in range(10))
    got = logs.take(first, POD, C, 0, seen)
    assert len(got) == 10
    cursor = advance(0, got, seen, logs.OVERLAP_MS)
    assert cursor == ms("2026-10-23T10:00:04")
    assert logs.since_arg(cursor + 500) == "2026-10-23T10:00:04Z"  # rounded down: the read starts at or before it
    again = "\n".join([*(stamped(s, f"line {s}") for s in range(4, 10)), stamped(10, "line 10"), stamped(11, "line 4")])
    assert [e["message"] for e in logs.take(again, POD, C, cursor, seen)] == ["line 10", "line 4"]
    assert [e["message"] for e in logs.take(stamped(3, "late"), POD, C, cursor, seen)] == []  # behind the cursor


def test_until_ends_the_window():
    text = "\n".join(stamped(s, f"line {s}") for s in range(5))
    assert [e["message"] for e in logs.take(text, POD, C, 0, {}, ms("2026-10-23T10:00:02"))] == [
        "line 0",
        "line 1",
        "line 2",
    ]


def test_tokens_and_keys_are_redacted():
    token, key = "hf_" + "a" * 34, "AKIA" + "B" * 16
    msg = entry(f"{T} token {token} key {key}", C)["message"]
    assert token not in msg and key not in msg and "[redacted]" in msg


def test_a_pods_reads_are_its_started_ray_container_its_previous_run_and_a_failed_fetch():
    def s(name, state, last=None, restarts=0):
        return {"name": name, "state": state, "lastState": last or {}, "restartCount": restarts}

    running, waiting = {"running": {}}, {"waiting": {"reason": "ContainerCreating"}}
    failed = {"terminated": {"exitCode": 1}}
    pod = {
        "status": {
            "containerStatuses": [s("ray-worker", running, failed, 1), s("autoscaler", running)],
            "initContainerStatuses": [s("gpubox-weights", {"terminated": {"exitCode": 0}})],
        }
    }
    assert logs.reads(pod) == [("ray-worker", False), ("ray-worker", True)]
    pod = {
        "status": {
            "containerStatuses": [s("ray-worker", waiting)],
            "initContainerStatuses": [s("gpubox-weights", waiting, failed, 2)],
        }
    }
    assert logs.reads(pod) == [("gpubox-weights", False), ("gpubox-weights", True)]
    assert logs.reads({"status": {"containerStatuses": [s("ray-head", failed)]}}) == [("ray-head", False)]
    assert logs.reads({}) == []
    assert entry(f"{T} x", "gpubox-weights")["source"] == "weights"


def test_an_sglang_pods_reads_are_its_sglang_container():
    """audit 2026-11-17: an SGLang deployment's StatefulSet pod runs one sglang container (no Ray container), and the
    deploy's own /ping timeout sends the person to gpubox logs for the adapter's and SGLang's lines."""
    status = {"name": "sglang", "state": {"running": {}}, "lastState": {}, "restartCount": 1}
    assert logs.reads({"status": {"containerStatuses": [status]}}) == [("sglang", False), ("sglang", True)]
    assert entry(f"{T} x", "sglang")["source"] == "sglang"


def test_a_dead_runs_log_is_read_by_its_last_lines_not_by_the_window():
    """2026-11-17: a rank died, and `gpubox logs` (default --since 1h) showed nothing of it, because the dead run
    ended before the window began; the person read the live pod's NCCL retries instead and paid about $70 of p4d
    time finding the reason by hand. A previous read now asks for that run's last lines, unwindowed."""
    live = logs.window_args(False, 1_700_000_000_000)
    assert len(live) == 1 and live[0].startswith("--since-time=")
    dead = logs.window_args(True, 1_700_000_000_000)
    assert dead == [f"--tail={logs.PREVIOUS_LINES}"]
    assert not any("since" in a for a in dead)  # the whole point: no time filter on a run that already ended
    assert logs.PREVIOUS_LINES >= 50  # enough to hold a traceback and the exit line


def test_a_dead_runs_missing_log_says_so_instead_of_nothing():
    """The kubelet keeps one dead container, so after a second restart the log is gone for good. gpubox used to skip
    it silently, which reads as "nothing went wrong" (2026-11-17: the reasons for two earlier failures were lost)."""
    note = logs.gone_note("gpubox-a-1", "sglang", 1_700_000_000_000)
    assert note["ms"] == 1_700_000_000_000 and note["component"] is None  # sorts at the window's start
    assert "already gone" in note["message"] and "gpubox status" in note["message"]
    assert note["key"] == "gpubox-a-1/sglang/gone" and note["source"] == logs.SOURCES.get("sglang", "sglang")
    assert set(note) == set(logs.parse("2026-11-17T21:17:57Z x", "p", "sglang") or {})  # one entry shape


def test_only_kubectls_own_gone_and_not_started_words_are_skipped():
    """And the two kinds are kept apart: a pod that is not there, or a container not started yet, is no lines and
    no note, while a dead run whose log the kubelet dropped is the one case that earns one. Saying "restarted" for
    a pod that never existed is what the k3d doctor test caught (2026-11-23)."""
    for said in (
        'Error from server (NotFound): pods "gpubox-app-a1b2c3-head-x" not found',
        'error: error from server (NotFound): pods "<name>" not found in namespace "<name>"',  # k3d's, scrubbed
        'Error from server (BadRequest): container "ray-worker" in pod "p-1" is waiting to start: x',
    ):
        assert logs.GONE.search(said) and not logs.DEAD_LOG_GONE.search(said), said
    dead = 'previous terminated container "ray-worker" in pod "p-1" not found'
    assert logs.DEAD_LOG_GONE.search(dead) and not logs.GONE.search(dead), dead
    for said in (
        "Error from server (NotFound): the server could not find the requested resource",
        "error: file not found",
        "dial tcp: lookup x: no such host",
    ):
        assert not logs.GONE.search(said) and not logs.DEAD_LOG_GONE.search(said), said


def test_pods_from_before_the_log_env_are_stale():
    def pod(*names):
        env = [{"name": n, "value": "1"} for n in names]
        return {"spec": {"containers": [{"name": "ray-worker", "env": env}, {"name": "autoscaler", "env": []}]}}

    assert logs.stale([pod("PYTHONPATH")]) and not logs.stale([pod("PYTHONPATH", "RAY_LOG_TO_STDERR")])
    assert not logs.stale([])  # stopped: nothing to say
    ((note,), none) = logs.notes([pod("PYTHONPATH")]), logs.notes([pod("RAY_LOG_TO_STDERR")])
    assert (note["source"], note["message"], none) == ("gpubox", logs.STALE, [])
    assert "redeploy" in logs.STALE and "new cluster" in logs.STALE


# ---- doctor's EKS checks -----------------------------------------------------------------------------------------


def test_kubectl_check_is_its_version_or_the_missing_fix():
    assert doctor.kubectl_check(lambda: "v1.33.0") == doctor.Check("kubectl", doctor.CheckStatus.OK, "kubectl v1.33.0")

    def missing():
        raise GpuboxError(
            "preflight", "kubectl-missing", "kubectl is not on PATH", "install kubectl and put it on PATH"
        )

    c = doctor.kubectl_check(missing)
    assert (c.status, c.fix) == ("fail", "install kubectl and put it on PATH")


def test_the_version_check_reads_eks_support_where_it_answered():
    end = datetime(2026, 11, 26, tzinfo=timezone.utc)
    ok = doctor.version_check("1.33", {"versionStatus": "STANDARD_SUPPORT", "endOfStandardSupportDate": end})
    assert ok == doctor.Check(
        "kubernetes-version", doctor.CheckStatus.OK, "1.33: STANDARD_SUPPORT, standard support ends 2026-11-26"
    )
    old = doctor.version_check("1.29", {"versionStatus": "EXTENDED_SUPPORT"})
    assert (old.status, old.detail.split(";")[0]) == ("warn", "1.29: EXTENDED_SUPPORT") and "upgrade" in old.fix
    skipped = doctor.version_check("1.31", None, "the context's cluster isn't an EKS ARN")
    assert (skipped.status, skipped.detail) == (
        "skip",
        "server 1.31; support dates skipped: the context's cluster isn't an EKS ARN",
    )
    assert doctor.eks_support("k3d-gpubox-test", "1.31", None) == (None, "the context's cluster isn't an EKS ARN")


def test_eks_support_with_no_credentials_is_skipped_with_the_reason(monkeypatch, tmp_path):
    """An EKS ARN context with no AWS credentials anywhere: botocore stops before any request, and the reason is the
    skip's (no AWS call is made)."""
    for k in NO_AWS:
        monkeypatch.delenv(k, raising=False)
    for k in ("AWS_CONFIG_FILE", "AWS_SHARED_CREDENTIALS_FILE"):
        monkeypatch.setenv(k, str(tmp_path / "none"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    found, why = doctor.eks_support(f"arn:aws:eks:us-east-1:{'0' * 12}:cluster/c", "1.33", None)
    assert found is None and why


def test_kuberay_and_a_failed_read_are_checks():
    assert doctor.kuberay_check(True).status == "ok"
    c = doctor.kuberay_check(False)
    assert c.status == "fail" and c.fix.endswith(preflight.KUBERAY_INSTALL)

    def gone():
        raise GpuboxError("preflight", "cluster-unreachable", "no answer", "check the context")

    assert doctor.guarded("access", gone) == doctor.Check(
        "access", doctor.CheckStatus.FAIL, "no answer", "check the context"
    )


@pytest.mark.skipif(shutil.which("kubectl") is None, reason="kubectl is not installed")
def test_an_invalid_context_name_fails_the_context_check_with_no_cluster_call(monkeypatch):
    monkeypatch.setenv("KUBECONFIG", os.devnull)  # kubectl version --client reads none, and never the person's
    by = {c.name: c for c in doctor.eks_checks("not a name!", "ns")}
    assert by["kubectl"].status == "ok" and by["context"].status == "fail"
    assert {
        by[n].status for n in ("kuberay", "kubernetes-version", "hyperpod", "autoscaling", "access", "private-quota")
    } == {"skip"}


def test_the_access_check_names_the_first_right_missing():
    assert doctor.access_check(lambda _v, _r: True, "ns").status == "ok"
    c = doctor.access_check(lambda v, r: (v, r) != ("get", "pods/log"), "ns")
    assert (c.status, c.detail) == ("fail", "your kube identity lacks get pods/log in ns")
    assert ("get", "pods/log") in preflight.RIGHTS


def test_the_quota_check_warns_with_the_yaml():
    assert doctor.quota_check(None, "ns").status == "ok"
    c = doctor.quota_check({"code": "no-private-quota", "message": "m"}, "ns")
    assert c.status == "warn" and c.fix.endswith(preflight.quota_yaml("ns"))
    assert doctor.quota_check({"code": "quota-unreadable", "message": "m"}, "ns") == doctor.Check(
        "private-quota", doctor.CheckStatus.WARN, "m"
    )


def test_the_document_holds_the_eks_checks_in_doctors_schema():
    names = (
        "config",
        "kubectl",
        "context",
        "kuberay",
        "kubernetes-version",
        "hyperpod",
        "autoscaling",
        "access",
        "private-quota",
        "vendoring",
        "ui-port",
    )
    doc = doctor.DoctorReport([doctor.Check(n, doctor.CheckStatus.OK) for n in names]).to_dict()
    validate_doc("doctor", doc)
    assert doc["ok"] is True and [c["name"] for c in doc["checks"]] == list(names)


def test_the_access_check_warns_for_s3_modes_rights():
    """Final review M5: with every ConfigMap mode right there, a missing S3 mode one (ServiceAccounts) warns, naming
    it: ConfigMap mode still works, S3 mode would stop at access-missing."""
    from gpubox.targets.eks.preflight import RIGHTS_S3

    c = doctor.access_check(lambda v, r: (v, r) != ("create", "serviceaccounts"), "ns")
    assert c.status == "warn" and "create serviceaccounts" in c.detail and "S3 mode" in c.detail, c
    assert doctor.access_check(lambda _v, _r: True, "ns").detail.endswith(f"{len(RIGHTS_S3)} for S3 mode)")


def test_a_submitters_retry_prints_the_jobs_log_once():
    """The 2026-11-07 2 x p4d EKS run: the submitter printed the job's whole log again on its retry, so every rank-0
    line came twice; its lines are keyed by text, other containers' by pod and timestamp as before."""
    from gpubox.targets.eks import render

    first = "2026-11-07T02:10:46.479Z allreduce bytes=8192 world=16\n"
    again = "2026-11-07T02:12:01.000Z allreduce bytes=8192 world=16\n"
    seen: dict[str, int] = {}
    got = logs.take(first, "sub-a", render.SUBMITTER, 0, seen) + logs.take(again, "sub-b", render.SUBMITTER, 0, seen)
    assert [e["message"] for e in got] == ["allreduce bytes=8192 world=16"] and got[0]["source"] == "driver"
    head = logs.take(first, "h", "ray-head", 0, {}) + logs.take(again, "h", "ray-head", 0, {})
    assert len(head) == 2  # a head's two lines at two times stay two
    run_copy = {
        "status": {
            "initContainerStatuses": [
                {"name": render.RUN_FETCHER, "restartCount": 0, "state": {"terminated": {"exitCode": 1}}}
            ]
        }
    }
    assert logs.reads(run_copy) == [(render.RUN_FETCHER, False)]  # a failed run copy shows in gpubox logs
    coloured = "2026-11-07T02:10:46.479Z \x1b[36m(RayTrainWorker pid=411)\x1b[0m ddp step_ms=11.11\n"
    assert (
        logs.take(coloured, "s", render.SUBMITTER, 0, {})[0]["message"] == "(RayTrainWorker pid=411) ddp step_ms=11.11"
    )
