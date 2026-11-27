"""gpubox ui's page for a video or image job app (ui/jobs.py, ui/job_runs.py), offline: the UI's in-process server on
127.0.0.1 over a real job app on 127.0.0.1 (tests/harness/job_app.py: gpubox's own adapter HTTP half, with the job
itself a file that takes a moment), through invoke.jobs.JobInvoker and run_job as `gpubox invoke --job` runs them. The
real cloud path is tests/integration/aws/test_t2_sglang_jobs.py and the cluster tier's."""

import time

import pytest

from gpubox import state
from gpubox.contracts import catalog
from gpubox.ui.server import UiServer
from tests.harness.helpers import DEP, NO_AWS, deployed
from tests.harness.job_app import MP4, job_app  # noqa: F401  the fixture
from tests.harness.ui_client import client, post

PATH = f"/api/d/{DEP}"
JOB = {"prompt": "a fox in the snow"}


@pytest.fixture
def server(gpubox_home, tmp_path, monkeypatch):
    """A video deployment as a deploy leaves it (the contract of an sglang app) and gpubox ui on 127.0.0.1."""
    for k in NO_AWS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "none"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "none"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    state.put_deployment(DEP, {"target": "sagemaker", "state": "serving", "app_dir": str(app_dir)})
    deployed(DEP, contract=catalog.load().contract("image-to-video", "sglang", deployment=DEP).to_dict())
    srv = UiServer(0).start_in_thread()
    yield srv
    srv.stop()


def until_ended(c, jid: str, seconds: float = 30) -> dict:
    deadline = time.monotonic() + seconds
    while (doc := c.get(f"{PATH}/job/{jid}").json())["status"] == "running":
        assert time.monotonic() < deadline, doc
        time.sleep(0.1)
    return doc


@pytest.mark.parametrize("held", [False, True], ids=["submit-then-status", "held-submit"])
def test_a_job_is_submitted_polled_and_its_video_fetched(server, job_app, held):  # noqa: F811
    """The page's whole flow: the submit answers with the job's ID while it runs (a held submit, Ray Serve's, is still
    open in its thread), the poll says running then done, and the result is the app's bytes as video/mp4 under the
    reply CSP; the job is deleted on the app, as gpubox invoke --job does."""
    app = job_app(run_s=1.5, held=held)
    server.jobs.connect = app.connect
    c = client(server)
    r = post(c, server, f"{PATH}/job", JOB)
    assert r.status_code == 202, r.text
    doc = r.json()
    assert doc["status"] == "running" and doc["id"]
    jid = doc["id"]
    assert c.get(f"{PATH}/job/{jid}").json()["status"] == "running"
    assert c.get(f"{PATH}/job/{jid}/result").json()["error"]["code"] == "not-done"
    done = until_ended(c, jid)
    assert (done["status"], done["bytes"], done["media_type"]) == ("done", len(MP4), "video/mp4")
    got = c.get(f"{PATH}/job/{jid}/result")
    assert got.status_code == 200 and got.content == MP4
    assert got.headers["content-type"] == "video/mp4" and "sandbox" in got.headers["content-security-policy"]
    assert jid not in app.jobs.born  # run_job deleted it on the app


def test_a_big_video_comes_whole_from_its_parts(server, job_app):  # noqa: F811
    from gpubox.sglang_adapter.adapter import PART

    video = (MP4 * (PART // len(MP4) + 3))[: PART + 1000]
    app = job_app(video=video)
    server.jobs.connect = app.connect
    c = client(server)
    jid = post(c, server, f"{PATH}/job", JOB).json()["id"]
    assert until_ended(c, jid)["bytes"] == len(video)
    assert c.get(f"{PATH}/job/{jid}/result").content == video


def test_a_failed_job_says_why_and_has_no_result(server, job_app):  # noqa: F811
    server.jobs.connect = job_app().connect
    c = client(server)
    jid = post(c, server, f"{PATH}/job", {"prompt": "fail"}).json()["id"]
    doc = until_ended(c, jid)
    assert doc["status"] == "failed" and doc["error"]["code"] == "job-failed"
    assert "CUDA out of memory" in doc["error"]["cause"] and "gpubox logs" in doc["error"]["fix"]
    assert c.get(f"{PATH}/job/{jid}/result").status_code == 409


def test_a_reloaded_page_resumes_a_job_by_its_id(server, job_app):  # noqa: F811
    """A POST of just the ID answers the run the server holds (none is started twice); a job gpubox ui doesn't hold
    (it restarted, or another process submitted it) is read from the app: running, then done. A job the app no longer
    has fails job-gone, and a failed run is run again."""
    app = job_app(run_s=1.5)
    server.jobs.connect = app.connect
    c = client(server)
    jid = app.send({"op": "submit", "prompt": "a fox"})["id"]  # a job gpubox ui never saw
    assert c.get(f"{PATH}/job/{jid}").json()["error"]["code"] == "unknown-job"
    for _ in range(2):
        again = post(c, server, f"{PATH}/job", {"id": jid})
        assert again.status_code == 202 and again.json()["id"] == jid and len(server.jobs.runs) == 1
    assert until_ended(c, jid)["status"] == "done"
    assert c.get(f"{PATH}/job/{jid}/result").content == MP4
    gone = post(c, server, f"{PATH}/job", {"id": "never-ran"}).json()["id"]
    failed = until_ended(c, gone)
    assert (failed["status"], failed["error"]["code"]) == ("failed", "job-gone")
    run = server.jobs.get(DEP, gone)
    assert post(c, server, f"{PATH}/job", {"id": gone}).status_code == 202  # a failed run is run again
    assert server.jobs.get(DEP, gone) is not run


def test_only_the_newest_finished_results_are_kept(server, job_app):  # noqa: F811
    from gpubox.ui.job_runs import KEPT

    server.jobs.connect = job_app().connect
    c = client(server)
    ids = []
    for _ in range(KEPT + 2):
        ids.append(post(c, server, f"{PATH}/job", JOB).json()["id"])
        until_ended(c, ids[-1])
    assert [c.get(f"{PATH}/job/{i}").status_code for i in ids] == [404] * 2 + [200] * KEPT


def test_the_submit_is_refused_before_a_job_starts(server, job_app, tmp_path):  # noqa: F811
    """What gpubox invoke --job refuses first, the page refuses first: a body over the cap (413), one that isn't a JSON
    object or whose lists aren't lists (422), a deployment that takes no jobs (400 no-jobs); the app's own refusal of a
    field is its answer, with no job; and a full set of job slots is 429 proxy-busy."""
    from gpubox.invoke import MAX_BODY, PROXY_JOBS

    app = job_app(run_s=2)
    server.jobs.connect = app.connect
    c = client(server)
    assert post(c, server, f"{PATH}/job", {"prompt": "x" * MAX_BODY}).json()["error"]["code"] == "body-too-large"
    r = post(c, server, f"{PATH}/job", [1])
    assert (r.status_code, r.json()["error"]["code"]) == (422, "bad-body")
    r = post(c, server, f"{PATH}/job", {"images": "no"})
    assert (r.status_code, r.json()["error"]["code"]) == (422, "bad-body")
    r = post(c, server, f"{PATH}/job", {"prompt": "x", "bogus": 1})
    assert r.status_code == 400 and "unknown fields" in r.json()["error"]["cause"] and not server.jobs.runs
    ids = []
    for _ in range(PROXY_JOBS):
        r = post(c, server, f"{PATH}/job", JOB)
        assert r.status_code == 202
        ids.append(r.json()["id"])
    busy = post(c, server, f"{PATH}/job", JOB)
    assert (busy.status_code, busy.json()["error"]["code"], busy.headers["retry-after"]) == (429, "proxy-busy", "1")
    assert c.get(f"{PATH}/job/nope").json()["error"]["code"] == "unknown-job"
    ray = catalog.load().contract("custom", "ray", deployment=DEP).to_dict()
    state.atomic_write_json(state.plan_path(DEP), {**(state.last_plan(DEP) or {}), "contract": ray})
    r = post(c, server, f"{PATH}/job", JOB)
    assert (r.status_code, r.json()["error"]["code"]) == (400, "no-jobs")
    assert [until_ended(c, i)["status"] for i in ids] == ["done"] * PROXY_JOBS  # none outlives the app


def test_the_playground_names_the_engine_the_page_switches_on(server):
    assert client(server).get(f"{PATH}/playground").json()["engine"] == "sglang"


def test_a_job_on_sagemaker_meets_the_session_step_first(server):
    """The real connect: no credentials here, so the submit is the session step's error, never a started job."""
    r = post(client(server), server, f"{PATH}/job", JOB)
    assert (r.status_code, r.json()["error"]["code"]) == (403, "no-credentials")
    assert not server.jobs.runs


def test_a_client_that_hangs_up_mid_upload_starts_no_job_and_a_bug_is_a_traceback_id(server, job_app):  # noqa: F811
    """A submit whose body stops short is answered to nobody and starts nothing; a damaged plan.json (a bug the route
    can't name) is 500 internal-error, its traceback on gpubox ui's terminal and never in the answer; and a result asked
    for under a job the server doesn't hold is unknown-job."""
    import socket

    server.jobs.connect = job_app().connect
    c = client(server)
    cookies = "; ".join(f"{k}={v}" for k, v in c.cookies.items())
    head = (
        f"POST {PATH}/job HTTP/1.1\r\nHost: 127.0.0.1:{server.launch.port}\r\n"
        f"Origin: http://127.0.0.1:{server.launch.port}\r\nSec-Fetch-Site: same-origin\r\n"
        f"x-gpubox-csrf: {server.launch.csrf}\r\nCookie: {cookies}\r\n"
        "Content-Type: application/json\r\nContent-Length: 1000\r\nConnection: close\r\n\r\n"
    )
    with socket.create_connection(("127.0.0.1", server.launch.port), timeout=5) as s:
        s.sendall(head.encode() + b'{"prompt": ')
    assert c.get(f"{PATH}/job/x/result").json()["error"]["code"] == "unknown-job"
    assert post(c, server, f"{PATH}/job", JOB).status_code == 202  # the server goes on answering
    state.plan_path(DEP).write_text("{not json", encoding="utf-8")
    r = post(c, server, f"{PATH}/job", JOB)
    assert r.status_code == 500 and r.json()["error"]["code"] == "internal-error", r.text
    assert "traceback" in r.json()["error"]["fix"]
    for run in list(server.jobs.runs.values()):
        until_ended(c, str(run.jid))
