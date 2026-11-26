"""T2, the M1a exit check through the real CLI: an agent's deploy stops at needs-approval, the human approves it in
gpubox ui (the UI consent path, spec 9.3: a non-TTY deploy, approval through the consent endpoint, the apply and its
events), invoke serves, the deployment page calls it (one generic request editor through the SigV4 proxy) and the code
its script panel writes runs against the live endpoint as the gpubox role (boto3 and the AWS CLI), `stop` is approved
with `gpubox approve` on a TTY, the proxy refuses a call at zero copies, `start` and `down` are approved the same way,
and the verify sweep and receipt pass.
Cost: one ml.c6i.xlarge ($0.204/h) for about 20 minutes, about $0.06 (2026-10-12: 0.28 endpoint hours, $0.057)."""

import ast
import contextlib
import importlib.util
import json
import math
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest

from gpubox import consent, state
from gpubox.events import FLOWS, parse_ts, read_events, validate_doc, validate_event
from gpubox.targets.sagemaker import writer as sm_writer
from gpubox.targets.sagemaker.lifecycle import IDLE_TAIL_CPU
from gpubox.targets.sagemaker.session_policy import role_suffix
from gpubox.ui.consent_routes import APPLIES
from gpubox.ui.playground import ATTRS_HEADER
from gpubox.ui.server import CSRF_HEADER, UiServer
from gpubox.ui.web import PROXIED_CSP
from tests.harness.helpers import gliner2_view
from tests.harness.ui_client import client, post
from tests.integration.aws import t2 as harness

# The `[profile gpubox]` block `gpubox bootstrap print` suggests (it assumes the gpubox role from [aws] profile),
# under a test name: the snippets' profile placeholder is replaced with it.
OPERATOR = "gpubox-test-operator"
HERO_EXAMPLE = gliner2_view()["examples"][0]  # the GLiNER2 fixture's example: the app's [invoke] example
PLACEHOLDER = "gpubox" + role_suffix(harness.REGION)  # gpubox.snippets.PROFILE, by region
# The teardown's wait for an apply still running in the UI's thread (the test failed or was stopped mid-apply):
# long enough for an in-flight write to return, busy retries included (writer.DELETE_DEADLINE_S). The waits that
# follow run to 35 and 60 min deadlines while the endpoint bills, so it isn't waited out: the reaper removes what
# such a wait polls, the apply fails at its next poll (writer.POLL_S), and a second reap takes what it made meanwhile.
APPLY_JOIN_S = sm_writer.DELETE_DEADLINE_S
SETTLE_S = 20 * sm_writer.POLL_S


def check_snippets(code: dict[str, str], dep: str, *, region: str, attrs: str, port: int, account: str) -> None:
    """The script panel's code for the hero (interfaces doc, POST /api/d/<id>/snippets): `python`, `cli` and `sdk` on
    the endpoint through the `gpubox` profile (the block `gpubox bootstrap print` writes, snippets.PROFILE), and from
    the deployed contract the route's own `http` shape on this launch's /r/ (no `openai`: /predict isn't an OpenAI
    route; no `stream`: a Ray app's). None names the account or an ARN. This test's check, and its offline twin's
    (test_t2_expectations), which runs it on a local gpubox ui's /snippets for a deployed custom Ray contract."""
    assert set(code) == {"python", "cli", "sdk", "http"}, code
    for name in ("python", "cli", "sdk"):
        text = code[name]
        assert f"gpubox-{dep}" in text and region in text and attrs in text, text
        assert f"profile {PLACEHOLDER!r}" in text, text  # the gpubox profile, never a profile or account of the run
    assert f'url = "http://127.0.0.1:{port}/r/{dep}/predict"' in code["http"], code["http"]
    for text in code.values():
        assert account not in text and "arn:" not in text, text


def _json_lines(r) -> list[dict]:
    return [json.loads(x) for x in r.stdout.decode().splitlines() if x.strip()]


def _succeeded(dep: str, phase: str) -> list[dict]:
    return [e for e in read_events(state.events_path(dep)) if e["phase"] == phase and e["status"] == "succeeded"]


def _entities(body: bytes) -> list[dict]:
    return json.loads(body)["entities"]


def _same_reply(got: bytes, want: bytes) -> bool:
    """The same reply: the same keys and entities (label, text, span), and the same scores up to float noise (a CPU
    model's last bits may move with memory alignment). Returns whether the bytes were identical too."""
    a, b = json.loads(got), json.loads(want)
    assert set(a) == set(b) == {"entities"}, (a, b)
    span = ("label", "text", "start", "end")
    assert [[e[k] for k in span] for e in a["entities"]] == [[e[k] for k in span] for e in b["entities"]], (a, b)
    scores = zip(a["entities"], b["entities"], strict=True)
    assert all(math.isclose(x["score"], y["score"], rel_tol=1e-5, abs_tol=1e-6) for x, y in scores), (a, b)
    return got.strip() == want.strip()


def _profiled(code: str, old: str, new: str) -> str:
    """The snippet with its profile placeholder swapped, exactly once."""
    assert code.count(old) == 1, code
    return code.replace(old, new)


def _operator_config(t2) -> Path:
    """The AWS config a user's own script runs with: the test profiles (the harness's copy of your AWS config,
    tests/harness/testenv.py aws_config, its credential_process run under the real HOME) and the profile `gpubox bootstrap
    print` suggests, renamed to OPERATOR."""
    r = t2.cli("bootstrap", "print", "--json")
    assert r.returncode == 0, r.stderr.decode()
    block = json.loads(r.stdout)["aws_config_profile"]
    assert block.startswith(f"[profile {PLACEHOLDER}]\n"), block
    assert f"role_arn = arn:aws:iam::{harness.ACCOUNT}:role/gpubox\n" in block, block
    assert f"source_profile = {harness.PROFILE}\n" in block, block
    path = t2.tmp / "operator-aws-config"
    path.write_text(
        t2.config.read_text(encoding="utf-8")
        + "\n"
        + block.replace(f"[profile {PLACEHOLDER}]", f"[profile {OPERATOR}]")
    )
    path.chmod(0o600)
    return path


def _snippet_env(t2, config: Path) -> dict:
    return {**t2.env, "AWS_CONFIG_FILE": str(config), "AWS_PAGER": ""}


def _run_python(t2, code: str, config: Path) -> tuple[dict, bytes]:
    """Run the boto3 snippet as written (a file of its own, as a user saves it), then read its `response` for the
    HTTP status and Content-Type InvokeEndpoint answered with. Returns those and what the snippet printed."""
    work = t2.tmp / "python-snippet"
    work.mkdir()
    script, meta = work / "invoke.py", work / "meta.json"
    script.write_text(code, encoding="utf-8")
    probe = (
        "import json, runpy, sys\n"
        "r = runpy.run_path(sys.argv[1], run_name='__main__')['response']\n"
        "meta = {'status': r['ResponseMetadata']['HTTPStatusCode'], 'content_type': r['ContentType']}\n"
        "open(sys.argv[2], 'w').write(json.dumps(meta))\n"
    )
    r = subprocess.run(
        [sys.executable, "-c", probe, str(script), str(meta)],
        cwd=work,
        env=_snippet_env(t2, config),
        capture_output=True,
        timeout=180,
    )
    assert r.returncode == 0, r.stderr.decode(errors="replace")[-3000:]
    return json.loads(meta.read_text()), r.stdout


def _run_cli(t2, code: str, config: Path) -> tuple[dict, bytes]:
    """Run the AWS CLI snippet in bash. Returns the CLI's own output (the reply's metadata) and response.out."""
    work = t2.tmp / "cli-snippet"
    work.mkdir()
    (work / "invoke.sh").write_text(code, encoding="utf-8")
    bash = shutil.which("bash")
    assert bash is not None
    r = subprocess.run(
        [bash, str(work / "invoke.sh")], cwd=work, env=_snippet_env(t2, config), capture_output=True, timeout=180
    )
    assert r.returncode == 0, r.stderr.decode(errors="replace")[-3000:]
    return json.loads(r.stdout), (work / "response.out").read_bytes()


def _importable(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


def _join(threads: list, timeout_s: float) -> list:
    """Join `threads` within `timeout_s` in all; returns the ones still alive. A second Ctrl-C ends the wait early,
    never the reap that follows."""
    deadline = time.monotonic() + timeout_s
    with contextlib.suppress(KeyboardInterrupt):
        for t in threads:
            t.join(max(0.0, deadline - time.monotonic()))
    return [t for t in threads if t.is_alive()]


def _teardown(t2, dep: str) -> list[str]:
    """Reap only once no apply can still be creating something; returns what went wrong (nothing when all is gone).
    An apply still running after APPLY_JOIN_S is named, reaped under, given SETTLE_S to fail, and reaped again."""
    problems, running = [], [t for t in list(APPLIES) if t.is_alive()]
    if running:
        print(f"\nwaiting up to {APPLY_JOIN_S} s for {[t.name for t in running]} before the reap", file=sys.stderr)
    alive = _join(running, APPLY_JOIN_S)
    left = t2.reap(dep)
    if alive:
        problems.append(
            f"{[t.name for t in alive]} still running after {APPLY_JOIN_S} s, reaped under it: check the account"
        )
        still = _join(alive, SETTLE_S)
        left = t2.reap(dep)  # what it made between the first reap's listing and its own failure
        if still:
            problems.append(f"{[t.name for t in still]} still running {SETTLE_S} s after the reap")
    if left:
        problems.append(f"the reaper left {left}")
    return problems


def _forget_credentials(t2) -> None:
    """The AWS config copies (the harness's and the snippets' operator one) and HOME's ~/.aws, where the AWS CLI and
    botocore cache the role sessions the snippets assumed."""
    for path in (t2.tmp / "operator-aws-config", t2.config):
        path.unlink(missing_ok=True)
    shutil.rmtree(t2.home / ".aws", ignore_errors=True)


@pytest.mark.aws
@pytest.mark.aws_exclusive(
    reason=(
        "the CLI files each plan and gpubox ui or gpubox approve renders it again: the shared hero weights' and "
        "bundle's create or reuse actions are hashed, which another test's stage or down changes between the two "
        "renders (plan-changed, 2026-10-15)"
    ),
)
def test_cli_end_to_end_hero(t2):
    dep, app_dir = t2.init_hero("e2e")
    d, prefixes, srv, timings, notes, passed = str(app_dir), (), None, {}, {}, False
    try:
        p = t2.cli("plan", "--dir", d, "--json")
        assert p.returncode == 0, p.stderr.decode()
        doc = json.loads(p.stdout)
        prefixes = tuple(x["name"].split("/", 3)[3] for x in doc["resources"] if x["kind"] in {"weights", "model-dir"})
        assert len(prefixes) == 2, doc["resources"]
        agent = t2.cli("deploy", "--dir", d, "--json")  # no TTY: the agent's view
        assert agent.returncode == 3, agent.stderr.decode()
        na = _json_lines(agent)[-1]
        assert (na["phase"], na["status"]) == ("result", "needs-approval")
        h = na["detail"]["plan_hash"]
        assert consent.PendingPlan(dep, h).path.exists()
        assert t2.leftovers(dep) == []  # nothing in AWS before the approval

        srv = UiServer(0).start_in_thread()  # the human approves in gpubox ui
        c = client(srv)
        c.timeout = httpx.Timeout(120)
        item = next(x for x in c.get("/api/consent").json()["pending"] if x["plan_hash"] == h)
        assert (item["command"], item["approvable"]) == ("deploy", True)
        assert (item["account"], item["region"]) == (harness.ACCOUNT, harness.REGION)
        since = datetime.now(timezone.utc)
        r = post(c, srv, f"/api/consent/{dep}/{h}", {"approve": True})
        assert r.status_code == 202, r.text
        ready = harness.wait_event(dep, "ready", "succeeded", 2400, since=since)  # the apply runs in the UI's thread
        for t in list(APPLIES):  # it releases the lock and the plan
            t.join(120)
        assert not any(t.is_alive() for t in APPLIES)
        evs = read_events(state.events_path(dep))
        for e in evs:
            validate_event(e)
        done = [e["phase"] for e in evs if e["status"] == "succeeded" and e["phase"] not in {"plan", "state"}]
        assert done == FLOWS["sagemaker-deploy"][1:]  # consent, stage-weights ... ready
        approved = [e for e in evs if e["phase"] == "consent" and e["status"] == "succeeded"]
        assert [e["detail"]["via"] for e in approved] == ["ui"]
        assert not consent.PendingPlan(dep, h).path.exists()  # the approved plan is consumed
        timings["deploy_s"] = round((parse_ts(ready["ts"]) - parse_ts(approved[0]["ts"])).total_seconds(), 1)
        timings["deploy_phases_s"] = {
            e["phase"]: e["detail"]["seconds"] for e in evs if e["status"] == "succeeded" and "seconds" in e["detail"]
        }
        # Task 15: one prefix, the Model's only source; and no IC caches (spike K2).
        smc = t2.admin.client("sagemaker")
        spec = smc.describe_inference_component(InferenceComponentName=f"gpubox-{dep}")["Specification"]
        container = smc.describe_model(ModelName=spec["ModelName"])["PrimaryContainer"]
        assert "AdditionalModelDataSources" not in container, container
        assert not (spec.get("DataCacheConfig") or {}).get("EnableCaching"), spec

        t0 = time.monotonic()
        inv = t2.cli("invoke", "--dir", d, "--data", json.dumps(harness.HERO_BODY), "--json")
        timings["first_invoke_cli_s"] = round(time.monotonic() - t0, 1)
        assert inv.returncode == 0, inv.stderr.decode()
        body = json.loads(inv.stdout)
        validate_doc("invoke", body)
        assert any(e["label"] == "person" and "Ada" in e["text"] for e in body["body"]["entities"]), body
        # Task 18 concern 5: `ms` is InvokeEndpoint and its read, inside the CLI's own wall time (its start-up aside)
        assert isinstance(body.get("ms"), int) and 0 < body["ms"] <= timings["first_invoke_cli_s"] * 1000 + 100, body
        st = t2.cli("status", "--dir", d, "--json")
        assert st.returncode == 0 and json.loads(st.stdout)["state"] == "serving", st.stdout
        logs = t2.cli("logs", "--dir", d, "--since", "30m", "--json")
        lines = _json_lines(logs)
        assert logs.returncode == 0 and lines, logs.stderr.decode()  # pre-flight 7: lines were read
        assert all({"ts", "source", "message"} <= set(x) for x in lines), lines[:3]

        # The deployment page, as the browser loads it: one generic request editor that names no endpoint or IC,
        # prefilled from the app's [invoke] defaults (the GLiNER2 fixture's example), sent through the SigV4 proxy.
        hdr = {
            "origin": f"http://127.0.0.1:{srv.launch.port}",
            CSRF_HEADER: srv.launch.csrf,
            "sec-fetch-site": "same-origin",
        }
        page = c.get(f"/d/{dep}/playground")
        assert page.status_code == 200 and "'nonce-" in page.headers["content-security-policy"]
        assert f"gpubox-{dep}" not in page.text and harness.ACCOUNT not in page.text
        pg = c.get(f"/api/d/{dep}/playground").json()  # the app's [invoke] defaults: what the page fills in
        example, attrs = pg["example"], pg["custom_attributes"]
        assert (pg["content_type"], attrs, json.loads(example)) == ("application/json", "route=/predict", HERO_EXAMPLE)
        t0 = time.monotonic()
        sent = c.post(
            f"/api/d/{dep}/invoke",
            content=example,
            headers={**hdr, "content-type": "application/json", ATTRS_HEADER: attrs},
        )
        timings["proxy_invoke_ms"] = round((time.monotonic() - t0) * 1000)
        assert sent.status_code == 200, sent.text
        ct = sent.headers["content-type"]
        assert ct == body["content_type"]  # InvokeEndpoint's Content-Type, exactly (gpubox invoke --json reports it)
        assert sent.headers["content-security-policy"] == PROXIED_CSP  # a reply is data: opened, it runs nothing
        assert sent.headers["x-content-type-options"] == "nosniff"
        assert any(e["label"] == "person" and "Ada" in e["text"] for e in _entities(sent.content)), sent.text
        # A body input_schema would refuse (Task 12's carry). gpubox no longer checks a body against the app's
        # input_schema (an agent can write it; merge re-review N1, N2), so as JSON it reaches the app, which answers for
        # itself (its reply, or its ModelError); as text/plain the same bytes go through too: the runtime parses only a
        # JSON type into call.doc and the GLiNER2 fixture reads JSON only, so its own predict fails on them, and the
        # app's own error comes back (predict-failed), never gpubox's 415 or 422 (test_serve_runtime and
        # test_gliner2_fixture pin the two sides offline; M1a's template app answered text too).
        loose = json.dumps({**harness.HERO_BODY, "threshold": "0"}).encode()  # the schema wants a number
        as_json = c.post(
            f"/api/d/{dep}/invoke",
            content=loose,
            headers={**hdr, "content-type": "application/json", ATTRS_HEADER: attrs},
        )
        assert as_json.status_code in {200, 502}, as_json.text  # never gpubox's own 422 bad-body
        if as_json.status_code == 502:
            assert as_json.json()["error"]["code"] == "ModelError", as_json.text
        as_text = c.post(
            f"/api/d/{dep}/invoke", content=loose, headers={**hdr, "content-type": "text/plain", ATTRS_HEADER: attrs}
        )
        assert as_text.status_code == 502, as_text.text
        error = as_text.json()["error"]
        assert (error["class"], error["code"]) == ("invoke", "ModelError") and "predict-failed" in error["cause"], error

        # The script panel: code for this deployment and this request, run the way a user runs it, against the live
        # endpoint, as the gpubox role.
        snip = post(
            c,
            srv,
            f"/api/d/{dep}/snippets",
            {"body": example, "content_type": "application/json", "custom_attributes": attrs},
        )
        assert snip.status_code == 200, snip.text
        code = {s["id"]: s["code"] for s in snip.json()["snippets"]}
        check_snippets(code, dep, region=harness.REGION, attrs=attrs, port=srv.launch.port, account=harness.ACCOUNT)
        config = _operator_config(t2)
        python = _profiled(code["python"], f'profile_name="{PLACEHOLDER}"', f'profile_name="{OPERATOR}"')
        t0 = time.monotonic()
        meta, printed = _run_python(t2, python, config)
        timings["python_snippet_s"] = round(time.monotonic() - t0, 1)
        assert meta == {"status": 200, "content_type": ct}, meta
        notes["python_snippet_bytes_identical"] = _same_reply(printed, sent.content)
        cli = _profiled(code["cli"], f"--profile {PLACEHOLDER} ", f"--profile {OPERATOR} ")
        t0 = time.monotonic()
        cli_meta, cli_out = _run_cli(t2, cli, config)
        timings["cli_snippet_s"] = round(time.monotonic() - t0, 1)
        assert cli_meta["ContentType"] == ct, cli_meta  # exit 0: InvokeEndpoint answered 200
        notes["cli_snippet_bytes_identical"] = _same_reply(cli_out, sent.content)
        ast.parse(code["sdk"])  # the SageMaker Python SDK 3 code: parsed, and run only where the SDK is installed
        notes["sdk_snippet"] = "parsed"
        if _importable("sagemaker.core.resources"):
            sdk = _profiled(code["sdk"], f'profile_name="{PLACEHOLDER}"', f'profile_name="{OPERATOR}"')
            work = t2.tmp / "sdk-snippet"
            work.mkdir()
            (work / "invoke.py").write_text(sdk, encoding="utf-8")
            r = subprocess.run(
                [sys.executable, str(work / "invoke.py")],
                cwd=work,
                env=_snippet_env(t2, config),
                capture_output=True,
                timeout=180,
            )
            assert r.returncode == 0, r.stderr.decode(errors="replace")[-3000:]
            notes["sdk_snippet"] = f"ran, bytes identical: {_same_reply(r.stdout, sent.content)}"

        t0 = time.monotonic()
        code_, out = t2.pty("stop", "--dir", d)  # filed, then the human types yes in gpubox approve
        timings["stop_cli_s"] = round(time.monotonic() - t0, 1)
        assert code_ == 0 and "0 copies now" in out, out[-3000:]
        timings["stop_phase_s"] = _succeeded(dep, "stop")[-1]["detail"].get("seconds")
        # The stop result's instance_release_s (M0 (b): 761 s from 0 copies to 0 instances), as the TTY says it.
        release = re.search(r"its instance goes in about ([0-9.]+) min", out)
        idle = IDLE_TAIL_CPU["to_zero_instances_s"] - IDLE_TAIL_CPU["to_zero_copies_s"]
        assert release is not None and release[1] == f"{idle / 60:.1f}", out[-3000:]
        st = t2.cli("status", "--dir", d, "--json")
        assert st.returncode == 0 and json.loads(st.stdout)["state"] == "scaled-to-zero", st.stdout
        cold = c.post(f"/api/d/{dep}/invoke", json=harness.HERO_BODY, headers=hdr)
        assert cold.status_code == 409 and cold.json()["error"]["code"] == "zero-copies", cold.text

        t0 = time.monotonic()
        code_, out = t2.pty("start", "--dir", d)
        timings["start_cli_s"] = round(time.monotonic() - t0, 1)
        assert code_ == 0 and "1 copy now" in out, out[-3000:]
        timings["start_phase_s"] = _succeeded(dep, "start")[-1]["detail"].get("seconds")
        warm = c.post(f"/api/d/{dep}/invoke", json=harness.HERO_BODY, headers=hdr)  # no header: [invoke]'s route=
        assert warm.status_code == 200, warm.text
        assert (warm.headers["content-type"], warm.headers["content-security-policy"]) == (ct, PROXIED_CSP)
        assert any(e["label"] == "person" for e in warm.json()["entities"]), warm.text
        srv.stop()
        srv = None

        plan_down = t2.cli("down", "--plan", "--dir", d, "--json")
        assert plan_down.returncode == 0 and json.loads(plan_down.stdout)["command"] == "down", plan_down.stderr
        t0 = time.monotonic()
        code_, out = t2.pty("down", "--dir", d)
        timings["down_cli_s"] = round(time.monotonic() - t0, 1)
        assert code_ == 0 and "is down" in out, out[-3000:]
        rec = json.loads(state.receipt_path(dep).read_text())
        assert rec["leftovers"] == [] and rec["usd_upper_bound"] > 0, rec
        # Task 9's carry: SageMaker's lineage entities are one warning, a count with no names or ARNs.
        assert {w["code"] for w in rec["warnings"]} <= {"sagemaker-lineage"} and len(rec["warnings"]) <= 1, rec
        assert all("arn:" not in w["message"] for w in rec["warnings"]), rec["warnings"]
        assert out.count("warning sagemaker-lineage") == len(rec["warnings"]), out[-3000:]
        ev = t2.cli("events", "--dir", d, "--json")
        assert ev.returncode == 0, ev.stderr.decode()
        for e in _json_lines(ev):
            validate_event(e)
        # The verify sweep's view: nothing `down` should remove still stands (the tagging index lags a delete, and
        # the lineage entities outlive `down` by design; the reaper below takes them).
        assert t2.standing(dep, harness.gone_prefixes(prefixes, rec)) == []
        notes["receipt"] = {k: rec[k] for k in ("endpoint_hours", "usd_upper_bound")}
        notes["receipt"]["warnings"] = [w["message"] for w in rec["warnings"]]
        passed = True
    finally:
        print(f"\nTIMINGS {json.dumps(timings)}\nNOTES {json.dumps(notes)}")
        if srv is not None:
            srv.stop()  # uvicorn only: an apply it started runs on in APPLIES, which _teardown waits for
        try:
            problems = _teardown(t2, dep)
        except Exception as e:  # never in place of the test's own failure
            if passed:
                raise
            problems = [f"the teardown raised {e!r}"]
        finally:
            _forget_credentials(t2)
        if problems and passed:
            pytest.fail("teardown: " + "; ".join(problems))
        if problems:  # the test's own failure propagates unmasked; this goes with it in the captured stderr
            print(f"\nTEARDOWN after the failure, check the account: {'; '.join(problems)}", file=sys.stderr)
