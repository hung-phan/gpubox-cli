"""How long after a deleted inference component CloudWatch brings its log group back (spike N, 2026-11-19).

`down` deletes the two log groups, then looks again every LOG_POLL_S and deletes any that is back, until none has
come back for LOG_QUIET_S or LOG_RECHECK_S has passed (teardown.recheck_log_groups). On 2026-11-19 the CPU T2 run
showed an inference-component group standing right after a `down` whose own sweep had found nothing, so the group
came back after that window closed. The question this spike answers is which fix is honest:

- a **bounded** return time earns a wider window, with the measured number as its reason;
- an **unbounded** one (returns minutes later, or more than once over a long stretch) means no window can close the
  race, and the contract has to say so instead: `down` removes everything that bills, and an empty log group that
  late delivery brings back is removed the next time gpubox looks.

It measures with raw SageMaker, not gpubox, because the behaviour under test is CloudWatch's. The container is made
to fail its start (a model directory that does not exist), as the T2 that found this did: a start that writes
something and dies is when delivery lags furthest behind.

    GPUBOX_SPIKE=1 GPUBOX_T2=1 uv run --group dev --group spike pytest -n 0 -m aws -rP \
        tests/spike/test_n_log_group_returns.py -s

Then `python -m tests.reaper.reap --verify`.
"""

import contextlib
import json
import time
from pathlib import Path
from typing import Any

import pytest
from botocore.exceptions import ClientError

from tests.reaper import reap
from tests.spike import sm
from tests.spike.perf.common import redact

OUT = Path("docs/spikes/logs/n-recheck.json")
BGE = ("BAAI/bge-small-en-v1.5", "main", ["*.json", "*.safetensors", "*.txt", "1_Pooling/*"])
IC_GROUP = "/aws/sagemaker/InferenceComponents/{ic}"
WATCH_S, POLL_S = 1800, 10  # half an hour, well past LOG_RECHECK_S (300 s), at a finer poll than down's 15 s


def group(logs, name: str) -> dict | None:
    """The log group `name`, or None: its creation time and bytes say whether this is the same group or a new one."""
    found = logs.describe_log_groups(logGroupNamePrefix=name)["logGroups"]
    return next((g for g in found if g["logGroupName"] == name), None)


def endpoint_exists(smc, ep: str) -> bool:
    """DescribeEndpoint: True while it exists (Deleting included), False once SageMaker can't find it (sm.ic_exists'
    shape, for the endpoint)."""
    try:
        smc.describe_endpoint(EndpointName=ep)
        return True
    except ClientError as e:
        if sm.describe_gone(e.response.get("Error", {})):
            return False
        raise


def streams(logs, name: str) -> list[str]:
    try:
        return [s["logStreamName"] for s in logs.describe_log_streams(logGroupName=name)["logStreams"]]
    except ClientError:  # gone between the two calls
        return []


@pytest.mark.aws
def test_n_how_long_an_ic_log_group_keeps_coming_back():
    run = sm.new_run("n")
    result: dict[str, Any] = {"passed": False, "watch_s": WATCH_S, "poll_s": POLL_S, "returns": []}
    logs = run.session.client("logs")
    try:
        weights = sm.stage(run, *BGE)
        model = sm.create_model(
            run,
            "model",
            sm.image("tei-cpu"),
            env={"HF_MODEL_ID": "/opt/ml/model/does-not-exist"},  # the start fails after writing its lines
            data={"S3Uri": weights, "S3DataType": "S3Prefix", "CompressionType": "None"},
        )
        ep = sm.create_endpoint(run, sm.create_endpoint_config(run, sm.CPU_INSTANCE))
        sm.wait_endpoint(run, ep)
        ic = sm.create_ic(run, ep, model, cpus=2, memory_mb=2048, startup_s=600)
        name = IC_GROUP.format(ic=ic)
        # The failed start, then its log group with the container's lines in it: without them there is no late
        # delivery to measure, so this spike asserts it found some.
        deadline = time.time() + 900
        while time.time() < deadline and group(logs, name) is None:
            time.sleep(15)
        made = group(logs, name)
        assert made is not None, f"no log group {name} after a failed start: nothing to measure"
        result["group_made"] = {"creation": made["creationTime"], "bytes": made.get("storedBytes")}
        result["streams"] = streams(logs, name)[:5]
        assert result["streams"], "the log group has no stream: the container wrote nothing"

        # down's order: the IC gone, then the endpoint, then the groups deleted (teardown.apply). A still-Creating IC
        # can refuse its own delete (spike F, docs/spikes/m0/f.json), and then the endpoint's delete takes it, so wait
        # for the start to settle first and record what it settled as.
        smc = run.session.client("sagemaker")
        deadline = time.time() + 900
        while time.time() < deadline:
            status = smc.describe_inference_component(InferenceComponentName=ic)["InferenceComponentStatus"]
            if status != "Creating":
                break
            time.sleep(15)
        result["ic_status_before_delete"] = status
        if status == "Creating":
            smc.delete_endpoint(EndpointName=ep)
            result["ic_gone_s"] = sm.wait_gone(lambda: sm.ic_exists(smc, ic), f"inference component {ic}", 900)
        else:
            result["ic_gone_s"] = sm.drop_ic(run, ic)
            smc.delete_endpoint(EndpointName=ep)
        result["endpoint_gone_s"] = sm.wait_gone(lambda: endpoint_exists(smc, ep), f"endpoint {ep}", 900)
        logs.delete_log_group(logGroupName=name)
        t0 = time.time()
        # Every return recorded, then deleted again, exactly as recheck_log_groups would: `at_s` is seconds from that
        # first delete, so a return past 300 s is one down would have missed.
        while time.time() - t0 < WATCH_S:
            time.sleep(POLL_S)
            if (back := group(logs, name)) is None:
                continue
            result["returns"].append(
                {
                    "at_s": round(time.time() - t0, 1),
                    "creation": back["creationTime"],
                    "bytes": back.get("storedBytes"),
                    "streams": len(streams(logs, name)),
                }
            )
            with contextlib.suppress(ClientError):  # gone again by itself: nothing to delete
                logs.delete_log_group(logGroupName=name)
        last = result["returns"][-1]["at_s"] if result["returns"] else None
        result["last_return_s"], result["returns_n"] = last, len(result["returns"])
        # The spike's own finding, in one line, so the json says what it measured rather than needing a reader.
        result["verdict"] = (
            "no return inside the watch: the window is enough and the T2 saw something rarer"
            if last is None
            else f"bounded: every return inside {last} s, so a window of that plus a margin closes the race"
            if last < WATCH_S - 300
            else "unbounded inside this watch: returns were still coming at the end, so no window closes it"
        )
        result["orphans"] = reap.find(run.session, run.run_id)
        result["passed"] = True
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"[:2000]
        raise
    finally:
        result["leftovers"] = sm.teardown(run)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        # redact: the orphan and leftover records carry ARNs, and no account id goes in the repo
        OUT.write_text(json.dumps(redact(result), indent=2, default=str) + "\n", encoding="utf-8")
        print(f"\nMEASURED log-group-return {json.dumps(result.get('verdict'))}", flush=True)
    assert result["leftovers"] == []
