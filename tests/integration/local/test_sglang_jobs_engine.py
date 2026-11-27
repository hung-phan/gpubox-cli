"""SGLang on Ray Serve's Engine (serve_runtime/sglang_jobs.py) against gpubox's real adapter on 127.0.0.1, with no
SGLang: a node-rank adapter answers ping (its rank serves no SGLang HTTP), so the replica's constructor returns and
its health check passes; a rank-0 one stays loading, so the constructor gives up at its deadline; nothing on the port
is the engine gone. The Engine's S3 half runs in the aws tier (tests/integration/aws/test_t2_sglang_jobs.py)."""

import pytest

from gpubox.serve_runtime import sglang_jobs
from tests.harness.adapter_local import adapter_at, free_port  # noqa: F401  the fixture

NO_S3 = sglang_jobs.Store(None, "b", "jobs/d/")  # nothing here calls S3


def test_the_replica_is_ready_once_the_adapter_answers_ping(adapter_at):  # noqa: F811
    engine = sglang_jobs.Engine(NO_S3, adapter_at(1), ready_s=30)
    assert engine.info["ok"] is True and engine.info["node_rank"] == 1
    engine.healthy()


def test_the_replica_gives_up_while_sglang_loads_and_fails_its_health_check_when_it_goes(adapter_at):  # noqa: F811
    with pytest.raises(RuntimeError, match=r"didn.t load in 3 s.*loading"):
        sglang_jobs.Engine(NO_S3, adapter_at(0), ready_s=3)  # it polls, then gives up
    engine = sglang_jobs.Engine(NO_S3, adapter_at(1), ready_s=30)
    engine.url = f"http://127.0.0.1:{free_port()}"  # the sglang container gone
    assert engine.call({"op": "ping"}, timeout=5) == (
        503,
        {"error": "sglang-error", "message": "SGLang didn't answer: URLError"},
    )
    with pytest.raises(RuntimeError, match="ping answered 503"):
        engine.healthy()
