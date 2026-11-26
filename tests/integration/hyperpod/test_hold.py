"""Hands-on spikes (human 2026-10-29: "do spike and check log and do adhoc testing"): the session's cluster, made and
deleted by the frame fixture as every tier's is, held up until `<work>/stop` exists or HOLD_S runs out, so a person
can deploy and inspect by hand. Runs only with GPUBOX_SPIKE_HOLD=1, alone:

    GPUBOX_SPIKE_HOLD=1 GPUBOX_TEST_HYPERPOD=1 GPUBOX_TEST_CLUSTER=auto GPUBOX_AWS_REGION=us-east-1 AWS_REGION=us-east-1 \
        uv run --group dev --group spike pytest -n 0 -m hyperpod tests/integration/hyperpod/test_hold.py -s

It writes `<repo>/.scratch/hold/env.sh` (git-ignored; paths only): source it to run gpubox as the person
and kubectl on the cluster. Then `python -m tests.reaper.reap --verify`."""

from __future__ import annotations

import shlex
import time

import pytest

from tests.harness import testenv

pytestmark = [pytest.mark.network, pytest.mark.hyperpod]

HOLD_S = 3 * 3600  # inside the frame's own 4 h session limit


def test_hold(frame):
    if testenv.get("GPUBOX_SPIKE_HOLD") != "1":
        pytest.skip("a hands-on spike: GPUBOX_SPIKE_HOLD=1")
    out = testenv.REPO / ".scratch" / "hold"
    out.mkdir(parents=True, exist_ok=True)
    env = {
        **{k: v for k, v in frame.env.items() if k.startswith("AWS_")},
        "HOME": str(frame.g.home),
        "KUBECONFIG": str(frame.cluster.kubeconfig),
        "GPUBOX_CTX": frame.cluster.admin_context,
        "HOLD_STOP": str(frame.work / "stop"),
    }
    (out / "env.sh").write_text("".join(f"export {k}={shlex.quote(v)}\n" for k, v in env.items()), encoding="utf-8")
    (out / "env.sh").chmod(0o600)
    end = time.monotonic() + HOLD_S
    while time.monotonic() < end and not (frame.work / "stop").exists():
        time.sleep(20)
