"""T1: a Hub HTTP error that is neither not-found nor gated, from the real Hugging Face Hub. A revision far past the
Hub's URL limit gets 414 Request-URI Too Large, every time: a client error, so gpubox doesn't retry it."""

import time

import pytest

from gpubox.detect.hub import fetch
from gpubox.errors import GpuboxError

pytestmark = pytest.mark.network

MODEL = "BAAI/bge-small-en-v1.5"


def test_a_client_error_from_the_hub_is_hub_unavailable_without_retries():
    started = time.monotonic()
    with pytest.raises(GpuboxError) as e:
        fetch(MODEL, "a" * 20000)
    elapsed = time.monotonic() - started
    assert (e.value.cls, e.value.exit_code, e.value.code) == ("preflight", 10, "hub-unavailable")
    assert e.value.cause == f"the Hugging Face Hub failed for {MODEL} (414)"
    assert e.value.fix == "the Hub answers HTTP 414, which a retry won't change: check the model ID and revision"
    assert elapsed < 3.0  # retrying the three tries would sleep 1 s, then 2 s, first


def test_a_listed_file_the_hub_doesnt_serve_names_the_status_and_isnt_retried():
    """Final review F4: configs reads a file the same model_info listed; a 4xx for it is no network problem, so it is
    hub-unavailable (hub.fetch's code) with the status, at once."""
    from dataclasses import replace

    from gpubox.detect.configs import _download

    meta = fetch(MODEL)
    started = time.monotonic()
    with pytest.raises(GpuboxError) as e:
        _download(replace(meta, files=(*meta.files, ("nope-missing.json", 10))), "nope-missing.json")
    assert time.monotonic() - started < 3.0
    assert (e.value.cls, e.value.code) == ("preflight", "hub-unavailable")
    assert e.value.fix.startswith("the Hub answers HTTP 404, which a retry won't change: the Hub listed it at ")
