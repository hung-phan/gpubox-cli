"""The checks `gpubox invoke --job` and gpubox ui's page share before a job starts (invoke.jobs)."""

import json

import pytest

from gpubox.errors import GpuboxError
from gpubox.invoke.jobs import job_doc, require_jobs


def test_a_job_body_is_a_json_object_with_lists_for_its_files():
    assert job_doc(b'{"prompt": "a fox", "images": []}') == {"prompt": "a fox", "images": []}
    assert job_doc(b'{"id": "j1"}') == {"id": "j1"}
    for bad in (b"[1]", b'{"videos": "x"}', b'{"audios": null}'):
        with pytest.raises(GpuboxError) as e:
            job_doc(bad)
        assert e.value.code == "bad-body"
    with pytest.raises(GpuboxError) as e:
        job_doc(json.dumps({"prompt": "x" * 7_000_000}).encode())
    assert e.value.code == "body-too-large"


def test_only_an_sglang_deployment_takes_jobs():
    require_jobs("d-0a1b2c", "sglang")
    for engine in ("vllm", "ray", None):
        with pytest.raises(GpuboxError, match="doesn't take jobs") as e:
            require_jobs("d-0a1b2c", engine)
        assert (e.value.cls, e.value.code, e.value.fix) == ("invoke", "no-jobs", "drop --job")
