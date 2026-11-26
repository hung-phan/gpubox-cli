"""coverage-finish joins the SGLang GPU run's data only for the adapter it measured (tests/harness/gpu_stamp.py)."""

import hashlib
import json

from tests.harness import gpu_stamp


def test_the_stamp_names_each_adapter_file_by_its_sha256():
    got = gpu_stamp.sources()
    assert sorted(got) == ["__init__.py", "adapter.py", "hook.py"]
    adapter = (gpu_stamp.PACKAGE / "adapter.py").read_bytes()
    assert got["adapter.py"] == hashlib.sha256(adapter).hexdigest()


def test_gpu_data_joins_only_for_the_adapter_it_measured(tmp_path):
    data, stamp, now = (
        tmp_path / "aws-sglang-gpu.coverage",
        tmp_path / "aws-sglang-gpu.sha256.json",
        {"adapter.py": "a"},
    )
    assert gpu_stamp.refusal(now, data, stamp) is None  # no GPU run: nothing to join
    data.write_bytes(b"")
    why = gpu_stamp.refusal(now, data, stamp)  # data with no stamp
    assert why and "adapter.py" in why and "make test-sglang-gpu" in why
    stamp.write_text(json.dumps({"adapter.py": "b"}), encoding="utf-8")
    assert "make test-sglang-gpu" in (gpu_stamp.refusal(now, data, stamp) or "")  # another adapter
    stamp.write_text(json.dumps(now), encoding="utf-8")
    assert gpu_stamp.refusal(now, data, stamp) is None
    assert "hook.py" in (gpu_stamp.refusal({**now, "hook.py": "c"}, data, stamp) or "")  # a file the run didn't stamp
