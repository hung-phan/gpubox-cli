"""T2 ($0, creates nothing): a bundle upload that S3 refuses for a reason other than "already there" is class `ship`,
never adopted as reused."""

import pytest

from gpubox.errors import GpuboxError
from gpubox.ship.bundle import build, upload
from tests.integration.aws import t2 as harness


@pytest.mark.aws
def test_an_upload_to_a_bucket_that_is_not_there_is_a_ship_error(t2):
    run = harness.run_id("t2be")
    a = harness.operator(run)
    app = t2.tmp / "app"
    app.mkdir()
    (app / "main.py").write_text("print('hi')\n", encoding="utf-8")
    b = build(app)
    try:
        with pytest.raises(GpuboxError) as e:
            upload(a.client("s3"), f"gpubox-no-such-bucket-{run}", b, f"spike/{run}/{b.key}")
        assert e.value.cls == "ship"
        assert e.value.code in {"NoSuchBucket", "AccessDenied"}  # S3 answers either for a name nobody here owns
    finally:
        assert t2.reap(run) == []
