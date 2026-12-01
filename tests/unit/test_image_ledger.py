"""An own image's record (spec 3.3, Task 13): the apply writes `image` from DescribeModel, the receipt lists it and does
not delete it. Which Models carry an own image is pure: the lock's engine images are gpubox's, anything else is the
user's."""

import pytest

from gpubox.engines import images
from gpubox.ledger import Ledger, LedgerError
from gpubox.targets.sagemaker import own_image as oi, receipt
from tests.unit.test_ledger import HEADER
from tests.unit.test_own_image import D1, URI

OWN = oi.parse(URI).registry + "/gpubox/my-server@" + D1


def model(name, image, action="create"):
    return {
        "kind": "model",
        "name": name,
        "action": action,
        "api": "sagemaker:CreateModel",
        "request": {"PrimaryContainer": {"Image": image}},
    }


def test_own_image_models_are_the_ones_whose_image_the_lock_does_not_name():
    ours = images.engine("ray-cpu").uri
    reqs = [
        model("gpubox-a", OWN),
        model("gpubox-b", ours),
        model("gpubox-c", OWN, "none"),
        {"kind": "endpoint", "name": "gpubox-e", "action": "create", "request": {}},
    ]
    assert [(r["name"], img) for r, img in oi.own_models(reqs)] == [("gpubox-a", OWN), ("gpubox-c", OWN)]


def test_the_ledger_keeps_an_image_per_model(tmp_path):
    led = Ledger(tmp_path / "l")
    led.append("header", **HEADER)
    led.append("image", model="gpubox-a", image=OWN)
    led.append("image", model="gpubox-a", image=OWN)  # a resume writes it again: one entry
    assert led.replay().images == {"gpubox-a": OWN}
    with pytest.raises(LedgerError, match="image needs"):
        led.append("image", model="gpubox-a")


def test_a_resume_reads_no_model_whose_image_the_ledger_has(tmp_path):
    from gpubox.targets.sagemaker.writer import LedgeredWriter

    led = Ledger(tmp_path / "l")
    led.append("header", **HEADER)
    led.append("image", model="gpubox-a", image=OWN)
    LedgeredWriter(None, led).record_images([model("gpubox-a", OWN)])  # no DescribeModel: `aws` is never touched
    assert led.replay().images == {"gpubox-a": OWN}


def test_the_receipt_lists_the_image_and_says_gpubox_does_not_delete_it(tmp_path):
    led = Ledger(tmp_path / "l")
    led.append("header", **HEADER)
    led.append("image", model="gpubox-a", image=OWN)
    r = receipt.compute("dep", led.records(), "unknown", instance_type=None)
    assert r["images"] == [
        {"model": "gpubox-a", "image": OWN, "note": "gpubox doesn't delete images: ECR storage is $0.10 per GB-month"}
    ]
    assert receipt.compute("dep", [], "unknown", instance_type=None)["images"] == []
