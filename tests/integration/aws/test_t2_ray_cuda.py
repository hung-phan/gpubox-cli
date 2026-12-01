"""T2: own code on Ray CUDA through gpubox's own path, on ml.p4d.24xlarge (M1b Task 20; every GPU test on p4d, human
2026-11-02, was ml.g6.xlarge). `init --blank --instance-type ml.p4d.24xlarge`, a requirements.txt with one small pure
package (the T1's tabulate), a predict that reports the GPU and the package's version. The plan shows the Ray CUDA image,
the gpu-3-1 AMI, the vendored deps and the isolated network; deploy, invoke (`cuda` true), `down`.

This test pins its type itself (GPUBOX_AWS_LLM_INSTANCE is for the LLM tests) and never retries on another type: on
InsufficientInstanceCapacity it fails with that cause. It holds gpu.lock (aws_gpu) and one instance. Cost: one
ml.p4d.24xlarge (about $37.69/h) for about 20-25 minutes, about $13-16."""

import json

import pytest

from gpubox.card.view import ConsentView
from tests.harness.helpers import BLANK_LOAD, write_function
from tests.integration.aws import t2 as harness

INSTANCE = "ml.p4d.24xlarge"  # every GPU test on p4d (human 2026-11-02; was ml.g6.xlarge)
PKG = "tabulate"  # the T1's (tests/integration/containers/test_t1_vendored.py): small and pure Python
VERSION = "0.9.0"
AMI = "al2-ami-sagemaker-inference-gpu-3-1"
PREDICT = """    import tabulate
    import torch

    return {
        "cuda": torch.cuda.is_available(),
        "device": torch.cuda.get_device_name(0),
        "pkg": tabulate.__version__,
    }"""


def _card(doc: dict) -> str:
    return "\n".join(ConsentView({"plan": doc}, None).summary_lines())


@pytest.mark.aws
@pytest.mark.aws_gpu(reason=f"one {INSTANCE} endpoint; the account's quota for it is 1")
def test_own_code_on_ray_cuda_sees_the_gpu_then_down_leaves_nothing(t2):
    from gpubox.engines import images

    dep, d = t2.init_blank("ray-cuda", instance_type=INSTANCE)
    prefixes: tuple[str, ...] = ()
    try:
        (d / "requirements.txt").write_text(f"{PKG}=={VERSION}\n", encoding="utf-8")
        code = (d / "app" / "deployment.py").read_text()
        code = write_function(write_function(code, "load", BLANK_LOAD), "predict", PREDICT)
        (d / "app" / "deployment.py").write_text(code)
        doc = harness.plan("deploy", d)
        prefixes = harness.blob_prefixes(doc)
        cuda = images.in_region(images.engine("ray-cuda"), harness.REGION)
        assert harness.model_request(doc)["PrimaryContainer"]["Image"] == cuda.uri, cuda.uri
        config = next(r["request"] for r in doc["requests"] if r["kind"] == "endpoint-config")
        variant = config["ProductionVariants"][0]
        assert (variant["InstanceType"], variant["InferenceAmiVersion"]) == (INSTANCE, AMI), variant
        card = _card(doc)
        assert "deps:" in card and "network isolated (no egress)" in card, card
        assert harness.model_request(doc)["EnableNetworkIsolation"] is True
        rc, out = t2.pty("deploy", "--dir", str(d))
        # No retry on another type: a capacity refusal is this test's failure, with its cause
        assert "InsufficientInstanceCapacity" not in out, f"no {INSTANCE} capacity:\n{out[-2000:]}"
        assert rc == 0, out[-2000:]
        r = t2.cli("invoke", "--dir", str(d), "--data", "{}", "--json")
        assert r.returncode == 0, r.stderr.decode()
        body = json.loads(r.stdout)["body"]
        assert body["cuda"] is True and body["pkg"] == VERSION, body
        assert isinstance(body["device"], str) and body["device"], body  # the GPU's name (an A100 on ml.p4d)
        rc, out = t2.pty("down", "--dir", str(d))
        assert rc == 0, out[-2000:]
    finally:
        assert t2.model_dir_left(dep, prefixes) == []
        assert t2.reap(dep) == []
