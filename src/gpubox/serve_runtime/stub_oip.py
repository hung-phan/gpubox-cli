"""The Open Inference Protocol V2 contract (study 3, "Tensor"): the metadata route answers from the app's settings;
inference is the app's own (501 until app/deployment.py writes it), with the request validated against the vendored
inference_request schema by the runtime."""

from __future__ import annotations


def load(weights: str, settings: dict, gpus: int = 0):
    return None


def predict(model, call, settings: dict):
    if call.route.shape == "oip.metadata":
        return {"name": settings["deployment"], "versions": [], "platform": "gpubox-ray", "inputs": [], "outputs": []}
    raise NotImplementedError("inference isn't written yet: write predict in app/deployment.py")
