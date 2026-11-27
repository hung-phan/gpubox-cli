"""The oip-v2 contract's fixture app (task-endpoints study 6.5): y = 2x + 1 on one FP32 tensor, no model."""

import os
from pathlib import Path

from gpubox_serve import stub_oip as stub
from gpubox_serve.ingress import Runtime
from ray import serve

APP = Path(__file__).resolve().parent
SETTINGS = {
    "task": "oip-v2",
    "pipeline_task": "",
    "deployment": os.environ.get("GPUBOX_DEPLOYMENT", "dep"),
    "max_time_s": 55,
}


def load(weights):
    return None


def predict(model, call):
    if call.route.shape == "oip.metadata":
        return stub.predict(model, call, SETTINGS)
    x = call.doc["inputs"][0]
    y = [2 * v + 1 for v in x["data"]]
    return {
        "model_name": SETTINGS["deployment"],
        "outputs": [{"name": "y", "shape": x["shape"], "datatype": "FP32", "data": y}],
    }


@serve.deployment(max_ongoing_requests=16)
class App:
    def __init__(self):
        self.runtime = Runtime.from_app(APP, load=load, predict=predict)

    async def __call__(self, request):
        return await self.runtime.handle(request)


app = App.bind()
