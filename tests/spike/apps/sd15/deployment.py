import io
import os

from ray import serve
from starlette.requests import Request
from starlette.responses import Response

WEIGHTS = os.environ.get("GPUBOX_WEIGHTS", "/opt/ml/additional-model-data-sources/weights")


@serve.deployment(num_replicas=1, ray_actor_options={"num_gpus": 1})
class SD15:
    def __init__(self):
        import torch
        from diffusers import StableDiffusionPipeline

        self.pipe = StableDiffusionPipeline.from_pretrained(WEIGHTS, torch_dtype=torch.float16, variant="fp16").to(
            "cuda"
        )

    async def __call__(self, request: Request):
        body = await request.json()
        img = self.pipe(body["inputs"], num_inference_steps=int(body.get("steps", 20))).images[0]
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return Response(buf.getvalue(), media_type="image/png")


app = SD15.bind()
