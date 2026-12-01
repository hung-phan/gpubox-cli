import os
import threading
import time

from ray import serve
from starlette.requests import Request
from starlette.responses import JSONResponse

WEIGHTS = os.environ.get("GPUBOX_WEIGHTS", "")
MODEL_ID = os.environ.get("GPUBOX_MODEL_ID", "fastino/gliner2-base-v1")
REVISION = os.environ.get("GPUBOX_REVISION", "f9634218e53580c56edf0de97ca1a7d3f1c2354e")


@serve.deployment(num_replicas=1, ray_actor_options={"num_cpus": 1})
class Gliner2:
    def __init__(self):
        self.model = None
        self.error: str | None = None
        self.t0 = time.time()
        self.loaded_at: float | None = None
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        try:
            time.sleep(float(os.environ.get("GPUBOX_LOAD_DELAY", "0")))  # spike-only: hold the 503 "loading" state
            from gliner2 import GLiNER2

            path = WEIGHTS
            if not path:
                from huggingface_hub import snapshot_download

                path = snapshot_download(MODEL_ID, revision=REVISION)
            self.model = GLiNER2.from_pretrained(path)
            self.loaded_at = time.time()
        except Exception as e:  # surfaced through the 503 body
            self.error = repr(e)

    async def __call__(self, request: Request):
        attrs = request.headers.get("x-amzn-sagemaker-custom-attributes", "")
        body = await request.json()
        if body.get("probe") == "aws":
            return JSONResponse(_aws_probe(body))
        if body.get("probe") == "host":  # spike-only (i): which copy served this request
            import socket

            return JSONResponse({"host": socket.gethostname()})
        if self.model is None:
            return JSONResponse({"error": "loading", "detail": self.error, "custom_attributes": attrs}, status_code=503)
        out = self.model.extract_entities(body["text"], body["labels"], include_confidence=True, include_spans=True)
        entities = [
            {"label": label, "text": e["text"], "start": e["start"], "end": e["end"], "score": e.get("confidence")}
            for label, items in out["entities"].items()
            for e in items
        ]
        return JSONResponse(
            {"entities": entities, "custom_attributes": attrs, "load_seconds": round(self.loaded_at - self.t0, 1)}  # pyrefly: ignore[unsupported-operation]  loaded_at is set right after the model, which was checked above
        )


def _aws_probe(body: dict) -> dict:
    """Spike-only (h): report what the execution role may do from inside the container."""
    res = {}
    try:
        import boto3

        boto3.client("secretsmanager").get_secret_value(SecretId=body["secret_id"])
        res["get_secret_value"] = "allowed"
    except Exception as e:
        res["get_secret_value"] = f"{type(e).__name__}: {str(e)[:200]}"
    try:
        import boto3

        boto3.client("s3").put_object(Bucket=body["bucket"], Key=body["key"], Body=b"x")
        res["put_object"] = "allowed"
    except Exception as e:
        res["put_object"] = f"{type(e).__name__}: {str(e)[:200]}"
    return res


app = Gliner2.bind()
