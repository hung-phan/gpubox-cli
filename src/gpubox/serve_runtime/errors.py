"""Error bodies per route family (study 4.1 and 6.2): the OpenAI envelope on OpenAI and Cohere routes, TEI's
{"error", "error_type"} on TEI, Hugging Face task, Open Inference and raw routes. The same shapes come from the Ray
runtime, gpubox's proxy and, for TEI and vLLM, the engines themselves."""

from __future__ import annotations

OPENAI_FAMILIES = ("openai", "rerank")
OPENAI_TYPES = {401: "authentication_error", 403: "permission_error", 429: "rate_limit_error"}


def family_of(path: str) -> str:
    """The family of an error answered before a route is known (an unknown route, a bad key)."""
    if path.startswith(("/v1/rerank", "/v2/rerank")):
        return "rerank"
    return "openai" if path.startswith("/v1/") else "tei"


def envelope(
    family: str, status: int, code: str, message: str, param: str | None = None, request_id: str | None = None
) -> dict:
    """The family's error body. `request_id` (gpubox's proxy, Task 8) goes inside OpenAI's error object and at the top
    level of TEI's shape, so a caller can quote it to `gpubox logs --request-id`."""
    rid = {"request_id": request_id} if request_id else {}
    if family in OPENAI_FAMILIES:
        kind = OPENAI_TYPES.get(status, "server_error" if status >= 500 else "invalid_request_error")
        return {"error": {"message": message, "type": kind, "param": param, "code": code, **rid}}
    return {"error": message, "error_type": code, **rid}


class ContractError(Exception):
    """A request the contract refuses, with its status, code and message; `.body(family)` is its error body."""

    def __init__(self, status: int, code: str, message: str, *, param: str | None = None, headers: dict | None = None):
        super().__init__(message)
        self.status, self.code, self.message, self.param = status, code, message, param
        self.headers = dict(headers or {})

    def body(self, family: str) -> dict:
        return envelope(family, self.status, self.code, self.message, self.param)
