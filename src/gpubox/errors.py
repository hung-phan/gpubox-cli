"""Error classes and exit codes (interfaces doc section 2). Provider key patterns are added with the providers (M2)."""

from __future__ import annotations

import re
import secrets

EXIT = {
    "preflight": 10,
    "capacity": 11,
    "container": 12,
    "health": 13,
    "model-load": 14,
    "invoke": 15,
    "teardown": 16,
    "ship": 17,
}
EXIT_INTERNAL, EXIT_USAGE, EXIT_NEEDS_APPROVAL = 1, 2, 3

_TOKENS = [re.compile(r"hf_[A-Za-z0-9_]{30,}"), re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")]
_ASSIGNED = re.compile(
    r"(?i)((?:aws_secret_access_key|secret|token|password|api[_-]?key)[\"']?\s*[:=]\s*[\"']?)[^\s\"',]{8,}"
)


def redact(text: str) -> str:
    for pattern in _TOKENS:
        text = pattern.sub("[redacted]", text)
    return _ASSIGNED.sub(r"\1[redacted]", text)


class GpuboxError(Exception):
    """One failure, reported as one structured event and one exit code."""

    def __init__(self, cls: str, code: str, cause: str, fix: str = "", logs_tail: str = ""):
        if cls not in EXIT:
            raise ValueError(f"unknown error class {cls!r}")
        super().__init__(f"{cls}/{code}: {cause}")
        self.cls, self.code, self.cause, self.fix, self.logs_tail = cls, code, cause, fix, logs_tail
        self.emitted = False  # True once a phase or consent event carries it: no terminal event repeats it

    @property
    def exit_code(self) -> int:
        return EXIT[self.cls]

    def to_dict(self) -> dict:
        return {
            "class": self.cls,
            "code": self.code,
            "cause": redact(self.cause),
            "fix": redact(self.fix),
            "logs_tail": redact(self.logs_tail),
        }


def not_for_cluster(command: str, dep: str) -> GpuboxError:
    """A verb for an app, run on a gpubox-made cluster (M4d ruling 50)."""
    return GpuboxError(
        "preflight",
        "not-for-cluster",
        f"`gpubox {command}` is for an app, and {dep} is a gpubox-made cluster",
        f"gpubox cluster delete -d {dep} deletes it; gpubox deploy --on eks runs an app on it",
    )


def not_for_training(command: str) -> GpuboxError:
    """A verb for an endpoint, run on a training run (here, not in train.py, so cli loads no botocore for it)."""
    msg = f"`{command}` is for an endpoint, and this deployment is a training run"
    return GpuboxError(
        "preflight", "not-for-training", msg, "a training run takes gpubox train run, status, logs, stop and down"
    )


class UsageError(Exception):
    """Bad arguments or an ambiguous deployment (exit 2)."""

    exit_code = EXIT_USAGE


class NeedsApproval(Exception):  # noqa: N818  public name; exit-code vocabulary
    """A consent-gated command ran without a TTY and left a pending plan (exit 3)."""

    exit_code = EXIT_NEEDS_APPROVAL

    def __init__(self, result: dict):
        super().__init__("needs-approval")
        self.result = result


def internal_error(exc: BaseException) -> tuple[str, dict]:
    tb_id = secrets.token_hex(6)
    return tb_id, {
        "class": "internal",
        "code": "internal-error",
        "cause": type(exc).__name__,
        "fix": f"report a bug with traceback ID {tb_id}",
        "logs_tail": "",
    }
