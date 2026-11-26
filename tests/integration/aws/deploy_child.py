"""One approved deploy in its own process, so a test can SIGKILL it mid-apply: python -m tests.integration.aws.deploy_child <dir>.
With a plan file, `... deploy_child <dir> <plan.json>`, it applies that plan instead (a deploy, or a down's teardown),
as its test checked it: the layout benchmark's two fixtures apply side by side, each in its own process (gpubox's
applies aren't tested in one process's threads). It approves the way the approve_plan fixture does
(tests/conftest.py): consent.py in-process, no gpubox command. Its last line is its result: {"ok": true}, or a
GpuboxError's code and cause."""

import json
import sys
from pathlib import Path

from gpubox import consent, targets
from gpubox.errors import GpuboxError
from tests.integration.aws import t2 as harness


def main(app_dir: Path, plan_file: Path | None = None) -> None:
    doc = json.loads(plan_file.read_text(encoding="utf-8")) if plan_file else harness.plan("deploy", app_dir)
    consent.write_pending(doc)
    approval = consent.PendingPlan(doc["deployment"], doc["plan_hash"]).approve(via="fixture")
    sm = targets.get("sagemaker")
    try:
        (sm.teardown if doc["command"] == "down" else sm.apply)(doc, approval, harness.emitter(doc["deployment"]))
    except GpuboxError as e:
        print(json.dumps({"code": e.code, "cause": e.cause}), flush=True)
        raise SystemExit(1) from e
    print(json.dumps({"ok": True}), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
