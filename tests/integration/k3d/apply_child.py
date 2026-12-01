"""An approved EKS deploy in its own process, so a test can SIGKILL it mid-apply: python -m
tests.integration.k3d.apply_child <plan.json>. It approves the plan as the approve_plan fixture does and applies it as
gpubox approve does (EksTarget.apply); HOME and KUBECONFIG are the parent test's."""

import json
import sys
from pathlib import Path

from gpubox import consent, state, targets
from gpubox.events import Emitter

if __name__ == "__main__":
    doc = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    consent.write_pending(doc)
    approval = consent.PendingPlan(doc["deployment"], doc["plan_hash"]).approve(via="fixture")
    em = Emitter(doc["deployment"], path=state.events_path(doc["deployment"]), json_out=False, echo=False)
    targets.get("eks").apply(doc, approval, em)
