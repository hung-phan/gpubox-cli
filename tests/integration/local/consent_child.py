"""Runs the real consent gate on whatever stdin it gets: python -m tests.integration.local.consent_child [plan.json]
(the sample plan, or the plan document in that file). The gate never prompts (R10): it files the plan and exits 3."""

import json
import sys
from pathlib import Path

from gpubox import consent, state
from gpubox.errors import GpuboxError, NeedsApproval
from gpubox.events import Emitter
from tests.harness.helpers import DEP, sample_doc

doc = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")) if len(sys.argv) > 1 else sample_doc()
em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
try:
    consent.gate(doc, emitter=em)
except NeedsApproval as n:
    print("NEEDS", json.dumps(n.result), flush=True)
    sys.exit(n.exit_code)
except GpuboxError as e:
    print("REFUSED", e.code, flush=True)
    sys.exit(e.exit_code)
