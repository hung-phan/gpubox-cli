"""An apply in its own process, so a test can signal or SIGKILL it mid-phase: python -m tests.integration.local.apply_child <how>.

`hangup`: it enters one SageMaker phase under gpubox's hang-up handlers (terminal.interrupt_on_hangup, as gpubox
approve installs them), says READY and waits there; whatever ends it goes through Phases and terminal.end_failed
exactly as an apply does. `killed`: it holds the deployment's apply lock as gpubox approve does, writes the events an
approved apply writes (consent succeeded, a phase started), says READY and waits to be SIGKILLed. No AWS call is
made."""

import sys
import time

from gpubox import consent, state, terminal
from gpubox.events import Emitter
from gpubox.phases import Phases, still_billing
from tests.harness.helpers import DEP, PRICE


def hangup() -> None:
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    phases = Phases(em)
    phases.on_failure = lambda err: still_billing(err, PRICE)  # the endpoint exists in this made-up apply
    with terminal.interrupt_on_hangup():
        try:
            with phases.run("model-load"):
                print("READY", flush=True)
                while True:
                    time.sleep(0.05)
        except BaseException as e:
            terminal.end_failed(em, "ready", e)
            raise


def killed() -> None:
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    with consent.ApplyLock(DEP):
        em.emit("plan", "started", {"command": "deploy"})
        em.emit("plan", "succeeded", {"command": "deploy", "plan_hash": "0" * 64, "resources": 12})
        em.emit("consent", "succeeded", {"plan_hash": "0" * 64, "via": "approve"})
        em.emit("stage-weights", "started", {})
        print("READY", flush=True)
        while True:
            time.sleep(0.05)


if __name__ == "__main__":
    {"hangup": hangup, "killed": killed}[sys.argv[1]]()
