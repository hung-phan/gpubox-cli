"""The SageMaker phases' detail against its schema (events.PHASE_DETAIL), offline: what an engine deploy's bundle phase
writes, through the real Phases and Emitter (validate_event before each line); the schema's keys as the type pyrefly
checks every phase's writes against (events.PhaseDetail); and the interfaces doc's list of them. An event the schema
refuses stops the apply with a SchemaError, so a key added on one side only is caught here, not on AWS (the T2 run of
2026-10-15: every vLLM and TEI deploy stopped at `bundle`)."""

import re
from pathlib import Path

import pytest

from gpubox import state
from gpubox.events import PHASE_DETAIL, Emitter, PhaseDetail, read_events, validate_event
from gpubox.ledger import Ledger
from gpubox.phases import Phases
from gpubox.ship import model_dir
from gpubox.targets.sagemaker.apply import BUNDLE_SKIPPED, bundle_phases
from tests.harness.helpers import DEP

REPO = Path(__file__).resolve().parents[2]
INTERFACES = REPO / "docs/specs/2026-10-11-gpubox-interfaces.md"


def test_an_engine_deploys_bundle_phase_passes_the_event_schema(gpubox_home):
    """A vLLM or TEI plan has no bundle request: the deploy still runs one `bundle` phase, which makes no AWS call
    (no session is given) and says why it did nothing. The real emitter validates both events before it writes them."""
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    plan = {"deployment": DEP, "requests": []}  # an engine plan's bundle requests: none
    bundle_phases(Phases(em), plan, [], aws=None, s3=None, ledger=Ledger(state.ledger_path(DEP)), app_dir=None)
    evs = read_events(state.events_path(DEP))
    for e in evs:
        validate_event(e)
    assert [(e["phase"], e["status"], e["detail"]) for e in evs] == [
        ("bundle", "started", {}),
        ("bundle", "succeeded", {"skipped": BUNDLE_SKIPPED}),
    ]


def test_the_phase_detail_type_is_the_schemas_keys():
    """events.PhaseDetail is the type Phases.run yields and every callee returns into a phase's detail, so pyrefly
    checks each key a SageMaker phase writes, on paths only AWS runs; it names the schema's keys, no more and no fewer."""
    assert PhaseDetail.__optional_keys__ == set(PHASE_DETAIL["properties"])


def test_the_interfaces_doc_lists_every_phase_detail_key():
    """Section 4's list of the SageMaker phases' detail keys is events.PHASE_DETAIL's, no more and no fewer."""
    line = next(x for x in INTERFACES.read_text(encoding="utf-8").splitlines() if "**SageMaker phase `detail`**" in x)
    listed = line.split("counts and timings only:", 1)[1].split("(`events.PHASE_DETAIL`)", 1)[0]
    assert set(re.findall(r"`([a-z_]+)`", listed)) == set(PHASE_DETAIL["properties"]), line


def test_a_phase_whose_detail_fails_the_schema_still_ends_with_a_classified_failed_event(gpubox_home):
    """The `succeeded` event is validated when it is written. A detail that fails the schema must not leave a gap
    (started, then nothing): the phase's own terminal `failed` event carries a classified error."""
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    phases = Phases(em)
    raised = None
    try:
        with phases.run("bundle") as out:
            out["not_a_schema_key"] = 1  # pyrefly: ignore[bad-typed-dict-key]  the bad key is the point
    except Exception as e:
        raised = e
    assert raised is not None
    evs = read_events(state.events_path(DEP))
    assert [(e["phase"], e["status"]) for e in evs] == [("bundle", "started"), ("bundle", "failed")]
    err = evs[-1]["error"]
    assert err["code"] and err["class"] and err["cause"] and err["fix"], err
    assert evs[-1]["detail"].get("traceback_id")
    assert getattr(raised, "gpubox_internal", None) is not None  # the CLI's terminal handler writes no second event


@pytest.mark.parametrize("written", [None, 7])
def test_a_model_dir_builds_detail_passes_the_bundle_phase_check(gpubox_home, written):
    """What ModelDir.build returns (detail(): a reused prefix, or one it wrote 7 files to), through the bundle phase's
    real Phases and Emitter, as apply.model_dir_step passes it (out.update). The build itself needs S3, so only T2
    runs it; it returns nothing but detail()'s (the callee scan reads its returns). Its `objects` key stopped the T2
    blank deploy at `bundle` (2026-10-17): any v 3 Ray deploy that builds its model prefix, as a first deploy does."""
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    with Phases(em).run("bundle") as out:
        out.update(model_dir.detail(written))
    evs = read_events(state.events_path(DEP))
    assert [(e["phase"], e["status"], e["detail"]) for e in evs] == [
        ("bundle", "started", {}),
        ("bundle", "succeeded", {"reused": True} if written is None else {"reused": False, "files": written}),
    ]


def test_a_model_less_deploys_stage_weights_phase_passes_the_event_schema():
    from gpubox.events import WEIGHTS_SKIPPED, now_ts

    validate_event(
        {
            "v": 1,
            "ts": now_ts(),
            "deployment": DEP,
            "phase": "stage-weights",
            "status": "succeeded",
            "detail": {"skipped": WEIGHTS_SKIPPED},
        }
    )


def test_a_train_runs_new_phases_take_counts_and_the_type_never_a_name():
    """M1c Task 7: a train apply's stage-dataset and create-training-job phases are SageMaker phases (PHASE_DETAIL):
    counts and the instance type pass, a name in the detail doesn't."""
    from gpubox.events import SchemaError, now_ts

    def event(phase: str, detail: dict) -> dict:
        return {"v": 1, "ts": now_ts(), "deployment": DEP, "phase": phase, "status": "succeeded", "detail": detail}

    validate_event(event("stage-dataset", {"files": 2, "bytes": 10}))
    validate_event(event("create-training-job", {"instance_type": "ml.c5.xlarge"}))
    for phase in ("stage-dataset", "create-training-job"):
        with pytest.raises(SchemaError):
            validate_event(event(phase, {"name": "gpubox-tune-0a1b2c-00000001"}))


def test_a_cluster_steps_progress_event_passes_the_schema_and_reads_as_one_line(gpubox_home):
    """Trial 16: the stack's wait said nothing for 10 to 18 minutes; now a repeated `started` event says where it is."""
    from gpubox.events import render

    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    e = em.emit("apply", "started", {"step": "stack", "stack": "CREATE_IN_PROGRESS", "done": 31, "total": 60})
    validate_event(e)
    assert render(e).endswith("apply                    started  stack  CREATE_IN_PROGRESS, 31 of 60 resources")
    # trial 17: the total grew (38 of 39, then 45), so the line also says the time in and the usual time
    e = em.emit(
        "apply",
        "started",
        {"step": "stack", "stack": "CREATE_IN_PROGRESS", "done": 38, "total": 39, "elapsed_s": 312, "usual_s": 1140},
    )
    validate_event(e)
    assert render(e).endswith("CREATE_IN_PROGRESS, 38 of 39 resources, 312 s in (usually about 19 min)")
    assert render(em.emit("down-delete", "started", {"step": "stack"})).endswith("started  stack")
    with pytest.raises(Exception, match="Additional properties"):
        em.emit("apply", "started", {"step": "stack", "resources": 3})
