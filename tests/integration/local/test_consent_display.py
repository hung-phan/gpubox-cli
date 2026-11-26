"""Test 10.1-14 (R-X5, R-T8): for every request kind, and a plan with 200 bundle files and 50 env vars, the (action,
resource) pairs `gpubox approve` prints and the consent page serves equal P.requests; cost and any delete are in
the first lines; "+N more" carries the full list; one plan shows at a time (oldest first). P6 salvage T2: both render
the plan themselves (a stand-in target that plans offline, tests/harness/stand_in.py), and both put the header line above the
card."""

import re

import pytest

from gpubox import targets
from gpubox.card import view as card_view
from gpubox.card.view import ConsentView
from gpubox.targets.sagemaker import render
from gpubox.ui.server import UiServer
from tests.harness.helpers import BLANK, DEP
from tests.harness.stand_in import PlannedTarget, file_plan
from tests.integration.local.test_approve import PLANNED_CHILD, _approve_on_pty, planned
from tests.integration.local.test_ui import client
from tests.unit.test_rolling_render import V2, serving, surged

KINDS = [
    "weights",
    "bundle",
    "model",
    "endpoint-config",
    "endpoint",
    "inference-component",
    "scalable-target",
    "scaling-policy",
    "alarm",
    "scheduled-action",
    "log-group",
]
RESOURCE_LINE = re.compile(r"^    (create|delete|update|none)\s+\S+\s+(\S+)\Z")  # \Z: `$` passes a trailing newline


def _requests(dep=DEP) -> list[dict]:
    files = [f"app/f{i:03d}.py" for i in range(200)]
    reqs = []
    for k in KINDS:
        req = {}
        if k == "bundle":
            req = {"Sha256": "a" * 64, "Files": files, "FileSha256": dict.fromkeys(files, "1")}
        if k == "model":
            env = {f"E{i}": "v" for i in range(50)}
            req = {"PrimaryContainer": {"Image": "img@sha256:" + "c" * 64, "Environment": env}}
        reqs.append({"kind": k, "name": f"gpubox-{dep}-{k}", "action": "create", "request": req})
    reqs.append({"kind": "inference-component", "name": f"gpubox-{dep}-old", "action": "delete", "request": {}})
    return reqs


def test_the_terminal_and_the_page_list_exactly_the_requests(gpubox_home, tmp_path):
    fields = {"requests": _requests()}
    rec, fields_file = planned(gpubox_home, tmp_path, **fields)
    doc = rec["plan"]
    want = [(r["action"], r["name"]) for r in doc["requests"]]
    answers = [(b'Type "yes"', b"maybe\n")]
    _, out = _approve_on_pty(gpubox_home, answers, str(fields_file), "approve", module=PLANNED_CHILD)
    lines = out.replace("\r", "").splitlines()
    printed = [(m[1], m[2]) for line in lines if (m := RESOURCE_LINE.match(line))]
    assert sorted(printed) == sorted(want)
    assert lines[0] == card_view.HEADER_LINE  # the header line first, then the card: cost and deletes first
    head = "\n".join(lines[:6])
    assert "cost:" in head and "deletes:   1" in head
    targets.register(PlannedTarget(**fields))
    srv = UiServer(0).start_in_thread()
    try:
        items = client(srv).get("/api/consent").json()["pending"]
        sections = items[0]["card"]["sections"]  # re-review N-2: the names in the card only
        assert "view" not in items[0]
        resources = next(s for s in sections if s["line"] == "  resources:")
        printed = [(m[1], m[2]) for line in resources["items"] if (m := RESOURCE_LINE.match(line))]
        assert printed == want and resources["more"] == len(want) - 10  # the page shows 10, then "+N more"
        runs = next(s for s in sections if s["line"].startswith("  runs:"))
        assert runs["more"] == 40
        code = next(s for s in sections if s["line"].startswith("  code:"))
        assert "200 files" in code["line"]
        deletes = next(s for s in sections if s["line"].startswith("  deletes:"))
        assert deletes["items"] == [f"    (delete) inference-component gpubox-{DEP}-old"]
        # One formatter: the page's card, every list expanded, is what `gpubox approve` printed, line for line
        whole = ConsentView({"plan": doc}, None)
        card = [x for s in sections for x in (s["line"], *s["items"])]
        assert card == whole.summary_lines()
        start = lines.index(card[0])
        assert lines[start - 1] == card_view.HEADER_LINE and lines[start : start + len(card)] == card
        # Task 17 review I-1: after 200 files and 50 env vars, the cost and the deletes again, right above the prompt
        prompt = next(i for i, x in enumerate(lines) if x.startswith('Type "yes"'))
        assert lines[prompt - 1] == items[0]["card"]["recap"] == whole.recap()
        assert (
            lines[prompt - 1].startswith("  approve:   ml.c6i.xlarge at $0.204/h")
            and "; 1 delete; plan " in lines[prompt - 1]
        )
        assert card_view.HEADER_LINE in client(srv).get("/approve").text  # the page's header line, above its card
    finally:
        srv.stop()
        targets.unregister("sagemaker")


def test_the_page_lists_the_oldest_plan_first(gpubox_home):
    other = "other-0a1b2c"
    targets.register(PlannedTarget())
    srv = UiServer(0).start_in_thread()
    try:
        for dep in (DEP, other):
            file_plan(dep=dep)
        items = client(srv).get("/api/consent").json()["pending"]
        assert [i["deployment"] for i in items] == [DEP, other]
    finally:
        srv.stop()
        targets.unregister("sagemaker")


# A rolling plan's real requests (Task 17A's render): its hold, update, rollback and release steps, so the card's hold
# note is the update's, never start's (review R2-4). The default PlannedTarget requests have no steps.
ROLLING_REQUESTS = render.reconcile(surged(V2, instance_ceiling=2), serving(surged()), wake=BLANK.wake, can_roll=True)
# a recreate on the live endpoint: a first deploy's card has no update line (trial 2026-11-03)
RECREATE_REQUESTS = render.reconcile(surged(V2, instance_ceiling=2), serving(surged()), wake=BLANK.wake, can_roll=False)
UPDATES = {
    "rolling": (
        {"update": "rolling", "update_extra_min": 16, "update_extra_usd": 0.05},
        {"code": "update-rolling", "message": "this update keeps the deployment serving"},
        ("an update keeps it serving while a copy runs (a second instance for about 16 min, about $0.05, an estimate)"),
        ROLLING_REQUESTS,
    ),
    "recreate": (
        {"update": "recreate", "update_reason": "quota"},
        {"code": "update-downtime", "message": "this update recreates the inference component"},
        "doesn't roll back (the quota has no room for a second instance)",
        RECREATE_REQUESTS,
    ),
}


@pytest.mark.parametrize("how", sorted(UPDATES))
def test_an_update_plan_says_on_the_terminal_how_its_update_goes(gpubox_home, tmp_path, how):
    """Task 17A in a real pty: `gpubox approve` prints the update's warning and the update line, the
    same lines ConsentView.summary_lines builds."""
    update, warning, words, requests = UPDATES[how]
    availability = {
        "copies": 1,
        "instances": 1,
        "scale_to_zero": True,
        "cold_start_min": 7,
        "update_down_min": 4,
        **update,
    }
    engine = {
        "family": "ray",
        "version": "2.59.0",
        "accelerator": "cpu",
        "network": "isolated",
        "availability": availability,
    }
    more = {"requests": requests} if requests else {}  # PlannedTarget plans these (fields.json: plain JSON)
    rec, fields_file = planned(gpubox_home, tmp_path, warnings=[warning], engine=engine, **more)
    _, out = _approve_on_pty(
        gpubox_home, [(b'Type "yes"', b"maybe\n")], str(fields_file), "approve", module=PLANNED_CHILD
    )
    lines = out.replace("\r", "").splitlines()
    card = ConsentView({"plan": rec["plan"]}, None).summary_lines()
    assert all(x in lines for x in card)  # the card as printed, line for line
    assert [x for x in card if x.strip().startswith("update:") and words in x], card
    assert [x for x in card if warning["code"] in x and warning["message"] in x], card
    # an update's hold note, only with its steps: through the idle tail after it (human, 2026-10-17)
    held = [x for x in card if "update in place" in x and "after the deploy is done (the idle tail)" in x]
    assert bool(held) is (how == "rolling"), card
    assert not [x for x in card if "start holds one copy" in x], card


def test_the_page_card_prices_the_hold_and_each_idle_after_burst(gpubox_home):
    """keep-warm Task 5 fix round: the page's card (/api/consent) carries the hold's length and price, idle_after's
    burst price and the window that still ends it, and its recap counts the hold inside the window's figure."""
    from gpubox.targets.sagemaker.lifecycle import idle_tail_for

    reqs = render.lifecycle_requests(DEP, "start", has_target=True, per_instance=1, min_copies=0, max_copies=1)
    fields = {
        "requests": reqs,
        "hold_s": 3 * 3600,
        "idle_after_s": 3600,
        "wake": "start",
        "warm_s": 4 * 3600,
        "idle_tail": idle_tail_for("ml.c6i.xlarge", 3600),
    }
    targets.register(PlannedTarget(**fields))
    srv = UiServer(0).start_in_thread()
    try:
        file_plan()
        card = client(srv).get("/api/consent").json()["pending"][0]["card"]
        lines = [x for s in card["sections"] for x in (s["line"], *s["items"])]
        text = "\n".join(lines)
        assert "until 3h after the deploy is done (your hold), about $" in text, text
        assert "then it scales to zero once it has had no calls for 1h" in text
        assert "each burst of calls bills about $" in text and "for the 1h after the last call" in text
        assert "the warm window (4h) still ends it" in text
        assert "(the 3h hold included)" in card["recap"] and "hold about" not in card["recap"]
    finally:
        srv.stop()
        targets.unregister("sagemaker")
