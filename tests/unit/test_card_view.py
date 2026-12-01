"""Design 5.5: what the person approves, as one pure view for the page and `gpubox approve`."""

import copy
import json
import re

import pytest

from gpubox import plan
from gpubox.card import cost as card_cost, lines as card_text, view as card_view
from gpubox.card.view import LIST_HEAD, ConsentView, raw_text
from gpubox.config import TargetName
from gpubox.plan import public_view
from gpubox.targets.sagemaker import card as sm_card
from gpubox.targets.sagemaker.lifecycle import IDLE_TAIL_CPU  # the product's tail: a test reads it, never re-types it
from tests.harness.helpers import DEP, HERO_SMOKE, PLANTS, TRAIN_PLAN, printable, sample_doc

BUNDLE = {
    "kind": "bundle",
    "name": "s3://b/bundles/" + "a" * 64 + ".tar.gz",
    "action": "create",
    "request": {
        "Sha256": "a" * 64,
        "Files": ["app/a.py", "app/b.py"],
        "FileSha256": {"app/a.py": "1", "app/b.py": "2"},
    },
}
DELETE = {"kind": "inference-component", "name": f"gpubox-{DEP}", "action": "delete", "request": {}}
MODEL = {
    "kind": "model",
    "name": f"gpubox-{DEP}-0a1b2c3d",
    "action": "create",
    "request": {
        "PrimaryContainer": {
            "Image": "123.dkr.ecr/x@sha256:" + "b" * 64,
            "Environment": {f"K{i}": "v" for i in range(50)},
        }
    },
}


def _rec(doc, **kw):
    return {"plan": doc, "plan_hash": doc["plan_hash"], **kw}


def _view(doc, last=None, **kw):
    return ConsentView(_rec(doc), last, **kw)


def test_cost_and_deletes_come_first():
    doc = sample_doc(requests=[BUNDLE, MODEL, DELETE])
    doc.update(warm_s=14400, wake="start", idle_tail=IDLE_TAIL_CPU)
    v = _view(doc)
    first = v.view["first"]
    assert first["cost"]["warm"] == "4h" and first["cost"]["usd_per_hour"] == 0.204
    # Task 17 review M-3: the window counts from the apply's end, so the figure adds the time before it (the measured
    # time to the first 200: create or wake, load, the smoke request), then the window, then the release tail
    wake_cpu = card_cost.WAKE_S["cpu"]  # a figure the product carries: read it, never re-type it
    release = IDLE_TAIL_CPU["to_zero_instances_s"] - IDLE_TAIL_CPU["to_zero_copies_s"]  # the instance release
    assert first["cost"]["about_usd"] == round(0.204 * (wake_cpu + 14400 + release) / 3600, 2)
    assert first["cost"]["first_200_s"] == wake_cpu
    gpu = {**doc, "instance_type": "ml.g6.xlarge"}
    assert _view(gpu).view["first"]["cost"]["about_usd"] == round(
        0.204 * (card_cost.WAKE_S["gpu"] + 14400 + release) / 3600, 2
    )
    assert first["cost"]["per_wake_usd"] is None  # wake = "start": invoke can't wake it
    assert first["deletes"] == [{"action": "delete", "kind": "inference-component", "name": f"gpubox-{DEP}"}]
    lines = v.summary_lines()
    assert "cost" in lines[1] and "delete" in lines[2]
    # Re-review N-3: a measurement is no bound, so the card says "about", and on what it rests
    about = first["cost"]["about_usd"]
    assert lines[1].endswith(
        f"; warm window 4h; this approval costs about ${about} (the measured {wake_cpu / 60:.0f} min to the first "
        "200, then the window, then the release; a slower start costs more)"
    ), lines[1]
    assert not any("at most" in x for x in lines)


def test_traffic_wake_says_what_a_wake_and_a_month_cost():
    doc = sample_doc()
    doc.update(warm_s=None, wake="traffic", idle_tail=IDLE_TAIL_CPU)
    c = _view(doc).view["first"]["cost"]
    assert c["per_wake_usd"] == round(
        0.204 * (card_cost.WAKE_S["cpu"] + IDLE_TAIL_CPU["to_zero_instances_s"]) / 3600, 2
    )
    assert c["per_month_usd"] == round(0.204 * 730, 2) and c["warm"] == "none"


def test_the_card_shows_the_chosen_wake_and_the_most_it_can_cost():
    """P6 salvage Q4 (the human, 2026-10-15: "Skill asks in chat"): the skill asks "Will others call this?" before a
    deployment's first plan and sets gpubox.toml from the answer. The card the person approves (card_view.card_lines:
    gpubox approve's and the page's) says which wake that is and the most it can cost. Yes is `wake = "traffic"` with
    `warm = "none"`: per wake, and per month if it's called all the time, which is the most, since a deployment holds
    one copy on one instance at most (render.MAX_COPIES). No is `wake = "start"` with its window: this approval's
    figure, "about", since the time to the first 200 is a measurement, not a bound (re-review N-3)."""
    from gpubox.targets.sagemaker import render

    assert render.MAX_COPIES == 1  # what makes "a month if it's called all the time" the most a month can cost
    yes = sample_doc()
    yes.update(wake="traffic", warm_s=None, idle_tail=TAIL)
    lines, recap_line = card_view.card_lines(yes, None)
    c = _view(yes).view["first"]["cost"]
    wake = sm_card.wake_line(yes)
    assert wake is not None and wake.startswith("wake: traffic: ") and f"  {wake}" in lines
    month = f"${c['per_month_usd']}/month if it's called all the time"
    assert f"  wake cost: about ${c['per_wake_usd']} a wake, {month}" in lines, lines
    assert f"up to {month}" in recap_line
    no = sample_doc()
    no.update(wake="start", warm_s=14400, idle_tail=TAIL)
    lines, recap_line = card_view.card_lines(no, None)
    about = _view(no).view["first"]["cost"]["about_usd"]
    wake = sm_card.wake_line(no)
    assert wake is not None and wake.startswith("wake: start: ") and f"  {wake}" in lines
    cost = [x for x in lines if x.startswith("  cost:")]  # found by its label, wherever the card puts it (review N4)
    assert len(cost) == 1 and cost[0].endswith("a slower start costs more)"), cost
    assert f"this approval costs about ${about}" in cost[0] and "at most" not in cost[0]
    assert f"about ${about}" in recap_line and not any("wake cost" in x for x in lines)


def test_idle_off_says_what_a_month_costs_while_deployed():
    """R142, design 3.6 item 4: idle = "off" is an always-warm copy the person approved (no window, warm_s None with
    wake start, which Task 6 allows only for idle off): consent says "$X/month while deployed"."""
    doc = sample_doc()
    doc.update(warm_s=None, wake="start", idle_tail=None)
    v = _view(doc)
    c = v.view["first"]["cost"]
    assert c["always_on"] is True and c["per_month_usd"] == round(0.204 * 730, 2) and c["about_usd"] is None
    assert c["per_wake_usd"] is None
    assert any(f"${c['per_month_usd']}/month while deployed" in line for line in v.summary_lines())
    # Task 17 review M-5: with traffic wake too, an always-warm copy never reaches 0, so nothing wakes: no wake cost
    traffic = _view({**doc, "wake": "traffic", "idle": "off"})
    t = traffic.view["first"]["cost"]
    assert (t["always_on"], t["per_wake_usd"], t["per_month_usd"]) == (True, None, round(0.204 * 730, 2))
    assert not any("wake cost" in line for line in traffic.summary_lines())


def test_the_bundle_diff_is_against_the_last_deployed_plan():
    last = sample_doc(
        requests=[
            {
                **BUNDLE,
                "request": {
                    **BUNDLE["request"],
                    "Files": ["app/a.py", "app/old.py"],
                    "FileSha256": {"app/a.py": "0", "app/old.py": "9"},
                },
            }
        ]
    )
    v = _view(sample_doc(requests=[BUNDLE]), last)
    assert v.view["code"]["diff"] == {"added": ["app/b.py"], "changed": ["app/a.py"], "removed": ["app/old.py"]}


def test_long_lists_show_a_head_and_the_rest():
    v = _view(sample_doc(requests=[MODEL]))
    env = v.view["runs"]["env"]
    assert len(env["shown"]) == LIST_HEAD and env["more"] == 50 - LIST_HEAD and len(env["all"]) == 50
    assert v.view["runs"]["image"].endswith("b" * 64)


def test_project_strings_are_escaped_and_the_plan_hash_is_there():
    """The view names the plan by its hash (the page's and gpubox approve's header), and a project's file name is
    escaped; the view carries no binding or boundary keys (P6 salvage: R65)."""
    rlo = chr(0x202E)
    bad = {
        **BUNDLE,
        "request": {**BUNDLE["request"], "Files": [f"app/{rlo}gpj.py"], "FileSha256": {f"app/{rlo}gpj.py": "1"}},
    }
    doc = sample_doc(requests=[bad])
    v = _view(doc)
    assert v.view["code"]["diff"]["added"] == ["app/\\u{202E}gpj.py"]
    assert v.view["plan"] == {"plan_hash": doc["plan_hash"], "plan_hash12": doc["plan_hash"][:12]}
    # `engine`: a deploy's task, engine and sizing lines (EngineCard.lines; none for this plan, which has none)
    assert (
        set(v.view) == {"first", "changes", "where", "runs", "code", "engine", "resources", "plan"}
        and v.view["engine"] == []
    )
    assert all(rlo not in line for line in v.summary_lines())


def test_every_request_is_listed_by_full_name():
    doc = sample_doc(requests=[BUNDLE, MODEL, DELETE])
    v = _view(doc)
    assert [(r["action"], r["name"]) for r in v.view["resources"]["all"]] == [
        (r["action"], r["name"]) for r in doc["requests"]
    ]


# Task 17's carries, beyond the brief's tests above.

WARNINGS = [{"code": "redeploy-outage", "message": "the inference component is recreated, so requests fail"}]
TAIL = IDLE_TAIL_CPU


def test_the_notes_are_the_cards_own_lines():
    """C14 and Task 16's carry: what the card says about the idle tail, the wake and its window, a start's hold, the
    smoke request and every warning, the view carries as consent's own line functions say it, and both surfaces
    print those lines (card_view.card_lines, the one formatter gpubox approve and the page share)."""
    doc = sample_doc(smoke=HERO_SMOKE, warnings=WARNINGS)
    doc.update(wake="start", warm_s=14400, idle_tail=TAIL)
    v = _view(doc)
    want = [
        sm_card.idle_line(doc),
        sm_card.wake_line(doc),
        card_text.smoke_line(doc),
        card_text.warning_line(WARNINGS[0]),
    ]
    assert v.view["first"]["notes"] == want and None not in want
    lines, recap_line = card_view.card_lines(doc, None)
    assert all(f"  {note}" in lines for note in want), lines
    assert lines[1:] == v.summary_lines() and recap_line.startswith("  approve:   ")
    steps = [{"kind": "scalable-target", "name": "t", "action": "update", "step": "hold"}]
    start = {**sample_doc(command="start"), "resources": steps, "requests": steps}
    assert sm_card.hold_line(start) in _view(start).view["first"]["notes"]


@pytest.mark.parametrize("holds", [True, False])
def test_the_wake_start_line_follows_s5s_committed_evidence(monkeypatch, holds):
    """C14: the S5-failed line when WAKE_START_HOLDS_AT_ZERO is False, as the card says it since Task 16."""
    from gpubox.targets.sagemaker import render

    monkeypatch.setattr(render, "WAKE_START_HOLDS_AT_ZERO", holds)
    doc = sample_doc()
    doc.update(wake="start", warm_s=14400)
    text = "\n".join(_view(doc).summary_lines())
    assert ("a call at 0 copies gets 400 and wakes nothing" in text) is holds
    assert ("inside its window, a call can bring a copy back; the window still ends it" in text) is (not holds)
    assert sm_card.wake_line(doc) in _view(doc).view["first"]["notes"]


def test_the_window_line_and_its_cost_cap_follow_the_window_gate(monkeypatch):
    """Task 16 left the wake and warm-window line to this view: with S4's gate off (WINDOW_ENABLED False) no window is
    put, so neither the line nor a cost cap promises one."""
    from gpubox.targets.sagemaker import render

    doc = sample_doc()
    doc.update(wake="start", warm_s=14400, idle_tail=TAIL)
    on = _view(doc)
    assert on.view["first"]["cost"]["about_usd"] is not None and on.view["first"]["cost"]["windowed"] is True
    assert "warm window 4h, from the end of its smoke request" in "\n".join(on.summary_lines())
    monkeypatch.setattr(render, "WINDOW_ENABLED", False)
    off = _view(doc)
    assert off.view["first"]["cost"]["about_usd"] is None and off.view["first"]["cost"]["windowed"] is False
    text = "\n".join(off.summary_lines())
    assert "no warm window: nothing scales it in on a schedule" in text and "costs about" not in text


def test_a_stop_says_nothing_about_a_window_or_a_month():
    """Only a deploy or a start warms a copy: a stop's own None window is no always-on copy."""
    stop = sample_doc(command="stop")
    stop.update(wake="start", warm_s=None)
    c = _view(stop).view["first"]["cost"]
    assert (c["always_on"], c["per_month_usd"], c["about_usd"], c["per_wake_usd"]) == (
        False,
        None,
        None,
        None,
    )
    assert "warm window" not in _view(stop).summary_lines()[1]


def test_every_project_string_is_escaped_everywhere_it_shows():
    """N6, R-T9: every string the project, the Hub or the app chose (the model, its revision and template, the app
    dir, a file name, the environment, the image, a warning, an EKS context and namespace) is escaped once in the
    view, so what the page and `gpubox approve` print is printable ASCII. The raw requests are kept for what reads
    them, and shown as text that is printable ASCII too."""
    plants = "".join(PLANTS.values())
    bundle = {
        **BUNDLE,
        "request": {"Sha256": "a" * 64, "Files": [f"app/{plants}.py"], "FileSha256": {f"app/{plants}.py": "1"}},
    }
    model = {**MODEL, "request": {"PrimaryContainer": {"Image": f"img{plants}", "Environment": {f"K{plants}": plants}}}}
    weights = {"kind": "weights", "name": "s3://b/weights/x/", "action": "create", "request": {"Files": [plants]}}
    doc = sample_doc(requests=[bundle, model, weights], warnings=[{"code": f"c{plants}", "message": plants}])
    doc.update(model=f"org/m{plants}", revision=plants, template=plants, app_dir=f"/w/{plants}", region=plants)
    last = {**sample_doc(), "model": plants, "instance_type": plants}
    eks = {**doc, "target": "eks", "context": plants, "namespace": plants, "cluster_arn": plants}
    del eks["account"]
    for d in (doc, eks):
        v = _view(d, last)
        lines = v.summary_lines()
        assert all(printable(line, newlines=False) for line in lines), lines
        assert printable(json.dumps(v.card(), ensure_ascii=False)), v.card()
        assert printable(raw_text(d)) and "\\u{202E}" in raw_text(d)
        assert printable(json.dumps(v.view, ensure_ascii=False))
    eks_lines = _view(eks).summary_lines()
    assert any(line.startswith("  where:     context ") for line in eks_lines)


def test_the_eks_card_shows_the_cluster_server():
    eks = {
        **sample_doc(),
        "target": "eks",
        "context": "c",
        "namespace": "n",
        "cluster_arn": "cl",
        "cluster_server": "https://api.example:443",
        "cluster_ca_sha256": "ab" * 32,
    }
    del eks["account"]
    assert any("cluster cl at https://api.example:443, namespace n" in x for x in _view(eks).summary_lines())
    hp = {**eks, "hyperpod_arn": "arn:aws:sagemaker:us-east-1:123456789012:cluster/abcdefghijkl"}
    assert any("namespace n, HyperPod cluster abcdefghijkl" in x for x in _view(hp).summary_lines())
    s3 = {**eks, "account": "123456789012"}  # S3 mode: the bundle bucket's account rides along
    assert any("cluster cl at https://api.example:443, namespace n" in x for x in _view(s3).summary_lines())


def test_a_long_value_with_spaces_shows_its_start_its_end_and_its_length():
    """I-1 (as card_text._header keeps a header short): a long value with a space shows its start, its end and its
    length, with no run of spaces left in it. A value with no space is shown whole, so two long names that differ at
    their ends never look the same."""
    forged = "x" * 70 + "  plan:      0123456789ab approved by you"
    model = {**MODEL, "request": {"PrimaryContainer": {"Image": "img", "Environment": {"K": forged}}}}
    long_name = "app/" + "a" * 200 + ".py"
    bundle = {**BUNDLE, "request": {"Sha256": "a" * 64, "Files": [long_name], "FileSha256": {long_name: "1"}}}
    v = _view(sample_doc(requests=[model, bundle]))
    assert v.view["runs"]["env"]["all"] == [f"K={'x' * 32}...0123456789ab approved by you ({len(forged)} characters)"]
    assert v.view["code"]["diff"]["added"] == [long_name]


# A card label at the start of a row a terminal wrapped to: two spaces (or a tab), a word, a colon (`  cost:`).
FORGED = re.compile(r"(?: {2}|\t)[a-z][a-z ]*:")
FAKE = "cost: ml.g6.xlarge at $0.98/h"  # the row a project would like the person to read
WIDTHS = range(20, 241)


def _pad(n: int) -> str:
    """Project text that shows as exactly `n` characters, half of them or more from backslashes (each shows as two),
    so it fits under a value's cut for twice as many columns."""
    return "\\" * (n // 2) + "a" * (n % 2)


def _project_doc(*, image="img", env=None, files=None, weights=None, smoke=None, warnings=None, **fields) -> dict:
    """A plan whose project-controlled fields are these: the model's image and environment, the bundle's and the
    weights' file names, the smoke headers (gpubox.toml's [invoke]), the warnings, and any plan field (template,
    model, revision, app dir)."""
    model = {**MODEL, "request": {"PrimaryContainer": {"Image": image, "Environment": env or {"K": "v"}}}}
    names = files or ["app/a.py"]
    bundle = {**BUNDLE, "request": {"Sha256": "a" * 64, "Files": names, "FileSha256": dict.fromkeys(names, "1")}}
    reqs = [bundle, model]
    if weights:
        reqs.append({"kind": "weights", "name": "s3://b/w", "action": "create", "request": {"Files": weights}})
    doc = sample_doc(requests=reqs, smoke=smoke, warnings=warnings)
    doc.update(fields)
    return doc


def _smoke(**headers) -> dict:
    return _project_doc(smoke={"content_type": "a", **headers, "body_base64": ""})


# Each project-controlled field, with what lays it out next to the card's own spaces: (build(pad), offset), where
# `pad` is project text before the fake row on its line (so the project picks the column) and `offset` is how far
# before FAKE the forged row's two spaces start. "after" vectors put the value's own edge space next to the card's
# literal one.
VECTORS = {
    "smoke content type": (lambda pad: (_smoke(content_type=pad + "  " + FAKE), None), 2),
    "smoke accept after the content type": (lambda pad: (_smoke(content_type=pad, accept=" " + FAKE), None), 2),
    "smoke custom attributes after the accept": (
        lambda pad: (_smoke(accept=pad, custom_attributes=" " + FAKE), None),
        2,
    ),
    "template change, two steps": (
        lambda pad: (_project_doc(template=" " + FAKE), _project_doc(template=pad)),
        2,
    ),
    "template change, one step": (
        lambda pad: (_project_doc(template=pad + "  " + FAKE), _project_doc(template="")),
        2,
    ),
    "model change": (lambda pad: (_project_doc(model=" " + FAKE), _project_doc(model=pad)), 2),
    "model on the runs line": (lambda pad: (_project_doc(model=pad + "  " + FAKE), None), 2),
    "revision's edge before ` on `": (lambda pad: (_project_doc(model=pad, revision="r ", image=FAKE), None), 5),
    "image after ` on `": (lambda pad: (_project_doc(model=pad, image=" " + FAKE), None), 2),
    "app dir after `app `": (lambda _: (_project_doc(app_dir=" " + FAKE), None), 2),  # nothing chosen before it
    "app dir": (lambda pad: (_project_doc(app_dir="/h/" + pad + "  " + FAKE), None), 2),
    "environment value": (lambda pad: (_project_doc(env={"K": pad + "  " + FAKE}), None), 2),
    "bundle file": (lambda pad: (_project_doc(files=["app/" + pad + "  " + FAKE]), None), 2),
    "weights file": (lambda pad: (_project_doc(weights=[pad + "  " + FAKE]), None), 2),
    "warning message after its code": (
        lambda pad: (_project_doc(warnings=[{"code": pad, "message": " " + FAKE}]), None),
        2,
    ),
    "warning message": (
        lambda pad: (_project_doc(warnings=[{"code": "c", "message": pad + "  " + FAKE}]), None),
        2,
    ),
}


def _card_lines(doc: dict, last: dict | None) -> list[str]:

    v = _view(doc, last)
    return [*v.summary_lines(), v.recap()]


@pytest.mark.parametrize("vector", VECTORS)
def test_no_project_field_wraps_to_a_card_label_at_any_width(vector):
    """Task 17 re-review N-1: for each project-controlled field (and the two-step route through the last approved
    plan's template), every card line `gpubox approve` prints, the recap included, hard-wrapped at every width from 20
    to 240 columns, never wraps to a row that starts with two spaces (or a tab) and a card label: only the card's own
    rows start that way. The project's padding aims the fake row at the wrap (the value's leading space next to the
    card's own, `accept  cost: ...`, its trailing one, `r  on ...`, or a run inside it), and lands it there wherever
    the pad reaches. Not everywhere (re-review 2, N2-4): the smoke accept and custom-attributes pads are cut
    (HEADER_SHOWN) past about 172 and 193 columns, and nothing project-chosen comes before the app dir after `app `,
    so that vector is at the wrap only at 28 and 56 columns. test_every_card_row_holds_no_raw_run_after_its_label
    closes the property at every width: it checks the rows themselves."""
    build, offset = VECTORS[vector]
    doc, last = build(_pad(1))
    line = next(x for x in _card_lines(doc, last) if FAKE in x)
    start = line.index(FAKE) - offset  # where the fake row's two spaces begin, with a pad of one character
    for width in WIDTHS:
        doc, last = build(_pad(1 + (-start) % width))  # the pad that puts them at a multiple of the width
        for x in _card_lines(doc, last):
            for i in range(width, len(x), width):
                assert not FORGED.match(x[i : i + width]), (vector, width, x[i : i + width])


# gpubox's own start of a card row: the header, a label and its padding, an item's indent and marker (a resource
# row's columns are gpubox's padding too), or at least a row's two-space indent (a note's own words follow it).
OWN = re.compile(
    r"gpubox \S+ \S+$|  [a-z][a-z ]*: *|    (?:[-+~] |env |\(delete\) |(?:create|update|delete|none) +\S+ +)?|  "
)


def test_every_card_row_holds_no_raw_run_after_its_label():
    """Task 17 re-review N-1, where each row is composed: after gpubox's own start of the row, its text holds no raw
    run of two spaces and no raw tab, whatever met there: values with spaces at their edges or a run inside one. The
    recap too."""
    vectors = [build(_pad(7))[0] for build, _ in VECTORS.values()]
    last = _project_doc(template="t  ", model=" m ")
    for doc in vectors:
        v = _view(doc, last)
        for row in [*v.summary_lines(), v.recap()]:
            own = OWN.match(row)
            rest = row[own.end() :] if own else row
            assert "  " not in rest and "\t" not in rest, row


def test_the_recap_says_the_cost_the_deletes_and_the_plan_in_one_line():
    """I-1: cost and deletes come first, furthest from the prompt once every list printed; the recap says them again
    as the last line before gpubox approve's prompt (and beside Approve on the page)."""
    doc = sample_doc(requests=[BUNDLE, MODEL, DELETE])
    doc.update(warm_s=14400, wake="start", idle_tail=TAIL)
    v = _view(doc)
    about = v.view["first"]["cost"]["about_usd"]  # re-review N-3: an estimate, as the cost line says it
    assert (
        v.recap() == f"  approve:   ml.c6i.xlarge at $0.204/h, about ${about}; 1 delete; plan {doc['plan_hash'][:12]}"
    )
    assert v.card()["recap"] == v.recap()
    month = {**sample_doc(), "warm_s": None, "wake": "start", "idle": "off"}
    assert ", $148.92/month while deployed; 0 deletes; plan " in _view(month).recap()
    traffic = {**sample_doc(), "warm_s": None, "wake": "traffic"}
    assert ", up to $148.92/month if it's called all the time; 0 deletes;" in _view(traffic).recap()
    unknown = {**sample_doc(command="stop"), "price_per_hour": "unknown"}
    assert _view(unknown).recap().startswith("  approve:   ml.c6i.xlarge at $/h unknown; 0 deletes; plan ")


def test_the_code_says_what_it_is_compared_with():
    """What changes against what's deployed (5.5): nothing deployed yet (every file new); the deployed bundle (by each
    file's sha256); one recorded before per-file hashes (by name only: none is called changed); or no file list on
    record (plan.json holds a stop or start, which carry no bundle), when it lists the bundle's files and claims no diff."""
    new = sample_doc(requests=[BUNDLE])
    first = _view(new)
    assert (first.view["code"]["against"], first.view["code"]["diff"]["added"]) == ("nothing", ["app/a.py", "app/b.py"])
    old = {**BUNDLE, "request": {"Sha256": "c" * 64, "Files": ["app/a.py", "app/gone.py"]}}
    names = _view(new, sample_doc(requests=[old])).view["code"]
    assert names["against"] == "names"
    assert names["diff"] == {"added": ["app/b.py"], "changed": [], "removed": ["app/gone.py"]}
    same = _view(new, sample_doc(requests=[{**old, "request": {"Sha256": "a" * 64, "Files": ["app/a.py"]}}])).view[
        "code"
    ]
    assert same["against"] == "deployed" and same["diff"] == {"added": [], "changed": [], "removed": []}
    unknown = _view(new, sample_doc(command="stop"))
    assert unknown.view["code"]["against"] == "unknown" and unknown.view["code"]["diff"]["added"] == []
    assert unknown.view["code"]["listed"]["all"] == ["app/a.py", "app/b.py"]
    text = "\n".join(unknown.summary_lines())
    assert "no deployed file list to compare it with" in text and "    app/b.py" in text
    gone = _view(new, sample_doc(command="down")).view["code"]
    assert gone["against"] == "nothing"
    # Task 17 review M-6: after deploy -> stop -> start, plan.json holds the start, but the last deploy's bundle
    # request (state.last_deploy, apply.record_deployed) still says what runs, so the next deploy's card diffs its code
    kept_req = {**BUNDLE["request"], "FileSha256": {"app/a.py": "1", "app/b.py": "9"}}
    kept = {"v": 1, "requests": [{**BUNDLE, "request": kept_req}]}
    start = sample_doc(command="start")
    after = _view(new, start, deployed=kept).view["code"]
    assert after["against"] == "deployed" and after["diff"] == {
        "added": [],
        "changed": ["app/b.py"],
        "removed": [],
    }
    down = sample_doc(command="down")
    assert _view(new, down, deployed=kept).view["code"]["against"] == "nothing"
    bare = _view(new, start, deployed={"v": 1, "requests": []})
    assert bare.view["code"]["against"] == "unknown"  # a deploy with no bundle on record: still nothing to compare with


def test_changes_compare_with_what_is_deployed():
    last = sample_doc()
    last.update(wake="start", warm_s=14400)
    new = {**sample_doc(instance_type="ml.g6.xlarge"), "wake": "traffic", "warm_s": 3600}
    got = {x["field"]: (x["from"], x["to"]) for x in _view(new, last).view["changes"]}
    assert got == {
        "instance_type": ("ml.c6i.xlarge", "ml.g6.xlarge"),
        "wake": ("start", "traffic"),
        "warm": ("4h", "1h"),
    }
    assert "  change:    warm: 4h -> 1h (against gpubox's record on this machine)" in _view(new, last).summary_lines()
    after_stop = {**sample_doc(command="stop"), "wake": "start", "warm_s": None}  # a stop warms nothing: no window
    assert [x["field"] for x in _view(new, after_stop).view["changes"]] == ["instance_type"]


def test_the_card_is_the_summary_with_its_long_lists_cut():
    """One formatter (ConsentView.card): the page shows each section's line and its first LIST_HEAD items behind
    "+N more", `gpubox approve` every item, so the two print the same lines. No banner: the plan's hash heads
    it (R65)."""
    doc = sample_doc(requests=[MODEL, BUNDLE, DELETE])
    v = _view(doc)
    c = v.card()
    assert set(c) == {"sections", "recap"}
    assert [x for s in c["sections"] for x in (s["line"], *s["items"])] == v.summary_lines()
    env = next(s for s in c["sections"] if s["line"].startswith("  runs:"))
    assert (len(env["items"]), env["more"]) == (50, 50 - LIST_HEAD)
    deletes = next(s for s in c["sections"] if s["line"].startswith("  deletes:"))
    assert deletes["first"] and deletes["more"] == 0  # every delete shows, first


def test_the_runs_line_says_the_model_its_commit_and_the_hub_link():
    doc = sample_doc(requests=[MODEL])
    r = _view(doc).view["runs"]
    assert r["hub_link"] == f"https://huggingface.co/fastino/gliner2-base-v1/commit/{doc['revision']}"
    assert r["network"] == "open"
    planted = {**doc, "model": "org/x y"}  # not a Hub ID: no link is made from it
    assert _view(planted).view["runs"]["hub_link"] is None
    assert _view({**doc, "model": "_org/x"}).view["runs"]["hub_link"]  # audit core.6: config's rule (ids.MODEL_ID_RE)
    stop = _view(sample_doc(command="stop")).view["runs"]
    assert (stop["image"], stop["network"]) == (None, None)  # a stop runs nothing new


def test_an_odd_stored_window_still_shows():
    """A window gpubox can't show in whole minutes shows in seconds (as sm_card.wake_line does), never a crash."""
    v = _view({**sample_doc(), "warm_s": 61})
    assert v.view["first"]["cost"]["warm"] == "61 s"


def test_a_bedrock_card_says_its_token_rates_and_no_cap():
    """M2a Task 5 (B6, P11): a Bedrock plan's card and recap say its per-1K token rates as plain decimals (never
    7e-05), or per-token spend at an unknown rate, and the profile it creates; never a $/h. The plan --json document
    carries token_price (events.PLAN_DOC_SCHEMA)."""
    from gpubox.config import AppConfig
    from gpubox.events import SchemaError, validate_doc
    from gpubox.targets.base import TargetPlan
    from gpubox.targets.bedrock import target as bt

    app = AppConfig(
        deployment="vendor-model-a1b2c3",
        app="vendor-model",
        model="vendor.model-a-v1:0",
        revision="",
        template="",
        target=TargetName.BEDROCK,
        region="us-east-1",
        task="chat",
    )
    src = "arn:aws:bedrock:us-east-1::foundation-model/vendor.model-a-v1:0"
    rates = {"input_per_1k": 0.00007, "output_per_1k": 0.0003, "source": "AWS Pricing API", "as_of": "2026-09-15"}

    def card(token_price) -> tuple[list[str], str]:
        tp = TargetPlan(
            target_fields={"account": "123456789012", "region": "us-east-1"},
            requests=bt.requests_for(app, source=src, live=False, deployed_model=""),
            instance_type=None,
            price_per_hour="unknown",
            idle_tail="unknown",
            smoke=bt.smoke(),
            token_price=token_price,
        )
        doc = plan.build_plan(command="deploy", app=app, revision_sha="", tp=tp)
        validate_doc("plan", plan.public_view(doc))
        return card_view.card_lines(doc, None)

    lines, recap = card(rates)
    rate = "$0.00007/1K input, $0.0003/1K output tokens (AWS Pricing API, 2026-09-15)"
    assert f"  bedrock:   per-token spend, no cap: {rate}" in lines
    assert "    create  inference-profile        gpubox-vendor-model-a1b2c3" in lines
    assert recap.startswith(f"  approve:   Bedrock on demand at {rate}; per-token spend, no cap; 0 deletes"), recap
    unknown, unknown_recap = card("unknown")
    assert "  bedrock:   per-token spend, no cap (rate unknown)" in unknown
    every = (*lines, recap, *unknown, unknown_recap)
    assert not any("$/h" in x or "7e-05" in x for x in every)
    with pytest.raises(SchemaError, match="token_price"):
        validate_doc(
            "plan",
            {
                "v": 1,
                "deployment": "vendor-model-a1b2c3",
                "command": "deploy",
                "target": "bedrock",
                "token_price": {"input_per_1k": "0.00007"},
                "error": {},
            },
        )


def test_value_shown_is_the_cards_header_cap():
    from gpubox.card.cost import VALUE_SHOWN

    assert VALUE_SHOWN == card_text.HEADER_SHOWN


def test_card_lines_print_the_fresh_plan_under_the_header_line():
    """P6 salvage T2: card_lines takes the plan the approving process rendered (never a record), puts the header line
    first, and shows the inputs that render took from the record: the app dir, the region and the instance type."""
    doc = sample_doc(requests=[BUNDLE])
    doc.update(app_dir="/work/hero")
    lines, recap_line = card_view.card_lines(doc, None)
    assert (
        card_view.HEADER_LINE == "Your coding agent runs as you. Consent is a check it agrees to respect, not a lock."
    )
    assert lines[0] == card_view.HEADER_LINE and lines[1] == f"gpubox deploy {DEP}"
    assert lines[1:] == _view(doc).summary_lines() and recap_line.startswith("  approve:   ml.c6i.xlarge at ")
    assert lines[2].startswith("  cost:      ml.c6i.xlarge at $0.204/h")
    assert "  where:     account 123456789012, region us-east-1, app /work/hero" in lines
    stop = sample_doc(command="stop", instance_type="ml.c6i.xlarge")  # a stop plans no app dir: none is shown
    stop_lines, _ = card_view.card_lines(stop, None)
    assert "  where:     account 123456789012, region us-east-1" in stop_lines
    assert stop_lines[2].startswith("  cost:      ml.c6i.xlarge at ")


def test_the_code_and_change_lines_say_they_compare_with_gpubox_s_record_on_this_machine():
    """Section 3, baselines: the code and the changes compare the fresh render with plan.json and deployed.json in
    ~/.gpubox, which the agent can edit too, so each such line says what it compares with."""
    old = {**BUNDLE, "request": {"Sha256": "c" * 64, "Files": ["app/a.py"], "FileSha256": {"app/a.py": "0"}}}
    last = sample_doc(requests=[old])
    new = sample_doc(requests=[BUNDLE], instance_type="ml.g6.xlarge")
    lines = _view(new, last).summary_lines()
    code = next(x for x in lines if x.startswith("  code:"))
    assert code == (
        "  code:      bundle aaaaaaaaaaaa, 2 files; against gpubox's record on this machine, the deployed bundle: "
        "+1 ~1 -0"
    )
    assert (
        "  change:    instance_type: ml.c6i.xlarge -> ml.g6.xlarge (against gpubox's record on this machine)" in lines
    )
    first = next(x for x in _view(new).summary_lines() if x.startswith("  code:"))
    assert first.endswith("; against gpubox's record on this machine, nothing deployed yet: +2 ~0 -0")
    unknown = next(x for x in _view(new, sample_doc(command="stop")).summary_lines() if x.startswith("  code:"))
    assert unknown.endswith("; against gpubox's record on this machine, no deployed file list to compare it with")


def test_a_blank_apps_card_has_no_weights_line_and_runs_no_model():
    from gpubox.targets.sagemaker import render
    from tests.harness.helpers import BLANK

    doc = sample_doc(requests=render.deploy_requests(BLANK))
    doc.update(model="", revision="")
    lines = [s["line"] for s in _view(doc).card()["sections"]]
    assert not any(x.strip().startswith("weights:") for x in lines), lines
    assert any(x.strip().startswith("runs:") and "no model@-" in x for x in lines), lines


@pytest.mark.parametrize(
    ("isolation", "words"),
    [({}, "network open (egress)"), ({"EnableNetworkIsolation": True}, "network isolated (no egress)")],
)
def test_the_runs_line_says_the_network_in_words(isolation, words):
    model = {**MODEL, "request": {**MODEL["request"], **isolation}}
    runs = next(x for x in _view(sample_doc(requests=[model])).summary_lines() if x.startswith("  runs:"))
    assert f"({words})" in runs and "no credentials" not in runs


def test_a_down_card_makes_no_network_claim():
    # a down plan's Model request is a delete, {"ModelName": ...}: it says nothing of isolation (an isolated
    # deployment's card must never read "network open (egress)")
    gone = {"kind": "model", "name": f"gpubox-{DEP}-0a1b2c3d", "action": "delete", "request": {"ModelName": "m"}}
    doc = sample_doc(command="down", requests=[gone])
    assert _view(doc).view["runs"]["network"] is None
    assert "network" not in "\n".join(_view(doc).summary_lines())


def test_a_down_card_stops_the_rate_and_its_rows_say_why_they_may_be_missing():
    """First-user trial, 2026-11-03: a down card's "ml.c6i.xlarge at $0.204/h" read as what the teardown costs, and the
    receipt deleted one log group fewer than the plan listed (SageMaker never made the endpoint's)."""
    group = {"kind": "log-group", "name": f"/aws/sagemaker/Endpoints/gpubox-{DEP}", "action": "delete", "request": {}}
    v = _view(sample_doc(command="down", requests=[group]))
    lines = v.summary_lines()
    assert any(x.startswith("  cost:      stops ml.c6i.xlarge at $") for x in lines), lines
    assert v.recap().startswith("  approve:   stops ml.c6i.xlarge at $")
    assert [x for x in lines if x.endswith(f"/aws/sagemaker/Endpoints/gpubox-{DEP} (if SageMaker made it)")] == [
        f"    (delete) log-group /aws/sagemaker/Endpoints/gpubox-{DEP} (if SageMaker made it)",
        f"    delete  log-group                /aws/sagemaker/Endpoints/gpubox-{DEP} (if SageMaker made it)",
    ]
    deploy = _view(sample_doc())
    assert not [x for x in [*deploy.summary_lines(), deploy.recap()] if "stops" in x]


def test_a_first_deploys_upserts_and_steps_say_what_they_are():
    """First-user trial, 2026-11-03: a first deploy listed "update scheduled-action" for an action not made yet and
    "update scalable-target" twice (the hold and its release): each row says what it is."""
    st = {"kind": "scalable-target", "name": "inference-component/x", "action": "update"}
    assert card_text.row_note({**st, "step": "hold"}) == " (the hold: keeps a copy up while the apply runs)"
    assert card_text.row_note({**st, "step": "release"}) == " (ends the hold)"
    assert "after the idle tail" in card_text.row_note(
        {"kind": "scheduled-action", "action": "update", "step": "release-at"}
    )
    assert "warm window's end" in card_text.row_note({"kind": "scheduled-action", "action": "update", "name": "w"})
    assert card_text.row_note(st) == card_text.row_note({"kind": "endpoint", "action": "create"}) == ""
    assert card_text.row_note({"kind": "scheduled-action", "action": "delete"}) == ""
    assert "the next deploy stages them again" in card_text.row_note({"kind": "weights", "action": "delete"})
    assert "kept if another deployment (a training run too) holds a lease" in card_text.row_note(
        {"kind": "weights", "action": "delete"}
    )  # trial 19: the plan can't read the lease, so the row says the receipt may keep them
    assert card_text.row_note({"kind": "weights", "action": "create"}) == ""
    group = {"kind": "log-group", "name": "/aws/sagemaker/Endpoints/gpubox-x", "retention_days": 7}  # [logs]
    assert card_text.row_note({**group, "action": "create"}) == " (CloudWatch keeps its logs 7 days)"
    assert card_text.row_note({**group, "action": "update"}) == " (CloudWatch keeps its logs 7 days)"


def test_the_network_open_warning_is_marked_like_cost_and_deletes():
    doc = sample_doc(requests=[MODEL])
    doc["warnings"] = [{"code": "network-open", "message": "network open: reaches"}]
    sec = next(s for s in _view(doc).card()["sections"] if s["line"].startswith("  warning network-open:"))
    assert sec["first"] is True


def test_an_idle_off_card_prices_the_month_and_idle_on_shows_its_window_and_tail():
    doc = sample_doc(command="idle")
    doc.update(idle="off", warm_s=None, wake="start", idle_tail=None)
    v = _view(doc)
    c = v.view["first"]["cost"]
    assert (c["always_on"], c["per_month_usd"], c["per_wake_usd"]) == (True, round(0.204 * 730, 2), None)
    assert any(f"${c['per_month_usd']}/month while deployed" in line for line in v.summary_lines())
    on = {
        **doc,
        "idle": "on",
        "warm_s": 14400,
        "wake": "traffic",
        "idle_tail": IDLE_TAIL_CPU,
    }
    von = _view(on)
    c2 = von.view["first"]["cost"]
    assert (c2["always_on"], c2["windowed"], c2["about_usd"]) == (False, True, None)  # the copy is up: no first 200
    assert c2["per_wake_usd"] == round(
        0.204 * (card_cost.WAKE_S["cpu"] + IDLE_TAIL_CPU["to_zero_instances_s"]) / 3600, 2
    ) and c2["per_month_usd"] == round(0.204 * 730, 2)
    lines = von.summary_lines()
    idle_line = sm_card.idle_line(on)
    assert idle_line is not None and "; warm window 4h" in lines[1] and any(idle_line in x for x in lines)


def test_a_training_card_says_the_most_it_bills_the_data_and_the_image():
    """M1c Task 7: a train plan's card reads its training job and its dataset where a deploy's reads its Model: the
    most the run bills (the hashed rate times the job's max runtime), the data by count and size (never a row), the
    held-out test, the image and that the job is isolated."""
    v = ConsentView({"plan": TRAIN_PLAN}, None)
    lines = v.summary_lines()
    assert any("this run's compute costs at most $0.42" in x for x in lines)
    assert any(x.startswith("  train:") and "2 data files" in x and "held-out test test.jsonl" in x for x in lines)
    assert any("network isolated (no egress)" in x and "img@sha256" in x for x in lines)
    assert "at most $0.42" in v.recap()
    train = next(x for x in lines if x.startswith("  train:"))
    # Fix round 1: where the approved job writes (OutputDataConfig, hashed) is on the card too
    assert train == (
        "  train:     2 data files, 1.0 MB, held-out test test.jsonl; max runtime 120m; spot on; output "
        "s3://gpubox-123456789012-us-east-1/runs/tune-0a1b2c/"
    ), train
    assert any(x.startswith("    env GPUBOX_TEST=") for x in lines)  # the job's environment, as a Model's
    # Task 8: the real render's code prefix (a model-dir request) shows the train/ code it ships, as a deploy's does
    code = next(x for x in lines if x.startswith("  code:"))
    assert code.startswith("  code:      bundle ") and ", 1 files;" in code and "nothing deployed yet: +1 ~0 -0" in code
    assert "    + train.py" in lines


def _train_job(doc: dict) -> dict:
    return next(r["request"] for r in doc["requests"] if r["kind"] == "training-job")


def test_a_training_cards_maximum_rounds_up_and_says_it_is_the_compute():
    """Fix round 1: a consent maximum is never understated, so the cent rounds up ($0.204/h for 30 min and the 120 s
    stop window is $0.1088: $0.11, not $0.10), and the card says it is the compute's (the job's storage volume is
    extra, and small)."""
    doc = copy.deepcopy(TRAIN_PLAN)
    _train_job(doc)["StoppingCondition"]["MaxRuntimeInSeconds"] = 1800
    v = ConsentView({"plan": doc}, None)
    assert v.view["first"]["cost"]["max_usd"] == 0.11
    cost = v.summary_lines()[1]
    assert cost.endswith(
        "; this run's compute costs at most $0.11 (its max runtime and 120 s stop window; spot bills only the seconds "
        "it trains; its "
        "storage volume is extra and small)"
    ), cost
    assert ", compute at most $0.11;" in v.recap()
    assert ConsentView({"plan": TRAIN_PLAN}, None).view["first"]["cost"]["max_usd"] == 0.42  # 2h 2m: 0.4148 up


@pytest.mark.parametrize("isolation", [True, "true", 1, None])
def test_a_training_job_shows_isolated_only_when_isolation_is_true(isolation):
    """Fix round 1: as the spot check beside it, only the boolean True is isolation; anything else shows open."""
    doc = copy.deepcopy(TRAIN_PLAN)
    _train_job(doc)["EnableNetworkIsolation"] = isolation
    v = ConsentView({"plan": doc}, None)
    assert v.view["runs"]["network"] == ("isolated" if isolation is True else "open")


def test_a_failed_eval_gate_comes_first_and_the_recap_names_the_override():
    """R9: a failing gate shows first on the card, marked like cost and deletes, right after the deletes, and again
    in the recap, right above gpubox approve's prompt; a passed one shows unmarked; a plan with none shows no line.
    The metric is the run's (eval.json): escaped like every value the card shows."""
    from gpubox import gate

    failed = {**sample_doc(), "gate": {"verdict": "insufficient-evidence", "why": "9 units < 50"}}
    c = _view(failed).card()
    heads = [s["line"] for s in c["sections"]]
    at = heads.index("  eval gate: insufficient-evidence: 9 units < 50")
    assert c["sections"][at]["first"] and heads[at - 1].startswith("  deletes:")
    recap = c["recap"]
    assert recap.endswith('; eval gate FAILED: only "deploy anyway" typed in gpubox approve applies it'), recap
    units = [{"id": str(i), "base": 0.0, "tuned": 1.0} for i in range(60)]
    body = {
        "v": 1,
        "metric": f"f1{''.join(PLANTS.values())}",
        "higher_is_better": True,
        "complete": True,
        "test_sha256": "a" * 64,
        "units": units,
    }
    passed = {**sample_doc(), "gate": gate.verdict(json.dumps(body).encode(), "a" * 64)}
    c = _view(passed).card()
    (sec,) = [s for s in c["sections"] if s["line"].startswith("  eval gate: passed: f1")]
    assert not sec["first"] and "FAILED" not in c["recap"] and printable(sec["line"]), sec
    assert not any("eval gate" in x for x in _view(sample_doc()).summary_lines())


ACCESS = {"gated": "manual", "private": False, "licence": "some-licence"}
LINE = (
    "gated (manual approval), licence some-licence; your Hugging Face login can read it, and its weights go to this "
    "account's bucket"
)


def test_a_gated_or_private_repo_shows_its_access_and_licence_on_the_card_and_in_gpubox_plan():
    """D2: the card says gated (auto or manual) and the licence, and gpubox refuses nothing by it; gpubox plan prints
    the same line. A public, ungated repo's card and gpubox plan have no access row."""
    from gpubox.cli.lifecycle import _plan_lines

    doc = {**sample_doc(), "hub_access": ACCESS}
    assert f"  access:    {LINE}" in _view(doc).summary_lines()
    assert f"  access:   {LINE}" in _plan_lines(public_view(doc))
    private = _view({**doc, "hub_access": {"gated": None, "private": True, "licence": ""}}).summary_lines()
    assert any(x.startswith("  access:    private, licence not stated; ") for x in private), private
    public = [*_view(sample_doc()).summary_lines(), *_plan_lines(public_view(sample_doc()))]
    assert not any(x.startswith("  access:") for x in public), public


def test_a_licence_the_hub_writes_is_escaped_and_capped_on_the_card_and_in_gpubox_plan():
    from gpubox.cli.lifecycle import _plan_lines

    doc = {**sample_doc(), "hub_access": {**ACCESS, "licence": "".join(PLANTS.values()) + "x" * 5000}}
    card = next(x for x in _view(doc).summary_lines() if x.startswith("  access:"))
    text = next(x for x in _plan_lines(public_view(doc)) if x.startswith("  access:"))
    for line in (card, text):  # escape.capped shows a value with no space up to NAME_SHOWN, escapes included
        assert all(" " <= c <= "~" for c in line) and len(line) < 500, line


# ---- keep-warm Task 5: what a hold, a kept minimum and idle_after cost -------------------------------------------


def _start_doc(**fields):
    from gpubox.targets.sagemaker import render

    reqs = render.lifecycle_requests(DEP, "start", has_target=True, per_instance=1, min_copies=0, max_copies=1)
    doc = sample_doc(command="start", requests=reqs, **fields)
    doc.update(wake="start", warm_s=14400, idle_tail=TAIL)
    return doc


def test_a_hold_line_names_the_hold_its_price_and_when_it_lets_go():
    doc = _start_doc(hold_s=3 * 3600)
    line = sm_card.hold_line(doc) or ""
    # Task 4's dropped card assertion: the start hold line names the hold and its length
    assert line.startswith("hold: min copies stays 1 until 3h after the start is done (your hold), about $0.66"), line
    assert "then it scales to zero once it has had no calls for 15 min" in line
    cost = card_cost.plan_cost(doc, doc["requests"])
    # review L3: max(hold, tail) plus the instance release (the tail's two figures apart), one instance
    release = IDLE_TAIL_CPU["to_zero_instances_s"] - IDLE_TAIL_CPU["to_zero_copies_s"]
    assert cost["hold_usd"] == round(0.204 * (3 * 3600 + release) / 3600, 2) == 0.66
    # fix round 1: the window's figure covers the hold (hold <= window), so the approve line never shows two sums
    recap_line = _view(doc).recap()
    assert f"about ${cost['about_usd']} (the 3h hold included);" in recap_line and "hold about" not in recap_line
    no_window = {**doc, "wake": "traffic", "warm_s": None}
    assert "hold about $0.66" in _view(no_window).recap() and "hold included" not in _view(no_window).recap()
    # fix round 2: every tail hold line takes its end from {until}, so no wording drift can drop the hold's length
    assert all("{until}" in t and "idle tail" not in t for t in sm_card.TAIL_HOLD_LINES.values())
    resources = doc["resources"]
    for which in ("deploy", "wakes"):
        held = {
            **doc,
            "command": "deploy",
            "resources": [{**r, "wakes": which == "wakes"} if r.get("step") == "hold" else r for r in resources],
        }
        got = sm_card.hold_line(held) or ""
        assert "until 3h after the deploy is done (your hold), about $0.66, when" in got, got
        assert ("wakes one copy" in got) is (which == "wakes")
    assert any(line in x for x in _view(doc).summary_lines())  # the card shows it
    # a tail longer than the hold: the tail ends it, and the card and the price say so
    long_tail = _start_doc(hold_s=900, idle_after_s=3600)
    long_tail["idle_tail"] = {"to_zero_copies_s": 3800, "to_zero_instances_s": 4561}  # a stored tail past the hold
    line = sm_card.hold_line(long_tail) or ""
    # the card shows whole minutes (3800 s / 60, rounded): a figure to the tenth would read as a promise
    assert "until 63 min after the start is done (the idle tail, longer than your 15m hold)" in line, line
    assert "no calls for 1h" in line
    assert card_cost.plan_cost(long_tail, long_tail["requests"])["hold_usd"] == round(0.204 * 4561 / 3600, 2)
    plain = _start_doc()  # no hold: today's words, no hold price
    assert (
        "(the idle tail)" in (sm_card.hold_line(plain) or "")
        and card_cost.plan_cost(plain, plain["requests"])["hold_usd"] is None
    )
    assert "hold about" not in _view(plain).recap()


def test_idle_after_says_what_each_burst_bills_and_that_the_window_still_ends_it():
    from gpubox.targets.sagemaker.lifecycle import idle_tail_for

    p4d = "ml.p4d.24xlarge"
    price = {"usd": 25.2513, "source": "test", "as_of": "2026-10-24"}
    doc = sample_doc(instance_type=p4d, idle_after_s=3600)
    tail = idle_tail_for(p4d, 3600)  # idle_after plus the alarm lag, then the GPU instance release
    assert isinstance(tail, dict)
    doc.update(wake="start", warm_s=4 * 3600, idle_tail=tail, price_per_hour=price)
    line = sm_card.idle_line(doc) or ""
    assert (
        f"billing stops {tail['to_zero_instances_s'] / 60:.0f} min after the deploy is done "
        f"(the copy goes at {tail['to_zero_copies_s'] / 60:.0f} min" in line
    ), line
    tail_usd = round(25.2513 * tail["to_zero_instances_s"] / 3600, 2)
    assert card_cost.plan_cost(doc, doc["requests"])["tail_usd"] == tail_usd
    assert f"each burst of calls bills about ${tail_usd} ($25.2513/h for the 1h after the last call" in line
    assert "the warm window (4h) still ends it: then only gpubox start brings it back" in line  # review M1
    # fix round 3: tail_usd is one instance's, so where a burst can scale out the card says "an instance"
    assert f"bills about ${tail_usd} (" in line
    wide = {
        **doc,
        "requests": [
            {
                "kind": "scalable-target",
                "name": "t",
                "action": "create",
                "request": {"MinCapacity": 0, "MaxCapacity": 2},
            }
        ],
    }
    assert f"bills about ${tail_usd} an instance (" in (sm_card.idle_line(wide) or "")
    traffic = {**doc, "wake": "traffic", "warm_s": None}
    assert "warm window" not in (sm_card.idle_line(traffic) or "")
    plain = sample_doc()
    plain.update(wake="start", warm_s=14400, idle_tail=TAIL)
    assert (
        "burst" not in (sm_card.idle_line(plain) or "")
        and card_cost.plan_cost(plain, plain["requests"])["tail_usd"] is None
    )


def test_keep_a_minimum_prices_its_instances_around_the_clock():
    kept = [
        {"kind": "scalable-target", "name": "t", "action": "create", "request": {"MinCapacity": 2, "MaxCapacity": 2}}
    ]
    doc = sample_doc(requests=kept)
    doc.update(idle="off", wake="start", warm_s=None, idle_tail=None)  # [scale] min = 2 at k = 1
    c = card_cost.plan_cost(doc, doc["requests"])
    assert c["always_on"] and c["per_month_usd"] == round(0.204 * 2 * 730, 2)
    assert f"${c['per_month_usd']}/month while deployed" in _view(doc).recap()


def test_the_cost_line_says_a_cheaper_type_holds_the_model_but_is_not_enabled():
    """Trial 14: a model defaulted to $25.25/h while a $2.61/h type held it, and the only sign was the last warning."""
    note = {"type": "ml.g6e.xlarge", "usd_per_hour": 2.61, "quota_code": "L-1"}
    warn = {"code": "instance-not-enabled", "message": "Recommended, not enabled", "recommended_not_enabled": note}
    pricey = {"usd": 25.25, "source": "static us-east-1 rate", "as_of": "2026-10-11"}

    def cost_of(w: dict) -> str:
        doc = sample_doc(requests=[BUNDLE], warnings=[w], instance_type="ml.p4d.24xlarge")
        doc["price_per_hour"] = pricey
        return next(x for x in card_view.card_lines(doc, None)[0] if x.startswith("  cost:"))

    assert cost_of(warn).endswith(
        "; a cheaper type holds it but is not enabled: ml.g6e.xlarge at $2.61/h (warning instance-not-enabled)"
    )
    dearer = {**warn, "recommended_not_enabled": {**note, "usd_per_hour": 90.0}}  # not a saving: nothing said
    other = {**warn, "code": "vllm-cpu-cores"}  # another warning's recommendation: nothing said
    assert all("cheaper type" not in cost_of(w) for w in (dearer, other))
