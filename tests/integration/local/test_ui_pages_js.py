"""The pages' DOM-free functions, run in Node (a real JS engine, no browser): the response view's JSON formatting is
linear and stops at a size threshold, and the consent page shows a listing error instead of going blank. Each page
marks that block with `// pure:begin` and `// pure:end`. A browser run of the pages comes with M2's Playwright."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
STATIC = REPO / "src/gpubox/ui/static"
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs Node to run the pages' DOM-free functions")

# Every token kind once: a 20-digit integer (more than a double holds), a duplicate key, a string holding the
# structural characters and an escaped quote, an empty object and an empty array.
SAMPLE = r'{"id":12345678901234567890,"a":1,"a":2,"s":"x\"y{[,:","e":{},"l":[],"f":1.10}'
PRETTY = """{
  "id": 12345678901234567890,
  "a": 1,
  "a": 2,
  "s": "x\\"y{[,:",
  "e": {},
  "l": [],
  "f": 1.10
}"""


def _run(page: str, harness: str, timeout: float = 30) -> dict:
    text = (STATIC / page).read_text(encoding="utf-8")
    block = text[text.index("// pure:begin") : text.index("// pure:end")]
    assert NODE is not None
    out = subprocess.run(
        [NODE, "-"],
        input=f'"use strict";\n{block}\n{harness}\n',
        capture_output=True,
        text=True,
        timeout=timeout,
        check=True,
    )
    return json.loads(out.stdout)


def test_pretty_printing_keeps_every_token_and_is_linear():
    """Fix 1: the formatter re-indents tokens without parsing them; 2 MB took about a minute when it was quadratic."""
    got = _run(
        "playground.html",
        f"""
const sample = {json.dumps(SAMPLE)};
const unit = '{{"id":12345678901234567890,"name":"x\\\\"y","tags":["a","b"],"deep":{{"l":[1.10,true,null]}},"e":{{}}}}';
const big = "[" + Array(22000).fill(unit).join(",") + "]";
const t0 = performance.now();
const out = pretty(big);
const ms = performance.now() - t0;
console.log(JSON.stringify({{sample: pretty(sample), ms, size: big.length,
  same: JSON.stringify(JSON.parse(out)) === JSON.stringify(JSON.parse(big))}}));
""",
    )
    assert got["sample"] == PRETTY
    assert got["size"] > 2_000_000 and got["same"]
    assert got["ms"] < 2000, got["ms"]


def test_a_json_reply_over_the_threshold_is_shown_as_sent():
    got = _run(
        "playground.html",
        """
const big = "[" + "1,".repeat(600000) + "1]";
const t0 = performance.now();
const large = jsonView(big, big.length);
const ms = performance.now() - t0;
console.log(JSON.stringify({small: jsonView('{"a":[1,2]}', 11), invalid: jsonView('{"a":', 5), max: PRETTY_MAX,
  largeAsSent: large.text === big, largeNote: large.note, ms}));
""",
    )
    assert got["max"] == 1_048_576
    assert got["small"] == {"text": '{\n  "a": [\n    1,\n    2\n  ]\n}', "note": ""}
    assert got["invalid"]["text"] == '{"a":' and "not valid JSON" in got["invalid"]["note"]
    assert got["largeAsSent"] and "too large to pretty-print" in got["largeNote"] and got["ms"] < 500


def test_very_deep_json_is_shown_as_sent_with_a_note_instead_of_throwing_or_stalling():
    """Minor 3: indent strings grow with the depth, so a 300 KB reply of nothing but brackets is quadratic memory."""
    got = _run(
        "playground.html",
        """
const deep = "[".repeat(150000) + "]".repeat(150000);
const t0 = performance.now();
const view = jsonView(deep, deep.length);
const ms = performance.now() - t0;
const edge = "[".repeat(PRETTY_DEPTH_MAX) + "]".repeat(PRETTY_DEPTH_MAX);
const over = "[".repeat(PRETTY_DEPTH_MAX + 1) + "]".repeat(PRETTY_DEPTH_MAX + 1);
console.log(JSON.stringify({asSent: view.text === deep, note: view.note, ms, max: PRETTY_DEPTH_MAX,
  edgeFormatted: jsonView(edge, edge.length).text !== edge, overAsSent: jsonView(over, over.length).text === over}));
""",
    )
    assert got["asSent"] and "nested too deeply" in got["note"] and got["ms"] < 1000, got
    assert got["max"] == 512 and got["edgeFormatted"] and got["overAsSent"]


def test_the_consent_page_shows_a_listing_error_instead_of_going_blank():
    """Fix 2: a broken config.toml answers 409 {error}; the page says so (cause and fix) in its message line."""
    got = _run(
        "consent.html",
        """
console.log(JSON.stringify({
  ok: listingProblem({v: 1, pending: []}),
  bad: listingProblem({error: {code: "bad-config", cause: "/h/.gpubox/config.toml: not valid TOML", fix: "edit it"}}),
  none: listingProblem(null),
}));
""",
    )
    assert got["ok"] == ""
    assert got["bad"] == "bad-config: /h/.gpubox/config.toml: not valid TOML. Fix: edit it."
    assert "didn't answer" in got["none"]


def test_a_decision_s_error_line_carries_its_fix():
    """Task 12 re-review 3: a refused decision's message line says what works, from its fix (here the server's
    stale-nonce: the plan was filed again since the page loaded), as the listing's does; one with no fix (the
    server's bad-request) is its code and cause; an outcome is shown as before."""
    got = _run(
        "consent.html",
        """
console.log(JSON.stringify({
  ok: decisionLine("dep-0a1b2c", true, {v: 1, status: "applying"}),
  stale: decisionLine("dep-0a1b2c", false, {error: {code: "stale-nonce",
    cause: "plan 0123456789ab was filed again or replaced since this page loaded",
    fix: "reload the page, review the plan again, then approve"}}),
  bare: decisionLine("dep-0a1b2c", false, {error: {code: "bad-request", cause: "the body must be an object.", fix: ""}}),
  none: decisionLine("dep-0a1b2c", false, null),
}));
""",
    )
    assert got["ok"] == "dep-0a1b2c: applying"
    assert got["stale"] == (
        "dep-0a1b2c: stale-nonce: plan 0123456789ab was filed again or replaced since this page loaded. "
        "Fix: reload the page, review the plan again, then approve."
    )
    assert got["bare"] == "dep-0a1b2c: bad-request: the body must be an object."
    assert "didn't answer" in got["none"]


def test_the_consent_page_shows_one_plan_the_oldest_and_counts_the_rest():
    """Design 2.3, 10.1-14: one card at a time, the oldest pending plan (the server sorts by created_at); a plan
    being applied is counted, never a card; a section shows its first items and keeps the rest behind "+N more"; the
    card is drawn again only when the plan it shows changes (a render, a decision), never on each poll."""
    sec = {"line": "  resources:", "first": False, "items": [f"    create x {i}" for i in range(12)], "more": 2}
    got = _run(
        "consent.html",
        f"const sec = {json.dumps(sec)};\n"
        """
const a = {plan_hash: "a", nonce: "n1", status: "pending", approvable: true, card: {}};
const b = {plan_hash: "b", nonce: "n2", status: "pending", approvable: true, card: {}};
const busy = {plan_hash: "c", nonce: "n3", status: "applying", approvable: false, card: {}};
const old = {plan_hash: "d", nonce: "n4", status: "superseded", approvable: false, card: null};
console.log(JSON.stringify({
  first: firstPlan([old, busy, a, b]).plan_hash, none: firstPlan([old, busy]), empty: firstPlan(undefined),
  two: countLine([a, b]), one: countLine([a]), busy: countLine([busy]), both: countLine([a, b, busy]),
  nothing: countLine([old]),
  head: head(sec),
  key: cardKey(a), changed: cardKey({...a, nonce: "n9"}) !== cardKey(a), blank: cardKey(null),
}));
""",
    )
    assert (got["first"], got["none"], got["empty"]) == ("a", None, None)
    assert got["two"] == "1 more plan(s) wait after this one." and got["one"] == ""
    applying = "1 plan(s) being applied: gpubox events --follow shows each."
    assert got["busy"] == applying
    assert got["both"] == f"1 more plan(s) wait after this one. {applying}"
    assert got["nothing"] == "No plan waits for approval."
    assert got["head"] == sec["items"][:10]
    assert (got["key"], got["changed"], got["blank"]) == ("a/n1/pending/true/", True, "")


def test_the_homes_link_shows_its_deployments_plan_first():
    """The home links a waiting plan to /approve#<its deployment>: that deployment's pending plan shows, else the
    oldest pending one as before. One plan per deployment can wait (a newer one supersedes it)."""
    got = _run(
        "consent.html",
        """
const a = {deployment: "a-0a1b2c", plan_hash: "a", status: "pending"};
const b = {deployment: "b-0a1b2c", plan_hash: "b", status: "pending"};
const gone = {deployment: "c-0a1b2c", plan_hash: "c", status: "superseded"};
console.log(JSON.stringify({wanted: firstPlan([a, b], "b-0a1b2c").plan_hash, unknown: firstPlan([a, b], "x").plan_hash,
  none: firstPlan([a, b], "").plan_hash, ended: firstPlan([gone, a], "c-0a1b2c").plan_hash, empty: firstPlan([], "a")}));
""",
    )
    assert got == {"wanted": "b", "unknown": "a", "none": "a", "ended": "a", "empty": None}


def test_a_plan_the_page_can_t_render_shows_its_line_and_never_an_approve():
    """P6 salvage T2: a pending plan whose render failed, or rendered to another plan (plan-changed), has no card: it
    is still the one plan the page shows (oldest first), as its problem's line with the fix, and its key changes when
    a Retry renders it, so the poll draws it again. The page says until when the plan waits (the capped expiry: all
    it shows of the record besides its identity)."""
    got = _run(
        "consent.html",
        """
const ok = {deployment: "dep-0a1b2c", plan_hash: "a", nonce: "n1", status: "pending", approvable: true, card: {},
            problem: null};
const bad = {deployment: "dep-0a1b2c", plan_hash: "b", nonce: "n2", status: "pending", approvable: false, card: null,
             problem: {code: "plan-changed", cause: "the deploy plan your agent filed (plan bbbbbbbbbbbb) isn't the plan "
                       + "gpubox renders for it now", fix: "ask your agent to plan again", retry: false}};
const rendered = {...bad, card: {}, approvable: true, problem: null};
console.log(JSON.stringify({
  first: firstPlan([bad, ok]).plan_hash, key: cardKey(bad), redrawn: cardKey(rendered) !== cardKey(bad),
  line: problemLine(bad), bare: problemLine({...bad, problem: {...bad.problem, fix: ""}}),
  expires: expiresLine({expires_at: "2026-10-15T10:30:00.000Z"}),
}));
""",
    )
    assert (got["first"], got["key"], got["redrawn"]) == ("b", "b/n2/pending/false/plan-changed", True)
    assert got["line"] == (
        "dep-0a1b2c: plan-changed: the deploy plan your agent filed (plan bbbbbbbbbbbb) isn't the plan gpubox renders "
        "for it now. Fix: ask your agent to plan again."
    )
    assert got["bare"].endswith("renders for it now.")
    assert got["expires"] == "This plan waits for approval until 2026-10-15T10:30:00.000Z."


def test_the_problem_line_is_capped_and_an_unrendered_plan_is_still_the_one_shown():
    """Fix 1, M1: the page caps a problem's cause and fix itself too (the server caps both: consent.PROBLEM_SHOWN),
    to their start, their end and their length. M5: the oldest pending plan is the one shown even before this server
    has rendered it (a listing renders one plan at most); it says so, and its key changes once its render lists."""
    got = _run(
        "consent.html",
        """
const long = "A".repeat(5000) + "end";
const bad = {deployment: "dep-0a1b2c", plan_hash: "b".repeat(64), nonce: "n2", status: "pending", approvable: false,
             card: null, problem: {code: "instance-not-allowed", cause: long, fix: long, retry: true}};
const waiting = {...bad, problem: null, rendered: false};
const later = {...bad, plan_hash: "c".repeat(64), card: {}, approvable: true, problem: null, rendered: true};
console.log(JSON.stringify({
  line: problemLine(bad), first: firstPlan([waiting, later]).plan_hash, rendering: renderingLine(waiting),
  redrawn: cardKey({...waiting, card: {}, approvable: true}) !== cardKey(waiting), short: shorten("short"),
}));
""",
    )
    cut = "A" * 180 + "..." + "A" * 177 + "end (5003 characters)"
    assert got["line"] == f"dep-0a1b2c: instance-not-allowed: {cut}. Fix: {cut}."
    assert len(got["line"]) < 2 * 400 + 64 and got["short"] == "short"
    assert (got["first"], got["redrawn"]) == ("b" * 64, True)
    assert got["rendering"] == (
        "dep-0a1b2c: gpubox is rendering this plan (plan bbbbbbbbbbbb); it shows here when the render is done."
    )


def test_the_poll_never_swaps_a_newer_plan_under_the_persons_click():
    """Task 17 review I-2: the 5 s poll draws a plan only when nothing was shown, or when it is the plan shown (a new
    nonce, a status); any other plan (a newer one that superseded the shown one, the next plan after a decision) is
    "notice": the shown card stays, its Approve disabled, under a notice, until the person opens the new plan."""
    got = _run(
        "consent.html",
        """
const a = {deployment: "dep-0a1b2c", plan_hash: "a".repeat(64), nonce: "n1", status: "pending", approvable: true};
const b = {...a, plan_hash: "b".repeat(64), nonce: "n2"};
const c = {...a, deployment: "other-0a1b2c", plan_hash: "c".repeat(64), nonce: "n3"};
console.log(JSON.stringify({
  first: nextCard(null, a), same: nextCard(a, {...a}), gone: nextCard(a, null), idle: nextCard(null, null),
  renonce: nextCard(a, {...a, nonce: "n9"}), newer: nextCard(a, b), next: nextCard(a, c),
}));
""",
    )
    assert (got["first"], got["same"], got["gone"], got["idle"]) == ("draw", "same", "none", "same")
    assert (got["renonce"], got["newer"], got["next"]) == ("draw", "notice", "notice")


def test_the_notice_names_the_plan_that_waits_now():
    """The notice (main's one rule: a newer plan replaces the older, and the page doesn't guess what became of the one
    it showed) names the shown plan and the plan that waits now, of the same deployment or another."""
    got = _run(
        "consent.html",
        """
const a = {deployment: "dep-0a1b2c", plan_hash: "a".repeat(64), nonce: "n1", status: "pending"};
const b = {...a, plan_hash: "b".repeat(64), nonce: "n2"};
const c = {...a, deployment: "other-0a1b2c", plan_hash: "c".repeat(64), nonce: "n3"};
console.log(JSON.stringify({same: noticeLine(a, b), another: noticeLine(a, c)}));
""",
    )
    shown = "dep-0a1b2c: the plan you were shown (plan aaaaaaaaaaaa) no longer waits"
    off = "Approve stays off until you open the new plan."
    assert got["same"] == f"{shown}; plan bbbbbbbbbbbb waits. {off}"
    assert got["another"] == f"{shown}; another plan waits (other-0a1b2c, plan cccccccccccc). {off}"


def test_the_zero_copies_banner_says_how_a_copy_comes_back():
    """Review R3: `gpubox start` never prompts (R10), so the banner can't say it "asks for your approval": it files a
    plan, which the person approves in their own terminal (gpubox approve) or on the consent page, then sends again.
    The page itself starts nothing: the call it sends did not."""
    got = _run("playground.html", "console.log(JSON.stringify(ZERO_COPIES));")
    assert got == [
        "Scaled to zero: no copy is running, and this call started none.",
        (
            "Run gpubox start, approve it with gpubox approve in your own terminal (or on the consent page), then "
            "send again."
        ),
    ]
    page = (STATIC / "playground.html").read_text(encoding="utf-8")
    assert 'banner("warn", ...ZERO_COPIES)' in page and "asks for your approval" not in page


def test_a_damaged_record_is_a_notice_never_a_blank_page():
    """Task 17 review M-11: the listing's `damaged` records are one line on the page, with each one's deployment,
    plan and why: a record that fails its identity checks (P6 T2: damaged-record) by its cause, a bug by its
    traceback ID; none says nothing."""
    got = _run(
        "consent.html",
        """
const bad = {deployment: "other-0a1b2c", plan_hash: "c".repeat(64),
             error: {code: "internal-error", cause: "KeyError", fix: "report a bug with traceback ID 0a1b2c3d4e5f"}};
const forged = {deployment: "dep-0a1b2c", plan_hash: "d".repeat(64),
                error: {code: "damaged-record", cause: "the pending record is damaged: it says it was filed in the "
                        + "future", fix: "ask your agent to run the command again: it files a fresh plan"}};
console.log(JSON.stringify({none: damagedLine([]), missing: damagedLine(undefined), one: damagedLine([bad]),
  two: damagedLine([bad, {...bad, deployment: "x-0a1b2c"}]), forged: damagedLine([forged])}));
""",
    )
    assert (got["none"], got["missing"]) == ("", "")
    assert got["one"] == (
        "1 pending plan can't be shown, its record is damaged: other-0a1b2c plan cccccccccccc (report a bug with "
        "traceback ID 0a1b2c3d4e5f). Ask your agent to run its command again: it files a fresh plan."
    )
    assert got["two"].startswith("2 pending plans can't be shown, their records are damaged: other-0a1b2c plan ")
    assert got["two"].endswith("Ask your agent to run each one's command again: it files a fresh plan.")
    assert got["forged"] == (
        "1 pending plan can't be shown, its record is damaged: dep-0a1b2c plan dddddddddddd (the pending record is "
        "damaged: it says it was filed in the future). Ask your agent to run its command again: it files a fresh plan."
    )


def test_a_damaged_record_named_by_a_plan_hash_can_be_refused():
    """Fix 3, M-a: each damaged record the listing says is refusable (its file named by a plan hash) gets a Refuse
    of its own, labelled by its deployment and plan, which refuses it with no nonce (none of it is believed); one that
    isn't (a bug's, or a file named otherwise) gets none. The drawn set changes only when the listing's does."""
    got = _run(
        "consent.html",
        """
const err = {code: "damaged-record", cause: "x", fix: "y"};
const a = {deployment: "dep-0a1b2c", plan_hash: "a".repeat(64), error: err, refusable: true};
const b = {deployment: "dep-0a1b2c", plan_hash: "junk", error: err, refusable: false};
console.log(JSON.stringify({refusals: damagedRefusals([a, b]), none: damagedRefusals(undefined),
  same: damagedKey([a, b]) === damagedKey([{...a}, {...b}]), changed: damagedKey([a]) !== damagedKey([a, b])}));
""",
    )
    refusal = {"label": "Refuse dep-0a1b2c plan aaaaaaaaaaaa", "deployment": "dep-0a1b2c", "plan_hash": "a" * 64}
    assert (got["refusals"], got["none"], got["same"], got["changed"]) == ([refusal], [], True, True)


def test_the_damaged_line_counts_what_the_capped_listing_leaves_out():
    """Fix 4, N-1 and Nit 1: the listing names DAMAGED_SHOWN damaged records at most and counts the rest
    (`damaged_more`): the line counts them all and says how many more there are, and a change in that count alone
    draws the line again."""
    got = _run(
        "consent.html",
        """
const err = {code: "damaged-record", cause: "the pending record is damaged: x", fix: "y"};
const a = {deployment: "dep-0a1b2c", plan_hash: "a".repeat(64), error: err, refusable: true};
console.log(JSON.stringify({line: damagedLine([a], 30), none: damagedLine([a], 0), same: damagedKey([a], 30) ===
  damagedKey([a], 30), changed: damagedKey([a], 30) !== damagedKey([a], 31)}));
""",
    )
    assert got["line"] == (
        "31 pending plans can't be shown, their records are damaged: dep-0a1b2c plan aaaaaaaaaaaa (the pending record "
        "is damaged: x); and 30 more. Ask your agent to run each one's command again: it files a fresh plan."
    )
    assert got["none"].startswith("1 pending plan can't be shown, its record is damaged: dep-0a1b2c plan aaaa")
    assert (got["same"], got["changed"]) == (True, True)


@pytest.mark.parametrize("page", ["consent.html", "playground.html"])
def test_the_pages_have_no_markup_sinks(page):
    """N21, R-X8: agent-controlled text reaches the pages as JSON and is set with textContent only; neither page has
    an API that parses a string as markup or code (the browser test proves a planted <img onerror> stays text)."""
    text = (STATIC / page).read_text(encoding="utf-8")
    for sink in SINKS:
        assert sink not in text, (page, sink)


SINKS = (
    "innerHTML",
    "outerHTML",
    "insertAdjacentHTML",
    "document.write",
    "createContextualFragment",
    "DOMParser",
    "srcdoc",
    "eval(",
    "new Function",
    'setAttribute("on',
    ".onerror",
    "javascript:",
)


@pytest.mark.parametrize(
    "attrs",
    ["", "route=/predict", "trace=on; route=/predict; lang=en", "trace=on", "route = /a ;trace=on", "a=1,b=2"],
)
def test_the_pages_route_writer_is_the_python_one(attrs):
    from gpubox.serve_runtime.routes import with_route

    got = _run(
        "playground.html", f"console.log(JSON.stringify(withRoute({json.dumps(attrs)}, '/v1/chat/completions')));"
    )
    assert got == with_route("/v1/chat/completions", attrs)


def test_the_pages_route_reader_is_the_python_one():
    """The picker selects the route the defaults' CustomAttributes name: routes.route_of, mirrored (ROUTE_RE)."""
    from gpubox.serve_runtime.routes import route_of

    cases = [
        "",
        "route=/predict",
        "trace=on; route=/a; lang=en",
        "a=1 route=/b",
        "xroute=/metrics",
        "route = /a",
        "route=/v1/chat/completions,trace=on",
        None,
    ]
    got = _run("playground.html", f"console.log(JSON.stringify({json.dumps(cases)}.map(routeOf)));")
    assert got == [route_of(c) for c in cases]


def test_response_kinds_and_a_recorded_token_stream():
    import base64

    parts = json.loads((REPO / "docs/spikes/te/v-stream-parts.json").read_text())["parts_base64"]
    raw = b"".join(base64.b64decode(p) for p in parts).decode()
    got = _run(
        "playground.html",
        f"""
const kinds = ["application/json", "text/plain; charset=utf-8", "image/png", "audio/wav", "text/event-stream",
               "application/octet-stream"].map(responseKind);
const s = sseText({json.dumps(raw)});
const broken = sseText('data: {{"error": {{"message": "boom", "code": "ModelStreamError"}}}}\\n\\n');
console.log(JSON.stringify({{kinds, text: s.text, events: s.events, error: broken.error}}));
""",
    )
    assert got["kinds"] == ["json", "text", "image", "audio", "sse", "binary"]
    assert got["text"] and got["events"] >= 2
    assert got["error"] == "ModelStreamError: boom"


INLINE = [
    "image/png",
    "image/jpeg",
    "image/gif",
    "image/webp",
    "audio/wav",
    "audio/x-wav",
    "audio/mpeg",
    "audio/ogg",
    "audio/flac",
    "audio/webm",
    "video/mp4",
    "video/webm",
]


def test_only_raster_images_plain_audio_and_web_video_are_shown_inline():
    """Task 17 review I1: an image/svg+xml reply shown from a blob: URL of its own type runs its script on gpubox ui's
    origin once that URL is opened in a tab of its own. Only the allowlist is a view (its blob of its bare type: a
    job's MP4 or WebM video plays); every other type, any other image, audio or video type included, is a download
    whose blob is application/octet-stream."""
    others = [
        "image/svg+xml",
        "image/svg+xml; charset=utf-8",
        "IMAGE/SVG+XML",
        "image/bmp",
        "image/avif",
        "image/x-icon",
        "audio/wave",
        "audio/x-flac",
        "audio/mp4",
        "video/quicktime",
        "video/x-matroska",
        "application/octet-stream",
        "application/xhtml+xml; x=1",
    ]
    inline = [*INLINE, "IMAGE/PNG; x=1", " audio/wav ;q=1"]
    cases = [*inline, *others, "text/event-stream", "application/json", "text/html"]
    got = _run(
        "playground.html",
        f"const t = {json.dumps(cases)}; console.log(JSON.stringify([t.map(responseKind), t.map(blobType)]));",
    )
    kinds, blobs = dict(zip(cases, got[0], strict=True)), dict(zip(cases, got[1], strict=True))
    assert [kinds[t] for t in inline] == ["image"] * 4 + ["audio"] * 6 + ["video"] * 2 + ["image", "audio"]
    assert {t: kinds[t] for t in others[:-2]} == dict.fromkeys(others[:-2], "binary")
    assert kinds["application/xhtml+xml; x=1"] == "text" and kinds["text/html"] == "text"  # shown as text, never a blob
    assert [blobs[t] for t in inline] == [*INLINE, "image/png", "audio/wav"]  # the bare type, parameters dropped
    assert {blobs[t] for t in cases if t not in inline} == {"application/octet-stream"}


def test_a_file_over_the_request_cap_is_refused_before_it_is_sent():
    """Task 17 review M1: the page names the cap and refuses a bigger file before any upload (the server's 413 came
    only after the whole file)."""
    cap = 6_291_456
    probe = f"console.log(JSON.stringify([fileProblem({cap}, {cap}), fileProblem({cap + 1}, {cap})]));"
    got = _run("playground.html", probe)
    assert got[0] == ""
    assert got[1] == f"The file is {cap + 1} bytes, over the {cap}-byte (6 MiB) cap on a request."


def test_the_stream_reader_returns_only_new_text_in_linear_time_and_caps_what_it_keeps():
    """Task 17 review M2: the stream view grows by appends of what each part adds (never a rewrite of all of it), each
    event is parsed once, and an event split over many parts costs no more than one part each (a 2 MB event in 64-byte
    parts was quadratic). The raw stream kept for the download stops at the cap, and says it was cut."""
    import base64

    parts = json.loads((REPO / "docs/spikes/te/v-stream-parts.json").read_text())["parts_base64"]
    raw = b"".join(base64.b64decode(p) for p in parts)
    got = _run(
        "playground.html",
        f"""
const raw = Uint8Array.from(atob({json.dumps(base64.b64encode(raw).decode())}), c => c.charCodeAt(0));
function read(bytes, size, cap) {{
  const reader = sseReader(cap), added = [];
  for (let i = 0; i < bytes.length; i += size) added.push(reader.feed(bytes.subarray(i, i + size)));
  added.push(reader.end());
  const s = reader.state();
  return {{text: added.join(""), pieces: added.filter(Boolean).length, events: s.events, error: s.error, cut: s.cut,
          kept: s.parts.reduce((n, p) => n + p.length, 0), size: s.size}};
}}
const whole = sseText(new TextDecoder().decode(raw));
const crlf = new TextEncoder().encode(new TextDecoder().decode(raw).replace(/\\n/g, "\\r\\n"));
const big = new TextEncoder().encode('data: {{"choices": [{{"text": "' + "x".repeat(2000000) + '"}}]}}\\n\\ndata: [DONE]\\n\\n');
const t0 = performance.now();
const long = read(big, 64, 6291456);
const ms = performance.now() - t0;
console.log(JSON.stringify({{whole, byByte: read(raw, 1, 6291456), byPart: read(raw, 333, 6291456),
  crlf: read(crlf, 7, 6291456), capped: read(raw, 100, 1000), long: {{n: long.text.length, events: long.events}}, ms}}));
""",
    )
    for how in ("byByte", "byPart", "crlf"):
        r = got[how]
        assert (r["text"], r["events"], r["cut"]) == (got["whole"]["text"], got["whole"]["events"], False), how
    assert got["byPart"]["pieces"] > 1 and got["byPart"]["kept"] == len(raw)  # appended part by part, all kept
    capped = got["capped"]
    assert capped["text"] == got["whole"]["text"] and capped["cut"] and capped["kept"] == 1000
    assert capped["size"] == len(raw)
    assert got["long"] == {"n": 2_000_000, "events": 1} and got["ms"] < 2000, got["ms"]


def test_the_picker_selects_the_route_an_alias_names_and_json_comes_back_after_an_example_file():
    """Task 17 review N1 and N6: [invoke] naming Ray's /predict selects the route it is an alias of; clearing an
    example file brings back JSON where the route takes it (base64 in JSON), else the route's own media type."""
    routes = [
        {"path": "/v1/audio/speech", "aliases": ["/predict"], "media": ["application/json"]},
        {"path": "/pipeline/image-classification", "aliases": [], "media": ["image/png", "application/json"]},
        {"path": "/v1/audio/transcriptions", "media": ["multipart/form-data"]},
        {"path": "/custom", "media": ["*"]},
    ]
    attrs = ["route=/predict", "route=/v1/audio/transcriptions,x=1", "route=/nowhere", "", None]
    got = _run(
        "playground.html",
        f"const r = {json.dumps(routes)}; "
        f"console.log(JSON.stringify([{json.dumps(attrs)}.map(a => routeIndex(r, a)), r.map(textType)]));",
    )
    indexes, types = got
    assert indexes == [0, 2, -1, -1, -1]
    assert types == ["application/json", "application/json", "multipart/form-data", "application/json"]
