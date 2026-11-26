"""gpubox ui's consent page API (P6): the pending plans it lists, each from its own render of the plan (Renders), and
a person's decision on one: approve (the apply runs in a worker thread, through consent.PendingPlan.run_claimed) or
refuse; plus a plan's raw requests and the Retry of a render that failed."""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from gpubox import consent, gate, ids, state, targets, terminal
from gpubox.card.view import ConsentView, raw_text
from gpubox.errors import GpuboxError
from gpubox.escape import shown
from gpubox.events import Emitter, now_ts
from gpubox.plan import browser_view
from gpubox.ui.web import SMALL_BODY, browser_error, deny, internal, log_internal, read_capped, read_or_error

if TYPE_CHECKING:
    from collections.abc import Callable

    from gpubox.ui.context import UiContext

HASH_RE = re.compile(r"^[0-9a-f]{64}$")
# GET /api/consent's item: what the page, `gpubox approve`'s tests and the T2 e2e tests read (pinned by
# test_the_consent_item_schema_is_pinned). The listing holds pending and applying plans only (a plan that ended is
# gone from pending/); `card` (ConsentView.card) is None for an applying one, which the page counts and never draws (N2-3).
# P6 salvage T2: everything but the record's identity fields (deployment, command, plan hash, times, status, nonce)
# comes from gpubox ui's own render of the plan (Renders); a pending plan it can't show has `problem` (the render's
# error, or plan-changed) and no card, else `problem` is None.
CONSENT_ITEM_KEYS = frozenset(
    {
        "deployment",
        "command",
        "plan_hash",
        "account",
        "region",
        "card",
        "created_at",
        "expires_at",
        "status",
        "approvable",
        "nonce",
        "problem",
        "rendered",  # fix 1, M5: false until this server has rendered the plan (a listing renders one at most)
    }
)
ERROR_STATUS = {
    "no-pending-plan": 404,
    "expired": 409,
    "superseded": 409,
    "plan-changed": 409,
    "applying": 409,
    "stale-nonce": 409,  # the page's nonce isn't the plan's (filed again since it loaded): design 5.6, replay
    "too-many-pending": 409,
    "damaged-record": 409,  # its identity fields fail consent.PendingPlan.check_record (P6 T2)
    "target-unavailable": 503,
}


APPLIES: set[threading.Thread] = set()  # running applies; `gpubox ui` waits for them before it exits


def _run_apply(
    target, rec: dict, approval: consent.Approval, lock: consent.ApplyLock, ended: Callable[[], None] | None = None
) -> None:
    """Runs in the UI process after approval, through consent.PendingPlan.run_claimed, the one apply path `gpubox approve` runs
    too (Task 13): `down` through Target.teardown, the others through Target.apply. `rec` is the claimed record with
    the plan gpubox ui rendered and showed (P6 T2). The target re-renders and refuses a changed hash, pins the
    identity, and holds the operator-role session only for this apply. A failure ends with exactly one `failed`
    event, by the CLI's rule (terminal.end_failed): the phase's own or `consent`'s for an error already marked
    `emitted`, else one terminal event (a bug's with its traceback ID). A stop that isn't an Exception
    (KeyboardInterrupt, SystemExit) is `interrupted`, never a bug. The pending plan is consumed either way: a partial
    apply needs a new consent (spec 7.6), and `ended` runs (its render goes). Whatever end_failed or that end raises is
    logged redacted under a traceback ID (log_internal), never Python's thread hook: the thread always ends cleanly,
    uses the plan up and releases the lock."""
    dep = rec["deployment"]
    em = Emitter(dep, path=state.events_path(dep), json_out=False, echo=False)
    try:
        consent.PendingPlan(dep, rec["plan_hash"]).run_claimed(target, rec, approval, em, lock, bug=log_internal)
    except Exception as e:
        if not isinstance(e, GpuboxError):
            log_internal(e)  # a bug: its traceback, under the ID its event carries
    except BaseException:  # noqa: S110  a stop part way (resumed from the ledger): its event is the report
        pass  # not re-raised: this worker thread has no caller to tell
    finally:
        try:
            if ended is not None:
                ended()
        finally:
            APPLIES.discard(threading.current_thread())


@dataclass(frozen=True)
class Render:
    """One render of a pending plan by gpubox ui (Renders): the plan, or what stopped it: the browser's error object
    (`problem`), the HTTP status a decision on it answers, and whether a Retry can help (not for plan-changed: the
    filed plan isn't the one gpubox renders, so the agent plans again)."""

    fresh: dict | None = None
    problem: dict | None = None
    status: int = 200
    retry: bool = False


def _render(rec: dict) -> Render:
    """consent.rendered, as gpubox ui keeps it: the plan, or its error scrubbed for the browser (a bug's traceback to
    gpubox ui's terminal, under the ID its fix names). A plan-changed found here writes the plan's one event, via ui
    (fix 1, I2)."""
    try:
        return Render(fresh=consent.rendered(rec, via="ui", log=log_internal))
    except GpuboxError as e:
        return _refusal(e)
    except Exception as e:
        log_internal(e)
        return Render(problem=terminal.internal(e)[1], status=500, retry=True)


def _changed(r: Render | None) -> bool:
    """Whether a cached render is a plan-changed one."""
    return r is not None and (r.problem or {}).get("code") == "plan-changed"


def _refusal(e: GpuboxError) -> Render:
    return Render(problem=browser_error(e), status=ERROR_STATUS.get(e.code, 400), retry=e.code != "plan-changed")


RenderKey = tuple[str, str, str, str]


def render_key(rec: dict) -> RenderKey:
    """A render belongs to the filing it rendered (fix 1, M4): the deployment, the hash, and the record's created_at
    and nonce, so a plan filed again under the same hash (a new record, a new nonce) is rendered again: its warnings,
    quota checks and idle tail can differ though its hashed content can't, and so can a shared blob's create or reuse,
    which the hash doesn't bind (plan.hashed_requests). Planning again unchanged keeps the filing, so a kept render's
    `none` can go stale for the plan's whole TTL; the apply's own re-render refuses it plan-changed before any write
    when the blob has gone (aws.fresh_check, apply.reuse_holds)."""
    return (rec["deployment"], rec["plan_hash"], rec["created_at"], rec["nonce"])


class Renders:
    """gpubox ui's own renders of the pending plans (P6 salvage section 3), one per filing (render_key), kept in this
    process's memory, so the page's 5 s poll calls neither AWS nor the Hub. The page shows a plan from its render
    alone, never from its record, and an approval applies that render. A failed render is kept too: its fix shows,
    with a Retry (drop_failed). An entry goes once its plan ends (forget, keep). Two requests never render one plan at
    once: a decision or a Retry waits for a render in progress (get); a listing passes it by (try_get)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._done: dict[RenderKey, Render] = {}
        self._busy: dict[RenderKey, threading.Lock] = {}

    def peek(self, rec: dict) -> Render | None:
        """The filing's render, if it has one: never a render."""
        with self._lock:
            return self._done.get(render_key(rec))

    def _busy_lock(self, key: RenderKey) -> threading.Lock:
        with self._lock:
            return self._busy.setdefault(key, threading.Lock())

    def _fill(self, key: RenderKey, rec: dict) -> Render:
        """With the key's busy lock held: its render, made now if there is none (AWS and the Hub, never under the
        cache's own lock)."""
        with self._lock:
            done = self._done.get(key)
        if done is None:
            done = _render(rec)
            with self._lock:
                self._done[key] = done
        return done

    def get(self, rec: dict) -> Render:
        key = render_key(rec)
        with self._busy_lock(key):
            return self._fill(key, rec)

    def try_get(self, rec: dict) -> Render | None:
        """get, unless another request is rendering it now: then None (a listing doesn't wait on it; M5)."""
        key = render_key(rec)
        busy = self._busy_lock(key)
        if not busy.acquire(blocking=False):
            return None
        try:
            return self._fill(key, rec)
        finally:
            busy.release()

    def edited(self, rec: dict) -> Render:
        """The filing's own plan no longer has its hash (fix 1, M3: checked on every poll, offline): its render
        becomes plan-changed, with Approve off, and its one plan-changed event is written the first time (via ui;
        I2). No render is made for it. Its cached plan-changed stands while the record carries its mark (fix 3,
        M-b: consent.CHANGED_MARK, a hint); without it the finding is made, and noted, again."""
        key = render_key(rec)
        with self._lock:
            done = self._done.get(key)
        if done is not None and _changed(done) and rec.get(consent.CHANGED_MARK):
            return done
        r = _refusal(consent.plan_changed(rec, via="ui", log=log_internal))
        with self._lock:
            self._done[key] = r
        return r

    def stale(self, rec: dict) -> None:
        """A cached plan-changed render of this filing no longer stands once the record has lost its mark (fix 3,
        M-b: the agent planned again, unchanged, so write_pending took the mark away; or the agent stripped it): it
        goes, so the next render checks the plan again. Plan-changed never stays stuck on a filing."""
        key = render_key(rec)
        with self._lock:
            if _changed(self._done.get(key)) and not rec.get(consent.CHANGED_MARK):
                del self._done[key]

    def drop_failed(self, rec: dict) -> None:
        """Retry: a render that failed in a way a Retry can help (`retry`, so never plan-changed: N1) goes, so the next
        get renders again; one that worked stays (once per filing)."""
        key = render_key(rec)
        with self._lock:
            if key in self._done and self._done[key].retry:
                del self._done[key]

    def forget(self, dep: str, h: str) -> None:
        """The plan ended (refused, applied): its renders go with it, every filing's."""
        with self._lock:
            for store in (self._done, self._busy):
                for key in [k for k in store if k[:2] == (dep, h)]:
                    del store[key]

    def keep(self, keys: set[RenderKey]) -> None:
        """Only the filings still listed keep their renders: the others ended (superseded, expired, used up)."""
        with self._lock:
            for store in (self._done, self._busy):
                for key in [k for k in store if k not in keys]:
                    del store[key]


def _given(found):
    if isinstance(found, Exception):
        raise found
    return found


def _refused(e: GpuboxError) -> JSONResponse:
    return JSONResponse({"error": browser_error(e)}, status_code=ERROR_STATUS.get(e.code, 400))


def _valid(request: Request) -> tuple[str, str] | None:
    dep, h = request.path_params["deployment"], request.path_params["plan_hash"]
    return (dep, h) if ids.is_id(dep) and HASH_RE.fullmatch(h) else None


def _no_such_plan() -> JSONResponse:
    return deny(404, "no-pending-plan", "no such pending plan", "re-run the command to make a plan")


def _live(dep: str, h: str, *, live: frozenset[str] = consent.LIVE) -> dict:
    """The pending record of (dep, h) when its identity fields hold (consent.PendingPlan.load_checked) and its plan hasn't
    ended (`live`); else the error that says so."""
    rec = consent.PendingPlan(dep, h).load_checked()
    status = consent.PendingRecord.from_dict(rec).effective_status()
    if status not in live:  # a plan that ended: nothing to show (Task 17 re-review N2-2)
        raise GpuboxError("preflight", status, f"plan {h[:12]} is {status}", consent.FRESH_PLAN)
    return rec


@dataclass(frozen=True)
class ConsentRoutes:
    """/api/consent: the listing the consent page polls, a decision on one plan, its raw requests and its Retry, all
    from this server's own renders (`ctx.renders`)."""

    ctx: UiContext

    def routes(self) -> list[Route]:
        return [
            Route("/api/consent", self.list_consent, methods=["GET"]),
            Route("/api/consent/{deployment}/{plan_hash}", self.decide, methods=["POST"]),
            Route("/api/consent/{deployment}/{plan_hash}/raw", self.raw_route, methods=["GET"]),
            Route("/api/consent/{deployment}/{plan_hash}/retry", self.retry_route, methods=["POST"]),
        ]

    def _item(self, rec: dict, now: datetime, lasts: dict, budget: list[int]) -> dict:
        """One listed plan. Of its record only the identity fields show (P6 salvage section 3: the agent can write
        the rest), with the expiry capped (consent.PendingRecord.expiry); everything else is from this server's own render of the
        plan (Renders): where, the cost, the warnings, and the card (design 5.5, escaped). A plan it can't show as
        rendered has `problem` instead: plan-changed (Approve stays off), or the render's error with its fix and a
        Retry. An applying plan is a count, never a card (N2-3). The record's own plan is checked on every poll (fix
        1, M3), offline. A plan not rendered yet is rendered only while the listing's `budget` lasts (M5: one, the
        oldest first); until then it lists with `rendered` false, no card and no problem."""
        renders = self.ctx.renders
        held = consent.PendingRecord.from_dict(rec)
        status = held.effective_status(now)
        item = {
            "deployment": rec["deployment"],
            "command": rec["command"],
            "plan_hash": rec["plan_hash"],
            "account": None,
            "region": None,
            "created_at": rec["created_at"],
            "expires_at": now_ts(held.expiry()),
            "status": status,
            "approvable": False,
            "nonce": rec["nonce"],  # P6 design 5.4 step 7: what the page approves with
            "card": None,
            "problem": None,
            "rendered": False,
        }
        if status != consent.RecordStatus.PENDING:
            return item
        if held.intact():
            renders.stale(rec)  # fix 3, M-b: a plan-changed render whose mark went is checked again
            r = renders.peek(rec)
        else:
            r = renders.edited(rec)
        if r is None and budget[0] > 0:
            budget[0] -= 1
            r = renders.try_get(rec)  # None while another request renders it: the next poll shows it
        if r is None:
            return item
        if r.fresh is None:
            return {**item, "rendered": True, "problem": {**(r.problem or {}), "retry": r.retry}}
        last, deployed = _given(lasts[rec["deployment"]])
        card = ConsentView({"plan": r.fresh}, last, deployed).card()
        # every key the item had: test_t2_e2e_cli reads account and region
        return {**item, **browser_view(r.fresh), "approvable": True, "card": card, "rendered": True}

    def _listing(self) -> Response:
        """GET /api/consent's answer, built in a worker thread (Task 17 review M-7: a big plan's card is no work for
        the event loop; P6 T2: nor is a render, which only a plan not rendered yet needs). A record that fails its
        identity checks (consent.list_records) is listed under `damaged`, by its folder and file name and why; one
        whose card can't be built (review M-11) by its bug's traceback ID (the traceback to gpubox ui's terminal).
        The other plans still list."""
        now = datetime.now(timezone.utc)
        recs, bad = consent.list_records(now)
        self.ctx.renders.keep({render_key(r) for r in recs})
        budget = [1]  # renders this listing may make (fix 1, M5): the oldest plan not rendered yet; later polls, more
        lasts: dict[str, object] = {}  # each deployment's plan.json and last deploy (state.last_deploy), read once
        for rec in recs:
            dep = rec["deployment"]
            if dep not in lasts:
                lasts[dep] = read_or_error(lambda d: (state.last_plan(d), state.last_deploy(d)), dep)
        items, damaged = [], []
        for rec in recs:
            try:
                items.append(self._item(rec, now, lasts, budget))
            except Exception as e:
                log_internal(e)
                error = terminal.internal(e)[1]
                where = {"deployment": shown(rec["deployment"]), "plan_hash": shown(rec["plan_hash"])}
                damaged.append({**where, "error": error, "refusable": False})  # sound: refused with its nonce
        for d in bad:
            err = GpuboxError("preflight", "damaged-record", consent.damaged_cause(d["cause"]), consent.DAMAGED_FIX)
            where = {"deployment": shown(d["deployment"]), "plan_hash": shown(d["plan_hash"])}
            # fix 3, M-a: the person can refuse it by its folder and file name (consent.PendingPlan.refuse, with no nonce)
            damaged.append({**where, "error": browser_error(err), "refusable": d["refusable"]})
        # fix 4, Nit 1: an agent's loop of bad files lists DAMAGED_SHOWN of them (each a Refuse), and counts the rest
        shown_part, more = damaged[: consent.DAMAGED_SHOWN], max(0, len(damaged) - consent.DAMAGED_SHOWN)
        return JSONResponse({"v": 1, "pending": items, "damaged": shown_part, "damaged_more": more})

    async def list_consent(self, request: Request) -> Response:
        return await run_in_threadpool(self._listing)

    def _raw(self, dep: str, h: str) -> Response:
        try:
            rec = _live(dep, h)
        except GpuboxError as e:
            return _refused(e)
        r = self.ctx.renders.get(rec)  # the plan this server rendered and shows, never the record's own (P6 T2)
        if r.fresh is None:
            return JSONResponse({"error": r.problem}, status_code=r.status)
        return JSONResponse({"v": 1, "plan_hash": shown(rec["plan_hash"]), "raw_text": raw_text(r.fresh)})

    async def raw_route(self, request: Request) -> Response:
        """GET /api/consent/<id>/<H>/raw: the card's "Show raw requests", for that one plan (Task 17 review M-7: the
        listing the page polls holds no raw requests). The rendered plan's requests as sent, printable ASCII."""
        found = _valid(request)
        if found is None:
            return _no_such_plan()
        try:
            return await run_in_threadpool(self._raw, *found)
        except Exception as e:
            return internal(e)

    def _retry(self, dep: str, h: str) -> Response:
        try:
            rec = _live(dep, h, live=frozenset({consent.RecordStatus.PENDING}))
        except GpuboxError as e:
            return _refused(e)
        self.ctx.renders.drop_failed(rec)
        r = self.ctx.renders.get(rec)
        status = "rendered" if r.fresh is not None else "failed"
        return JSONResponse({"v": 1, "deployment": dep, "plan_hash": h, "status": status})

    async def retry_route(self, request: Request) -> Response:
        """POST /api/consent/<id>/<H>/retry: the Retry of a plan whose render failed (P6 salvage section 3): it is
        rendered again, now; a render that worked stays as it was. The listing then shows the outcome."""
        found = _valid(request)
        if found is None:
            return _no_such_plan()
        try:
            return await run_in_threadpool(self._retry, *found)
        except Exception as e:
            return internal(e)

    def _claim(self, dep: str, h: str, nonce: str) -> Response:
        """An approval on the page: the record checked under the lock with the page's nonce (a stale tab renders
        nothing), then the render the page showed (Renders: plan-changed or the render's error refuse it), its target,
        the apply lock and the claim (begin_apply re-validates under the pending-dir lock: a plan that ended since is
        gone; Task 17 re-review N3-5). The apply runs that render, in a worker thread."""
        renders = self.ctx.renders
        lock, pending = None, consent.PendingPlan(dep, h)
        try:
            rec = pending.approvable(nonce=nonce, via="ui", log=log_internal)
            r = renders.get(rec)
            if r.fresh is None:
                return JSONResponse({"error": r.problem}, status_code=r.status)
            if not gate.passed(r.fresh.get("gate")):  # R9: only the words typed in gpubox approve apply it
                return _refused(
                    GpuboxError(
                        "preflight",
                        "gate-needs-terminal",
                        "this plan's eval gate failed: only an override typed in your own terminal applies it",
                        f'run gpubox approve and type "{gate.OVERRIDE}", or refuse it here',
                    )
                )
            target = targets.get(r.fresh["target"])
            lock = consent.ApplyLock(dep).acquire()
            approval, claimed = pending.begin_apply(via="ui", nonce=nonce, log=log_internal)
        except GpuboxError as e:
            if lock is not None:
                lock.release()
            return _refused(e)
        except Exception as e:  # a fault nothing classifies (an events file gpubox can't write): no apply started and
            if lock is not None:  # nothing was claimed (begin_apply writes the claim last), so the lock goes too
                lock.release()
            return internal(e)
        worker = threading.Thread(
            target=_run_apply,
            args=(target, {**claimed, "plan": r.fresh}, approval, lock, lambda: renders.forget(dep, h)),
            name=f"apply-{dep}",
        )
        APPLIES.add(worker)
        worker.start()
        return JSONResponse({"v": 1, "status": "applying", "deployment": dep, "plan_hash": h}, status_code=202)

    async def decide(self, request: Request) -> Response:
        found = _valid(request)
        if found is None:
            return _no_such_plan()
        dep, h = found
        try:
            body = json.loads(await read_capped(request, SMALL_BODY))
        except (ValueError, GpuboxError, ClientDisconnect):  # a client that went away gets an answer nobody reads
            body = None
        if (
            not isinstance(body, dict)
            or not isinstance(body.get("approve"), bool)
            or not isinstance(body.get("nonce"), str)
        ):
            return deny(400, "bad-request", 'the body must be {"approve": true|false, "nonce": "..."}', "")
        if body["approve"]:
            # a render may call AWS: never on the loop
            return await run_in_threadpool(self._claim, dep, h, body["nonce"])
        try:
            refuse = consent.PendingPlan(dep, h).refuse
            await run_in_threadpool(refuse, via="ui", nonce=body["nonce"])  # a flock: off the loop
        except GpuboxError as e:
            return _refused(e)
        except Exception as e:
            return internal(e)
        self.ctx.renders.forget(dep, h)  # the plan ended
        return JSONResponse({"v": 1, "status": "refused", "deployment": dep, "plan_hash": h})
