"""The consent gate and the pending-plan hand-off (spec section 7; P6 salvage, section 1). No flag, env var or config
file skips it.

A gated command never prompts (R10): it files a pending plan (deployments/<id>/pending/<hash>.json, with a 128-bit
nonce) and exits needs-approval. The person approves in a process they started: `gpubox approve` in their own
terminal, or the consent page of their `gpubox ui`. That process applies the plan (run_claimed). Consent is a check
the coding agent agrees to respect, not a lock: the agent runs as the person.

The pending record is untrusted input (P6 salvage section 3): a process the agent controls writes it, and the agent
can edit it. So the approving process checks its identity fields (check_record), renders the plan itself (rendered:
targets.rerender), shows that render's card only, and refuses `plan-changed` when the render's hash isn't the one
the plan was filed under.
"""

from __future__ import annotations

import contextlib
import fcntl
import hmac
import json
import os
import re
import secrets
import stat
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, NoReturn

from gpubox import safe_read, state, terminal
from gpubox.config import TARGETS
from gpubox.errors import GpuboxError, NeedsApproval
from gpubox.escape import cut_shown, printable, shown
from gpubox.events import (
    APPROVE_AT,
    HASH_PATTERN,
    TERMINAL_PHASE,
    TS_PATTERN,
    Emitter,
    now_ts,
    parse_ts,
    read_events,
    until_terminal,
)
from gpubox.gate import passed as gate_passed
from gpubox.ids import is_id
from gpubox.ledger import Ledger
from gpubox.plan import HASHED, plan_hash as compute_hash
from gpubox.targets.base import Command

if TYPE_CHECKING:
    from collections.abc import Callable

# APPROVE_AT is events.APPROVE_AT: the gate's event and result carry it (a failed eval gate: its gpubox approve only),
# whose items both schemas allow (one list, P6 T2).
TTL = timedelta(minutes=30)  # hard-coded in M1a (spec section 7)
TARGET_FIELDS = (
    "account",
    "region",
    "context",
    "cluster_arn",
    "cluster_server",
    "cluster_ca_sha256",
    "namespace",
    "hyperpod_arn",
)
FRESH_PLAN = "re-run the command to make a fresh plan"


class RecordStatus(str, Enum):
    """A pending record's state. Formats as its bare value on every Python (no StrEnum on 3.10)."""

    PENDING = "pending"
    APPLYING = "applying"  # claimed: never touched again (5.6)
    SUPERSEDED = "superseded"
    EXPIRED = "expired"

    __str__ = str.__str__
    __format__ = str.__format__


LIVE = frozenset({RecordStatus.PENDING, RecordStatus.APPLYING})  # the states that are listed: every other has ended
VIA_WORDS = {"approve": "gpubox approve", "ui": "gpubox ui"}  # where a decision was made, as its event says it
# Above the card in gpubox approve and on the consent page (P6 salvage sections 1 and 3): what consent is, and no more.
RECORD_FIELDS = ("deployment", "command", "plan_hash", "status", "created_at", "expires_at")  # every record's text
# What targets.rerender reads of a record's plan: these three, text or none (check_record), and RISK_INPUT, read as a
# boolean only (whether the plan took --accept-quality-risk). quality_risk is hashed, so a fresh render with another
# value is another plan (plan-changed), and the card shows it on the quality line (merge review consent-2).
PLAN_INPUTS = ("app_dir", "region", "instance_type")
RISK_INPUT = "quality_risk"
HASH_RE, TS_RE = re.compile(HASH_PATTERN), re.compile(TS_PATTERN)  # the events schema's; TS_RE: now_ts's form only
UNREADABLE = "it can't be read as a pending record"
DAMAGED_FIX = "ask your agent to run the command again: it files a fresh plan"
PLAN_CHANGED_FIX = "ask your agent to plan again"  # the person's words; the event tells the agent PLAN_AGAIN
PLAN_AGAIN = "plan again"
APPROVE_AGAIN = "ask the person to approve the new filing of the plan"  # a same-hash filing that ended (R2)
REFUSED_FIX = "nothing changed; re-run the command to plan again"
# The most of a pending record gpubox reads (fix 1, M6): above a 6 MiB smoke body's base64 and a bundle's file list.
RECORD_CAP = 32 * 2**20
# The most a render's refusal shows of itself, cause and fix each (fix 1, M1): it can quote what the record gave it.
PROBLEM_SHOWN = 400
# The most damaged records the consent page's listing names, each with its Refuse (fix 4, Nit 1): the rest are counted.
DAMAGED_SHOWN = 10


@dataclass(frozen=True)
class Approval:
    deployment: str
    plan_hash: str
    via: str  # approve | ui | fixture
    at: str


def _now(now: datetime | None) -> datetime:
    return now or datetime.now(timezone.utc)


def _records(pdir: Path) -> list[Path]:
    """The record files of a pending folder (<H>.json), oldest name first."""
    return sorted(pdir.glob("*.json"))


def _deployments() -> Path:
    """~/.gpubox/deployments as its real path: the person's own links up to it are followed, and none below it."""
    return Path(os.path.realpath(state.root() / "deployments"))


def _pending_fd(dep: str) -> int:
    """deployments/<dep>/pending, opened no-follow one folder at a time from the deployments folder down (fix 4, Nit
    2): a pending folder that is a link, or that sits in a deployment folder that is one, is refused (damaged-record),
    so nothing is read, listed, refused or removed through it as `dep`'s, however the agent linked it to another
    deployment's sound plans. The caller closes the fd."""
    try:
        return safe_read.open_dir(_deployments(), PurePosixPath(dep, "pending"), shown=f"the pending folder of {dep}")
    except GpuboxError:
        raise GpuboxError(
            "preflight",
            "damaged-record",
            f"the pending folder of {shown(dep)} isn't a folder of its own: it is a link, or in a folder that is one",
            "remove the link by hand; gpubox reads and removes nothing through it",
        ) from None


def _own_pending(dep: str) -> bool:
    """Whether deployments/<dep>/pending is a folder of its own (_pending_fd opens it)."""
    try:
        os.close(_pending_fd(dep))
    except GpuboxError:
        return False
    return True


def _all_records() -> list[Path]:
    """Every record under ~/.gpubox/deployments/<id>/pending/, for each folder named by a deployment ID whose pending
    folder is its own (fix 4, Nit 2: never a link); the index isn't read."""
    deployments = state.root() / "deployments"
    if not deployments.is_dir():
        return []
    dirs = sorted(p / "pending" for p in deployments.iterdir() if is_id(p.name) and _own_pending(p.name))
    return [path for pdir in dirs for path in _records(pdir)]


def _load(path: Path):
    """A pending record's JSON (deployments/<id>/pending/<name>), read as the untrusted input it is (fix 1, M6):
    safe_read's no-follow, capped read of one regular file with one link, walked no-follow from the deployments
    folder down (fix 4, Nit 2: a linked pending or deployment folder is refused too). A link (to /dev/zero, say), a
    FIFO, a device or a file over RECORD_CAP is refused (a GpuboxError) before anything is read or waited on; a file
    that went is FileNotFoundError. Not JSON is ValueError, and so is JSON nested past the parser's stack."""
    data = safe_read.read_file(
        _deployments(),
        PurePosixPath(path.parent.parent.name, path.parent.name, path.name),
        shown=f"the pending record {shown(path.name)}",
        cap=RECORD_CAP,
    )
    if data is None:
        raise FileNotFoundError(path)
    try:
        return json.loads(data)
    except RecursionError:  # a RuntimeError, which the callers' ValueError catch misses (audit core.3)
        raise ValueError(f"{path.name} is nested too deep") from None


@dataclass(frozen=True)
class PendingRecord:
    """What a record's state is read from: its RECORD_FIELDS and its plan (a missing one is empty: intact() is then
    False). expiry and effective_status need a record with every RECORD_FIELDS key (_load_or_none's, or one
    check_record passed). The record itself stays the JSON object on disk, which from_dict never changes."""

    deployment: str
    command: str
    plan_hash: str
    status: str
    created_at: str
    expires_at: str
    plan: Any = None  # untrusted: intact() checks it

    @classmethod
    def from_dict(cls, rec: dict) -> PendingRecord:
        return cls(**{k: rec.get(k, "") for k in RECORD_FIELDS}, plan=rec.get("plan"))

    def expiry(self) -> datetime:
        """When a pending plan stops being approvable: its expires_at, but never later than its creation plus TTL (P6
        salvage section 3: the agent can write a later expires_at, and a plan stays approvable 30 minutes at most). A
        creation time that can't be read caps nothing here: such a record is damaged (check_record), never shown or
        claimed."""
        end = parse_ts(self.expires_at)
        try:
            return min(end, parse_ts(self.created_at) + TTL)
        except (TypeError, ValueError):
            return end

    def effective_status(self, now: datetime | None = None) -> str:
        if self.status == RecordStatus.PENDING and _now(now) >= self.expiry():
            return RecordStatus.EXPIRED
        return self.status

    def intact(self) -> bool:
        """Whether a record's own plan still has the hash it was filed under. A plan the agent rewrote into something
        that isn't a plan (a smoke request that isn't one) doesn't."""
        try:
            return self.plan.get("plan_hash") == self.plan_hash == compute_hash(self.plan)
        except (AttributeError, KeyError, TypeError, ValueError):
            return False


def damaged_cause(why: str) -> str:
    """A damaged record's cause, as gpubox approve, the page and a refused claim say it."""
    return f"the pending record is damaged: {why}"


def _emit_failed(dep: str, h: str, code: str, cause: str, fix: str, via: str | None = None) -> GpuboxError:
    err = GpuboxError("preflight", code, cause, fix)
    detail = {"plan_hash": h, **({"via": via} if via else {})}
    Emitter(dep, path=state.events_path(dep), json_out=False, echo=False).emit("consent", "failed", detail, error=err)
    return err


def _load_or_none(path: Path) -> dict | None:
    """A pending record, or None when it can't be read as one (not JSON, not an object, or missing a field every
    record has): a damaged file is skipped by every listing, so it can't stop the page or gpubox approve."""
    try:
        rec = _load(path)
    except (GpuboxError, OSError, ValueError):  # safe_read's refusals (a link, a FIFO, over the cap) are GpuboxErrors
        return None
    if not isinstance(rec, dict) or not all(isinstance(rec.get(k), str) for k in RECORD_FIELDS):
        return None
    return rec


def _end(path: Path, rec: dict, status: RecordStatus, cause: str) -> GpuboxError:
    """End a pending plan as expired or superseded, with its `consent failed` event, under the caller's pending-dir
    lock. The event comes first (fix round 4): an event that fails changes nothing, so the next sweep or plan
    announces it again, once; ended first, a failed event was lost for good (a plan ends once), and an agent waiting
    on that plan waited on. An expired plan stays unapprovable meanwhile: its expiry is its timestamp
    (effective_status)."""
    err = _emit_failed(rec["deployment"], rec["plan_hash"], status, cause, FRESH_PLAN)
    state.atomic_write_json(path, {**rec, "status": status})
    return err


def _filed_again(dep: str, h: str) -> None:
    """The end of a filing that the same plan, filed again, replaces (write_pending): its `consent failed superseded`,
    under the folder's and the file's identity (a damaged record's own fields aren't believed)."""
    _emit_failed(
        dep,
        h,
        RecordStatus.SUPERSEDED,
        f"plan {h[:12]} was filed again: the new filing waits for approval",
        APPROVE_AGAIN,
    )


def _supersede_others(pdir: Path, doc: dict, now: datetime) -> None:
    """Re-running a command replaces its older pending plans (spec 7.6): a newer plan of the same command ends every
    older one that still waits. Call with the pending-dir lock held. A damaged record is passed over."""
    for other_path in _records(pdir):
        other = _load_or_none(other_path)
        if other is None or other["plan_hash"] == doc["plan_hash"] or other["command"] != doc["command"]:
            continue
        if PendingPlan.at(other_path).check_record(other, now) is not None:  # damaged: none of it is believed
            continue
        if PendingRecord.from_dict(other).effective_status(now) == RecordStatus.PENDING:
            _end(
                other_path,
                other,
                RecordStatus.SUPERSEDED,
                f"plan {other['plan_hash'][:12]} was replaced by a newer plan",
            )


def write_pending(doc: dict, now: datetime | None = None) -> dict:
    """A pending plan in deployments/<id>/pending/<H>.json: the plan, its expiry and a 128-bit nonce. An unchanged
    plan keeps its record, nonce and expiry, so planning again doesn't reset the person's review; one that is being
    applied is never touched (5.6). One that expired is announced and filed afresh, with a new nonce.

    Planning again is also how the agent answers plan-changed (re-review 1, R2), so the same plan filed again
    replaces a pending record the approving processes can't approve: one that is damaged (check_record) and one whose
    own plan no longer has its hash (an agent's edit). Its filing ends with `consent failed superseded` (the event
    first, as _end's), and the new record has a new nonce and a fresh created_at, so gpubox approve and the page
    render it afresh (the page's renders are keyed by the filing) and can approve it. A sound record planned again
    unchanged is kept whatever was found of it (fix 3, M-b: no event is read for it): only its plan-changed mark goes
    (CHANGED_MARK), which tells the approving side that its cached plan-changed render no longer stands, so its next
    render checks the plan again, and that a later finding is told to the agent again."""
    now, dep, h = _now(now), doc["deployment"], doc["plan_hash"]
    pdir = state.pending_dir(dep)
    with state.dir_lock(pdir):
        _supersede_others(pdir, doc, now)
        path = pdir / f"{h}.json"
        rec = _load_or_none(path) if path.exists() else None
        if rec is not None:
            if rec["status"] == RecordStatus.APPLYING:  # being applied: never touched (5.6)
                return rec
            if PendingPlan(dep, h).check_record(rec, now) is not None:  # damaged: replaced, its filing ended if waiting
                if rec["status"] == RecordStatus.PENDING:
                    _filed_again(dep, h)
            else:
                held = PendingRecord.from_dict(rec)
                status = held.effective_status(now)
                if status == RecordStatus.PENDING:
                    if held.intact():  # same hash while pending: re-emit it, keep its nonce and expiry
                        if CHANGED_MARK in rec:
                            rec = {k: v for k, v in rec.items() if k != CHANGED_MARK}
                            state.atomic_write_json(path, rec)
                        return rec
                    _filed_again(dep, h)
                elif status == RecordStatus.EXPIRED and rec["status"] == RecordStatus.PENDING:
                    _end(path, rec, RecordStatus.EXPIRED, f"plan {h[:12]} expired after 30 minutes")
        rec = {
            "v": 1,
            "deployment": dep,
            "command": doc["command"],
            "plan_hash": doc["plan_hash"],
            "created_at": now_ts(now),
            "expires_at": now_ts(now + TTL),
            "status": RecordStatus.PENDING,
            "target": doc["target"],
            **{k: doc[k] for k in TARGET_FIELDS if k in doc},
            "price_per_hour": doc["price_per_hour"],
            "nonce": secrets.token_hex(16),
            "plan": doc,
        }
        state.atomic_write_json(path, rec)
        return rec


@dataclass(frozen=True)
class PendingPlan:
    """One filing: the record deployments/<dep>/pending/<plan_hash>.json, and every decision on it. The record is
    untrusted (P6 salvage section 3): each decision loads it, checks its identity fields against this folder and file
    name (check_record) and its state, under the pending-dir lock. The approving processes keep their own apply lock,
    thread and answer: gpubox approve and gpubox ui each call these steps in their own order."""

    dep: str
    plan_hash: str

    @classmethod
    def at(cls, path: Path) -> PendingPlan:
        """The filing a record file is filed as: its deployment folder's name and its file's stem."""
        return cls(path.parent.parent.name, path.stem)

    @property
    def path(self) -> Path:
        return state.pending_dir(self.dep) / f"{self.plan_hash}.json"

    def check_record(self, rec: dict, now: datetime | None = None) -> str | None:
        """Why this filing's record can't be shown or claimed, or None when it can (P6 salvage section 3). The record
        is untrusted input: a process the agent controls writes it, and the agent can edit it. So gpubox approve and
        gpubox ui show nothing of it beyond its identity fields, and check those first: its deployment an ID equal to
        its folder's name, its plan hash 64 hex characters equal to its file's stem, its command and target known
        values, its times gpubox's timestamps and its creation not in the future, the three text inputs a fresh render
        takes from its plan (PLAN_INPUTS) text or none (the fourth, RISK_INPUT, is read as a boolean and bound by the
        hash), and a nonce for its approval to bind to. Its expiry is capped (PendingRecord.expiry), so a later
        expires_at isn't damage: it just isn't believed."""
        if not all(isinstance(rec.get(k), str) for k in RECORD_FIELDS):
            return UNREADABLE
        dep, h, target = rec["deployment"], rec["plan_hash"], rec.get("target")
        if not (is_id(dep) and dep == self.dep):
            return "its deployment isn't the folder it is filed in"
        if not (HASH_RE.match(h) and h == self.plan_hash):
            return "its plan hash isn't its file name"
        if rec["command"] not in tuple(Command):
            return "its command isn't deploy, stop, start, idle, down, benchmark or train"
        if not (isinstance(target, str) and target in TARGETS):
            return "its target isn't one gpubox knows"
        try:
            if not (TS_RE.match(rec["created_at"]) and TS_RE.match(rec["expires_at"])):
                raise ValueError(rec["created_at"])
            created = parse_ts(rec["created_at"])
            parse_ts(rec["expires_at"])
        except ValueError:
            return "its times aren't gpubox's timestamps"
        if created > _now(now):
            return "it says it was filed in the future"
        p = rec.get("plan")
        if not isinstance(p, dict) or any(p.get(k) is not None and not isinstance(p[k], str) for k in PLAN_INPUTS):
            return "its plan's app dir, region or instance type isn't text"
        # Fix 1, I1: neither is hashed at the top level, and the command decides apply or teardown; the render reads both.
        if p.get("command") != rec["command"]:
            return "its command isn't its plan's"
        if p.get("deployment") != dep:
            return "its deployment isn't its plan's"
        if not isinstance(rec.get("nonce"), str):
            return "it has no nonce to bind its approval to"
        return None

    def _checked(self, rec, now: datetime | None) -> dict:
        """The record, when check_record passes it; else damaged-record, before anything is shown, claimed or
        written."""
        why = self.check_record(rec, now) if isinstance(rec, dict) else UNREADABLE
        if why is not None:
            raise GpuboxError("preflight", "damaged-record", damaged_cause(why), DAMAGED_FIX)
        return rec

    def load(self):
        """The record as _load reads it: no-pending-plan when there is none, and damaged-record when it can't be read
        as one (fix 1, M2 and M6), so a decision on it is refused, never a crash. What it holds is still unchecked
        (load_checked)."""
        try:
            return _load(self.path)
        except FileNotFoundError:
            raise GpuboxError(
                "preflight", "no-pending-plan", f"no pending plan {self.plan_hash[:12]} for {self.dep}", FRESH_PLAN
            ) from None
        except (GpuboxError, OSError, ValueError):
            raise GpuboxError("preflight", "damaged-record", damaged_cause(UNREADABLE), DAMAGED_FIX) from None

    def load_checked(self, now: datetime | None = None) -> dict:
        """The record, when check_record passes its identity fields; damaged-record otherwise (P6 salvage section 3)."""
        return self._checked(self.load(), now)

    def _check_nonce(self, rec: dict, nonce: str | None, via: str | None = None) -> None:
        """The nonce the page was given (or the record `gpubox approve` showed) must be the record's (constant time);
        None: no page (a library caller). gpubox approve's refusal says so in a terminal's words: there is no page."""
        if nonce is not None and not hmac.compare_digest(nonce.encode(), str(rec.get("nonce", "")).encode()):
            if via == "approve":
                since, fix = (
                    "gpubox approve showed it",
                    "run gpubox approve again, review the plan as it is now, then approve",
                )
            else:
                since, fix = "this page loaded", "reload the page, review the plan again, then approve"
            raise GpuboxError(
                "preflight", "stale-nonce", f"plan {self.plan_hash[:12]} was filed again or replaced since {since}", fix
            )

    def _approvable(
        self,
        now: datetime | None,
        *,
        nonce: str | None = None,
        via: str | None = None,
        log: Callable[[BaseException], str] | None = None,
    ) -> dict:
        """Validate the plan for approval: its identity fields (check_record), its state, the nonce the page was given
        (when one is presented) and the hash. Call with the pending-dir lock held. `log`: plan_changed's."""
        dep, h, path = self.dep, self.plan_hash, self.path
        rec = self._checked(self.load(), now)  # before anything is shown, written or claimed
        held = PendingRecord.from_dict(rec)
        status = held.effective_status(now)
        if status == RecordStatus.EXPIRED:
            if rec["status"] == RecordStatus.PENDING:
                raise _end(path, rec, RecordStatus.EXPIRED, f"plan {h[:12]} expired after 30 minutes")
            raise GpuboxError("preflight", "expired", f"plan {h[:12]} expired", FRESH_PLAN)
        if status == RecordStatus.SUPERSEDED:
            raise GpuboxError(
                "preflight",
                "superseded",
                f"plan {h[:12]} was replaced by a newer plan",
                "approve the newest plan instead",
            )
        if status == RecordStatus.APPLYING:
            raise GpuboxError(
                "preflight",
                "applying",
                f"plan {h[:12]} is already being applied",
                f"follow it with: gpubox events --follow -d {dep}",
            )
        self._check_nonce(rec, nonce, via)
        if not held.intact():
            raise plan_changed(rec, via=via, always=True, locked=True, log=log)
        return rec

    def approvable(
        self,
        *,
        now: datetime | None = None,
        nonce: str | None = None,
        via: str | None = None,
        log: Callable[[BaseException], str] | None = None,
    ) -> dict:
        """Validate the plan for approval under the pending-dir lock (with the page's nonce, when given), and return
        the record checked there. gpubox ui renders the plan from it before it claims (Task 17 re-review N3-5; P6 T2):
        a plan that ended after this is no longer pending, and begin_apply's own check refuses it (409). `via`: where
        it was asked, for the plan's one plan-changed event; `log`: where that event's failure's traceback goes."""
        with state.dir_lock(state.pending_dir(self.dep)):
            return self._approvable(now, nonce=nonce, via=via, log=log)

    def approve(self, *, via: str, now: datetime | None = None) -> Approval:
        """Validate only (library tests, through the approve_plan fixture)."""
        self.approvable(now=now, via=via)
        return Approval(self.dep, self.plan_hash, via, now_ts(_now(now)))

    def begin_apply(
        self,
        *,
        via: str,
        now: datetime | None = None,
        nonce: str | None = None,
        emitter: Emitter | None = None,
        log: Callable[[BaseException], str] | None = None,
    ) -> tuple[Approval, dict]:
        """Approve and claim the plan in one locked step: `consent succeeded` is emitted, then the record becomes
        `applying`, so it can't be approved or refused again. Call it with the apply lock held, as gpubox ui and
        `gpubox approve` do: an apply holds it from before its consent until after its terminal event
        (end_dead_apply). `emitter`: the caller's, so `gpubox approve` knows from its `last` that the approval is on
        record; else a silent one. Its events are written here and shown by the caller (Emitter.show_unshown) once
        this returns: never under the pending-dir lock, which gpubox ui's decisions wait on, while a stopped terminal
        (Ctrl-S) or a stalled pipe holds a write (review minor 3).

        The event comes before the claim, both under the pending-dir lock (Task 12 re-review 3, B1): an event that
        fails changes nothing, so the plan is approvable again, with its nonce. A claim whose own write fails after its
        event (a full disk) ends its consent with a `failed` event, write-failed, so no follow waits on an apply that
        never starts, and the record stays `pending` too. So an apply starts only from a claim that was written, and
        one approval claims once. Returns the claimed record. `log`: where a plan-changed event's failure's traceback
        goes (plan_changed)."""
        dep, h = self.dep, self.plan_hash
        em = emitter or Emitter(dep, path=state.events_path(dep), json_out=False, echo=False)
        detail = {"plan_hash": h, "via": via}
        with state.dir_lock(state.pending_dir(dep)):
            path = self.path  # before the event: state.pending_dir sets the folder's mode
            rec = self._approvable(now, nonce=nonce, via=via, log=log)
            em.emit("consent", "succeeded", detail, show=False)
            claimed: dict = {**rec, "status": RecordStatus.APPLYING}
            try:
                state.atomic_write_json(path, claimed)
            except OSError as e:
                err = GpuboxError(
                    "preflight",
                    "write-failed",
                    f"the approval of plan {h[:12]} couldn't be recorded ({e.strerror or type(e).__name__}), so "
                    "nothing was applied",
                    "free disk space under ~/.gpubox (or fix the permissions of its deployments folder), then approve "
                    "again: the plan still waits",
                )
                with contextlib.suppress(GpuboxError, OSError):  # the follow's end, if the events take it
                    em.emit("consent", "failed", detail, error=err, show=False)
                    err.emitted = True
                raise err from None
        return Approval(dep, h, via, now_ts(_now(now))), claimed

    def refuse(self, *, via: str, now: datetime | None = None, nonce: str | None = None) -> None:
        """The person says no: `consent failed refused` ends the agent's wait, and the record goes. A page's refusal
        carries its nonce, checked as an approval's is, so a stale tab refuses nothing. The event comes first, under
        the pending-dir lock (fix round 4, as begin_apply): an event that fails changes nothing, so refusing again
        works. Deleted first, the plan was gone while the person was told it wasn't refused, and the agent was never
        told.

        A damaged record (fix 3, M-a: one check_record refuses, or a file that can't be read as one) is refused by its
        folder and file name alone, since nobody can approve it and none of it is believed, its nonce included: the
        event goes under the folder it sits in (`dep`), and the file itself goes (_remove_damaged). A page that shows
        it as damaged sends an empty nonce, so if the plan was filed again, sound, since, the refusal is stale-nonce.
        While an apply of `dep` holds its apply lock, a damaged record is refused nothing: `applying` (fix 4, N-2). A
        pending folder that isn't its own (a link) is damaged-record, and nothing in it is refused (fix 4, Nit 2)."""
        with state.dir_lock(state.pending_dir(self.dep)):
            fd = _pending_fd(self.dep)
            try:
                self._refuse(fd, via=via, now=now, nonce=nonce)
            finally:
                os.close(fd)

    def _refuse(self, fd: int, *, via: str, now: datetime | None, nonce: str | None) -> None:
        """refuse's decision, under the pending-dir lock, with the pending folder open (no-follow) as `fd`."""
        dep, h, path = self.dep, self.plan_hash, self.path
        try:
            loaded = self.load()
        except GpuboxError as e:
            if e.code != "damaged-record":
                raise
            loaded = None
        rec = loaded if isinstance(loaded, dict) and self.check_record(loaded, now) is None else None
        if rec is None:
            where = VIA_WORDS.get(via, via)
            cause = f"the damaged pending record of plan {h[:12]} was refused in {where}, and removed"
            _remove_damaged(dep, fd, path.name, "refused", cause, REFUSED_FIX, waited=True, via=via)
            return
        status = PendingRecord.from_dict(rec).effective_status(now)
        if status != RecordStatus.PENDING:
            raise GpuboxError(
                "preflight",
                status,
                f"plan {h[:12]} is {status}, so it can't be refused",
                f"follow it with: gpubox events --follow -d {dep}" if status == RecordStatus.APPLYING else FRESH_PLAN,
            )
        self._check_nonce(rec, nonce, via)
        _emit_failed(dep, h, "refused", f"plan {h[:12]} was refused in {VIA_WORDS.get(via, via)}", REFUSED_FIX, via=via)
        os.unlink(path.name, dir_fd=fd)

    def consume(self) -> None:
        """The plan is used up: its record goes, under the pending-dir lock. A second decision on it is
        no-pending-plan."""
        with state.dir_lock(state.pending_dir(self.dep)):
            self.path.unlink(missing_ok=True)

    def run_claimed(
        self,
        target,
        rec: dict,
        approval: Approval,
        em: Emitter,
        lock: ApplyLock,
        *,
        bug: Callable[[BaseException], str],
    ) -> dict:
        """The one apply of the claimed plan (begin_apply's record), for gpubox ui's apply thread and `gpubox approve`
        alike (Task 13: never a second apply path). `down` runs through Target.teardown, the others through
        Target.apply, whose approval gate checks the approval's binding, the plan's hash, a fresh render's hash and
        the session policy before any write. A failure ends with exactly one `failed` event, by end_failed's rule (a
        stop that isn't an Exception is `interrupted`), and is raised again for the caller to report. Then, however it
        ended, the plan is used up (a partial apply needs a new consent, spec 7.6), and the lock goes. What that end
        raises goes to `bug` (logged under its traceback ID), never over the outcome. The command is the plan's own
        (fix 1, I1): both callers pass the plan they rendered, so a record edited after its card showed can't turn a
        deploy into a teardown."""
        command = rec["plan"]["command"]
        phase = TERMINAL_PHASE.get(command, "ready")
        began, waits = em.last, False  # began: the claim's last event; any later one means the apply got started
        try:
            return (target.teardown if command == "down" else target.apply)(rec["plan"], approval, em)
        except BaseException as e:
            # Only a down is reopened, and only before its first event. Every down path (SageMaker, SageMaker and EKS
            # training via approved_down, EKS, Bedrock, cluster) does, before its first `phases.run` event, only
            # local ledger and plan.json writes and reads (checked in each teardown), and a down only deletes what
            # the ledger lists, so a second one creates nothing. Deploy, train, start and the rest are not audited
            # this way (a deploy that crashed could leave a resource a second apply would duplicate): used up.
            untouched = command == "down" and em.last is began
            if (
                isinstance(e, Exception)
                and not isinstance(e, GpuboxError)
                and getattr(e, "gpubox_internal", None) is None
            ):
                waits = untouched and self._reopen(bug)
                e.gpubox_note = (  # pyrefly: ignore[missing-attribute]  read by terminal.internal for its fix
                    ". Nothing changed in AWS, and the plan waits for approval again. Run gpubox status to check"
                    if waits
                    else ". Something may have changed: run gpubox status to see what still bills"
                )
            _ended_failed(em, phase, e, bug)
            raise
        finally:
            try:
                if not waits:
                    self.consume()
            except Exception as e:  # the record stays claimed, so it is never applied again; the lock still goes
                bug(e)
            finally:
                lock.release()

    def _reopen(self, bug: Callable[[BaseException], str]) -> bool:
        """Make a claimed plan pending again (its nonce and expiry stay), under the pending-dir lock. False when that
        fails: the caller then uses the plan up, so it is never applied twice."""
        try:
            with state.dir_lock(state.pending_dir(self.dep)):
                state.atomic_write_json(self.path, {**self.load(), "status": RecordStatus.PENDING})
        except Exception as e:
            bug(e)
            return False
        return True


def _written(path: Path, now: datetime | None) -> datetime | None:
    """When the file at `path` was last written, as far as gpubox believes it: its own mtime (a link's own, never what
    it names), but never later than its ctime or now (fix 4, Nit 1: gpubox never writes a file in the future, and the
    agent can set an mtime but not a ctime, which the kernel sets to when the file last changed, so no later than when
    gpubox first saw it). None when it is gone."""
    try:
        st = os.lstat(path)
    except OSError:
        return None
    return min(datetime.fromtimestamp(min(st.st_mtime, st.st_ctime), timezone.utc), _now(now))


def _damaged_ended(path: Path, now: datetime | None) -> bool:
    """Whether a damaged record's TTL is up (fix 3, M-a): counted from when its file was written (_written), since
    none of its own times are believed."""
    written = _written(path, now)
    return written is not None and _now(now) - written >= TTL


def _remove_damaged(
    dep: str, fd: int, name: str, code: str, cause: str, fix: str, *, waited: bool, via: str | None = None
) -> None:
    """End a damaged record by its own identity alone (fix 3, M-a): its `consent failed <code>` under the folder it
    sits in (`dep`, never the deployment it names), when its file is named by a plan hash and an agent may wait on it
    (`waited`), then the file goes (a link or a FIFO goes itself, never what it names), from the pending folder open
    no-follow as `fd` (fix 4, Nit 2). The event comes first, as _end's. A folder named like a record isn't one: it is
    left, and the refusal says so. Call it under the pending-dir lock, which a claim takes too: while an apply of
    `dep` holds its apply lock (from before its consent until after its terminal event), nothing is ended, and the
    refusal is `applying` (fix 4, N-2), since the record may be that apply's claim, damaged by the agent since."""
    try:
        mode = os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode
    except FileNotFoundError:  # pragma: no cover  listed under the pending-dir lock: only an outside rm since
        return
    if stat.S_ISDIR(mode):
        raise GpuboxError(
            "preflight", "damaged-record", damaged_cause("it is a folder, not a file"), "remove it by hand"
        )
    if ApplyLock.held(dep):
        raise GpuboxError(
            "preflight",
            "applying",
            f"an apply for {dep} is running, so its damaged pending record {shown(name[:12])} is left until it ends",
            f"follow it with: gpubox events --follow -d {dep}",
        )
    stem = name.removesuffix(".json")
    if waited and HASH_RE.match(stem):
        _emit_failed(dep, stem, code, cause, fix, via=via)
    with contextlib.suppress(FileNotFoundError):
        os.unlink(name, dir_fd=fd)


def expire_due(dep: str, now: datetime | None = None) -> int:
    """Announce and end every pending plan of `dep` whose 30 minutes are up. Returns how many expired. A damaged
    record (its times and its deployment aren't believed) ends 30 minutes after its file was written (fix 3, M-a):
    removed by its own identity, with its event under this folder (_remove_damaged), unless an apply of `dep` runs
    (fix 4, N-2). A pending folder that isn't its own (a link) is passed over (fix 4, Nit 2). A record that ended
    (superseded, expired) goes once its expiry is past (audit core.2): every poll and filing reads each one left."""
    pdir, n = state.pending_dir(dep), 0
    with state.dir_lock(pdir):
        try:
            fd = _pending_fd(dep)
        except GpuboxError:
            return 0
        try:
            for path in _records(pdir):
                rec = _load_or_none(path)
                if rec is None or PendingPlan.at(path).check_record(rec, now) is not None:
                    if _damaged_ended(path, now):
                        waited = rec is None or rec["status"] == RecordStatus.PENDING
                        cause = (
                            f"the damaged pending record {path.stem[:12]} was removed 30 minutes after it was written"
                        )
                        with contextlib.suppress(GpuboxError):  # a folder, or an apply runs: left, and not counted
                            _remove_damaged(dep, fd, path.name, RecordStatus.EXPIRED, cause, FRESH_PLAN, waited=waited)
                            n += 1
                    continue
                held = PendingRecord.from_dict(rec)
                if rec["status"] in {RecordStatus.SUPERSEDED, RecordStatus.EXPIRED} and _now(now) >= held.expiry():
                    with contextlib.suppress(FileNotFoundError):
                        os.unlink(path.name, dir_fd=fd)
                elif rec["status"] == RecordStatus.PENDING and held.effective_status(now) == RecordStatus.EXPIRED:
                    _end(path, rec, RecordStatus.EXPIRED, f"plan {rec['plan_hash'][:12]} expired after 30 minutes")
                    n += 1
        finally:
            os.close(fd)
    return n


def _ended_failed(em: Emitter, phase: str, e: BaseException, bug: Callable[[BaseException], str]) -> None:
    """run_claimed's one terminal event for a failure, by end_failed's rule; a stop that isn't an Exception is
    `interrupted`. If writing it raises (a bug: an error that can't be an event), that goes to `bug` under its
    traceback ID and the run ends with that bug's own event instead (fix round 5), never with no terminal event."""
    try:
        if isinstance(e, Exception):
            terminal.end_failed(em, phase, e)
        elif getattr(e, "gpubox_interrupted", None) is None:
            em.emit(phase, "failed", {}, error=terminal.interruption(e, phase))
    except Exception as bad:
        tb_id = bug(bad)
        with contextlib.suppress(Exception):  # nothing more to try: the follow ends it as an interrupted apply
            em.emit(phase, "failed", {"traceback_id": tb_id}, error=terminal.internal(bad)[1])


def list_records(now: datetime | None = None) -> tuple[list[dict], list[dict]]:
    """Every pending or applying plan's record under deployments/<id>/pending/ that check_record passes, oldest first;
    and apart from them the damaged ones, each as {deployment, plan_hash, cause, refusable}: the folder and the file
    name it sits at, why (P6 salvage section 3), and whether the person can refuse it (fix 3, M-a: its file is named
    by a plan hash, so the page's decision path names it). Nothing else of a damaged record is read, and it is never
    shown or claimed. A record that ended (superseded, expired) isn't listed, nor is a damaged one whose TTL is up
    (counted from its file's mtime: expire_due removes it)."""
    good, damaged = [], []
    for path in _all_records():
        rec = _load_or_none(path)
        if rec is not None and rec["status"] not in LIVE:
            continue
        why = UNREADABLE if rec is None else PendingPlan.at(path).check_record(rec, now)
        if why is None:
            good.append(rec)
        elif not _damaged_ended(path, now):
            where = {"deployment": path.parent.parent.name, "plan_hash": path.stem}
            damaged.append({**where, "cause": why, "refusable": bool(HASH_RE.match(path.stem))})
    return sorted(good, key=lambda r: r["created_at"]), damaged


def list_pending(now: datetime | None = None) -> list[dict]:
    """list_records' sound records alone: every pending or applying plan that check_record passes, oldest first."""
    return list_records(now)[0]


def _field_hash(doc: dict, k: str) -> str:
    """One hashed field of a plan as plan_hash covers it (its absence included, the smoke request by its digest)."""
    return compute_hash({k: doc[k]} if k in doc else {})


def _differs(fresh: dict, filed: dict) -> list[str]:
    """The top-level hashed fields (plan.HASHED, in its order) where a fresh render and the filed plan differ: names
    only, gpubox's own, never a value either holds (fix 1, M7)."""
    return [k for k in HASHED if _field_hash(fresh, k) != _field_hash(filed, k)]


PLURAL_FIELDS = {"requests"}  # a hashed field named in the plural: `its requests differ`


def _its(names: list[str]) -> str:
    """`its a differs`, `its requests differ`, `its a and b differ`, `its a, b and c differ`: each name escaped."""
    if len(names) == 1:
        return f"its {shown(names[0])} {'differ' if names[0] in PLURAL_FIELDS else 'differs'}"
    names = [shown(n) for n in names]
    return f"its {', '.join(names[:-1])} and {names[-1]} differ"


def plan_changed(
    rec: dict,
    names: list[str] | None = None,
    *,
    via: str | None = None,
    always: bool = False,
    locked: bool = False,
    log: Callable[[BaseException], str] | None = None,
) -> GpuboxError:
    """plan-changed for a pending record, as the person reads it: its own plan no longer has its hash (`names` None),
    or a fresh render isn't that plan, with the top-level fields that differ (fix 1, M7: an account or a profile that
    resolves otherwise for the person than for the agent loops, unless it is named). With `via` (or `always`, the
    claim's check), the finding is noted for the agent too (_note_plan_changed; `locked`: the caller holds the
    pending-dir lock; `log`: where a failure's traceback goes). It is always returned, never raised past."""
    head = f"the {rec['command']} plan your agent filed (plan {rec['plan_hash'][:12]})"
    if names is None:
        cause = f"{head} no longer has the hash it was filed under"
    else:
        cause = f"{head} isn't the plan gpubox renders for it now" + (f": {_its(names)}" if names else "")
    err = GpuboxError("preflight", "plan-changed", cause, PLAN_CHANGED_FIX)
    if via is not None or always:
        _note_plan_changed(rec, err, via, locked=locked, log=log)
    return err


# A pending record's plan-changed mark (fix 3, M-b and Nit a): when an approving process found this filing changed
# and wrote its one event. The approving side alone writes it, and trusts it as a hint only: whether its event is on
# record, and whether its own cached plan-changed render of the filing still stands. Nothing is approved or refused by
# it. The agent can strip or add it, which changes only whether the agent is told again.
CHANGED_MARK = "plan_changed_at"


def _note_plan_changed(
    rec: dict, err: GpuboxError, via: str | None, *, locked: bool, log: Callable[[BaseException], str] | None
) -> None:
    """The one `consent failed plan-changed` event of a finding (fix 1, I2), so an agent following its events stops
    waiting as soon as an approving process finds the plan changed (`gpubox events --follow` ends on a `failed`
    event): {plan_hash, via}, the cause the person read, and the fix `plan again`. Under the pending-dir lock, and
    only for the filing that was found (the record on disk has `rec`'s nonce and created_at: a filing that ended or
    was filed again since is found on its own), and only when the filing has no CHANGED_MARK: the event first, then
    the mark (an event that fails leaves no mark, so a later finding tries again). So a render, a poll, a second
    gpubox approve and the claim write it once between them, whatever the clock says (Nit a: never a time compared to
    the millisecond), and no event is read for it (M-b: the events are the agent's to write). The agent's next plan
    supersedes the filing, or (the same plan) takes the mark away (write_pending), so a later finding is told again.

    It never raises (re-review 1, R1): an events file that can't be written (or anything else) must not turn the
    person's refusal into an internal error. What stops it is logged once for the filing (_event_not_written), and the
    plan still shows as plan-changed; the agent then waits until the plan expires."""
    dep, h = rec["deployment"], rec["plan_hash"]
    try:
        with contextlib.nullcontext() if locked else state.dir_lock(state.pending_dir(dep)):
            path = PendingPlan(dep, h).path
            current = _load_or_none(path)
            filing = (rec.get("nonce"), rec["created_at"])
            if current is None or (current.get("nonce"), current["created_at"]) != filing or current.get(CHANGED_MARK):
                return  # that filing ended or was filed again (its successor is found on its own), or it is noted
            _emit_failed(dep, h, "plan-changed", err.cause, PLAN_AGAIN, via=via)
            state.atomic_write_json(path, {**current, CHANGED_MARK: now_ts()})
    except Exception as e:
        _event_not_written(rec, e, log)


_NOT_WRITTEN: set[tuple[str, str, str]] = set()  # the filings whose plan-changed event couldn't be written, logged


def _event_not_written(rec: dict, e: Exception, log: Callable[[BaseException], str] | None) -> None:
    """A plan-changed event that couldn't be written, logged once per filing in this process (re-review 1, R1): one
    plain line on stderr with its traceback ID (fix 3, Nit b: gpubox approve's terminal gets no traceback). The
    traceback goes only to `log`, the process's own bug log (gpubox ui's: its terminal). Logging never raises."""
    key = (rec["deployment"], rec["plan_hash"], rec["created_at"])
    if key in _NOT_WRITTEN:
        return
    _NOT_WRITTEN.add(key)
    with contextlib.suppress(Exception):
        tb_id = log(e) if log is not None else terminal.internal(e)[0]
        sys.stderr.write(
            f"gpubox: couldn't write the plan-changed event of plan {key[1][:12]} (internal error {tb_id}); the "
            "plan still shows as plan-changed\n"
        )
        sys.stderr.flush()


def problem_text(text: str) -> str:
    """A render's refusal as approve and the page show it (fix 1, M1): printable ASCII (escape.printable: gpubox's own
    escapes pass unchanged), and past PROBLEM_SHOWN characters its start, its end and its length (escape.cut). A
    render quotes what the record gave it (an instance type, a region, an app dir), and the agent writes that."""
    out = printable(text)  # cut as it is (re-review 1, Nit 1): an escape gpubox wrote stays single, and whole
    return out if len(out) <= PROBLEM_SHOWN else cut_shown(out, PROBLEM_SHOWN - 40, len(text))  # its tail fits too


def rendered(rec: dict, *, via: str | None = None, log: Callable[[BaseException], str] | None = None) -> dict:
    """The plan a pending record names, as this process renders it now (targets.rerender): what gpubox approve and the
    consent page show, and what an approval applies (P6 salvage section 3). The record is trusted for its identity
    alone (check_record). A record whose own plan no longer has its hash (its claim would refuse it: _approvable) is
    plan-changed before anything renders (fix 1, N2: no AWS or Hub read for it); so is a render whose hash isn't the
    one the plan was filed under, naming the fields that differ (M7). `via` (approve, ui): where it was found, for the
    plan's one plan-changed event (I2); None writes none; `log`: where that event's failure's traceback goes. What the
    render raises (no credentials, the Hub, an app dir that moved) goes to the caller, its cause and fix shown as
    problem_text shows them (M1). A render that refuses at the eval gate a plan filed without a quality risk
    (eval-gate-required: the project gained a setting that changes outputs since) is plan-changed naming
    quality_risk, with its one event, never a fix telling the person to re-run a gated command (merge review
    consent-1)."""
    from gpubox import targets

    if not PendingRecord.from_dict(rec).intact():
        raise plan_changed(rec, via=via, log=log)
    try:
        fresh = targets.rerender(rec)
    except GpuboxError as e:
        if e.code == "eval-gate-required" and not rec["plan"].get("quality_risk"):
            raise plan_changed(rec, ["quality_risk"], via=via, log=log) from None
        e.cause, e.fix = problem_text(e.cause), problem_text(e.fix)
        e.args = (f"{e.cls}/{e.code}: {e.cause}",)
        raise
    if fresh["plan_hash"] != rec["plan_hash"]:
        raise plan_changed(rec, _differs(fresh, rec["plan"]), via=via, log=log)
    return fresh


def gate(doc: dict, *, emitter: Emitter, now: datetime | None = None, listed: bool = False) -> NoReturn:
    """Every gated command's consent step (R10): the plan is filed as a pending plan, `needs-approval` goes to the
    events, and the command exits 3. It never prompts, whatever its stdin is: the person approves in a process they
    started (APPROVE_AT), which applies the plan. A plan whose eval gate failed is only gpubox approve's (R9: the ui
    refuses it with gate-needs-terminal). `listed`: the result also names the plan's resources (a plan with no read-only
    one to show them; the card lists them for the person either way)."""
    rec = write_pending(doc, now)
    at = list(APPROVE_AT) if gate_passed(doc.get("gate")) else ["gpubox approve"]
    detail = {"plan_hash": doc["plan_hash"], "expires_at": rec["expires_at"], "approve_at": at}
    emitter.emit("consent", "needs-approval", detail)
    raise NeedsApproval(
        {
            "v": 1,
            "command": doc["command"],
            "deployment": doc["deployment"],
            "plan_hash": doc["plan_hash"],
            "expires_at": rec["expires_at"],
            "approve_at": at,
            "approve_line": f"gpubox approve -d {doc['deployment']} --command {doc['command']}",
            **({"resources": doc["resources"]} if listed else {}),  # the list `gpubox plan --json` has
        }
    )


class ApplyLock:
    """The per-deployment apply lock (flock on deployments/<id>/lock). It's non-blocking: a held lock means `applying`."""

    def __init__(self, dep: str):
        self.dep = dep
        self.fd: int | None = None

    def acquire(self) -> ApplyLock:
        fd = os.open(state.lock_path(self.dep), os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            raise GpuboxError(
                "preflight",
                "applying",
                f"an apply for {self.dep} is already running",
                f"follow it with: gpubox events --follow -d {self.dep}",
            ) from None
        self.fd = fd
        return self

    def release(self) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    @staticmethod
    def held(dep: str) -> bool:
        """Whether an apply holds the lock right now: a shared, non-blocking probe, released at once (it never waits,
        and never takes the lock from an apply)."""
        fd = os.open(state.lock_path(dep), os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        finally:
            os.close(fd)
        return False

    def __enter__(self) -> ApplyLock:  # noqa: PYI034  typing.Self needs py3.11; the floor is 3.10
        return self.acquire()

    def __exit__(self, *exc) -> None:
        self.release()


def unfinished(lines: list[dict]) -> str | None:
    """The command of an apply that began (its `consent` succeeded) with no terminal line after it (pure), or None.
    until_terminal decides what ends a command, so `ready` ends a deploy, any `failed` ends it, and so does a new
    `needs-approval`."""
    check, current, pending = until_terminal(), None, None
    for e in lines:
        if e["phase"] == "plan" and e["status"] == "started":
            current = e["detail"].get("command")
        ended = check(e)
        if e["phase"] == "consent" and e["status"] == "succeeded":
            pending = current
        elif ended:
            pending = None
    return pending


def held_by_start(dep: str) -> bool:
    """Whether the deployment's ledger records a start's hold on its copy with no release after it (N5; the sagemaker
    target writes `setting scale_hold`), and, for a serving apply's hold through the idle tail, its end still to come
    (LedgerState.holds). Read-only: a dead apply's follow can't call AWS."""
    return Ledger(state.ledger_path(dep)).replay().holds()


def held_until(dep: str) -> str | None:
    """When the ledger's hold through the idle tail ends (its scheduled end's time, LedgerState.hold_end) while it is still
    to come; None for any other hold, or none (fix 6 review I2)."""
    st = Ledger(state.ledger_path(dep)).replay()
    end = st.hold_end()
    return now_ts(end) if end is not None and st.holds() else None


def end_dead_apply(dep: str) -> bool:
    """SIGKILL (or a crash, or a stopped machine) ends an apply with no terminal event, so a follow would wait for
    good. When the last consent succeeded, no terminal line followed, and the apply lock is free (an apply holds it
    from before its consent until after its terminal event), the apply is dead: append exactly one `failed`
    `interrupted` event for the command's last phase, then let the follow end on it. The check is redone under the
    lock and the events file's flock, so two follows (or the apply's own last write) can't both write one. A pending
    plan the dead apply claimed (`applying`) is used up: a partial apply needs a new consent (7.6). A damaged record
    beside it can't stop this (review M4)."""
    path = state.events_path(dep)
    if unfinished(read_events(path)) is None:
        return False
    try:
        lock = ApplyLock(dep).acquire()
    except GpuboxError:
        return False  # an apply holds it: it's alive
    try:
        command = unfinished(read_events(path))
        if command is None:
            return False
        em = Emitter(dep, path=path, json_out=False, echo=False)
        e = em.emit_if(
            TERMINAL_PHASE.get(command, "ready"),
            "failed",
            {},
            error=terminal.abandoned(
                command,
                dep,
                held=command in {"start", "deploy"} and held_by_start(dep),
                until=held_until(dep),
            ),
            when=lambda lines: unfinished(lines) is not None,
        )
        if e is not None:
            pdir = state.pending_dir(dep)
            with state.dir_lock(pdir):
                for p in _records(pdir):
                    if (_load_or_none(p) or {}).get("status") == RecordStatus.APPLYING:
                        p.unlink(missing_ok=True)
        return e is not None
    finally:
        lock.release()
