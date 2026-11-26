"""Write-ahead ledger (interfaces doc 5.6). Each resource is recorded before its Create call, and every line is fsynced."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import TYPE_CHECKING

from gpubox import ndjson
from gpubox.config import TargetName
from gpubox.events import now_ts, parse_ts

if TYPE_CHECKING:
    from pathlib import Path


class RecordKind(str, Enum):
    """A ledger line's `kind`."""

    HEADER = "header"
    PLAN = "plan"
    INTENT = "intent"
    CREATED = "created"
    DELETED = "deleted"
    BLOB = "blob"
    SETTING = "setting"
    IMAGE = "image"

    __str__ = str.__str__
    __format__ = str.__format__


REQUIRED: dict[str, tuple[str, ...]] = {  # every kind's fields
    RecordKind.HEADER: ("deployment", "target", "plan_hash"),
    RecordKind.PLAN: ("plan_hash", "command"),
    RecordKind.INTENT: ("resource_kind", "name"),
    RecordKind.CREATED: ("resource_kind", "name"),
    RecordKind.DELETED: ("resource_kind", "name"),
    RecordKind.BLOB: ("bucket", "prefix", "content_hash"),
    RecordKind.SETTING: ("key", "value"),
    RecordKind.IMAGE: (
        "model",
        "image",
    ),  # an own image a Model runs (DescribeModel's), for the receipt: gpubox never deletes it
}
HEADER_TARGET_FIELDS: dict[str, tuple[str, ...]] = {
    TargetName.SAGEMAKER: ("account", "region"),
    TargetName.SAGEMAKER_TRAINING: ("account", "region"),
    TargetName.BEDROCK: ("account", "region"),  # M2a: its inference profile (W1)
    TargetName.EKS: (
        "context",
        "cluster_arn",
        "cluster_server",
        "cluster_ca_sha256",
        "namespace",
    ),  # M4 ruling 25's pin
    TargetName.EKS_TRAINING: (
        "context",
        "cluster_arn",
        "cluster_server",
        "cluster_ca_sha256",
        "namespace",
    ),  # a run: the same
    TargetName.CLUSTER: ("account", "region"),  # M4d ruling 56: a gpubox-made cluster (M4e ruling 60)
}
REF_KEYS = ("arn", "uid", "k8s_name")
# A SageMaker start's hold on its copy (min copies 1 through its smoke, N5): `held` before the hold's call, then
# `released`, or `release-failed` when no session could release it. Deleting the scalable target ends it (fold).
# `held-update`: an update in place's hold (Task 17A), through the update and its smoke. `held-until`: a serving
# apply's hold through the idle tail after it (human, 2026-10-17), which its scheduled action ends at done + the tail.
HOLD_KEY = "scale_hold"
TAIL_HOLD = "held-until"
HOLDS = ("held", "held-update", "release-failed", TAIL_HOLD)
# When that scheduled action (gpubox-<id>-idle-from) sets min copies back: the time of its last put, recorded after
# the put (fix 6 review I2). Deleting the action forgets it (fold): then nothing ends the hold.
IDLE_FROM_KEY = "idle_from"
IDLE_FROM_SUFFIX = "-idle-from"

RELEASED = "released:"  # setting key + model prefix = "done": a deploy removed that earlier model prefix (Task 15)


class LedgerError(Exception):
    """An append that would break the ledger's rules. Nothing was written."""


@dataclass
class Resource:
    resource_kind: str
    name: str
    status: str
    ref: dict = field(default_factory=dict)


@dataclass
class LedgerState:
    header: dict | None = None
    plans: list[dict] = field(default_factory=list)
    resources: dict[tuple[str, str], Resource] = field(default_factory=dict)
    blobs: list[dict] = field(default_factory=list)
    settings: dict = field(default_factory=dict)
    images: dict[str, str] = field(default_factory=dict)  # Model name to the own image it runs

    def live(self) -> list[Resource]:
        return [r for r in self.resources.values() if r.status != "deleted"]

    @classmethod
    def fold(cls, records: list[dict]) -> LedgerState:
        st = cls()
        for r in records:
            kind = r["kind"]
            if kind == "header":
                st.header = r
            elif kind == "plan":
                st.plans.append(r)
            elif kind in ("intent", "created", "deleted"):  # noqa: PLR6201  record kind read from the on-disk ledger, so it may be unhashable
                key = (r["resource_kind"], r["name"])
                res = st.resources.setdefault(key, Resource(r["resource_kind"], r["name"], kind))
                if kind == "intent" and key[0] == "training-job":  # a job made again is the newest run (train.last_job)
                    st.resources[key] = st.resources.pop(key)
                res.status = kind
                if kind == "intent":
                    res.ref = {}
                elif kind == "created":
                    res.ref = {k: r[k] for k in REF_KEYS if k in r}
                if kind == "deleted" and r["resource_kind"] == "scalable-target" and st.settings.get(HOLD_KEY) in HOLDS:
                    st.settings[HOLD_KEY] = "released"  # down, or a changed-app redeploy: the hold went with its target
                if (
                    kind == "deleted"
                    and r["resource_kind"] == "scheduled-action"
                    and str(r["name"]).endswith(IDLE_FROM_SUFFIX)
                ):
                    if st.fired(r.get("ts")):  # fix 6 re-review N4: it had set min copies back, so the hold was over
                        st.settings[HOLD_KEY] = "released"
                    st.settings.pop(IDLE_FROM_KEY, None)  # the hold's end is gone: nothing sets min copies back now
            elif kind == "blob":
                st.blobs.append(r)
                if isinstance(prefix := r.get("prefix"), str):  # a garbled line is still listed; down's lint refuses it
                    st.settings.pop(RELEASED + prefix, None)  # deployed again: an earlier release no longer holds
            elif kind == "setting":
                st.settings[r["key"]] = r["value"]
            elif kind == "image":
                st.images[r["model"]] = r["image"]
        return st

    def released(self) -> set[str]:
        """The model prefixes whose release completed since they were last deployed (superseded skips them)."""
        return {
            k.removeprefix(RELEASED)
            for k, v in self.settings.items()
            if isinstance(k, str) and k.startswith(RELEASED) and v == "done"
        }

    def hold_end(self) -> datetime | None:
        """When a serving apply's hold through the idle tail (`held-until`) ends: its scheduled end's time as the last put
        recorded it (pure). None for another hold, or none recorded, or one whose end was deleted since, or unreadable."""
        value = self.settings.get(IDLE_FROM_KEY)
        if self.settings.get(HOLD_KEY) != TAIL_HOLD or not isinstance(value, str):
            return None
        try:
            end = parse_ts(value)
        except ValueError:
            return None
        return end if end.tzinfo is not None else end.replace(tzinfo=timezone.utc)

    def fired(self, ts: object) -> bool:
        """Whether a hold through the idle tail had ended by `ts` (a record's time, pure): its end's recorded time is at
        or before it. False with no end recorded, or a time that can't be read."""
        end = self.hold_end()
        if end is None or not isinstance(ts, str):
            return False
        try:
            at = parse_ts(ts)
        except ValueError:
            return False
        return end <= (at if at.tzinfo is not None else at.replace(tzinfo=timezone.utc))

    def holds(self, now: datetime | None = None) -> bool:
        """Whether the ledger says a hold may still keep its copy (min copies 1): recorded, and neither released nor gone
        with its scalable target since. A hold through the idle tail is over once its end's time (hold_end) is past `now`
        (the current time by default; fix 6 review I2): its scheduled action set min copies back then. With no end
        recorded it may still keep the copy."""
        if self.settings.get(HOLD_KEY) not in HOLDS:
            return False
        end = self.hold_end()
        return end is None or (now or datetime.now(timezone.utc)) < end


def _check(existing: list[dict], rec: dict) -> None:
    kind = rec["kind"]
    if not existing and kind != "header":
        raise LedgerError("the first ledger line must be a header")
    if existing and kind == "header":
        raise LedgerError("the ledger already has a header")
    if kind in ("intent", "created", "deleted"):  # noqa: PLR6201  record kind read from the on-disk ledger, so it may be unhashable
        cur = LedgerState.fold(existing).resources.get((rec["resource_kind"], rec["name"]))
        status = cur.status if cur else None
        if kind == "intent" and status == "created":
            raise LedgerError(f"{rec['name']} is live; record its deletion before a new intent")
        if kind == "created" and status != "intent":
            raise LedgerError(f"created without an intent for {rec['name']}")
        if kind == "deleted" and status not in ("intent", "created"):  # noqa: PLR6201  status folded from on-disk records, so it may be unhashable
            raise LedgerError(f"deleted without a live record for {rec['name']}")


class Ledger:
    def __init__(self, path: Path):
        self.path = path

    def records(self) -> list[dict]:
        return ndjson.read(self.path)

    def replay(self) -> LedgerState:
        return LedgerState.fold(self.records())

    def append(self, kind: str, **fields) -> dict:
        if kind not in REQUIRED:
            raise LedgerError(f"unknown ledger kind {kind!r}")
        missing = [f for f in REQUIRED[kind] if f not in fields]
        if kind == "header":
            if fields.get("target") not in HEADER_TARGET_FIELDS:
                raise LedgerError("only sagemaker, bedrock, eks and cluster deployments have a ledger")
            missing += [f for f in HEADER_TARGET_FIELDS[fields["target"]] if f not in fields]
        if missing:
            raise LedgerError(f"{kind} needs {missing}")
        rec = {"v": 1, "kind": kind, "ts": now_ts(), **fields}

        def build(existing: list[dict]) -> dict:
            _check(existing, rec)
            return rec

        return ndjson.append(self.path, build, fsync=True)


def finished(st) -> bool:
    """Whether a ledger's generation is over: it has a header and every resource it recorded is `deleted` (a
    complete `down`, or a deploy that never got to its first create)."""
    return st.header is not None and not st.live()


def rotate(path) -> None:
    """Keep a finished ledger generation as ledger.<n>.ndjson (the next free n), for its receipt."""
    n = 1
    while (old := path.with_name(f"ledger.{n}.ndjson")).exists():
        n += 1
    path.rename(old)
