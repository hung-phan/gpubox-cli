"""The ledgered writes (LedgeredWriter): every create is written to the ledger as an `intent` first (fsynced), then
`created` with its ARN, and every delete `deleted` once Describe says it's gone, so `down` can always find what exists,
and a re-run resumes. Also the retries those writes share: busy (retry_busy) and a new resource's denial
(retry_new_denied)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar

from botocore import xform_name
from botocore.exceptions import BotoCoreError, ClientError

from gpubox import targets
from gpubox.errors import GpuboxError
from gpubox.events import parse_ts
from gpubox.ledger import Ledger, finished, rotate
from gpubox.phases import BUSY, FIX
from gpubox.targets.sagemaker import own_image
from gpubox.targets.sagemaker.resources import describe, is_gone

if TYPE_CHECKING:
    from collections.abc import Callable

T = TypeVar("T")
POLL_S = 15
DELETE_DEADLINE_S = 900
ARN_KEYS = (
    "ModelArn",
    "EndpointConfigArn",
    "EndpointArn",
    "InferenceComponentArn",
    "ScalableTargetARN",
    "PolicyARN",
    "TrainingJobArn",
    "inferenceProfileArn",  # Bedrock's CreateInferenceProfile and ListInferenceProfiles
)
LOOKED_UP = ("inference-profile",)  # spike b3: Bedrock takes a second Create of a name, so create() looks first (P12)


def call(aws, req: dict) -> dict:
    service, op = req["api"].split(":", 1)
    return getattr(aws.client(service), xform_name(op))(**req["request"])


def busy(e: ClientError) -> bool:
    """Whether AWS refused a call only because its resource is changing (BUSY), so the same call can succeed later."""
    err = e.response.get("Error", {})
    return any(m in f"{err.get('Code', '')} {err.get('Message', '')}" for m in BUSY)


def retry_busy(attempt: Callable[[], T], *, deadline: float, poll_s: float = POLL_S) -> T:
    """Run `attempt` until it returns. A refusal that is only `busy` is retried every `poll_s` until `deadline` (a
    time.monotonic() value), then raised; any other error is raised at once. The one busy-retry for every write that
    can meet an Updating IC or endpoint: apply's deletes here, `stop` and `start` (Task 10)."""
    while True:
        try:
            return attempt()
        except ClientError as e:
            if not busy(e) or time.monotonic() > deadline:
                raise
        time.sleep(poll_s)


# T2 (2026-10-13): DeleteEndpointConfig on a config created seconds before was refused AccessDenied, "no
# identity-based policy allows" it: the deletes are allowed on aws:ResourceTag/gpubox:app, which IAM may not see on a
# new resource yet. A denial on what the ledger recorded created this recently is retried until then; past it, or on
# anything older, it's a real permission gap and raised at once.
NEW_DENIED_S, NEW_DENIED_POLL_S = 120, 10


def denied(e: ClientError) -> bool:
    return e.response.get("Error", {}).get("Code", "").startswith("AccessDenied")


def created_ago(ledger: Ledger, kind: str, name: str, *, now: Callable[[], float] = time.time) -> float | None:
    """Seconds since the ledger last recorded (kind, name) `created`; None when it never did. A record that adopted
    what a killed run made (`adopted`: a resume) is aged from the last `intent` before it instead, the killed run's
    write-ahead record, which came before its create call: never less than the resource's own age, so an old resource
    reads as old and a fresh adoption as fresh (N-1)."""
    mine = [r for r in ledger.records() if (r.get("resource_kind"), r.get("name")) == (kind, name)]
    last = next((i for i in range(len(mine) - 1, -1, -1) if mine[i]["kind"] == "created"), None)
    if last is None:
        return None
    rec = mine[last]
    if rec.get("adopted"):
        rec = next((r for r in reversed(mine[:last]) if r["kind"] == "intent"), None)
        if rec is None:
            return None
    return now() - parse_ts(rec["ts"]).timestamp()


def new_denial(e: ClientError, ago: float | None, *, window_s: float = NEW_DENIED_S) -> bool:
    """Whether a refusal is the one a new resource's tags cause (pure): AccessDenied, on a resource gpubox recorded
    created less than `window_s` ago."""
    return denied(e) and ago is not None and 0 <= ago < window_s


def retry_new_denied(
    attempt: Callable[[], T],
    ledger: Ledger,
    kind: str,
    name: str,
    *,
    window_s: float = NEW_DENIED_S,
    poll_s: float = NEW_DENIED_POLL_S,
    now: Callable[[], float] = time.time,
    sleep: Callable[[float], object] = time.sleep,
) -> T:
    """Run `attempt` (a delete). An AccessDenied on a resource created less than `window_s` ago (new_denial,
    created_ago) is tried again every `poll_s` until `window_s` after its creation, then raised as it is; anything
    else at once. `now` and `sleep` are the wall clock and its wait."""
    while True:
        try:
            return attempt()
        except ClientError as e:
            ago = created_ago(ledger, kind, name, now=now)
            if not new_denial(e, ago, window_s=window_s) or (ago or 0) + poll_s >= window_s:
                raise
        sleep(poll_s)


def same_identity(aws, st) -> bool:
    """Whether this session is in the account and region the ledger's header records (no header: nothing to pin)."""
    h = st.header
    return h is None or (aws.account, aws.region) == (h.get("account"), h.get("region"))


def check_identity(aws, st) -> None:
    """Final review item 5: Describe's "not found" counts as gone only under the identity the ledger records (design
    7, identity pin), so create() never writes `deleted` for a resource that lives in another account."""
    if not same_identity(aws, st):
        raise GpuboxError(
            "preflight",
            "identity-mismatch",
            "this session isn't in the account and region this deployment's ledger records",
            "run `gpubox config set aws.profile <profile>` to switch to the account this deployment lives in (gpubox down "
            "--plan shows it), then run the command again",
        )


def already_exists(e: ClientError) -> bool:
    return "already exist" in e.response.get("Error", {}).get("Message", "")


def adopts(e: ClientError, *, fresh: bool) -> bool:
    """Whether a create refused as "already exists" counts as created. On a resumed apply it does: the ledger's
    intent made it. Right after gpubox deleted its namesake (a GPU placement retry, a redeploy's IC) it doesn't:
    the old IC may still hold the name `gpubox-<id>`, which interfaces 5.7 keeps across redeploys."""
    return not fresh and already_exists(e)


def refused(e: ClientError) -> bool:
    """Whether a create was refused outright: a 4xx (a ValidationException, AccessDenied, a limit, throttling) never
    went through. A 5xx or a missing status (a timeout) may have, so its intent stays."""
    status = e.response.get("ResponseMetadata", {}).get("HTTPStatusCode") or 0
    return 400 <= status < 500


def _deleting(d: dict) -> bool:
    return "Deleting" in {d.get("EndpointStatus"), d.get("InferenceComponentStatus"), d.get("TrainingJobStatus")}


STUCK_IC = ("Creating", "Updating")  # refused: DeleteInferenceComponent while Creating (M0 (f)); Updating, M0 (h) #4


def sends_delete(d: dict, *, rechecking: bool, endpoint_gone: bool = False) -> bool:
    """Whether this pass of delete() sends the Delete call (pure, T0-tested): not on the look again right after one,
    and not while the resource is already Deleting. With endpoint_gone (the stuck IC's re-check, once `down` deleted
    its endpoint), not while the IC is still Creating or Updating either: the endpoint's removal usually takes it along
    (M0 (f)), but in T2 (2026-10-12) one went InService 2 min after its endpoint was gone, and the operator's Delete was
    then accepted. So the re-check sends it once the IC has settled."""
    if rechecking or _deleting(d):
        return False
    return not (endpoint_gone and d.get("InferenceComponentStatus") in STUCK_IC)


def settling(e: ClientError) -> bool:
    """A refusal the stuck IC's re-check waits out rather than raising (pure, T0-tested): busy, or AccessDenied, which
    an earlier T2 run's Delete got in the window right after the endpoint went. It's retried on each poll; at the
    deadline the last one is raised, so a real IAM gap still shows as AccessDenied."""
    return busy(e) or e.response.get("Error", {}).get("Code", "").startswith("AccessDenied")


def never_made(aws, e: ClientError, kind: str, name: str) -> bool:
    """A refused create whose resource Describe says isn't there (an unreadable Describe answers no)."""
    if not refused(e):
        return False
    try:
        return describe(aws, kind, name) is None
    except (ClientError, BotoCoreError):
        return False


@dataclass(frozen=True)
class LedgeredWriter:
    """Every write gpubox makes in AWS for one deployment, each in its ledger: an `intent` (fsynced) before a create
    call and `created` with its ARN after, `deleted` once Describe says a resource is gone, so `down` always finds
    what exists and a re-run resumes. `aws` is the session the writes run under (None: a ledger-only record_plan or
    adopt)."""

    aws: Any
    ledger: Ledger

    def session_record(self) -> dict:
        """The digest of the session policy `aws` was assumed with, for an apply's ledger record (M-7); nothing for a
        session gpubox didn't assume as the operator."""
        digest = getattr(self.aws, "session_policy", None)
        return {"session_policy": digest} if digest is not None else {}

    def record_plan(self, plan: dict) -> None:
        """The ledger's header for a first plan (with the plan's target), else a `plan` record. A deploy or a train over a
        finished generation (final review item 5) starts a new one, so its header pins the account and region it deploys
        to. A deploy's or a start's also records the wake, window, idle and hold it was approved with, so the next start
        re-arms them (targets.last_window), whatever a stop wrote to plan.json since. A deploy's records its `price` (the plan's
        price_per_hour) too: the receipt prices the endpoint windows after it at that rate, since d1 can change the type in
        one ledger. Each records the session policy its session `aws` ran under (M-7). In the same account and region the
        new generation lists the old one's blobs, except model prefixes whose release completed: a deploy that failed
        before ready, or a down cut short before its S3 step, left them, and no later down or plan reads
        ledger.<n>.ndjson (down's holder rule still keeps one in use)."""
        carried = []
        if (
            plan["command"] in {"deploy", "train"}
            and self.ledger.path.exists()
            and finished(old := self.ledger.replay())
        ):
            rotate(self.ledger.path)
            h, done = old.header or {}, old.released()
            if (h.get("account"), h.get("region")) == (plan["account"], plan["region"]):
                # shortcut: blobs a complete down deleted are carried too (the next down finds them absent, one S3 list
                # each); record down's blob deletes in the ledger if that list grows
                carried = [b for b in old.blobs if isinstance(b.get("prefix"), str) and b["prefix"] not in done]
        warms = plan["command"] in targets.WARMS
        window = {
            k: plan[k] for k in ("wake", "warm_s", "idle", "hold_s") if warms and k in plan
        } | self.session_record()
        if plan["command"] == "deploy":
            window["price"] = plan["price_per_hour"]
        if not self.ledger.records():
            self.ledger.append(
                "header",
                deployment=plan["deployment"],
                target=plan["target"],  # sagemaker, or sagemaker-training for a train
                account=plan["account"],
                region=plan["region"],
                plan_hash=plan["plan_hash"],
                command=plan["command"],
                **window,
            )
            for b in carried:
                self.ledger.append("blob", **{k: v for k, v in b.items() if k not in {"v", "kind", "ts"}})
        else:
            self.ledger.append("plan", plan_hash=plan["plan_hash"], command=plan["command"], **window)

    def adopt(self, req: dict, described: dict | None) -> None:
        """A resumed deploy reuses what a killed run made (`none`). A resource whose ledger record is still `intent` (the
        kill landed between its create call and `created`) is recorded `created` once its Describe (`described`) found
        it, so the ledger's view (stop's cap, start's armed check, down) matches AWS. Not found: it stays an intent."""
        cur = self.ledger.replay().resources.get((req["kind"], req["name"]))
        if cur is None or cur.status != "intent" or described is None:
            return
        arn = next((described[k] for k in ARN_KEYS if k in described), None)
        self.ledger.append(
            "created", resource_kind=req["kind"], name=req["name"], adopted=True, **({"arn": arn} if arn else {})
        )

    def adopt_reused(self, reqs: list[dict]) -> None:
        """adopt() every reused (`none`) request whose ledger record is an intent (Describe only for those)."""
        for r in reqs:
            cur = self.ledger.replay().resources.get((r["kind"], r["name"]))
            if r["action"] in {"none", "update"} and cur is not None and cur.status == "intent":
                self.adopt(r, describe(self.aws, r["kind"], r["name"]))

    def record_images(self, reqs: list[dict]) -> None:
        """An own image's `image` record (the receipt lists it; down never deletes it), from DescribeModel: a Model's
        container is only there (an IC returns none). A SageMaker read the apply's session already allows: no ECR call
        (plan pinned the digest). Once per Model, so a resume doesn't write it twice."""
        done = self.ledger.replay().images
        for r, image in own_image.own_models(reqs):
            if r["name"] in done:
                continue
            seen = (describe(self.aws, "model", r["name"]) or {}).get("PrimaryContainer", {}).get("Image", image)
            self.ledger.append("image", model=r["name"], image=seen)

    def create(self, req: dict, *, fresh: bool = False) -> dict:
        """Ledger `intent`, the create call, then `created`. A resource that's already there (a resumed apply) is kept,
        unless `fresh`: then "already exists" is raised, never recorded as created. A create refused at once (a 4xx) whose
        resource Describe says isn't there gets `deleted` for its intent, so status never reads it as on its way. A kind
        whose names AWS doesn't keep unique (LOOKED_UP) is read by its recorded ARN, and by name only after the intent:
        one found is adopted, never made twice (two are refused: resources.named)."""
        kind, name = req["kind"], req["name"]
        st = self.ledger.replay()
        cur = st.resources.get((kind, name))
        status = cur.status if cur else None
        if cur is not None and status == "created":
            check_identity(self.aws, st)  # "not found" counts as gone only in the account and region the ledger records
            # b3: a LOOKED_UP kind is read by the ledger's ARN, so a namesake is never taken for it
            if describe(self.aws, kind, (cur.ref.get("arn") if kind in LOOKED_UP else None) or name) is not None:
                return {}
            self.ledger.append("deleted", resource_kind=kind, name=name)  # gone since: Describe said "not found"
            status = "deleted"
        if status != "intent":
            self.ledger.append("intent", resource_kind=kind, name=name)
        found = describe(self.aws, kind, name) if kind in LOOKED_UP else None  # P12: one there is adopted, with its ARN
        adopted = {} if found is None else {"adopted": True}
        try:
            resp = call(self.aws, req) if found is None else found
        except ClientError as e:
            if not adopts(e, fresh=fresh):
                if same_identity(self.aws, st) and never_made(self.aws, e, kind, name):
                    # refused, and Describe says "not found"
                    self.ledger.append("deleted", resource_kind=kind, name=name)
                raise
            resp, adopted = {}, {"adopted": True}  # a resume: the killed run's intent made it, maybe long ago
        arn = next((resp[k] for k in ARN_KEYS if k in resp), None)
        self.ledger.append("created", resource_kind=kind, name=name, **adopted, **({"arn": arn} if arn else {}))
        return resp

    def create_fresh(self, req: dict, *, deadline_s: int = DELETE_DEADLINE_S) -> dict:
        """Create the IC again under its old name, once `delete` has confirmed the old one gone (Describe said "not
        found", as M0's create_ic_placed waited for). A create still refused as "already exists" means SageMaker hasn't
        released the name yet: it's retried until the deadline, never taken as created."""
        t0 = time.monotonic()
        while True:
            try:
                return self.create(req, fresh=True)
            except ClientError as e:
                if not already_exists(e) or time.monotonic() - t0 > deadline_s:
                    raise
                time.sleep(POLL_S)

    def delete(
        self,
        req: dict,
        *,
        deadline_s: int = DELETE_DEADLINE_S,
        endpoint_gone: bool = False,
        ident: str | None = None,
    ) -> bool:
        """Delete, then wait for Describe to say "not found" (only then is it `deleted` in the ledger). Calls refused
        because the resource is busy are retried (retry_busy), and so is an AccessDenied on one gpubox created moments ago
        (retry_new_denied). endpoint_gone is the stuck IC's re-check (sends_delete, settling). `ident` is what Describe
        reads in place of the name: a Bedrock profile's ARN (b2, b3: by name it is the listing, which refuses namesakes).
        Returns whether the resource existed."""
        kind, name, existed = req["kind"], req["name"], False
        deadline = time.monotonic() + deadline_s

        def overdue() -> GpuboxError:
            return GpuboxError(
                "teardown", "delete-timeout", f"the {kind} was still there after {deadline_s} s", FIX["teardown"]
            )

        looked_again = rechecking = False
        refusal: ClientError | None = None
        while (d := describe(self.aws, kind, ident or name)) is not None:
            existed = True
            if sends_delete(d, rechecking=rechecking, endpoint_gone=endpoint_gone):
                try:
                    if endpoint_gone:
                        call(self.aws, req)
                    else:
                        retry_busy(
                            lambda: retry_new_denied(lambda: call(self.aws, req), self.ledger, kind, name),
                            deadline=deadline,
                        )
                    refusal = None
                except ClientError as e:
                    if is_gone(e):
                        break
                    if endpoint_gone and settling(e):
                        refusal = e  # sent again on the next poll, until the deadline
                    elif busy(e):
                        raise overdue() from e
                    else:
                        raise
            if time.monotonic() > deadline:
                if refusal is not None:
                    raise refusal
                raise overdue()
            if not looked_again:  # most deletes (alarms, policies, configs, Models) are done at once: look again first
                looked_again = rechecking = True
                continue
            rechecking = False  # then poll as before: a call every POLL_S while it isn't Deleting
            time.sleep(POLL_S)
        cur = self.ledger.replay().resources.get((kind, name))
        if cur and cur.status != "deleted":
            self.ledger.append("deleted", resource_kind=kind, name=name)
        return existed
