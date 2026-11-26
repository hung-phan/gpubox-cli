"""Phase events for the SageMaker flows (interfaces doc section 4): `started`, then `succeeded` with counts and
timings, or `failed` with one structured error whose class follows the interfaces doc's phase-to-class table."""

from __future__ import annotations

import contextlib
import sys
import time
from typing import TYPE_CHECKING, TextIO

import typer
from botocore.exceptions import BotoCoreError, ClientError

from gpubox import instances, state, terminal
from gpubox.card import cost
from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.events import PhaseDetail, SchemaError, read_events
from gpubox.targets.aws_session import scrub
from gpubox.targets.sagemaker import render

if TYPE_CHECKING:
    from collections.abc import Generator, Sequence

CLASS_OF = {
    "stage-weights": "ship",
    "bundle": "ship",
    "create-model": "preflight",
    "create-endpoint-config": "preflight",
    "create-endpoint": "capacity",
    "create-ic": "capacity",
    "update-ic": "capacity",  # Task 17A: the surge instance's launch
    "rollback-ic": "capacity",
    "container-start": "container",
    "model-load": "model-load",
    "ic-in-service": "health",
    "smoke": "invoke",
    "scaling-armed": "preflight",
    "ready": "health",
    "stop": "capacity",
    "late-wake": "capacity",  # Task 18: a stop setting a late wake's copy back to 0
    "start": "capacity",
    "down-stop-billing": "teardown",
    "down-delete": "teardown",
    "down-sweep": "teardown",
    "receipt": "teardown",
    "stage-dataset": "ship",  # M1c: a train apply's data upload
    "create-training-job": "capacity",
    "apply-check": "preflight",  # M4: the EKS deploy (events.FLOWS["eks-deploy"])
    "apply": "preflight",
    "operator-reconcile": "preflight",
    "pods-scheduled": "capacity",
    "image-pull": "container",
    "serve-deploy": "health",
}
FIX = {
    "preflight": "check the gpubox role's rights (gpubox bootstrap status), then deploy again; it resumes from the ledger",
    "ship": "retry gpubox deploy; it resumes from the ledger",
    "capacity": "retry later, or plan again with another allowlisted instance type",
    "container": "check the image and AMI first (these failures can leave no logs), then gpubox logs",
    "health": "gpubox logs shows the container's health checks",
    "model-load": "gpubox logs shows why the model didn't load",
    "invoke": "gpubox logs shows the app's error",
    "teardown": "run gpubox down again; it resumes from the ledger",
}
DOWN_DENIED_FIX = (
    "check the gpubox role's rights (gpubox bootstrap status), then run `gpubox down` again; it resumes from the ledger"
)
CAPACITY_CODES = ("ResourceLimitExceeded", "InsufficientCapacity", "InsufficientInstanceCapacity")
PLACEMENT = ("not enough memory", "not enough hardware")  # M0 (c)/(e)/(c0): a GPU copy that doesn't fit yet
# Refusals that only mean "busy right now": an IC or endpoint that is Creating or Updating refuses deletes and updates
# until it settles (M0 (f), (g), (h) attempt 4), and Application Auto Scaling may be changing it concurrently.
BUSY = ("in-progress", "in progress", "IN_PROGRESS", "while it is in state", "ResourceInUse", "ConcurrentUpdate")
INVALID_FIX = "AWS rejected the request as invalid: this is a gpubox render bug, so report it with this cause"


def from_client_error(phase: str, e: ClientError) -> GpuboxError:
    """AWS's code stays; its message is scrubbed of ARNs, URLs, gpubox-* names and account IDs (spec 6: events never
    carry them, and an AccessDenied names the role and the resource). A ValidationException that isn't about capacity,
    placement or a busy resource is a request gpubox rendered wrong (Task 8's first T2 deploy: DataCacheConfig next to
    AdditionalModelDataSources at create-ic), so it's preflight with no advice to retry."""
    err = e.response.get("Error", {})
    code, message = err.get("Code") or "ClientError", err.get("Message", "")
    cls, fix = CLASS_OF.get(phase, "preflight"), None
    if code.startswith("AccessDenied") or code in {"UnauthorizedOperation", "ExpiredToken"}:
        cls = "preflight"
    elif code in CAPACITY_CODES:
        cls = "capacity"
    elif (
        code == "ValidationException"
        and not any(m in message.lower() for m in (*PLACEMENT, "capacity"))
        and not any(m in message for m in BUSY)
    ):
        cls, fix = "preflight", INVALID_FIX
    if fix is None and cls == "preflight" and CLASS_OF.get(phase) == "teardown":
        fix = DOWN_DENIED_FIX  # a refused `down` is run again, not deployed again
    return GpuboxError(cls, code, f"{phase}: {scrub(message)}"[:800], fix or FIX[cls])


SHORTAGE = {"InsufficientCapacity", "InsufficientInstanceCapacity", "endpoint-failed", "placement"}  # not `timeout`
NOT_IC_TYPE = "is not supported for an inference component supported endpoint"  # CreateEndpointConfig's refusal


def with_alternative(err: GpuboxError, alternatives: Sequence[str], region: str, family: str) -> GpuboxError:
    """SageMaker's refusal of the type (NOT_IC_TYPE) or InsufficientCapacity, with a fix that names the plan's next
    alternative (Task 5's `alternatives`, not hashed), its rate in `region`, and "not run by gpubox" where the row's
    `tested` lacks the plan's engine `family` there. Pure; any other error comes back as it was. Nothing is deleted."""
    if err.cls == "capacity" and err.code in SHORTAGE:
        cls, code = "capacity", err.code
    elif err.code == "ValidationException" and NOT_IC_TYPE in err.cause:
        cls, code = "preflight", "instance-not-allowed"
    else:
        return err
    fix = "name another instance type in gpubox.toml (instance_type), then run gpubox deploy"
    # audit 2026-11-17: `alternatives` isn't hashed, and these were raw lookups, so a type this build's catalog or
    # this region's rates don't hold raised KeyError here — inside the mapper, while it was turning ANOTHER error
    # into advice. The person then got the internal-error "report a bug" instead of the capacity error's own fix,
    # with the endpoint still billing. Keep only the types both tables know; a non-list counts as none.
    rates = instances.rates(region)
    known = [
        t
        for t in (alternatives if isinstance(alternatives, list | tuple) else ())
        if t in rates and t in instances.load()
    ]
    if known:
        t = known[0]
        untested = family != "image" and images.for_instance(t, family).key not in instances.load()[t].tested
        note = f"${rates[t]}/h" + (", not run by gpubox" if untested else "")
        fix = f'set instance_type = "{t}" in gpubox.toml ({note}), then run gpubox deploy'
    return GpuboxError(cls, code, err.cause, fix, err.logs_tail)


class Ticker:
    """True once every `every_s` seconds: throttles progress lines on long waits."""

    def __init__(self, every_s: float = 120):
        self.every_s, self.last = every_s, time.monotonic()

    def __call__(self) -> bool:
        if time.monotonic() - self.last >= self.every_s:
            self.last = time.monotonic()
            return True
        return False


BILLING_NOTE = "The endpoint is still billing"
NO_INSTANCE_NOTE = (
    "No instance came up, so the endpoint bills nothing; `gpubox down` removes what was made (its cost line is an "
    "upper bound that prices the endpoint's time as if its instances ran)"
)


def hourly(price) -> str:
    """The plan's rate as a user reads it: `$0.204/h`, or "its hourly rate" when the plan has none."""
    return f"${price['usd']}/h" if isinstance(price, dict) else "its hourly rate"


NOT_ARMED = (
    "Scale to zero isn't armed yet, so its copy bills around the clock until gpubox deploy finishes or gpubox down "
    "removes it"
)


def warm_note(bounds: tuple[int, int], per_instance: int = 1) -> str:
    """What keeps an always-on deployment's copies billing and what ends it, in its preset's words (pure; final
    review lifecycle.3): a fixed count of 2 or more instances has no `gpubox idle on` (idle.check_bounds refuses it)."""
    lo = bounds[0]
    held = "the copy stays up and bills" if lo == 1 else f"{lo} copies stay up and bill"
    until = (
        "`gpubox stop`"
        if render.fixed(bounds, per_instance)
        else "`gpubox idle on` (scale to zero again) or `gpubox stop`"
    )
    return f"Always on (min copies {lo}): {held} around the clock until {until}"


def armed_note(tail, *, bounds: tuple[int, int] = (0, 1), per_instance: int = 1) -> str:
    """After a failed smoke that armed scale to zero: when the idle copy, and then its instance, go, at the latest: a
    failed apply holds nothing (only a serving one holds its copy through the idle tail, 2026-10-17), and the scale-in
    alarm counts from the IC's first copy. A floor (`bounds`' min) of 1 or more: nothing releases the copy; the note
    says what does (warm_note)."""
    if bounds[0] > 0:
        return warm_note(bounds, per_instance)
    # `idle_tail` isn't hashed either, and these were raw lookups on a dict whose values were assumed numeric, so a
    # plan from another build (or any other shape) raised here and lost the note (audit 2026-11-17).
    if isinstance(tail, dict):
        copies, instances_s = (cost.number(tail.get(k)) for k in ("to_zero_copies_s", "to_zero_instances_s"))
        if copies is not None and instances_s is not None:
            return (
                f"Scale to zero is armed: with no traffic the copy goes within about {copies / 60:.0f} "
                f"min, and its instance (and its billing) within about {instances_s / 60:.0f} min"
            )
    return "Scale to zero is armed: an idle copy, and then its instance, are released"


def not_armed_note(
    dep: str, why: str, when: str = "after the failed smoke", *, window_only: bool = False, until: str | None = None
) -> str:
    """After a smoke whose arming failed (N1, O-b): the copy bills around the clock, and what releases it. With
    `window_only`, target tracking is armed and only the warm window's put failed (M-9): an idle copy is released,
    but one that traffic keeps warm has nothing to end it, unless an earlier window still ends it at `until` (start's
    first, put before the copy was asked for, N-2)."""
    if window_only and until is not None:
        return (
            f"Scale to zero is armed, but setting its warm window {when} failed ({why}): the window put before the "
            f"copy was asked for still ends it at {until}. Run `gpubox stop -d {dep}` to release it sooner"
        )
    if window_only:
        return (
            f"Scale to zero is armed, but setting its warm window {when} failed ({why}), so a copy that traffic keeps "
            f"warm bills with nothing to end it. Run `gpubox stop -d {dep}` to release it now, or "
            f"`gpubox deploy -d {dep}` to set the window again"
        )
    return (
        f"Scale to zero isn't armed: arming it {when} failed ({why}), so the copy bills around the clock. Run "
        f"`gpubox stop -d {dep}` to release it now, or `gpubox deploy -d {dep}` to arm it again"
    )


def held_note(
    dep: str,
    why: str | None = None,
    *,
    by: str = "start",
    what: str = "min 1 copy, for start's smoke",
    until: str | None = None,
) -> str:
    """N5: start's hold on its copy (min 1 copy, for its smoke) that wasn't released: target tracking can't take the
    copy below 1, so it bills around the clock. `gpubox stop` sets min copies to 0 (and 0 copies). `why`: why the
    release failed; None: `by` (start, or a deploy releasing a killed start's hold, or an update in place's own: Task
    17A) ended before it sent it. `what`: the hold's words (an update's says its own, review R1-12). `until`: the
    hold has a scheduled end (gpubox-<id>-idle-from, human 2026-10-17) at that time, so it keeps the copy up until
    then, not around the clock (fix 6 review I2): its own words, which never say "may still be in place"."""
    reason = f"releasing it failed ({why})" if why else f"{by} ended before releasing it"
    if until is not None:
        return (
            f"The hold on its copy ({what}) may keep it up until {until}: {reason}; then its scheduled end sets min "
            f"copies back, and with no traffic the copy scales to zero. Run `gpubox stop -d {dep}` to release it now "
            "(a later `gpubox start` warms it up again), or `gpubox down`"
        )
    return (
        f"The hold on its copy ({what}) may still be in place: {reason}, so scale to zero "
        f"can't release the copy and it bills around the clock. Run `gpubox stop -d {dep}` to release it now (a "
        "later `gpubox start` warms it up again), or `gpubox down`"
    )


def noted(err: GpuboxError, note: str) -> GpuboxError:
    if note not in err.fix:
        err.fix = f"{err.fix}. {note}"
    return err


def still_billing(err: GpuboxError, price, *, armed: bool | None = None) -> GpuboxError:
    """A deploy that fails once its endpoint exists leaves billable resources up: the fix says so, with the rate,
    and names `gpubox down` (the skill relays `fix` verbatim). `armed=False` adds that scale to zero isn't armed yet.
    A failed `down` says it in its cause instead (teardown.with_billing), since its fix already is `gpubox down`."""
    if err.cls == "capacity" and err.code == "endpoint-failed":  # create failed for capacity: no instance came up
        return noted(err, NO_INSTANCE_NOTE)
    if BILLING_NOTE not in err.fix:
        err.fix = f"{err.fix}. {BILLING_NOTE} at {hourly(price)}: run `gpubox down`, or fix the app and deploy again"
        if armed is False:
            err.fix += f". {NOT_ARMED}"
    return err


class Phases:
    def __init__(self, emit, *, stderr: TextIO | None = None):
        self.emit = emit
        self.stderr = stderr  # where progress lines go; None: sys.stderr at the time of the line
        self.on_failure = None  # set once billable resources exist: adds what still bills before the event goes out
        self.alternatives: Sequence[str] | None = (
            None  # a deploy's plan next types (with_alternative); None: no mapping
        )
        self.region = self.family = ""  # the deploy plan's region and engine family: the alternative's rate and label
        self.on_stop = None  # the same for a Ctrl-C or a bug inside a phase; None: on_failure

    def progress(self, phase: str, message: str) -> None:
        """A line for the human on long waits (M0 (e): a g6 endpoint took 27 min). Not an event: it goes to stderr,
        and only when that is a TTY (Global Constraints), never with --json or to an agent's pipe."""
        out = self.stderr or sys.stderr
        if self.emit.echo and not self.emit.json_out and out.isatty():
            out.write(f"  {phase}: {message}\n")
            out.flush()

    def _mapped(self, err: GpuboxError) -> GpuboxError:
        return err if self.alternatives is None else with_alternative(err, self.alternatives, self.region, self.family)

    def _failed(self, phase: str, err: GpuboxError) -> GpuboxError:
        if self.on_failure is not None:
            err = self.on_failure(err)
        self.emit.emit(phase, "failed", {}, error=err)
        err.emitted = True  # _run_apply and the CLI's _gated won't write it again
        return err

    def _noted(self, err: dict) -> dict:
        """An interrupted or internal error with what still bills (on_stop, else on_failure). Those take a
        GpuboxError, so a carrier holds the cause and fix; the class and code stay the error's own."""
        note = self.on_stop or self.on_failure
        if note is None:
            return err
        carrier = note(GpuboxError("preflight", err["code"], err["cause"], err["fix"]))
        return {**err, "cause": carrier.cause, "fix": carrier.fix}

    def _stopped(self, phase: str, e: BaseException) -> None:
        """Ctrl-C (or SIGHUP and SIGTERM, which gpubox turns into it) or a bug inside a phase: the phase's one failed
        event says what still bills. The error is marked on the exception, so terminal.end_failed (the CLI's _gated,
        gpubox ui's apply thread) writes no second event, and the CLI's result line repeats this one."""
        if isinstance(e, (KeyboardInterrupt, typer.Abort)):
            if getattr(e, "gpubox_interrupted", None) is not None:
                return
            err = self._noted(terminal.interrupted(phase))
            self.emit.emit(phase, "failed", {}, error=err)
            e.gpubox_interrupted = err  # pyrefly: ignore[missing-attribute]  a marker on the exception (terminal)
            return
        if getattr(e, "gpubox_internal", None) is not None:
            return
        tb_id, err = terminal.internal(e)
        err = self._noted(err)
        self.emit.emit(phase, "failed", PhaseDetail(traceback_id=tb_id), error=err)
        e.gpubox_internal = (tb_id, err)  # pyrefly: ignore[missing-attribute]  a marker on the exception (terminal)

    @contextlib.contextmanager
    def run(self, phase: str) -> Generator[PhaseDetail, None, None]:
        """Yields the `succeeded` detail to fill in. Any failure is emitted once, then raised as a GpuboxError."""
        self.emit.emit(phase, "started", {})
        out: PhaseDetail = {}
        try:
            yield out
        except GpuboxError as e:
            if e.emitted:
                raise
            err = self._failed(phase, self._mapped(e))
            if err is e:  # nothing mapped or noted it: keep the original traceback, unchained
                raise
            raise err from e
        except ClientError as e:
            raise self._failed(phase, self._mapped(from_client_error(phase, e))) from e
        except BotoCoreError as e:
            raise self._failed(
                phase,
                GpuboxError(
                    CLASS_OF.get(phase, "preflight"),
                    "aws-unreachable",
                    f"{phase}: {type(e).__name__}: {scrub(str(e))}",
                    "check your network, then run the command again",
                ),
            ) from e
        except (KeyboardInterrupt, typer.Abort, Exception) as e:  # Ctrl-C, a closed terminal, or a gpubox bug
            self._stopped(phase, e)
            raise
        try:
            self.emit.emit(phase, "succeeded", out)
        except SchemaError as e:  # the detail failed the event schema: a bug, but never a gap with no terminal event
            self._stopped(phase, e)
            raise


def last_state(dep: str) -> str | None:
    states = [e["detail"]["state"] for e in read_events(state.events_path(dep)) if e["phase"] == "state"]
    return states[-1] if states else None


def emit_state(emit, dep: str, new: str) -> None:
    """The `state` phase is emitted only when the state changes (interfaces doc section 4)."""
    if last_state(dep) != new:
        emit.emit("state", "succeeded", {"state": new})
