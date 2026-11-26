"""The commands that plan and change a deployment: plan, deploy, stop, start, down, approve, idle and
train plan|run."""

import contextlib
import dataclasses
import re
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, NoReturn

import typer

from gpubox import (
    config,
    consent,
    fsops,
    gate,
    ids,
    instances,
    state,
    targets,
    terminal,
)
from gpubox.card.cost import token_rate
from gpubox.card.lines import EngineCard, row_note, smoke_line, warning_line
from gpubox.card.view import access_text, card_lines
from gpubox.cli.base import Globals, On, Run, _app_dir, _config, handle, print_json, with_globals
from gpubox.cli.init import ACCEPT_HELP, _scaffold
from gpubox.config import (
    APP_FILE,
    SAGEMAKER_TARGETS,
    TRAININGS,
    VERSION,
    AppConfig,
    TargetName,
    UserConfig,
    dump_app,
    load_app_if_present,
    parse_span,
    resolve_region,
)
from gpubox.errors import (
    GpuboxError,
    NeedsApproval,
    UsageError,
    redact,
)
from gpubox.escape import printable, printable_lines, shown
from gpubox.events import (
    TERMINAL_PHASE,
    Emitter,
    now_ts,
    validate_doc,
)
from gpubox.plan import public_view
from gpubox.scaffold.initializers import initialize
from gpubox.targets.base import Command, PlanOptions, ResultView


@with_globals
def train_plan(*, g: Globals) -> None:
    """Plan the run in --dir or the current directory: data, code, image, caps, quota and cost (read-only)."""
    with handle(g, "train plan") as run:
        doc = _plan(run, None, None, command="train")
        validate_doc("plan", doc)
        if g.json_out:
            print_json(doc)
            return
        g.say(*_plan_lines(doc))


@with_globals
def train_run(*, g: Globals) -> None:
    """Plan, then file it for approval in gpubox approve or gpubox ui (exit 3). Consent-gated."""
    with handle(g, "train") as run:
        _gated(run, "train", PlanOptions())


def _make_plan(
    run: Run,
    res: state.Resolved,
    command: str,
    em: Emitter | None,
    *,
    cfg: AppConfig | None = None,
    opts: PlanOptions,
) -> dict:
    """The full plan document, with `plan` events when `em` is given: any failure is emitted (once), then raised.
    Without `cfg` the config is read here (_config), so a deployment with nothing deployed fails as a `plan` event.
    A deploy plans the directory gpubox.toml was found in, so a copy of the app dir stops with app-dir-moved.
    `opts.purge` is refused before any event: a usage error isn't the plan's."""
    g = run.g
    if opts.purge and (state.get_deployment(res.deployment) or {}).get("target") not in TRAININGS:
        raise UsageError(f"--purge deletes a training run's outputs, and {res.deployment} isn't a training run")
    if em:
        em.emit("plan", "started", {"command": command})
    try:
        cfg = cfg or _config(res, command)
        # gpubox idle on|off: the verb is the plan's setting (hashed), the rest is what is deployed
        if opts.idle is not None:
            cfg.idle = opts.idle
        if (instance_type := opts.instance_type) is not None:
            training = cfg.target == TargetName.SAGEMAKER_TRAINING
            types = instances.training() if training else instances.load()
            if cfg.target not in SAGEMAKER_TARGETS or instance_type not in types:
                raise GpuboxError(
                    "preflight",
                    "instance-not-allowed",
                    f"{instance_type} is not an allowlisted {cfg.target} instance type",
                    f"use one of: {', '.join(instances.shortlist(types if training else instances.picks()))}"
                    f"{instances.did_you_mean(instance_type, types, training=training)}",
                )
            cfg.instance_type = instance_type
        if opts.purge:
            cfg.purge = True
        if opts.hold_s:
            cfg.hold_s = opts.hold_s
        user = UserConfig.load()
        doc = targets.make_plan(
            command,
            cfg,
            user,
            region=resolve_region(g.region, cfg, user, g.profile),
            profile=g.profile,
            context=g.context,
            namespace=g.namespace,
            app_dir=res.app_dir if command in {"deploy", "train"} else None,
            accept_quality_risk=opts.accept_quality_risk,
        )
    except BaseException as e:
        if em:
            terminal.end_failed(em, "plan", e, {"command": command})
        raise
    if em:
        em.emit(
            "plan", "succeeded", {"command": command, "plan_hash": doc["plan_hash"], "resources": len(doc["resources"])}
        )
    return doc


def _check_on(cfg: AppConfig, on: str | None) -> None:
    if on is not None and on != cfg.target:
        raise UsageError(f"{cfg.deployment} targets {cfg.target}; init a new deployment with gpubox init --on {on}")


def _plan(
    run: Run, on: str | None, instance_type: str | None, accept_quality_risk: bool = False, command: str = "deploy"
) -> dict:
    """The plan of `command` (deploy for gpubox plan, train for gpubox train plan) of the app gpubox.toml was found in,
    read-only."""
    g = run.g
    res, cfg = run.app_config(gated=False)
    _check_on(cfg, on)
    # No events file (audit core.0): a `plan started` there would retarget the follow of an apply in flight.
    em = Emitter(cfg.deployment, path=None, json_out=g.json_out, echo=not g.json_out, console=g.console())
    try:
        opts = PlanOptions(instance_type=instance_type, accept_quality_risk=accept_quality_risk)
        doc = _make_plan(run, res, command, em, cfg=cfg, opts=opts)
    except GpuboxError as e:
        failed = {"v": 1, "deployment": cfg.deployment, "command": command, "target": cfg.target, "error": e.to_dict()}
        validate_doc("plan", failed)
        if g.json_out:
            print_json(failed)
        raise typer.Exit(e.exit_code) from None
    return public_view(doc)


@with_globals
def plan(
    on: Annotated[On | None, typer.Option("--on", help="Target.")] = None,
    instance_type: Annotated[str | None, typer.Option("--instance-type", help="An allowlisted instance type.")] = None,
    accept_quality_risk: Annotated[bool, typer.Option("--accept-quality-risk", help=ACCEPT_HELP)] = False,
    *,
    g: Globals,
) -> None:
    """Resources, instance type, $/h, quota checks and the idle tail. No writes."""
    with handle(g, "plan") as run:
        doc = _plan(run, on.value if on else None, instance_type, accept_quality_risk)
        validate_doc("plan", doc)
        if g.json_out:
            print_json(doc)
            return
        g.say(*_plan_lines(doc))


def _plan_lines(doc: dict) -> list[str]:
    """gpubox plan's lines. Every field is escaped (escape.shown; merge review C1): a plan carries strings that came
    from what the project writes, and Rich passes ESC, OSC 52, bidi overrides and C1 controls to the terminal. The
    engine lines (card.lines.EngineCard) follow the instance line here; the card both consent surfaces show puts them
    after its runs line (ConsentView.card)."""

    def s(value) -> str:
        return shown(str(value))

    price = doc["price_per_hour"]
    rate = "$" + s(price["usd"]) + "/h" if isinstance(price, dict) else "$/h unknown"
    if doc["target"] == TargetName.BEDROCK:  # billed per token (B6): the plan's dated rates, or no one rate
        rate = token_rate(tp) if isinstance(tp := doc.get("token_price"), dict) else "per-token spend, no cap"
    # a run's jobs have ended: no rate
    elif doc["command"] == "down" and doc["target"] == TargetName.SAGEMAKER_TRAINING:
        rate = "nothing bills by the hour"
    elif doc["command"] == "down" and isinstance(price, dict):  # a teardown stops the rate, it doesn't bill it
        rate = "stops " + rate
    from gpubox.targets.sagemaker.card import hold_line, idle_line  # lazy: boto3

    idle = idle_line(doc)  # when billing stops (the measured idle tail)
    hold = hold_line(doc)  # start's hold on its copy through the smoke, or a deploy's release of one
    smoke = smoke_line(doc)  # what the apply sends: its summary, never the body
    access = access_text(doc.get("hub_access"))  # a gated or private repo's (M2b)
    total = instances.gpu_count(doc["instance_type"]) if doc.get("models") else 0
    return [
        (
            f"plan {s(doc['plan_hash'][:12])} for {s(doc['deployment'])} ({s(doc['target'])}, {s(doc['command'])}): "
            f"{s(doc.get('instance_type') or 'no instance')}, {rate}"
        ),
        *(
            [f"  parts:    {s(price['parts'])}"] if isinstance(price, dict) and price.get("parts") else []
        ),  # a cluster's
        *([f"  eval gate: {s(gate.line(doc['gate']))}"] if doc.get("gate") else []),  # deploy --from-run's (R9)
        *([f"  access:   {access}"] if access else []),
        *(f"  {x}" for x in EngineCard.of(doc).lines()),
        *[
            f"  model:    {s(m['name'])}: {s(m['model'])}, {s(m['engine'])}, {s(m['gpus'])} of {s(total)} GPUs"
            + (f", {s(m['min_copies'])} to {s(m['max_copies'])} copies" if "max_copies" in m else "")  # F2's own
            for m in doc.get("models", [])
        ],  # part D: the main model's lines are the engine lines above
        *[f"  {s(r['action']):<7} {s(r['kind']):<24} {s(r['name'])}{row_note(r)}" for r in doc["resources"]],
        *([idle] if idle else []),
        *([hold] if hold else []),
        *([smoke] if smoke else []),
        *[warning_line(w) for w in doc["warnings"]],
        *(["excluded from the code bundle: " + _excluded_line(doc["excluded"])] if doc.get("excluded") else []),
    ]


def _excluded_line(excluded: list[dict]) -> str:
    """The files the bundle left out, by path and pattern. bundle.excluded_from has escaped each path (escape.shown)
    already, so it goes out as it is, through the sink's escaper only, never escaped twice (merge re-review N6)."""
    listed = ", ".join(
        f"{printable(str(x['path']))} (matches {printable(str(x['pattern']))})"
        if x["pattern"]
        else printable(x["path"])
        for x in excluded  # an entry with no pattern is excluded_from's "(N more not shown)"
    )
    return f"{listed}; rename a file you need to include it"


def _no_profile(g: Globals) -> None:
    if g.profile:
        raise UsageError(
            "consent-gated commands use the profile `gpubox config set aws.profile <profile>` stores, so an approval "
            "in gpubox ui applies as the same identity; drop --profile"
        )


def _gated(run: Run, command: str, opts: PlanOptions) -> NoReturn:
    """Plan, then file it for approval (R10): a gated command never prompts and never applies, whatever its stdin is.
    consent.gate writes the pending plan and a `needs-approval` event, and the command exits 3; the apply runs only in
    a process the person starts (`gpubox approve` in their own terminal, or gpubox ui). The apply lock is held while it
    plans, so a plan never renders against an apply in flight, which reports `applying` (spec 7, hand-off step 6).
    `opts.accept_quality_risk`: deploy's --accept-quality-risk, which the plan records (quality_risk, hashed); the
    approval's fresh render takes it from there (targets.rerender) and its card shows it."""
    g = run.g
    _no_profile(g)
    res = run.resolve(gated=True)
    consent.end_dead_apply(res.deployment)  # else a claim killed with no follow running stays `applying` for good
    # SIGHUP (a closed terminal) and SIGTERM end it as Ctrl-C does: the interrupted step writes its one terminal event.
    with terminal.interrupt_on_hangup(), consent.ApplyLock(res.deployment):
        em = Emitter(res.deployment, path=state.events_path(res.deployment), json_out=g.json_out, console=g.console())
        # One try over the whole run, so whatever ends it ends its events, once: a signal between the two steps too
        # (after `plan succeeded`, before the plan is filed). Each step reports its own failures (end_failed writes
        # each one once); needs-approval is the run's outcome, not a failure.
        try:
            doc = _make_plan(run, res, command, em, opts=opts)
            # trial 8: a cluster has no `gpubox plan` to show its price
            if doc["target"] == TargetName.CLUSTER and not g.json_out:
                g.say(*_plan_lines(doc))
            consent.gate(doc, emitter=em, listed=doc["target"] == TargetName.CLUSTER)  # no read-only plan to list them
        except NeedsApproval:
            raise
        except BaseException as e:
            ends = _ends_at(em.last, command)
            if ends is not None:
                phase, detail, words = ends
                terminal.end_failed(em, phase, e, detail, step=words)
            raise


def _ends_at(last: dict | None, command: str) -> tuple[str, dict, str] | None:
    """The event that ends a gated run something stopped, from the last event the run wrote, and the step its words
    name (terminal.interrupted): the plan step's until the plan succeeded, then the consent step's, in words that name
    no approval (the plan wasn't filed yet). None when there is nothing to end (no event yet) or the run has its
    outcome (a `failed` event, or the needs-approval it was raising: the pending plan still waits for the person)."""
    if last is None or last["status"] in {"failed", "needs-approval"}:
        return None
    if (last["phase"], last["status"]) == ("plan", "started"):
        return "plan", {"command": command}, "plan"
    if (last["phase"], last["status"]) == ("plan", "succeeded"):
        return "consent", {"plan_hash": last["detail"]["plan_hash"]}, "before-approval"
    return None


def _done(g: Globals, view: ResultView, result: dict) -> None:
    """A finished apply's lines, in the plan's target's words (base.ResultView); with --json the result line is all."""
    if not g.json_out:
        g.say(*view.lines(result))


def _existing_app(g: Globals, model_id: str) -> Path | None:
    """`deploy <model-id>` re-run after needs-approval: reuse the app dir init wrote for this model."""
    name = ids.app_dir_name(model_id) if "/" in model_id else ids.bedrock_dir_name(model_id)  # a Bedrock ID has no org/
    app_dir = _app_dir(g.dir or Path.cwd() / name)
    cfg = load_app_if_present(app_dir / APP_FILE)
    return app_dir if cfg is not None and cfg.model == model_id else None


def _existing_image_app(g: Globals, image: str, model: str | None) -> Path | None:
    """`deploy --image` re-run after needs-approval: reuse the app dir init --image wrote for this image (and model)."""
    m = config.ECR_URI.match(image)
    if not m:
        raise UsageError("--image must be an ECR image URI, <account>.dkr.ecr.<region>.amazonaws.com/<repo>:<tag>")
    app_dir = _app_dir(g.dir or Path.cwd() / ids.slugify(m["repo"].rsplit("/", 1)[-1]))
    cfg = load_app_if_present(app_dir / APP_FILE)
    return app_dir if cfg is not None and cfg.image == image and cfg.model == (model or "") else None


@with_globals
def deploy(
    model_id: Annotated[str | None, typer.Argument(help="Run init for this model ID first.")] = None,
    on: Annotated[On | None, typer.Option("--on", help="Target.")] = None,
    instance_type: Annotated[str | None, typer.Option("--instance-type", help="An allowlisted instance type.")] = None,
    accept_quality_risk: Annotated[bool, typer.Option("--accept-quality-risk", help=ACCEPT_HELP)] = False,
    image: Annotated[str | None, typer.Option("--image", help="Run init --image for this ECR image first.")] = None,
    model: Annotated[str | None, typer.Option("--model", help="With --image: a Hub model to stage.")] = None,
    from_run: Annotated[
        str | None,
        typer.Option("--from-run", help="Serve this training run's output: sets from_run in gpubox.toml (v 3)."),
    ] = None,
    *,
    g: Globals,
) -> None:
    """Plan, then file it for approval in gpubox approve or gpubox ui (exit 3). Consent-gated."""
    with handle(g, "deploy") as run:
        _no_profile(g)  # before init writes anything
        if from_run is not None:
            if model_id or image is not None or model is not None:  # before gpubox.toml is written
                raise UsageError(
                    "deploy --from-run serves the run from the app in --dir: it takes no model ID, --image or --model"
                )
            if not ids.is_id(from_run):
                raise UsageError(f"--from-run takes a training run's gpubox ID, not '{shown(from_run)}'")
            _set_from_run(run, from_run)
        if image is not None:
            if model_id:
                raise UsageError("deploy --image takes no model ID: --model <id> adds a Hub model")
            if on is not None and on.value != TargetName.SAGEMAKER:
                raise UsageError("--image applies only to --on sagemaker")
            app_dir = _existing_image_app(g, image, model)
            if app_dir is None:
                app_dir = Path(
                    _scaffold(run, initialize, image=image, model=model, instance_type=instance_type)["app_dir"]
                )
            run.g = dataclasses.replace(g, dir=app_dir, deployment=None)
        elif model:
            raise UsageError("--model is for deploy --image: give deploy a model ID instead")
        if model_id:
            app_dir = _existing_app(g, model_id)
            if app_dir is None:
                app_dir = Path(
                    _scaffold(
                        run,
                        initialize,
                        model_id=model_id,
                        target=(on or On.sagemaker).value,
                        instance_type=instance_type,
                    )["app_dir"]
                )
                # init wrote [eks] node_selector
                instance_type = None if on and on.value == TargetName.EKS else instance_type
            run.g = dataclasses.replace(g, dir=app_dir, deployment=None)
        if on is not None:  # an existing app keeps its target
            _check_on(run.app_config(gated=True)[1], on.value)
        _gated(run, "deploy", PlanOptions(instance_type=instance_type, accept_quality_risk=accept_quality_risk))


def _set_from_run(run: Run, from_run: str) -> None:
    """deploy --from-run: from_run written into the app's v 3 gpubox.toml as init --upgrade rewrites it (the file is
    there), after the config loads with it (a target that takes none is refused, and nothing is written)."""
    res, cfg = run.app_config(gated=True)
    if cfg.v < VERSION:
        raise GpuboxError(
            "preflight",
            "bad-config",
            f"from_run is a v {VERSION} key, and {cfg.deployment}'s gpubox.toml is v {cfg.v}",
            "run gpubox init --upgrade, then deploy --from-run again",
        )
    app_dir = res.app_dir or Path()  # Run.app_config read gpubox.toml there
    new = _with_from_run((app_dir / APP_FILE).read_bytes().decode(), from_run, bool(cfg.from_run))
    # None: from_run isn't one simple line. A different value: the line went inside a multi-line string.
    ok = new is not None and config.load_app_bytes(new.encode(), app_dir / APP_FILE).from_run == from_run
    # else the whole file, as init --upgrade writes it
    text = new if ok and new is not None else dump_app(dataclasses.replace(cfg, from_run=from_run))
    data = text.encode()
    config.load_app_bytes(data, app_dir / APP_FILE)
    fsops.replace_file(app_dir, APP_FILE, data)


def _with_from_run(text: str, from_run: str, present: bool) -> str | None:
    """The file's text with `from_run = "<id>"` set and every comment kept: the key's own line replaced, or (none yet)
    the line put above the first table, or at the end. None when the key is there in another form than one line."""
    line = f'from_run = "{from_run}"'
    m = re.search(r"(?m)^[ \t]*\[", text)
    top = text[: m.start()] if m else text
    new, n = re.subn(r'(?m)^from_run[ \t]*=[ \t]*"[^"\n]*"', line, top, count=1)  # also a hand-written ""
    if n:
        return new + text[len(top) :]
    if present:
        return None
    if top and not top.endswith("\n"):
        top += "\n"
    return top + line + "\n" + text[len(top) :]


@with_globals
def stop(*, g: Globals) -> None:
    """Scale to zero now; on EKS, remove the head and every worker. Consent-gated (exit 3).

    It files the plan for gpubox approve or gpubox ui. On EKS the code ConfigMap stays, and gpubox start brings the
    deployment back."""
    with handle(g, "stop") as run:
        _gated(run, "stop", PlanOptions())


@with_globals
def start(
    hold: Annotated[
        str | None,
        typer.Option("--hold", help="Keep it warm this long (15m to 24h), then let it scale to zero."),
    ] = None,
    *,
    g: Globals,
) -> None:
    """Warm up one copy, for example before a demo; on EKS, bring back what stop removed. Consent-gated (exit 3).

    It files the plan for approval. On EKS a deployment that isn't stopped only gets the smoke request, which wakes a
    worker at zero."""
    with handle(g, "start") as run:
        hold_s = None
        if hold is not None:  # a usage error, before any event (handle reports it)
            try:
                hold_s = parse_span(hold, "--hold", "hold")
            except GpuboxError as e:
                raise UsageError(e.cause.replace(": `scale.hold`", "")) from None
        _gated(run, "start", PlanOptions(hold_s=hold_s))


@with_globals
def down(
    plan_only: Annotated[bool, typer.Option("--plan", help="List what would be deleted (read-only).")] = False,
    purge: Annotated[
        bool, typer.Option("--purge", help="A training run's: delete its outputs (runs/<id>/) too; else they stay.")
    ] = False,
    *,
    g: Globals,
) -> None:
    """Ordered teardown, verify sweep and cost receipt. Consent-gated, except --plan."""
    if plan_only:
        with handle(g, "down --plan") as run:
            doc = public_view(_make_plan(run, run.resolve(gated=False), "down", None, opts=PlanOptions(purge=purge)))
            validate_doc("plan", doc)
            if g.json_out:
                print_json(doc)
            else:
                g.say(*_plan_lines(doc))
        return
    with handle(g, "down") as run:
        res = run.resolve(gated=True)
        if _never_applied(res.deployment):  # trial 8: nothing in the cloud, so nothing to approve; ls drops it
            state.update_deployment(res.deployment, state="deleted")
            g.say(
                f"{res.deployment} had nothing in the cloud: removed from gpubox ls, its folder kept.",
                stderr=g.json_out,
            )
            if g.json_out:
                print_json({"deployment": res.deployment, "state": "deleted", "removed": []})
            return
        _gated(run, "down", PlanOptions(purge=purge))


def _never_applied(dep: str) -> bool:
    """An app's deployment that no approved apply ever reached (its ledger has no header), with no plan still waiting:
    a never-deployed app, or one whose plan expired. A cluster is cluster delete's."""
    from gpubox.ledger import Ledger

    entry = state.get_deployment(dep) or {}
    if entry.get("state") != "initialized" or entry.get("target") == TargetName.CLUSTER:
        return False
    if Ledger(state.ledger_path(dep)).replay().header is not None:
        return False
    return not any(r.get("deployment") == dep for r in consent.list_pending())


def _oldest_waiting(
    g: Globals, dep: str | None, command: str | None, *, refuse_damaged: bool = False
) -> tuple[dict, int, str | None]:
    """The oldest plan that still waits for approval (design 5.4 step 7), of `dep` and `command` when given, how many
    more wait after it, and the line that counts the damaged records skipped (None without one). A damaged record
    (consent.PendingPlan.check_record: one with no nonce, hand-written or from before nonces, has nothing to bind its card to its
    claim by; review minor 5) is never shown, nor its file's name, and never asked about (fix 4, N-1: a prompt per
    record let an agent's loop of bad files stand between the person and the real card): one line counts those in
    `dep`'s folder, or all of them, and goes with the card (_approve). With --refuse-damaged (`refuse_damaged`), the
    person's one opt-in refusal, every one a refusal can name is refused first (_refuse_damaged)."""
    now = datetime.now(timezone.utc)
    sound, damaged = consent.list_records(now)
    if refuse_damaged:
        _refuse_damaged(g, [d for d in damaged if d["refusable"] and dep in {None, d["deployment"]}])
        now = datetime.now(timezone.utc)
        sound, damaged = consent.list_records(now)
    note = _damaged_note([d for d in damaged if dep in {None, d["deployment"]}])
    waiting = [
        r
        for r in sound
        if consent.PendingRecord.from_dict(r).effective_status(now) == consent.RecordStatus.PENDING
        and (dep is None or r["deployment"] == dep)
        and (command is None or r["command"] == command)
    ]
    if not waiting:
        if note:
            g.say(note, stderr=True)
        what = f" for a {command}" if command else ""
        whose = (f" of {shown(dep)}" if command else f" for {shown(dep)}") if dep else ""
        raise GpuboxError(
            "preflight",
            "no-pending-plan",
            f"no plan waits for approval{what}{whose}",
            "ask your agent to run the command again (it files a new plan), then run gpubox approve",
        )
    return waiting[0], len(waiting) - 1, note


def _damaged_note(damaged: list[dict]) -> str | None:
    """The one line gpubox approve gives the damaged records it skipped (fix 4, N-1): their count, and how they go:
    --refuse-damaged for those a refusal can name (their files named by a plan hash), their TTL for the rest. Nothing
    of a record or its file's name: gpubox ui lists those."""
    n, named = len(damaged), sum(d["refusable"] for d in damaged)
    if not n:
        return None
    them = "it" if n == 1 else "them"
    line = f"  {n} damaged request{'' if n == 1 else 's'} skipped: gpubox shows and applies none of {them}"
    if not named:
        return f"{line} ({'it goes' if n == 1 else 'each goes'} 30 minutes after it was written)"
    return f"{line} (gpubox approve --refuse-damaged removes {them if named == n else f'{named} of them'})"


def _refuse_damaged(g: Globals, damaged: list[dict]) -> None:
    """gpubox approve --refuse-damaged (fix 4, N-1): the person's one opt-in refusal of the damaged records a refusal
    can name, each by its folder and file name alone (consent.PendingPlan.refuse with an empty nonce: none of it is believed, and
    one filed again, sound, since it was listed is stale-nonce, never refused unseen), each in one step no signal cuts.
    Its file goes, and its `consent failed refused` is written under the folder it sits in. One that is gone by then
    is counted as gone (fix 4, Nit 3), and one that can't be refused now (an apply of its deployment runs: N-2) is
    left, with its own words; then approve goes on to the real plans. One line says what was done."""
    if not damaged:
        g.say("  no damaged request to refuse", stderr=True)
        return
    refused = gone = 0
    for d in damaged:
        try:
            with terminal.deferred_interrupts():
                consent.PendingPlan(d["deployment"], d["plan_hash"]).refuse(via="approve", nonce="")
        except GpuboxError as e:
            if e.code == "no-pending-plan":
                gone += 1
            else:
                g.say(f"  left a damaged request of {d['deployment']}: {e.cause} ({e.fix})", stderr=True)
            continue
        refused += 1
    line = f"  refused {refused} damaged request{'' if refused == 1 else 's'}"
    if refused:
        line += f": gpubox removed {'its file' if refused == 1 else 'their files'}"
    if gone:
        line += f"; {gone} {'was' if gone == 1 else 'were'} already gone"
    g.say(line, stderr=True)


def _log_bug(e: BaseException) -> str:
    """A bug in an apply's end (consent.PendingPlan.run_claimed): its redacted traceback on stderr under its traceback ID, as
    handle() prints one; the run's own outcome stands."""
    tb_id, _ = terminal.internal(e)
    tb = "".join(traceback.format_exception(type(e), e, e.__traceback__))
    with contextlib.suppress(OSError):  # a hung-up terminal can't show it
        sys.stderr.write(f"internal error {tb_id}:\n{printable_lines(redact(tb))}\n")
        sys.stderr.flush()
    return tb_id


def _approve(g: Globals, rec: dict, more: int, note: str | None = None) -> tuple[ResultView, dict]:
    """One plan, rendered here, decided in this terminal and, on "yes", applied in this process through
    consent.PendingPlan.run_claimed: the apply path gpubox ui's apply thread runs (Task 13: never a second one). The record is
    untrusted (P6 salvage section 3): what shows is this process's own render of it (consent.rendered), under the
    header line, and nothing of the record but its capped expiry; a render that isn't the plan filed is refused
    plan-changed before anything shows. That rendered plan is what the claim applies. The render, the card, the
    prompt and the apply lock come before anything is decided: an interrupt there (Ctrl-C, a closed terminal's SIGHUP,
    SIGTERM) writes no event, and the plan still waits (terminal.interrupted's approve-waiting). So does an answer
    other than yes or no, which ends refused (exit 10) with nothing decided. A plan whose eval gate failed takes
    gate.OVERRIDE where any other takes "yes" (R9): a "yes" there leaves it waiting too.

    Each decision is one step that no signal cuts (terminal.deferred_interrupts; review minor 1): the claim
    (begin_apply, with the nonce of the record shown) puts `consent succeeded` on record and then claims the record,
    and a refusal writes its event and then deletes the record. A signal that came meanwhile is handled once the
    decision is made, in the words that are true: after a refusal, the refusal is the run's outcome; after a claim,
    the run ends with one terminal event (approved, nothing applied: Task 11 re-review N2) and uses the plan up, since
    its approval is spent. Only then (review minor 2): begin_apply's own refusal, even with `consent succeeded` last
    on record, uses nothing up. `note`: the line counting the damaged records skipped (_damaged_note), below the count
    of plans waiting and above the recap, which stays right above the prompt. Returns the plan's target's result view
    and the apply's result."""
    dep, h, command = rec["deployment"], rec["plan_hash"], rec["command"]
    pending = consent.PendingPlan(dep, h)
    em = Emitter(dep, path=state.events_path(dep), json_out=g.json_out, console=g.console())
    lock: consent.ApplyLock | None = None
    began, refused = False, None
    with terminal.interrupt_on_hangup():  # SIGHUP and SIGTERM end it as Ctrl-C does
        try:
            # plan-changed (its one event, via approve: fix 1, I2), or the render's own error, before anything shows
            fresh = consent.rendered(rec, via="approve")
            lines, recap = card_lines(fresh, state.last_plan(dep), state.last_deploy(dep))
            sys.stderr.write("\n".join(lines) + "\n")
            expires = consent.PendingRecord.from_dict(rec).expiry()  # the record's, capped at 30 minutes
            sys.stderr.write(f"  expires:   {now_ts(expires)}\n")
            if more:
                sys.stderr.write(f"  ({more} more waiting)\n")  # the design's words (fix 1, N4)
            if note:
                sys.stderr.write(printable(note) + "\n")
            sys.stderr.write(recap + "\n")  # the cost and the deletes again, right above the prompt (review I-1)
            words = "yes" if gate.passed(fresh.get("gate")) else gate.OVERRIDE  # R9: the human types the override
            sys.stderr.write(f'Type "{words}" to apply this plan, "no" to refuse it: ')
            sys.stderr.flush()
            answer = sys.stdin.readline().strip()
            if answer == "no":
                with terminal.deferred_interrupts():
                    pending.refuse(via="approve", nonce=rec["nonce"])
                    refused = GpuboxError(
                        "preflight",
                        "refused",
                        "you refused the plan",
                        "nothing changed; re-run the command to plan again",
                    )
                raise refused
            if answer != words:
                raise GpuboxError(
                    "preflight",
                    "refused",
                    "the plan was not approved; it still waits",
                    'run gpubox approve again and type "yes" or "no", or decide in gpubox ui'
                    if words == "yes"
                    else f'run gpubox approve again and type "{words}" or "no" (its eval gate failed; gpubox ui '
                    "won't apply it)",
                )
            target = targets.get(fresh["target"])
            lock = consent.ApplyLock(dep).acquire()
            with terminal.deferred_interrupts():
                approval, claimed = pending.begin_apply(via="approve", nonce=rec["nonce"], emitter=em)
                began = True
            em.show_unshown()  # `consent succeeded`, once the pending-dir lock is gone (review minor 3)
            # The plan rendered and shown here, under the hash the claim bound; the target's approval gate renders it once more
            result = pending.run_claimed(target, {**claimed, "plan": fresh}, approval, em, lock, bug=_log_bug)
        except BaseException as e:
            em.show_unshown()  # what the claim wrote, if it didn't get as far as showing it
            if refused is not None and e is not refused:  # a signal once the refusal was made: it is the outcome
                raise refused from None
            if began:
                if em.last is not None and (em.last["phase"], em.last["status"]) == ("consent", "succeeded"):
                    _ended_before_apply(em, e, command, h)  # approved; no apply started
            elif isinstance(e, (KeyboardInterrupt, typer.Abort)):  # nothing is on record: the plan still waits
                terminal.interruption(e, "approve-waiting")  # its words, for handle()'s report
                with contextlib.suppress(OSError):  # on a line of its own, never read as the prompt's
                    sys.stderr.write("\n")
            if isinstance(e, GpuboxError) and not g.json_out and em.last and em.last.get("error") == e.to_dict():
                raise typer.Exit(e.exit_code) from None  # its event printed the cause and fix here: once (trial 23)
            raise
        finally:
            if lock is not None:
                lock.release()
    em.result({**result, "via": "approve"})
    return targets.result_view(fresh["target"]), result


def _ended_before_apply(em: Emitter, e: BaseException, command: str, h: str) -> None:
    """gpubox approve stopped once `consent succeeded` was on record, before run_claimed took the apply over (a
    signal inside the claim or right after it): its one terminal event (terminal.interrupted's before-apply words),
    and the plan used up, claimed or not yet, since its approval is spent."""
    terminal.end_failed(em, TERMINAL_PHASE.get(command, "ready"), e, step="before-apply")
    try:  # consume's own unlink takes a record that is gone already; finding its folder can fail too (review T-3)
        consent.PendingPlan(em.deployment, h).consume()
    except Exception as bad:  # the record can't be removed: the run's own outcome stands
        _log_bug(bad)


@with_globals
def approve(
    command: Annotated[Command | None, typer.Option("--command", help="Only a plan for this command.")] = None,
    refuse_damaged: Annotated[
        bool,
        typer.Option(
            "--refuse-damaged",
            help="First refuse every damaged request (of -d's deployment, when given): gpubox removes their files and "
            "applies nothing.",
        ),
    ] = False,
    *,
    g: Globals,
) -> None:
    """Approve one pending plan in your own terminal: the oldest first (-d and --command pick which).

    gpubox renders the plan again and shows that. Type "yes" to apply it here ("deploy anyway" for a plan whose eval
    gate failed), "no" to refuse it; anything else leaves it waiting. A damaged request is never shown, only counted;
    --refuse-damaged removes them. Your coding agent runs as you: consent is a check it agrees to respect, not a
    lock."""
    with handle(g, "approve") as run:
        _no_profile(g)
        if not (sys.stdin.isatty() and sys.stderr.isatty()):
            raise GpuboxError(
                "preflight",
                "no-tty",
                "gpubox approve asks a person to type yes, so it runs only in a person's terminal",
                "run it in your own terminal, not through your agent (and not with Claude Code's `!`)",
            )
        with terminal.interrupt_on_hangup():  # --refuse-damaged's refusals (fix 4, N-1): SIGHUP and SIGTERM as Ctrl-C
            try:
                which = command.value if command else None
                rec, more, note = _oldest_waiting(g, g.deployment, which, refuse_damaged=refuse_damaged)
            except (KeyboardInterrupt, typer.Abort) as e:  # between refusals, each made whole: no plan was decided
                terminal.interruption(e, "approve-waiting")
                with contextlib.suppress(OSError):  # on a line of its own, never read as the prompt's
                    sys.stderr.write("\n")
                raise
        # Every result line names the plan's own command, the success's and each failure's (review important d)
        run.deployment, run.detail = rec["deployment"], {"command": rec["command"], "via": "approve"}
        _done(g, *_approve(g, rec, more, note))


@with_globals
def idle_on(*, g: Globals) -> None:
    """Scale to zero when idle, with a fresh warm window. Consent-gated: it files the plan for approval (exit 3)."""
    with handle(g, "idle on") as run:
        _gated(run, "idle", PlanOptions(idle="on"))


@with_globals
def idle_off(*, g: Globals) -> None:
    """Keep one warm copy, always on and priced per month. Consent-gated: it files the plan for approval (exit 3)."""
    with handle(g, "idle off") as run:
        _gated(run, "idle", PlanOptions(idle="off"))
