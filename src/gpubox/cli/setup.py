"""Setup and help: config, bootstrap, doctor, recommend, request and help."""

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

import typer

from gpubox import (
    bench,
    config,
    instances,
    targets,
    userconfig,
)
from gpubox.cli.base import Globals, Run, _app_dir, handle, print_json, with_globals
from gpubox.cli.lifecycle import _gated, _no_profile
from gpubox.config import APP_FILE, SERVING_TARGETS, TRAININGS, TargetName, UserConfig, resolve_region
from gpubox.detect import detect
from gpubox.errors import (
    GpuboxError,
    UsageError,
    not_for_training,
)
from gpubox.escape import printable, shown
from gpubox.events import (
    validate_doc,
)
from gpubox.targets.base import PlanOptions


@with_globals
def config_show(*, g: Globals) -> None:
    """Print the config.toml path and each effective value with where it comes from (read-only)."""
    with handle(g, "config show") as run:  # noqa: F841
        doc = userconfig.show()
        if g.json_out:
            print_json(doc)
            return
        g.say(f"{doc['path']} ({'exists' if doc['exists'] else 'not created yet; gpubox config set creates it'})")
        for k, v in doc["values"].items():
            g.say(f"{k} = {v['value'] if v['value'] is not None else '(unset)'}  [{v['source']}]")


def _config_edit(g: Globals, command: str, key: str, value: str | None) -> None:
    with handle(g, command):
        text, changed, commented = userconfig.edit(key, value)
        notes = [] if changed else [f"{key} is already {'unset' if value is None else 'that value'}; nothing changed"]
        if commented:
            notes.append("the old file had comments; a rewrite doesn't keep them")
        if g.json_out:
            print_json(
                {"v": 1, "path": str(config.UserConfig.path()), "changed": changed, "content": text, "notes": notes}
            )
            return
        g.say(*notes, f"{config.UserConfig.path()}:", *(text.splitlines() or ["(empty)"]))


@with_globals
def config_set(
    key: Annotated[str, typer.Argument(help="aws.profile, aws.region, aws.stack or eks.context.")],
    value: Annotated[str, typer.Argument(help="The new value.")],
    *,
    g: Globals,
) -> None:
    """Create or change a key in ~/.gpubox/config.toml (you run this; it picks which AWS identity gpubox uses)."""
    _config_edit(g, "config set", key, value)


@with_globals
def config_unset(key: Annotated[str, typer.Argument(help="The key to remove.")], *, g: Globals) -> None:
    """Remove a key from ~/.gpubox/config.toml."""
    _config_edit(g, "config unset", key, None)


@with_globals
def bootstrap_print(
    eks: Annotated[
        bool, typer.Option("--eks", help="Print an EKS deployment's S3 mode Pod Identity role and association (-d).")
    ] = False,
    bedrock_model: Annotated[
        list[str] | None, typer.Option("--bedrock-model", help="Allow this Bedrock model ID (repeat for more).")
    ] = None,
    instance_type: Annotated[
        list[str] | None,
        typer.Option(
            "--instance-type",
            help="Print the endpoint quota request for this type (repeat; default ml.c6i.xlarge and ml.g6.xlarge).",
        ),
    ] = None,
    *,
    g: Globals,
) -> None:
    """Print the CloudFormation command for the one `gpubox` stack, and the quota requests."""
    from gpubox.targets.sagemaker import bootstrap

    with handle(g, "bootstrap print") as run:
        if eks:  # M4b ruling 36: from the deployment's [eks] context alone, no AWS call
            _bootstrap_eks(run)
            return
        doc = bootstrap.print_doc_for(
            UserConfig.load(),
            profile=g.profile,
            region=g.region,
            bedrock_models=bedrock_model,
            instance_types=instance_type,
        )
        validate_doc("bootstrap-print", doc)
        if g.json_out:
            print_json(doc)
            return
        typer.echo(bootstrap.render_text(doc))


def _bootstrap_eks(run: Run) -> None:
    """`bootstrap print --eks`: the deployment's Pod Identity role and association, from gpubox.toml's [eks] context
    and the cluster ARN its kubeconfig entry names (the bucket by the stack's name rule), with no AWS call."""
    from gpubox.targets.eks.kube import ARN_RE, cluster_of
    from gpubox.targets.eks.render import s3_where
    from gpubox.targets.sagemaker import bootstrap

    _res, cfg = run.app_config(gated=False)
    if cfg.eks is None:
        raise UsageError(f"--eks prints an EKS deployment's role, and {cfg.deployment} isn't on EKS")
    arn = cluster_of(cfg.eks.context)["cluster_arn"]
    if (m := ARN_RE.match(arn)) is None or (where := s3_where(arn)) is None:
        raise GpuboxError(
            "preflight",
            "s3-mode-unavailable",
            "the context's cluster entry isn't an EKS cluster ARN, so it has no AWS account for S3 mode",
            "use the context aws eks update-kubeconfig writes",
        )
    weights, extras = bootstrap.eks_reads(cfg)
    doc = bootstrap.eks_print(
        m["account"],
        m["region"],
        where[0],
        m["name"],
        cfg.eks.namespace,
        cfg.deployment,
        weights,
        extras,
        train=cfg.target == TargetName.EKS_TRAINING,
    )
    if run.g.json_out:
        print_json(doc)
        return
    typer.echo(bootstrap.eks_text(doc))


@with_globals
def bootstrap_status(*, g: Globals) -> None:
    """Check the `gpubox` stack and its outputs (read-only)."""
    from gpubox.targets.sagemaker import bootstrap

    with handle(g, "bootstrap status"):
        doc = bootstrap.status_doc_for(UserConfig.load(), profile=g.profile, region=g.region)
        validate_doc("bootstrap-status", doc)
        if g.json_out:
            print_json(doc)
            return
        g.say(
            f"stack {doc['stack']} in {doc['account']}/{doc['region']}: version {doc['bootstrap_version']}, "
            f"bucket {doc['bucket']}",
        )


@with_globals
def doctor_cmd(*, g: Globals) -> None:
    """Check your setup: config, region, AWS credentials, the gpubox stack and role, and the UI port (read-only).

    With --context and -n, or in an app whose gpubox.toml has \\[eks], it checks that EKS context instead: kubectl,
    the cluster, KubeRay, the Kubernetes version, your rights in the namespace and its private-only quota."""
    from gpubox import doctor
    from gpubox.errors import EXIT

    with handle(g, "doctor"):
        context, namespace = g.context, g.namespace
        if not (context and namespace):
            try:  # the app's [eks]; a gpubox.toml that doesn't load leaves doctor as it is
                app_cfg = config.load_app_if_present(_app_dir(g.dir or Path.cwd()) / APP_FILE)
            except GpuboxError:
                app_cfg = None
            if app_cfg is not None and app_cfg.eks is not None:
                context, namespace = context or app_cfg.eks.context, namespace or app_cfg.eks.namespace
        if context and namespace:
            report = doctor.run_eks(context, namespace, profile=g.profile, env_profile=os.environ.get("AWS_PROFILE"))
        elif context or namespace:
            raise UsageError("gpubox doctor checks an EKS context with both --context and -n")
        else:
            report = doctor.run(profile=g.profile, region=g.region, env_profile=os.environ.get("AWS_PROFILE"))
        doc = report.to_dict()
        validate_doc("doctor", doc)
        if g.json_out:
            print_json(doc)
        else:
            for line in report.lines():
                typer.echo(line)
        if not report.ok:
            raise typer.Exit(EXIT["preflight"])


def _bench_cost_line(b: dict) -> str:
    """What a benchmark can cost (bench.cost_of), as plain recommend prints it, above any last run."""
    return (
        "benchmark: gpubox recommend --benchmark files a plan to measure what is deployed "
        f"({shown(b['instance_type'])}) while it serves, for at most {b['max_s']} s of load; it can cost "
        f"{shown(bench.cost_clause(b))}"
    )


PRESET_WORDS = {"demo": "scale to zero", "warm": "kept warm"}  # recommend's text; --json keeps the preset names


def _recommend_lines(doc: dict) -> list[str]:
    """gpubox recommend's text: a header, then one line per row, each number beside its label. Every field is escaped
    (escape.shown)."""

    def s(v) -> str:
        return shown(str(v))

    rows = doc["rows"]
    out = []
    if rows:
        out.append(
            f"{s(doc['deployment'])}, goal {s(doc['goal'])}: prices are {s(rows[0]['price_source'])} (as of "
            f"{s(rows[0]['price_as_of'])})"
        )
        # Measured 2026-11-22, by following this ranking by hand: every row it put first was a type the account's
        # gpubox stack leaves out of AllowedInstanceTypes, so plan then refused it with instance-not-allowed. The
        # ranking makes no AWS call by design (W10), so it cannot know that list; it can say so.
        out.append(
            "  these rows are ranked offline: gpubox makes no AWS call here, so it reads neither your quotas nor "
            "your gpubox stack's AllowedInstanceTypes. gpubox plan reads both, and names the types your stack "
            "allows if it refuses one"
        )
    for r in rows:
        start = (
            f"first reply ~{s(r['first_200_s'])} s after a cold start [{s(r['start_evidence'])}: {s(r['start_basis'])}]"
            if r["first_200_s"] is not None
            else s(r["start_basis"])
        )
        month = (
            f", ~${s(r['idle_usd_per_month'])}/month [{s(r['idle_month_evidence'])}]" if r["preset"] == "warm" else ""
        )
        start += f"; idle ${s(r['idle_usd_per_hour'])}/h [{s(r['idle_hour_evidence'])}]{month} ({s(r['idle_basis'])})"
        # trial 2 (2026-11-03): plain preset words, and a tie with the pick said as one
        same = r is not rows[0] and r["preset"] == "demo" and r["usd_per_hour"] == rows[0]["usd_per_hour"]
        tie = f" (same price as {s(rows[0]['instance_type'])})" if same else ""
        out.append(
            f"{s(r['instance_type'])}  {PRESET_WORDS.get(r['preset'], s(r['preset']))}  ${s(r['usd_per_hour'])}/h "
            f"[{s(r['price_evidence'])}]{tie}  {'' if r['feasible'] else 'NOT FEASIBLE: '}{s(r['reason'])} [fit "
            f"{s(r['fit_evidence'])}, quota {s(r['quota'])}]  {start}"
        )
    b = doc.get("benchmark")
    runs = [_bench_cost_line(b), *(bench.run_lines(b) if b.get("steps") else [])] if b else []
    return [*out, *([s(doc["note"])] if doc.get("note") else []), *runs]


@with_globals
def recommend_cmd(
    benchmark: Annotated[
        bool,
        typer.Option(
            "--benchmark",
            help="Measure what is deployed with a short load while it serves. Consent-gated: it files the plan for "
            "gpubox approve or gpubox ui (exit 3), whose card shows what it can cost.",
        ),
    ] = False,
    *,
    g: Globals,
) -> None:
    """Rank a few instance types by price, fit and time to the first 200, each labelled (no AWS call).

    For a deployment, also what a benchmark can cost and the last one's measured steps. --benchmark files one: once
    the person approves it, it measures the deployment as deployed (its instance type, engine and copies) with
    gpubox's own short load through InvokeEndpoint (EKS: from a short-lived pod in its namespace), only while it
    serves; it never wakes a copy. A generative LLM streams fixed-length chat completions and reports tokens/s, TTFT
    and inter-token latency.
    """

    from gpubox.targets.sagemaker.aws import check_region
    from gpubox.targets.sagemaker.instance_walk import recommend_for, substituted_region

    with handle(g, "recommend") as run:
        if benchmark:
            _no_profile(g)  # before any read, as _gated does: the approval runs as the [aws] profile's identity
        _, cfg = run.app_config(gated=benchmark)  # a gated run never guesses the deployment
        if cfg.target == TargetName.BEDROCK:
            from gpubox.targets.bedrock.target import not_for_bedrock  # boto3 loads with it

            raise not_for_bedrock("recommend")
        if cfg.target in TRAININGS:
            raise not_for_training("recommend")
        if cfg.target not in SERVING_TARGETS:
            raise GpuboxError(
                "preflight",
                "recommend-sagemaker-only",
                f"{cfg.deployment} targets {cfg.target}, and the recommender ranks SageMaker instance types",
                "plan an EKS deployment with gpubox plan; its sizing comes with M4b",
            )
        if cfg.target == TargetName.EKS:  # no rows: the node pool picks the node; a deployment's benchmark still runs
            rows, note = [], "the rows rank SageMaker instance types; on EKS the node pool picks the node"
        else:
            # W10: no AWS call, the rates of the region plan uses
            region = resolve_region(g.region, cfg, UserConfig.load(), g.profile)
            region = check_region(region) if region else instances.HINT_REGION  # before any Hub read
            # A region gpubox ships no rates for used to refuse here and send the reader to `gpubox plan`, which
            # needs the credentials and the account stack this command exists to work without: a loop with no way
            # out for anyone outside us-east-1 and us-west-2 (cold-start trial, 2026-11-19). So it prices from the
            # reference region instead and says so. An estimate from the wrong region is worth more than no number
            # to someone deciding whether to set an AWS account up at all, as long as nothing hides which it is.
            priced, substituted = instances.hint_region(region), not instances.rates(region)
            src = targets.weights_source(cfg, UserConfig.load(), region=priced, profile=None, app_dir=None)
            found = (
                detect(cfg.model, cfg.revision, target=cfg.target, patterns=cfg.model_files, source=src)
                if cfg.model
                else None
            )
            rows, note = recommend_for(cfg, found, priced)
            if substituted:
                note = " ".join(filter(None, (substituted_region(region, priced), note)))
        if benchmark:  # R7: after recommend's own checks, so none can refuse after a paid run
            targets.config_for("invoke", cfg.deployment)  # never deployed or taken down: not-deployed, no AWS call
            # R7, before _gated takes the apply lock, which status reads as `updating` (busy_state)
            max_s = (bench.cost_of(cfg.deployment) or {}).get("max_s", bench.MAX_S)
            why = bench.refusal(targets.get(cfg.target).status(cfg.deployment), datetime.now(timezone.utc), max_s)
            if why is not None:
                raise why
            # files the plan and exits 3; the approving process runs it (bench.run)
            _gated(run, "benchmark", PlanOptions())
        cost = bench.cost_of(cfg.deployment)  # what a benchmark can cost: local files, no AWS call
        doc = {
            "v": 1,
            "deployment": cfg.deployment,
            "goal": cfg.goal,
            "rows": [r.to_dict() for r in rows],
            **({"note": note} if note else {}),
            **({"benchmark": {**cost, **(bench.last_run(cfg.deployment) or {})}} if cost else {}),
        }
        validate_doc("recommend", doc)
        if g.json_out:
            print_json(doc)
            return
        g.say(*_recommend_lines(doc))


# The commands that only file a plan for the person's approval (exit 3), as `gpubox request` takes them: the words
# that name each one (recommend's only with --benchmark; idle's on or off is idle's own to check)
REQUESTS = (
    ("deploy",),
    ("stop",),
    ("start",),
    ("down",),
    ("idle",),
    ("train", "run"),
    ("cluster", "create"),
    ("cluster", "delete"),
    ("recommend",),
)


def request_cmd(ctx: typer.Context) -> None:
    """File a plan for your approval: `gpubox request deploy` is `gpubox deploy`, by a name that says so.

    It changes nothing in your account until you run gpubox approve. It takes deploy, stop, start, down, idle on|off,
    train run, cluster create|delete and recommend --benchmark, with their own options."""
    # first-user trials 6, 7 and 9: an agent's permission check read `gpubox deploy` as an apply and refused it
    args = list(ctx.args)
    if not args or args[0] in {"--help", "-h"}:
        typer.echo(ctx.get_help())
        return
    ok = next((w for w in REQUESTS if tuple(args[: len(w)]) == w), None)
    if ok is None or (ok == ("recommend",) and "--benchmark" not in args):
        typer.echo(
            f"error: gpubox request takes a command that only files a plan, not {printable(' '.join(args[:2]))}; "
            "see gpubox request --help",
            err=True,
        )
        raise typer.Exit(2)
    root = ctx.find_root().obj
    g = root if isinstance(root, Globals) else Globals()
    given = [
        *(["--json"] if g.json_out else []),
        *(["--no-color"] if g.no_color else []),
        *[
            x
            for k, flag in (
                ("dir", "--dir"),
                ("deployment", "-d"),
                ("profile", "--profile"),
                ("region", "--region"),
                ("context", "--context"),
                ("namespace", "-n"),
            )
            if (v := getattr(g, k)) is not None
            for x in (flag, str(v))
        ],
    ]
    from gpubox.cli import app  # the root app registers this command, so it is imported at run time

    app(args=[*given, *args], prog_name="gpubox")


def help_cmd(ctx: typer.Context) -> None:
    """Show this command list, as gpubox --help does."""
    typer.echo(ctx.parent.get_help() if ctx.parent else ctx.get_help())
