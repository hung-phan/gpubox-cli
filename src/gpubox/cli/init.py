"""gpubox init and gpubox train init: scaffold or upgrade an app directory."""

from collections.abc import Callable
from pathlib import Path
from typing import Annotated

import typer

from gpubox import (
    config,
    fsops,
    instances,
    safe_read,
)
from gpubox.card.lines import warning_line
from gpubox.cli.base import Globals, On, Run, _app_dir, handle, print_json, with_globals
from gpubox.config import APP_FILE, VERSION, UserConfig, dump_app, read_app_bytes, resolve_region
from gpubox.errors import (
    GpuboxError,
    UsageError,
)
from gpubox.escape import shown
from gpubox.events import (
    validate_doc,
)
from gpubox.scaffold.initializers import TrainInit, initialize
from gpubox.scaffold.lines import init_lines, task_app_doc
from gpubox.scaffold.request import InitDoc, InitRequest

ACCEPT_HELP = (
    "Take the \\[engine_args] quality risks (settings that change outputs) unevaluated; gpubox's eval gate comes with the first quality-changing preset. "
    "Plan and consent show what is accepted."
)


def _scaffold(run: Run, write: Callable[[InitRequest], InitDoc], **flags) -> dict:
    """An init through `write` (gpubox.scaffold) with the globals it reads; the run names the deployment it made."""
    g = run.g
    doc = write(InitRequest(dir=g.dir, region=g.region, context=g.context, namespace=g.namespace, **flags))
    run.deployment = doc.deployment
    return doc.to_dict()


@with_globals
def train_init(
    model_id: Annotated[str | None, typer.Argument(help="Hugging Face model ID, org/name (the base model).")] = None,
    instance_type: Annotated[
        str | None,
        typer.Option(
            "--instance-type",
            help=f"A training instance type (default {instances.DEFAULT_TRAINING}); "
            "with --on eks, the node type (p4d.24xlarge).",
        ),
    ] = None,
    on: Annotated[On, typer.Option("--on", help="Target: sagemaker, or eks (Ray Train on a RayJob).")] = On.sagemaker,
    *,
    g: Globals,
) -> None:
    """Write ./<org>--<name>-train/ (or --dir): gpubox.toml, train/train.py and requirements.txt.

    Without a model ID, --dir names the new run (no base model)."""
    with handle(g, "train init") as run:
        if on == On.bedrock:
            raise UsageError("train init --on takes sagemaker or eks")
        doc = _scaffold(run, TrainInit().write, model_id=model_id, instance_type=instance_type, target=on.value)
        validate_doc("init", doc)
        if g.json_out:
            print_json(doc)
            return
        g.say(
            f"Initialized {doc['deployment']} in {doc['app_dir']} (a training run).",
            "Edit train/train.py and requirements.txt, and put your training files and test.jsonl in data/.",
        )
        for w in doc["warnings"]:
            g.console().print(warning_line(w), markup=False)


UPGRADE_MERGE_FIX = (
    "merge {old} into requirements.txt (beside gpubox.toml), delete {old}, then run gpubox init --upgrade again"
)


def _upgrade(run: Run) -> dict:
    """init --upgrade (spec 2.7), local only. A v1 or v2 gpubox.toml is rewritten as v 3 (config.upgrade reads its
    raw table, so a file an agent already gave v 3 keys upgrades too), and <dir>/code/requirements.txt, which online
    pip read and a v 3 bundle refuses (Task 6's bundle-pip-at-start, whose fix points here), moves beside gpubox.toml,
    where gpubox vendors it from, whatever the file's version. fsops.move_file orders the writes so a refusal or a
    failure leaves every file as it was: the new requirements.txt (O_EXCL), then gpubox.toml replaced atomically, then
    the old file unlinked. A v 3 file with nothing to move is left as it is."""
    app_dir = _app_dir(run.g.dir or Path.cwd())
    data = read_app_bytes(app_dir / APP_FILE)
    if data is None:
        raise GpuboxError(
            "preflight",
            "bad-config",
            f"{shown(str(app_dir / APP_FILE))} not found",
            "pass --dir with the app's directory",
        )
    from_v, cfg = config.upgrade(data, app_dir / APP_FILE)
    text = dump_app(cfg).encode()

    def swap() -> None:
        if from_v < VERSION:
            fsops.replace_file(app_dir, APP_FILE, text)

    old = f"{config.code_of(cfg).dir}/code/requirements.txt"
    root, rel = safe_read.split(app_dir)
    moved: list[str] = []
    if safe_read.read_file(root, rel / old, shown=old) is None:  # a link there is refused here: nothing changed
        swap()
    else:
        try:
            fsops.move_file(app_dir, old, "requirements.txt", between=swap)
        except GpuboxError as e:
            if e.code != "file-exists":
                raise
            raise GpuboxError(e.cls, e.code, e.cause, UPGRADE_MERGE_FIX.format(old=old)) from None
        moved.append(f"{old} -> requirements.txt")
    run.deployment = cfg.deployment
    return {
        "v": 1,
        "deployment": cfg.deployment,
        "app_dir": str(app_dir),
        "from_v": from_v,
        "to_v": VERSION,
        "moved": moved,
    }


@with_globals
def init(
    model_id: Annotated[
        str | None,
        typer.Argument(
            help="Hugging Face model ID, org/name; or your own model in the Hub layout: a folder (./my-model) or "
            "s3://<bucket>/<prefix> (with --on bedrock, a Bedrock model ID)."
        ),
    ] = None,
    blank: Annotated[bool, typer.Option("--blank", help="Your own code, with no model.")] = False,
    on: Annotated[On, typer.Option("--on", help="Target.")] = On.sagemaker,
    upgrade: Annotated[bool, typer.Option("--upgrade", help="Rewrite gpubox.toml as v 3 (local only).")] = False,
    instance_type: Annotated[
        str | None,
        typer.Option(
            "--instance-type",
            help="An allowlisted instance type; plan uses it instead of choosing. On eks: the EC2 node type, "
            "written in \\[eks] node_selector.",
        ),
    ] = None,
    image: Annotated[str | None, typer.Option("--image", help="Your own ECR image (no app/ is written).")] = None,
    model: Annotated[
        str | None, typer.Option("--model", help="With --image: a Hub model to stage at /opt/ml/model.")
    ] = None,
    custom: Annotated[
        bool, typer.Option("--custom", help="Your own Ray app in app/ for the model (task custom), whatever its task.")
    ] = False,
    trust_remote_code: Annotated[
        bool,
        typer.Option(
            "--trust-remote-code",
            help="The human's opt-in: a Ray app may run the repo's own code (auto_map); gpubox.toml records it.",
        ),
    ] = False,
    weights: Annotated[
        list[str] | None,
        typer.Option("--weights", help="NAME=org/repo: another Hub repo your own Ray app loads (repeatable)."),
    ] = None,
    add_model: Annotated[
        list[str] | None,
        typer.Option(
            "--add-model",
            help="NAME=REPO: one more engine model on the same instance, with its own inference component "
            "(repeat, at most 3; needs --instance-type).",
        ),
    ] = None,
    *,
    g: Globals,
) -> None:
    """Write ./<org>--<name>/: gpubox.toml, the task's example request and, for a Ray task, app/.

    A Ray task gets its app on the contract runtime; a vLLM or TEI task needs no app code."""
    with handle(g, "init") as run:
        if upgrade:
            if (
                model_id
                or blank
                or custom
                or trust_remote_code
                or instance_type
                or image
                or model
                or weights
                or add_model
                or g.deployment
                or on is not On.sagemaker
            ):
                # it rewrites the gpubox.toml in --dir or the cwd, whatever -d or --on names
                raise UsageError(
                    "init --upgrade takes no model ID, --blank, --custom, --trust-remote-code, --image, --model, --weights, "
                    "--add-model, "
                    "--instance-type, -d or --on"
                )
            up = _upgrade(run)
            validate_doc("upgrade", up)
            if g.json_out:
                print_json(up)
                return
            moves = [f"moved {m.replace(' -> ', ' beside gpubox.toml, as ')}" for m in up["moved"]]
            if up["from_v"] == VERSION:
                g.say(*(moves or [f"{up['deployment']} is already v 3"]))
            else:
                g.say(
                    f"upgraded {up['deployment']}: v {up['from_v']} to v 3 (gpubox.toml is rewritten: "
                    "comments in it are not kept)",
                    *moves,
                )
            return
        doc = _scaffold(
            run,
            initialize,
            model_id=model_id,
            blank=blank,
            target=on.value,
            instance_type=instance_type,
            image=image,
            model=model,
            custom=custom,
            weights=tuple(weights or ()),
            add_models=tuple(add_model or ()),
            trust=trust_remote_code,
        )
        validate_doc("init", doc)
        if g.json_out:
            print_json(doc)
            return
        out = g.console()
        # the hint's rate, as init set it
        region = resolve_region(g.region, None, UserConfig.load(), g.profile) or instances.HINT_REGION
        if doc.get("image"):
            kind = "your own image"
        elif task_app_doc(doc):
            kind = f"the {doc['task']} app"
        else:
            kind = "the generic app" if doc["edit"] else f"the {doc['engine']} preset"
        g.say(f"Initialized {doc['deployment']} in {doc['app_dir']} ({kind}).", *init_lines(doc, region))
        for w in doc["warnings"]:
            out.print(warning_line(w), markup=False)
