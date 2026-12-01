"""The gpubox CLI (interfaces doc section 1).

Every command maps errors to the interfaces doc's exit codes. A target that doesn't serve a command yet exits
preflight/not-implemented, naming the milestone that ships it.
"""

from typing import Annotated

import typer

from gpubox import __version__
from gpubox.cli import cluster, expose, init, invoke, lifecycle, observe, setup, ui
from gpubox.cli.base import Globals, with_globals

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    help="Deploy Hugging Face models and your own code into your own AWS account.",
)
bootstrap_app = typer.Typer(no_args_is_help=True, help="Print or check the one-time account bootstrap.")
idle_app = typer.Typer(no_args_is_help=True, help="Scale to zero when idle (on) or keep a warm copy (off).")
train_app = typer.Typer(no_args_is_help=True, help="Fine-tune with your own train.py on SageMaker training jobs.")
config_app = typer.Typer(no_args_is_help=True, help="Show or change ~/.gpubox/config.toml.")
cluster_app = typer.Typer(
    no_args_is_help=True, help="Create, reach or delete a private EKS Auto Mode cluster of your own."
)


def _version(value: bool) -> None:
    if value:
        typer.echo(f"gpubox {__version__}")
        raise typer.Exit


@app.callback()
@with_globals
def root(
    ctx: typer.Context,
    version: Annotated[
        bool, typer.Option("--version", callback=_version, is_eager=True, help="Show the version.")
    ] = False,
    *,
    g: Globals,
) -> None:
    """gpubox: private, scale-to-zero ML deploys in your own cloud account."""
    ctx.obj = g


# Typer lists commands in registration order, the commands before the groups: these lists are the --help order
app.command("ls")(observe.ls_cmd)
app.command("init")(init.init)
app.command("plan")(lifecycle.plan)
app.command("events")(observe.events)
app.command("deploy")(lifecycle.deploy)
app.command("invoke")(invoke.invoke)
app.command("status")(observe.status)
app.command("logs")(observe.logs)
app.command("stop")(lifecycle.stop)
app.command("start")(lifecycle.start)
app.command("down")(lifecycle.down)
app.command("approve")(lifecycle.approve)
app.command("expose")(expose.expose)
app.command("ui")(ui.ui)
app.command("forget")(observe.forget)  # after down: the local record, never a cloud resource
app.command("doctor")(setup.doctor_cmd)
app.command("recommend")(setup.recommend_cmd)
app.command(
    "request",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True, "help_option_names": []},
)(setup.request_cmd)
app.command("help")(setup.help_cmd)

bootstrap_app.command("print")(setup.bootstrap_print)
bootstrap_app.command("status")(setup.bootstrap_status)

idle_app.command("on")(lifecycle.idle_on)
idle_app.command("off")(lifecycle.idle_off)

train_app.command("init")(init.train_init)
train_app.command("plan")(lifecycle.train_plan)
train_app.command("run")(lifecycle.train_run)

config_app.command("show")(setup.config_show)
config_app.command("set")(setup.config_set)
config_app.command("unset")(setup.config_unset)

cluster_app.command("create")(cluster.cluster_create)
cluster_app.command("delete")(cluster.cluster_delete)
cluster_app.command("tunnel")(cluster.cluster_tunnel)

app.add_typer(bootstrap_app, name="bootstrap")
app.add_typer(idle_app, name="idle")
app.add_typer(train_app, name="train")
app.add_typer(config_app, name="config")
app.add_typer(cluster_app, name="cluster")


def main() -> None:
    app()
