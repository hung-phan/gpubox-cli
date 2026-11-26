"""What every gpubox command shares: the global flags, a run's error handling and its JSON line."""

import contextlib
import functools
import inspect
import json
import sys
import traceback
from collections.abc import Generator
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from gpubox import (
    state,
    targets,
    terminal,
)
from gpubox.config import (
    APP_FILE,
    EKS_TARGETS,
    AppConfig,
    TargetName,
    load_app,
)
from gpubox.errors import (
    EXIT_INTERNAL,
    GpuboxError,
    NeedsApproval,
    UsageError,
    not_for_cluster,
    redact,
)
from gpubox.escape import on_terminal, printable, printable_lines, shown
from gpubox.events import (
    Emitter,
    stdout_gone,
)


class On(str, Enum):
    """--on's choices for typer: a subset of config.TargetName (training and cluster have their own commands)."""

    sagemaker = "sagemaker"
    eks = "eks"
    bedrock = "bedrock"


MUTATING = {"deploy", "start", "stop", "idle on", "idle off", "down", "approve", "train"}


@dataclass
class Globals:
    json_out: bool = False
    dir: Path | None = None
    deployment: str | None = None
    profile: str | None = None
    region: str | None = None
    context: str | None = None
    namespace: str | None = None
    no_color: bool = False

    def console(self, stderr: bool = False) -> Console:
        """No highlighting, and no emoji codes (merge re-review R4): what it prints can hold the app's text."""
        return Console(no_color=self.no_color, highlight=False, emoji=False, stderr=stderr)

    def say(self, *lines: str, stderr: bool = False) -> None:
        """Plain lines on stdout (or stderr): no markup, emoji codes or wrapping, so each stays one line. Each is
        escaped (escape.printable; merge re-review N3): what reaches the terminal is printable ASCII, whatever a caller
        passes (a status line's fix, a log warning), and text already escaped passes unchanged. A line break in it is
        escaped too (R3), so the app's text can't add a line of gpubox's own (a `fix:`)."""
        out = self.console(stderr=stderr)
        for line in lines:
            out.print(printable(line), markup=False, emoji=False, soft_wrap=True)


_KW = inspect.Parameter.KEYWORD_ONLY
GLOBAL_PARAMS = [
    inspect.Parameter(
        "json_out",
        _KW,
        default=False,
        annotation=Annotated[bool, typer.Option("--json", help="Machine-readable output (interfaces doc section 3).")],
    ),
    inspect.Parameter(
        "dir",
        _KW,
        default=None,
        annotation=Annotated[Path | None, typer.Option("--dir", help="App directory (it holds gpubox.toml).")],
    ),
    inspect.Parameter(
        "deployment",
        _KW,
        default=None,
        annotation=Annotated[str | None, typer.Option("-d", "--deployment", help="Deployment ID.")],
    ),
    inspect.Parameter(
        "profile",
        _KW,
        default=None,
        annotation=Annotated[str | None, typer.Option("--profile", help="AWS profile (overrides config.toml).")],
    ),
    inspect.Parameter(
        "region",
        _KW,
        default=None,
        annotation=Annotated[str | None, typer.Option("--region", help="AWS region (overrides config.toml).")],
    ),
    inspect.Parameter(
        "context",
        _KW,
        default=None,
        annotation=Annotated[str | None, typer.Option("--context", help="Kube context (EKS).")],
    ),
    inspect.Parameter(
        "namespace",
        _KW,
        default=None,
        annotation=Annotated[str | None, typer.Option("-n", "--namespace", help="Namespace (EKS).")],
    ),
    inspect.Parameter(
        "no_color", _KW, default=False, annotation=Annotated[bool, typer.Option("--no-color", help="Plain output.")]
    ),
]
_GLOBAL_NAMES = [p.name for p in GLOBAL_PARAMS]


def with_globals(fn):
    """Add the global flags to a command, so they parse before or after it. The command-level value wins."""
    sig = inspect.signature(fn)
    own = [p for p in sig.parameters.values() if p.name != "g"]
    # Typer 0.27 vendors its own Click (typer._click), so the root context comes in as an injected typer.Context.
    own_ctx = next((p.name for p in own if p.annotation is typer.Context), None)  # Typer injects one Context only
    extra = [] if own_ctx else [inspect.Parameter("gpubox_ctx", _KW, annotation=typer.Context)]

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        given = {name: kwargs.pop(name) for name in _GLOBAL_NAMES}
        ctx = kwargs[own_ctx] if own_ctx else kwargs.pop("gpubox_ctx")
        root = ctx.find_root().obj
        merged = {
            name: given[name]
            if given[name] not in (None, False) or not isinstance(root, Globals)  # noqa: PLR6201  value may be unhashable (set membership would raise)
            else getattr(root, name)
            for name in _GLOBAL_NAMES
        }
        return fn(*args, g=Globals(**merged), **kwargs)

    wrapper.__signature__ = sig.replace(parameters=own + GLOBAL_PARAMS + extra)  # pyrefly: ignore[missing-attribute]  inspect reads __signature__; typer builds the CLI from it
    wrapper.__annotations__ = {
        **{k: v for k, v in fn.__annotations__.items() if k != "g"},
        **{p.name: p.annotation for p in GLOBAL_PARAMS + extra},
    }
    return wrapper


@dataclass
class Run:
    g: Globals
    command: str
    deployment: str | None = None
    # The failed `result` line's detail (_report): {"command": command} unless the run says otherwise, as `gpubox
    # approve` does once it has a plan, so every result line it prints names that plan's command.
    detail: dict | None = None

    def resolve(self, *, gated: bool) -> state.Resolved:
        """The deployment, with --dir resolved first (R6): the person's own links on the way to it are followed once,
        here, and every read below the app dir then follows none."""
        g = self.g
        directory = _app_dir(g.dir) if g.dir is not None else None
        res = state.resolve_deployment(g.deployment, directory, gated=gated)
        self.deployment = res.deployment
        if (
            self.command.split(" ")[0] in NOT_FOR_HYPERPOD
            and (state.get_deployment(res.deployment) or {}).get("target") == TargetName.CLUSTER
        ):
            raise not_for_cluster(self.command, res.deployment)
        flags = (g.context or g.namespace) and self.command not in {"deploy", "plan"}  # those check [eks] themselves
        if flags and (state.get_deployment(res.deployment) or {}).get("target") in EKS_TARGETS:
            from gpubox.targets.eks.target import same_place

            same_place(res.deployment, g.context, g.namespace)
        return res

    def app_config(self, *, gated: bool, command: str | None = None) -> tuple[state.Resolved, AppConfig]:
        res = self.resolve(gated=gated)
        return res, _config(res, command)


def print_json(obj) -> None:
    """One JSON line on stdout. On a terminal (merge re-review R2) everything outside ASCII is \\u-escaped: a document
    can hold the app's text (an error's cause, a log line, a reply), and a C1 control or a bidi override in it would
    reach the terminal raw. Piped, it is as before: UTF-8."""
    sys.stdout.write(json.dumps(obj, separators=(",", ":"), ensure_ascii=on_terminal(sys.stdout)) + "\n")
    sys.stdout.flush()


def _report(run: Run, err: dict) -> None:
    g = run.g
    if g.json_out:
        if run.command in MUTATING and run.deployment:
            Emitter(run.deployment, path=None, json_out=True).result(
                run.detail or {"command": run.command}, status="failed", error=err
            )
        else:
            doc = {"v": 1, "command": run.command, "error": err}
            if run.deployment:
                doc["deployment"] = run.deployment
            print_json(doc)
    else:
        # escape.printable, field by field (merge re-review N3): a cause can be the deployed app's own words
        text = f"{printable(err['class'])}/{printable(err['code'])}: {printable(str(err['cause']))}"
        text += f"\nfix: {printable(str(err['fix']))}" if err["fix"] else ""
        g.console(stderr=True).print(text, markup=False)


@contextlib.contextmanager
def handle(g: Globals, command: str) -> Generator[Run, None, None]:
    run = Run(g, command)
    err_console = g.console(stderr=True)
    try:
        yield run
    except (KeyboardInterrupt, typer.Abort) as e:
        if command not in MUTATING:
            raise  # a read-only command (logs --follow) ends as Click ends it
        _report(run, terminal.interruption(e))  # --json still ends with a result: the terminal event's error
        raise typer.Exit(EXIT_INTERNAL) from None
    except (typer.Exit, typer.TyperException):
        raise
    except UsageError as e:
        err_console.print(f"error: {printable(str(e))}", markup=False)
        if g.json_out:
            _report(
                run,
                {
                    "class": "usage",
                    "code": "bad-arguments",
                    "cause": redact(str(e)),
                    # The cause of a usage error names the thing to change, and a refusal whose cause already says
                    # "drop --profile" sent its reader to a help page that lists --profile as an ordinary option
                    # (cold-start trial, 2026-11-19). So: the cause first, the help second.
                    "fix": "do what the cause says; `gpubox <command> --help` lists that command's options",
                    "logs_tail": "",
                },
            )
        raise typer.Exit(UsageError.exit_code) from None
    except NeedsApproval as n:
        r = n.result
        if g.json_out:
            Emitter(r["deployment"], path=None, json_out=True).result(r, status="needs-approval")
        else:  # no hash (R65): plans are picked by deployment and command, never by a hash quoted in chat
            ui = ", or in `gpubox ui`" if "gpubox ui" in r["approve_at"] else ""  # a failed eval gate's: approve only
            g.say(
                f"Needs approval: the {r['command']} of {r['deployment']} waits until {r['expires_at']}. Approve it "
                f"with `{r['approve_line']}` in your own terminal{ui}.",
                stderr=True,
            )
        raise typer.Exit(NeedsApproval.exit_code) from None
    except GpuboxError as e:
        _report(run, e.to_dict())
        raise typer.Exit(e.exit_code) from None
    except BrokenPipeError:  # stdout's reader went away (`gpubox logs --follow | head`): end quietly, as on SIGPIPE
        stdout_gone()
        raise typer.Exit(0) from None
    except Exception as e:  # a bug: exit 1 with a traceback ID, and never secrets
        tb_id, err = terminal.internal(e)  # the ID end_failed may have put in a `failed` event already
        err_console.print(f"internal error {tb_id}:\n{printable_lines(redact(traceback.format_exc()))}", markup=False)
        _report(run, err)
        raise typer.Exit(EXIT_INTERNAL) from e


# ---- deployment commands ------------------------------------------------------------------------------------


def _app_dir(path: Path) -> Path:
    """An app dir as gpubox records and reads it (P6 salvage R6): resolved once, here, from the path the person typed
    (--dir, or the folder init makes). Every read below it then walks no-follow from its parent's realpath, so a link
    a project holds inside the app dir is refused, never followed. A path that can't be resolved is classified
    (state.resolved)."""
    return state.resolved(path)


NOT_FOR_HYPERPOD = frozenset(
    {"deploy", "plan", "stop", "start", "idle", "invoke", "logs", "benchmark", "train", "recommend"}
)


def _config(res: state.Resolved, command: str | None = None) -> AppConfig:
    """What a command plans from. `stop`, `start` and `down` plan what is deployed (Target.config_for: the ledger and
    the deploy's carried plan fields), as their approval's re-render does, so an edit that isn't deployed yet can't
    reach their plans and a moved, deleted or broken gpubox.toml blocks none of them (spec 8.3). The others read
    gpubox.toml where it was found."""
    if (
        command in targets.FROM_DEPLOYED
        or (state.get_deployment(res.deployment) or {}).get("target") == TargetName.CLUSTER
    ):
        return targets.config_for(command or "deploy", res.deployment)
    if res.app_dir is None:
        raise state.no_app_dir(res.deployment)
    cfg = load_app(res.app_dir / APP_FILE)
    if cfg.deployment != res.deployment:
        raise GpuboxError(
            "preflight",
            "bad-config",
            f"'{shown(str(res.app_dir / APP_FILE))}' belongs to {cfg.deployment}, not {res.deployment}",
            "pass the matching -d or --dir",
        )
    return cfg
