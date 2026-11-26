"""The dashboard's deployment screens and their reads, GET only: /d/<id> and its playground page, the deployment list,
a deployment's status, events and logs, the playground's defaults and routes, and a route's example."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from gpubox import consent, ids, state, targets
from gpubox.errors import GpuboxError
from gpubox.escape import printable, shown
from gpubox.events import now_ts, read_events, render
from gpubox.invoke import MAX_BODY
from gpubox.targets import offers
from gpubox.targets.deployed import DeployedRecord
from gpubox.ui.playground import invoke_target
from gpubox.ui.web import PROXIED_CSP, deny, internal, invoke_error, page, read_or_error
from gpubox.views import log_line, log_reader, ls_doc, status_lines

if TYPE_CHECKING:
    from starlette.requests import Request

    from gpubox.invoke.defaults import Defaults
    from gpubox.serve_runtime.contract import Contract
    from gpubox.ui.context import UiContext

DASH_KEYS = ("id", "target", "model", "app", "state", "region")  # of gpubox ls's row: never its account or app_dir
STATUS_KEYS = ("deployment", "target", "state", "region", "instance_type", "price_per_hour", "copies", "instances")
EVENTS_SHOWN = 50
LOG_WINDOW = timedelta(minutes=30)
LOG_LINES = 200
LOG_LINE_CHARS = 2_000  # a CloudWatch event can be 256 KB: 200 lines stay about 400 KB


def _entry(dep: str) -> dict:
    """The deployment's index entry; a bad or unknown ID is refused (404), before any file under it is read."""
    entry = state.get_deployment(dep) if ids.is_id(dep) else None
    if entry is None:
        raise GpuboxError("preflight", "unknown-deployment", "no such deployment", "see gpubox ls")
    return entry


def page_defaults(d: Defaults) -> dict:
    """GET /api/d/<id>/playground: the request editor's defaults. The example goes as text when it is UTF-8, else
    as null (the editor holds text; a binary body is sent from gpubox invoke --file or a script)."""
    example = None
    if d.example is not None:
        try:
            example = d.example.decode("utf-8")
        except UnicodeDecodeError:
            example = None
    return {
        "v": 1,
        "task": d.task or None,
        "content_type": d.content_type,
        "accept": d.accept,
        "custom_attributes": d.custom_attributes,
        "example": example,
        "input_schema": d.input_schema,
        "output": d.output,
        "warning": d.warning,
    }


def page_routes(contract: Contract) -> list[dict]:
    """The route picker's routes: the ones the page can send through InvokeEndpoint, each once. A proxy-only route
    is /r/'s to translate (DeployedRecord.route refuses it here). An alias (Ray's /predict) is its route's other name: it is
    listed under that route's `aliases`, so [invoke] naming it selects its route (Task 17 review N1)."""
    return [
        {
            "path": r.path,
            "family": r.family,
            "media": list(r.media),
            "accept": r.accept,
            "stream": r.stream and contract.engine == "vllm",
            "example": r.example,
            "aliases": [a.path for a in contract.routes if a.alias_of == r.path],
        }
        for r in contract.routes
        if not r.proxy_only and not r.alias_of
    ]


def _playground(dep: str) -> dict:
    """GET /api/d/<id>/playground's answer: the editor's defaults, the deployed contract's routes (what is deployed,
    never gpubox.toml; TEI takes no route=), and the request cap, which the page holds a chosen file to before it
    sends one (Task 17 review M1)."""

    doc = page_defaults(invoke_target(dep)[1])
    contract = DeployedRecord(dep).contract()
    return doc | {
        "engine": contract.engine,
        "routes": page_routes(contract),
        "takes_route": contract.engine != "tei",
        "max_body": MAX_BODY,
    }


def _text(v):
    return shown(v) if isinstance(v, str) else v


def _deployments() -> dict:
    """GET /api/deployments: gpubox ls's rows (views.ls_doc), each string escaped as ls prints it, with the last
    approved plan's instance type and rate (null when its plan.json doesn't read), and what its target offers
    (targets.offers: playground, logs, the terminal commands); and how many pending records are
    damaged (consent.list_records), which the home links to /approve, where each can be refused."""

    rows = []
    for d in ls_doc()["deployments"]:
        last = read_or_error(state.last_plan, d["id"]) if ids.is_id(d["id"]) else None
        last = last if isinstance(last, dict) else {}
        row = {k: _text(d.get(k)) for k in DASH_KEYS}
        have = offers.of(d.get("target"))
        rows.append(
            row
            | {k: _text(last.get(k)) for k in ("instance_type", "price_per_hour")}
            | {"awaiting_approval": d.get("awaiting_approval", [])}
            | {"playground": have.playground, "logs": have.logs}
            | {"commands": [c.format(dep=row["id"]) for c in have.commands]}
        )
    return {"v": 1, "deployments": rows, "damaged": len(consent.list_records()[1])}


def _cost(dep: str, doc: dict) -> dict | None:
    """The cost so far: a removed deployment's receipt (down's), else what its target counts now (offers.Offers.cost).
    Either way `basis` says what the number counts when it counts less than everything; None when it counts none."""
    final = doc.get("receipt")
    if isinstance(final, dict):
        usd = final.get("usd_upper_bound")
        # Bedrock's receipt prices its tokens in `usd`; audit 2026-11-17: a cluster's its own parts in `usd_fixed`
        fixed = usd is None and "usd" not in final and final.get("usd_fixed") is not None
        usd = final.get("usd", final.get("usd_fixed")) if usd is None else usd
        # the basis goes with the number: a cluster's own parts bound nothing (its nodes billed too), so the page must
        # not word it "at most" the way it words an endpoint's upper bound (frontend lib.costLine)
        return {
            "usd": usd,
            "endpoint_hours": final.get("endpoint_hours"),
            "final": True,
            **({"basis": "own-parts"} if fixed else {}),
        }
    now = offers.of(doc.get("target")).cost(dep, doc)
    return None if now is None else asdict(now) | {"final": False}


def _status(dep: str) -> dict:
    """GET /api/d/<id>/status: gpubox status's document (never --serving: that read is traffic) by STATUS_KEYS, so no
    account, with its plain lines escaped and scrubbed (spec 6) and the cost so far."""
    from gpubox.targets.aws_session import scrub

    doc = targets.get(_entry(dep).get("target", "sagemaker")).status(dep)
    return (
        {"v": 1}
        | {k: _text(doc.get(k)) for k in STATUS_KEYS}
        | {"billing": (have := offers.of(doc.get("target"))).billing, "estimate": have.estimate}
        | {"lines": [scrub(printable(line)) for line in status_lines(doc, cost=False)], "cost": _cost(dep, doc)}
    )


def _events(dep: str) -> dict:
    """GET /api/d/<id>/events: gpubox events' own lines (events.render escapes them), scrubbed, the newest
    EVENTS_SHOWN oldest first, and how many older ones there are."""
    from gpubox.targets.aws_session import scrub

    _entry(dep)
    evs = read_events(state.events_path(dep))
    return {"v": 1, "lines": [scrub(render(e)) for e in evs[-EVENTS_SHOWN:]], "more": max(0, len(evs) - EVENTS_SHOWN)}


def log_tail(entries) -> tuple[list[str], bool]:
    """The newest LOG_LINES of `entries` (logs.entries), oldest first, each as gpubox logs prints it (views.log_line),
    escaped and scrubbed, and cut at LOG_LINE_CHARS; and whether older ones were dropped."""
    from gpubox.targets.aws_session import scrub

    entries = list(entries)
    lines = [scrub(printable(log_line(e))) for e in entries[-LOG_LINES:]]
    return [x if len(x) <= LOG_LINE_CHARS else x[:LOG_LINE_CHARS] + "..." for x in lines], len(entries) > LOG_LINES


def _logs(dep: str) -> dict:
    """GET /api/d/<id>/logs: the last LOG_WINDOW of gpubox logs (the reads it makes), as log_tail keeps them. A Bedrock
    deployment has no container logs; an EKS one's are its pods' (views.log_reader)."""

    _entry(dep)  # an unknown ID is refused before any read
    read = log_reader(dep)
    # shortcut: logs.fetch reads the whole window into memory (it sorts across groups), so memory grows with what the
    # app logs in LOG_WINDOW; if a chatty app makes that too big, read each stream backward (startFromHead=False) as
    # logs.tail does, or shorten LOG_WINDOW
    since = datetime.now(timezone.utc) - LOG_WINDOW
    lines, more = log_tail(read(dep, since, follow=False))
    return {"v": 1, "from": now_ts(since), "lines": lines, "more": more}


async def _answer(fn, *args) -> Response:
    """A dashboard read's answer, built off the event loop (it reads files, and status and logs read AWS): a
    GpuboxError as the page's error object, anything else a bug's traceback ID."""
    try:
        return JSONResponse(await run_in_threadpool(fn, *args))
    except GpuboxError as e:
        return invoke_error(e)
    except Exception as e:
        return internal(e)


def _example(dep: str, name: str) -> tuple[bytes, str] | None:
    """One of the deployed contract's route examples, filled (Catalog.filled), and the Content-Type that sends it; None
    for a name the contract doesn't list."""
    from gpubox.contracts import catalog

    invoke_target(dep)
    if name not in {r.example for r in DeployedRecord(dep).contract().routes if r.example}:
        return None
    cat = catalog.load()
    return cat.filled(name), cat.example_type(name)


@dataclass(frozen=True)
class DeploymentRoutes:
    """A deployment's screens (the app's page and the playground page, `ctx.pages`) and the dashboard's reads."""

    ctx: UiContext

    def routes(self) -> list[Route]:
        return [
            Route("/d/{deployment}", self.overview, methods=["GET"]),
            Route("/d/{deployment}/playground", self.deployment_view, methods=["GET"]),
            Route("/api/deployments", self.deployments_json, methods=["GET"]),
            Route("/api/d/{deployment}/playground", self.playground_json, methods=["GET"]),
            Route("/api/d/{deployment}/status", self.status_json, methods=["GET"]),
            Route("/api/d/{deployment}/events", self.events_json, methods=["GET"]),
            Route("/api/d/{deployment}/logs", self.logs_json, methods=["GET"]),
            Route("/api/d/{deployment}/examples/{name}", self.example_route, methods=["GET"]),
        ]

    @staticmethod
    def _unknown(dep: str) -> Response | None:
        if not (ids.is_id(dep) and state.get_deployment(dep)):
            return deny(404, "unknown-deployment", "no such deployment", "see gpubox ls")
        return None

    async def overview(self, request: Request) -> Response:
        """GET /d/<id>: the app's deployment screen, for any indexed deployment."""
        return self._unknown(request.path_params["deployment"]) or page(self.ctx.pages.app, self.ctx.launch.port)

    async def deployment_view(self, request: Request) -> Response:
        """GET /d/<id>/playground: the page opens for any indexed deployment; its API calls say why one can't be
        called."""
        return self._unknown(request.path_params["deployment"]) or page(
            self.ctx.pages.playground, self.ctx.launch.port, media=True
        )

    async def playground_json(self, request: Request) -> Response:
        # off the event loop (main-sec review I1): invoke_target reads the app dir's gpubox.toml and playground.json
        return await _answer(_playground, request.path_params["deployment"])

    async def deployments_json(self, request: Request) -> Response:
        return await _answer(_deployments)

    async def status_json(self, request: Request) -> Response:
        return await _answer(_status, request.path_params["deployment"])

    async def events_json(self, request: Request) -> Response:
        return await _answer(_events, request.path_params["deployment"])

    async def logs_json(self, request: Request) -> Response:
        return await _answer(_logs, request.path_params["deployment"])

    async def example_route(self, request: Request) -> Response:
        """GET /api/d/<id>/examples/<name>: one of the deployed contract's route examples, filled (Catalog.filled),
        with the Content-Type that sends it. The route picker loads it; a raw-media one is sent as a file."""
        dep, name = request.path_params["deployment"], request.path_params["name"]
        try:
            found = await run_in_threadpool(_example, dep, name)  # off the event loop: it reads files (I1)
        except GpuboxError as e:
            return invoke_error(e)
        except Exception as e:
            return internal(e)
        if found is None:
            return deny(404, "no-example", "this deployment's routes have no such example", "")
        return Response(found[0], media_type=found[1], headers={"content-security-policy": PROXIED_CSP})
