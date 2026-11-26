"""The playground's calls (interfaces 6.3): POST /api/d/<id>/invoke, the page's own call of a deployment through the
operator-role session (or an EKS deployment's kept forward, or Bedrock's Converse), and POST /api/d/<id>/snippets, the
script panel's code."""

from __future__ import annotations

import contextlib
import json
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from gpubox.config import TargetName
from gpubox.errors import GpuboxError
from gpubox.escape import shown
from gpubox.invoke import MAX_BODY, is_json
from gpubox.invoke.deployed import InvokeTarget
from gpubox.targets.deployed import DeployedRecord
from gpubox.ui import proxy
from gpubox.ui.access_log import log_call, new_request_id
from gpubox.ui.answers import ProxyError, passthrough
from gpubox.ui.web import (
    PROXIED_CSP,
    SMALL_BODY,
    browser_error,
    internal,
    invoke_error,
    json_or_none,
    read_capped,
)

if TYPE_CHECKING:
    from gpubox.invoke.defaults import Defaults
    from gpubox.invoke.reply import Reply
    from gpubox.ui.context import UiContext

ATTRS_HEADER = "x-gpubox-custom-attributes"  # the page's CustomAttributes; absent: the app's [invoke] defaults
ACCEPT_HEADER = "x-gpubox-accept"  # the page's Accept for InvokeEndpoint; absent: the app's [invoke] defaults


def page_reply(reply: Reply) -> Response:
    """The page's buffered reply: the bytes and type as they came, under the reply CSP, and the reply's
    CustomAttributes (a Ray app's gpubox-cut=max_time: final re-review RT4-A), escaped, in ATTRS_HEADER for the
    page's status line."""
    headers = {"content-type": reply.content_type, "content-security-policy": PROXIED_CSP}
    if reply.custom_attributes:
        headers[ATTRS_HEADER] = shown(reply.custom_attributes)
    return Response(reply.body, headers=headers)


def invoke_target(dep: str) -> tuple[InvokeTarget, Defaults]:
    """What the proxy, the page and its snippets act on, refused locally before any AWS call when a call can't
    succeed: an unknown ID, a deployment that was never deployed or was taken down (not-deployed), or one with no
    account to pin the call to (unpinned; none on EKS). With the app's invoke defaults, read from its app dir; the
    wake is not read here: a call reads it last (Wake.of)."""
    t = InvokeTarget.resolve(dep).pinned(
        f"the index has no account for {dep}, so a call can't be pinned to it",
        "run gpubox deploy again (it records the account), then call it",
    )
    t = t.at(None)  # audit 2026-11-17: the page sends no model, so a [models] call goes to the main model's slot (0)
    return t, t.defaults()


@dataclass(frozen=True)
class PlaygroundInvoke:
    """The playground page's invoke and snippets routes: the app's sessions, forwards and Limits (`ctx`), and its
    launch's /r/ base for the snippets."""

    ctx: UiContext

    def routes(self) -> list[Route]:
        return [
            Route("/api/d/{deployment}/invoke", self.invoke_route, methods=["POST"]),
            Route("/api/d/{deployment}/snippets", self.snippets_route, methods=["POST"]),
        ]

    async def invoke_route(self, request: Request) -> Response:
        """POST /api/d/<id>/invoke (interfaces 6.3), in gpubox invoke's order, all before any AWS call: what is
        deployed, the 6,291,456-byte cap, the headers, a JSON body's syntax (never the app's input_schema, which the
        project writes: the app checks its own input; merge re-review N1, N2). Then the operator-role session, the
        zero-copy check (409, or under wake = "traffic" one billed instance's copies asked for: waking) and SigV4 InvokeEndpoint with the body's Content-Type, and the page's
        CustomAttributes and Accept (else the app's [invoke] defaults), and the reply's raw bytes with their
        Content-Type. A route= outside the deployed
        contract is refused before any AWS call too (Review Focus 5). A `"stream": true` body on a route that streams
        on its engine (vLLM's) goes out as a stream, its events passed on as they come (the page reads them live), in
        a stream slot of the server's one Limits: /r/'s streams count in it too, and a full one is 429 proxy-busy
        with Retry-After, before any AWS call."""
        from gpubox.invoke import bedrock
        from gpubox.invoke.eks import EksCaller
        from gpubox.invoke.request import InvokeRequest, check_body, check_headers
        from gpubox.invoke.sagemaker import SageMakerCaller
        from gpubox.invoke.stream import Stream
        from gpubox.targets.sagemaker.wake import Wake

        sessions, limits, forwards = self.ctx.sessions, self.ctx.limits, self.ctx.forwards
        dep, connected, doc = request.path_params["deployment"], False, None
        try:
            t, defaults = await run_in_threadpool(invoke_target, dep)  # off the event loop: the app dir's files (I1)
            body = await read_capped(request, MAX_BODY)
            content_type = request.headers.get("content-type") or defaults.content_type
            attrs = request.headers.get(ATTRS_HEADER)
            if attrs is None:
                attrs = defaults.custom_attributes or ""
            accept = request.headers.get(ACCEPT_HEADER)
            if accept is None:
                accept = defaults.accept or ""
            check_headers(content_type, attrs, accept)
            if is_json(content_type):  # the cap and well-formed JSON only: the app checks its input (re-review N1)
                doc = await run_in_threadpool(check_body, body)  # off the event loop, as /r/ (PU-4)
            # What is deployed decides, never the edited [invoke]: one read of the contract (off the event loop: I1)
            # checks route= and says where the call goes (Task 17 review N2), and its engine what a timeout says.
            contract = await run_in_threadpool(DeployedRecord(dep).contract)
            spec = DeployedRecord(dep).route(attrs, contract)
            engine = contract.engine
            if t.cfg.target == TargetName.EKS:  # through gpubox ui's kept forward, the app's answer read whole
                req = InvokeRequest(body, content_type=content_type, accept=accept or None, route=spec.path)
                return page_reply(await run_in_threadpool(EksCaller(forwards.pool(), dep).call, req))
            if engine == bedrock.ENGINE:  # Converse on the profile (B5); a bad body is 400 before any AWS call (P1)
                bedrock.BedrockCaller.check(doc)
                rt = await run_in_threadpool(sessions.bedrock, dep, t.cfg.region or "", t.account)
                connected = True
                out = await run_in_threadpool(
                    bedrock.BedrockCaller(rt, dep, contract.models[0]).converse, doc, new_request_id()
                )
                return Response(json.dumps(out).encode(), media_type="application/json")
            if SageMakerCaller.streams(contract, spec, doc):
                rid, t0 = new_request_id(), time.monotonic()
                with contextlib.ExitStack() as slot:
                    slot.enter_context(limits.enter(dep, "stream"))  # held until the stream ends (proxy.streamed)
                    clients = await run_in_threadpool(sessions.clients, dep, t.cfg.region or "", t.account)
                    connected = True
                    wake = await run_in_threadpool(Wake.of, dep, t.slot)  # last, after the body and the slot (N6)
                    caller = SageMakerCaller(clients, proxy.call_endpoint(dep, engine, wake, slot=t.slot))
                    req = InvokeRequest(
                        body,
                        content_type=content_type,
                        custom_attributes=attrs,
                        accept=accept or None,
                        inference_id=rid,
                    )
                    opened = await run_in_threadpool(caller.stream, req, spec.family)
                    if isinstance(opened, Stream):  # AWS-only: a stream needs a real endpoint (T2)
                        # PU-7: its access-log line, so gpubox logs --request-id finds the ID it carries
                        path, size = spec.path, len(body)

                        def ended(sent: int, error: str | None) -> None:
                            log_call(dep, path, rid, t0, size, 200, sent, error)

                        return proxy.streamed(opened, rid, slot.pop_all(), on_end=ended)  # releases the slot at its end
                # refused before its first event: the container's own answer, logged too (N2: its x-request-id went
                # to SageMaker as InferenceId, so gpubox logs --request-id finds it)
                log_call(dep, spec.path, rid, t0, len(body), opened.status, len(opened.body))
                return passthrough(opened, rid)
            # PU-1: the deployment's clients, built once under Sessions' lock, with the cached copy count
            clients = await run_in_threadpool(sessions.clients, dep, t.cfg.region or "", t.account)
            connected = True
            wake = await run_in_threadpool(Wake.of, dep, t.slot)  # last, after the body and the clients (N6)
            caller = SageMakerCaller(clients, proxy.call_endpoint(dep, engine, wake, slot=t.slot))
            req = InvokeRequest(body, content_type=content_type, custom_attributes=attrs, accept=accept or None)
            reply = await run_in_threadpool(caller.call, req)
        except ProxyError as e:  # the stream slots are full: the page's error, with the cap's own status
            busy = browser_error(GpuboxError("invoke", e.code, e.message, ""))
            return JSONResponse({"error": busy}, status_code=e.status, headers=e.headers)
        except GpuboxError as e:
            if connected and e.cls == "preflight":  # the session itself failed (expired, revoked): a fresh one next
                sessions.drop(dep)
            return invoke_error(e)
        except ClientDisconnect:  # the client went away mid-upload: nobody to answer, and not a bug
            return Response(status_code=400)
        except Exception as e:
            return internal(e)
        return page_reply(reply)

    async def snippets_route(self, request: Request) -> Response:
        """POST /api/d/<id>/snippets {body, content_type?, custom_attributes?, accept?}: the script panel's code, from
        the deployed state (gpubox.snippets): the deployed contract's route shapes too, through /r/ at this launch's
        loopback (R30). It names the user's own endpoint and IC, never credentials or ARNs."""
        from gpubox.snippets import LABELS, invocation, snippets

        dep, launch = request.path_params["deployment"], self.ctx.launch
        try:
            t, defaults = await run_in_threadpool(invoke_target, dep)  # off the event loop (I1)
            contract = await run_in_threadpool(DeployedRecord(dep).contract)  # what is deployed, never gpubox.toml
            req = await run_in_threadpool(json_or_none, await read_capped(request, 2 * MAX_BODY + SMALL_BODY))
            if (
                not isinstance(req, dict)
                or not isinstance(req.get("body"), str)
                or not isinstance(req.get("content_type") or "", str)
                or not isinstance(req.get("custom_attributes") or "", str)
                or not isinstance(req.get("accept") or "", str)
            ):
                raise GpuboxError(
                    "invoke",
                    "bad-request",
                    'the body must be {"body": "...", "content_type"?: "...", "custom_attributes"?: "..." | null, '
                    '"accept"?: "..." | null}',
                    "",
                )
            attrs, accept = req.get("custom_attributes"), req.get("accept")
            if attrs is None:  # what the proxy sends without the page's header
                attrs = defaults.custom_attributes
            if accept is None:
                accept = defaults.accept
            code = await run_in_threadpool(  # PU-4: rendering a 6 MiB body's snippets takes the loop ~0.25 s
                snippets,
                invocation(t.cfg),
                req["body"],
                req.get("content_type") or defaults.content_type,
                custom_attributes=attrs,
                accept=accept,
                contract=contract,
                base=launch.proxy_base(),
            )
        except GpuboxError as e:
            return invoke_error(e)
        except ClientDisconnect:  # the client went away mid-upload: nobody to answer, and not a bug
            return Response(status_code=400)
        except Exception as e:
            return internal(e)
        return JSONResponse(
            {"v": 1, "snippets": [{"id": k, "label": LABELS.get(k, k), "code": v} for k, v in code.items()]}
        )
