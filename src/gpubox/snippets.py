"""Copy-paste code that calls a deployment from a script of your own: the deployment page's script panel, and later
the CLI and the agent skill. Pure text; nothing here calls AWS.

It is target-agnostic. `invocation(cfg)` turns what is deployed (never gpubox.toml) into a small document: the kind
of endpoint, its region and the identifiers a call needs, never credentials or ARNs. One generator per kind writes the
code. M1a has "sagemaker": an inference component behind its endpoint, called with sagemaker-runtime InvokeEndpoint
from boto3, the AWS CLI and the SageMaker Python SDK.

Given the deployed contract (Task 11, study 3), the route the request names also gets the shapes through gpubox ui's
/r/ proxy, at the base it serves /r/ on (R30): the OpenAI SDK's call where the route is an OpenAI one (or TEI
embeddings, which /r/ translates: R34), HTTP with httpx (a form upload for a multipart route, a stream for "stream":
true), and boto3's InvokeEndpointWithResponseStream for a route that streams.

Bedrock: a Bedrock deployment's kind is "bedrock", {"kind", "deployment", "region", "profile_name"}: the
inference profile's name, since its ARN holds the account ID, so the code finds the ARN by that name. Its generator
writes bedrock-runtime `converse` from boto3 and the AWS CLI, and `converse_stream` from boto3 (the body as
invoke.bedrock.converse_request maps it);
the /r/ shapes come from the contract as for any chat deployment.
"""

from __future__ import annotations

import json
import math
import shlex
from dataclasses import dataclass
from typing import TYPE_CHECKING

from gpubox.errors import GpuboxError
from gpubox.invoke import STREAM_S, is_json
from gpubox.targets.deployed import DeployedRecord
from gpubox.targets.sagemaker.session_policy import role_suffix

if TYPE_CHECKING:
    from collections.abc import Callable

    from gpubox.config import AppConfig
    from gpubox.serve_runtime.contract import Contract, RouteSpec

PROFILE = "gpubox"  # the AWS profile `gpubox bootstrap print` suggests: it assumes the gpubox role
INLINE_MAX = 16_384  # bytes: a larger body goes in a file next to the script
LABELS = {
    "python": "Python (boto3)",
    "cli": "AWS CLI",
    "sdk": "SageMaker Python SDK",
    "openai": "OpenAI SDK (through gpubox ui)",
    "http": "HTTP (through gpubox ui)",
    "stream": "Python (boto3, streaming)",
    "gpubox": "gpubox invoke",
    "kubectl": "kubectl port-forward",
}
WIDTH = 100
MAX_DEPTH = 100  # JSON nested deeper is sent as text: Python source holds at most 200 nested brackets
# route: (the SDK call, a streamed chunk's text in the SDK, the same in a raw SSE chunk); "" where it doesn't stream
OPENAI_CALLS = {
    "/v1/chat/completions": (
        "client.chat.completions.create(**request)",
        "chunk.choices[0].delta.content",
        'chunk["choices"][0]["delta"].get("content")',
    ),
    "/v1/completions": (
        "client.completions.create(**request)",
        "chunk.choices[0].text",
        'chunk["choices"][0].get("text")',
    ),
    "/v1/embeddings": ("client.embeddings.create(**request)", "", ""),
    "/v1/audio/speech": ("client.audio.speech.create(**request)", "", ""),
}
# The keyword arguments each OpenAI SDK call names (openai 3.x; test_snippets_routes checks them against the installed
# SDK): its create() takes no **kwargs, so any other key of the body (an engine's own: vLLM's top_k,
# chat_template_kwargs...) goes in extra_body, which the SDK merges into the same JSON body (fix round 1, M5).
_DECODING = {"frequency_penalty", "logit_bias", "logprobs", "max_tokens", "n", "presence_penalty", "seed", "stop"}
_STREAMING = {"stream", "stream_options", "temperature", "top_p", "user"}
SDK_PARAMS = {
    "/v1/chat/completions": frozenset(
        {"model", "messages", "max_completion_tokens", "parallel_tool_calls", "reasoning_effort", "response_format"}
        | {"tool_choice", "tools", "top_logprobs"}
        | _DECODING
        | _STREAMING
    ),
    "/v1/completions": frozenset({"model", "prompt", "best_of", "echo", "suffix"} | _DECODING | _STREAMING),
    "/v1/embeddings": frozenset({"model", "input", "dimensions", "encoding_format", "user"}),
    "/v1/audio/speech": frozenset({"model", "input", "voice", "instructions", "response_format", "speed"}),
}
# TEI's native shape: (the OpenAI route gpubox ui translates to it (D1, R34), its body's field, OpenAI's field)
TEI_OPENAI = {"tei.embed": ("/v1/embeddings", "inputs", "input")}
KEY_LINE = 'key = (Path.home() / ".gpubox" / "proxy-key").read_text().strip()  # gpubox ui made it (mode 0600)'
PROXY_NOTE = (
    "# Through gpubox ui's local proxy: start `gpubox ui` first. On a wake = 'traffic' deployment a call at 0 copies"
    " wakes one billed instance and its copies; otherwise it wakes nothing."
)


@dataclass(frozen=True)
class SnippetRequest:
    """One call to write code for: the deployment's `doc` (an `invocation`), the body and its headers, and the AWS
    profile the code assumes the gpubox role through. `attrs` and `accept` None send none."""

    doc: dict
    body: str
    content_type: str
    attrs: str | None
    profile: str
    accept: str | None = None


def invocation(cfg: AppConfig) -> dict:
    """What a call to the deployment needs, from its deployed config (`targets.config_for("invoke", id)`)."""
    if cfg.target == "sagemaker":
        from gpubox.targets.sagemaker.render import ResourceNames

        models = DeployedRecord(cfg.deployment).facts().get("models") or []  # part D: the main model is slot 0
        n = ResourceNames.of(cfg.deployment, 0 if models else None)
        return {
            "kind": "sagemaker",
            "deployment": cfg.deployment,
            "region": cfg.region,
            "endpoint_name": n.endpoint,
            "inference_component_name": n.ic,
            **(
                {"models": [{"name": m["name"], "inference_component_name": m["ic"]} for m in models]} if models else {}
            ),
        }
    if cfg.target == "bedrock":
        from gpubox.invoke.bedrock import profile_name

        return {
            "kind": "bedrock",
            "deployment": cfg.deployment,
            "region": cfg.region,
            "profile_name": profile_name(cfg.deployment),
        }
    if cfg.target == "eks" and cfg.eks is not None:
        from gpubox.targets.eks.kube import shown_context
        from gpubox.targets.eks.render import serve_service

        return {
            "kind": "eks",
            "deployment": cfg.deployment,
            "context": shown_context(cfg.eks.context),  # spec 6: no ARN or account ID reaches the browser
            "namespace": cfg.eks.namespace,
            "service": serve_service(cfg.deployment),
        }
    raise _no_snippets(cfg.target)


def snippets(
    doc: dict,
    body: str,
    content_type: str = "application/json",
    *,
    custom_attributes: str | None = None,
    profile: str | None = None,
    accept: str | None = None,
    contract: Contract | None = None,
    base: str | None = None,
) -> dict[str, str]:
    """Code that sends `body` to the deployment `doc` describes (an `invocation`), by language: {"python", "cli",
    "sdk"} for SageMaker. `custom_attributes` or `accept` None or "" sends none. With the deployed `contract`, the
    route's own shapes too (route_snippets): "openai" and "http" through gpubox ui at `base` (none without one),
    "stream" where the route streams."""
    generator = GENERATORS.get(doc.get("kind", ""))
    if generator is None:
        raise _no_snippets(doc.get("kind", "this"))
    try:
        body.encode("utf-8")
    except UnicodeEncodeError as e:  # a lone surrogate: no script can hold it as text
        raise GpuboxError("invoke", "bad-request", "the body isn't valid Unicode text", "fix the body") from e
    # the profile `bootstrap print` suggests for the deployment's region (its operator role ends -<region> outside us-east-1)
    profile = profile or PROFILE + role_suffix(doc.get("region", "us-east-1"))
    req = SnippetRequest(doc, body, content_type, custom_attributes or None, profile, accept or None)
    out = generator(req)
    if contract is not None:
        out.update(route_snippets(req, contract, base))
    return out


def _no_snippets(kind: str) -> GpuboxError:
    return GpuboxError(
        "preflight",
        "no-snippets",
        f"gpubox can't write code for a {kind} deployment yet",
        "call it with gpubox invoke",
    )


def _q(value: str) -> str:
    """A double-quoted Python literal (json.dumps is one for the ASCII values passed here)."""
    return json.dumps(value)


def _finite(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(text)
    return value


def _reject(text: str):
    raise ValueError(text)


def _unique(pairs: list[tuple[str, object]]) -> dict:
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):  # a dict keeps only the last value of a repeated key
        raise ValueError("duplicate key")
    return dict(pairs)


def _parsed(body: str) -> tuple[bool, object]:
    """The JSON value when a Python literal holds it exactly (no repeated keys, NaN, Infinity or overflowing
    numbers), else (False, None) and the text goes as it is."""
    try:
        return True, json.loads(body, parse_float=_finite, parse_constant=_reject, object_pairs_hook=_unique)
    except (ValueError, RecursionError):
        return False, None


def _pystr(text: str) -> str:
    """repr, double-quoted when the text has no quote of its own (repr escapes everything else)."""
    r = repr(text)
    return '"' + r[1:-1] + '"' if r[0] == "'" and '"' not in text else r


def _flat(value: object, depth: int = 0) -> str:
    if depth > MAX_DEPTH:  # Python's parser refuses deeply nested brackets (200 levels)
        raise RecursionError(depth)
    if isinstance(value, str):
        return _pystr(value)
    if isinstance(value, dict):
        return "{" + ", ".join(f"{_pystr(key)}: {_flat(item, depth + 1)}" for key, item in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(_flat(item, depth + 1) for item in value) + "]"
    return repr(value)  # True, False, None, an int or a finite float


def _literal(value: object, indent: int = 0) -> str:
    """A Python literal for a JSON value: on one line when it fits, else one item per line."""
    flat = _flat(value)
    if indent + len(flat) <= WIDTH or not isinstance(value, (dict, list)) or not value:
        return flat
    pad = " " * (indent + 4)
    if isinstance(value, dict):
        items = [f"{pad}{_pystr(key)}: {_literal(item, indent + 4)}," for key, item in value.items()]
        return "{\n" + "\n".join(items) + "\n" + " " * indent + "}"
    items = [f"{pad}{_literal(item, indent + 4)}," for item in value]
    return "[\n" + "\n".join(items) + "\n" + " " * indent + "]"


def _body_file(content_type: str) -> str:
    return "request.json" if is_json(content_type) else "request.bin"


def _python_body(body: str, content_type: str) -> tuple[list[str], str, bool]:
    """Lines that set the body up, the expression that sends it, and whether the script needs `import json`. A JSON
    payload goes out with ensure_ascii=False, so non-ASCII text stays as readable (and as compact) as it was typed."""
    if len(body.encode()) > INLINE_MAX:
        name = _body_file(content_type)
        return [f'body = open({_q(name)}, "rb").read()  # save the request body as {name}'], "body", False
    ok, value = _parsed(body) if is_json(content_type) else (False, None)
    if ok:
        try:
            line = f"payload = {_literal(value)}"
            try:
                json.dumps(value, ensure_ascii=False).encode()
            except (
                UnicodeEncodeError
            ):  # a lone surrogate (\ud800) can't be UTF-8: keep it as the escape it was typed as
                return [line], "json.dumps(payload)", True
            return [line], "json.dumps(payload, ensure_ascii=False)", True
        except RecursionError:  # nested deeper than Python source holds: send the text as it is
            pass
    return [f"body = {_pystr(body)}"], "body", False


# What a call at 0 copies does: S5 passed (render.WAKE_START_HOLDS_AT_ZERO), or, had it failed, target tracking alone
# can bring a copy back inside the warm window (the consent card's words, C14).
AT_ZERO_HOLDS = (
    "# role (gpubox bootstrap print shows one). At 0 copies a call gets 400 (no capacity) and wakes nothing, unless",
    "# this deployment opted into traffic wake; gpubox start warms it, after your approval.",
)
AT_ZERO_WAKES = (
    "# role (gpubox bootstrap print shows one). Inside its warm window a call at 0 copies can bring a copy back, and",
    "# bill; past the window, only traffic wake (if opted into) or an approved gpubox start warms it.",
)


def _header(doc: dict, profile: str) -> list[str]:
    """Who the code calls as, and what a call at 0 copies does: the words follow S5's committed evidence
    (render.WAKE_START_HOLDS_AT_ZERO, as the consent card's do, C14)."""
    from gpubox.targets.sagemaker import render

    first = f"# Calls {doc['deployment']} as the gpubox role, through the AWS profile {profile!r}: one that assumes the"
    other = [
        f"# Its model {m['name']}: InferenceComponentName {m['inference_component_name']}, or gpubox invoke "
        f"--model {m['name']}"
        for m in doc.get("models", [])
    ]
    return [first, *(AT_ZERO_HOLDS if render.WAKE_START_HOLDS_AT_ZERO else AT_ZERO_WAKES), *other]


def _sagemaker(req: SnippetRequest) -> dict[str, str]:
    from gpubox.invoke.request import check_headers

    doc, body, content_type, attrs, profile, accept = (
        req.doc,
        req.body,
        req.content_type,
        req.attrs,
        req.profile,
        req.accept,
    )
    check_headers(content_type, attrs, accept)
    region, endpoint, ic = doc["region"], doc["endpoint_name"], doc["inference_component_name"]
    setup, sent, needs_json = _python_body(body, content_type)
    imports = ["import json", ""] if needs_json else []
    attrs_kw = [f"    CustomAttributes={_q(attrs)},"] if attrs else []
    accept_kw = [f"    Accept={_q(accept)},"] if accept else []
    request = [
        f"EndpointName={_q(endpoint)},",
        f"InferenceComponentName={_q(ic)},",
        f"ContentType={_q(content_type)},",
        *(kw.strip() for kw in (*accept_kw, *attrs_kw)),
        f"Body={sent},",
    ]
    python = [
        *_header(doc, profile),
        *imports,
        "import boto3",
        "from botocore.exceptions import ClientError",
        "",
        *setup,
        "",
        f"session = boto3.Session(profile_name={_q(profile)}, region_name={_q(region)})",
        'runtime = session.client("sagemaker-runtime")',
        "try:",
        "    response = runtime.invoke_endpoint(",
        *(f"        {kw}" for kw in request),
        "    )",
        "except ClientError as e:  # the container's own error comes back as ModelError, with its status and body",
        '    if e.response["Error"]["Code"] == "ModelError":',
        '        print(e.response.get("OriginalStatusCode"), e.response.get("OriginalMessage"))',
        "    raise",
        'print(response["Body"].read().decode("utf-8", errors="replace"))',
    ]
    sdk = [
        *_header(doc, profile),
        "# The SageMaker Python SDK 3 (sagemaker-core). With SDK 2, the same request is:",
        f"#   Predictor(endpoint_name={_q(endpoint)}, component_name={_q(ic)},",
        "#             sagemaker_session=sagemaker.Session(boto_session=session)).predict(",
        f"#       {sent},",
        f'#       initial_args={{"ContentType": {_q(content_type)}'
        + (f', "Accept": {_q(accept)}' if accept else "")
        + "},",
        *([f"#       custom_attributes={_q(attrs)},"] if attrs else []),
        "#   )",
        *imports,
        "import boto3",
        "from sagemaker.core.resources import Endpoint",
        "",
        *setup,
        "",
        f"session = boto3.Session(profile_name={_q(profile)}, region_name={_q(region)})",
        f"endpoint = Endpoint.get(endpoint_name={_q(endpoint)}, session=session, region={_q(region)})",
        "response = endpoint.invoke(",
        f"    body={sent},",
        f"    content_type={_q(content_type)},",
        *([f"    accept={_q(accept)},"] if accept else []),
        f"    inference_component_name={_q(ic)},",
        *([f"    custom_attributes={_q(attrs)},"] if attrs else []),
        "    session=session,",
        f"    region={_q(region)},",
        ")",
        'print(response.body.read().decode("utf-8", errors="replace"))',
    ]
    inline = len(body.encode()) <= INLINE_MAX
    args = [
        ("--profile", profile),
        ("--region", region),
        ("--endpoint-name", endpoint),
        ("--inference-component-name", ic),
        ("--content-type", content_type),
        *([("--accept", accept)] if accept else []),
        *([("--custom-attributes", attrs)] if attrs else []),
        *([("--cli-binary-format", "raw-in-base64-out"), ("--body", body)] if inline else []),
        *([] if inline else [("--body", f"fileb://{_body_file(content_type)}")]),
    ]
    cli = [
        *_header(doc, profile),
        "# AWS CLI v2. The reply's body lands in response.out."
        + ("" if inline else f" Save the request body as {_body_file(content_type)} first."),
        "aws sagemaker-runtime invoke-endpoint \\",
        *[f"  {flag} {shlex.quote(value)} \\" for flag, value in args],
        "  response.out",
    ]
    return {"python": "\n".join(python) + "\n", "cli": "\n".join(cli) + "\n", "sdk": "\n".join(sdk) + "\n"}


def _bedrock(req: SnippetRequest) -> dict[str, str]:
    """boto3 converse and the AWS CLI's: the body as Converse takes it, the inference profile found by its name (its
    ARN holds the account ID, which a snippet never does)."""
    from gpubox.invoke.bedrock import converse_request

    doc, body, profile = req.doc, req.body, req.profile
    ok, value = _parsed(body)
    request = converse_request(value if ok else None)
    name, region = doc["profile_name"], doc["region"]
    inline = len(json.dumps(request).encode()) <= INLINE_MAX
    # Bedrock allows two profiles of one name, so the ARN is used only when exactly one matches
    query = f"inferenceProfileSummaries[?inferenceProfileName=='{name}'].inferenceProfileArn"
    python = [
        f"# Calls {doc['deployment']} through the AWS profile {profile!r}, as the gpubox role.",
        "import boto3",
        *([] if inline else ["import json"]),
        "",
        f"request = {_literal(request)}"
        if inline
        else 'request = json.load(open("request.json"))  # save the Converse request as request.json',
        f"session = boto3.Session(profile_name={_q(profile)}, region_name={_q(region)})",
        'pages = session.client("bedrock").get_paginator("list_inference_profiles")',
        'found = [p["inferenceProfileArn"] for page in pages.paginate(typeEquals="APPLICATION")',
        f'         for p in page["inferenceProfileSummaries"] if p["inferenceProfileName"] == {_q(name)}]',
        "if len(found) != 1:",
        f'    raise SystemExit(f"expected one profile named {name}, found {{len(found)}}")',
        "arn = found[0]",
    ]
    stream = [  # ConverseStream: the reply's text as it comes
        *python,
        'events = session.client("bedrock-runtime").converse_stream(modelId=arn, **request)["stream"]',
        "for event in events:",
        '    if "contentBlockDelta" in event:',
        '        print(event["contentBlockDelta"]["delta"].get("text", ""), end="", flush=True)',
        "print()",
    ]
    python += [
        'reply = session.client("bedrock-runtime").converse(modelId=arn, **request)',
        'print(reply["output"]["message"]["content"][-1]["text"])',
    ]
    cli = [
        f"# Calls {doc['deployment']} through the AWS profile {profile!r}. AWS CLI v2."
        + ("" if inline else " Save the Converse request as request.json first."),
        (
            "arn=$(aws bedrock list-inference-profiles --type-equals APPLICATION"
            f" --profile {shlex.quote(profile)} --region {shlex.quote(region)}"
            f" --query {shlex.quote(query)} --output text)"
        ),
        "set -- $arn",
        f'[ $# -eq 1 ] || {{ echo "expected one profile named {name}, found $#" >&2; exit 1; }}',
        'aws bedrock-runtime converse --model-id "$arn" \\',
        f"  --profile {shlex.quote(profile)} --region {shlex.quote(region)} \\",
        "  --cli-input-json " + shlex.quote(json.dumps(request) if inline else "file://request.json"),
    ]
    return {"python": "\n".join(python) + "\n", "cli": "\n".join(cli) + "\n", "stream": "\n".join(stream) + "\n"}


def _eks(req: SnippetRequest) -> dict[str, str]:
    """gpubox invoke, and the person's own kubectl port-forward of the Serve port on 127.0.0.1 with curl through it
    (M4b Task 6): no AWS profile, the person's kube credentials. Every value the app's files can set is shell-quoted;
    a context that is an ARN shows as <arn> (kube.shown_context), for the person to put their own back."""
    from gpubox.serve_runtime.routes import RouteError, normalize, route_of

    doc, body, content_type, accept = req.doc, req.body, req.content_type, req.accept
    try:
        route, dep = normalize(route_of(req.attrs) or "/"), doc["deployment"]
    except RouteError as e:
        raise GpuboxError("invoke", "bad-request", e.detail, "fix route= in the custom attributes") from e
    inline = len(body.encode()) <= INLINE_MAX
    data = f"--data {shlex.quote(body)}" if inline else "--file request.json"
    save = "" if inline else " Save the body as request.json first."
    cli = [
        f"# Calls {dep} through a port-forward gpubox opens on 127.0.0.1 for the call.{save}",
        f"gpubox invoke -d {shlex.quote(dep)} {data}" + (f" --route {shlex.quote(route)}" if route != "/" else ""),
    ]
    forward = (
        f"kubectl --context {shlex.quote(doc['context'])} -n {shlex.quote(doc['namespace'])} port-forward "
        f"--address 127.0.0.1 svc/{doc['service']} :8000"
    )
    headers = f"-H {shlex.quote('Content-Type: ' + content_type)}" + (
        f" -H {shlex.quote('Accept: ' + accept)}" if accept else ""
    )
    kubectl = [
        f"# Calls {dep} through your own port-forward of its Serve port, on 127.0.0.1 only.{save}",
        f"{forward} > forward.log &",
        "pid=$!; trap 'kill $pid' EXIT",
        (
            "until port=$(sed -n 's/^Forwarding from 127.0.0.1:\\([0-9]*\\) .*/\\1/p' forward.log | head -n 1); "
            '[ -n "$port" ]; do sleep 1; done'
        ),
        (
            f"curl -sS {headers} --data-binary {shlex.quote(body) if inline else '@request.json'} "
            f'"http://127.0.0.1:$port"{shlex.quote(route)}'
        ),
    ]
    return {"gpubox": "\n".join(cli) + "\n", "kubectl": "\n".join(kubectl) + "\n"}


# ---- the route's own shapes (Task 11) ---------------------------------------------------------------------------


def _proxy(doc: dict, base: str) -> str:
    return f"{base}/r/{doc['deployment']}"


def _model(doc: dict, contract: Contract) -> str:
    return contract.models[0] if contract.models else doc["deployment"]


def _streams(spec: RouteSpec, contract: Contract, parsed: object) -> bool:
    """A request the route answers as a stream: "stream": true where the engine streams it (vLLM's)."""
    return spec.stream and contract.engine == "vllm" and isinstance(parsed, dict) and parsed.get("stream") is True


def _texts(value: object) -> bool:
    """A string, or a non-empty list of strings: text to embed."""
    if isinstance(value, list):
        return bool(value) and all(isinstance(t, str) for t in value)
    return isinstance(value, str)


def _openai(doc: dict, body: str, spec: RouteSpec, contract: Contract, base: str) -> str | None:
    """The OpenAI SDK's call through gpubox ui (shape O), for a route the SDK has a call for. A TEI embeddings route
    gets OpenAI's embeddings call, which gpubox ui translates (D1, R34): the editor's inputs as OpenAI's input."""
    ok, parsed = _parsed(body)
    if not ok or not isinstance(parsed, dict):
        return None
    path, fields = spec.path, parsed
    alias = TEI_OPENAI.get(spec.shape) if contract.engine in {"tei", "ray"} else None
    if alias is not None and contract.route(alias[0]) is not None and _texts(parsed.get(alias[1])):
        path, fields = alias[0], {alias[2]: parsed[alias[1]]}
    elif spec.family != "openai":
        return None
    call = OPENAI_CALLS.get(path)
    if call is None:
        return None
    sent = {"model": _model(doc, contract), **fields}
    named = SDK_PARAMS[path]
    request = {k: v for k, v in sent.items() if k in named}
    extra = {k: v for k, v in sent.items() if k not in named}
    note = []
    if extra:
        request["extra_body"] = extra
        note = ["# extra_body: the keys the OpenAI SDK doesn't name (the engine's own), sent in the same JSON body"]
    lines = [
        PROXY_NOTE,
        "from pathlib import Path",
        "",
        "from openai import OpenAI",
        "",
        KEY_LINE,
        f"client = OpenAI(base_url={_q(_proxy(doc, base) + '/v1')}, api_key=key)",
        *note,
        f"request = {_literal(request)}",
    ]
    if path == "/v1/audio/speech":
        # docs M2: the route's own reply type (WAV, audio/wav) when the body names none, never OpenAI's mp3 default
        own = spec.accept.split("/", 1)[-1] if spec.accept.startswith("audio/") else "wav"
        fmt = str(fields.get("response_format", own))
        lines += [f"response = {call[0]}", f"response.write_to_file({_q('speech.' + fmt)})"]
    elif request.get("stream") is True and call[1]:
        lines += [
            f"for chunk in {call[0]}:",
            f'    print(({call[1]} or "") if chunk.choices else "", end="", flush=True)',
            "print()",
        ]
    else:
        lines += [f"response = {call[0]}", "print(response.model_dump_json(indent=2))"]
    return "\n".join(lines) + "\n"


def _http(doc: dict, body: str, content_type: str, spec: RouteSpec, contract: Contract, base: str) -> str:
    """HTTP with httpx through gpubox ui (shape H): the body as the editor holds it, a form upload for a multipart
    route (shape M), and the events line by line for a stream."""

    def head(imports: list[str]) -> list[str]:
        return [PROXY_NOTE, *imports, "from pathlib import Path", "", "import httpx", "", KEY_LINE]

    url = f"url = {_q(_proxy(doc, base) + spec.path)}"
    if content_type.startswith("multipart/form-data"):
        form = f'files={{"file": open("audio.wav", "rb")}}, data={{"model": {_q(_model(doc, contract))}}}'
        send = [
            url,
            f'response = httpx.post(url, headers={{"Authorization": f"Bearer {{key}}"}}, {form}, timeout=70)',
            "print(response.status_code, response.text)",
        ]
        return "\n".join([*head([]), *send]) + "\n"
    setup, sent, needs_json = _python_body(body, content_type)
    headers = f'headers = {{"Authorization": f"Bearer {{key}}", "Content-Type": {_q(content_type)}}}'
    if _streams(spec, contract, _parsed(body)[1] if is_json(content_type) else None):
        timeout = f"httpx.Timeout(70, read={STREAM_S})"
        send = [
            f'with httpx.stream("POST", url, headers=headers, content={sent}, timeout={timeout}) as response:',
            "    for line in response.iter_lines():  # server-sent events: data: {...}, each then a blank line",
            "        print(line)",
        ]
    else:
        send = [
            f"response = httpx.post(url, headers=headers, content={sent}, timeout=70)",
            "print(response.status_code, response.text)",
        ]
    return "\n".join([*head(["import json"] if needs_json else []), *setup, url, headers, *send]) + "\n"


def _stream(req: SnippetRequest, attrs: str, field: str) -> str:
    """boto3's InvokeEndpointWithResponseStream (shape S): its parts joined on the blank line, as invoke.sse does."""
    doc, content_type = req.doc, req.content_type
    setup, sent, _ = _python_body(req.body, content_type)
    lines = [
        *_header(doc, req.profile),
        "import json",
        "",
        "import boto3",
        "",
        *setup,
        "",
        f"session = boto3.Session(profile_name={_q(req.profile)}, region_name={_q(doc['region'])})",
        'runtime = session.client("sagemaker-runtime")',
        "response = runtime.invoke_endpoint_with_response_stream(",
        f"    EndpointName={_q(doc['endpoint_name'])},",
        f"    InferenceComponentName={_q(doc['inference_component_name'])},",
        f"    ContentType={_q(content_type)},",
        f"    CustomAttributes={_q(attrs)},",
        f"    Body={sent},",
        ")",
        'buffer = b""',
        'for event in response["Body"]:  # parts split events anywhere: join them on the blank line',
        '    buffer += event.get("PayloadPart", {}).get("Bytes", b"")',
        '    while b"\\n\\n" in buffer:',
        '        event_bytes, buffer = buffer.split(b"\\n\\n", 1)',
        '        if event_bytes.startswith(b"data: ") and event_bytes != b"data: [DONE]":',
        "            chunk = json.loads(event_bytes[6:])",
        '            if chunk.get("error"):  # the stream broke after it started',
        '                raise RuntimeError(chunk["error"])',
        '            if chunk.get("choices"):',
        f'                print({field} or "", end="", flush=True)',
        "print()",
    ]
    return "\n".join(lines) + "\n"


def route_snippets(req: SnippetRequest, contract: Contract, base: str | None) -> dict[str, str]:
    """The route's own shapes: "openai" and "http" through gpubox ui at `base` (none without one: a launch that serves
    /r/ on no loopback, R31), and "stream" where the route streams on its engine. The route is the one the custom
    attributes name, else the contract's primary."""
    from gpubox.serve_runtime.routes import RouteError, normalize, route_of, with_route

    doc, body, content_type, attrs = req.doc, req.body, req.content_type, req.attrs
    try:
        spec = contract.route(normalize(route_of(attrs) or contract.primary.path)) or contract.primary
    except RouteError:
        spec = contract.primary
    out = {}
    if base:
        made = _openai(doc, body, spec, contract, base)
        if made:
            out["openai"] = made
        out["http"] = _http(doc, body, content_type, spec, contract, base)
    call = OPENAI_CALLS.get(spec.path)
    if spec.stream and contract.engine == "vllm" and call and call[2]:
        try:  # the route the other shapes call (M6), the custom attributes' others kept
            routed = with_route(spec.path, attrs)
        except RouteError:  # those others won't fit beside it: the route alone
            routed = f"route={spec.path}"
        out["stream"] = _stream(req, routed, call[2])
    return out


GENERATORS: dict[str, Callable[[SnippetRequest], dict[str, str]]] = {
    "sagemaker": _sagemaker,
    "bedrock": _bedrock,
    "eks": _eks,
}
