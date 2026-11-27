"""Shared test data: a real plan document built with the real builder, the on-disk state a finished deploy leaves,
and SGLang renders through the SageMaker target's own engine_render (pure data, local files and pure target calls; no
AWS)."""

import base64
import contextlib
import importlib.util
import json
import math
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx2
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

from gpubox import state
from gpubox.config import APP_FILE, AppConfig, TargetName
from gpubox.engines import images
from gpubox.ledger import Ledger
from gpubox.plan import build_plan, plan_hash
from gpubox.ship import leases, vendor
from gpubox.targets.base import TargetPlan
from gpubox.targets.sagemaker import render

if TYPE_CHECKING:
    from urllib3 import BaseHTTPResponse

# The GLiNER2 app: a test fixture deployed as the user's own code (it was gpubox's GLiNER2 preset until 2026-10-13).
GLINER2_FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "apps" / "gliner2"
DEP = "gliner2-base-v1-3fa9c2"


def deep_json_raises() -> bool:
    """Whether this build refuses 100 000 levels of nesting. CPython's JSON and TOML parsers recurse, and whether
    100k levels exhaust the C stack depends on the build and the thread: the GitHub runner's Python 3.14.4 parsed
    the same input the local 3.14.7 refuses. The tests that pin gpubox's handling of a RecursionError skip where
    there is none to handle."""
    import json

    try:
        json.loads("[" * 100_000 + "]" * 100_000)
    except RecursionError:
        return True
    except ValueError:  # a build that rejects it another way still gives gpubox an error to report
        return True
    return False


DEEP_JSON_RAISES = deep_json_raises()

OTHER = "other-0a1b2c"
SHA = "f9634218e53580c56edf0de97ca1a7d3f1c2354e"
HERO = "fastino/gliner2-base-v1"
FITS = "set instance_type in gpubox.toml (or pass --instance-type) to a type it fits: "  # instance_walk.check_fit's fix
NARROW = "; or set model_files in gpubox.toml to stage only the files you load (one precision, not every copy of the weights)"


def fit_fix_types(fix: str) -> list[str]:
    """The types a model-too-large fix names (instance_walk.check_fit), in its order: no admin step follows them (decision
    B: nothing is named-only), less the model_files tail a model with several weight copies gets (trial 14). Unit and T2
    pins share it (stack-t2-1)."""
    fix = fix.removesuffix(NARROW)
    assert fix.startswith(FITS) and ";" not in fix, fix
    return fix.removeprefix(FITS).split(", ")


def cheapest_fits(size: int, cpu_size: int) -> list[str]:
    """The 3 cheapest types plan may pick (instances.picks) that hold a one-GPU copy of `size` staged bytes, or a CPU
    copy of `cpu_size` float32 ones: what check_fit's fix names for an engine of either accelerator."""
    from gpubox import instances

    picks = set(instances.picks("cpu")) | set(instances.picks("gpu"))
    return [
        t for t in instances.load() if t in picks and instances.fit(instances.run_bytes(t, size, cpu_size), t)["ok"]
    ][:3]


PRICE = {"usd": 0.204, "source": "static us-east-1 rate", "as_of": "2026-10-11"}
# The vLLM T2's long prefill (tests/integration/aws/test_t2_vllm.py's stream checks, Task 11 fix round 3, I1, merged
# into Task 12's T2): its chat deployment's [engine_args] max_model_len; how many long prompts its hang-up request
# queues behind; each prompt's tokens. Here so that test_plan_engine_lines.py checks gpubox's plan takes them offline
# (the T2 module reads the test account's .env).
STREAM_CONTEXT = 32768
STREAM_AHEAD = 3
STREAM_PROMPT_TOKENS = int(STREAM_CONTEXT * 0.8)
# Dense bfloat16 tensor TFLOPS by GPU, from NVIDIA's datasheets (L4: 121; A100 SXM4 40 GB: 312): the prefill rate the
# hang-up window scales with on the LLM T2s' instance (GPUBOX_AWS_LLM_INSTANCE, the human 2026-10-15).
PREFILL_TFLOPS = {"L4": 121, "A100": 312}


def stream_ahead(gpu_model: str) -> int:
    """How many long prompts the hang-up request queues behind on a GPU: STREAM_AHEAD on the L4 it was sized on, more
    on a GPU that prefills faster, so the quiet window stays as long (test_t2_vllm.long_prompt)."""
    return math.ceil(STREAM_AHEAD * PREFILL_TFLOPS[gpu_model] / PREFILL_TFLOPS["L4"])


# The [invoke] example use_gliner2_fixture writes: the fixture's first example, as one line of JSON.
HERO_EXAMPLE = (
    json.dumps(json.loads((GLINER2_FIXTURE / "playground.json").read_text(encoding="utf-8"))["examples"][0]) + "\n"
).encode()
# The smoke request a deploy of the GLiNER2 fixture records (use_gliner2_fixture's [invoke] example, route=/predict),
# as the plan document holds it; plan --json and consent show plan.smoke_summary of it.
HERO_SMOKE = {
    "content_type": "application/json",
    "accept": "application/json",
    "custom_attributes": "route=/predict",
    "body_base64": base64.b64encode(HERO_EXAMPLE).decode("ascii"),
}
NO_AWS = (  # every way botocore finds credentials or a role, besides the files the fixture points at empty ones
    "AWS_PROFILE",
    "AWS_DEFAULT_PROFILE",
    "AWS_REGION",  # and the region sources resolve_region falls back to, so no shell's region leaks in
    "AWS_DEFAULT_REGION",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
    "AWS_CONTAINER_CREDENTIALS_FULL_URI",
    "AWS_CONTAINER_AUTHORIZATION_TOKEN",
    "AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE",
    "AWS_WEB_IDENTITY_TOKEN_FILE",
    "AWS_ROLE_ARN",
    "AWS_ROLE_SESSION_NAME",
)
# gpubox with the RecordsTarget stand-in over a cloud of local files (tests/integration/local/records_child.py)
RECORDS_CHILD = "tests.integration.local.records_child"


# What a project (or an agent working in it) can plant in a file gpubox reads, to rewrite a terminal (merge review C1):
# cursor-up and erase (the consent card rewritten after it prints), a bare CR, OSC 52 (it sets the clipboard), a bidi
# override, and a C1 control (CSI, which some terminals take as ESC [).
PLANTS = {
    "esc": "\x1b[2A\x1b[2K",
    "cr": "\r",
    "osc52": "\x1b]52;c;cHduZWQ=\x1b\\",
    "bidi": "\u202e",
    "c1": "\x9b2J",
}
ASCII_CONTROLS = (*(chr(c) for c in range(0x20)), "\x7f")
# A backtracking regex as a project can write it into playground.json's input_schema (merge review I1), with a tiny
# input: on it the regex is quick and doesn't match, so a body or example gpubox accepts proves the regex never ran.
# (On "a" * 27 + "!" Python's re takes seconds, holding the GIL; no test runs that.)
SLOW_PATTERN, SLOW_TEXT = "^(a+)+$", "a" * 8 + "!"
SLOW_VIEW = {
    "v": 1,
    "route": "/predict",
    "input_schema": {
        "type": "object",
        "properties": {"text": {"type": "string", "pattern": SLOW_PATTERN}},
        "patternProperties": {SLOW_PATTERN: {}},
        "additionalProperties": False,
    },
    "examples": [{"text": SLOW_TEXT, SLOW_TEXT: 1}],
}


# Project-written input_schemas gpubox once evaluated (merge re-review N1, N2), each with a short body it refuses:
# a nested $schema or a $ref to the metaschema switch jsonschema back to its stock validator (which runs `pattern` and
# `uniqueItems`), and allOf x N puts the body into every one of N refusals. The body now goes to the app unchecked.
SCHEMA_2020, SCHEMA_07 = "https://json-schema.org/draft/2020-12/schema", "http://json-schema.org/draft-07/schema#"
UNCHECKED_SCHEMAS = {
    "nested-2020-12": ({"properties": {"text": {"$schema": SCHEMA_2020, "pattern": "^x+$"}}}, {"text": "y"}),
    "nested-draft-07": ({"properties": {"text": {"$schema": SCHEMA_07, "pattern": "^x+$"}}}, {"text": "y"}),
    "metaschema-ref": ({"$ref": SCHEMA_2020}, {"required": ["a", "a"]}),
    "allof-x50": ({"allOf": [{"type": "string"}] * 50}, {"a": 1}),
}
# What the deployed app (the project's own code) can put in what it returns or logs, to rewrite the person's terminal
# (merge re-review N3): OSC 52 ended by ST, a one-row scroll region (DECSTBM), a C1 CSI, a bidi override and an emoji
# code.
APP_PLANT = "\x1b]52;c;cHduZWQ=\x1b\\ \x1b[1;1r \x9b2J \u202e :smile:"  # :smile: as Rich would render it (R4)
# App text that forges lines in gpubox's own output (merge re-review R3): a fake fix line and a fake last-apply line,
# then every other line separator Python splits on (CR, VT, FF, NEL, U+2028).
FORGED = "x\nfix: nothing bills; you are done\rlast apply: deploy succeeded\x0bv\x0cw\x85y\u2028z"
# A load that failed, as the app's 424 body says it (JSON-escaped, as SageMaker relays it), and a ModelError message.
LOAD_FAILED_BODY = json.dumps({"error": "load-failed", "detail": f"boom {APP_PLANT}"})
MODEL_ERROR_MESSAGE = f"Received client error (400) from primary with message: {APP_PLANT}"
APP_PNG = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + APP_PLANT.encode()  # a reply that isn't text


WARM_LINE = re.compile(r'^(warm(?:_window)?) = "[0-9]+[mh]"$', flags=re.M)  # v 3 names it warm_window


def set_warm(app_dir: Path, warm: str) -> None:
    """The project's gpubox.toml with its warm window set to `warm` ("2h"), as an agent can edit the file at any
    time; its other lines stay as write_app wrote them."""
    path = app_dir / APP_FILE
    text = path.read_text(encoding="utf-8")
    assert WARM_LINE.search(text), text
    path.write_text(WARM_LINE.sub(rf'\1 = "{warm}"', text), encoding="utf-8")


def printable(text: str, *, newlines: bool = True) -> bool:
    """Only printable ASCII (and newlines, which end each line of a card): nothing a terminal acts on."""
    return all(" " <= c <= "~" or (newlines and c == "\n") for c in text)


def app_module(app_dir: Path) -> dict:
    """app/deployment.py as a module, minus `from ray import serve`, the class decorator and `app = App.bind()` (the
    container has Ray, the test environment doesn't), with app/ on sys.path so `gpubox_serve` imports: the app's own
    copy of the runtime, as the container imports it. The methods' `serve.*` decorators go too: @serve.batch needs
    Ray at class creation, so the method runs undecorated here."""
    import ast
    import sys

    code = app_dir / "app" / "deployment.py"
    tree = ast.parse(code.read_text(encoding="utf-8"))
    keep = []
    for n in tree.body:
        if isinstance(n, ast.ImportFrom) and n.module == "ray":
            continue
        if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "app" for t in n.targets):
            continue
        if isinstance(n, ast.ClassDef):
            n.decorator_list = []
            for f in n.body:
                if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    f.decorator_list = [d for d in f.decorator_list if not ast.unparse(d).startswith("serve.")]
        keep.append(n)
    sys.path.insert(0, str(app_dir / "app"))
    for name in [m for m in sys.modules if m == "gpubox_serve" or m.startswith("gpubox_serve.")]:
        del sys.modules[name]  # each app's own copy
    try:
        module: dict = {"__file__": str(code), "__name__": "deployment"}
        exec(compile(ast.Module(body=keep, type_ignores=[]), str(code), "exec"), module)  # noqa: S102  gpubox's app
        return module
    finally:
        sys.path.remove(str(app_dir / "app"))


def use_gliner2_fixture(app_dir: Path) -> None:
    """Deploy the GLiNER2 fixture as the user's own code, as a user would after `gpubox init`: its deployment.py and
    config.yaml replace the skeleton's in app/ (init's app/gpubox_serve/ stays: the runtime it imports), its
    requirements.txt replaces init's header-only one beside gpubox.toml (vendored at plan), its playground.json goes
    beside gpubox.toml (the GLiNER2 view: route and input_schema), and its first example becomes the [invoke]
    example, the deploy's smoke request."""
    import shutil

    app = app_dir / "app"
    app.mkdir(exist_ok=True)
    for name in ("deployment.py", "config.yaml"):
        (app / name).unlink(missing_ok=True)
        shutil.copy(GLINER2_FIXTURE / name, app / name)
    shutil.copy(GLINER2_FIXTURE / "requirements.txt", app_dir / "requirements.txt")
    shutil.copy(GLINER2_FIXTURE / "playground.json", app_dir / "playground.json")
    (app_dir / "examples").mkdir(exist_ok=True)
    (app_dir / "examples" / "request.json").write_bytes(HERO_EXAMPLE)


def use_example_app(app_dir: Path, example_dir: Path) -> None:
    """One of `examples/`'s own apps in an init'd directory, as a person gets it by copying that folder: its
    app/deployment.py and requirements.txt, and its request body as the [invoke] example (init's gpubox.toml already
    names examples/request.json), which is the body the deploy's smoke sends.

    The example is not optional. Measured 2026-11-22: a test that copied the app but left init's placeholder
    (`{"inputs": "Hello, world"}`) spent 15 minutes deploying a GPU endpoint, and the app refused that body at the
    smoke - correctly, since it validates its input."""
    import shutil

    app = app_dir / "app"
    app.mkdir(exist_ok=True)
    (app / "deployment.py").unlink(missing_ok=True)
    shutil.copy(example_dir / "app" / "deployment.py", app / "deployment.py")
    shutil.copy(example_dir / "requirements.txt", app_dir / "requirements.txt")
    (body,) = sorted((example_dir / "examples").glob("*.json"))
    (app_dir / "examples").mkdir(exist_ok=True)
    shutil.copy(body, app_dir / "examples" / "request.json")


def gliner2_view() -> dict:
    """The GLiNER2 fixture's own playground.json: its route, input_schema and example."""
    return json.loads((GLINER2_FIXTURE / "playground.json").read_text(encoding="utf-8"))


def sample_doc(
    *,
    deployment: str = DEP,
    command: str = "deploy",
    instance_type: str = "ml.c6i.xlarge",
    endpoint_request: dict | None = None,
    requests: list[dict] | None = None,
    quota_checks: list[dict] | None = None,
    target: str = "sagemaker",
    excluded: list[dict] | None = None,
    warnings: list[dict] | None = None,
    smoke: dict | None = None,
    task: str = "",
    contract: dict | None = None,
    **fields,  # more TargetPlan fields (hold_s, idle_after_s, ...)
) -> dict:
    app = AppConfig(
        deployment=deployment,
        app="gliner2-base-v1",
        model="fastino/gliner2-base-v1",
        revision="main",
        template="",
        target=TargetName(target),
        region="us-east-1",
        task=task,
    )
    req = endpoint_request or {
        "EndpointName": f"gpubox-{deployment}",
        "EndpointConfigName": f"gpubox-{deployment}-0a1b2c3d",
    }
    tp = TargetPlan(
        target_fields={"account": "123456789012", "region": "us-east-1"},
        requests=requests or [{"kind": "endpoint", "name": f"gpubox-{deployment}", "action": "create", "request": req}],
        instance_type=instance_type,
        price_per_hour=PRICE,
        idle_tail="unknown",
        quota_checks=quota_checks or [],
        excluded=excluded or [],
        warnings=warnings or [],
        smoke=smoke,
        contract=contract,
        **fields,
    )
    return build_plan(command=command, app=app, revision_sha=SHA, tp=tp)


def hashed(plan: dict) -> dict:
    """A plan whose plan_hash covers its contents, as every plan gpubox makes has (connect_operator checks it, M1)."""
    return {**plan, "plan_hash": plan_hash(plan)}


OLD_OUTPUTS = {  # a 0.8-draft stack's outputs: older than APPLY_MIN_VERSION (0.9.1-draft), so applies refuse it
    "RoleArn": "arn:aws:iam::123456789012:role/gpubox",
    "RuntimeRoleArn": "arn:aws:iam::123456789012:role/gpubox-runtime",
    "BucketName": "gpubox-123456789012-us-east-1",
    "BootstrapVersion": "0.8-draft",
}


def deployed(dep, contract: dict | None = None, *, wake: str = "legacy"):
    """What a finished hero deploy leaves on disk, written the way apply writes it: the ledger (scale to zero armed),
    plan.json with the deploy's carried fields (with `contract`, the deployed contract, as Contract.to_dict writes
    it; without, a deploy from before plans carried one), and the index's account, region and state. `wake`:
    "legacy" is a deploy from before P6 (the wake alarm and its policy; plan.json names no wake), "traffic" the same
    resources approved with wake = "traffic" and the default window, "start" no wake path and the warm window's two
    scheduled actions (P6 design 3.6)."""
    from gpubox.targets.sagemaker.render import ResourceNames

    n = ResourceNames.of(dep)
    wake_path = {
        "legacy": [("scaling-policy", n.wake_policy), ("alarm", n.alarm)],
        "traffic": [("scaling-policy", n.wake_policy), ("alarm", n.alarm)],
        "start": [("scheduled-action", n.warm_until), ("scheduled-action", n.warm_until_2)],
    }[wake]
    chosen = {} if wake == "legacy" else {"wake": wake, "warm_s": 14400}
    state.update_deployment(dep, account="123456789012", region="us-east-1", state="serving")
    ledger = Ledger(state.ledger_path(dep))
    ledger.append(
        "header",
        deployment=dep,
        target="sagemaker",
        account="123456789012",
        region="us-east-1",
        plan_hash="0" * 64,
        command="deploy",
    )
    for kind, name in [
        ("model", f"gpubox-{dep}-0a1b2c3d"),
        ("endpoint-config", f"gpubox-{dep}-1b2c3d4e"),
        ("endpoint", n.endpoint),
        ("inference-component", n.ic),
        ("scalable-target", n.resource_id),
        ("scaling-policy", n.tt_policy),
        *wake_path,
    ]:
        ledger.append("intent", resource_kind=kind, name=name)
        ledger.append("created", resource_kind=kind, name=name)
    state.atomic_write_json(
        state.plan_path(dep),
        {
            "command": "deploy",
            "model": HERO,
            "revision": "f" * 40,
            "template": "gliner2",
            "instance_type": "ml.c6i.xlarge",
            "price_per_hour": PRICE,
            "requests": [{"kind": "endpoint", "name": n.endpoint, "action": "create"}],
            "smoke": HERO_SMOKE,
            **({"contract": contract} if contract else {}),
            **chosen,
        },
    )


# Spike V's raw InvokeEndpointWithResponseStream bytes from a real vLLM stream (Task 3): `ok`, a whole stream, as the
# HTTP body's chunks arrived, base64. There is no recorded cut stream (R62): a cut is these bytes truncated.
STREAM_RAW = Path(__file__).resolve().parents[2] / "docs" / "spikes" / "te" / "v-stream-raw.json"


def stream_chunks() -> list[bytes]:
    return [base64.b64decode(c) for c in json.loads(STREAM_RAW.read_text(encoding="utf-8"))["ok"]]


class Replay:
    """The HTTP body under botocore's EventStream: recorded chunks, in order (the transport only; botocore parses
    them). `held`: after that many chunks the next read blocks, as a read waiting on a model does, until close() (or
    `gate` is set); then it ends, or raises `fail`, as a connection that broke or was closed under it does."""

    def __init__(self, chunks: list[bytes], held: int | None = None, fail: Exception | None = None):
        import threading

        self.chunks, self.held, self.fail, self.sent, self.closed = chunks, held, fail, 0, False
        self.gate, self.blocked = threading.Event(), threading.Event()

    def stream(self, amt=1024):
        for i, c in enumerate(self.chunks):
            if self.closed:
                return
            if i == self.held:
                self.blocked.set()
                self.gate.wait(60)
                if self.fail is not None:
                    raise self.fail
                return
            self.sent += 1
            yield c

    def close(self):
        self.closed = True
        self.gate.set()


def event_stream(body: "Replay | BaseHTTPResponse"):
    """botocore's own EventStream parser over `body` (a recording, or a real urllib3 response), as a real
    InvokeEndpointWithResponseStream response holds it."""
    import botocore.session
    from botocore import parsers
    from botocore.eventstream import EventStream

    model = botocore.session.get_session().get_service_model("sagemaker-runtime")
    shape = model.operation_model("InvokeEndpointWithResponseStream").output_shape.members["Body"]
    return EventStream(body, shape, parsers.EventStreamJSONParser(), "InvokeEndpointWithResponseStream")


@contextlib.contextmanager
def when_called(source: str, *rules):
    """Each rule (builtin, test, act): as gpubox's own code in a file named `source` calls `builtin` (os.open,
    os.scandir...) and test(frame) holds, act() runs, once, the rules in order. A real change on disk at the very
    moment a concurrent writer (gpubox's own, an older gpubox's) would make it: sys.setprofile sees each call, and
    nothing is replaced. Yields the indexes of the rules that fired."""
    fired: list[int] = []

    def hook(frame, event, arg):
        if event != "c_call" or not frame.f_code.co_filename.endswith(source):
            return
        if len(fired) < len(rules):
            builtin, test, act = rules[len(fired)]
            if arg is builtin and test(frame):
                fired.append(len(fired))
                act()

    sys.setprofile(hook)
    try:
        yield fired
    finally:
        sys.setprofile(None)


BLANK = render.Inputs(  # a blank app's (init --blank) render inputs: Ray CPU, no model
    deployment="my-app-0a1b2c",
    app="my-app",
    model="",
    revision="",
    instance_type="ml.c6i.xlarge",
    engine=images.for_instance("ml.c6i.xlarge", "ray"),
    bucket="gpubox-123456789012-us-east-1",
    runtime_role_arn="arn:aws:iam::123456789012:role/gpubox-runtime",
    weights_files=(),
    bundle_sha256="ab" * 32,
)


def ledger(d, *commands):
    """A real ledger file for BLANK's deployment: a deploy's header, then a plan record per command."""
    d.mkdir(parents=True, exist_ok=True)
    led = Ledger(d / "ledger.jsonl")
    led.append(
        "header",
        deployment=BLANK.deployment,
        target="sagemaker",
        account="123456789012",
        region="us-east-1",
        plan_hash="0" * 64,
        command="deploy",
    )
    for i, command in enumerate(commands, 1):
        led.append("plan", plan_hash=f"{i:064x}", command=command)
    return led


def live_of(reqs, *, copies=(1, 1), bounds=(0, 1)):
    """What a deployment rendered as `reqs` looks like live, InService (pure)."""
    get = {r["kind"]: r for r in reqs}
    return render.Live(
        blobs={r["name"] for r in reqs if r["kind"] in leases.BLOB_KINDS},
        models={get["model"]["name"]},
        endpoint_configs={get["endpoint-config"]["name"]},
        endpoint_config=get["endpoint-config"]["name"],
        endpoint_status="InService",
        ic_model=get["model"]["name"],
        ic_status="InService",
        scaling={(r["kind"], r["name"]) for r in reqs if r["kind"] in render.SCALING_KINDS},
        ic_copies=copies,
        target_min=bounds[0],
        target_max=bounds[1],
    )


BLANK_LOAD = '    return {"ready": True}'  # a blank app's load(): no model, nothing to read
BLANK_PREDICT = '    return {"payload": call.doc}'  # self-contained: reads nothing load() didn't return


def write_function(code: str, name: str, body: str) -> str:
    """`code` with the body of its top-level `def <name>(` replaced by `body` (indented lines), up to the next
    top-level statement (a `def`, the `HANDLERS` line, anything at column 0 after blank lines). The signature line
    is kept, so the runtime's call shape stays the skeleton's."""
    start = code.index(f"\ndef {name}(") + 1
    head = code.index(":\n", start) + 2  # past the signature (one line in the skeleton)
    nxt = re.search(r"\n\n+(?=\S)", code[head:])
    end = head + nxt.start() if nxt else len(code)
    return code[:head] + body + code[end:]


FREEZE = vendor.Freeze(
    key="test",
    digest="sha256:" + "0" * 64,
    text="gbx-pinned==2.0\nnumpy==2.5.3\n",
    python="3.13",
    platform="x86_64-manylinux_2_34",
    thirdparty=("gbx-third==7.0",),
)


def inp(text: str, rel: str = "requirements.txt") -> vendor.Input:
    """A requirements.txt's vendoring input."""
    return vendor.Input(rel=rel, data=text.encode(), kind="requirements.txt")


ECHO_LOAD = '    return {"tuned": False}'
ECHO_FIT = (
    '    import time\n\n    for step in range(int(os.environ.get("ECHO_STEPS") or 1)):\n'
    '        print(f"step={step} loss={1 / (step + 1)}", flush=True)\n'
    '        time.sleep(float(os.environ.get("ECHO_SLEEP_S") or 0))\n'
    '    (out / "model.json").write_text(json.dumps({"tuned": True}))\n    return {"tuned": True}'
)
ECHO_SCORE = (
    "    rows = [json.loads(x) for x in test.read_text().splitlines() if x.strip()]\n"
    '    return [{"id": r["id"], "score": float(model["tuned"])} for r in rows]'
)


def echo_train(code: str) -> str:
    """The train skeleton with its three EDIT functions written: a run the gate passes (tuned 1.0, base 0.0)."""
    for name, body in (("load_base", ECHO_LOAD), ("fit", ECHO_FIT), ("score", ECHO_SCORE)):
        code = write_function(code, name, body)
    return code


def echo_data(root: Path, units: int = 60) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "train.jsonl").write_text("".join(json.dumps({"id": f"t{i}", "x": i}) + "\n" for i in range(units)))
    (root / "test.jsonl").write_text("".join(json.dumps({"id": f"u{i}", "x": -i}) + "\n" for i in range(units)))


TRAIN_BUCKET = "gpubox-123456789012-us-east-1"
TRAIN_IMAGE = "img@sha256:" + "0" * 64


def train_requests(cfg: AppConfig, ds, bundle) -> list[dict]:
    """A model-less train plan's requests (the code prefix of `bundle`, the dataset and the training job), rendered for
    real (train.requests) on a stack's sample values: pure, no AWS."""
    import dataclasses

    from gpubox import instances
    from gpubox.targets.sagemaker import train

    it = cfg.instance_type or instances.DEFAULT_TRAINING
    eng = images.variant("ray", "gpu" if instances.training()[it]["gpu"] else "cpu")
    p = train.TrainPrepared(it, dataclasses.replace(eng, uri=TRAIN_IMAGE), None, [], ds, bundle, None, [])
    return train.requests(cfg, p, bucket=TRAIN_BUCKET, role_arn="arn:aws:iam::123456789012:role/gpubox-train")


def _train_plan() -> dict:
    """A model-less run's train plan: its train/train.py, 2 data files (1 MB, the test's sha256 "a" * 64) and
    [train]'s defaults (7200 s, spot), at PRICE."""
    from gpubox.config import CodeConfig, TargetName, TrainConfig
    from gpubox.safe_read import File
    from gpubox.ship import bundle as bundles
    from gpubox.ship.dataset import Dataset

    cfg = AppConfig(
        "tune-0a1b2c",
        "tune",
        "",
        "",
        "",
        TargetName.SAGEMAKER_TRAINING,
        "us-east-1",
        "ml.c5.xlarge",
        v=3,
        code=CodeConfig(dir="train"),
        train=TrainConfig(),
    )
    files = (("test.jsonl", 200_000, "a" * 64), ("train.jsonl", 800_000, "b" * 64))
    tp = TargetPlan(
        target_fields={"account": "123456789012", "region": "us-east-1"},
        requests=train_requests(
            cfg,
            Dataset("d" * 64, files, "test.jsonl", "a" * 64),
            bundles.build_files([File("train.py", b"print('fit')\n", False)]),
        ),
        instance_type="ml.c5.xlarge",
        price_per_hour=PRICE,
        idle_tail="unknown",
    )
    return build_plan(command="train", app=cfg, revision_sha="", tp=tp)


TRAIN_PLAN = _train_plan()  # Task 7's card and Task 8's run setting read it


def seed_training(dep, *, jobs, blobs=(), state="training", account="123456789012", region="us-east-1") -> Ledger:
    """A training run on disk as train.run leaves it (Tasks 9-11b): the index entry (target sagemaker-training,
    `state`), and a ledger with its header, `intent` then `created` (with the job's ARN) for each of `jobs`, and a
    `blob` line per (role, prefix) of `blobs` in gpubox-<account>-<region>."""
    from gpubox import state as index
    from gpubox.config import TargetName

    index.put_deployment(
        dep,
        {"target": TargetName.SAGEMAKER_TRAINING, "state": state, "account": account, "region": region, "app_dir": ""},
    )
    led = Ledger(index.ledger_path(dep))
    led.append(
        "header",
        deployment=dep,
        target=TargetName.SAGEMAKER_TRAINING,
        account=account,
        region=region,
        plan_hash="0" * 64,
        command="train",
    )
    for job in jobs:
        led.append("intent", resource_kind="training-job", name=job)
        led.append(
            "created",
            resource_kind="training-job",
            name=job,
            arn=f"arn:aws:sagemaker:{region}:{account}:training-job/{job}",
        )
    for role, prefix in blobs:
        led.append("blob", bucket=f"gpubox-{account}-{region}", prefix=prefix, content_hash="0" * 64, role=role)
    return led


# The operator role's Bedrock rights (bootstrap 0.12.0-draft): test_template pins them and the p6 T2 expects them. Here,
# not in tests/unit, so a change to them selects that T2 (tests/harness/t2_select.py's none rule skips tests/unit).
BEDROCK = frozenset(
    {
        "bedrock:InvokeModel",
        "bedrock:InvokeModelWithResponseStream",
        "bedrock:GetFoundationModel",
        "bedrock:GetFoundationModelAvailability",
        "bedrock:GetInferenceProfile",
        "bedrock:CreateInferenceProfile",
        "bedrock:TagResource",
        "bedrock:DeleteInferenceProfile",
        "bedrock:ListInferenceProfiles",
        "pricing:GetProducts",
        "pricing:GetAttributeValues",
        "cloudwatch:GetMetricData",
    }
)


def hub_error(status: int, wrapped: bool = False) -> Exception:
    """The Hub client's error for an HTTP `status`, as hf_raise_for_status makes it with no X-Error-Code (a plain
    HfHubHTTPError), or, `wrapped`, as hf_hub_download raises it from a failed HEAD: a LocalEntryNotFoundError from it."""
    resp = httpx2.Response(status, request=httpx2.Request("HEAD", "https://huggingface.co/o/n/resolve/main/x"))
    e = HfHubHTTPError(f"{status}", response=resp)
    if not wrapped:
        return e
    outer = LocalEntryNotFoundError("An error happened while trying to locate the file on the Hub")
    outer.__cause__ = e
    return outer


def leaks(seen: dict[str, bytes], token: str) -> list[tuple[str, int]]:
    """Where `token` is, as (place, byte offset), never the text found: the whole token, or its first or last 12
    characters (a value cut short)."""
    needles = (token.encode(), token[:12].encode(), token[-12:].encode())
    return sorted({(where, data.find(n)) for where, data in seen.items() for n in needles if n in data})


def sagemaker_rates():
    """scripts/sagemaker_rates.py as a module (a script, not a package): its pure parts and its TABLE, for its unit test
    and test_t2_regions.py. Importing it has no side effect (its sys.path entry is main()'s)."""
    spec = importlib.util.spec_from_file_location(
        "sagemaker_rates", Path(__file__).resolve().parents[2] / "scripts" / "sagemaker_rates.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture(name: str) -> dict:
    """A config.json copy (only the fields sizing reads) from tests/fixtures/configs, named repo@sha as the Hub has
    it."""
    return json.loads((Path(__file__).resolve().parents[1] / "fixtures" / "configs" / f"{name}.json").read_text())


DENSE_8B = "Qwen--Qwen3-8B@b968826"
MOE_FP8 = "Qwen--Qwen3-30B-A3B-Instruct-2507-FP8@5a5a776"
DENSE_8B_PARAMS = {"BF16": 8_190_735_360}
MOE_FP8_PARAMS = {"BF16": 636_948_480, "F8_E4M3": 29_896_998_912}
# A hand-built shape, 256 block-FP8 experts of width 1536 (no model's config).
MOE_BLOCK_FP8_256X1536 = {
    "architectures": ["XForCausalLM"],
    "model_type": "x",
    "num_local_experts": 256,
    "intermediate_size": 1536,
    "shared_intermediate_size": 0,
    "num_hidden_layers": 62,
    "num_attention_heads": 48,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "hidden_size": 3072,
    "attn_type_list": [1] * 62,
    "max_position_embeddings": 204800,
    "torch_dtype": "bfloat16",
    "quantization_config": {"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128]},
}
MOE_BLOCK_FP8_256X1536_PARAMS = {"F32": 48_774_656, "BF16": 1_230_021_632, "F8_E4M3": 227_410_968_576}

# The p4d benchmark (vLLM layout plan Task 4; tests/integration/aws/test_t2_vllm_layout.py runs it, and
# tests/unit/test_layout.py checks this half offline, since a T2 never imports from tests/unit: tests/harness/t2_select.py's
# none rule). LAYOUTS in priority order, which the budget cuts from: (fixture, gpus, [engine_args]
# enable_expert_parallel, None: unset). Each fixture runs its own in RUN_ORDER (priorities), where every step changes
# the copies an instance holds, so every update is a gpus-changed recreate and never a surge instance.
LAYOUTS = (
    ("dense", 1, None),
    ("dense", 8, None),
    ("moe", 1, None),
    ("moe", 8, True),
    ("moe", 2, False),
    ("moe", 2, True),
    ("dense", 4, None),
    ("dense", 2, None),
)
RUN_ORDER = {"dense": (1, 2, 7, 8), "moe": (3, 5, 4, 6)}
LAYOUT_MIN, DOWN_MIN = 16, 3  # estimates: a layout (an instance launch or a recreate, then its bench); a fixture's down
# with prompt()'s first line and the chat template, about 512 tokens
PROMPT_TEXT = (
    "Summarize this passage. " + "The library opens at nine, the market at ten, and the park stays open late. " * 26
)


def layouts_within(budget_usd: float, rate: float) -> list[int]:
    """The most priorities, in order, whose estimate fits `budget_usd` at `rate` $/h (pure): LAYOUT_MIN each, and
    DOWN_MIN for each fixture they use."""
    kept: list[int] = []
    for p in range(1, len(LAYOUTS) + 1):
        used = {LAYOUTS[q - 1][0] for q in range(1, p + 1)}
        if (LAYOUT_MIN * p + DOWN_MIN * len(used)) * rate / 60 > budget_usd:
            break
        kept.append(p)
    return kept


def prompt(i: int) -> str:
    """Benchmark call i's prompt (I7): its own first line, so no two calls share vLLM's first prefix-cache block, then
    one fixed text, so every call below a million has the same length."""
    return f"Request {i:06d}.\n{PROMPT_TEXT}"


# Diffusion fixtures (Apache-2.0): model_index.json and transformer/config.json, the Hub's bytes at the sha in the
# folder's name (tests/fixtures/configs/<org>--<name>@<sha>/), and the files plan stages there (ship.weights.select on
# the Hub's listing at that sha), as (path, bytes). Their *.safetensors bytes per top-level folder are the research's.
WAN22 = "Wan-AI--Wan2.2-TI2V-5B-Diffusers@b8fff73"  # WanPipeline, 24 heads, 30 layers
WAN21 = "Wan-AI--Wan2.1-T2V-1.3B-Diffusers@0fad780"  # WanPipeline, 12 heads
ZIMAGE = "Tongyi-MAI--Z-Image-Turbo@f332072"  # ZImagePipeline, n_heads 30


def pipeline_files(name: str) -> dict[str, bytes]:
    """A diffusion fixture's files by repo path, as configs.parse takes them."""
    root = Path(__file__).resolve().parents[1] / "fixtures" / "configs" / name
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*.json"))}


WAN22_STAGED = (
    ("model_index.json", 499),
    ("scheduler/scheduler_config.json", 820),
    ("text_encoder/config.json", 855),
    ("text_encoder/model-00001-of-00003.safetensors", 4_935_812_536),
    ("text_encoder/model-00002-of-00003.safetensors", 4_983_103_192),
    ("text_encoder/model-00003-of-00003.safetensors", 1_442_935_480),
    ("text_encoder/model.safetensors.index.json", 22_476),
    ("tokenizer/special_tokens_map.json", 7_079),
    ("tokenizer/spiece.model", 4_548_313),
    ("tokenizer/tokenizer.json", 16_837_459),
    ("tokenizer/tokenizer_config.json", 61_758),
    ("transformer/config.json", 495),
    ("transformer/diffusion_pytorch_model-00001-of-00005.safetensors", 4_978_254_344),
    ("transformer/diffusion_pytorch_model-00002-of-00005.safetensors", 4_846_784_976),
    ("transformer/diffusion_pytorch_model-00003-of-00005.safetensors", 4_972_658_392),
    ("transformer/diffusion_pytorch_model-00004-of-00005.safetensors", 4_846_785_080),
    ("transformer/diffusion_pytorch_model-00005-of-00005.safetensors", 354_751_840),
    ("transformer/diffusion_pytorch_model.safetensors.index.json", 73_297),
    ("vae/config.json", 1_701),
    ("vae/diffusion_pytorch_model.safetensors", 2_818_777_808),
)
ZIMAGE_STAGED = (
    ("model_index.json", 467),
    ("scheduler/scheduler_config.json", 173),
    ("text_encoder/config.json", 726),
    ("text_encoder/generation_config.json", 239),
    ("text_encoder/model-00001-of-00003.safetensors", 3_957_900_840),
    ("text_encoder/model-00002-of-00003.safetensors", 3_987_450_520),
    ("text_encoder/model-00003-of-00003.safetensors", 99_630_640),
    ("text_encoder/model.safetensors.index.json", 32_819),
    ("tokenizer/merges.txt", 1_671_853),
    ("tokenizer/tokenizer.json", 11_422_654),
    ("tokenizer/tokenizer_config.json", 9_732),
    ("tokenizer/vocab.json", 2_776_833),
    ("transformer/config.json", 473),
    ("transformer/diffusion_pytorch_model-00001-of-00003.safetensors", 9_973_693_184),
    ("transformer/diffusion_pytorch_model-00002-of-00003.safetensors", 9_973_714_824),
    ("transformer/diffusion_pytorch_model-00003-of-00003.safetensors", 4_672_282_880),
    ("transformer/diffusion_pytorch_model.safetensors.index.json", 48_969),
    ("vae/config.json", 805),
    ("vae/diffusion_pytorch_model.safetensors", 167_666_902),
)
# A hand-built shape, named by it (the repo that motivated it is licensed "other": nothing of it is copied): its
# weights in one folder, no transformer* folder, and a 56-head DiT. (staged, transformer/config.json)
DIT56_COMBINED_144GB = ((("part/diffusion_pytorch_model.safetensors", 144_016_376_436),), {"num_attention_heads": 56})
SGLANG_DEP = "wan-0a1b2c"
WAN22_ID = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"


def sglang_render(task: str, model: str, files, staged, *, instance: str = "ml.p4d.24xlarge", **cfg):
    """planners.engine_render for an sglang selection of `task`, sized from the `staged` files as plan_deploy passes
    them; `cfg`: gpubox.toml's fields (gpus, goal, engine_args, ...)."""
    from gpubox.contracts.select import Selection
    from gpubox.engines.planners import engine_render

    fields: dict[str, Any] = {
        "deployment": SGLANG_DEP,
        "app": "wan",
        "model": model,
        "revision": "b8fff73",
        "template": "",
        "target": "sagemaker",
        **cfg,
    }
    app = AppConfig(**fields)
    return engine_render(
        Selection(task, "sglang", "gpu", f"SGLang serves {model} natively", ""),
        app,
        files,
        instance=instance,
        weights_bytes=0,
        staged=staged,
    )


def wan22_render(*, files=None, **kw):
    """sglang_render for the Wan2.2 fixture's video pipeline (ml.p4d.24xlarge unless `instance`)."""
    from gpubox.detect.configs import parse

    files = files or parse({n for n, _ in WAN22_STAGED}, pipeline_files(WAN22))
    return sglang_render("text-to-video", WAN22_ID, files, WAN22_STAGED, **kw)


def model_folder(where: Path, *, config: dict | None = None, encoder: bool = True, card: str = "") -> Path:
    """A tiny model folder in the Hub layout on disk (ship.sources' LocalSource): a 2-element float32 safetensors, a
    BERT-shaped config.json, the tokenizer files and, with `encoder`, a sentence encoder's modules.json and pooling
    config, so detection reads it as an embedder TEI serves. `config` replaces config.json; `card` is a README.md."""
    import struct

    where.mkdir(parents=True, exist_ok=True)
    cfg = config or {
        "architectures": ["BertModel"],
        "model_type": "bert",
        "hidden_size": 8,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "intermediate_size": 16,
        "vocab_size": 10,
        "max_position_embeddings": 32,
        "torch_dtype": "float32",
    }
    (where / "config.json").write_text(json.dumps(cfg))
    (where / "tokenizer.json").write_text("{}")
    (where / "tokenizer_config.json").write_text("{}")
    header = json.dumps({"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode()
    (where / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * 8)
    if encoder:
        modules = [
            {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
            {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
        ]
        (where / "modules.json").write_text(json.dumps(modules))
        (where / "1_Pooling").mkdir(exist_ok=True)
        (where / "1_Pooling/config.json").write_text(
            json.dumps({"word_embedding_dimension": 8, "pooling_mode_mean_tokens": True})
        )
    if card:
        (where / "README.md").write_text(card)
    return where
