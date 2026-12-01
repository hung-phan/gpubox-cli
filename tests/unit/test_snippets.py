"""Copy-paste invoke code (gpubox.snippets): pure text, checked here by parsing it as the user's tools would (Python's
parser, botocore's InvokeEndpoint model, and a real POSIX shell for the AWS CLI line). No AWS call."""

import ast
import json
import re
import shutil
import subprocess
import sys

import pytest

from gpubox.config import AppConfig, EksConfig, TargetName
from gpubox.errors import GpuboxError
from gpubox.snippets import INLINE_MAX, LABELS, invocation, snippets
from gpubox.targets.sagemaker.render import validate
from tests.harness.helpers import DEP

NAME = f"gpubox-{DEP}"
DOC = {
    "kind": "sagemaker",
    "deployment": DEP,
    "region": "us-east-1",
    "endpoint_name": NAME,
    "inference_component_name": NAME,
}
JSON_BODY = '{\n  "text": "Ada Lovelace joined Acme.",\n  "labels": ["person", "company"]\n}'
NASTY = "it's \"quoted\" \\ $(id) `id` '''\n; rm -rf ~ # é\U0001f600 \t end"


def _assigned(tree: ast.Module, name: str):
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"no {name} = ... in the snippet")


def _call(tree: ast.Module, method: str) -> ast.Call:
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == method:
            return node
    raise AssertionError(f"no .{method}(...) in the snippet")


def _value(tree: ast.Module, node: ast.expr):
    """A keyword's value as the script would compute it: a literal, `body`, or json.dumps(payload)."""
    if isinstance(node, ast.Name):
        try:
            return _assigned(tree, node.id)
        except ValueError:  # not a literal (a session object): its name
            return f"<{node.id}>"
    if isinstance(node, ast.Call) and ast.unparse(node.func) == "json.dumps":
        options = {str(k.arg): ast.literal_eval(k.value) for k in node.keywords}  # ensure_ascii=False
        return json.dumps(_value(tree, node.args[0]), **options)
    return ast.literal_eval(node)


def _kwargs(tree: ast.Module, method: str) -> dict:
    return {k.arg: _value(tree, k.value) for k in _call(tree, method).keywords}


def _shell_args(cli: str) -> list[str]:
    """The AWS CLI snippet run by a real POSIX shell, with `aws` defined as a function that prints its argv."""
    sh = shutil.which("sh")
    assert sh is not None
    out = subprocess.run(
        [sh, "-c", 'aws() { printf "%s\\0" "$@"; }\n' + cli], capture_output=True, check=True, timeout=10
    ).stdout
    return out.decode().split("\0")[:-1]


def _opt(args: list[str], name: str) -> str:
    return args[args.index(name) + 1]


def test_the_three_snippets_call_the_deployment_with_this_body():
    got = snippets(DOC, JSON_BODY, "application/json", custom_attributes="route=/predict")
    assert list(got) == ["python", "cli", "sdk"] and set(got) <= set(LABELS)

    py = ast.parse(got["python"])
    request = _kwargs(py, "invoke_endpoint")
    assert request == {
        "EndpointName": NAME,
        "InferenceComponentName": NAME,
        "ContentType": "application/json",
        "CustomAttributes": "route=/predict",
        "Body": json.dumps(json.loads(JSON_BODY), ensure_ascii=False),
    }
    validate([{"api": "sagemaker-runtime:InvokeEndpoint", "name": NAME, "request": request}])
    assert _kwargs(py, "Session") == {"profile_name": "gpubox", "region_name": "us-east-1"}
    # Task 11 (study 4.4): the container's own status and body, from SageMaker's ModelError, then the error itself
    handler = next(n for n in ast.walk(py) if isinstance(n, ast.ExceptHandler))
    assert handler.type is not None and ast.unparse(handler.type) == "ClientError"
    assert "OriginalStatusCode" in ast.unparse(handler) and isinstance(handler.body[-1], ast.Raise)

    args = _shell_args(got["cli"])
    assert args[:2] == ["sagemaker-runtime", "invoke-endpoint"]
    for opt, want in (
        ("--endpoint-name", NAME),
        ("--inference-component-name", NAME),
        ("--content-type", "application/json"),
        ("--custom-attributes", "route=/predict"),
        ("--body", JSON_BODY),  # the editor's bytes, exactly
        ("--profile", "gpubox"),
        ("--region", "us-east-1"),
        ("--cli-binary-format", "raw-in-base64-out"),
    ):
        assert _opt(args, opt) == want, opt

    sdk = ast.parse(got["sdk"])
    assert _kwargs(sdk, "get")["endpoint_name"] == NAME
    call = _kwargs(sdk, "invoke")
    assert (call["inference_component_name"], call["content_type"], call["custom_attributes"]) == (
        NAME,
        "application/json",
        "route=/predict",
    )
    assert json.loads(call["body"]) == json.loads(JSON_BODY)


def test_an_accept_from_invoke_reaches_every_snippet():
    """[invoke] accept (or the editor's) is InvokeEndpoint's Accept in all three; none is sent when it's empty."""
    got = snippets(DOC, "{}", "application/json", accept="image/png")
    request = _kwargs(ast.parse(got["python"]), "invoke_endpoint")
    assert request["Accept"] == "image/png"
    validate([{"api": "sagemaker-runtime:InvokeEndpoint", "name": NAME, "request": request}])
    assert _opt(_shell_args(got["cli"]), "--accept") == "image/png"
    sdk = got["sdk"]
    assert _kwargs(ast.parse(sdk), "invoke")["accept"] == "image/png"
    assert '"Accept": "image/png"' in sdk  # the SDK 2 form in its comment
    plain = snippets(DOC, "{}", "application/json", accept="")
    assert "Accept" not in plain["python"] and "--accept" not in plain["cli"] and "accept=" not in plain["sdk"]
    with pytest.raises(GpuboxError) as e:
        snippets(DOC, "{}", "application/json", accept="x" * 1025)
    assert e.value.code == "bad-request"


def test_snippets_carry_no_credentials_account_ids_or_arns_and_say_a_call_at_zero_copies_wakes_nothing():
    """P6 design 3.6: with the default wake = "start" a direct call at 0 copies gets 400 and starts no spend; only a
    deployment that opted into traffic wake wakes, and gpubox start (approved) warms one up."""
    header = [
        "# role (gpubox bootstrap print shows one). At 0 copies a call gets 400 (no capacity) and wakes nothing, unless",
        "# this deployment opted into traffic wake; gpubox start warms it, after your approval.",
    ]
    for code in snippets(DOC, JSON_BODY, custom_attributes="route=/predict").values():
        assert not re.search(r"\b\d{12}\b", code) and "arn:" not in code, code
        assert not re.search(r"(?i)aws_secret_access_key|aws_session_token|\b(?:AKIA|ASIA)[0-9A-Z]{16}\b", code)
        assert "\n".join(header) in code and "wakes the deployment" not in code, code


def test_the_snippet_header_follows_the_s5_evidence(monkeypatch):
    """M-12: "wakes nothing" holds only while S5's committed evidence says a call at 0 copies leaves them at 0
    (render.WAKE_START_HOLDS_AT_ZERO). Had S5 failed, target tracking alone can bring a copy back inside the warm
    window, and the header says that instead (the consent card's words, C14)."""
    from gpubox.targets.sagemaker import render

    monkeypatch.setattr(render, "WAKE_START_HOLDS_AT_ZERO", False)
    header = [
        "# role (gpubox bootstrap print shows one). Inside its warm window a call at 0 copies can bring a copy back, and",
        "# bill; past the window, only traffic wake (if opted into) or an approved gpubox start warms it.",
    ]
    for code in snippets(DOC, JSON_BODY).values():
        assert "\n".join(header) in code and "wakes nothing" not in code, code


def test_a_raw_text_body_is_sent_verbatim_and_safely_quoted():
    got = snippets(DOC, NASTY, "text/plain", custom_attributes=None)
    py = ast.parse(got["python"])
    request = _kwargs(py, "invoke_endpoint")
    assert request["Body"] == NASTY and request["ContentType"] == "text/plain"
    assert "CustomAttributes" not in request  # none set: none sent
    validate([{"api": "sagemaker-runtime:InvokeEndpoint", "name": NAME, "request": request}])
    args = _shell_args(got["cli"])
    assert _opt(args, "--body") == NASTY and "--custom-attributes" not in args
    assert _kwargs(ast.parse(got["sdk"]), "invoke")["body"] == NASTY


def test_json_that_python_cant_hold_exactly_is_sent_verbatim():
    for body in ('{"x": NaN}', '{"x": 1e400}', "[1, 2", '"just a string"'):
        request = _kwargs(ast.parse(snippets(DOC, body)["python"]), "invoke_endpoint")
        assert request["Body"] == body, body


def test_a_large_body_is_read_from_a_file():
    body = json.dumps({"text": "x" * (INLINE_MAX + 1), "labels": []})
    got = snippets(DOC, body)
    assert "x" * 100 not in "".join(got.values())
    assert 'open("request.json", "rb")' in got["python"] and 'open("request.json", "rb")' in got["sdk"]
    assert _opt(_shell_args(got["cli"]), "--body") == "fileb://request.json"
    assert "fileb://request.bin" in snippets(DOC, "y" * (INLINE_MAX + 1), "application/octet-stream")["cli"]


def test_other_profiles_and_bad_headers():
    got = snippets(DOC, "{}", profile="my-gpubox")
    assert _kwargs(ast.parse(got["python"]), "Session")["profile_name"] == "my-gpubox"
    assert _opt(_shell_args(got["cli"]), "--profile") == "my-gpubox"
    for content_type, attrs in (("x" * 1025, None), ("text/plain\n", None), ("application/json", "café")):
        with pytest.raises(GpuboxError) as e:
            snippets(DOC, "{}", content_type, custom_attributes=attrs)
        assert e.value.code == "bad-request"


def test_the_invocation_comes_from_the_deployed_config_and_other_kinds_wait_for_their_generator():
    cfg = AppConfig(
        deployment=DEP,
        app=DEP,
        model="m",
        revision="r",
        template="gliner2",
        target=TargetName.SAGEMAKER,
        region="us-east-1",
    )
    assert invocation(cfg) == DOC
    cfg.target = "ec2"  # pyrefly: ignore[bad-assignment]  not a target: invocation refuses it
    with pytest.raises(GpuboxError) as e:
        invocation(cfg)
    assert e.value.code == "no-snippets"
    with pytest.raises(GpuboxError) as e:
        snippets({**DOC, "kind": "ec2"}, "{}")
    assert e.value.code == "no-snippets"
    cfg.target, cfg.eks = TargetName.EKS, EksConfig("ctx", "ns")  # M4b Task 6: the context, namespace and Serve Service
    assert invocation(cfg) == {
        "kind": "eks",
        "deployment": DEP,
        "context": "ctx",
        "namespace": "ns",
        "service": f"gpubox-{DEP}-serve-svc",
    }


def test_a_json_payload_is_a_python_literal_of_the_same_value():
    deep = {"a": [1, 2.5, True, None, "x" * 120], "b": {"c": "it's", "d": 'say "hi"', "e": "\ud800 \U0001f600"}}
    body = json.dumps(deep)
    py = ast.parse(snippets(DOC, body)["python"])
    assert _assigned(py, "payload") == deep
    for depth in (300, 5000):  # deeper than Python source (or json.loads) holds: sent as it is
        nested = "[" * depth + "]" * depth
        assert _kwargs(ast.parse(snippets(DOC, nested)["python"]), "invoke_endpoint")["Body"] == nested


def test_a_lone_surrogate_escape_in_json_still_encodes_as_utf_8():
    """Minor 2: ensure_ascii=False would hand boto3 a str it can't encode; the escape goes through as it was typed."""
    body = '{"x": "\\ud800", "y": "é"}'
    code = snippets(DOC, body)["python"]
    setup = "import json\n" + "".join(f"{ln}\n" for ln in code.splitlines() if ln.startswith("payload = "))
    found = re.search(r"Body=(.*),\n", code)
    assert found
    expr = found.group(1)
    out = subprocess.run(
        [sys.executable, "-I", "-c", setup + f"import sys\nsys.stdout.buffer.write(({expr}).encode('utf-8'))"],
        capture_output=True,
        timeout=30,
    )
    assert out.returncode == 0, out.stderr.decode()
    assert json.loads(out.stdout) == json.loads(body)
    readable = snippets(DOC, '{"b": "é"}')["python"]
    assert "ensure_ascii=False" in readable  # an encodable payload keeps its readable form


def test_json_with_duplicate_keys_is_sent_verbatim_and_non_ascii_stays_readable():
    """Fix 6: a payload literal would keep only the last "a"; the text goes as it is instead."""
    dup = '{"a":1,"a":2,"b":"é"}'
    got = snippets(DOC, dup)
    assert _kwargs(ast.parse(got["python"]), "invoke_endpoint")["Body"] == dup
    assert _kwargs(ast.parse(got["sdk"]), "invoke")["body"] == dup
    readable = snippets(DOC, '{"b": "é"}')["python"]
    assert "é" in readable and "\\u00e9" not in readable
    assert _kwargs(ast.parse(readable), "invoke_endpoint")["Body"] == '{"b": "é"}'  # the same bytes on the wire


def test_the_sdk_2_hint_reaches_the_same_route_and_content_type():
    """Fix 7: the SDK 2 line, if used, sends what the SDK 3 code sends."""

    def hint(code: str) -> str:
        return "\n".join(line for line in code.splitlines() if line.startswith("#"))

    with_route = hint(snippets(DOC, "{}", custom_attributes="route=/predict")["sdk"])
    assert f'component_name="{NAME}"' in with_route
    assert 'initial_args={"ContentType": "application/json"}' in with_route
    assert 'custom_attributes="route=/predict"' in with_route
    csv = hint(snippets(DOC, "a,b", "text/csv")["sdk"])
    assert "custom_attributes" not in csv and 'initial_args={"ContentType": "text/csv"}' in csv


BEDROCK = {"kind": "bedrock", "deployment": DEP, "region": "us-east-1", "profile_name": NAME}
CHAT = '{"messages": [{"role": "user", "content": "hi"}], "max_tokens": 16}'


def test_a_bedrock_deployment_gets_converse_code_that_holds_no_arn():
    cfg = AppConfig(
        deployment=DEP, app=DEP, model="m", revision="r", template="", target=TargetName.BEDROCK, region="us-east-1"
    )
    assert invocation(cfg) == BEDROCK
    got = snippets(BEDROCK, CHAT)
    assert sorted(got) == ["cli", "python", "stream"]
    compile(got["python"], "snippet", "exec")
    compile(got["stream"], "snippet", "exec")
    assert (
        "converse_stream(" in got["stream"] and "contentBlockDelta" in got["stream"] and "arn:aws" not in got["stream"]
    )
    assert _assigned(ast.parse(got["stream"]), "request") == _assigned(ast.parse(got["python"]), "request")
    assert "converse(" in got["python"] and NAME in got["python"] and "arn:aws" not in got["python"]
    assert "list_inference_profiles" in got["python"] and "get_inference_profile" not in got["python"]
    assert "list-inference-profiles" in got["cli"] and "get-inference-profile" not in got["cli"]
    assert _assigned(ast.parse(got["python"]), "request")["inferenceConfig"] == {"maxTokens": 16}
    cli = _shell_args(got["cli"])
    assert "aws bedrock-runtime converse" in got["cli"] and "arn:aws" not in got["cli"]
    assert json.loads(_opt(cli, "--cli-input-json"))["messages"][0]["content"] == [{"text": "hi"}]


def test_a_bedrock_request_over_the_inline_cap_is_read_from_a_file():
    big = json.dumps({"messages": [{"role": "user", "content": "x" * INLINE_MAX}]})
    got = snippets(BEDROCK, big)
    assert 'json.load(open("request.json"))' in got["python"] and "x" * 100 not in got["python"]
    assert _opt(_shell_args(got["cli"]), "--cli-input-json") == "file://request.json"


def test_a_bedrock_body_converse_cannot_carry_is_refused_as_bad_request():
    for body in ('{"messages": [{"role": "user", "content": "hi"}], "tools": []}', "not json"):
        with pytest.raises(GpuboxError) as e:
            snippets(BEDROCK, body)
        assert e.value.code == "bad-request"


def test_the_bedrock_cli_stops_unless_exactly_one_profile_matches():
    got = snippets(BEDROCK, CHAT)["cli"]
    for listed, outcome in (("", "found 0"), ("arn-a\tarn-b", "found 2"), ("arn-a", "")):
        script = (
            'aws() { if [ "$2" = list-inference-profiles ]; then printf "%s" \''
            + listed
            + "'; else echo CONVERSE; fi; }\n"
            + got
        )
        run = subprocess.run([shutil.which("sh") or "sh", "-c", script], capture_output=True, text=True, timeout=10)
        assert (outcome in run.stderr and "CONVERSE" not in run.stdout) if outcome else "CONVERSE" in run.stdout
