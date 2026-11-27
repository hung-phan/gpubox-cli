"""D1 (M2b): gpubox never reads or passes a Hugging Face token, so huggingface_hub always sends the person's own login.
src/gpubox names the token's variables and huggingface_hub's get_token only in the lines below (a fix, a docstring
and the container lint's forbid list), and no call in it passes `token=` or `use_auth_token=`, calls `login`, or
passes `**kwargs` to a Hub client call. This reads the source only; the token test
(tests/integration/hub/test_gated_deploy_hub.py) reads what a deploy writes, but not the AWS request bodies or the S3
manifest, which its RecordsTarget stand-in replaces."""

import ast
import re
import string
from pathlib import Path

from tests.harness.helpers import leaks

SRC = Path(__file__).resolve().parents[2] / "src" / "gpubox"
NAMES = re.compile(r"HF_TOKEN|HUGGING_FACE_HUB_TOKEN|get_token")
KNOWN = {
    ("detect/hub.py", 'AUTH_FIX = "check HF_TOKEN (the Hub refuses an invalid token); unset it for a public model"'),
    (
        "detect/hub.py",
        '"""Read with the login huggingface_hub finds: HF_TOKEN, then `hf auth login`\'s file; gpubox passes no token. A',
    ),
    (
        "targets/sagemaker/engine_env.py",
        'r"|\\w*API_KEY|\\w*HF_TOKEN|HF_API_TOKEN|HUGGING_FACE_HUB_TOKEN|TRUST_REMOTE_CODE"',
    ),
    (
        "targets/sagemaker/engine_env.py",
        "# entrypoint exports SM_VLLM_HF_TOKEN and SM_VLLM_API_KEY under the names vLLM and the Hub read natively, so a",
    ),
}


# Calls whose `token` is no Hub token: eks-auth trades a Kubernetes ServiceAccount's (pod_role.PodRoles.ready)
NOT_HUB = ("assume_role_for_pod_identity",)


def token_calls(source: str) -> list[int]:
    """The line of every call that passes a `token=` or `use_auth_token=` keyword, calls `login` (huggingface_hub's
    login stores a token), or passes `**kwargs` (which can carry a token unseen) to a callee named with `Hf`, `hf_` or
    `snapshot`. NOT_HUB's callees are AWS's, whose token is no Hub token."""
    out = []
    for n in ast.walk(ast.parse(source)):
        if isinstance(n, ast.Call) and ast.unparse(n.func).split(".")[-1] not in NOT_HUB:
            callee, keys = ast.unparse(n.func), {k.arg for k in n.keywords}
            hub = any(s in callee for s in ("Hf", "hf_", "snapshot"))
            if keys & {"token", "use_auth_token"} or callee.split(".")[-1].endswith("login") or (None in keys and hub):
                out.append(n.lineno)
    return sorted(out)


def test_src_names_a_token_only_where_known_and_passes_none():
    files = {p.relative_to(SRC).as_posix(): p for p in SRC.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    text = {f: p.read_text(encoding="utf-8", errors="ignore") for f, p in files.items()}
    assert {(f, x.strip()) for f, t in text.items() for x in t.splitlines() if NAMES.search(x)} == KNOWN
    assert [(f, n) for f, t in text.items() if f.endswith(".py") for n in token_calls(t)] == []
    assert token_calls("hf_hub_download(r, f, token=t)\nHfApi(token=t)\nsnapshot_download(r, token=t)\n") == [1, 2, 3]
    plants = (
        "login()\nhuggingface_hub.login(t)\nmodel_info(r, use_auth_token=t)\nHfApi(**kw)\n"
        "huggingface_hub.hf_hub_download(r, f, **kw)\napi.snapshot_download(r, **kw)\nprint(**kw)\nlogout()\n"
    )
    assert token_calls(plants) == [1, 2, 3, 4, 5, 6]  # not print's **kwargs, nor another call


def test_the_token_scan_reports_a_planted_token_and_each_end_of_it():
    """The positive control of the token test's scan (tests.harness.helpers.leaks): a planted token value (made here, never a
    real one), its first 12 characters and its last 12, each at its place and byte offset, and a clean place not."""
    token = "hf_" + string.ascii_letters[:34]
    seen = {
        "whole": b"xxxxx" + token.encode(),
        "head": b"yyyyyyy" + token[:12].encode() + b"z",
        "tail": b"abc" + token[-12:].encode(),
        "clean": b"no token here",
    }
    assert leaks(seen, token) == [("head", 7), ("tail", 3), ("whole", 5), ("whole", 5 + len(token) - 12)]
