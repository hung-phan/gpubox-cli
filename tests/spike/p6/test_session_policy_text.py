# tests/spike/p6/test_session_policy_text.py
"""T0: the S8 session policy text is design 3.4's policy with the explicit-type correction, packed, fits 2,048
characters for the longest deployment ID gpubox allows (31 characters, ids.py:13), and never covers a sibling
deployment whose ID starts with ours. Placeholders only: 123456789012 is AWS's documented example account."""

import fnmatch
import json

from tests.spike.p6.session_policy import session_policy

LONGEST = "a" * 24 + "-0a1b2c"  # a 24-character slug plus -<6 hex>: 31 characters
ACCOUNT = "123456789012"
BUCKET = f"gpubox-{ACCOUNT}-us-east-1"
SM = f"arn:aws:sagemaker:us-east-1:{ACCOUNT}"


def _first(dep: str, **kw) -> list[str]:
    return json.loads(session_policy(dep, bucket=BUCKET, account=ACCOUNT, region="us-east-1", **kw))["Statement"][0][
        "Resource"
    ]


def test_policy_names_exact_resources_and_fits():
    text = session_policy(LONGEST, bucket=BUCKET, account=ACCOUNT, region="us-east-1")
    assert len(text) <= 2048, len(text)
    first, second = json.loads(text)["Statement"]
    assert first["Action"] == "*"
    assert f"{SM}:endpoint/gpubox-{LONGEST}" in first["Resource"]
    assert f"{SM}:inference-component/gpubox-{LONGEST}" in first["Resource"]
    assert f"{SM}:model/gpubox-{LONGEST}-????????" in first["Resource"]
    assert f"{SM}:endpoint-config/gpubox-{LONGEST}-????????" in first["Resource"]
    assert not [r for r in first["Resource"] if r.startswith(SM) and r.endswith("*")]  # never a prefix (3.4, R-X1)
    assert f"arn:aws:s3:::{BUCKET}/leases/*" in first["Resource"]
    assert "application-autoscaling:*" in second["Action"] and second["Resource"] == "*"
    assert " " not in text  # packed


def test_a_sibling_whose_id_starts_with_ours_is_never_named():
    """B = <A>-x-d4e5f6 is a valid ID, and '-x-d4e5f6' is '-' plus 8 characters: the design's wildcard variant covers
    B's endpoint and IC (the hole S8 records), the default doesn't. IAM's `?` and `*` match like fnmatch's here.

    Each kind is checked against the names gpubox gives it (ids.py:53-66): an endpoint and an IC are `gpubox-<B>`, a
    Model and an endpoint config always `gpubox-<B>-<hash8>`. The bare `model/gpubox-<B>` does match A's 8-character
    wildcard, but gpubox never gives a Model or a config that name, so it's pinned below as the known residual."""
    a = "chat-a1b2c3"
    b = f"{a}-x-d4e5f6"
    hashed = f"gpubox-{b}-0a1b2c3d"
    for kind, names in (
        ("endpoint", (f"gpubox-{b}", hashed)),
        ("inference-component", (f"gpubox-{b}", hashed)),
        ("model", (hashed,)),
        ("endpoint-config", (hashed,)),
    ):
        for name in names:
            arn = f"{SM}:{kind}/{name}"
            assert not [p for p in _first(a) if fnmatch.fnmatchcase(arn, p)], arn
    assert [p for p in _first(a, variant="wildcard") if fnmatch.fnmatchcase(f"{SM}:endpoint/gpubox-{b}", p)]
    assert [p for p in _first(a) if fnmatch.fnmatchcase(f"{SM}:model/gpubox-{a}-0a1b2c3d", p)]  # A's own hash8 names
    for kind in ("model", "endpoint-config"):  # the residual: a name gpubox never gives a Model or a config
        assert [p for p in _first(a) if fnmatch.fnmatchcase(f"{SM}:{kind}/gpubox-{b}", p)]
