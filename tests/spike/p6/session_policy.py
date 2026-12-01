# tests/spike/p6/session_policy.py
"""The per-deployment operator session policy of P6 design 3.4, as S8 tests it (T2) before gpubox has it.

One correction to the design: `*/gpubox-<dep>-????????` also names a sibling deployment `<dep>-x-<6 hex>`, whose
suffix is exactly '-' plus 8 characters (ids.py:13 lets a slug hold '-'). So by default ("explicit") the 8-character
wildcard is only on model/ and endpoint-config/, whose suffix is hash8, and endpoint/ and inference-component/ are
exact. `variant="wildcard"` is the design's text, kept only so S8 records the hole. Task 9's
gpubox.targets.sagemaker.session_policy.build must return exactly the default text."""

from __future__ import annotations

import json

SECOND = [
    "sagemaker:List*",
    "sagemaker:Describe*",
    "application-autoscaling:*",
    "cloudwatch:PutMetricAlarm",
    "cloudwatch:DeleteAlarms",
    "cloudwatch:DescribeAlarms",
    "sagemaker:UpdateInferenceComponentRuntimeConfig",
    "tag:GetResources",
    "logs:DescribeLogGroups",
    "servicequotas:GetServiceQuota",
]


def session_policy(dep: str, *, bucket: str, account: str, region: str, variant: str = "explicit") -> str:
    sm = f"arn:aws:sagemaker:{region}:{account}"
    if variant == "explicit":
        names = [
            f"{sm}:endpoint/gpubox-{dep}",
            f"{sm}:inference-component/gpubox-{dep}",
            f"{sm}:model/gpubox-{dep}-????????",
            f"{sm}:endpoint-config/gpubox-{dep}-????????",
        ]
    elif variant == "wildcard":
        names = [f"{sm}:*/gpubox-{dep}", f"{sm}:*/gpubox-{dep}-????????"]
    else:
        raise ValueError(f"unknown variant {variant!r}")
    logs = f"arn:aws:logs:{region}:{account}:log-group:/aws/sagemaker/*/gpubox-{dep}"
    first = [
        *names,
        f"arn:aws:cloudwatch:{region}:{account}:alarm:gpubox-{dep}-wake-alarm",
        logs,
        f"{logs}:*",
        f"arn:aws:s3:::{bucket}",
        f"arn:aws:s3:::{bucket}/weights/*",
        f"arn:aws:s3:::{bucket}/bundles/*",
        f"arn:aws:s3:::{bucket}/leases/*",
        f"arn:aws:iam::{account}:role/gpubox-runtime",
        f"arn:aws:iam::{account}:role/aws-service-role/sagemaker.application-autoscaling.amazonaws.com/*",
    ]
    doc = {
        "Version": "2012-10-17",
        "Statement": [
            {"Effect": "Allow", "Action": "*", "Resource": first},
            {"Effect": "Allow", "Action": SECOND, "Resource": "*"},
        ],
    }
    return json.dumps(doc, separators=(",", ":"))
