"""Appends intent/created pairs until killed: python -m tests.unit.ledger_child <path>."""

import sys
from pathlib import Path

from gpubox.ledger import Ledger

DEP = "gliner2-base-v1-3fa9c2"
led = Ledger(Path(sys.argv[1]))
led.append("header", deployment=DEP, target="sagemaker", account="123456789012", region="us-east-1", plan_hash="a" * 64)
i = 0
while True:
    name = f"gpubox-{DEP}-{i:08x}"
    led.append("intent", resource_kind="model", name=name)
    led.append(
        "created", resource_kind="model", name=name, arn=f"arn:aws:sagemaker:us-east-1:123456789012:model/{name}"
    )
    i += 1
