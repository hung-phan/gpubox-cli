"""A training run's result text, the same on SageMaker and EKS: its job started, or its job stopped."""

from __future__ import annotations


def training_lines(result: dict) -> list[str] | None:
    """gpubox train's and a training run's stop's lines; None for any other result."""
    dep, command = result["deployment"], result["command"]
    if command == "stop" and "job" in result:  # a training run's (train.stop)
        return [f"{dep}: stop done; its training job is {result['status'] or 'gone'} and bills no more."]
    if command == "train":
        spot = " (spot)" if result["spot"] else ""
        bills = f"; it bills at most ${result['max_usd']}" if result["max_usd"] is not None else ""
        return [
            (
                f"{dep}: training job started on {result['instance_type']}{spot}{bills}. Follow it: gpubox status -d "
                f"{dep}, gpubox logs -d {dep} --follow; gpubox stop -d {dep} stops it."
            )
        ]
    return None
