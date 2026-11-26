"""What gpubox approve prints once a Bedrock apply is done (base.ResultView): its deploy and its down."""

from __future__ import annotations


class BedrockView:
    def lines(self, result: dict) -> list[str]:
        dep = result["deployment"]
        if result["command"] == "deploy":  # no copies or instance type
            return [
                (
                    f"{dep} serves {result['model']} on Bedrock (per-token spend, no cap). Try: gpubox invoke -d {dep} "
                    "--data '<openai chat json>', or open gpubox ui; gpubox down removes it."
                )
            ]
        rec = result["receipt"]  # down: tokens, no endpoint hours or upper bound
        tin, tout, usd = rec["input_tokens"], rec["output_tokens"], rec["usd"]
        tokens = f"{tin} input and {tout} output tokens" if tin is not None else "tokens unknown"
        # trial 9: the round-up and the deploy's own test call read as an overstated bill; say both
        cost = (
            f"at most ${usd:.4f} at the plan's rates, rounded up, the deploy's test call included"
            if usd is not None
            else "cost unknown"
        )
        return [
            (
                f"{dep} is down: {len(rec['deleted'])} removed; {tokens}, {cost} (CloudWatch's count; calls in the "
                "last minutes may be missing)."
            ),
            *[f"warning {w['code']}: {w['message']}" for w in rec["warnings"]],
        ]
