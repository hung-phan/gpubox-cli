"""What a target adds to the card (CardRows): its part of the cost and its own notes. card/ names no target: the
targets registry supplies a plan's rows (targets.card_rows, by the plan's target)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class TargetCost:
    """A target's part of the card's cost (CardRows.cost): the copies its plan sets and the instances they take, the
    warm window it puts, its [models] rows, and `lines`, its own cost lines in place of the copies and the window (a
    gpubox-made cluster's; None for every other target)."""

    copies: tuple[int, int] = (0, 1)
    instances: tuple[int, int] = (0, 1)
    gpu: bool = False
    window_s: float | None = None
    windowed: bool = False
    models: tuple[tuple[str, str], ...] = ()
    lines: tuple[str, ...] | None = None


class CardRows(Protocol):
    """A target's card rows. `reply_cap_s`: its reply cap for one call, which the TEI line compares with;
    `idle_minutes`: how long a copy goes without calls before it scales in, when the plan sets no idle_after."""

    reply_cap_s: int
    idle_minutes: int

    def cost(self, p: dict, reqs: list) -> TargetCost:
        """The target's part of the cost line of plan doc `p`, whose requests are `reqs`."""

    def extra_lines(self, p: dict) -> list[str]:
        """The target's notes after the benchmark's, before the smoke request's, each escaped already."""
