"""Per-query compute budget for the (future) hierarchical controller.

Bounds the two loops that would otherwise run unbounded: controller sub-
question steps and grounding-failure retries. Single-pass routes ignore it.
Defaults come from pipeline.yaml (controller.*). Decrement-and-check helpers
return False when the budget is exhausted so callers can halt -> abstain.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..config import get_settings


@dataclass
class QueryBudget:
    steps_left: int
    retries_left: int

    @classmethod
    def from_config(cls) -> "QueryBudget":
        s = get_settings()
        return cls(
            steps_left=int(s.p("controller", "max_steps", default=3)),
            retries_left=int(s.p("controller", "max_grounding_retries", default=2)),
        )

    def use_step(self) -> bool:
        """Consume one controller step. False when none remain (halt)."""
        if self.steps_left <= 0:
            return False
        self.steps_left -= 1
        return True

    def use_retry(self) -> bool:
        """Consume one grounding retry. False when none remain (halt)."""
        if self.retries_left <= 0:
            return False
        self.retries_left -= 1
        return True
