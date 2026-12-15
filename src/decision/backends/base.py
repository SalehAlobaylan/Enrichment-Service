"""Abstract interface for swappable System-One decision backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from src.decision.schemas import PrimitiveOutcome
from src.decision.tasks.registry import DecisionTaskSpec


class DecisionOutputInvalidError(ValueError):
    """Raised when a backend returns malformed, out-of-range, or uncalibrated output."""

    def __init__(self, reason: str, message: str) -> None:
        self.reason = reason
        super().__init__(message)


@dataclass
class BackendEvaluationResult:
    provider: str
    model: str
    outcomes: dict[str, PrimitiveOutcome]
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    raw_meta: dict[str, Any] = field(default_factory=dict)


class DecisionBackend(ABC):
    provider: str
    model: str

    @abstractmethod
    async def evaluate(
        self,
        task: DecisionTaskSpec,
        normalized_state: dict[str, Any],
    ) -> BackendEvaluationResult:
        """Evaluate one normalized item against a registered Wahb decision task."""
