"""Closed, strictly validated primitives for the System-One Calibrated Decision Engine."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.llm.clients.spend_context import SpendRequest

DISTRIBUTION_SUM_TOLERANCE = 1e-3


def _require_finite_prob(value: float, field_name: str = "prob") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number")
    f = float(value)
    if math.isnan(f) or math.isinf(f) or f < 0.0 or f > 1.0:
        raise ValueError(f"{field_name} must be finite in [0.0, 1.0], got {value!r}")
    return f


class NoulOutcome(BaseModel):
    """Binary judgment with calibrated probability strictly in [0.0, 1.0]."""

    model_config = ConfigDict(extra="forbid")
    kind: Literal["noul"] = "noul"
    prob: float

    @field_validator("prob", mode="before")
    @classmethod
    def _validate_prob(cls, value: Any) -> float:
        return _require_finite_prob(value, "prob")


class ChoiceOutcome(BaseModel):
    """Closed enum classification with calibrated probability distribution."""

    model_config = ConfigDict(extra="forbid")
    kind: Literal["choice"] = "choice"
    selected: str = Field(min_length=1, max_length=64)
    confidence: float
    distribution: dict[str, float] = Field(min_length=2)

    @field_validator("confidence", mode="before")
    @classmethod
    def _validate_confidence(cls, value: Any) -> float:
        return _require_finite_prob(value, "confidence")

    @field_validator("distribution", mode="before")
    @classmethod
    def _validate_distribution(cls, value: Any) -> dict[str, float]:
        if not isinstance(value, dict) or len(value) < 2:
            raise ValueError("distribution must be a dict with at least 2 options")
        cleaned: dict[str, float] = {}
        for k, v in value.items():
            if not isinstance(k, str) or not k.strip():
                raise ValueError("distribution keys must be non-empty strings")
            cleaned[k] = _require_finite_prob(v, f"distribution[{k}]")
        total = sum(cleaned.values())
        if abs(total - 1.0) > DISTRIBUTION_SUM_TOLERANCE:
            raise ValueError(f"distribution probabilities must sum to 1.0 (±1e-3), got {total:.6f}")
        return cleaned

    @model_validator(mode="after")
    def _validate_selected_in_distribution(self) -> ChoiceOutcome:
        if self.selected not in self.distribution:
            raise ValueError(f"selected option {self.selected!r} not present in distribution")
        return self


class ScoreOutcome(BaseModel):
    """Closed 2..10 level rubric with calibrated level probability distribution."""

    model_config = ConfigDict(extra="forbid")
    kind: Literal["score"] = "score"
    weighted_score: float
    min_level: int = Field(ge=0, le=10)
    max_level: int = Field(ge=1, le=10)
    distribution: dict[str, float] = Field(min_length=2, max_length=10)

    @field_validator("distribution", mode="before")
    @classmethod
    def _validate_distribution(cls, value: Any) -> dict[str, float]:
        if not isinstance(value, dict) or not (2 <= len(value) <= 10):
            raise ValueError("score distribution must have 2..10 levels")
        cleaned: dict[str, float] = {}
        for k, v in value.items():
            cleaned[str(k)] = _require_finite_prob(v, f"distribution[{k}]")
        total = sum(cleaned.values())
        if abs(total - 1.0) > DISTRIBUTION_SUM_TOLERANCE:
            raise ValueError(f"score distribution must sum to 1.0 (±1e-3), got {total:.6f}")
        return cleaned

    @model_validator(mode="after")
    def _validate_bounds(self) -> ScoreOutcome:
        if self.max_level <= self.min_level:
            raise ValueError("max_level must be > min_level")
        level_count = self.max_level - self.min_level + 1
        if not (2 <= level_count <= 10):
            raise ValueError("rubric must have 2..10 levels")
        if math.isnan(self.weighted_score) or math.isinf(self.weighted_score):
            raise ValueError("weighted_score must be finite")
        if self.weighted_score < self.min_level or self.weighted_score > self.max_level:
            raise ValueError(
                f"weighted_score {self.weighted_score} outside [{self.min_level}, {self.max_level}]"
            )
        return self


PrimitiveOutcome = NoulOutcome | ChoiceOutcome | ScoreOutcome


class DecisionItemInput(BaseModel):
    model_config = ConfigDict(extra="allow")
    subject_id: str | None = Field(default=None, max_length=128)


class DecisionItemResult(BaseModel):
    subject_id: str | None = None
    task_key: str
    task_version: str
    backend_provider: str
    backend_model: str
    cached: bool = False
    outcomes: dict[str, PrimitiveOutcome]
    primary_label: str
    primary_prob: float
    escalate_s2: bool = False
    escalation_reason: str | None = None
    avoided_cost_usd: float = 0.0


class DecisionEvaluateRequest(SpendRequest):
    task_key: str = Field(min_length=1, max_length=64)
    items: list[dict[str, Any]] = Field(..., min_length=1, max_length=50)


class DecisionEvaluateResponse(BaseModel):
    task_key: str
    mode: str
    results: list[DecisionItemResult]
