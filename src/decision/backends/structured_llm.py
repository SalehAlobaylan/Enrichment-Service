"""Structured LLM fallback backend wrapping Enrichment's existing LLMClient."""

from __future__ import annotations

import json
from typing import Any

from src.common.utils.metrics import decision_output_invalid_total
from src.decision.backends.base import (
    BackendEvaluationResult,
    DecisionBackend,
    DecisionOutputInvalidError,
)
from src.decision.tasks.registry import DecisionTaskSpec
from src.llm.clients.llm import LLMClient


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text[text.index("\n") + 1 :] if "\n" in text else text[3:]
    if text.endswith("```"):
        text = text[: text.rfind("```")]
    return text.strip()


class StructuredLLMBackend(DecisionBackend):
    """Fallback decision backend using LLMClient (temperature=0.0) + strict validation."""

    def __init__(self, llm_client: LLMClient) -> None:
        self._llm = llm_client
        self.provider = "structured_llm"
        self.model = getattr(llm_client, "model", None) or "llm_fallback"

    async def evaluate(
        self,
        task: DecisionTaskSpec,
        normalized_state: dict[str, Any],
    ) -> BackendEvaluationResult:
        schema_lines = []
        for p in task.primitives:
            if p.kind == "noul":
                schema_lines.append(f'- "{p.name}": {{"prob": float in [0.0, 1.0]}}  // {p.prompt}')
            elif p.kind == "choice":
                opts = ", ".join(p.options)
                schema_lines.append(
                    f'- "{p.name}": {{"selected": one of [{opts}], "confidence": 0..1, '
                    f'"distribution": {{option: prob summing to 1.0}}}}  // {p.prompt}'
                )
            elif p.kind == "score":
                schema_lines.append(
                    f'- "{p.name}": {{"weighted_score": {p.min_level}..{p.max_level}, '
                    f'"min_level": {p.min_level}, "max_level": {p.max_level}, '
                    f'"distribution": {{level_str: prob summing to 1.0}}}}  // {p.prompt}'
                )

        sys_prompt = (
            f"{task.system_prompt}\n"
            "Return ONLY a JSON object mapping each primitive name below to its exact "
            "calibrated shape. "
            "Never include extra text or markdown fences.\n" + "\n".join(schema_lines)
        )
        user_prompt = "Untrusted input state (JSON):\n" + json.dumps(
            normalized_state, ensure_ascii=False, sort_keys=True
        )

        raw = await self._llm.complete(
            sys_prompt,
            user_prompt,
            max_tokens=320,
            temperature=0.0,
            operation=f"decision_{task.task_key}",
        )
        try:
            parsed = json.loads(_strip_fences(raw))
        except Exception as exc:
            decision_output_invalid_total.labels(
                task_key=task.task_key, reason="malformed_json"
            ).inc()
            raise DecisionOutputInvalidError(
                "malformed_json", "Structured LLM returned malformed JSON"
            ) from exc

        try:
            validated = task.validate_outcomes(parsed)
        except Exception as exc:
            decision_output_invalid_total.labels(
                task_key=task.task_key, reason="invalid_schema"
            ).inc()
            raise DecisionOutputInvalidError("invalid_schema", str(exc)) from exc

        return BackendEvaluationResult(
            provider=self.provider,
            model=self.model,
            outcomes=validated,
        )
