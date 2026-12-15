"""Monid TypeSafe Jev System-One backend (POST ${MONID_BASE_URL}/v1/run)."""

from __future__ import annotations

from typing import Any

import httpx

from src.common.utils.metrics import decision_output_invalid_total
from src.decision.backends.base import (
    BackendEvaluationResult,
    DecisionBackend,
    DecisionOutputInvalidError,
)
from src.decision.tasks.registry import DecisionTaskSpec

MONID_TYPESAFE_PROVIDER = "monid_typesafe"
MONID_JEV_PROVIDER_ID = "typesafe"
MONID_JEV_ENDPOINT_ID = "/systemone"


def _convert_typesafe_answers(
    task: DecisionTaskSpec,
    answers: dict[str, Any],
) -> dict[str, Any]:
    converted: dict[str, Any] = {}
    for spec in task.primitives:
        ans = answers.get(spec.name)
        if not isinstance(ans, dict):
            continue
        if spec.kind == "noul":
            prob = ans.get("noul") if "noul" in ans else ans.get("prob")
            converted[spec.name] = {"kind": "noul", "prob": prob}
        elif spec.kind == "choice":
            converted[spec.name] = {
                "kind": "choice",
                "selected": ans.get("choice") or ans.get("selected"),
                "confidence": ans.get("confidence"),
                "distribution": ans.get("probabilities") or ans.get("distribution"),
            }
        elif spec.kind == "score":
            converted[spec.name] = {
                "kind": "score",
                "weighted_score": ans.get("score") or ans.get("weighted_score"),
                "min_level": spec.min_level,
                "max_level": spec.max_level,
                "distribution": ans.get("probabilities") or ans.get("distribution"),
            }
    return converted


class MonidJevBackend(DecisionBackend):
    """Transport adapter for Monid TypeSafe Jev (`/systemone`).

    Injects MONID_API_KEY strictly at the HTTP transport boundary and validates
    every returned probability/distribution through the closed task schema.
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.monid.ai",
        model: str = "jev-latest",
        timeout_sec: float = 10.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = (api_key or "").strip()
        self._base_url = (base_url or "https://api.monid.ai").rstrip("/")
        self.provider = MONID_TYPESAFE_PROVIDER
        self.model = model or "jev-latest"
        self._timeout = timeout_sec
        self._client = http_client

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key)

    async def evaluate(
        self,
        task: DecisionTaskSpec,
        normalized_state: dict[str, Any],
    ) -> BackendEvaluationResult:
        if not self._api_key:
            raise RuntimeError("MONID_API_KEY is not configured")

        questions: dict[str, Any] = {}
        for p in task.primitives:
            if p.kind == "noul":
                questions[p.name] = {"type": "noul", "instructions": p.prompt}
            elif p.kind == "choice":
                questions[p.name] = {
                    "type": "choice",
                    "instructions": p.prompt,
                    "criteria": dict.fromkeys(p.options),
                }
            elif p.kind == "score":
                questions[p.name] = {
                    "type": "score",
                    "instructions": p.prompt,
                    "criteria": [
                        f"Level {lv}" for lv in range(p.min_level, p.max_level + 1)
                    ],
                }

        body = {
            "provider": MONID_JEV_PROVIDER_ID,
            "endpoint": MONID_JEV_ENDPOINT_ID,
            "maxCost": 0.005,
            "input": {
                "body": {
                    "model": self.model,
                    "state": normalized_state,
                    "questions": questions,
                }
            },
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        if self._client is not None:
            resp = await self._client.post(
                f"{self._base_url}/v1/run", json=body, headers=headers, timeout=self._timeout
            )
        else:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                resp = await client.post(f"{self._base_url}/v1/run", json=body, headers=headers)

        if resp.status_code >= 400:
            raise RuntimeError(f"Monid Jev HTTP {resp.status_code}")

        try:
            payload = resp.json()
        except Exception as exc:
            decision_output_invalid_total.labels(
                task_key=task.task_key, reason="malformed_json"
            ).inc()
            raise DecisionOutputInvalidError(
                "malformed_json", "Monid Jev returned non-JSON body"
            ) from exc

        raw_outcomes = payload.get("outcomes") if isinstance(payload, dict) else None
        output_block = (
            payload.get("output")
            if isinstance(payload, dict) and isinstance(payload.get("output"), dict)
            else None
        )
        if raw_outcomes is None and output_block and isinstance(output_block.get("answers"), dict):
            raw_outcomes = _convert_typesafe_answers(task, output_block["answers"])
        if (
            raw_outcomes is None
            and isinstance(payload, dict)
            and isinstance(payload.get("data"), dict)
        ):
            raw_outcomes = payload["data"].get("outcomes")

        try:
            validated = task.validate_outcomes(raw_outcomes)  # type: ignore[arg-type]
        except Exception as exc:
            decision_output_invalid_total.labels(
                task_key=task.task_key, reason="invalid_schema"
            ).inc()
            raise DecisionOutputInvalidError("invalid_schema", str(exc)) from exc

        usage: dict[str, Any] = {}
        if output_block and isinstance(output_block.get("usage"), dict):
            usage = output_block["usage"]
        elif isinstance(payload, dict) and isinstance(payload.get("usage"), dict):
            usage = payload["usage"]

        in_tokens = int(usage.get("input_tokens") or 0)
        out_tokens = int(usage.get("output_tokens") or 0)
        reported_cost_usd: float | None = None
        if isinstance(payload, dict) and isinstance(payload.get("billing"), dict):
            rc = payload["billing"].get("reportedCost")
            if isinstance(rc, dict) and rc.get("value") is not None:
                val = float(rc["value"])
                unit = str(rc.get("unit") or "").upper()
                reported_cost_usd = val / 1_000_000.0 if unit == "MICRO_DOLLAR" else val

        cost_usd = (
            reported_cost_usd
            if reported_cost_usd is not None
            else float(usage.get("cost_usd") or ((in_tokens + out_tokens) / 1_000_000.0 * 0.042))
        )
        resolved_model = (
            str(output_block.get("model"))
            if output_block and output_block.get("model")
            else self.model
        )
        return BackendEvaluationResult(
            provider=self.provider,
            model=resolved_model,
            outcomes=validated,
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            cost_usd=cost_usd,
        )
