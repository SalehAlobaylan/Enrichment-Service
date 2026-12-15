"""System-One Calibrated DecisionClient with caching, spend governance, and CMS write-back."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from src.common.middleware.error_handler import BudgetCappedError
from src.common.utils.logging import get_logger
from src.common.utils.metrics import (
    decision_cache_hits_total,
    decision_requests_total,
    decision_s2_escalations_total,
)
from src.common.workload_admission import WorkloadAdmission
from src.decision.backends.base import (
    BackendEvaluationResult,
    DecisionBackend,
    DecisionOutputInvalidError,
)
from src.decision.normalize import CACHE_TTL_SEC, decision_cache_key, normalize_state
from src.decision.schemas import ChoiceOutcome, DecisionItemResult, NoulOutcome, ScoreOutcome
from src.decision.tasks.registry import DecisionTaskSpec, get_task_spec
from src.llm.clients.spend_context import SpendAllowanceCache, SpendContext

logger = get_logger(__name__)

POLICY_CACHE_TTL_SEC = 30.0


@dataclass(frozen=True)
class TaskPolicy:
    task_key: str
    mode: str = "disabled"  # disabled | shadow | active
    backend_preference: str = "monid_jev"  # monid_jev | structured_llm
    s2_cascade_low_p: float = 0.35
    s2_cascade_high_p: float = 0.75


def _should_escalate(
    task: DecisionTaskSpec,
    outcomes: dict[str, NoulOutcome | ChoiceOutcome | ScoreOutcome],
    low_p: float,
    high_p: float,
) -> tuple[bool, str | None]:
    """Determine if any probability falls inside the borderline System-Two cascade band."""
    if task.task_key == "media_suitability_v1":
        choice = outcomes["suitability"]
        if isinstance(choice, ChoiceOutcome) and choice.confidence < 0.65:
            return True, f"low_confidence({choice.confidence:.2f})"
        return False, None

    if task.task_key == "studio_chapter_clearance_v1":
        for name in ("duration_ok", "no_sponsor_overlap", "coherent_start", "coherent_end"):
            noul = outcomes[name]
            if isinstance(noul, NoulOutcome) and low_p <= noul.prob <= high_p:
                return True, f"borderline_{name}({noul.prob:.2f})"
        return False, None

    if task.task_key == "account_class_v1":
        choice = outcomes["account_class"]
        if isinstance(choice, ChoiceOutcome) and low_p <= choice.confidence <= high_p:
            return True, f"borderline_account_class({choice.confidence:.2f})"
        return False, None

    # Generic check on primary probability
    _, prob = task.extract_primary(outcomes)
    if low_p <= prob <= high_p:
        return True, f"borderline_primary({prob:.2f})"
    return False, None


class DecisionClient:
    """Provider-agnostic System-One decision orchestrator."""

    def __init__(
        self,
        *,
        primary_backend: DecisionBackend | None = None,
        fallback_backend: DecisionBackend | None = None,
        cms_client: Any = None,
        redis_cache: Any = None,
        spend_meter: Any = None,
        allowance_cache: SpendAllowanceCache | None = None,
        workload_admission: WorkloadAdmission | None = None,
    ) -> None:
        self._primary = primary_backend
        self._fallback = fallback_backend
        self._cms = cms_client
        self._redis = redis_cache
        self._spend_meter = spend_meter
        self._allowance = allowance_cache
        self._admission = workload_admission or WorkloadAdmission()
        self._policy_cache: dict[str, tuple[float, dict[str, TaskPolicy]]] = {}

    async def get_task_policy(self, tenant_id: str, task_key: str) -> TaskPolicy:
        get_task_spec(task_key)  # fail fast on unregistered task
        now = time.monotonic()
        cached = self._policy_cache.get(tenant_id)
        if cached and now - cached[0] < POLICY_CACHE_TTL_SEC:
            return cached[1].get(task_key, TaskPolicy(task_key=task_key))
        if self._cms is None:
            return TaskPolicy(task_key=task_key)
        try:
            raw = await self._cms.get_decision_policies(tenant_id)
            parsed: dict[str, TaskPolicy] = {}
            for key, item in raw.items():
                parsed[key] = TaskPolicy(
                    task_key=key,
                    mode=str(item.get("mode") or "disabled"),
                    backend_preference=str(item.get("backend_preference") or "monid_jev"),
                    s2_cascade_low_p=float(item.get("s2_cascade_low_p", 0.35)),
                    s2_cascade_high_p=float(item.get("s2_cascade_high_p", 0.75)),
                )
            self._policy_cache[tenant_id] = (now, parsed)
            return parsed.get(task_key, TaskPolicy(task_key=task_key))
        except Exception as exc:  # noqa: BLE001
            logger.debug("decision_policy_fetch_failed", tenant_id=tenant_id, error=str(exc))
            return TaskPolicy(task_key=task_key)

    def _select_backends(self, policy: TaskPolicy) -> list[DecisionBackend]:
        ordered: list[DecisionBackend] = []
        if policy.backend_preference == "structured_llm":
            if self._fallback is not None:
                ordered.append(self._fallback)
            if self._primary is not None and getattr(self._primary, "is_configured", True):
                ordered.append(self._primary)
        else:
            if self._primary is not None and getattr(self._primary, "is_configured", True):
                ordered.append(self._primary)
            if self._fallback is not None:
                ordered.append(self._fallback)
        return ordered

    async def _cache_get(self, key: str) -> dict[str, Any] | None:
        if self._redis is None:
            return None
        try:
            raw = await self._redis.get(key)
            if not raw:
                return None
            return json.loads(raw)
        except Exception:
            return None

    async def _cache_set(self, key: str, value: dict[str, Any]) -> None:
        if self._redis is None:
            return
        try:
            await self._redis.set(key, json.dumps(value, ensure_ascii=False), ex=CACHE_TTL_SEC)
        except Exception:
            return

    def _emit_spend(
        self,
        *,
        task: DecisionTaskSpec,
        context: SpendContext,
        provider: str,
        model: str,
        cached: bool,
        input_tokens: int,
        output_tokens: int,
        avoided_cost_usd: float,
    ) -> None:
        if self._spend_meter is None:
            return
        self._spend_meter.enqueue(
            {
                "event_id": str(uuid4()),
                "tenant_id": context.tenant_id,
                "spend_class": "decision_s1",
                "operation": task.task_key,
                "provider": provider,
                "model": model,
                "cached": cached,
                "avoided_cost_estimated": round(max(0.0, avoided_cost_usd), 8),
                "trigger_source": context.trigger_source,
                "system_run_id": context.system_run_id or "",
                "human_actor_id": context.human_actor_id or "",
                "source_service": "enrichment",
                "units": {
                    "input_tokens": max(0, int(input_tokens)),
                    "output_tokens": max(0, int(output_tokens)),
                    "items": 1,
                },
            }
        )

    async def evaluate_one(
        self,
        task_key: str,
        raw_state: dict[str, Any],
        spend_context: SpendContext | None = None,
        *,
        policy_override: TaskPolicy | None = None,
        record_observation: bool = True,
    ) -> DecisionItemResult:
        task = get_task_spec(task_key)
        ctx = spend_context or SpendContext()
        policy = policy_override or await self.get_task_policy(ctx.tenant_id, task_key)
        subject_id = str(raw_state.get("subject_id") or "").strip() or None
        normalized = normalize_state(raw_state, task.max_state_chars)

        backends = self._select_backends(policy)
        if not backends:
            raise RuntimeError(f"No decision backend available for task {task_key}")

        primary_model = backends[0].model
        cache_key = decision_cache_key(task.task_key, task.task_version, primary_model, normalized)

        # 1. Cache lookup BEFORE spend allowance so cached hits still work under budget cap!
        cached_entry = await self._cache_get(cache_key)
        if cached_entry is not None:
            try:
                outcomes = task.validate_outcomes(cached_entry.get("outcomes", {}))
                primary_label, primary_prob = task.extract_primary(outcomes)
                escalate, esc_reason = _should_escalate(
                    task, outcomes, policy.s2_cascade_low_p, policy.s2_cascade_high_p
                )
                provider = str(cached_entry.get("provider") or backends[0].provider)
                model = str(cached_entry.get("model") or primary_model)
                avoided = task.estimated_s2_cost_usd if not escalate else 0.0
                decision_cache_hits_total.labels(task_key=task.task_key, backend=provider).inc()
                decision_requests_total.labels(
                    task_key=task.task_key, backend=provider, outcome="cache_hit"
                ).inc()
                self._emit_spend(
                    task=task,
                    context=ctx,
                    provider=provider,
                    model=model,
                    cached=True,
                    input_tokens=0,
                    output_tokens=0,
                    avoided_cost_usd=avoided,
                )
                return DecisionItemResult(
                    subject_id=subject_id,
                    task_key=task.task_key,
                    task_version=task.task_version,
                    backend_provider=provider,
                    backend_model=model,
                    cached=True,
                    outcomes=outcomes,
                    primary_label=primary_label,
                    primary_prob=primary_prob,
                    escalate_s2=escalate,
                    escalation_reason=esc_reason,
                    avoided_cost_usd=avoided,
                )
            except Exception:
                # Stale/invalid cache payload -> fall through to live evaluation
                pass

        # 2. Enforce CMS AI spend allowance on uncached paid evaluations
        if self._allowance is not None:
            await self._allowance.authorize(ctx, spend_class="decision_s1")

        # 3. Execute under dedicated decision_s1 admission class (concurrency 8)
        last_exc: Exception | None = None
        eval_result: BackendEvaluationResult | None = None
        async with self._admission.acquire("decision_s1"):
            for backend in backends:
                try:
                    eval_result = await backend.evaluate(task, normalized)
                    break
                except BudgetCappedError:
                    raise
                except DecisionOutputInvalidError as exc:
                    decision_requests_total.labels(
                        task_key=task.task_key, backend=backend.provider, outcome="invalid_output"
                    ).inc()
                    last_exc = exc
                    continue
                except Exception as exc:  # noqa: BLE001
                    decision_requests_total.labels(
                        task_key=task.task_key, backend=backend.provider, outcome="error"
                    ).inc()
                    last_exc = exc
                    continue

        if eval_result is None:
            if last_exc is not None:
                raise last_exc
            raise RuntimeError(f"Decision evaluation failed for {task_key}")

        primary_label, primary_prob = task.extract_primary(eval_result.outcomes)
        escalate, esc_reason = _should_escalate(
            task, eval_result.outcomes, policy.s2_cascade_low_p, policy.s2_cascade_high_p
        )
        if escalate and esc_reason:
            decision_s2_escalations_total.labels(
                task_key=task.task_key, reason=esc_reason.split("(")[0]
            ).inc()

        avoided = task.estimated_s2_cost_usd if not escalate else 0.0
        decision_requests_total.labels(
            task_key=task.task_key, backend=eval_result.provider, outcome="ok"
        ).inc()

        # 4. Write content-addressable cache
        serialized_outcomes = {
            k: v.model_dump(mode="json") for k, v in eval_result.outcomes.items()
        }
        await self._cache_set(
            cache_key,
            {
                "provider": eval_result.provider,
                "model": eval_result.model,
                "outcomes": serialized_outcomes,
            },
        )

        # 5. Meter decision_s1 spend event
        self._emit_spend(
            task=task,
            context=ctx,
            provider=eval_result.provider,
            model=eval_result.model,
            cached=False,
            input_tokens=eval_result.input_tokens,
            output_tokens=eval_result.output_tokens,
            avoided_cost_usd=avoided,
        )

        # 6. Emit frozen calibration observation in shadow/active mode when subject_id is present
        if (
            record_observation
            and self._cms is not None
            and subject_id
            and policy.mode in ("shadow", "active")
        ):
            try:
                await self._cms.emit_decision_observations(
                    [
                        {
                            "tenant_id": ctx.tenant_id,
                            "task_key": task.task_key,
                            "task_version": task.task_version,
                            "subject_id": subject_id,
                            "backend_provider": eval_result.provider,
                            "backend_model": eval_result.model,
                            "predicted_label": primary_label,
                            "predicted_prob": primary_prob,
                            "full_outcome": serialized_outcomes,
                        }
                    ]
                )
            except Exception as exc:  # noqa: BLE001
                logger.debug(
                    "decision_observation_emit_failed", task_key=task.task_key, error=str(exc)
                )

        return DecisionItemResult(
            subject_id=subject_id,
            task_key=task.task_key,
            task_version=task.task_version,
            backend_provider=eval_result.provider,
            backend_model=eval_result.model,
            cached=False,
            outcomes=eval_result.outcomes,
            primary_label=primary_label,
            primary_prob=primary_prob,
            escalate_s2=escalate,
            escalation_reason=esc_reason,
            avoided_cost_usd=avoided,
        )

    async def evaluate_batch(
        self,
        task_key: str,
        items: list[dict[str, Any]],
        spend_context: SpendContext | None = None,
        *,
        policy_override: TaskPolicy | None = None,
    ) -> tuple[str, list[DecisionItemResult]]:
        ctx = spend_context or SpendContext()
        policy = policy_override or await self.get_task_policy(ctx.tenant_id, task_key)
        results: list[DecisionItemResult] = []
        for item in items[:50]:
            results.append(
                await self.evaluate_one(
                    task_key,
                    item,
                    ctx,
                    policy_override=policy,
                )
            )
        return policy.mode, results
