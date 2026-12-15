import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import ValidationError

from src.operator.schemas import CONTRACT_VERSION, OperatorReasonRequest
from src.operator.services.reasoning import SYSTEM_PROMPT, OperatorReasoningService


def _base_reason_body() -> dict:
    now = datetime.now(UTC)
    return {
        "schema_version": CONTRACT_VERSION,
        "investigation_id": "inv-plan06",
        "thread_id": "thread-plan06",
        "task_kind": "investigate",
        "language": "en",
        "tier": "fast",
        "admin_message": (
            "Why did youtube.channel_videos return 0 items and what will a sweep cost?"
        ),
        "packet": {
            "schema_version": CONTRACT_VERSION,
            "packet_id": "packet-plan06",
            "fingerprint": "hash",
            "tenant_id": "tenant-a",
            "actor_id": "admin-a",
            "visible_context": {"domain": "ai_economics", "view": "overview"},
            "collection_started_at": now,
            "collection_ended_at": now,
            "completeness": "complete",
            "evidence": [
                {
                    "evidence_id": "ev-1",
                    "authority": "live",
                    "domain": "ai_economics",
                    "adapter_key": "external_providers.adapter_health",
                    "adapter_version": "v1",
                    "tenant_id": "tenant-a",
                    "required_permission": "economics:read",
                    "record_refs": [],
                    "deep_link": "/platform/economics",
                    "observed_at": now,
                    "fetched_at": now,
                    "max_age_seconds": 60,
                    "expires_at": now + timedelta(minutes=1),
                    "content_hash": "hash",
                    "source_version": "1",
                    "availability": "available",
                }
            ],
            "facts": [{"key": "zero_yield_caps", "value": 1, "evidence_ids": ["ev-1"]}],
        },
    }


def test_system_prompt_contains_plan06_cost_and_provenance_guardrails() -> None:
    assert "Never invent or recalculate cost estimates" in SYSTEM_PROMPT
    assert 'estimation_basis is "unavailable"' in SYSTEM_PROMPT
    assert "upstream_confirmed_empty" in SYSTEM_PROMPT
    assert "tier0_degraded_fallback_disabled" in SYSTEM_PROMPT


def test_schema_forbids_unknown_fields_on_cost_estimate_and_provenance() -> None:
    body = _base_reason_body()
    body["cost_estimate"] = {
        "estimation_basis": "unavailable",
        "unavailable_reason": "missing_ai_price_book:llm",
        "estimated_items_affected": 5,
        "unexpected_extra": True,
    }
    with pytest.raises(ValidationError):
        OperatorReasonRequest.model_validate(body)


@pytest.mark.asyncio
async def test_reasoning_passes_redacted_cost_estimate_and_adapter_provenance() -> None:
    body = _base_reason_body()
    body["selected_collectors"] = [
        "external_providers.adapter_health",
        "ai_economics.spend_and_budgets",
    ]
    body["cost_estimate"] = {
        "estimation_basis": "unavailable",
        "unavailable_reason": "missing_ai_price_book:llm token=secret12345",
        "estimated_items_affected": 12,
        "estimated_external_calls": 24,
        "estimated_external_usd": None,
        "estimated_llm_usd": None,
        "estimated_stt_minutes": 0.0,
        "estimated_stt_usd": None,
        "estimated_total_usd": None,
        "budget_utilization_after_pct": None,
        "price_book_as_of": "",
        "estimate_digest": "a" * 64,
    }
    body["adapter_provenance"] = {
        "collector_key": "external_providers.adapter_health",
        "status": "ok",
        "window_hours": 24,
        "entries": [
            {
                "capability": "youtube.channel_videos",
                "adapter_id": "yt-native",
                "tier": 0,
                "provenance_code": "tier0_degraded_fallback_disabled",
                "calls_total": 4,
                "calls_ok": 0,
                "calls_empty": 0,
                "calls_rate_limited": 4,
                "calls_schema_drift": 0,
                "calls_provider_err": 0,
                "calls_budget_blocked": 0,
                "settled_cost_usd": "0.000000000000",
                "ready_items_yielded": 0,
                "deep_link": "/platform/system-health?capability=youtube.channel_videos",
            }
        ],
        "deep_links": ["/platform/economics", "/platform/system-health"],
    }

    llm = AsyncMock()
    llm.for_context = Mock(return_value=llm)
    llm.complete_with_provenance.return_value = SimpleNamespace(
        text=json.dumps(
            {
                "language": "en",
                "task_kind": "investigate",
                "blocks": [
                    {
                        "kind": "conclusion",
                        "text": (
                            "YouTube channel fetch hit rate limits with fallback disabled; "
                            "sweep cost estimate is unavailable."
                        ),
                        "evidence_ids": ["E1"],
                    }
                ],
                "primary_recommendation_id": None,
                "secondary_recommendation_ids": [],
                "action_intent": None,
                "uncertainties": ["Cost estimate is unavailable due to missing price book row."],
            }
        ),
        provider="test-provider",
        model="test-model",
        fallback_used=False,
        cached=False,
    )

    request = OperatorReasonRequest.model_validate(body)
    response = await OperatorReasoningService(llm).reason(request)
    assert response.blocks[0].evidence_ids == ["ev-1"]

    prompt_payload = json.loads(llm.complete_with_provenance.await_args.args[1])
    assert prompt_payload["selected_collectors"] == [
        "external_providers.adapter_health",
        "ai_economics.spend_and_budgets",
    ]
    assert prompt_payload["cost_estimate"]["estimation_basis"] == "unavailable"
    assert prompt_payload["cost_estimate"]["estimated_total_usd"] is None
    assert "[REDACTED_SECRET]" in prompt_payload["cost_estimate"]["unavailable_reason"]
    assert prompt_payload["redactions_applied"] >= 1
    assert (
        prompt_payload["adapter_provenance"]["entries"][0]["provenance_code"]
        == "tier0_degraded_fallback_disabled"
    )
    assert llm.complete_with_provenance.await_args.kwargs["allow_cache"] is False
