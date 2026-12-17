"""Unit tests for Carousel OCR -> Article synthesis & Numeric Fidelity Verifier (Plan 03)."""

from __future__ import annotations

import json
from dataclasses import dataclass

import pytest

from src.llm.schemas.short_form import CarouselArticleRequest, CarouselSlideInput
from src.llm.services.short_form_carousel import (
    ShortFormCarouselService,
    verify_numeric_fidelity,
)


@dataclass
class _FakeCompletion:
    text: str
    provider: str = "openai"
    model: str = "gpt-4o-mini"
    cached: bool = False


class _SequencedLLMClient:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, object]] = []

    async def complete_with_provenance(self, **kwargs):  # type: ignore[no-untyped-def]
        self.calls.append(kwargs)
        text = self._responses.pop(0)
        validate_output = kwargs.get("validate_output")
        if callable(validate_output):
            validate_output(text)
        return _FakeCompletion(text=text)


def test_verify_numeric_fidelity_rejects_hallucinated_percentage() -> None:
    allowed = ["15%", "2026"]
    assert verify_numeric_fidelity("نمو بنسبة 15% خلال عام 2026", allowed) is True
    assert verify_numeric_fidelity("نمو بنسبة ١٥٪ خلال عام ٢٠٢٦", allowed) is True
    # Hallucinated 42% must be rejected
    assert verify_numeric_fidelity("نمو بنسبة 42% خلال عام 2026", allowed) is False


def test_verify_numeric_fidelity_rejects_invented_percent_on_plain_count() -> None:
    allowed = ["15", "2026"]
    assert verify_numeric_fidelity("15 شركة في 2026", allowed) is True
    assert verify_numeric_fidelity("نمو بنسبة 15% في 2026", allowed) is False


def test_verify_numeric_fidelity_preserves_currency_and_scale_suffix() -> None:
    assert verify_numeric_fidelity("Market reached $4.2B in 2026", ["$4.2B", "2026"]) is True
    # Currency swap ($ -> €) must be rejected
    assert verify_numeric_fidelity("Market reached €4.2B in 2026", ["$4.2B", "2026"]) is False
    # Scale swap (B -> M) must be rejected
    assert verify_numeric_fidelity("Market reached $4.2M in 2026", ["$4.2B", "2026"]) is False
    assert verify_numeric_fidelity("Funding hit 15B", ["15M"]) is False
    assert verify_numeric_fidelity("Funding hit 15M", ["15M"]) is True
    # Arabic scale words
    assert verify_numeric_fidelity("استثمارات بقيمة 350 مليون", ["350 مليون"]) is True
    assert verify_numeric_fidelity("استثمارات بقيمة 350 مليار", ["350 مليون"]) is False


@pytest.mark.asyncio
async def test_carousel_service_succeeds_when_numbers_match() -> None:
    llm = _SequencedLLMClient(
        [
            json.dumps(
                {
                    "language": "ar",
                    "headline": "أبرز 5 أرقام في سوق التقنية السعودي 2026",
                    "sections": [
                        {
                            "heading": "نمو الاستثمار الجريء",
                            "body": "ارتفع الاستثمار الجريء بنسبة 15% ليصل إلى 350 مليون في 2026.",
                            "source_slide_indices": [0, 1],
                        }
                    ],
                    "entities": ["السعودية", "الاستثمار الجريء"],
                },
                ensure_ascii=False,
            )
        ]
    )
    service = ShortFormCarouselService(llm)  # type: ignore[arg-type]
    req = CarouselArticleRequest(
        platform="INSTAGRAM",
        creator_handle="@tech_ksa",
        caption="أبرز 5 أرقام في سوق التقنية السعودي 2026",
        language_hint="ar",
        slides=[
            CarouselSlideInput(
                index=0,
                extracted_text="أبرز 5 أرقام في سوق التقنية السعودي 2026",
                confidence=0.92,
                detected_numbers=["5", "2026"],
            ),
            CarouselSlideInput(
                index=1,
                extracted_text="ارتفع الاستثمار الجريء بنسبة ١٥٪ إلى ٣٥٠ مليون",
                confidence=0.89,
                detected_numbers=["15%", "350"],
            ),
        ],
    )
    res = await service.synthesize(req)
    assert res.numeric_fidelity_passed is True
    assert res.language == "ar"
    assert len(res.sections) == 1
    assert res.sections[0].source_slide_indices == [0, 1]
    assert len(llm.calls) == 1
    assert llm.calls[0]["temperature"] == 0.2


@pytest.mark.asyncio
async def test_carousel_service_retries_at_temp_0_on_hallucinated_number() -> None:
    hallucinated = json.dumps(
        {
            "language": "ar",
            "headline": "نمو السوق التقني 2026",
            "sections": [
                {
                    "heading": "النتائج",
                    "body": "سجل السوق نمواً بنسبة 42% خلال عام 2026.",
                    "source_slide_indices": [0],
                }
            ],
            "entities": ["السعودية"],
        },
        ensure_ascii=False,
    )
    corrected = json.dumps(
        {
            "language": "ar",
            "headline": "نمو السوق التقني 2026",
            "sections": [
                {
                    "heading": "النتائج",
                    "body": "سجل السوق نمواً بنسبة 15% خلال عام 2026.",
                    "source_slide_indices": [0],
                }
            ],
            "entities": ["السعودية"],
        },
        ensure_ascii=False,
    )
    llm = _SequencedLLMClient([hallucinated, corrected])
    service = ShortFormCarouselService(llm)  # type: ignore[arg-type]
    req = CarouselArticleRequest(
        platform="INSTAGRAM",
        creator_handle="tech_ksa",
        caption="ملخص 2026",
        language_hint="ar",
        slides=[
            CarouselSlideInput(
                index=0,
                extracted_text="نمو 15% خلال 2026",
                confidence=0.91,
                detected_numbers=["15%", "2026"],
            )
        ],
    )
    res = await service.synthesize(req)
    assert res.numeric_fidelity_passed is True
    assert "15%" in res.sections[0].body
    assert "42%" not in res.sections[0].body
    assert len(llm.calls) == 2
    assert llm.calls[1]["temperature"] == 0.0
    assert llm.calls[1]["allow_cache"] is False


@pytest.mark.asyncio
async def test_carousel_service_falls_back_to_clean_ocr_blocks_after_two_failures() -> None:
    hallucinated = json.dumps(
        {
            "language": "en",
            "headline": "Market Report 2026",
            "sections": [
                {
                    "heading": "Growth",
                    "body": "Revenue grew 99% in 2026.",
                    "source_slide_indices": [0],
                }
            ],
            "entities": [],
        }
    )
    llm = _SequencedLLMClient([hallucinated, hallucinated])
    service = ShortFormCarouselService(llm)  # type: ignore[arg-type]
    req = CarouselArticleRequest(
        platform="TIKTOK",
        creator_handle="market_brief",
        caption="Market Report 2026",
        language_hint="en",
        slides=[
            CarouselSlideInput(
                index=0,
                extracted_text="Revenue grew 15% in 2026.",
                confidence=0.9,
                detected_numbers=["15%", "2026"],
            ),
            CarouselSlideInput(
                index=1,
                extracted_text="Active users reached 500k.",
                confidence=0.88,
                detected_numbers=["500"],
            ),
        ],
    )
    res = await service.synthesize(req)
    assert res.numeric_fidelity_passed is False
    assert len(res.sections) == 2
    assert "99%" not in res.sections[0].body
    assert "15%" in res.sections[0].body
    assert "500k" in res.sections[1].body
