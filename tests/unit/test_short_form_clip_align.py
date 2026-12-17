from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.common.auth.service_auth import verify_service_token
from src.llm.routes import short_form as short_form_route
from src.llm.schemas.short_form import ClipAlignWindow, ClipAnchorAlignRequest
from src.llm.services.short_form_clip_align import align_clip_anchor, normalize_align_text

# 10 distinct Arabic podcast episode transcript windows (45s each).
ARABIC_EPISODE_WINDOWS = [
    ClipAlignWindow(
        index=0,
        start_sec=0.0,
        end_sec=45.0,
        text=(
            "أهلاً بكم في حلقة جديدة من بودكاست فنجان، اليوم نناقش مستقبل "
            "الاقتصاد الرقمي في الرياض والمنطقة العربية."
        ),
    ),
    ClipAlignWindow(
        index=1,
        start_sec=45.0,
        end_sec=90.0,
        text=(
            "المشكلة الحقيقية في الشركات الناشئة ليست نقص التمويل بل التوسع "
            "المبكر قبل إثبات حاجة السوق الفعلية للمنتج."
        ),
    ),
    ClipAlignWindow(
        index=2,
        start_sec=90.0,
        end_sec=135.0,
        text=(
            "عندما أطلقنا أول تطبيق للتوصيل عام ألفين وثمانية عشر خسرنا نصف "
            "رأس المال في أول ستة أشهر بسبب التشغيل."
        ),
    ),
    ClipAlignWindow(
        index=3,
        start_sec=135.0,
        end_sec=180.0,
        text=(
            "القراءة اليومية لمدة نصف ساعة تصنع فارقاً تراكمياً هائلاً في "
            "جودة القرارات الإدارية على مدى خمس سنوات."
        ),
    ),
    ClipAlignWindow(
        index=4,
        start_sec=180.0,
        end_sec=225.0,
        text=(
            "الذكاء الاصطناعي لن يستبدل المهندس الفضولي لكنه سيجعل الفرق "
            "الصغيرة تنافس مؤسسات تضم مئات الموظفين."
        ),
    ),
    ClipAlignWindow(
        index=5,
        start_sec=225.0,
        end_sec=270.0,
        text=(
            "أكبر خطأ يقع فيه المؤسسون هو توظيف الأصدقاء في مناصب قيادية "
            "دون وضع مؤشرات أداء واضحة ومحاسبة عادلة."
        ),
    ),
    ClipAlignWindow(
        index=6,
        start_sec=270.0,
        end_sec=315.0,
        text=(
            "السوق السعودي يشهد تحولاً تاريخياً في البنية التحتية السحابية "
            "ومراكز البيانات والمدفوعات الفورية."
        ),
    ),
    ClipAlignWindow(
        index=7,
        start_sec=315.0,
        end_sec=360.0,
        text=(
            "النوم الجيد والرياضة الصباحية ليسا رفاهية، بل هما الأساس الذي "
            "يحمي القائد من الاحتراق الوظيفي المزمن."
        ),
    ),
    ClipAlignWindow(
        index=8,
        start_sec=360.0,
        end_sec=405.0,
        text=(
            "ثقافة الفريق تُبنى في الأوقات الصعبة عندما تتأخر الإيرادات "
            "وليس في حفلات إطلاق المنتجات الناجحة."
        ),
    ),
    ClipAlignWindow(
        index=9,
        start_sec=405.0,
        end_sec=450.0,
        text=(
            "نصيحتي الأخيرة لكل شاب: ابنِ مهارة نادرة في مجال حقيقي ولا "
            "تطارد الشهرة السريعة على منصات التواصل."
        ),
    ),
]

# 10 viral Arabic clip transcripts with realistic ASR punctuation/alef/diacritic drift.
ARABIC_CLIP_QUOTES = [
    (
        0,
        "اهلا بكم في حلقه جديده من بودكاست فنجان اليوم نناقش مستقبل "
        "الاقتصاد الرقمي في الرياض والمنطقه العربيه",
    ),
    (
        1,
        "المشكله الحقيقيه في الشركات الناشئه ليست نقص التمويل بل التوسع "
        "المبكر قبل اثبات حاجه السوق الفعليه للمنتج",
    ),
    (
        2,
        "عندما اطلقنا اول تطبيق للتوصيل عام الفين وثمانيه عشر خسرنا نصف "
        "راس المال في اول سته اشهر بسبب التشغيل",
    ),
    (
        3,
        "القراءه اليوميه لمده نصف ساعه تصنع فارقا تراكميا هائلا في "
        "جوده القرارات الاداريه على مدى خمس سنوات",
    ),
    (
        4,
        "الذكاء الاصطناعي لن يستبدل المهندس الفضولي لكنه سيجعل الفرق "
        "الصغيره تنافس مؤسسات تضم مئات الموظفين",
    ),
    (
        5,
        "اكبر خطا يقع فيه المؤسسون هو توظيف الاصدقاء في مناصب قياديه "
        "دون وضع مؤشرات اداء واضحه ومحاسبه عادله",
    ),
    (
        6,
        "السوق السعودي يشهد تحولا تاريخيا في البنيه التحتيه السحابيه "
        "ومراكز البيانات والمدفوعات الفوريه",
    ),
    (
        7,
        "النوم الجيد والرياضه الصباحيه ليسا رفاهيه بل هما الاساس الذي "
        "يحمي القائد من الاحتراق الوظيفي المزمن",
    ),
    (
        8,
        "ثقافه الفريق تبنى في الاوقات الصعبه عندما تتاخر الايرادات "
        "وليس في حفلات اطلاق المنتجات الناجحه",
    ),
    (
        9,
        "نصيحتي الاخيره لكل شاب ابن مهاره نادره في مجال حقيقي ولا "
        "تطارد الشهره السريعه على منصات التواصل",
    ),
]

# 3 out-of-domain decoy quotes that must NOT align.
OUT_OF_DOMAIN_DECOYS = [
    (
        "وصفة الكبسة الحساوية الأصلية تحتاج إلى بهارات محمصة على نار هادئة "
        "لمدة أربعين دقيقة مع الأرز البسمتي."
    ),
    (
        "تشكيلة المنتخب في المباراة النهائية اعتمدت على الضغط العالي من "
        "الأطراف واللعب بثلاثة مدافعين في العمق."
    ),
    (
        "أسعار الذهب العالمية ارتفعت بعد قرار الفيدرالي الأمريكي بتثبيت "
        "أسعار الفائدة خلال الربع الثالث."
    ),
]

# 3 same-topic Arabic startup / Saudi-tech decoy quotes from different episodes.
SAME_TOPIC_STARTUP_DECOYS = [
    (
        "جولات الاستثمار الجريء في الشرق الأوسط تتطلب حوكمة مالية صارمة "
        "وميزانية تشغيلية واضحة قبل التوسع الإقليمي."
    ),
    (
        "تطوير نماذج الذكاء الاصطناعي التوليدي في الرياض يفتح آفاقاً واسعة "
        "أمام المهندسين ورواد الأعمال السعوديين."
    ),
    (
        "التحول الرقمي في قطاع المدفوعات الإلكترونية والتجارة السحابية "
        "رفع كفاءة الخدمات اللوجستية في المملكة."
    ),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("expected_idx,clip_quote", ARABIC_CLIP_QUOTES)
async def test_ten_arabic_viral_clips_align_to_exact_window(
    expected_idx: int,
    clip_quote: str,
) -> None:
    req = ClipAnchorAlignRequest(
        clip_transcript=clip_quote,
        parent_windows=ARABIC_EPISODE_WINDOWS,
        min_confidence=0.78,
    )
    res = await align_clip_anchor(req)

    expected_win = ARABIC_EPISODE_WINDOWS[expected_idx]
    assert res.matched is True
    assert res.matched_window_index == expected_idx
    assert res.matched_start_ms == int(expected_win.start_sec * 1000)
    assert res.matched_end_ms == int(expected_win.end_sec * 1000)
    assert res.match_confidence >= 0.78


@pytest.mark.asyncio
@pytest.mark.parametrize("decoy_quote", OUT_OF_DOMAIN_DECOYS + SAME_TOPIC_STARTUP_DECOYS)
async def test_decoy_clips_rejected_below_threshold(decoy_quote: str) -> None:
    req = ClipAnchorAlignRequest(
        clip_transcript=decoy_quote,
        parent_windows=ARABIC_EPISODE_WINDOWS,
        min_confidence=0.78,
    )
    res = await align_clip_anchor(req)

    assert res.matched is False
    assert res.matched_start_ms is None
    assert res.matched_end_ms is None
    assert res.matched_window_index is None
    assert res.match_confidence < 0.78


@pytest.mark.asyncio
async def test_same_topic_decoy_with_high_dense_cosine_rejected_by_lexical_term() -> None:
    """Even if dense_cosine=0.88 on a same-topic decoy, 0.35*jaccard keeps score < 0.78."""
    # Construct unit vectors whose dot product is exactly 0.88:
    # [1, 0] dot [0.88, sqrt(1 - 0.88^2)] = 0.88
    orth = (1.0 - 0.88**2) ** 0.5

    async def high_topic_similarity_embed(texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for idx, _ in enumerate(texts):
            if idx == 0:  # clip transcript
                out.append([1.0, 0.0])
            elif idx == 2:  # window[1] (startup funding topic)
                out.append([0.88, orth])
            else:
                out.append([0.0, 1.0])
        return out

    req = ClipAnchorAlignRequest(
        clip_transcript=SAME_TOPIC_STARTUP_DECOYS[0],
        parent_windows=ARABIC_EPISODE_WINDOWS,
        min_confidence=0.78,
    )
    res = await align_clip_anchor(req, embed_fn=high_topic_similarity_embed)

    assert res.dense_cosine == pytest.approx(0.88, abs=1e-3)
    assert res.matched is False
    assert res.matched_start_ms is None
    assert res.matched_window_index is None
    assert res.match_confidence < 0.78


@pytest.mark.asyncio
async def test_align_uses_dense_embedder_when_injected() -> None:
    async def fake_embed(texts: list[str]) -> list[list[float]]:
        # Give window index 4 identical vector to clip (index 0 in texts)
        out: list[list[float]] = []
        for idx, _ in enumerate(texts):
            if idx == 0 or idx == 5:  # texts[0]=clip, texts[1+4]=window[4]
                out.append([1.0, 0.0, 0.0])
            else:
                out.append([0.0, 1.0, 0.0])
        return out

    req = ClipAnchorAlignRequest(
        clip_transcript=(
            "الذكاء الاصطناعي لن يستبدل المهندس الفضولي لكنه سيجعل "
            "الفرق الصغيرة تنافس مؤسسات"
        ),
        parent_windows=ARABIC_EPISODE_WINDOWS,
    )
    res = await align_clip_anchor(req, embed_fn=fake_embed)
    assert res.matched is True
    assert res.matched_window_index == 4
    assert res.dense_cosine == 1.0
    assert res.match_confidence >= 0.78


def test_normalize_align_text_handles_diacritics_and_alef() -> None:
    assert normalize_align_text("إثباتُ حَاجَةِ السُّوقِ") == "اثبات حاجه السوق"


def test_align_clip_anchor_fastapi_route() -> None:
    @asynccontextmanager
    async def _lifespan(app: FastAPI):
        app.state.model_manager = SimpleNamespace(embedder=None)
        app.state.workload_executors = None
        yield

    app = FastAPI(lifespan=_lifespan)
    app.dependency_overrides[verify_service_token] = lambda: None
    app.include_router(short_form_route.router, prefix="/v1")

    with TestClient(app) as client:
        resp = client.post(
            "/v1/short-form/align-clip-anchor",
            json={
                "clip_transcript": ARABIC_CLIP_QUOTES[6][1],
                "parent_windows": [w.model_dump() for w in ARABIC_EPISODE_WINDOWS],
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["matched"] is True
        assert body["matched_window_index"] == 6
        assert body["matched_start_ms"] == 270000
        assert body["matched_end_ms"] == 315000
        assert body["match_confidence"] >= 0.78
