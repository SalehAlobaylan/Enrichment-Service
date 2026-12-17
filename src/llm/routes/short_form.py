import asyncio

from fastapi import APIRouter, Depends, Request

from src.common.auth.service_auth import verify_service_token
from src.common.middleware.error_handler import LLMError
from src.common.utils.logging import get_logger
from src.common.workload_admission import WorkloadOverloadedError
from src.llm.schemas.short_form import (
    CarouselArticleRequest,
    CarouselArticleResponse,
    ClipAnchorAlignRequest,
    ClipAnchorAlignResponse,
    ShortFormDispatchRequest,
    ShortFormDispatchResponse,
)
from src.llm.services.short_form_carousel import ShortFormCarouselService
from src.llm.services.short_form_clip_align import align_clip_anchor
from src.llm.services.short_form_dispatch import ShortFormDispatchService

logger = get_logger(__name__)
router = APIRouter(dependencies=[Depends(verify_service_token)])


@router.post("/short-form/dispatch", response_model=ShortFormDispatchResponse)
async def synthesize_short_form_dispatch(
    body: ShortFormDispatchRequest, request: Request
) -> ShortFormDispatchResponse:
    llm_client = request.app.state.llm_client.for_context(body.spend_context)
    service = ShortFormDispatchService(llm_client)

    try:
        async with request.app.state.workload_admission.acquire("llm_sync"):
            return await service.synthesize(body)
    except (LLMError, WorkloadOverloadedError):
        raise
    except Exception as exc:
        logger.error("short_form_dispatch_failed", error=str(exc))
        raise LLMError(f"Short-form dispatch synthesis failed: {exc}") from exc


@router.post("/short-form/carousel-article", response_model=CarouselArticleResponse)
async def synthesize_carousel_article(
    body: CarouselArticleRequest, request: Request
) -> CarouselArticleResponse:
    llm_client = request.app.state.llm_client.for_context(body.spend_context)
    service = ShortFormCarouselService(llm_client)

    try:
        async with request.app.state.workload_admission.acquire("llm_sync"):
            return await service.synthesize(body)
    except (LLMError, WorkloadOverloadedError):
        raise
    except Exception as exc:
        logger.error("short_form_carousel_article_failed", error=str(exc))
        raise LLMError(f"Carousel article synthesis failed: {exc}") from exc


@router.post("/short-form/align-clip-anchor", response_model=ClipAnchorAlignResponse)
async def align_short_form_clip_anchor(
    body: ClipAnchorAlignRequest, request: Request
) -> ClipAnchorAlignResponse:
    model_manager = getattr(request.app.state, "model_manager", None)
    embedder = getattr(model_manager, "embedder", None) if model_manager is not None else None
    executors = getattr(request.app.state, "workload_executors", None)

    async def _embed_batch(texts: list[str]) -> list[list[float]]:
        if embedder is None:
            return []
        if executors is not None:
            encoded = await executors.run("embedding", embedder.encode, texts, False)
        else:
            encoded = await asyncio.to_thread(embedder.encode, texts, False)
        return encoded.get("dense", []) if isinstance(encoded, dict) else []

    embedder_loaded = embedder is not None and bool(getattr(embedder, "is_loaded", False))
    embed_fn = _embed_batch if embedder_loaded else None
    try:
        return await align_clip_anchor(body, embed_fn=embed_fn)
    except Exception as exc:
        logger.error("short_form_clip_align_failed", error=str(exc))
        raise LLMError(f"Clip anchor alignment failed: {exc}") from exc
