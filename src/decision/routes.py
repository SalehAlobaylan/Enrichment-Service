"""Internal service-bearer-only route for System-One calibrated decisions."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request

from src.common.auth.service_auth import verify_service_token
from src.common.middleware.error_handler import BudgetCappedError, LLMError
from src.common.utils.logging import get_logger
from src.decision.backends.base import DecisionOutputInvalidError
from src.decision.schemas import DecisionEvaluateRequest, DecisionEvaluateResponse
from src.decision.tasks.registry import get_task_spec

logger = get_logger(__name__)
router = APIRouter(dependencies=[Depends(verify_service_token)])


@router.post("/decision/evaluate", response_model=DecisionEvaluateResponse)
async def evaluate_decision(
    body: DecisionEvaluateRequest,
    request: Request,
) -> DecisionEvaluateResponse:
    """Evaluate a bounded batch of items against one closed, registered Wahb decision task."""
    try:
        get_task_spec(body.task_key)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    decision_client = getattr(request.app.state, "decision_client", None)
    if decision_client is None:
        raise HTTPException(status_code=503, detail="Decision client is not initialized")

    try:
        mode, results = await decision_client.evaluate_batch(
            body.task_key,
            body.items,
            body.spend_context,
        )
        return DecisionEvaluateResponse(task_key=body.task_key, mode=mode, results=results)
    except (BudgetCappedError, LLMError):
        raise
    except DecisionOutputInvalidError as exc:
        raise HTTPException(
            status_code=502, detail=f"Invalid backend decision output: {exc}"
        ) from exc
    except Exception as exc:
        logger.error("decision_evaluate_failed", task_key=body.task_key, error=str(exc))
        raise LLMError(f"Decision evaluation failed: {exc}") from exc
