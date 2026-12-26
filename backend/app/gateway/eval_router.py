from uuid import uuid4

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field

from app.gateway.providers import PROVIDERS
from app.gateway.store import sqlite_gateway_store


router = APIRouter(
    prefix="/api/eval",
    tags=["NexusAI Evaluation API"],
)


class EvaluationTeamRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rpm: int = Field(default=60, ge=1, le=100000)
    budget_inr: float = Field(default=0, ge=0, le=1000000000)
    blocked_topics: list[str] = Field(
        default_factory=list,
        max_length=50,
    )


@router.post(
    "/team",
    status_code=status.HTTP_201_CREATED,
)
async def create_evaluation_team(
    request: EvaluationTeamRequest,
):
    """
    Create an evaluation team and issue its API key.

    The raw API key is returned only once.
    """

    team_name = f"eval-team-{uuid4().hex}"

    try:
        created = sqlite_gateway_store.create_team(
            name=team_name,
            rpm=request.rpm,
            budget_inr=request.budget_inr,
            blocked_topics=request.blocked_topics,
            routing_policy="balanced",
            key_name="Evaluation API key",
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    return {
        "api_key": created["api_key"],
    }


@router.get("/providers")
async def get_evaluation_providers():
    """
    Return the provider identifiers accepted by the evaluation API
    and chaos-testing integration.
    """

    return {
        "providers": list(PROVIDERS.keys()),
    }
