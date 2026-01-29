"""Timeline API routes."""

from datetime import date, datetime, timedelta

from fastapi import APIRouter, HTTPException, Query

from app.models import (
    GenerateRequest,
    GenerateResponse,
    Timeline,
    TimelineSummary,
)
from app.services.generator import generate_timeline
from app.services.grapevine_client import GrapevineNotConfiguredError
from app.services.naive_segmenter import NaiveSegmenterConfig
from app.services.storage import list_timelines, load_timeline


router = APIRouter(prefix="/api/timelines", tags=["timelines"])


@router.get("", response_model=list[TimelineSummary])
async def get_timelines(repo: str | None = Query(None, description="Filter by repo")):
    """List all timelines, optionally filtered by repository."""
    return list_timelines(repo=repo)


@router.get("/{timeline_id}", response_model=Timeline)
async def get_timeline(timeline_id: str):
    """Get a specific timeline by ID."""
    timeline = load_timeline(timeline_id)
    if timeline is None:
        raise HTTPException(status_code=404, detail="Timeline not found")
    return timeline


@router.post("/generate", response_model=GenerateResponse)
async def create_timeline(request: GenerateRequest):
    """
    Generate a new timeline for a repository.

    Uses Grapevine API to gather cross-platform context from Git, Slack,
    Notion, Linear, and other connected platforms.

    Requires GRAPEVINE_API_KEY environment variable to be set.
    """
    # Parse dates from request or use defaults
    start = (
        datetime.strptime(request.start_date, "%Y-%m-%d").date()
        if request.start_date
        else date.today() - timedelta(days=30)
    )
    end = (
        datetime.strptime(request.end_date, "%Y-%m-%d").date()
        if request.end_date
        else date.today()
    )

    # Build config from request
    config = NaiveSegmenterConfig(
        start_date=start,
        end_date=end,
        segment_days=request.segment_days,
        provenance=request.repo,
        max_concurrent_agents=request.max_concurrent_agents,
        fast=request.fast,
        verbosity=request.verbosity,
        level_of_thinking=request.level_of_thinking,
    )

    try:
        timeline = generate_timeline(repo=request.repo, config=config)
        return GenerateResponse(timeline_id=timeline.id, status=timeline.status)
    except GrapevineNotConfiguredError as e:
        raise HTTPException(
            status_code=501,
            detail=str(e),
        )
