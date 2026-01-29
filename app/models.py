"""Pydantic schemas for Lorekeeper data models."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class Event(BaseModel):
    """Represents a single event in a timeline."""

    id: str = Field(..., description="Unique identifier")
    timestamp: datetime = Field(..., description="When it happened")
    type: str = Field(..., description="Event type, e.g., 'release', 'merge', 'milestone'")
    title: str = Field(..., description="Short summary")
    description: str = Field(..., description="Human-readable explanation of 'why'")
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Extensible fields: commit SHA, PR number, etc.",
    )


class Span(BaseModel):
    """Represents a time period in a timeline."""

    id: str = Field(..., description="Unique identifier")
    start_time: datetime = Field(..., description="When the span began")
    end_event_id: str = Field(..., description="Reference to the Event that ends this span")
    type: str = Field(
        ..., description="Span type, e.g., 'feature_development', 'bug_investigation'"
    )
    title: str = Field(..., description="Short summary")
    description: str = Field(..., description="What was happening during this period")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Extensible fields")


class Timeline(BaseModel):
    """Represents a complete timeline for a repository."""

    id: str = Field(..., description="Unique timeline ID")
    repo: str = Field(..., description="GitHub repo (owner/name)")
    created_at: datetime = Field(..., description="When generation started")
    updated_at: datetime = Field(..., description="Last update")
    status: str = Field(
        ..., description="Status: 'in_progress', 'completed', 'failed'"
    )
    events: list[Event] = Field(default_factory=list, description="List of events")
    spans: list[Span] = Field(default_factory=list, description="List of spans")


class TimelineSummary(BaseModel):
    """Summary info for listing timelines."""

    id: str
    repo: str
    created_at: datetime
    updated_at: datetime
    status: str
    event_count: int
    span_count: int


class GenerateRequest(BaseModel):
    """Request body for generating a new timeline."""

    repo: str = Field(..., description="Repository identifier (e.g., owner/name)")
    start_date: str | None = Field(
        default=None,
        description="Start date for timeline (YYYY-MM-DD). Defaults to 30 days ago.",
    )
    end_date: str | None = Field(
        default=None,
        description="End date for timeline (YYYY-MM-DD). Defaults to today.",
    )
    segment_days: int = Field(
        default=7,
        description="Number of days per investigation segment (fidelity)",
    )
    max_concurrent_agents: int = Field(
        default=5,
        description="Maximum concurrent agent calls",
    )
    fast: bool = Field(
        default=False,
        description="Use fast mode (quicker but less thorough)",
    )
    verbosity: str = Field(
        default="medium",
        description="Response verbosity level (low, medium, high)",
    )
    level_of_thinking: str = Field(
        default="medium",
        description="Depth of analysis (minimal, low, medium, high)",
    )


class GenerateResponse(BaseModel):
    """Response for timeline generation."""

    timeline_id: str
    status: str
