"""Pytest configuration and fixtures for Lorekeeper tests."""

from datetime import date, datetime, timedelta

import pytest

from app.models import Event, Span, Timeline
from app.services.naive_segmenter import (
    NaiveSegmenterConfig,
    SegmentInvestigationResult,
    TimeSegment,
)


@pytest.fixture
def sample_config():
    """Create a sample NaiveSegmenterConfig for testing."""
    return NaiveSegmenterConfig(
        start_date=date(2024, 1, 1),
        end_date=date(2024, 1, 7),
        segment_days=1,
        provenance="test/repo",
        max_concurrent_agents=3,
    )


@pytest.fixture
def sample_segment():
    """Create a sample TimeSegment for testing."""
    return TimeSegment(
        start_date=date(2024, 1, 15),
        end_date=date(2024, 1, 15),
        index=0,
    )


@pytest.fixture
def sample_events():
    """Create sample Event objects for testing."""
    now = datetime.now()
    return [
        Event(
            id="evt-001",
            timestamp=now - timedelta(days=5),
            type="feature",
            title="Added user authentication",
            description="Implemented OAuth2 login flow",
            metadata={"pr_number": 42},
        ),
        Event(
            id="evt-002",
            timestamp=now - timedelta(days=3),
            type="bugfix",
            title="Fixed session timeout",
            description="Sessions now persist correctly",
            metadata={"issue_number": 15},
        ),
        Event(
            id="evt-003",
            timestamp=now - timedelta(days=1),
            type="release",
            title="v1.0.0 released",
            description="First stable release",
            metadata={"tag": "v1.0.0"},
        ),
    ]


@pytest.fixture
def sample_spans(sample_events):
    """Create sample Span objects for testing."""
    now = datetime.now()
    return [
        Span(
            id="span-001",
            start_time=now - timedelta(days=10),
            end_event_id=sample_events[0].id,
            type="feature_development",
            title="Authentication system",
            description="Building the auth infrastructure",
            metadata={},
        ),
    ]


@pytest.fixture
def sample_timeline(sample_events, sample_spans):
    """Create a sample Timeline for testing."""
    now = datetime.now()
    return Timeline(
        id="timeline-001",
        repo="test/repo",
        created_at=now,
        updated_at=now,
        status="completed",
        events=sample_events,
        spans=sample_spans,
    )


@pytest.fixture
def sample_investigation_result(sample_segment):
    """Create a sample SegmentInvestigationResult for testing."""
    return SegmentInvestigationResult(
        segment=sample_segment,
        raw_response="Sample response content",
        events=[
            {
                "title": "Test event",
                "description": "A test event",
                "type": "feature",
            }
        ],
        spans=[
            {
                "title": "Test span",
                "description": "A test span",
                "type": "feature_development",
            }
        ],
    )


@pytest.fixture
def mock_grapevine_client():
    """Create a mock Grapevine client that tracks calls."""
    from unittest.mock import MagicMock
    from app.services.grapevine_client import GrapevineClient, GrapevineResponse

    calls = []
    mock_client = MagicMock(spec=GrapevineClient)

    def mock_ask(query, **kwargs):
        calls.append({"query": query, "kwargs": kwargs})
        return GrapevineResponse(
            answer=f"Mock response for: {query[:50]}...",
            raw={"answer": f"Mock response"},
        )

    mock_client.ask = mock_ask
    mock_client.calls = calls
    return mock_client
