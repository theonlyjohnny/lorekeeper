"""Tests for the naive segmenter timeline generation strategy."""

import asyncio
import json
from datetime import date
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from app.services.grapevine_client import GrapevineClient, GrapevineResponse
from app.services.naive_segmenter import (
    NaiveSegmenterConfig,
    NaiveSegmenterStrategy,
    ResultCombiner,
    SegmentInvestigationResult,
    SegmentInvestigator,
    TimeRangeSegmenter,
    TimeSegment,
)


class TestTimeRangeSegmenter:
    """Tests for time range segmentation."""

    def test_single_day_segments(self):
        """Test segmenting a range into daily chunks."""
        config = NaiveSegmenterConfig(
            start_date=date(2024, 1, 1),
            end_date=date(2024, 1, 5),
            segment_days=1,
        )
        segmenter = TimeRangeSegmenter(config)
        segments = segmenter.segment()

        assert len(segments) == 5
        assert segments[0].start_date == date(2024, 1, 1)
        assert segments[0].end_date == date(2024, 1, 1)
        assert segments[4].start_date == date(2024, 1, 5)
        assert segments[4].end_date == date(2024, 1, 5)

    def test_multi_day_segments(self):
        """Test segmenting with 3-day fidelity."""
        config = NaiveSegmenterConfig(
            start_date=date(2024, 1, 1),
            end_date=date(2024, 1, 10),
            segment_days=3,
        )
        segmenter = TimeRangeSegmenter(config)
        segments = segmenter.segment()

        assert len(segments) == 4
        assert segments[0].start_date == date(2024, 1, 1)
        assert segments[0].end_date == date(2024, 1, 3)
        assert segments[1].start_date == date(2024, 1, 4)
        assert segments[1].end_date == date(2024, 1, 6)

    def test_weekly_segments(self):
        """Test segmenting with 7-day (weekly) fidelity - the new default."""
        config = NaiveSegmenterConfig(
            start_date=date(2024, 1, 1),
            end_date=date(2024, 1, 14),
            segment_days=7,
        )
        segmenter = TimeRangeSegmenter(config)
        segments = segmenter.segment()

        assert len(segments) == 2
        assert segments[0].start_date == date(2024, 1, 1)
        assert segments[0].end_date == date(2024, 1, 7)
        assert segments[1].start_date == date(2024, 1, 8)
        assert segments[1].end_date == date(2024, 1, 14)

    def test_default_segment_days_is_seven(self):
        """Test that the default segment_days is now 7."""
        config = NaiveSegmenterConfig(
            start_date=date(2024, 1, 1),
            end_date=date(2024, 1, 14),
        )
        assert config.segment_days == 7

    def test_single_day_range(self):
        """Test with a single day range."""
        config = NaiveSegmenterConfig(
            start_date=date(2024, 1, 15),
            end_date=date(2024, 1, 15),
            segment_days=1,
        )
        segmenter = TimeRangeSegmenter(config)
        segments = segmenter.segment()

        assert len(segments) == 1
        assert segments[0].start_date == date(2024, 1, 15)
        assert segments[0].end_date == date(2024, 1, 15)

    def test_segment_indices(self):
        """Test that segments have correct indices."""
        config = NaiveSegmenterConfig(
            start_date=date(2024, 1, 1),
            end_date=date(2024, 1, 3),
            segment_days=1,
        )
        segmenter = TimeRangeSegmenter(config)
        segments = segmenter.segment()

        assert [s.index for s in segments] == [0, 1, 2]


class TestTimeSegment:
    """Tests for TimeSegment data class."""

    def test_date_range_str_single_day(self):
        """Test date range string for single day."""
        segment = TimeSegment(
            start_date=date(2024, 1, 15),
            end_date=date(2024, 1, 15),
            index=0,
        )
        assert segment.date_range_str == "2024-01-15"

    def test_date_range_str_multi_day(self):
        """Test date range string for multiple days."""
        segment = TimeSegment(
            start_date=date(2024, 1, 1),
            end_date=date(2024, 1, 3),
            index=0,
        )
        assert segment.date_range_str == "2024-01-01 to 2024-01-03"


class TestNaiveSegmenterConfig:
    """Tests for NaiveSegmenterConfig dataclass."""

    def test_default_api_settings(self):
        """Test default API settings."""
        config = NaiveSegmenterConfig()

        assert config.fast is False
        assert config.verbosity == "medium"
        assert config.level_of_thinking == "medium"

    def test_custom_api_settings(self):
        """Test custom API settings."""
        config = NaiveSegmenterConfig(
            fast=True,
            verbosity="high",
            level_of_thinking="minimal",
        )

        assert config.fast is True
        assert config.verbosity == "high"
        assert config.level_of_thinking == "minimal"


class TestSegmentInvestigator:
    """Tests for segment investigation with mock client."""

    def test_builds_correct_prompt(self):
        """Test that investigation prompt is built correctly."""
        config = NaiveSegmenterConfig(provenance="owner/repo")
        captured_queries = []

        # Create a mock client with async ask_async method
        mock_client = MagicMock(spec=GrapevineClient)

        async def mock_ask_async(query, **kwargs):
            captured_queries.append(query)
            return GrapevineResponse(answer=json.dumps({
                "events": [],
                "spans": [],
                "quiet": True,
                "segment_notes": "No significant events"
            }))

        mock_client.ask_async = mock_ask_async

        investigator = SegmentInvestigator(config, mock_client, "owner/repo")
        segment = TimeSegment(date(2024, 1, 15), date(2024, 1, 15), 0)

        asyncio.run(investigator.investigate(segment))

        assert len(captured_queries) == 1
        assert "owner/repo" in captured_queries[0]
        assert "2024-01-15" in captured_queries[0]

    def test_passes_api_settings_to_client(self):
        """Test that API settings are passed to the client."""
        config = NaiveSegmenterConfig(
            fast=True,
            verbosity="high",
            level_of_thinking="minimal",
        )
        captured_kwargs = []

        mock_client = MagicMock(spec=GrapevineClient)

        async def mock_ask_async(query, **kwargs):
            captured_kwargs.append(kwargs)
            return GrapevineResponse(answer=json.dumps({
                "events": [],
                "spans": [],
                "quiet": True
            }))

        mock_client.ask_async = mock_ask_async

        investigator = SegmentInvestigator(config, mock_client, "owner/repo")
        segment = TimeSegment(date(2024, 1, 1), date(2024, 1, 1), 0)

        asyncio.run(investigator.investigate(segment))

        assert len(captured_kwargs) == 1
        assert captured_kwargs[0]["fast"] is True
        assert captured_kwargs[0]["verbosity"] == "high"
        assert captured_kwargs[0]["reasoning_effort"] == "minimal"

    def test_handles_error_gracefully(self):
        """Test that errors are captured without crashing."""
        config = NaiveSegmenterConfig()

        mock_client = MagicMock(spec=GrapevineClient)
        mock_client.ask_async = AsyncMock(side_effect=Exception("API Error"))

        investigator = SegmentInvestigator(config, mock_client, "owner/repo")
        segment = TimeSegment(date(2024, 1, 1), date(2024, 1, 1), 0)

        result = asyncio.run(investigator.investigate(segment))

        assert result.error == "API Error"
        assert result.events == []
        assert result.spans == []

    def test_retries_on_500_error(self):
        """Test that 5xx errors trigger retries."""
        config = NaiveSegmenterConfig(
            max_retries=2,
            initial_retry_delay=0.01,  # Fast for testing
        )
        call_count = 0

        mock_client = MagicMock(spec=GrapevineClient)

        async def mock_ask_async(query, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                # Simulate 500 error on first two calls
                response = MagicMock()
                response.status_code = 500
                raise httpx.HTTPStatusError(
                    "Server Error",
                    request=MagicMock(),
                    response=response,
                )
            # Third call succeeds
            return GrapevineResponse(answer=json.dumps({
                "events": [{"title": "Success", "description": "Worked"}],
                "spans": [],
            }))

        mock_client.ask_async = mock_ask_async

        investigator = SegmentInvestigator(config, mock_client, "owner/repo")
        segment = TimeSegment(date(2024, 1, 1), date(2024, 1, 1), 0)

        result = asyncio.run(investigator.investigate(segment))

        assert call_count == 3  # Initial + 2 retries
        assert result.error is None
        assert len(result.events) == 1
        assert result.events[0]["title"] == "Success"

    def test_no_retry_on_4xx_error(self):
        """Test that 4xx errors do not trigger retries."""
        config = NaiveSegmenterConfig(
            max_retries=2,
            initial_retry_delay=0.01,
        )
        call_count = 0

        mock_client = MagicMock(spec=GrapevineClient)

        async def mock_ask_async(query, **kwargs):
            nonlocal call_count
            call_count += 1
            response = MagicMock()
            response.status_code = 400
            raise httpx.HTTPStatusError(
                "Bad Request",
                request=MagicMock(),
                response=response,
            )

        mock_client.ask_async = mock_ask_async

        investigator = SegmentInvestigator(config, mock_client, "owner/repo")
        segment = TimeSegment(date(2024, 1, 1), date(2024, 1, 1), 0)

        result = asyncio.run(investigator.investigate(segment))

        assert call_count == 1  # No retries for 4xx
        assert "Bad Request" in result.error

    def test_max_retries_exceeded(self):
        """Test that retries stop after max_retries."""
        config = NaiveSegmenterConfig(
            max_retries=2,
            initial_retry_delay=0.01,
        )
        call_count = 0

        mock_client = MagicMock(spec=GrapevineClient)

        async def mock_ask_async(query, **kwargs):
            nonlocal call_count
            call_count += 1
            response = MagicMock()
            response.status_code = 503
            raise httpx.HTTPStatusError(
                "Service Unavailable",
                request=MagicMock(),
                response=response,
            )

        mock_client.ask_async = mock_ask_async

        investigator = SegmentInvestigator(config, mock_client, "owner/repo")
        segment = TimeSegment(date(2024, 1, 1), date(2024, 1, 1), 0)

        result = asyncio.run(investigator.investigate(segment))

        assert call_count == 3  # Initial + 2 retries
        assert "Service Unavailable" in result.error


class TestResultCombiner:
    """Tests for combining investigation results."""

    def test_combines_events_from_multiple_days(self):
        """Test that events from different days are combined."""
        combiner = ResultCombiner("owner/repo")

        results = [
            SegmentInvestigationResult(
                segment=TimeSegment(date(2024, 1, 1), date(2024, 1, 1), 0),
                raw_response="",
                events=[
                    {"title": "Event 1", "description": "First event", "type": "feature"}
                ],
            ),
            SegmentInvestigationResult(
                segment=TimeSegment(date(2024, 1, 2), date(2024, 1, 2), 1),
                raw_response="",
                events=[
                    {"title": "Event 2", "description": "Second event", "type": "bugfix"}
                ],
            ),
        ]

        timeline = combiner.combine(results)

        assert len(timeline.events) == 2
        assert timeline.events[0].title == "Event 1"
        assert timeline.events[1].title == "Event 2"

    def test_deduplicates_events(self):
        """Test that duplicate events are removed."""
        combiner = ResultCombiner("owner/repo")

        results = [
            SegmentInvestigationResult(
                segment=TimeSegment(date(2024, 1, 1), date(2024, 1, 1), 0),
                raw_response="",
                events=[
                    {"title": "Same Event", "description": "Desc", "type": "feature"}
                ],
            ),
            SegmentInvestigationResult(
                segment=TimeSegment(date(2024, 1, 1), date(2024, 1, 1), 1),
                raw_response="",
                events=[
                    {"title": "Same Event", "description": "Different desc", "type": "feature"}
                ],
            ),
        ]

        timeline = combiner.combine(results)

        assert len(timeline.events) == 1

    def test_skips_results_with_errors(self):
        """Test that results with errors are skipped."""
        combiner = ResultCombiner("owner/repo")

        results = [
            SegmentInvestigationResult(
                segment=TimeSegment(date(2024, 1, 1), date(2024, 1, 1), 0),
                raw_response="",
                events=[{"title": "Good Event", "description": "Works", "type": "feature"}],
            ),
            SegmentInvestigationResult(
                segment=TimeSegment(date(2024, 1, 2), date(2024, 1, 2), 1),
                raw_response="",
                error="API failed",
            ),
        ]

        timeline = combiner.combine(results)

        assert len(timeline.events) == 1
        assert timeline.events[0].title == "Good Event"

    def test_maps_event_types(self):
        """Test that event types are mapped correctly."""
        combiner = ResultCombiner("owner/repo")

        results = [
            SegmentInvestigationResult(
                segment=TimeSegment(date(2024, 1, 1), date(2024, 1, 1), 0),
                raw_response="",
                events=[
                    {"title": "Deploy", "description": "", "type": "deployment"},
                    {"title": "Fix", "description": "", "type": "bug_fix"},
                    {"title": "Merge", "description": "", "type": "pr_merged"},
                ],
            ),
        ]

        timeline = combiner.combine(results)

        types = [e.type for e in timeline.events]
        assert "release" in types  # deployment -> release
        assert "bugfix" in types  # bug_fix -> bugfix
        assert "merge" in types  # pr_merged -> merge

    def test_tracks_span_status(self):
        """Test that span status is tracked correctly across segments."""
        combiner = ResultCombiner("owner/repo")

        results = [
            SegmentInvestigationResult(
                segment=TimeSegment(date(2024, 1, 1), date(2024, 1, 1), 0),
                raw_response="",
                events=[{"title": "Start Event", "type": "feature"}],
                spans=[{
                    "title": "Feature work",
                    "description": "Starting implementation",
                    "type": "feature_development",
                    "status": "started",
                    "confidence": "high",
                    "sources": ["github"],
                }],
            ),
            SegmentInvestigationResult(
                segment=TimeSegment(date(2024, 1, 2), date(2024, 1, 2), 1),
                raw_response="",
                events=[],
                spans=[{
                    "title": "Feature work",
                    "description": "Continuing work",
                    "type": "feature_development",
                    "status": "continuing",
                }],
            ),
            SegmentInvestigationResult(
                segment=TimeSegment(date(2024, 1, 3), date(2024, 1, 3), 2),
                raw_response="",
                events=[{"title": "End Event", "type": "merge"}],
                spans=[{
                    "title": "Feature work",
                    "description": "Completed implementation",
                    "type": "feature_development",
                    "status": "completed",
                }],
            ),
        ]

        timeline = combiner.combine(results)

        # Should have one span that started on day 1 and ended on day 3
        assert len(timeline.spans) == 1
        span = timeline.spans[0]
        assert span.title == "Feature work"
        assert span.start_time.date() == date(2024, 1, 1)
        # Metadata should include completed flag and confidence
        assert span.metadata.get("completed") is True
        assert span.metadata.get("confidence") == "high"

    def test_passes_confidence_and_sources_to_events(self):
        """Test that confidence and sources are passed through to events."""
        combiner = ResultCombiner("owner/repo")

        results = [
            SegmentInvestigationResult(
                segment=TimeSegment(date(2024, 1, 1), date(2024, 1, 1), 0),
                raw_response="",
                events=[{
                    "title": "Event with metadata",
                    "description": "Test event",
                    "type": "release",
                    "confidence": "high",
                    "sources": ["github", "slack"],
                }],
            ),
        ]

        timeline = combiner.combine(results)

        assert len(timeline.events) == 1
        event = timeline.events[0]
        assert event.metadata.get("confidence") == "high"
        assert event.metadata.get("sources") == ["github", "slack"]

    def test_handles_explicit_span_dates(self):
        """Test that explicit start_date/end_date from agent are used."""
        combiner = ResultCombiner("owner/repo")

        results = [
            SegmentInvestigationResult(
                segment=TimeSegment(date(2024, 1, 1), date(2024, 1, 7), 0),
                raw_response="",
                events=[{"title": "End of work", "type": "merge"}],
                spans=[{
                    "title": "Auth refactoring",
                    "description": "Refactoring authentication module",
                    "type": "refactoring",
                    "start_date": "2024-01-02",
                    "end_date": "2024-01-05",
                    "status": "completed",
                }],
            ),
        ]

        timeline = combiner.combine(results)

        assert len(timeline.spans) == 1
        span = timeline.spans[0]
        assert span.title == "Auth refactoring"
        # Start date should be the explicit date, not segment start
        assert span.start_time.date() == date(2024, 1, 2)

    def test_handles_before_and_ongoing_span_dates(self):
        """Test handling of 'before' and 'ongoing' special values."""
        combiner = ResultCombiner("owner/repo")

        results = [
            SegmentInvestigationResult(
                segment=TimeSegment(date(2024, 1, 8), date(2024, 1, 14), 0),
                raw_response="",
                events=[{"title": "Progress update", "type": "milestone"}],
                spans=[{
                    "title": "Long-running migration",
                    "description": "Database migration that started earlier",
                    "type": "feature_development",
                    "start_date": "before",  # Started before this segment
                    "end_date": "ongoing",  # Continues beyond this segment
                    "status": "continuing",
                }],
            ),
        ]

        timeline = combiner.combine(results)

        assert len(timeline.spans) == 1
        span = timeline.spans[0]
        # 'before' should default to segment start
        assert span.start_time.date() == date(2024, 1, 8)

    def test_span_within_single_segment_no_stitching(self):
        """Test that spans completed within a single segment don't need stitching."""
        combiner = ResultCombiner("owner/repo")

        # Single 7-day segment with a span that started and completed within it
        results = [
            SegmentInvestigationResult(
                segment=TimeSegment(date(2024, 1, 1), date(2024, 1, 7), 0),
                raw_response="",
                events=[
                    {"title": "Feature shipped", "type": "release", "timestamp": "2024-01-05T12:00:00Z"}
                ],
                spans=[{
                    "title": "Quick feature",
                    "description": "Small feature development",
                    "type": "feature_development",
                    "start_date": "2024-01-03",
                    "end_date": "2024-01-05",
                    "status": "completed",
                }],
            ),
        ]

        timeline = combiner.combine(results)

        # Should have one span that started Jan 3 and ended with the event
        assert len(timeline.spans) == 1
        span = timeline.spans[0]
        assert span.title == "Quick feature"
        assert span.start_time.date() == date(2024, 1, 3)
        assert span.metadata.get("completed") is True

    def test_incomplete_span_extends_to_later_event(self):
        """Test that incomplete spans extend to the last event, not the first after last_seen."""
        combiner = ResultCombiner("owner/repo")

        results = [
            SegmentInvestigationResult(
                segment=TimeSegment(date(2024, 1, 1), date(2024, 1, 7), 0),
                raw_response="",
                events=[
                    {"title": "Early event", "type": "merge", "timestamp": "2024-01-02T12:00:00Z"},
                    {"title": "Later event", "type": "milestone", "timestamp": "2024-01-06T12:00:00Z"},
                ],
                spans=[{
                    "title": "Ongoing work",
                    "description": "Work that is not yet completed",
                    "type": "feature_development",
                    "start_date": "2024-01-01",
                    "end_date": "ongoing",
                    "status": "continuing",
                }],
            ),
        ]

        timeline = combiner.combine(results)

        assert len(timeline.spans) == 1
        span = timeline.spans[0]
        assert span.title == "Ongoing work"
        # Incomplete span should extend to the LAST event, not the first
        assert span.end_event_id == timeline.events[1].id  # Later event
        assert timeline.events[1].title == "Later event"

    def test_completed_span_ends_at_first_event(self):
        """Test that completed spans end at the first event on/after completion."""
        combiner = ResultCombiner("owner/repo")

        results = [
            SegmentInvestigationResult(
                segment=TimeSegment(date(2024, 1, 1), date(2024, 1, 7), 0),
                raw_response="",
                events=[
                    {"title": "Completion event", "type": "merge", "timestamp": "2024-01-03T12:00:00Z"},
                    {"title": "Later event", "type": "milestone", "timestamp": "2024-01-06T12:00:00Z"},
                ],
                spans=[{
                    "title": "Finished work",
                    "description": "Work that was completed on Jan 3",
                    "type": "feature_development",
                    "start_date": "2024-01-01",
                    "end_date": "2024-01-03",
                    "status": "completed",
                }],
            ),
        ]

        timeline = combiner.combine(results)

        assert len(timeline.spans) == 1
        span = timeline.spans[0]
        assert span.title == "Finished work"
        # Completed span should end at the FIRST event on/after completion
        assert span.end_event_id == timeline.events[0].id  # Completion event
        assert timeline.events[0].title == "Completion event"


class TestNaiveSegmenterStrategy:
    """Integration tests for the full strategy."""

    def test_generates_timeline_with_mock_client(self):
        """Test end-to-end timeline generation with mock client."""
        config = NaiveSegmenterConfig(
            start_date=date(2024, 1, 1),
            end_date=date(2024, 1, 3),
            segment_days=1,
        )

        call_count = 0
        mock_client = MagicMock(spec=GrapevineClient)

        async def mock_ask_async(query, **kwargs):
            nonlocal call_count
            call_count += 1
            # Return JSON response that the parser can handle
            return GrapevineResponse(
                answer=json.dumps({
                    "events": [{
                        "title": f"Event {call_count}",
                        "description": f"Description for event {call_count}",
                        "type": "feature",
                        "confidence": "medium"
                    }],
                    "spans": [],
                    "quiet": False
                }),
                raw={"answer": f"Event {call_count}"},
            )

        mock_client.ask_async = mock_ask_async

        strategy = NaiveSegmenterStrategy(config, mock_client)
        timeline = asyncio.run(strategy.generate("owner/repo"))

        assert call_count == 3  # One call per day
        assert timeline.repo == "owner/repo"
        assert timeline.status == "completed"

    def test_respects_concurrency_limit(self):
        """Test that concurrent client calls are limited."""
        config = NaiveSegmenterConfig(
            start_date=date(2024, 1, 1),
            end_date=date(2024, 1, 10),
            segment_days=1,
            max_concurrent_agents=2,
        )

        concurrent_calls = 0
        max_concurrent = 0
        mock_client = MagicMock(spec=GrapevineClient)

        async def mock_ask_async(query, **kwargs):
            nonlocal concurrent_calls, max_concurrent
            concurrent_calls += 1
            max_concurrent = max(max_concurrent, concurrent_calls)
            # Simulate some work with async sleep
            await asyncio.sleep(0.01)
            concurrent_calls -= 1
            return GrapevineResponse(answer=json.dumps({
                "events": [],
                "spans": [],
                "quiet": True
            }))

        mock_client.ask_async = mock_ask_async

        strategy = NaiveSegmenterStrategy(config, mock_client)
        asyncio.run(strategy.generate("owner/repo"))

        # Max concurrent should not exceed the limit
        assert max_concurrent <= config.max_concurrent_agents
