"""Tests for the Grapevine response parser."""

import json
from datetime import date

import pytest

from app.services.response_parser import (
    GrapevineResponseParser,
    ParsedEvent,
    ParsedSpan,
    parse_agent_response,
    _extract_json,
)


class TestExtractJson:
    """Tests for JSON extraction from various formats."""

    def test_extracts_from_code_block(self):
        """Test extraction from markdown code block."""
        content = '''Some text before
```json
{"events": [], "spans": [], "quiet": true}
```
Some text after'''
        result = _extract_json(content)
        assert result is not None
        assert result["quiet"] is True

    def test_extracts_from_code_block_without_json_tag(self):
        """Test extraction from code block without json tag."""
        content = '''```
{"events": [{"title": "Test"}]}
```'''
        result = _extract_json(content)
        assert result is not None
        assert len(result["events"]) == 1

    def test_extracts_raw_json(self):
        """Test extraction of raw JSON content."""
        content = '{"events": [], "spans": [], "quiet": false}'
        result = _extract_json(content)
        assert result is not None
        assert result["quiet"] is False

    def test_extracts_json_from_mixed_content(self):
        """Test extraction when JSON is embedded in text."""
        content = 'Here is the result: {"events": [{"title": "Found"}]} end of response'
        result = _extract_json(content)
        assert result is not None
        assert result["events"][0]["title"] == "Found"

    def test_returns_none_for_invalid_json(self):
        """Test handling of invalid JSON."""
        content = 'This is not JSON at all'
        result = _extract_json(content)
        assert result is None

    def test_extracts_nested_json_from_answer_field(self):
        """Test extraction when events are in a nested JSON string inside 'answer' field.

        This handles Grapevine's response format: {"answer": "{\"events\":[...]}"}
        """
        inner_json = json.dumps({
            "events": [{"title": "Test Event", "type": "feature"}],
            "spans": [],
            "quiet": False
        })
        content = json.dumps({"answer": inner_json})
        result = _extract_json(content)
        assert result is not None
        assert "events" in result
        assert len(result["events"]) == 1
        assert result["events"][0]["title"] == "Test Event"

    def test_nested_answer_field_without_events_returns_outer(self):
        """Test that non-event answer field returns outer structure."""
        content = json.dumps({"answer": "Just a plain text answer", "other": "data"})
        result = _extract_json(content)
        assert result is not None
        assert result.get("answer") == "Just a plain text answer"
        assert result.get("other") == "data"

    def test_returns_none_for_malformed_json(self):
        """Test handling of malformed JSON."""
        content = '{"events": [{"title": "Unclosed'
        result = _extract_json(content)
        assert result is None


class TestGrapevineResponseParser:
    """Tests for parsing agent responses."""

    def test_parses_empty_response(self):
        """Test handling of empty response."""
        parser = GrapevineResponseParser()
        result = parser.parse("")

        assert result.events == []
        assert result.spans == []
        assert result.quiet is True

    def test_parses_whitespace_only_response(self):
        """Test handling of whitespace-only response."""
        parser = GrapevineResponseParser()
        result = parser.parse("   \n\t  ")

        assert result.events == []
        assert result.spans == []
        assert result.quiet is True

    def test_detects_quiet_flag(self):
        """Test detection of quiet flag in JSON."""
        parser = GrapevineResponseParser()
        content = json.dumps({
            "events": [],
            "spans": [],
            "quiet": True,
            "segment_notes": "No activity found in this period"
        })

        result = parser.parse(content)

        assert result.quiet is True
        assert result.has_activity is False
        assert result.segment_notes == "No activity found in this period"

    def test_parses_events(self):
        """Test parsing of events from JSON."""
        parser = GrapevineResponseParser()
        content = json.dumps({
            "events": [
                {
                    "title": "Shipped v2.0 release",
                    "type": "release",
                    "description": "Major release with breaking changes",
                    "timestamp": "2024-01-15T10:30:00Z",
                    "confidence": "high",
                    "artifacts": {
                        "prs": [123, 124],
                        "commits": ["abc1234"]
                    },
                    "sources": ["github", "slack"]
                }
            ],
            "spans": [],
            "quiet": False
        })

        result = parser.parse(content)

        assert result.has_activity is True
        assert len(result.events) == 1
        event = result.events[0]
        assert event.title == "Shipped v2.0 release"
        assert event.type == "release"
        assert event.description == "Major release with breaking changes"
        assert event.timestamp == "2024-01-15T10:30:00Z"
        assert event.confidence == "high"
        assert event.metadata["pr_numbers"] == [123, 124]
        assert event.metadata["commits"] == ["abc1234"]
        assert event.sources == ["github", "slack"]

    def test_parses_spans(self):
        """Test parsing of spans from JSON."""
        parser = GrapevineResponseParser()
        content = json.dumps({
            "events": [],
            "spans": [
                {
                    "title": "Investigating auth failures",
                    "type": "bug_investigation",
                    "description": "Team debugging login issues",
                    "status": "continuing",
                    "confidence": "medium",
                    "artifacts": {
                        "issues": [456]
                    },
                    "sources": ["linear"]
                }
            ],
            "quiet": False
        })

        result = parser.parse(content)

        assert result.has_activity is True
        assert len(result.spans) == 1
        span = result.spans[0]
        assert span.title == "Investigating auth failures"
        assert span.type == "bug_investigation"
        assert span.status == "continuing"
        assert span.confidence == "medium"
        assert span.metadata["issue_numbers"] == [456]
        assert span.sources == ["linear"]

    def test_parses_span_status_values(self):
        """Test that different span status values are parsed correctly."""
        parser = GrapevineResponseParser()

        for status in ["started", "continuing", "completed"]:
            content = json.dumps({
                "events": [],
                "spans": [{"title": "Work", "status": status}],
                "quiet": False
            })
            result = parser.parse(content)
            assert result.spans[0].status == status

    def test_parses_span_start_and_end_dates(self):
        """Test that start_date and end_date are parsed from spans."""
        parser = GrapevineResponseParser()
        content = json.dumps({
            "events": [],
            "spans": [{
                "title": "Multi-day work",
                "description": "Work spanning several days",
                "type": "feature_development",
                "start_date": "2024-01-10",
                "end_date": "2024-01-15",
                "status": "completed",
            }],
            "quiet": False
        })

        result = parser.parse(content)

        assert len(result.spans) == 1
        span = result.spans[0]
        assert span.start_date == "2024-01-10"
        assert span.end_date == "2024-01-15"

    def test_parses_span_with_before_and_ongoing_dates(self):
        """Test parsing spans with 'before' and 'ongoing' special values."""
        parser = GrapevineResponseParser()
        content = json.dumps({
            "events": [],
            "spans": [{
                "title": "Long-running work",
                "start_date": "before",
                "end_date": "ongoing",
                "status": "continuing",
            }],
            "quiet": False
        })

        result = parser.parse(content)

        assert len(result.spans) == 1
        span = result.spans[0]
        assert span.start_date == "before"
        assert span.end_date == "ongoing"

    def test_parses_span_with_missing_dates(self):
        """Test that spans without dates have None for start_date/end_date."""
        parser = GrapevineResponseParser()
        content = json.dumps({
            "events": [],
            "spans": [{"title": "Work without dates", "status": "started"}],
            "quiet": False
        })

        result = parser.parse(content)

        assert len(result.spans) == 1
        span = result.spans[0]
        assert span.start_date is None
        assert span.end_date is None

    def test_handles_missing_optional_fields(self):
        """Test handling of events/spans with minimal fields."""
        parser = GrapevineResponseParser()
        content = json.dumps({
            "events": [{"title": "Minimal event"}],
            "spans": [{"title": "Minimal span"}],
            "quiet": False
        })

        result = parser.parse(content)

        assert len(result.events) == 1
        event = result.events[0]
        assert event.title == "Minimal event"
        assert event.description == ""
        assert event.type == "feature"
        assert event.timestamp is None
        assert event.confidence == "medium"
        assert event.metadata == {}
        assert event.sources == []

        assert len(result.spans) == 1
        span = result.spans[0]
        assert span.title == "Minimal span"
        assert span.status == "continuing"

    def test_handles_empty_artifacts(self):
        """Test that empty artifact arrays are not included in metadata."""
        parser = GrapevineResponseParser()
        content = json.dumps({
            "events": [{
                "title": "Event",
                "artifacts": {
                    "prs": [],
                    "commits": [],
                    "issues": [],
                    "urls": []
                }
            }],
            "spans": [],
            "quiet": False
        })

        result = parser.parse(content)
        # Empty lists should be filtered out
        assert result.events[0].metadata == {}

    def test_handles_malformed_json_gracefully(self):
        """Test graceful handling of unparseable content."""
        parser = GrapevineResponseParser()
        content = "This is plain text that cannot be parsed as JSON"

        result = parser.parse(content)

        assert result.quiet is True
        assert result.segment_notes == "Failed to parse response as JSON"
        assert result.has_activity is False

    def test_filters_out_agent_trace_events(self):
        """Test that agent trace events (tool_call, message, etc.) are filtered out."""
        parser = GrapevineResponseParser()
        content = json.dumps({
            "events": [
                # Agent trace events - should be filtered
                {"type": "tool_result", "title": "Untitled event"},
                {"type": "message", "title": "Untitled event"},
                {"type": "agent_decision", "title": "Untitled event"},
                {"type": "tool_call", "title": "Untitled event"},
                {"type": "status", "title": "Untitled event"},
                {"type": "final_answer", "title": "Untitled event"},
                # Valid timeline event - should be kept
                {"title": "Shipped v2.0 release", "type": "release", "description": "Major release"},
            ],
            "spans": [],
            "quiet": False
        })

        result = parser.parse(content)

        # Only the valid timeline event should remain
        assert len(result.events) == 1
        assert result.events[0].title == "Shipped v2.0 release"
        assert result.events[0].type == "release"

    def test_filters_out_untitled_events(self):
        """Test that events with 'Untitled event' title are filtered out."""
        parser = GrapevineResponseParser()
        content = json.dumps({
            "events": [
                {"title": "Untitled event", "type": "feature"},
                {"title": "", "type": "release"},
                {"title": "Valid event", "type": "merge"},
            ],
            "spans": [],
            "quiet": False
        })

        result = parser.parse(content)

        # Only the event with a real title should remain
        assert len(result.events) == 1
        assert result.events[0].title == "Valid event"

    def test_has_activity_true_when_events_present(self):
        """Test that has_activity is true when events exist."""
        parser = GrapevineResponseParser()
        content = json.dumps({
            "events": [{"title": "Event"}],
            "spans": [],
            "quiet": True  # Even with quiet=True, events mean activity
        })

        result = parser.parse(content)
        assert result.has_activity is True

    def test_has_activity_true_when_spans_present(self):
        """Test that has_activity is true when spans exist."""
        parser = GrapevineResponseParser()
        content = json.dumps({
            "events": [],
            "spans": [{"title": "Span"}],
            "quiet": True  # Even with quiet=True, spans mean activity
        })

        result = parser.parse(content)
        assert result.has_activity is True

    def test_extracts_json_from_code_block(self):
        """Test parsing JSON wrapped in markdown code block."""
        parser = GrapevineResponseParser()
        content = '''Here is what I found:

```json
{
  "events": [{"title": "Code block event"}],
  "spans": [],
  "quiet": false
}
```

That's all.'''

        result = parser.parse(content)

        assert len(result.events) == 1
        assert result.events[0].title == "Code block event"


class TestParseAgentResponseFunction:
    """Tests for the convenience function."""

    def test_returns_dict_format(self):
        """Test that the function returns correct dict format."""
        content = json.dumps({
            "events": [{"title": "Test event"}],
            "spans": [],
            "quiet": False
        })
        result = parse_agent_response(content)

        assert "events" in result
        assert "spans" in result
        assert "has_activity" in result
        assert "quiet" in result
        assert "segment_notes" in result
        assert "raw_content" in result

    def test_accepts_segment_date(self):
        """Test that segment date is accepted."""
        content = json.dumps({"events": [], "spans": [], "quiet": True})
        result = parse_agent_response(
            content,
            segment_date=date(2024, 1, 15),
        )

        assert result is not None

    def test_events_have_correct_structure(self):
        """Test that parsed events have all required fields."""
        content = json.dumps({
            "events": [{
                "title": "Test event",
                "description": "Description here",
                "type": "release",
                "confidence": "high",
                "sources": ["github"]
            }],
            "spans": [],
            "quiet": False
        })
        result = parse_agent_response(content)

        assert len(result["events"]) == 1
        event = result["events"][0]
        assert event["title"] == "Test event"
        assert event["description"] == "Description here"
        assert event["type"] == "release"
        assert event["confidence"] == "high"
        assert event["sources"] == ["github"]
        assert "metadata" in event
        assert "timestamp" in event

    def test_spans_have_correct_structure(self):
        """Test that parsed spans have all required fields."""
        content = json.dumps({
            "events": [],
            "spans": [{
                "title": "Development work",
                "description": "Building new feature",
                "type": "feature_development",
                "status": "started",
                "start_date": "2024-01-10",
                "end_date": "2024-01-12",
                "confidence": "medium",
                "sources": ["notion"]
            }],
            "quiet": False
        })
        result = parse_agent_response(content)

        assert len(result["spans"]) == 1
        span = result["spans"][0]
        assert span["title"] == "Development work"
        assert span["description"] == "Building new feature"
        assert span["type"] == "feature_development"
        assert span["status"] == "started"
        assert span["start_date"] == "2024-01-10"
        assert span["end_date"] == "2024-01-12"
        assert span["confidence"] == "medium"
        assert span["sources"] == ["notion"]
        assert "metadata" in span

    def test_quiet_and_segment_notes_passed_through(self):
        """Test that quiet flag and segment notes are included."""
        content = json.dumps({
            "events": [],
            "spans": [],
            "quiet": True,
            "segment_notes": "Weekend - no development activity"
        })
        result = parse_agent_response(content)

        assert result["quiet"] is True
        assert result["segment_notes"] == "Weekend - no development activity"
        assert result["has_activity"] is False
