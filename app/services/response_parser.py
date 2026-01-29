"""Parser for extracting structured events and spans from Grapevine agent responses."""

import json
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any


@dataclass
class ParsedEvent:
    """An event extracted from agent response."""

    title: str
    description: str
    type: str = "feature"
    timestamp: str | None = None
    confidence: str = "medium"
    metadata: dict[str, Any] = field(default_factory=dict)
    sources: list[str] = field(default_factory=list)


@dataclass
class ParsedSpan:
    """A span extracted from agent response."""

    title: str
    description: str
    type: str = "feature_development"
    status: str = "continuing"
    start_date: str | None = None  # YYYY-MM-DD, "before", or None
    end_date: str | None = None  # YYYY-MM-DD, "ongoing", or None
    confidence: str = "medium"
    metadata: dict[str, Any] = field(default_factory=dict)
    sources: list[str] = field(default_factory=list)


@dataclass
class ParsedResponse:
    """Result of parsing an agent response."""

    events: list[ParsedEvent] = field(default_factory=list)
    spans: list[ParsedSpan] = field(default_factory=list)
    raw_content: str = ""
    has_activity: bool = False
    quiet: bool = False
    segment_notes: str = ""


def _extract_json(content: str) -> dict[str, Any] | None:
    """Extract JSON from response, handling markdown code blocks and nested answer fields."""
    data = None

    # Try to find JSON in code block first
    code_block_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', content, re.DOTALL)
    if code_block_match:
        try:
            data = json.loads(code_block_match.group(1))
        except json.JSONDecodeError:
            pass

    # Try to parse the whole content as JSON
    if data is None:
        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            pass

    # Try to find a JSON object anywhere in the content
    if data is None:
        brace_match = re.search(r'\{.*\}', content, re.DOTALL)
        if brace_match:
            try:
                data = json.loads(brace_match.group(0))
            except json.JSONDecodeError:
                pass

    if data is None:
        return None

    # Handle Grapevine's nested response format: {"answer": "{\"events\":[...]}"}
    # The answer field may contain a JSON-encoded string with the actual data
    if "answer" in data and isinstance(data["answer"], str):
        try:
            inner_data = json.loads(data["answer"])
            if isinstance(inner_data, dict):
                # Check if inner data has the expected structure (events/spans)
                if "events" in inner_data or "spans" in inner_data or "quiet" in inner_data:
                    return inner_data
        except json.JSONDecodeError:
            pass

    return data


# Valid timeline event types (from the investigation prompt)
VALID_EVENT_TYPES = {
    "release", "merge", "bugfix", "milestone", "decision", "incident", "other",
    # Additional common types that map to valid types
    "deployment", "pr_merged", "feature", "bug_fix", "fix",
}

# Agent trace event types that should be filtered out
# These come from Grapevine's internal conversation log, not timeline events
AGENT_TRACE_TYPES = {
    "tool_result", "tool_call", "message", "agent_decision",
    "status", "final_answer", "trace_info",
}


def _is_valid_timeline_event(data: dict[str, Any]) -> bool:
    """Check if an event looks like a valid timeline event vs agent trace."""
    event_type = data.get("type", "").lower()

    # Reject known agent trace types
    if event_type in AGENT_TRACE_TYPES:
        return False

    # Require a meaningful title (not default/empty)
    title = data.get("title", "")
    if not title or title == "Untitled event":
        return False

    return True


def _parse_event(data: dict[str, Any]) -> ParsedEvent:
    """Parse a single event from JSON data."""
    artifacts = data.get("artifacts", {})
    metadata = {
        "pr_numbers": artifacts.get("prs", []),
        "issue_numbers": artifacts.get("issues", []),
        "commits": artifacts.get("commits", []),
        "urls": artifacts.get("urls", []),
    }
    # Remove empty lists
    metadata = {k: v for k, v in metadata.items() if v}

    return ParsedEvent(
        title=data.get("title", "Untitled event"),
        description=data.get("description", ""),
        type=data.get("type", "feature"),
        timestamp=data.get("timestamp"),
        confidence=data.get("confidence", "medium"),
        metadata=metadata,
        sources=data.get("sources", []),
    )


def _parse_span(data: dict[str, Any]) -> ParsedSpan:
    """Parse a single span from JSON data."""
    artifacts = data.get("artifacts", {})
    metadata = {
        "pr_numbers": artifacts.get("prs", []),
        "issue_numbers": artifacts.get("issues", []),
        "commits": artifacts.get("commits", []),
        "urls": artifacts.get("urls", []),
    }
    metadata = {k: v for k, v in metadata.items() if v}

    return ParsedSpan(
        title=data.get("title", "Untitled span"),
        description=data.get("description", ""),
        type=data.get("type", "feature_development"),
        status=data.get("status", "continuing"),
        start_date=data.get("start_date"),
        end_date=data.get("end_date"),
        confidence=data.get("confidence", "medium"),
        metadata=metadata,
        sources=data.get("sources", []),
    )


class GrapevineResponseParser:
    """Parses JSON responses from Grapevine's ask_agent into structured data."""

    def __init__(self, segment_date: date | None = None):
        self.segment_date = segment_date

    def parse(self, content: str) -> ParsedResponse:
        """Parse agent response content into structured events and spans."""
        if not content or not content.strip():
            return ParsedResponse(raw_content=content, quiet=True)

        result = ParsedResponse(raw_content=content)

        # Extract JSON from response
        data = _extract_json(content)

        if data is None:
            # Failed to parse JSON - treat as quiet/no data
            result.quiet = True
            result.segment_notes = "Failed to parse response as JSON"
            return result

        # Check quiet flag
        result.quiet = data.get("quiet", False)
        result.segment_notes = data.get("segment_notes", "")
        result.has_activity = not result.quiet

        # Parse events, filtering out agent trace events
        for event_data in data.get("events", []):
            if _is_valid_timeline_event(event_data):
                result.events.append(_parse_event(event_data))

        # Parse spans
        for span_data in data.get("spans", []):
            result.spans.append(_parse_span(span_data))

        # If we got events or spans, we have activity
        if result.events or result.spans:
            result.has_activity = True

        return result


def parse_agent_response(
    content: str,
    segment_date: date | None = None,
) -> dict[str, Any]:
    """Convenience function to parse Grapevine agent response."""
    parser = GrapevineResponseParser(segment_date=segment_date)
    result = parser.parse(content)

    return {
        "events": [
            {
                "title": e.title,
                "description": e.description,
                "type": e.type,
                "timestamp": e.timestamp,
                "confidence": e.confidence,
                "metadata": e.metadata,
                "sources": e.sources,
            }
            for e in result.events
        ],
        "spans": [
            {
                "title": s.title,
                "description": s.description,
                "type": s.type,
                "status": s.status,
                "start_date": s.start_date,
                "end_date": s.end_date,
                "confidence": s.confidence,
                "metadata": s.metadata,
                "sources": s.sources,
            }
            for s in result.spans
        ],
        "has_activity": result.has_activity,
        "quiet": result.quiet,
        "segment_notes": result.segment_notes,
        "raw_content": result.raw_content,
    }
