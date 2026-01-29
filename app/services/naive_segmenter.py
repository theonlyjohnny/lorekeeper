"""
Naive segmenter strategy for timeline generation.

This strategy splits the time range into fixed-size segments (e.g., daily)
and investigates each segment independently using the Grapevine API.

"Naive" because it uses simple time-based segmentation with no respect to
other heuristics like activity density, release cycles, or natural boundaries.
"""

import asyncio
import json
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

from app.models import Event, Span, Timeline
from app.services.grapevine_client import GrapevineClient
from app.services.response_parser import parse_agent_response


# Debug data directory
DEBUG_DATA_DIR = Path(__file__).parent.parent.parent.parent / "data" / "debug"


@dataclass
class TimeSegment:
    """A single time segment to investigate."""

    start_date: date
    end_date: date
    index: int

    @property
    def date_range_str(self) -> str:
        """Format as YYYY-MM-DD for queries."""
        if self.start_date == self.end_date:
            return self.start_date.isoformat()
        return f"{self.start_date.isoformat()} to {self.end_date.isoformat()}"


@dataclass
class SegmentInvestigationResult:
    """Result from investigating a single time segment."""

    segment: TimeSegment
    raw_response: str
    events: list[dict[str, Any]] = field(default_factory=list)
    spans: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None


@dataclass
class NaiveSegmenterConfig:
    """Configuration for the naive segmenter strategy."""

    # Time range
    start_date: date = field(default_factory=lambda: date(2024, 1, 1))
    end_date: date = field(default_factory=date.today)

    # Segmentation fidelity (naive: just split into equal chunks)
    segment_days: int = 7  # 7 day segments for better multi-day span detection

    # Query context
    provenance: str | None = None  # e.g., repo name for filtering

    # Concurrency settings
    max_concurrent_agents: int = 5

    # Grapevine API settings
    fast: bool = False
    verbosity: str = "medium"  # low, medium, high
    level_of_thinking: str = "medium"  # minimal, low, medium, high

    # Retry settings for transient errors (5xx)
    max_retries: int = 3
    initial_retry_delay: float = 1.0  # seconds, doubles each retry

    # Debug mode
    debug: bool = False


class TimeRangeSegmenter:
    """Splits a time range into fixed-size segments."""

    def __init__(self, config: NaiveSegmenterConfig):
        self.config = config

    def segment(self) -> list[TimeSegment]:
        """Split the configured time range into equal segments."""
        segments = []
        current = self.config.start_date
        index = 0

        while current <= self.config.end_date:
            segment_end = min(
                current + timedelta(days=self.config.segment_days - 1),
                self.config.end_date,
            )
            segments.append(
                TimeSegment(start_date=current, end_date=segment_end, index=index)
            )
            current = segment_end + timedelta(days=1)
            index += 1

        return segments


class SegmentInvestigator:
    """Investigates what occurred in a specific time segment using Grapevine."""

    def __init__(
        self,
        config: NaiveSegmenterConfig,
        client: GrapevineClient,
        repo: str,
        debug_callback: callable | None = None,
    ):
        self.config = config
        self.client = client
        self.repo = repo
        self.debug_callback = debug_callback

    def _debug(self, message: str) -> None:
        """Output debug message if debug callback is set."""
        if self.debug_callback:
            self.debug_callback(message)

    def _build_investigation_prompt(self, segment: TimeSegment) -> str:
        """Build the prompt for investigating a time segment."""
        return f"""You are generating a timeline history for the repository {self.repo}, focusing on the date range {segment.date_range_str}.

Your goal is to understand what happened and why, then report your findings as structured JSON. Be thorough - quality matters more than speed.

## Your Process

**Phase 1 - Collect**: Find all documents and artifacts that fall within or reference this time period. Build a comprehensive inventory - commits, PRs, issues, messages, docs, everything. Don't analyze yet, just gather.

**Phase 2 - Pull Threads**: Starting from your collected documents, pull on the causal threads. When a PR mentions an issue, understand why that issue existed. When a commit references a discussion, understand what decision was made. Follow references not just to collect more documents, but to answer: what led to what, and why?

Your goal is to reconstruct the narrative - the chain of problems, decisions, and actions that connect these artifacts into a coherent story of what happened.

## Output

Return ONLY valid JSON:

```json
{{
  "events": [
    {{
      "title": "Past tense, concise (e.g., 'Shipped v2.0 release')",
      "type": "release|merge|bugfix|milestone|decision|incident|other",
      "description": "2-3 sentences: what happened AND why it mattered",
      "timestamp": "ISO8601 if known, otherwise null",
      "confidence": "high|medium|low",
      "artifacts": {{
        "prs": [123],
        "commits": ["abc1234"],
        "issues": [456],
        "urls": ["https://..."]
      }},
      "sources": ["github", "slack", "linear", "notion"]
    }}
  ],
  "spans": [
    {{
      "title": "Present participle (e.g., 'Investigating auth failures')",
      "type": "feature_development|bug_investigation|refactoring|planning|incident_response|other",
      "description": "What progress or activity occurred in this segment",
      "start_date": "YYYY-MM-DD when work began, or 'before' if started before this segment",
      "end_date": "YYYY-MM-DD when work ended, or 'ongoing' if continues beyond this segment",
      "status": "started|continuing|completed",
      "confidence": "high|medium|low",
      "artifacts": {{}},
      "sources": []
    }}
  ],
  "quiet": false,
  "segment_notes": "Optional: data gaps, observations, or context"
}}
```

## Definitions

**Events**: Point-in-time occurrences - something shipped, was decided, or concluded. Consolidate related changes into meaningful events rather than listing every commit - focus on significant milestones.

**Spans**: Durational work extending across time. Look for work that spans MULTIPLE DAYS within this segment.
- `start_date`: The specific date work began (YYYY-MM-DD), or "before" if it started before this segment
- `end_date`: The specific date work ended (YYYY-MM-DD), or "ongoing" if it continues beyond this segment
- `status`: "started" (began this segment), "continuing" (already in progress), "completed" (finished this segment)

**Confidence**:
- `high`: Multiple sources or explicit evidence
- `medium`: Single clear source or reasonable inference
- `low`: Indirect signals

## Guidelines

- Your value is narrative and the "why" - raw history exists elsewhere
- CONSOLIDATE related work: prefer fewer, more meaningful events over many small ones
- For spans, identify actual date ranges - don't default to single-day spans unless the work truly was one day
- Include `sources` to show corroboration
- Omit empty arrays entirely
- If nothing significant: `quiet: true` with explanation in `segment_notes`
- Don't invent - if data is sparse, say so
- Artifacts must be real IDs you found"""

    async def investigate(self, segment: TimeSegment) -> SegmentInvestigationResult:
        """Investigate a single time segment."""
        prompt = self._build_investigation_prompt(segment)

        self._debug(f"\n{'='*60}")
        self._debug(f"SEGMENT {segment.index}: {segment.date_range_str}")
        self._debug(f"{'='*60}")

        last_error: Exception | None = None
        retry_delay = self.config.initial_retry_delay

        for attempt in range(self.config.max_retries + 1):
            try:
                # Call Grapevine API
                if attempt == 0:
                    self._debug("  Calling Grapevine API...")
                else:
                    self._debug(f"  Retry attempt {attempt}/{self.config.max_retries}...")

                response = await self.client.ask_async(
                    prompt,
                    fast=self.config.fast,
                    verbosity=self.config.verbosity,
                    reasoning_effort=self.config.level_of_thinking,
                )

                # Debug: show raw response
                raw_answer = response.answer if response.answer else "(empty response)"
                self._debug(f"  Raw response length: {len(raw_answer)} chars")
                if len(raw_answer) > 500:
                    self._debug(f"  Response preview:\n    {raw_answer[:500]}...")
                else:
                    self._debug(f"  Full response:\n    {raw_answer}")

                # Parse the response into structured events/spans
                parsed = self._parse_response(response.answer, segment)

                # Debug: show parse results
                self._debug(f"  Parse results:")
                self._debug(f"    Events: {len(parsed.events)}")
                self._debug(f"    Spans: {len(parsed.spans)}")
                if parsed.error:
                    self._debug(f"    Error: {parsed.error}")

                return parsed

            except httpx.HTTPStatusError as e:
                last_error = e
                # Only retry on 5xx server errors
                if e.response.status_code >= 500:
                    if attempt < self.config.max_retries:
                        self._debug(
                            f"  Server error {e.response.status_code}, "
                            f"retrying in {retry_delay:.1f}s..."
                        )
                        await asyncio.sleep(retry_delay)
                        retry_delay *= 2  # Exponential backoff
                        continue
                    else:
                        self._debug(
                            f"  Server error {e.response.status_code}, "
                            f"max retries ({self.config.max_retries}) exceeded"
                        )
                else:
                    # Non-5xx error, don't retry
                    self._debug(f"  HTTP error {e.response.status_code}: {str(e)}")
                break

            except Exception as e:
                last_error = e
                self._debug(f"  ERROR: {str(e)}")
                break

        # All retries failed or non-retryable error
        return SegmentInvestigationResult(
            segment=segment,
            raw_response="",
            error=str(last_error) if last_error else "Unknown error",
        )

    def _parse_response(
        self, raw_text: str, segment: TimeSegment
    ) -> SegmentInvestigationResult:
        """Parse Grapevine response into structured events and spans."""
        result = SegmentInvestigationResult(
            segment=segment,
            raw_response=raw_text,
        )

        # Parse natural language response using the response parser
        if raw_text:
            parsed = parse_agent_response(raw_text, segment.start_date)
            result.events = parsed.get("events", [])
            result.spans = parsed.get("spans", [])

        return result


class ResultCombiner:
    """Combines investigation results into a unified Timeline."""

    def __init__(self, repo: str):
        self.repo = repo
        self.seen_events: set[str] = set()  # Dedupe by title+date
        self.span_tracking: dict[str, dict[str, Any]] = {}  # Track ongoing spans

    def combine(self, results: list[SegmentInvestigationResult]) -> Timeline:
        """Combine all segment results into a Timeline."""
        all_events: list[Event] = []
        all_spans: list[Span] = []

        # Sort results by date
        sorted_results = sorted(results, key=lambda r: r.segment.start_date)

        for result in sorted_results:
            if result.error:
                continue

            # Process events from this segment
            for event_data in result.events:
                event = self._create_event(event_data, result.segment)
                if event and self._is_unique_event(event):
                    all_events.append(event)
                    self.seen_events.add(self._event_key(event))

            # Process spans - track ongoing work across segments
            for span_data in result.spans:
                self._track_span(span_data, result.segment)

        # Finalize spans that were being tracked
        all_spans = self._finalize_spans(all_events)

        now = datetime.now()
        return Timeline(
            id=str(uuid.uuid4())[:8],
            repo=self.repo,
            created_at=now,
            updated_at=now,
            status="completed",
            events=sorted(all_events, key=lambda e: e.timestamp),
            spans=all_spans,
        )

    def _create_event(
        self, event_data: dict[str, Any], segment: TimeSegment
    ) -> Event | None:
        """Create an Event from raw event data."""
        if not event_data:
            return None

        # Extract or infer timestamp
        timestamp = event_data.get("timestamp")
        if timestamp:
            if isinstance(timestamp, str):
                parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
                # Normalize to naive datetime (strip timezone) for consistent comparison
                timestamp = parsed.replace(tzinfo=None)
        else:
            # Use segment date as fallback
            timestamp = datetime.combine(segment.start_date, datetime.min.time())

        # Map event type
        event_type = self._map_event_type(event_data.get("type", ""))

        # Build metadata, including new fields
        metadata = event_data.get("metadata", {})
        if event_data.get("confidence"):
            metadata["confidence"] = event_data["confidence"]
        if event_data.get("sources"):
            metadata["sources"] = event_data["sources"]

        return Event(
            id=f"evt-{uuid.uuid4().hex[:6]}",
            timestamp=timestamp,
            type=event_type,
            title=event_data.get("title", "Untitled event"),
            description=event_data.get("description", event_data.get("why", "")),
            metadata=metadata,
        )

    def _map_event_type(self, raw_type: str) -> str:
        """Map raw event types to our schema types."""
        type_mapping = {
            "release": "release",
            "deployment": "release",
            "merge": "merge",
            "pr_merged": "merge",
            "feature": "feature",
            "bugfix": "bugfix",
            "bug_fix": "bugfix",
            "fix": "bugfix",
            "milestone": "milestone",
            "decision": "milestone",
        }
        return type_mapping.get(raw_type.lower(), "feature")

    def _is_unique_event(self, event: Event) -> bool:
        """Check if this event is unique (not a duplicate)."""
        return self._event_key(event) not in self.seen_events

    def _event_key(self, event: Event) -> str:
        """Generate a deduplication key for an event."""
        date_str = event.timestamp.date().isoformat()
        return f"{event.title.lower()}:{date_str}"

    def _parse_span_date(
        self, date_str: str | None, segment: TimeSegment, is_start: bool
    ) -> date:
        """Parse a span date string into a date object.

        Args:
            date_str: The date string ("YYYY-MM-DD", "before", "ongoing", or None)
            segment: The current segment for fallback defaults
            is_start: True if parsing start_date, False for end_date

        Returns:
            A date object
        """
        if date_str is None:
            # Default to segment boundaries
            return segment.start_date if is_start else segment.end_date

        if date_str == "before":
            # Work started before this segment - use segment start as best estimate
            return segment.start_date

        if date_str == "ongoing":
            # Work continues beyond this segment - use segment end
            return segment.end_date

        # Try to parse as ISO date
        try:
            return datetime.strptime(date_str, "%Y-%m-%d").date()
        except ValueError:
            # Fall back to segment boundary
            return segment.start_date if is_start else segment.end_date

    def _track_span(self, span_data: dict[str, Any], segment: TimeSegment) -> None:
        """Track an ongoing span across segments using status field and explicit dates."""
        title = span_data.get("title", "Untitled work")
        span_key = title.lower()
        status = span_data.get("status", "continuing")

        # Parse explicit dates if provided by agent
        explicit_start = self._parse_span_date(
            span_data.get("start_date"), segment, is_start=True
        )
        explicit_end = self._parse_span_date(
            span_data.get("end_date"), segment, is_start=False
        )

        if span_key in self.span_tracking:
            # Update existing span
            # Use the later of: existing last_seen or explicit_end
            current_last_seen = self.span_tracking[span_key]["last_seen"]
            self.span_tracking[span_key]["last_seen"] = max(current_last_seen, explicit_end)

            # Append any new context
            if span_data.get("description"):
                self.span_tracking[span_key]["descriptions"].append(
                    span_data["description"]
                )
            # Mark as completed if status indicates
            if status == "completed":
                self.span_tracking[span_key]["completed"] = True
                self.span_tracking[span_key]["completed_date"] = explicit_end
        else:
            # Start tracking new span (for "started" or "continuing" status)
            self.span_tracking[span_key] = {
                "title": title,
                "type": span_data.get("type", "feature_development"),
                "start_date": explicit_start,
                "last_seen": explicit_end,
                "descriptions": [span_data.get("description", "")],
                "metadata": span_data.get("metadata", {}),
                "confidence": span_data.get("confidence", "medium"),
                "sources": span_data.get("sources", []),
                "completed": status == "completed",
                "completed_date": explicit_end if status == "completed" else None,
            }

    def _finalize_spans(self, events: list[Event]) -> list[Span]:
        """Convert tracked spans into Span objects."""
        spans = []

        for span_data in self.span_tracking.values():
            # Find an event to end this span at
            end_event = self._find_ending_event(span_data, events)
            if not end_event:
                continue

            # Combine descriptions into a coherent narrative
            descriptions = [d for d in span_data["descriptions"] if d]
            combined_desc = " ".join(descriptions) if descriptions else ""

            span_type = self._map_span_type(span_data.get("type", ""))

            # Build metadata, including new fields
            metadata = span_data.get("metadata", {})
            if span_data.get("confidence"):
                metadata["confidence"] = span_data["confidence"]
            if span_data.get("sources"):
                metadata["sources"] = span_data["sources"]
            if span_data.get("completed"):
                metadata["completed"] = True

            spans.append(
                Span(
                    id=f"span-{uuid.uuid4().hex[:6]}",
                    start_time=datetime.combine(
                        span_data["start_date"], datetime.min.time()
                    ),
                    end_event_id=end_event.id,
                    type=span_type,
                    title=span_data["title"],
                    description=combined_desc,
                    metadata=metadata,
                )
            )

        return spans

    def _find_ending_event(
        self, span_data: dict[str, Any], events: list[Event]
    ) -> Event | None:
        """Find an appropriate event to end a span.

        For completed spans: find the first event on or after the completion date.
        For incomplete spans: extend to a later event to give meaningful duration.
        """
        last_seen = span_data["last_seen"]
        is_completed = span_data.get("completed", False)

        # Find events on or after the last seen date
        candidates = [
            e
            for e in events
            if e.timestamp.date() >= last_seen
        ]

        if not candidates:
            # Fallback to the last event overall
            return max(events, key=lambda e: e.timestamp) if events else None

        if is_completed:
            # For completed spans, use the first event on/after completion
            return min(candidates, key=lambda e: e.timestamp)

        # For incomplete spans, extend to the last candidate event
        # This gives ongoing work a more meaningful duration
        return max(candidates, key=lambda e: e.timestamp)

    def _map_span_type(self, raw_type: str) -> str:
        """Map raw span types to our schema types."""
        type_mapping = {
            "feature_development": "feature_development",
            "feature": "feature_development",
            "development": "feature_development",
            "bug_investigation": "bug_investigation",
            "debugging": "bug_investigation",
            "investigation": "bug_investigation",
            "refactoring": "refactoring",
            "refactor": "refactoring",
            "cleanup": "refactoring",
            "planning": "planning",
            "design": "planning",
            "discussion": "planning",
        }
        return type_mapping.get(raw_type.lower(), "feature_development")


class NaiveSegmenterStrategy:
    """
    Naive time-based segmentation strategy for timeline generation.

    Splits the time range into fixed-size segments and investigates each
    independently. Called "naive" because it doesn't use smarter heuristics
    like activity density or natural boundaries.

    Usage:
        client = GrapevineClient()
        strategy = NaiveSegmenterStrategy(
            config=NaiveSegmenterConfig(
                start_date=date(2024, 1, 1),
                end_date=date(2024, 6, 30),
                segment_days=1,  # daily segments
                provenance="owner/repo",
            ),
            client=client,
        )
        timeline = await strategy.generate("owner/repo")
    """

    def __init__(
        self,
        config: NaiveSegmenterConfig,
        client: GrapevineClient,
        debug_callback: callable | None = None,
    ):
        self.config = config
        self.client = client
        self.debug_callback = debug_callback

    def _debug(self, message: str) -> None:
        """Output debug message if debug callback is set."""
        if self.debug_callback:
            self.debug_callback(message)

    async def generate(self, repo: str) -> Timeline:
        """
        Generate a timeline for the specified repository.

        This will:
        1. Segment the time range into fixed-size chunks
        2. Launch parallel investigations for each segment
        3. Combine all results into a unified timeline
        """
        # Step 1: Segment the time range
        segmenter = TimeRangeSegmenter(self.config)
        segments = segmenter.segment()

        self._debug(f"\n{'#'*60}")
        self._debug(f"TIMELINE GENERATION DEBUG")
        self._debug(f"{'#'*60}")
        self._debug(f"Repository: {repo}")
        self._debug(f"Date range: {self.config.start_date} to {self.config.end_date}")
        self._debug(f"Segment size: {self.config.segment_days} day(s)")
        self._debug(f"Total segments: {len(segments)}")
        self._debug(f"Max concurrent: {self.config.max_concurrent_agents}")
        self._debug(f"Fast mode: {self.config.fast}")
        self._debug(f"Verbosity: {self.config.verbosity}")
        self._debug(f"Level of thinking: {self.config.level_of_thinking}")

        # Step 2: Investigate each segment (with concurrency limit)
        investigator = SegmentInvestigator(
            self.config, self.client, repo, debug_callback=self.debug_callback
        )
        results = await self._investigate_all(investigator, segments)

        # Debug: summary of investigation results
        self._debug(f"\n{'='*60}")
        self._debug("INVESTIGATION SUMMARY")
        self._debug(f"{'='*60}")
        total_events = sum(len(r.events) for r in results)
        total_spans = sum(len(r.spans) for r in results)
        errors = [r for r in results if r.error]
        self._debug(f"Segments processed: {len(results)}")
        self._debug(f"Total events found (pre-dedup): {total_events}")
        self._debug(f"Total spans found (pre-dedup): {total_spans}")
        self._debug(f"Segments with errors: {len(errors)}")
        if errors:
            for r in errors:
                self._debug(f"  - Segment {r.segment.index} ({r.segment.date_range_str}): {r.error}")

        # Step 3: Combine results into timeline
        combiner = ResultCombiner(repo)
        timeline = combiner.combine(results)

        # Save raw (pre-dedupe) results for debugging
        self._save_raw_results(timeline.id, repo, results)

        self._debug(f"\n{'='*60}")
        self._debug("FINAL TIMELINE")
        self._debug(f"{'='*60}")
        self._debug(f"Events (after dedup): {len(timeline.events)}")
        self._debug(f"Spans (finalized): {len(timeline.spans)}")

        return timeline

    async def _investigate_all(
        self,
        investigator: SegmentInvestigator,
        segments: list[TimeSegment],
    ) -> list[SegmentInvestigationResult]:
        """Investigate all segments with concurrency limiting."""
        semaphore = asyncio.Semaphore(self.config.max_concurrent_agents)

        async def bounded_investigate(segment: TimeSegment) -> SegmentInvestigationResult:
            async with semaphore:
                return await investigator.investigate(segment)

        tasks = [bounded_investigate(segment) for segment in segments]
        results = await asyncio.gather(*tasks)

        return list(results)

    def _save_raw_results(
        self,
        timeline_id: str,
        repo: str,
        results: list[SegmentInvestigationResult],
    ) -> None:
        """Save raw investigation results (pre-dedupe) for debugging."""
        DEBUG_DATA_DIR.mkdir(parents=True, exist_ok=True)

        raw_data = {
            "timeline_id": timeline_id,
            "repo": repo,
            "generated_at": datetime.now().isoformat(),
            "config": {
                "start_date": self.config.start_date.isoformat(),
                "end_date": self.config.end_date.isoformat(),
                "segment_days": self.config.segment_days,
                "fast": self.config.fast,
                "verbosity": self.config.verbosity,
                "level_of_thinking": self.config.level_of_thinking,
            },
            "segments": [],
        }

        for result in sorted(results, key=lambda r: r.segment.start_date):
            segment_data = {
                "index": result.segment.index,
                "date_range": result.segment.date_range_str,
                "start_date": result.segment.start_date.isoformat(),
                "end_date": result.segment.end_date.isoformat(),
                "error": result.error,
                "events": result.events,
                "spans": result.spans,
                "raw_response_length": len(result.raw_response) if result.raw_response else 0,
            }
            raw_data["segments"].append(segment_data)

        # Summary stats
        raw_data["summary"] = {
            "total_segments": len(results),
            "segments_with_errors": sum(1 for r in results if r.error),
            "total_events": sum(len(r.events) for r in results),
            "total_spans": sum(len(r.spans) for r in results),
        }

        path = DEBUG_DATA_DIR / f"{timeline_id}-raw.json"
        with open(path, "w") as f:
            json.dump(raw_data, f, indent=2, default=str)

        self._debug(f"Raw results saved to: {path}")
