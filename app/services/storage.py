"""JSON file storage service for timelines."""

import json
from datetime import datetime
from pathlib import Path

from app.models import Timeline, TimelineSummary


DATA_DIR = Path(__file__).parent.parent.parent.parent / "data" / "timelines"


def ensure_data_dir() -> None:
    """Ensure the data directory exists."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def get_timeline_path(timeline_id: str) -> Path:
    """Get the file path for a timeline."""
    return DATA_DIR / f"{timeline_id}.json"


def save_timeline(timeline: Timeline) -> None:
    """Save a timeline to a JSON file."""
    ensure_data_dir()
    path = get_timeline_path(timeline.id)
    with open(path, "w") as f:
        json.dump(timeline.model_dump(mode="json"), f, indent=2, default=str)


def load_timeline(timeline_id: str) -> Timeline | None:
    """Load a timeline from a JSON file."""
    path = get_timeline_path(timeline_id)
    if not path.exists():
        return None
    with open(path) as f:
        data = json.load(f)
    return Timeline(**data)


def list_timelines(repo: str | None = None) -> list[TimelineSummary]:
    """List all timelines, optionally filtered by repo."""
    ensure_data_dir()
    summaries = []
    for path in DATA_DIR.glob("*.json"):
        try:
            with open(path) as f:
                data = json.load(f)
            timeline = Timeline(**data)
            if repo is None or timeline.repo == repo:
                summaries.append(
                    TimelineSummary(
                        id=timeline.id,
                        repo=timeline.repo,
                        created_at=timeline.created_at,
                        updated_at=timeline.updated_at,
                        status=timeline.status,
                        event_count=len(timeline.events),
                        span_count=len(timeline.spans),
                    )
                )
        except (json.JSONDecodeError, Exception):
            continue
    return sorted(summaries, key=lambda x: x.created_at, reverse=True)


def delete_timeline(timeline_id: str) -> bool:
    """Delete a timeline file."""
    path = get_timeline_path(timeline_id)
    if path.exists():
        path.unlink()
        return True
    return False
