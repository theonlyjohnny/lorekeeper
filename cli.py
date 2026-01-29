#!/usr/bin/env python3
"""CLI entry point for Lorekeeper timeline generator."""

import argparse
import sys
from datetime import date, datetime, timedelta

from app.services.grapevine_client import GrapevineNotConfiguredError
from app.services.naive_segmenter import NaiveSegmenterConfig
from app.services.storage import list_timelines, load_timeline


def parse_date(date_str: str) -> date:
    """Parse a date string in YYYY-MM-DD format."""
    return datetime.strptime(date_str, "%Y-%m-%d").date()


def cmd_generate(args):
    """Generate a new timeline for a repository."""
    from app.services.generator import generate_timeline

    # Build config from CLI args
    config = NaiveSegmenterConfig(
        start_date=args.start_date,
        end_date=args.end_date,
        segment_days=args.segment_days,
        provenance=args.repo,
        max_concurrent_agents=args.max_concurrent,
        fast=args.fast,
        verbosity=args.verbosity,
        level_of_thinking=args.level_of_thinking,
        debug=args.debug,
    )

    # Debug callback - prints to stdout with flush
    def debug_print(message: str) -> None:
        print(message, flush=True)

    debug_callback = debug_print if args.debug else None

    try:
        print(f"Generating timeline for {args.repo}")
        print(f"  Date range: {config.start_date} to {config.end_date}")
        print(f"  Segment size: {config.segment_days} day(s)")
        print(f"  Fast mode: {config.fast}")
        print(f"  Verbosity: {config.verbosity}")
        if args.debug:
            print(f"  Debug mode: ON")
        print(flush=True)

        timeline = generate_timeline(args.repo, config=config, debug_callback=debug_callback)
    except GrapevineNotConfiguredError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nGeneration cancelled.", file=sys.stderr)
        sys.exit(130)  # Standard exit code for SIGINT

    print(f"\nTimeline created: {timeline.id}")
    print(f"Status: {timeline.status}")
    print(f"Events: {len(timeline.events)}")
    print(f"Spans: {len(timeline.spans)}")


def cmd_list(args):
    """List all timelines."""
    timelines = list_timelines(repo=args.repo)
    if not timelines:
        if args.repo:
            print(f"No timelines found for repo: {args.repo}")
        else:
            print("No timelines found.")
        return

    print(f"{'ID':<12} {'Repo':<30} {'Status':<12} {'Events':<8} {'Created'}")
    print("-" * 80)
    for t in timelines:
        created = (
            t.created_at.strftime("%Y-%m-%d %H:%M")
            if isinstance(t.created_at, datetime)
            else str(t.created_at)[:16]
        )
        print(f"{t.id:<12} {t.repo:<30} {t.status:<12} {t.event_count:<8} {created}")


def cmd_show(args):
    """Show details of a specific timeline."""
    timeline = load_timeline(args.timeline_id)
    if timeline is None:
        print(f"Timeline not found: {args.timeline_id}")
        sys.exit(1)

    print(f"Timeline: {timeline.id}")
    print(f"Repository: {timeline.repo}")
    print(f"Status: {timeline.status}")
    print(f"Created: {timeline.created_at}")
    print(f"Updated: {timeline.updated_at}")
    print()

    if timeline.events:
        print("Events:")
        print("-" * 60)
        for event in sorted(timeline.events, key=lambda e: e.timestamp):
            ts = (
                event.timestamp.strftime("%Y-%m-%d")
                if isinstance(event.timestamp, datetime)
                else str(event.timestamp)[:10]
            )
            print(f"  [{ts}] {event.type.upper()}: {event.title}")
            if event.description:
                desc = (
                    event.description[:100] + "..."
                    if len(event.description) > 100
                    else event.description
                )
                print(f"    {desc}")
            print()

    if timeline.spans:
        print("Spans:")
        print("-" * 60)
        for span in timeline.spans:
            start = (
                span.start_time.strftime("%Y-%m-%d")
                if isinstance(span.start_time, datetime)
                else str(span.start_time)[:10]
            )
            print(f"  [{start}] {span.type}: {span.title}")
            if span.description:
                desc = (
                    span.description[:100] + "..."
                    if len(span.description) > 100
                    else span.description
                )
                print(f"    {desc}")
            print()


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="lorekeeper",
        description="Create human-friendly timeline histories of repositories",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # generate command
    gen_parser = subparsers.add_parser("generate", help="Generate a new timeline")
    gen_parser.add_argument("repo", help="Repository identifier (e.g., owner/name)")
    gen_parser.add_argument(
        "--start-date",
        "-s",
        type=parse_date,
        default=date.today() - timedelta(days=30),
        help="Start date (YYYY-MM-DD), defaults to 30 days ago",
    )
    gen_parser.add_argument(
        "--end-date",
        "-e",
        type=parse_date,
        default=date.today(),
        help="End date (YYYY-MM-DD), defaults to today",
    )
    gen_parser.add_argument(
        "--segment-days",
        "-d",
        type=int,
        default=7,
        help="Days per investigation segment (default: 7 for weekly)",
    )
    gen_parser.add_argument(
        "--max-concurrent",
        "-c",
        type=int,
        default=5,
        help="Max concurrent agent calls (default: 5)",
    )
    gen_parser.add_argument(
        "--fast",
        "-f",
        action="store_true",
        help="Use fast mode (quicker but less thorough)",
    )
    gen_parser.add_argument(
        "--verbosity",
        "-v",
        choices=["low", "medium", "high"],
        default="medium",
        help="Response verbosity level (default: medium)",
    )
    gen_parser.add_argument(
        "--level-of-thinking",
        "-t",
        choices=["minimal", "low", "medium", "high"],
        default="medium",
        help="Depth of analysis (default: medium)",
    )
    gen_parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug output to see raw API responses and parse results",
    )
    gen_parser.set_defaults(func=cmd_generate)

    # list command
    list_parser = subparsers.add_parser("list", help="List all timelines")
    list_parser.add_argument("--repo", "-r", help="Filter by repository")
    list_parser.set_defaults(func=cmd_list)

    # show command
    show_parser = subparsers.add_parser("show", help="Show timeline details")
    show_parser.add_argument("timeline_id", help="Timeline ID")
    show_parser.set_defaults(func=cmd_show)

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    args.func(args)


if __name__ == "__main__":
    main()
