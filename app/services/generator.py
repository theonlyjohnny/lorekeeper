"""Timeline generation service using Grapevine API."""

import asyncio
import os
import signal
import sys
import warnings
from datetime import date, timedelta

from app.models import Timeline
from app.services.grapevine_client import GrapevineClient
from app.services.naive_segmenter import NaiveSegmenterConfig, NaiveSegmenterStrategy
from app.services.storage import save_timeline


def generate_timeline(
    repo: str,
    config: NaiveSegmenterConfig | None = None,
    debug_callback: callable | None = None,
) -> Timeline:
    """
    Generate a timeline for a repository using Grapevine API.

    Gathers context from multiple platforms (Git, Slack, Notion, Linear, etc.)
    through the Grapevine REST API.

    Args:
        repo: Repository identifier (e.g., "owner/name" for GitHub)
        config: Grapevine configuration (time range, API settings, etc.).
                If None, defaults to last 30 days with daily segments.
        debug_callback: Optional callback for debug output (receives str messages)

    Returns:
        Generated Timeline object

    Raises:
        GrapevineNotConfiguredError: If GRAPEVINE_API_KEY is not set
        KeyboardInterrupt: If cancelled by user
    """
    if config is None:
        config = NaiveSegmenterConfig(
            start_date=date.today() - timedelta(days=30),
            end_date=date.today(),
            segment_days=1,
            provenance=repo,
        )

    # Create client - will raise GrapevineNotConfiguredError if no API key
    client = GrapevineClient()

    async def _generate_and_cleanup():
        """Run generation and ensure client cleanup in the same event loop."""
        try:
            strategy = NaiveSegmenterStrategy(
                config=config, client=client, debug_callback=debug_callback
            )
            return await strategy.generate(repo)
        finally:
            await client.close_async()

    try:
        # Run async generation with proper signal handling
        # Client cleanup happens within the same event loop
        timeline = _run_with_interrupt_handling(_generate_and_cleanup())

        # Save and return
        save_timeline(timeline)
        return timeline
    except Exception:
        # If _run_with_interrupt_handling failed before cleanup could run,
        # attempt sync cleanup as a fallback (may still warn, but ensures cleanup)
        if client._is_open:
            try:
                client.close()
            except Exception:
                pass
        raise


def _run_with_interrupt_handling(coro):
    """Run a coroutine with proper KeyboardInterrupt handling."""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    main_task = None
    signal_handler_installed = False

    def handle_sigint():
        if main_task is not None:
            main_task.cancel()

    try:
        # Try to set up signal handler for SIGINT (Unix only, main thread only)
        try:
            loop.add_signal_handler(signal.SIGINT, handle_sigint)
            signal_handler_installed = True
        except (NotImplementedError, ValueError, RuntimeError):
            # Windows or not in main thread - fall back to default behavior
            pass

        main_task = loop.create_task(coro)
        return loop.run_until_complete(main_task)
    except asyncio.CancelledError:
        raise KeyboardInterrupt()
    finally:
        if signal_handler_installed:
            try:
                loop.remove_signal_handler(signal.SIGINT)
            except (NotImplementedError, ValueError):
                pass

        # Cancel any remaining tasks and suppress cleanup warnings/errors
        # The fastmcp library's streaming transport doesn't cleanly handle
        # event loop shutdown, but the timeline generation completes successfully
        try:
            pending = asyncio.all_tasks(loop)
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(
                    asyncio.gather(*pending, return_exceptions=True)
                )
        except Exception:
            pass

        # Suppress stderr output during loop close to hide "Task was destroyed"
        # messages from asyncio's task destructor during garbage collection
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="coroutine.*aclose.*was never awaited",
                category=RuntimeWarning,
            )
            # Temporarily redirect stderr to suppress asyncio task destruction messages
            old_stderr = sys.stderr
            sys.stderr = open(os.devnull, "w")
            try:
                loop.close()
            finally:
                sys.stderr.close()
                sys.stderr = old_stderr
