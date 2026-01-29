"""Grapevine MCP client for timeline generation."""

import os
from dataclasses import dataclass, field
from typing import Any

from fastmcp import Client as MCPClient
from fastmcp.client.auth import BearerAuth


class GrapevineNotConfiguredError(Exception):
    """Raised when Grapevine MCP is not configured."""

    def __init__(self):
        super().__init__(
            "Grapevine MCP is not configured. "
            "Set GRAPEVINE_API_KEY environment variable."
        )


@dataclass
class GrapevineResponse:
    """Response from a Grapevine MCP tool call."""

    answer: str
    raw: dict[str, Any] = field(default_factory=dict)


class GrapevineClient:
    """
    Client for the Grapevine MCP server.

    Uses fastmcp to connect directly to Grapevine's MCP server and call
    `ask_agent` or `ask_agent_fast` tools.

    Usage:
        client = GrapevineClient()  # Uses GRAPEVINE_API_KEY env var

        response = client.ask(
            query="What happened in the repo this week?",
            fast=False,
            verbosity="medium",
        )
    """

    DEFAULT_BASE_URL = "https://mcp.getgrapevine.ai/sse"

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
    ):
        """
        Initialize the Grapevine MCP client.

        Args:
            api_key: Grapevine API key. If None, reads from GRAPEVINE_API_KEY env var.
            base_url: MCP server URL. If None, reads from GRAPEVINE_BASE_URL env var
                      or uses default.

        Raises:
            GrapevineNotConfiguredError: If no API key is available
        """
        self.api_key = api_key or os.environ.get("GRAPEVINE_API_KEY")
        if not self.api_key:
            raise GrapevineNotConfiguredError()

        self.base_url = (
            base_url
            or os.environ.get("GRAPEVINE_BASE_URL")
            or self.DEFAULT_BASE_URL
        )

        # Create MCP client with Bearer token auth
        self._client = MCPClient(
            self.base_url,
            auth=BearerAuth(token=self.api_key),
            timeout=600.0,  # 10 minute timeout for deep research queries
        )
        self._is_open = False

    async def _ensure_open(self) -> None:
        """Ensure the MCP client connection is open."""
        if not self._is_open:
            await self._client.__aenter__()
            self._is_open = True

    async def ask_async(
        self,
        query: str,
        fast: bool = False,
        verbosity: str = "medium",
        reasoning_effort: str = "medium",
    ) -> GrapevineResponse:
        """
        Ask the Grapevine MCP server a question (async version).

        Args:
            query: The question or investigation prompt
            fast: If True, use ask_agent_fast for quicker but less thorough processing
            verbosity: Response verbosity level ("low", "medium", "high")
            reasoning_effort: OpenAI reasoning level ("minimal", "low", "medium", "high")

        Returns:
            GrapevineResponse with the answer text

        Raises:
            Exception: If the MCP tool call fails
        """
        await self._ensure_open()

        # Choose tool based on fast mode
        tool_name = "ask_agent_fast" if fast else "ask_agent"

        # Build arguments for the tool
        arguments = {
            "query": query,
            "verbosity": verbosity,
            "reasoning_effort": reasoning_effort,
        }

        # Call the MCP tool
        result = await self._client.call_tool(tool_name, arguments)

        # Extract answer from result
        # Result content is typically a list of content blocks
        answer = ""
        if result and hasattr(result, 'content'):
            for content_block in result.content:
                if hasattr(content_block, 'text'):
                    answer += content_block.text
                elif isinstance(content_block, dict) and 'text' in content_block:
                    answer += content_block['text']

        return GrapevineResponse(
            answer=answer,
            raw={"tool": tool_name, "arguments": arguments},
        )

    async def _ask_with_cleanup(
        self,
        query: str,
        fast: bool,
        verbosity: str,
        reasoning_effort: str,
    ) -> GrapevineResponse:
        """
        Perform ask operation with proper cleanup for use with asyncio.run().

        This creates a fresh client connection, makes the request, and ensures
        proper cleanup before returning - all within the same event loop context.
        """
        # Create a fresh client for this event loop
        client = MCPClient(
            self.base_url,
            auth=BearerAuth(token=self.api_key),
            timeout=600.0,
        )
        try:
            async with client:
                tool_name = "ask_agent_fast" if fast else "ask_agent"
                arguments = {
                    "query": query,
                    "verbosity": verbosity,
                    "reasoning_effort": reasoning_effort,
                }
                result = await client.call_tool(tool_name, arguments)

                answer = ""
                if result and hasattr(result, 'content'):
                    for content_block in result.content:
                        if hasattr(content_block, 'text'):
                            answer += content_block.text
                        elif isinstance(content_block, dict) and 'text' in content_block:
                            answer += content_block['text']

                return GrapevineResponse(
                    answer=answer,
                    raw={"tool": tool_name, "arguments": arguments},
                )
        finally:
            # Ensure any pending tasks are given a chance to clean up
            pass

    def ask(
        self,
        query: str,
        fast: bool = False,
        verbosity: str = "medium",
        reasoning_effort: str = "medium",
    ) -> GrapevineResponse:
        """
        Ask the Grapevine MCP server a question (sync wrapper).

        This is a synchronous wrapper around ask_async for backwards compatibility.

        Args:
            query: The question or investigation prompt
            fast: If True, use ask_agent_fast for quicker but less thorough processing
            verbosity: Response verbosity level ("low", "medium", "high")
            reasoning_effort: OpenAI reasoning level ("minimal", "low", "medium", "high")

        Returns:
            GrapevineResponse with the answer text
        """
        import asyncio

        # Get or create event loop
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop is not None:
            # We're in an async context, create a new task
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future = executor.submit(
                    asyncio.run,
                    self._ask_with_cleanup(query, fast, verbosity, reasoning_effort)
                )
                return future.result()
        else:
            # No running loop, we can use asyncio.run directly
            return asyncio.run(
                self._ask_with_cleanup(query, fast, verbosity, reasoning_effort)
            )

    async def close_async(self) -> None:
        """Close the MCP client connection (async)."""
        if self._is_open:
            await self._client.__aexit__(None, None, None)
            self._is_open = False

    def close(self) -> None:
        """Close the MCP client connection."""
        import asyncio

        if not self._is_open:
            return

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop is not None:
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future = executor.submit(asyncio.run, self.close_async())
                future.result()
        else:
            asyncio.run(self.close_async())

    def __enter__(self) -> "GrapevineClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    async def __aenter__(self) -> "GrapevineClient":
        await self._ensure_open()
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close_async()
