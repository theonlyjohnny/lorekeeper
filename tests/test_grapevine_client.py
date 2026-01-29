"""Tests for the Grapevine MCP client."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.services.grapevine_client import (
    GrapevineClient,
    GrapevineNotConfiguredError,
    GrapevineResponse,
)


class TestGrapevineClientRequiresApiKey:
    """Tests for client requiring an API key."""

    def test_raises_error_without_api_key(self, monkeypatch):
        """Test that creating client without API key raises error."""
        monkeypatch.delenv("GRAPEVINE_API_KEY", raising=False)

        with pytest.raises(GrapevineNotConfiguredError) as exc_info:
            GrapevineClient()

        assert "GRAPEVINE_API_KEY" in str(exc_info.value)

    def test_creates_client_with_explicit_api_key(self, monkeypatch):
        """Test that client is created with explicit API key."""
        monkeypatch.delenv("GRAPEVINE_API_KEY", raising=False)

        client = GrapevineClient(api_key="test-key")
        assert client.api_key == "test-key"

    def test_creates_client_with_env_api_key(self, monkeypatch):
        """Test that client reads API key from environment."""
        monkeypatch.setenv("GRAPEVINE_API_KEY", "env-test-key")

        client = GrapevineClient()
        assert client.api_key == "env-test-key"

    def test_explicit_api_key_overrides_env(self, monkeypatch):
        """Test that explicit API key overrides environment variable."""
        monkeypatch.setenv("GRAPEVINE_API_KEY", "env-key")

        client = GrapevineClient(api_key="explicit-key")
        assert client.api_key == "explicit-key"


class TestGrapevineClientBaseUrl:
    """Tests for client base URL configuration."""

    def test_uses_default_base_url(self, monkeypatch):
        """Test that client uses default base URL."""
        monkeypatch.delenv("GRAPEVINE_BASE_URL", raising=False)

        client = GrapevineClient(api_key="test-key")
        assert client.base_url == "https://mcp.getgrapevine.ai/sse"

    def test_reads_base_url_from_env(self, monkeypatch):
        """Test that client reads base URL from environment."""
        monkeypatch.setenv("GRAPEVINE_BASE_URL", "https://custom.api.com/sse")

        client = GrapevineClient(api_key="test-key")
        assert client.base_url == "https://custom.api.com/sse"

    def test_explicit_base_url_overrides_env(self, monkeypatch):
        """Test that explicit base URL overrides environment variable."""
        monkeypatch.setenv("GRAPEVINE_BASE_URL", "https://env.api.com/sse")

        client = GrapevineClient(api_key="test-key", base_url="https://explicit.api.com/sse")
        assert client.base_url == "https://explicit.api.com/sse"


class TestGrapevineClientAsk:
    """Tests for the ask method with MCP mocking."""

    @pytest.fixture
    def mock_mcp_client(self):
        """Create a mock MCP client."""
        mock_client = MagicMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=None)
        return mock_client

    def test_ask_async_calls_ask_agent_by_default(self, mock_mcp_client):
        """Test that ask_async calls ask_agent when fast=False."""
        # Create mock result with text content
        mock_content = MagicMock()
        mock_content.text = "Test response"
        mock_result = MagicMock()
        mock_result.content = [mock_content]
        mock_mcp_client.call_tool = AsyncMock(return_value=mock_result)

        with patch('app.services.grapevine_client.MCPClient', return_value=mock_mcp_client):
            client = GrapevineClient(api_key="test-key")

            response = asyncio.run(client.ask_async("What happened?", fast=False))

            assert response.answer == "Test response"
            mock_mcp_client.call_tool.assert_called_once()
            call_args = mock_mcp_client.call_tool.call_args
            assert call_args[0][0] == "ask_agent"  # Tool name

    def test_ask_async_calls_ask_agent_fast_when_fast_true(self, mock_mcp_client):
        """Test that ask_async calls ask_agent_fast when fast=True."""
        mock_content = MagicMock()
        mock_content.text = "Fast response"
        mock_result = MagicMock()
        mock_result.content = [mock_content]
        mock_mcp_client.call_tool = AsyncMock(return_value=mock_result)

        with patch('app.services.grapevine_client.MCPClient', return_value=mock_mcp_client):
            client = GrapevineClient(api_key="test-key")

            response = asyncio.run(client.ask_async("What happened?", fast=True))

            assert response.answer == "Fast response"
            call_args = mock_mcp_client.call_tool.call_args
            assert call_args[0][0] == "ask_agent_fast"  # Tool name

    def test_ask_async_sends_all_parameters(self, mock_mcp_client):
        """Test that ask_async sends all parameters correctly."""
        mock_content = MagicMock()
        mock_content.text = "Response"
        mock_result = MagicMock()
        mock_result.content = [mock_content]
        mock_mcp_client.call_tool = AsyncMock(return_value=mock_result)

        with patch('app.services.grapevine_client.MCPClient', return_value=mock_mcp_client):
            client = GrapevineClient(api_key="test-key")

            asyncio.run(client.ask_async(
                query="Test query",
                fast=True,
                verbosity="high",
                reasoning_effort="minimal",
            ))

            call_args = mock_mcp_client.call_tool.call_args
            arguments = call_args[0][1]

            assert arguments["query"] == "Test query"
            assert arguments["verbosity"] == "high"
            assert arguments["reasoning_effort"] == "minimal"

    def test_ask_async_uses_default_parameters(self, mock_mcp_client):
        """Test that ask_async uses default parameters."""
        mock_content = MagicMock()
        mock_content.text = "Response"
        mock_result = MagicMock()
        mock_result.content = [mock_content]
        mock_mcp_client.call_tool = AsyncMock(return_value=mock_result)

        with patch('app.services.grapevine_client.MCPClient', return_value=mock_mcp_client):
            client = GrapevineClient(api_key="test-key")

            asyncio.run(client.ask_async("Test query"))

            call_args = mock_mcp_client.call_tool.call_args
            tool_name = call_args[0][0]
            arguments = call_args[0][1]

            assert tool_name == "ask_agent"  # Not fast
            assert arguments["query"] == "Test query"
            assert arguments["verbosity"] == "medium"
            assert arguments["reasoning_effort"] == "medium"

    def test_ask_async_returns_grapevine_response(self, mock_mcp_client):
        """Test that ask_async returns a GrapevineResponse object."""
        mock_content = MagicMock()
        mock_content.text = "Detailed answer"
        mock_result = MagicMock()
        mock_result.content = [mock_content]
        mock_mcp_client.call_tool = AsyncMock(return_value=mock_result)

        with patch('app.services.grapevine_client.MCPClient', return_value=mock_mcp_client):
            client = GrapevineClient(api_key="test-key")

            response = asyncio.run(client.ask_async("Query"))

            assert isinstance(response, GrapevineResponse)
            assert response.answer == "Detailed answer"
            assert "tool" in response.raw
            assert "arguments" in response.raw

    def test_ask_async_handles_empty_response(self, mock_mcp_client):
        """Test that ask_async handles empty response gracefully."""
        mock_result = MagicMock()
        mock_result.content = []
        mock_mcp_client.call_tool = AsyncMock(return_value=mock_result)

        with patch('app.services.grapevine_client.MCPClient', return_value=mock_mcp_client):
            client = GrapevineClient(api_key="test-key")

            response = asyncio.run(client.ask_async("Query"))

            assert response.answer == ""

    def test_ask_async_handles_multiple_content_blocks(self, mock_mcp_client):
        """Test that ask_async concatenates multiple content blocks."""
        mock_content1 = MagicMock()
        mock_content1.text = "First part. "
        mock_content2 = MagicMock()
        mock_content2.text = "Second part."
        mock_result = MagicMock()
        mock_result.content = [mock_content1, mock_content2]
        mock_mcp_client.call_tool = AsyncMock(return_value=mock_result)

        with patch('app.services.grapevine_client.MCPClient', return_value=mock_mcp_client):
            client = GrapevineClient(api_key="test-key")

            response = asyncio.run(client.ask_async("Query"))

            assert response.answer == "First part. Second part."

    def test_ask_sync_wrapper_works(self, mock_mcp_client):
        """Test that the sync ask method wrapper works correctly."""
        mock_content = MagicMock()
        mock_content.text = "Sync response"
        mock_result = MagicMock()
        mock_result.content = [mock_content]
        mock_mcp_client.call_tool = AsyncMock(return_value=mock_result)

        with patch('app.services.grapevine_client.MCPClient', return_value=mock_mcp_client):
            client = GrapevineClient(api_key="test-key")

            # Use the sync wrapper
            response = client.ask("Query")

            assert response.answer == "Sync response"


class TestGrapevineResponse:
    """Tests for the GrapevineResponse dataclass."""

    def test_response_with_answer(self):
        """Test creating response with answer."""
        response = GrapevineResponse(answer="Test answer")
        assert response.answer == "Test answer"
        assert response.raw == {}

    def test_response_with_raw_data(self):
        """Test creating response with raw data."""
        raw = {"tool": "ask_agent", "arguments": {"query": "test"}}
        response = GrapevineResponse(answer="Answer", raw=raw)

        assert response.answer == "Answer"
        assert response.raw == raw
        assert response.raw["tool"] == "ask_agent"
