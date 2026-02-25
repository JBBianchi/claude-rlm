"""Tests for the Claude Code CLI client."""

import json
import shutil
import subprocess
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from rlm.clients.base_lm import DEFAULT_TIMEOUT
from rlm.clients.claude_code import DEFAULT_CLAUDE_CODE_MODEL, ClaudeCodeClient
from rlm.core.types import ModelUsageSummary, UsageSummary


def _make_cli_json(
    result: str = "Hello!",
    input_tokens: int = 10,
    output_tokens: int = 5,
    cost: float = 0.01,
    is_error: bool = False,
) -> str:
    """Build a realistic claude CLI JSON response."""
    return json.dumps(
        {
            "type": "result",
            "subtype": "error" if is_error else "success",
            "is_error": is_error,
            "result": result,
            "duration_ms": 1500,
            "num_turns": 1,
            "session_id": "test-session-id",
            "total_cost_usd": cost,
            "usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
            },
        }
    )


# ---------------------------------------------------------------------------
# Unit tests (no real CLI calls)
# ---------------------------------------------------------------------------


class TestClaudeCodeClientInit:
    """Tests for ClaudeCodeClient initialization."""

    def test_init_finds_claude_binary(self):
        """Client should resolve claude binary from PATH."""
        with patch("rlm.clients.claude_code.shutil.which", return_value="/usr/bin/claude"):
            client = ClaudeCodeClient()
            assert client.claude_binary == "/usr/bin/claude"

    def test_init_explicit_binary_path(self):
        """Explicit claude_binary should be used directly."""
        client = ClaudeCodeClient(claude_binary="/custom/path/claude")
        assert client.claude_binary == "/custom/path/claude"

    def test_init_raises_when_claude_not_found(self):
        """Should raise ValueError if claude is not on PATH."""
        with patch("rlm.clients.claude_code.shutil.which", return_value=None):
            with pytest.raises(ValueError, match="not found on PATH"):
                ClaudeCodeClient()

    def test_init_default_model(self):
        """Default model should be 'sonnet'."""
        with patch("rlm.clients.claude_code.shutil.which", return_value="/usr/bin/claude"):
            client = ClaudeCodeClient()
            assert client.model_name == DEFAULT_CLAUDE_CODE_MODEL
            assert client.model_name == "sonnet"

    def test_init_custom_model(self):
        """Custom model name should be stored."""
        with patch("rlm.clients.claude_code.shutil.which", return_value="/usr/bin/claude"):
            client = ClaudeCodeClient(model_name="opus")
            assert client.model_name == "opus"

    def test_init_default_timeout(self):
        """Should use BaseLM default timeout."""
        with patch("rlm.clients.claude_code.shutil.which", return_value="/usr/bin/claude"):
            client = ClaudeCodeClient()
            assert client.timeout == DEFAULT_TIMEOUT

    def test_init_custom_timeout(self):
        """Custom timeout should override default."""
        with patch("rlm.clients.claude_code.shutil.which", return_value="/usr/bin/claude"):
            client = ClaudeCodeClient(timeout=60.0)
            assert client.timeout == 60.0

    def test_init_default_max_turns(self):
        """Default max_turns should be 1."""
        with patch("rlm.clients.claude_code.shutil.which", return_value="/usr/bin/claude"):
            client = ClaudeCodeClient()
            assert client.max_turns == 1

    def test_init_custom_max_turns(self):
        """Custom max_turns should be stored."""
        with patch("rlm.clients.claude_code.shutil.which", return_value="/usr/bin/claude"):
            client = ClaudeCodeClient(max_turns=3)
            assert client.max_turns == 3

    def test_usage_tracking_initialization(self):
        """Usage tracking dicts should be empty on init."""
        with patch("rlm.clients.claude_code.shutil.which", return_value="/usr/bin/claude"):
            client = ClaudeCodeClient()
            assert client.model_call_counts == {}
            assert client.model_input_tokens == {}
            assert client.model_output_tokens == {}
            assert client.model_total_tokens == {}
            assert client.model_costs == {}
            assert client.last_prompt_tokens == 0
            assert client.last_completion_tokens == 0


class TestPreparePrompt:
    """Tests for _prepare_prompt."""

    def _make_client(self):
        with patch("rlm.clients.claude_code.shutil.which", return_value="/usr/bin/claude"):
            return ClaudeCodeClient()

    def test_string_prompt(self):
        """String prompt should pass through unchanged."""
        client = self._make_client()
        text, system = client._prepare_prompt("Hello world")
        assert text == "Hello world"
        assert system is None

    def test_messages_with_system(self):
        """System role should be extracted."""
        client = self._make_client()
        messages = [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "Hello"},
        ]
        text, system = client._prepare_prompt(messages)
        assert system == "You are helpful"
        assert "[User]: Hello" in text
        assert "system" not in text.lower() or "You are helpful" not in text

    def test_messages_without_system(self):
        """No system message should return None for system."""
        client = self._make_client()
        messages = [
            {"role": "user", "content": "Hello"},
        ]
        text, system = client._prepare_prompt(messages)
        assert system is None
        assert "[User]: Hello" in text

    def test_messages_role_mapping(self):
        """User and assistant roles should get prefixed."""
        client = self._make_client()
        messages = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "user", "content": "How are you?"},
        ]
        text, system = client._prepare_prompt(messages)
        assert system is None
        assert "[User]: Hi" in text
        assert "[Assistant]: Hello" in text
        assert "[User]: How are you?" in text

    def test_messages_multiple_system(self):
        """Multiple system messages should be joined."""
        client = self._make_client()
        messages = [
            {"role": "system", "content": "Be helpful"},
            {"role": "system", "content": "Be concise"},
            {"role": "user", "content": "Hello"},
        ]
        text, system = client._prepare_prompt(messages)
        assert "Be helpful" in system
        assert "Be concise" in system

    def test_invalid_prompt_type(self):
        """Non-string, non-list prompt should raise ValueError."""
        client = self._make_client()
        with pytest.raises(ValueError, match="Invalid prompt type"):
            client._prepare_prompt(12345)


class TestBuildCommand:
    """Tests for _build_command."""

    def _make_client(self, **kwargs):
        with patch("rlm.clients.claude_code.shutil.which", return_value="/usr/bin/claude"):
            return ClaudeCodeClient(**kwargs)

    def test_basic_command(self):
        """Should build correct base command."""
        client = self._make_client()
        cmd = client._build_command("Hello", None, "sonnet")
        assert cmd[0] == "/usr/bin/claude"
        assert "-p" in cmd
        assert "Hello" in cmd
        assert "--output-format" in cmd
        assert "json" in cmd
        assert "--max-turns" in cmd
        assert "1" in cmd
        assert "--model" in cmd
        assert "sonnet" in cmd

    def test_command_with_system_prompt(self):
        """System prompt should add --append-system-prompt flag."""
        client = self._make_client()
        cmd = client._build_command("Hello", "Be helpful", "sonnet")
        assert "--append-system-prompt" in cmd
        assert "Be helpful" in cmd

    def test_command_without_system_prompt(self):
        """No system prompt should omit --append-system-prompt flag."""
        client = self._make_client()
        cmd = client._build_command("Hello", None, "sonnet")
        assert "--append-system-prompt" not in cmd

    def test_command_custom_max_turns(self):
        """Custom max_turns should appear in command."""
        client = self._make_client(max_turns=5)
        cmd = client._build_command("Hello", None, "sonnet")
        idx = cmd.index("--max-turns")
        assert cmd[idx + 1] == "5"

    def test_command_custom_model(self):
        """Specified model should appear in command."""
        client = self._make_client()
        cmd = client._build_command("Hello", None, "opus")
        idx = cmd.index("--model")
        assert cmd[idx + 1] == "opus"


class TestParseResponse:
    """Tests for _parse_response."""

    def _make_client(self):
        with patch("rlm.clients.claude_code.shutil.which", return_value="/usr/bin/claude"):
            return ClaudeCodeClient()

    def test_parse_success(self):
        """Should extract result text from JSON."""
        client = self._make_client()
        result = client._parse_response(_make_cli_json(result="42"), "sonnet")
        assert result == "42"

    def test_parse_tracks_usage(self):
        """Should track token usage after parsing."""
        client = self._make_client()
        client._parse_response(
            _make_cli_json(input_tokens=100, output_tokens=50, cost=0.05), "sonnet"
        )
        assert client.model_call_counts["sonnet"] == 1
        assert client.model_input_tokens["sonnet"] == 100
        assert client.model_output_tokens["sonnet"] == 50
        assert client.model_total_tokens["sonnet"] == 150
        assert client.last_prompt_tokens == 100
        assert client.last_completion_tokens == 50

    def test_parse_tracks_cost(self):
        """Should track cost when present and positive."""
        client = self._make_client()
        client._parse_response(_make_cli_json(cost=0.05), "sonnet")
        assert client.model_costs["sonnet"] == pytest.approx(0.05)

    def test_parse_zero_cost_not_tracked(self):
        """Zero cost (Claude Max) should not be stored."""
        client = self._make_client()
        client._parse_response(_make_cli_json(cost=0.0), "sonnet")
        assert client.model_costs.get("sonnet", 0.0) == 0.0

    def test_parse_error_response(self):
        """Should raise RuntimeError on is_error=True."""
        client = self._make_client()
        with pytest.raises(RuntimeError, match="Claude Code returned an error"):
            client._parse_response(
                _make_cli_json(result="something went wrong", is_error=True), "sonnet"
            )

    def test_parse_invalid_json(self):
        """Should raise on malformed JSON."""
        client = self._make_client()
        with pytest.raises(json.JSONDecodeError):
            client._parse_response("not json", "sonnet")

    def test_parse_missing_usage(self):
        """Should default to 0 tokens when usage is missing."""
        client = self._make_client()
        data = json.dumps({"result": "ok", "is_error": False})
        result = client._parse_response(data, "sonnet")
        assert result == "ok"
        assert client.last_prompt_tokens == 0
        assert client.last_completion_tokens == 0


class TestCompletion:
    """Tests for sync completion."""

    def _make_client(self):
        with patch("rlm.clients.claude_code.shutil.which", return_value="/usr/bin/claude"):
            return ClaudeCodeClient(model_name="sonnet")

    def test_completion_success(self):
        """Should return result from mocked subprocess."""
        client = self._make_client()
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = _make_cli_json(result="Hello from Claude!")
        mock_result.stderr = ""

        with patch("rlm.clients.claude_code.subprocess.run", return_value=mock_result):
            result = client.completion("Say hello")
            assert result == "Hello from Claude!"

    def test_completion_tracks_usage(self):
        """Should track usage from response."""
        client = self._make_client()
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = _make_cli_json(input_tokens=20, output_tokens=10)
        mock_result.stderr = ""

        with patch("rlm.clients.claude_code.subprocess.run", return_value=mock_result):
            client.completion("Hello")
            assert client.model_call_counts["sonnet"] == 1
            assert client.model_input_tokens["sonnet"] == 20
            assert client.model_output_tokens["sonnet"] == 10

    def test_completion_with_model_override(self):
        """Should pass overridden model to command."""
        client = self._make_client()
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = _make_cli_json()
        mock_result.stderr = ""

        with patch("rlm.clients.claude_code.subprocess.run", return_value=mock_result) as mock_run:
            client.completion("Hello", model="opus")
            cmd = mock_run.call_args[0][0]
            idx = cmd.index("--model")
            assert cmd[idx + 1] == "opus"

    def test_completion_with_message_list(self):
        """Should handle message list prompts."""
        client = self._make_client()
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = _make_cli_json(result="25")
        mock_result.stderr = ""

        messages = [
            {"role": "system", "content": "You are a math tutor."},
            {"role": "user", "content": "What is 5*5?"},
        ]

        with patch("rlm.clients.claude_code.subprocess.run", return_value=mock_result) as mock_run:
            result = client.completion(messages)
            assert result == "25"
            cmd = mock_run.call_args[0][0]
            assert "--append-system-prompt" in cmd

    def test_completion_requires_model(self):
        """Should raise when no model is available."""
        with patch("rlm.clients.claude_code.shutil.which", return_value="/usr/bin/claude"):
            client = ClaudeCodeClient(model_name=None, claude_binary="/usr/bin/claude")
            # Override the default that __init__ applies
            client.model_name = None
            with pytest.raises(ValueError, match="Model name is required"):
                client.completion("Hello")

    def test_completion_subprocess_failure(self):
        """Should raise RuntimeError on non-zero exit code."""
        client = self._make_client()
        mock_result = MagicMock()
        mock_result.returncode = 1
        mock_result.stderr = "something went wrong"

        with patch("rlm.clients.claude_code.subprocess.run", return_value=mock_result):
            with pytest.raises(RuntimeError, match="exit code 1"):
                client.completion("Hello")

    def test_completion_file_not_found(self):
        """Should raise ValueError when claude binary is missing."""
        client = self._make_client()

        with patch(
            "rlm.clients.claude_code.subprocess.run", side_effect=FileNotFoundError("not found")
        ):
            with pytest.raises(ValueError, match="not found"):
                client.completion("Hello")

    def test_completion_timeout(self):
        """Should raise TimeoutError on subprocess timeout."""
        client = self._make_client()

        with patch(
            "rlm.clients.claude_code.subprocess.run",
            side_effect=subprocess.TimeoutExpired(cmd="claude", timeout=300),
        ):
            with pytest.raises(TimeoutError, match="timed out"):
                client.completion("Hello")

    def test_completion_accumulates_usage(self):
        """Multiple calls should accumulate usage."""
        client = self._make_client()
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stderr = ""

        with patch("rlm.clients.claude_code.subprocess.run", return_value=mock_result):
            mock_result.stdout = _make_cli_json(input_tokens=10, output_tokens=5)
            client.completion("First")
            mock_result.stdout = _make_cli_json(input_tokens=20, output_tokens=15)
            client.completion("Second")

            assert client.model_call_counts["sonnet"] == 2
            assert client.model_input_tokens["sonnet"] == 30
            assert client.model_output_tokens["sonnet"] == 20
            assert client.model_total_tokens["sonnet"] == 50
            # last_* should reflect only the most recent call
            assert client.last_prompt_tokens == 20
            assert client.last_completion_tokens == 15


class TestAcompletion:
    """Tests for async acompletion."""

    def _make_client(self):
        with patch("rlm.clients.claude_code.shutil.which", return_value="/usr/bin/claude"):
            return ClaudeCodeClient(model_name="sonnet")

    @pytest.mark.asyncio
    async def test_acompletion_success(self):
        """Should return result from mocked async subprocess."""
        client = self._make_client()
        json_output = _make_cli_json(result="Async hello!")

        mock_proc = AsyncMock()
        mock_proc.communicate.return_value = (json_output.encode(), b"")
        mock_proc.returncode = 0

        with patch(
            "rlm.clients.claude_code.asyncio.create_subprocess_exec", return_value=mock_proc
        ):
            result = await client.acompletion("Say hello")
            assert result == "Async hello!"

    @pytest.mark.asyncio
    async def test_acompletion_tracks_usage(self):
        """Should track usage from async response."""
        client = self._make_client()
        json_output = _make_cli_json(input_tokens=30, output_tokens=15)

        mock_proc = AsyncMock()
        mock_proc.communicate.return_value = (json_output.encode(), b"")
        mock_proc.returncode = 0

        with patch(
            "rlm.clients.claude_code.asyncio.create_subprocess_exec", return_value=mock_proc
        ):
            await client.acompletion("Hello")
            assert client.model_call_counts["sonnet"] == 1
            assert client.model_input_tokens["sonnet"] == 30
            assert client.model_output_tokens["sonnet"] == 15

    @pytest.mark.asyncio
    async def test_acompletion_subprocess_failure(self):
        """Should raise RuntimeError on non-zero exit code."""
        client = self._make_client()

        mock_proc = AsyncMock()
        mock_proc.communicate.return_value = (b"", b"async error")
        mock_proc.returncode = 1

        with patch(
            "rlm.clients.claude_code.asyncio.create_subprocess_exec", return_value=mock_proc
        ):
            with pytest.raises(RuntimeError, match="exit code 1"):
                await client.acompletion("Hello")

    @pytest.mark.asyncio
    async def test_acompletion_timeout(self):
        """Should raise TimeoutError and kill process on timeout."""
        client = self._make_client()

        mock_proc = AsyncMock()
        mock_proc.communicate.side_effect = TimeoutError()
        mock_proc.kill = MagicMock()
        mock_proc.wait = AsyncMock()

        with patch(
            "rlm.clients.claude_code.asyncio.create_subprocess_exec", return_value=mock_proc
        ):
            with pytest.raises(TimeoutError, match="timed out"):
                await client.acompletion("Hello")
            mock_proc.kill.assert_called_once()

    @pytest.mark.asyncio
    async def test_acompletion_requires_model(self):
        """Should raise when no model is available."""
        with patch("rlm.clients.claude_code.shutil.which", return_value="/usr/bin/claude"):
            client = ClaudeCodeClient(claude_binary="/usr/bin/claude")
            client.model_name = None
            with pytest.raises(ValueError, match="Model name is required"):
                await client.acompletion("Hello")


class TestUsageSummary:
    """Tests for get_usage_summary and get_last_usage."""

    def _make_client(self):
        with patch("rlm.clients.claude_code.shutil.which", return_value="/usr/bin/claude"):
            return ClaudeCodeClient()

    def test_get_usage_summary_empty(self):
        """Empty client should return empty summary."""
        client = self._make_client()
        summary = client.get_usage_summary()
        assert isinstance(summary, UsageSummary)
        assert summary.model_usage_summaries == {}

    def test_get_usage_summary_after_calls(self):
        """Summary should reflect tracked usage."""
        client = self._make_client()
        client._track_usage("sonnet", 100, 50, 0.05)
        client._track_usage("sonnet", 200, 80, 0.10)
        client._track_usage("opus", 300, 100, 0.20)

        summary = client.get_usage_summary()
        assert "sonnet" in summary.model_usage_summaries
        assert "opus" in summary.model_usage_summaries

        sonnet = summary.model_usage_summaries["sonnet"]
        assert sonnet.total_calls == 2
        assert sonnet.total_input_tokens == 300
        assert sonnet.total_output_tokens == 130
        assert sonnet.total_cost == pytest.approx(0.15)

        opus = summary.model_usage_summaries["opus"]
        assert opus.total_calls == 1
        assert opus.total_input_tokens == 300
        assert opus.total_output_tokens == 100
        assert opus.total_cost == pytest.approx(0.20)

    def test_get_usage_summary_no_cost(self):
        """Summary should have None cost when no cost tracked."""
        client = self._make_client()
        client._track_usage("sonnet", 100, 50, None)

        summary = client.get_usage_summary()
        sonnet = summary.model_usage_summaries["sonnet"]
        assert sonnet.total_cost is None

    def test_get_last_usage(self):
        """get_last_usage should return most recent call data."""
        client = self._make_client()
        client.last_prompt_tokens = 100
        client.last_completion_tokens = 50

        usage = client.get_last_usage()
        assert isinstance(usage, ModelUsageSummary)
        assert usage.total_calls == 1
        assert usage.total_input_tokens == 100
        assert usage.total_output_tokens == 50

    def test_get_last_usage_default(self):
        """get_last_usage should return zeros when no calls made."""
        client = self._make_client()
        usage = client.get_last_usage()
        assert usage.total_calls == 1
        assert usage.total_input_tokens == 0
        assert usage.total_output_tokens == 0


class TestBackendRegistration:
    """Tests for client registration in the factory."""

    def test_claude_code_in_client_backend_type(self):
        """claude_code should be a valid ClientBackend value."""

        # This is a Literal type, so we verify via get_client
        from rlm.clients import get_client

        with patch("rlm.clients.claude_code.shutil.which", return_value="/usr/bin/claude"):
            client = get_client("claude_code", {})
            assert isinstance(client, ClaudeCodeClient)

    def test_get_client_passes_kwargs(self):
        """get_client should forward backend_kwargs to constructor."""
        from rlm.clients import get_client

        client = get_client(
            "claude_code", {"claude_binary": "/custom/claude", "model_name": "opus"}
        )
        assert isinstance(client, ClaudeCodeClient)
        assert client.claude_binary == "/custom/claude"
        assert client.model_name == "opus"


# ---------------------------------------------------------------------------
# Integration tests (require `claude` CLI installed and authenticated)
# ---------------------------------------------------------------------------


class TestClaudeCodeClientIntegration:
    """Integration tests that require the claude CLI to be installed and authenticated."""

    @pytest.mark.skipif(
        shutil.which("claude") is None,
        reason="claude CLI not found on PATH",
    )
    def test_simple_completion(self):
        """Test a simple completion with the real CLI."""
        client = ClaudeCodeClient(model_name="sonnet")
        result = client.completion("What is 2+2? Reply with just the number.")
        assert "4" in result

        # Verify usage was tracked
        usage = client.get_usage_summary()
        assert len(usage.model_usage_summaries) > 0
        for model_summary in usage.model_usage_summaries.values():
            assert model_summary.total_calls == 1
            assert model_summary.total_input_tokens > 0
            assert model_summary.total_output_tokens > 0

    @pytest.mark.skipif(
        shutil.which("claude") is None,
        reason="claude CLI not found on PATH",
    )
    def test_message_list_completion(self):
        """Test completion with message list format."""
        client = ClaudeCodeClient(model_name="sonnet")
        messages = [
            {"role": "system", "content": "You are a helpful math tutor."},
            {"role": "user", "content": "What is 5 * 5? Reply with just the number."},
        ]
        result = client.completion(messages)
        assert "25" in result

    @pytest.mark.skipif(
        shutil.which("claude") is None,
        reason="claude CLI not found on PATH",
    )
    @pytest.mark.asyncio
    async def test_async_completion(self):
        """Test async completion with the real CLI."""
        client = ClaudeCodeClient(model_name="sonnet")
        result = await client.acompletion("What is 3+3? Reply with just the number.")
        assert "6" in result

    @pytest.mark.skipif(
        shutil.which("claude") is None,
        reason="claude CLI not found on PATH",
    )
    def test_multiple_calls_accumulate(self):
        """Test that multiple calls accumulate usage correctly."""
        client = ClaudeCodeClient(model_name="sonnet")
        client.completion("What is 1+1? Reply with just the number.")
        client.completion("What is 2+2? Reply with just the number.")

        usage = client.get_usage_summary()
        for model_summary in usage.model_usage_summaries.values():
            assert model_summary.total_calls == 2
