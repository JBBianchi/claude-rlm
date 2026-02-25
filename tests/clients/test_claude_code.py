"""Tests for Claude Code client integration via Claude Agent SDK."""

import asyncio
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from rlm.clients import get_client
from rlm.clients.claude_code import ClaudeCodeClient


class FakeClaudeAgentOptions:
    """Simple options carrier for SDK mocking."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        for key, value in kwargs.items():
            setattr(self, key, value)


class FakeResultMessage:
    """Result-like message compatible with ClaudeCodeClient expectations."""

    def __init__(
        self,
        result: str | None,
        usage: dict | None = None,
        total_cost_usd: float | None = None,
        is_error: bool = False,
        subtype: str = "success",
        duration_ms: int = 10,
    ):
        self.result = result
        self.usage = usage or {}
        self.total_cost_usd = total_cost_usd
        self.is_error = is_error
        self.subtype = subtype
        self.duration_ms = duration_ms


def build_fake_sdk(messages):
    async def fake_query(*, prompt, options):
        _ = (prompt, options)
        for message in messages:
            yield message

    return SimpleNamespace(
        query=fake_query,
        ClaudeAgentOptions=FakeClaudeAgentOptions,
        ResultMessage=FakeResultMessage,
    )


class TestClaudeCodeClient:
    def test_get_client_routes_claude_code_backend(self):
        fake_sdk = build_fake_sdk([])
        with patch("rlm.clients.claude_code.importlib.import_module", return_value=fake_sdk):
            client = get_client(
                backend="claude_code",
                backend_kwargs={
                    "model_name": "claude-sonnet-4-20250514",
                },
            )
            assert isinstance(client, ClaudeCodeClient)

    def test_init_without_api_key_uses_existing_cli_auth(self):
        fake_sdk = build_fake_sdk([])
        with patch("rlm.clients.claude_code.importlib.import_module", return_value=fake_sdk):
            client = ClaudeCodeClient(
                api_key=None,
                model_name="claude-sonnet-4-20250514",
            )
            assert "ANTHROPIC_API_KEY" not in client.env

    def test_init_with_api_key_sets_env_override(self):
        fake_sdk = build_fake_sdk([])
        with patch("rlm.clients.claude_code.importlib.import_module", return_value=fake_sdk):
            client = ClaudeCodeClient(
                api_key="test-key",
                model_name="claude-sonnet-4-20250514",
            )
            assert client.env["ANTHROPIC_API_KEY"] == "test-key"

    def test_completion_tracks_usage_and_cost(self):
        messages = [
            FakeResultMessage(
                result="Hello from Claude Code",
                usage={"input_tokens": 10, "output_tokens": 5},
                total_cost_usd=0.0123,
            )
        ]
        fake_sdk = build_fake_sdk(messages)

        with patch("rlm.clients.claude_code.importlib.import_module", return_value=fake_sdk):
            client = ClaudeCodeClient(
                api_key="test-key",
                model_name="claude-sonnet-4-20250514",
            )
            response = client.completion("Say hello")

            assert response == "Hello from Claude Code"
            assert client.get_last_usage().total_input_tokens == 10
            assert client.get_last_usage().total_output_tokens == 5
            assert client.get_last_usage().total_cost == 0.0123

            summary = client.get_usage_summary()
            model_summary = summary.model_usage_summaries["claude-sonnet-4-20250514"]
            assert model_summary.total_calls == 1
            assert model_summary.total_input_tokens == 10
            assert model_summary.total_output_tokens == 5
            assert model_summary.total_cost == 0.0123

    def test_message_prompt_sets_system_prompt(self):
        captured: dict[str, object] = {}

        async def fake_query(*, prompt, options):
            captured["prompt"] = prompt
            captured["options"] = options
            yield FakeResultMessage(result="ok", usage={"input_tokens": 2, "output_tokens": 1})

        fake_sdk = SimpleNamespace(
            query=fake_query,
            ClaudeAgentOptions=FakeClaudeAgentOptions,
            ResultMessage=FakeResultMessage,
        )

        with patch("rlm.clients.claude_code.importlib.import_module", return_value=fake_sdk):
            client = ClaudeCodeClient(
                api_key="test-key",
                model_name="claude-sonnet-4-20250514",
            )
            client.completion(
                [
                    {"role": "system", "content": "You are a terse assistant."},
                    {"role": "user", "content": "What is 2+2?"},
                    {"role": "assistant", "content": "Thinking."},
                ]
            )

            assert captured["options"].model == "claude-sonnet-4-20250514"
            assert captured["options"].system_prompt == "You are a terse assistant."
            assert "USER: What is 2+2?" in captured["prompt"]
            assert "ASSISTANT: Thinking." in captured["prompt"]

    def test_acompletion_raises_on_result_error(self):
        messages = [
            FakeResultMessage(
                result="permission denied",
                usage={"input_tokens": 1, "output_tokens": 0},
                is_error=True,
                subtype="error_permission_denied",
            )
        ]
        fake_sdk = build_fake_sdk(messages)

        with patch("rlm.clients.claude_code.importlib.import_module", return_value=fake_sdk):
            client = ClaudeCodeClient(
                api_key="test-key",
                model_name="claude-sonnet-4-20250514",
            )

            with pytest.raises(ValueError, match="Claude Code execution failed"):
                client.completion("Trigger an error")

    def test_completion_timeout(self):
        async def slow_query(*, prompt, options):
            _ = (prompt, options)
            await asyncio.sleep(0.02)
            yield FakeResultMessage(
                result="Too late",
                usage={"input_tokens": 1, "output_tokens": 1},
            )

        fake_sdk = SimpleNamespace(
            query=slow_query,
            ClaudeAgentOptions=FakeClaudeAgentOptions,
            ResultMessage=FakeResultMessage,
        )

        with patch("rlm.clients.claude_code.importlib.import_module", return_value=fake_sdk):
            client = ClaudeCodeClient(
                api_key="test-key",
                model_name="claude-sonnet-4-20250514",
                timeout=0.001,
            )

            with pytest.raises(TimeoutError, match="timed out"):
                client.completion("Hello")
