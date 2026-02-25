"""Live integration test for Claude Code client using local Claude CLI auth."""

import os
import shutil

import pytest

from rlm.clients.claude_code import ClaudeCodeClient

RUN_CLAUDE_CODE_INTEGRATION = os.getenv("RUN_CLAUDE_CODE_INTEGRATION", "").lower() in {
    "1",
    "true",
    "yes",
}
DEFAULT_TEST_MODEL = os.getenv("CLAUDE_CODE_TEST_MODEL", "claude-sonnet-4-20250514")
DEFAULT_TEST_TIMEOUT = float(os.getenv("CLAUDE_CODE_TEST_TIMEOUT", "90"))


@pytest.mark.skipif(
    not RUN_CLAUDE_CODE_INTEGRATION,
    reason="Set RUN_CLAUDE_CODE_INTEGRATION=1 to run live Claude Code integration test.",
)
def test_live_claude_code_completion_uses_local_cli_auth():
    pytest.importorskip("claude_agent_sdk")

    if shutil.which("claude") is None:
        pytest.skip("Claude CLI executable was not found in PATH.")

    if os.getenv("ANTHROPIC_API_KEY"):
        pytest.skip(
            "ANTHROPIC_API_KEY is set; unset it to validate local Claude CLI session auth behavior."
        )

    client = ClaudeCodeClient(
        api_key=None,
        model_name=DEFAULT_TEST_MODEL,
        max_turns=1,
        timeout=DEFAULT_TEST_TIMEOUT,
    )

    expected_token = "RLM_CLAUDE_CLI_OK_20260225"
    prompt = f"Reply with exactly this token and nothing else: {expected_token}"
    response = client.completion(prompt).strip()

    assert expected_token in response

    last_usage = client.get_last_usage()
    assert last_usage.total_calls == 1
    assert last_usage.total_input_tokens >= 0
    assert last_usage.total_output_tokens >= 0

    summary = client.get_usage_summary()
    model_summary = summary.model_usage_summaries[DEFAULT_TEST_MODEL]
    assert model_summary.total_calls == 1
