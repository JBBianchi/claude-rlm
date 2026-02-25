import asyncio
import json
import shutil
import subprocess
from collections import defaultdict
from typing import Any

from rlm.clients.base_lm import BaseLM
from rlm.core.types import ModelUsageSummary, UsageSummary

DEFAULT_CLAUDE_CODE_MODEL = "sonnet"


class ClaudeCodeClient(BaseLM):
    """
    LM Client that uses the Claude Code CLI (claude) via subprocess.
    Enables users with Claude Max subscriptions (no API keys) to use RLM.

    Requires the `claude` CLI to be installed and authenticated.
    """

    def __init__(
        self,
        model_name: str | None = None,
        claude_binary: str | None = None,
        max_turns: int = 1,
        **kwargs,
    ):
        super().__init__(model_name=model_name or DEFAULT_CLAUDE_CODE_MODEL, **kwargs)
        self.model_name = model_name or DEFAULT_CLAUDE_CODE_MODEL
        self.max_turns = max_turns

        # Resolve claude binary path
        if claude_binary:
            self.claude_binary = claude_binary
        else:
            resolved = shutil.which("claude")
            if resolved is None:
                raise ValueError(
                    "Claude Code CLI ('claude') not found on PATH. "
                    "Install it from https://docs.anthropic.com/en/docs/claude-code "
                    "or pass claude_binary='/path/to/claude'."
                )
            self.claude_binary = resolved

        # Per-model usage tracking
        self.model_call_counts: dict[str, int] = defaultdict(int)
        self.model_input_tokens: dict[str, int] = defaultdict(int)
        self.model_output_tokens: dict[str, int] = defaultdict(int)
        self.model_total_tokens: dict[str, int] = defaultdict(int)
        self.model_costs: dict[str, float] = defaultdict(float)

        # Last call tracking
        self.last_prompt_tokens = 0
        self.last_completion_tokens = 0

    def completion(self, prompt: str | list[dict[str, Any]], model: str | None = None) -> str:
        prompt_text, system_prompt = self._prepare_prompt(prompt)

        model = model or self.model_name
        if not model:
            raise ValueError("Model name is required for Claude Code client.")

        cmd = self._build_command(prompt_text, system_prompt, model)

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
        except FileNotFoundError as err:
            raise ValueError(
                f"Claude Code CLI not found at '{self.claude_binary}'. "
                "Ensure it is installed and on your PATH."
            ) from err
        except subprocess.TimeoutExpired as err:
            raise TimeoutError(f"Claude Code CLI timed out after {self.timeout}s.") from err

        if result.returncode != 0:
            raise RuntimeError(
                f"Claude Code CLI failed (exit code {result.returncode}): {result.stderr.strip()}"
            )

        return self._parse_response(result.stdout, model)

    async def acompletion(
        self, prompt: str | list[dict[str, Any]], model: str | None = None
    ) -> str:
        prompt_text, system_prompt = self._prepare_prompt(prompt)

        model = model or self.model_name
        if not model:
            raise ValueError("Model name is required for Claude Code client.")

        cmd = self._build_command(prompt_text, system_prompt, model)

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        try:
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(),
                timeout=self.timeout,
            )
        except TimeoutError as err:
            proc.kill()
            await proc.wait()
            raise TimeoutError(f"Claude Code CLI timed out after {self.timeout}s.") from err

        if proc.returncode != 0:
            raise RuntimeError(
                f"Claude Code CLI failed (exit code {proc.returncode}): {stderr.decode().strip()}"
            )

        return self._parse_response(stdout.decode(), model)

    def _prepare_prompt(self, prompt: str | list[dict[str, Any]]) -> tuple[str, str | None]:
        """Convert prompt to CLI-compatible format: (prompt_text, system_prompt_or_none)."""
        if isinstance(prompt, str):
            return prompt, None

        if isinstance(prompt, list) and all(isinstance(item, dict) for item in prompt):
            system_parts: list[str] = []
            conversation_parts: list[str] = []

            for msg in prompt:
                role = msg.get("role", "user")
                content = msg.get("content", "")

                if role == "system":
                    system_parts.append(content)
                elif role == "assistant":
                    conversation_parts.append(f"[Assistant]: {content}")
                else:
                    conversation_parts.append(f"[User]: {content}")

            prompt_text = "\n\n".join(conversation_parts)
            system_text = "\n\n".join(system_parts) if system_parts else None
            return prompt_text, system_text

        raise ValueError(f"Invalid prompt type: {type(prompt)}")

    def _build_command(
        self,
        prompt_text: str,
        system_prompt: str | None,
        model: str,
    ) -> list[str]:
        """Build the claude CLI command as a list of arguments."""
        cmd = [
            self.claude_binary,
            "-p",
            prompt_text,
            "--output-format",
            "json",
            "--max-turns",
            str(self.max_turns),
            "--model",
            model,
        ]

        if system_prompt:
            cmd.extend(["--append-system-prompt", system_prompt])

        return cmd

    def _parse_response(self, raw_output: str, model: str) -> str:
        """Parse the JSON output from claude CLI and track usage."""
        data = json.loads(raw_output)

        if data.get("is_error"):
            raise RuntimeError(
                f"Claude Code returned an error: {data.get('result', 'unknown error')}"
            )

        result = data.get("result", "")

        # Extract usage
        usage = data.get("usage", {})
        input_tokens = usage.get("input_tokens", 0)
        output_tokens = usage.get("output_tokens", 0)

        # Extract cost
        cost = data.get("total_cost_usd")

        self._track_usage(model, input_tokens, output_tokens, cost)

        return result

    def _track_usage(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cost: float | None,
    ):
        """Track per-model usage statistics."""
        self.model_call_counts[model] += 1
        self.model_input_tokens[model] += input_tokens
        self.model_output_tokens[model] += output_tokens
        self.model_total_tokens[model] += input_tokens + output_tokens

        # Track last call for handler to read
        self.last_prompt_tokens = input_tokens
        self.last_completion_tokens = output_tokens

        if cost is not None and cost > 0:
            self.model_costs[model] += cost

    def get_usage_summary(self) -> UsageSummary:
        model_summaries = {}
        for model in self.model_call_counts:
            cost = self.model_costs.get(model)
            model_summaries[model] = ModelUsageSummary(
                total_calls=self.model_call_counts[model],
                total_input_tokens=self.model_input_tokens[model],
                total_output_tokens=self.model_output_tokens[model],
                total_cost=cost if cost else None,
            )
        return UsageSummary(model_usage_summaries=model_summaries)

    def get_last_usage(self) -> ModelUsageSummary:
        return ModelUsageSummary(
            total_calls=1,
            total_input_tokens=self.last_prompt_tokens,
            total_output_tokens=self.last_completion_tokens,
        )
