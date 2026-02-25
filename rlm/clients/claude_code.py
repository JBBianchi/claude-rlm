import asyncio
import importlib
from collections import defaultdict
from typing import Any

from rlm.clients.base_lm import BaseLM
from rlm.core.types import ModelUsageSummary, UsageSummary


class ClaudeCodeClient(BaseLM):
    """
    LM client for running models with Claude Code via the Claude Agent SDK.

    Authentication behavior:
    - If api_key is provided, it is passed via ANTHROPIC_API_KEY for this client.
    - If api_key is omitted, Claude Code CLI auth is used (for example, an existing /login session).
    """

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        max_turns: int | None = 1,
        permission_mode: str = "plan",
        cwd: str | None = None,
        allowed_tools: list[str] | None = None,
        disallowed_tools: list[str] | None = None,
        env: dict[str, str] | None = None,
        **kwargs,
    ):
        super().__init__(model_name=model_name, **kwargs)

        try:
            sdk_module = importlib.import_module("claude_agent_sdk")
        except ImportError as exc:
            raise ImportError(
                "Claude Agent SDK is required for claude_code backend. "
                "Install with `pip install claude-agent-sdk`."
            ) from exc

        self.query = getattr(sdk_module, "query", None)
        self.claude_agent_options_cls = getattr(sdk_module, "ClaudeAgentOptions", None)
        self.result_message_cls = getattr(sdk_module, "ResultMessage", None)

        if self.query is None or self.claude_agent_options_cls is None:
            raise ValueError(
                "Invalid claude_agent_sdk installation. Expected query, ClaudeAgentOptions, "
                "and ResultMessage exports."
            )

        self.model_name = model_name
        self.max_turns = max_turns
        self.permission_mode = permission_mode
        self.cwd = cwd
        self.allowed_tools = allowed_tools
        self.disallowed_tools = disallowed_tools
        self.env = dict(env) if env else {}
        if api_key is not None:
            self.env["ANTHROPIC_API_KEY"] = api_key

        self.model_call_counts: dict[str, int] = defaultdict(int)
        self.model_input_tokens: dict[str, int] = defaultdict(int)
        self.model_output_tokens: dict[str, int] = defaultdict(int)
        self.model_total_tokens: dict[str, int] = defaultdict(int)
        self.model_costs: dict[str, float] = defaultdict(float)

        self.last_prompt_tokens = 0
        self.last_completion_tokens = 0
        self.last_cost: float | None = None

    def completion(self, prompt: str | list[dict[str, Any]], model: str | None = None) -> str:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.acompletion(prompt, model=model))

        raise RuntimeError(
            "ClaudeCodeClient.completion cannot be used inside an active event loop. "
            "Use acompletion() instead."
        )

    async def acompletion(
        self, prompt: str | list[dict[str, Any]], model: str | None = None
    ) -> str:
        prompt_text, system_prompt = self.prepare_prompt(prompt)

        model = model or self.model_name
        if not model:
            raise ValueError("Model name is required for Claude Code client.")

        options = self.build_options(model=model, system_prompt=system_prompt)

        async def run_query() -> tuple[Any | None, str]:
            result_message = None
            last_assistant_text = ""

            async for message in self.query(prompt=prompt_text, options=options):
                if self.result_message_cls is not None and isinstance(message, self.result_message_cls):
                    result_message = message
                    continue

                if (
                    hasattr(message, "subtype")
                    and hasattr(message, "duration_ms")
                    and hasattr(message, "is_error")
                ):
                    result_message = message
                    continue

                if hasattr(message, "content"):
                    text = self.extract_text_from_content(getattr(message, "content"))
                    if text:
                        last_assistant_text = text

            return result_message, last_assistant_text

        try:
            result_message, fallback_text = await asyncio.wait_for(
                run_query(),
                timeout=self.timeout,
            )
        except asyncio.TimeoutError as exc:
            raise TimeoutError(
                f"Claude Code query timed out after {self.timeout} seconds."
            ) from exc

        if result_message is None:
            raise ValueError("Claude Code query returned no result message.")

        if getattr(result_message, "is_error", False):
            details = getattr(result_message, "result", None) or getattr(
                result_message, "subtype", "unknown_error"
            )
            raise ValueError(f"Claude Code execution failed: {details}")

        response = getattr(result_message, "result", None)
        if response is None:
            response = fallback_text
        if response is None or str(response).strip() == "":
            raise ValueError("Claude Code query returned an empty response.")

        self.track_cost(result_message, model)
        return str(response)

    def prepare_prompt(self, prompt: str | list[dict[str, Any]]) -> tuple[str, str | None]:
        if isinstance(prompt, str):
            return prompt, None

        if isinstance(prompt, list) and all(isinstance(item, dict) for item in prompt):
            system_parts: list[str] = []
            transcript_parts: list[str] = []

            for message in prompt:
                role = str(message.get("role", "user"))
                content = str(message.get("content", ""))
                if role == "system":
                    system_parts.append(content)
                else:
                    transcript_parts.append(f"{role.upper()}: {content}")

            user_prompt = "\n\n".join(transcript_parts).strip()
            if not user_prompt:
                user_prompt = "Follow the system instructions and provide a direct answer."

            system_prompt = "\n\n".join(system_parts).strip() or None
            return user_prompt, system_prompt

        raise ValueError(f"Invalid prompt type: {type(prompt)}")

    def build_options(self, model: str, system_prompt: str | None = None) -> Any:
        options_kwargs: dict[str, Any] = dict(self.kwargs)
        options_kwargs["model"] = model
        options_kwargs["max_turns"] = self.max_turns
        options_kwargs["permission_mode"] = self.permission_mode
        options_kwargs["env"] = self.env.copy()

        if self.cwd is not None:
            options_kwargs["cwd"] = self.cwd
        if self.allowed_tools is not None:
            options_kwargs["allowed_tools"] = self.allowed_tools
        if self.disallowed_tools is not None:
            options_kwargs["disallowed_tools"] = self.disallowed_tools
        if system_prompt:
            options_kwargs["system_prompt"] = system_prompt

        return self.claude_agent_options_cls(**options_kwargs)

    def extract_text_from_content(self, content: Any) -> str:
        if isinstance(content, str):
            return content
        if not isinstance(content, list):
            return ""

        text_blocks: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text")
                if text:
                    text_blocks.append(str(text))
                continue

            text = getattr(block, "text", None)
            if text:
                text_blocks.append(str(text))

        return "".join(text_blocks)

    def extract_token_count(self, usage: dict[str, Any], keys: list[str]) -> int:
        for key in keys:
            value = usage.get(key)
            if isinstance(value, (int, float)):
                return int(value)
        return 0

    def track_cost(self, result_message: Any, model: str) -> None:
        self.model_call_counts[model] += 1

        usage = getattr(result_message, "usage", None) or {}
        input_tokens = self.extract_token_count(
            usage,
            ["input_tokens", "inputTokens", "prompt_tokens", "promptTokens"],
        )
        output_tokens = self.extract_token_count(
            usage,
            ["output_tokens", "outputTokens", "completion_tokens", "completionTokens"],
        )

        self.model_input_tokens[model] += input_tokens
        self.model_output_tokens[model] += output_tokens
        self.model_total_tokens[model] += input_tokens + output_tokens

        self.last_prompt_tokens = input_tokens
        self.last_completion_tokens = output_tokens

        cost_value = getattr(result_message, "total_cost_usd", None)
        if isinstance(cost_value, (int, float)) and cost_value > 0:
            self.last_cost = float(cost_value)
            self.model_costs[model] += self.last_cost
        else:
            self.last_cost = None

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
            total_cost=self.last_cost,
        )
