# Block: Imports for talking to LiteLLM and shaping our outputs.
# json parses tool call arguments from text into Python dicts.
# Our custom errors and types keep LiteLLM details hidden inside this file.
import json
from typing import Any

import litellm

from wallie_coder.connect.config import ModelConfig
from wallie_coder.connect.errors import (
    AuthenticationError,
    ConnectError,
    InvalidResponseError,
    ModelConnectionError,
    RateLimitError,
)
from wallie_coder.connect.types import (
    Message,
    ModelResponse,
    ToolCall,
    ToolDefinition,
)


# Block: Parse a tool call's arguments into a Python dict.
# Providers usually return arguments as a JSON string, though some return a dict or nothing.
# Raises InvalidResponseError if the JSON is broken or is not a key-value object.
def _parse_tool_arguments(raw_args: Any, tool_name: str) -> dict[str, Any]:
    if raw_args is None or raw_args == "":
        return {}

    if isinstance(raw_args, dict):
        return raw_args

    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
        except json.JSONDecodeError as err:
            raise InvalidResponseError(
                f"Tool '{tool_name}' returned invalid JSON arguments: {err}"
            ) from err

        if not isinstance(parsed, dict):
            raise InvalidResponseError(
                f"Tool '{tool_name}' arguments must be a JSON object, "
                f"got {type(parsed).__name__}."
            )
        return parsed

    raise InvalidResponseError(
        f"Tool '{tool_name}' arguments must be a JSON string or dict, "
        f"got {type(raw_args).__name__}."
    )


# Block: Convert LiteLLM's raw response into our clean ModelResponse.
# Pulls out the first choice's message, text content, and any requested tool calls.
# Uses a fallback ID like "call_0" if a provider (like some Gemini/local models) omits it.
def _parse_response(raw_response: Any, default_model: str = "") -> ModelResponse:
    choices = getattr(raw_response, "choices", None)
    if not choices:
        raise InvalidResponseError("Model returned no choices.")

    choice = choices[0]
    raw_msg = getattr(choice, "message", None)
    if raw_msg is None:
        raise InvalidResponseError("Model response choice is missing a message.")

    content = getattr(raw_msg, "content", None)
    raw_tool_calls = getattr(raw_msg, "tool_calls", None) or []

    parsed_tool_calls: list[ToolCall] = []
    for index, raw_tc in enumerate(raw_tool_calls):
        func = getattr(raw_tc, "function", None)
        func_name = getattr(func, "name", None) if func is not None else None
        if not func_name:
            raise InvalidResponseError(
                f"Tool call at index {index} is missing a function name."
            )

        call_id = getattr(raw_tc, "id", None) or f"call_{index}"
        arguments = _parse_tool_arguments(
            getattr(func, "arguments", None),
            func_name,
        )
        parsed_tool_calls.append(
            ToolCall(id=call_id, name=func_name, arguments=arguments)
        )

    message = Message.assistant(content=content, tool_calls=parsed_tool_calls)
    return ModelResponse(
        message=message,
        finish_reason=getattr(choice, "finish_reason", None),
        model=getattr(raw_response, "model", None) or default_model,
    )


# Block: ModelClient class — the single bridge between harness/ and any LLM API.
# You create it once with a ModelConfig, then call client.chat(messages, tools=...).
# All LiteLLM request building and error translation live right here.
class ModelClient:
    # Block: Store the config when the client is created.
    # ModelConfig already validated that model is non-empty.
    # Keeping config on self lets chat() reuse it on every turn.
    def __init__(self, config: ModelConfig) -> None:
        self.config = config

    # Block: Build the keyword arguments for litellm.completion().
    # Only includes optional settings when they are actually set so providers don't complain.
    # Maps our friendly base_url name to LiteLLM's api_base parameter.
    def _build_kwargs(
        self,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": [msg.to_litellm_dict() for msg in messages],
            "timeout": self.config.timeout,
        }

        if self.config.api_key is not None:
            kwargs["api_key"] = self.config.api_key
        if self.config.base_url is not None:
            kwargs["api_base"] = self.config.base_url
        if self.config.temperature is not None:
            kwargs["temperature"] = self.config.temperature
        if self.config.max_tokens is not None:
            kwargs["max_tokens"] = self.config.max_tokens
        if tools:
            kwargs["tools"] = [tool.to_openai_schema() for tool in tools]
        if self.config.extra_params:
            kwargs.update(self.config.extra_params)

        return kwargs

    # Block: Send a chat request to the model and return a clean ModelResponse.
    # Translates LiteLLM exceptions into our own errors so the harness stays provider-agnostic.
    # This is the main method your future agent loop will call over and over.
    def chat(
        self,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
    ) -> ModelResponse:
        kwargs = self._build_kwargs(messages, tools=tools)

        try:
            raw_response = litellm.completion(**kwargs)
        except litellm.AuthenticationError as err:
            raise AuthenticationError(
                f"Authentication failed for '{self.config.model}': {err}"
            ) from err
        except litellm.RateLimitError as err:
            raise RateLimitError(
                f"Rate limit exceeded for '{self.config.model}': {err}"
            ) from err
        except (litellm.APIConnectionError, litellm.Timeout) as err:
            raise ModelConnectionError(
                f"Could not reach '{self.config.model}': {err}"
            ) from err
        except litellm.APIError as err:
            raise ConnectError(
                f"Provider error for '{self.config.model}': {err}"
            ) from err

        return _parse_response(raw_response, default_model=self.config.model)
