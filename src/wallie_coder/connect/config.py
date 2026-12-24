# Block: Standard library and dependency imports.
# os reads environment variables, dotenv loads them from a local .env file.
# ConfigError lets us report missing or badly formatted settings clearly.
from dataclasses import dataclass, field
import os
from typing import Any

from dotenv import load_dotenv

from wallie_coder.connect.errors import ConfigError


# Block: Helper to read an optional environment variable.
# Treats missing values and blank/whitespace strings as None.
# Keeps from_env() clean and avoids sending empty strings to APIs.
def _get_optional_env(name: str) -> str | None:
    value = os.getenv(name)
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


# Block: Helper to parse an optional float from an environment variable.
# Converts strings like "0.2" into real Python floats.
# Raises a clear ConfigError if someone puts invalid text like "warm".
def _get_optional_float(name: str) -> float | None:
    raw = _get_optional_env(name)
    if raw is None:
        return None
    try:
        return float(raw)
    except ValueError as err:
        raise ConfigError(f"{name} must be a number, got {raw!r}.") from err


# Block: Helper to parse an optional integer from an environment variable.
# Converts strings like "2048" into real Python ints.
# Raises a clear ConfigError if the value cannot be turned into a whole number.
def _get_optional_int(name: str) -> int | None:
    raw = _get_optional_env(name)
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError as err:
        raise ConfigError(f"{name} must be a whole number, got {raw!r}.") from err


# Block: ModelConfig data container.
# Holds every setting needed to talk to a model provider (model name, key, URL, limits).
# extra_params is an escape hatch for any special provider-specific setting later.
@dataclass
class ModelConfig:
    model: str
    api_key: str | None = None
    base_url: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    timeout: float = 60.0
    extra_params: dict[str, Any] = field(default_factory=dict)

    # Block: Validate model name right after creation.
    # Trims extra spaces and stops immediately if the model string is empty.
    # Fails fast with a helpful error instead of failing mid-request.
    def __post_init__(self) -> None:
        self.model = self.model.strip()
        if not self.model:
            raise ConfigError("Model name cannot be empty.")

    # Block: Build a ModelConfig from environment variables (and optional .env file).
    # Reads WALLIE_MODEL (required) plus optional overrides like WALLIE_BASE_URL.
    # Pass load_dotenv_file=False in tests so your real .env never interferes.
    @classmethod
    def from_env(cls, load_dotenv_file: bool = True) -> "ModelConfig":
        if load_dotenv_file:
            load_dotenv()

        model = _get_optional_env("WALLIE_MODEL")
        if model is None:
            raise ConfigError(
                "WALLIE_MODEL is not set. Example values: "
                "'gemini/gemini-2.5-flash' or 'openai/gpt-4o-mini'."
            )

        timeout = _get_optional_float("WALLIE_TIMEOUT")
        if timeout is None:
            timeout = 60.0

        return cls(
            model=model,
            api_key=_get_optional_env("WALLIE_API_KEY"),
            base_url=_get_optional_env("WALLIE_BASE_URL"),
            temperature=_get_optional_float("WALLIE_TEMPERATURE"),
            max_tokens=_get_optional_int("WALLIE_MAX_TOKENS"),
            timeout=timeout,
        )
