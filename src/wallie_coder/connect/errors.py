# Block: Base error class for the connect package.
# Every custom error in connect/ inherits from ConnectError.
# That way your harness can catch all model errors with one except block if it wants.
class ConnectError(Exception):
    """Base exception for all model connection errors."""


# Block: Configuration error.
# Raised when required settings (like WALLIE_MODEL) are missing or invalid.
# Catching this early saves you from confusing crashes later during a chat call.
class ConfigError(ConnectError):
    """Raised when model configuration is missing or invalid."""


# Block: Authentication error.
# Raised when an API key is missing, expired, or rejected by the provider.
# Separating this makes it obvious when the user just needs to fix their key.
class AuthenticationError(ConnectError):
    """Raised when provider authentication fails."""


# Block: Rate limit error.
# Raised when you send too many requests or hit your API quota limit.
# Later your harness can catch this specifically to wait a bit and retry.
class RateLimitError(ConnectError):
    """Raised when a provider rate limit or quota is exceeded."""


# Block: Network and connection error.
# Raised for internet issues, a wrong base_url, or requests that take too long.
# Helps separate "can't reach the server" problems from bad prompts or bad keys.
class ModelConnectionError(ConnectError):
    """Raised when connecting to or waiting on a model provider fails."""


# Block: Invalid response error.
# Raised when the model sends back an empty reply or broken JSON for a tool call.
# Keeps bad model output from sneaking into your harness and crashing a tool.
class InvalidResponseError(ConnectError):
    """Raised when a model returns an empty or malformed response."""
