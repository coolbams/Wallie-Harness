# Block: Public exports for wallie_coder.connect.
# Re-exports the main classes and errors so other folders can import from one place.
# Example: "from wallie_coder.connect import ModelClient, ModelConfig, Message".
from wallie_coder.connect.client import ModelClient
from wallie_coder.connect.config import ModelConfig
from wallie_coder.connect.errors import (
    AuthenticationError,
    ConfigError,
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

# Block: Explicit list of public names for this package.
# Tells Python (and code editors) which items are meant to be imported from outside.
# Keeps internal helpers like _parse_response cleanly tucked away.
__all__ = [
    "AuthenticationError",
    "ConfigError",
    "ConnectError",
    "InvalidResponseError",
    "Message",
    "ModelClient",
    "ModelConfig",
    "ModelConnectionError",
    "ModelResponse",
    "RateLimitError",
    "ToolCall",
    "ToolDefinition",
]
