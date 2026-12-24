# Block: Public exports for wallie_coder.tools.
# Re-exports the main classes and helpers so other folders can import from one place.
# Example: "from wallie_coder.tools import ToolRegistry, create_file_tools".
from wallie_coder.tools.base import Tool, ToolError, resolve_safe_path
from wallie_coder.tools.file_tools import create_file_tools
from wallie_coder.tools.registry import ToolRegistry

# Block: Explicit list of public names for this package.
# Tells Python and code editors which items are meant to be imported from outside.
# Keeps internal helpers like _collect_entries cleanly tucked away.
__all__ = [
    "Tool",
    "ToolError",
    "ToolRegistry",
    "create_file_tools",
    "resolve_safe_path",
]
