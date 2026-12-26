# Block: Standard library and local tool imports.
# partial lets us pre-fill workspace_root once so the model never has to pass it.
# resolve_safe_path and Tool keep every file operation locked inside one folder.
from functools import partial
from pathlib import Path

from wallie_coder.tools.base import Tool, ToolError, resolve_safe_path


# Block: Folders skipped when listing files.
# These folders are huge and noisy (git history, installed packages, cache files).
# Skipping them keeps the model's context clean and saves tokens.
IGNORED_DIRS: set[str] = {
    ".git",
    ".venv",
    "__pycache__",
    "node_modules",
    ".pytest_cache",
}


# Block: Read a file (optionally a specific line range) with line numbers.
# Checks the path is safe, exists, and is a real file before reading it as UTF-8 text.
# Adding line numbers makes it much easier for the model to talk about exact spots in code.
def read_file(
    workspace_root: Path,
    path: str,
    start_line: int | None = None,
    end_line: int | None = None,
) -> str:
    target = resolve_safe_path(workspace_root, path)
    if not target.exists():
        raise ToolError(f"File not found: '{path}'.")
    if target.is_dir():
        raise ToolError(f"Path is a directory, not a file: '{path}'.")

    if start_line is not None and start_line < 1:
        raise ToolError("start_line must be at least 1.")
    if end_line is not None and start_line is not None and end_line < start_line:
        raise ToolError("end_line cannot be smaller than start_line.")

    text = target.read_text(encoding="utf-8", errors="replace")
    if not text:
        return "(empty file)"

    lines = text.splitlines()
    start_idx = (start_line - 1) if start_line is not None else 0
    selected = lines[start_idx:end_line]
    if not selected:
        return "(no lines in requested range)"

    first_num = start_idx + 1
    return "\n".join(
        f"{line_num}: {line}"
        for line_num, line in enumerate(selected, start=first_num)
    )


# Block: Recursive helper that gathers files and folders up to max_depth.
# Walks one folder at a time, sorting names so the output stays neat and predictable.
# Adds a trailing "/" to folders so the model can tell files and folders apart quickly.
def _collect_entries(
    root: Path,
    current: Path,
    depth: int,
    max_depth: int,
    results: list[str],
) -> None:
    for entry in sorted(current.iterdir(), key=lambda p: p.name):
        if entry.name in IGNORED_DIRS:
            continue

        rel = entry.relative_to(root).as_posix()
        if entry.is_dir():
            results.append(f"{rel}/")
            if depth < max_depth:
                _collect_entries(root, entry, depth + 1, max_depth, results)
        else:
            results.append(rel)


# Block: List files and folders inside the workspace.
# Lets the model explore the project structure before deciding which file to open.
# Limits recursion with max_depth so giant projects don't flood the prompt.
def list_files(
    workspace_root: Path,
    path: str = ".",
    max_depth: int = 3,
) -> str:
    if max_depth < 1:
        raise ToolError("max_depth must be at least 1.")

    target = resolve_safe_path(workspace_root, path)
    if not target.exists():
        raise ToolError(f"Directory not found: '{path}'.")
    if not target.is_dir():
        raise ToolError(f"Path is a file, not a directory: '{path}'.")

    root = Path(workspace_root).resolve()
    results: list[str] = []
    _collect_entries(root, target, depth=1, max_depth=max_depth, results=results)

    if not results:
        return "(empty directory)"
    return "\n".join(results)


# Block: Create a new file or overwrite an existing one.
# Automatically makes missing parent folders so writing "src/app/main.py" just works.
# Refuses to overwrite a folder and reports how many characters were saved.
def write_file(workspace_root: Path, path: str, content: str) -> str:
    target = resolve_safe_path(workspace_root, path)
    if target.exists() and target.is_dir():
        raise ToolError(f"Cannot overwrite a directory: '{path}'.")

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")

    rel = target.relative_to(Path(workspace_root).resolve()).as_posix()
    return f"Wrote {len(content)} characters to {rel}."


# Block: Replace one exact snippet inside an existing file.
# Requires old_text to match exactly once so the model never edits the wrong spot by accident.
# If it finds 0 or multiple matches, it raises a clear message telling the model what to fix.
def edit_file(
    workspace_root: Path,
    path: str,
    old_text: str,
    new_text: str,
) -> str:
    if not old_text:
        raise ToolError("old_text cannot be empty.")

    target = resolve_safe_path(workspace_root, path)
    if not target.exists():
        raise ToolError(f"File not found: '{path}'.")
    if target.is_dir():
        raise ToolError(f"Path is a directory, not a file: '{path}'.")

    content = target.read_text(encoding="utf-8")
    matches = content.count(old_text)
    if matches == 0:
        raise ToolError(f"Could not find target text in '{path}'.")
    if matches > 1:
        raise ToolError(
            f"Found target text {matches} times in '{path}'. "
            "Include more surrounding lines so only one spot matches."
        )

    updated = content.replace(old_text, new_text, 1)
    target.write_text(updated, encoding="utf-8")

    rel = target.relative_to(Path(workspace_root).resolve()).as_posix()
    return f"Edited {rel} successfully."


# Block: Bundle all 4 starter file tools bound to one workspace folder.
# Uses partial() to lock workspace_root in place, leaving only model-facing parameters exposed.
# Returns ready-to-register Tool objects for ToolRegistry.
def create_file_tools(workspace_root: str | Path) -> list[Tool]:
    root = Path(workspace_root).resolve()

    read_tool = Tool(
        name="read_file",
        description="Read a text file from the workspace with line numbers.",
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path to the file inside the workspace.",
                },
                "start_line": {
                    "type": "integer",
                    "description": "Optional 1-indexed first line to read.",
                },
                "end_line": {
                    "type": "integer",
                    "description": "Optional 1-indexed last line to read (inclusive).",
                },
            },
            "required": ["path"],
        },
        handler=partial(read_file, workspace_root=root),
    )

    list_tool = Tool(
        name="list_files",
        description="List files and folders inside a workspace directory.",
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Optional relative directory path (defaults to '.').",
                },
                "max_depth": {
                    "type": "integer",
                    "description": "How many folder levels deep to list (defaults to 3).",
                },
            },
        },
        handler=partial(list_files, workspace_root=root),
    )

    write_tool = Tool(
        name="write_file",
        description="Create a new file or overwrite an existing file in the workspace.",
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path to the file to write.",
                },
                "content": {
                    "type": "string",
                    "description": "Full text content to save in the file.",
                },
            },
            "required": ["path", "content"],
        },
        handler=partial(write_file, workspace_root=root),
    )

    edit_tool = Tool(
        name="edit_file",
        description="Replace one exact unique snippet of text inside an existing file.",
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path to the file to edit.",
                },
                "old_text": {
                    "type": "string",
                    "description": "Exact existing text to find (must match once).",
                },
                "new_text": {
                    "type": "string",
                    "description": "Replacement text to put in its place.",
                },
            },
            "required": ["path", "old_text", "new_text"],
        },
        handler=partial(edit_file, workspace_root=root),
    )

    return [read_tool, list_tool, write_tool, edit_tool]
