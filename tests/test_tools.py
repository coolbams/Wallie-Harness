# Block: Test imports.
# Path represents temporary folders created by pytest's built-in tmp_path fixture.
# ToolCall comes from connect/ so we test the exact handoff the agent loop will use.
from pathlib import Path

import pytest

from wallie_coder.connect import ToolCall
from wallie_coder.tools import (
    ToolError,
    ToolRegistry,
    create_file_tools,
    resolve_safe_path,
)
from wallie_coder.tools.file_tools import edit_file, list_files, read_file, write_file


# Block: Tests for the safe path guard.
# Confirms valid paths inside the workspace pass through cleanly.
# Confirms "../", absolute paths like "/etc/passwd", and blank strings are blocked.
def test_resolve_safe_path(tmp_path: Path) -> None:
    allowed = resolve_safe_path(tmp_path, "src/app.py")
    assert allowed == (tmp_path / "src/app.py").resolve()

    with pytest.raises(ToolError, match="outside the workspace"):
        resolve_safe_path(tmp_path, "../outside.txt")

    with pytest.raises(ToolError, match="outside the workspace"):
        resolve_safe_path(tmp_path, "/etc/passwd")

    with pytest.raises(ToolError, match="empty"):
        resolve_safe_path(tmp_path, "   ")


# Block: Tests for write_file and read_file.
# Checks auto-creation of nested folders, 1-indexed line numbers, and line slicing.
# Also confirms missing files and reversed line ranges raise clear ToolErrors.
def test_write_and_read_file(tmp_path: Path) -> None:
    result = write_file(tmp_path, "sub/hello.txt", "alpha\nbeta\ngamma\ndelta")
    assert "sub/hello.txt" in result

    full = read_file(tmp_path, "sub/hello.txt")
    assert full == "1: alpha\n2: beta\n3: gamma\n4: delta"

    partial = read_file(tmp_path, "sub/hello.txt", start_line=2, end_line=3)
    assert partial == "2: beta\n3: gamma"

    with pytest.raises(ToolError, match="File not found"):
        read_file(tmp_path, "missing.txt")

    with pytest.raises(ToolError, match="smaller than start_line"):
        read_file(tmp_path, "sub/hello.txt", start_line=4, end_line=2)


# Block: Tests for list_files.
# Verifies ignored folders (.git, .venv, __pycache__) are hidden from output.
# Verifies max_depth=1 stops recursion after showing top-level folders.
def test_list_files_ignores_noisy_dirs_and_respects_depth(tmp_path: Path) -> None:
    write_file(tmp_path, "README.md", "hi")
    write_file(tmp_path, "src/main.py", "print('hi')")
    write_file(tmp_path, "src/deep/file.py", "pass")
    write_file(tmp_path, ".git/config", "ignored")
    write_file(tmp_path, ".venv/bin/python", "ignored")
    write_file(tmp_path, "__pycache__/x.pyc", "ignored")

    all_entries = list_files(tmp_path, max_depth=3)
    assert "README.md" in all_entries
    assert "src/" in all_entries
    assert "src/main.py" in all_entries
    assert "src/deep/file.py" in all_entries
    assert ".git" not in all_entries
    assert ".venv" not in all_entries
    assert "__pycache__" not in all_entries

    shallow = list_files(tmp_path, max_depth=1)
    assert "README.md" in shallow
    assert "src/" in shallow
    assert "src/main.py" not in shallow


# Block: Tests for edit_file.
# Confirms a single exact match is replaced cleanly on disk.
# Confirms empty, missing, and duplicate matches all fail loudly with ToolError.
def test_edit_file(tmp_path: Path) -> None:
    write_file(tmp_path, "notes.txt", "one\ntwo\nthree\n")

    msg = edit_file(tmp_path, "notes.txt", "two", "TWO")
    assert "Edited notes.txt" in msg
    assert (tmp_path / "notes.txt").read_text(encoding="utf-8") == "one\nTWO\nthree\n"

    with pytest.raises(ToolError, match="Could not find"):
        edit_file(tmp_path, "notes.txt", "missing", "x")

    with pytest.raises(ToolError, match="cannot be empty"):
        edit_file(tmp_path, "notes.txt", "", "x")

    write_file(tmp_path, "dup.txt", "hi\nhi\n")
    with pytest.raises(ToolError, match="2 times"):
        edit_file(tmp_path, "dup.txt", "hi", "bye")


# Block: Tests for ToolRegistry registration, schemas, and execution.
# Checks all 4 starter tools register, duplicate names fail, and schemas convert for connect/.
# Also verifies unknown tools, bad arguments, and blocked paths return "Error: ..." messages.
def test_registry_register_execute_and_errors(tmp_path: Path) -> None:
    registry = ToolRegistry()
    tools = create_file_tools(tmp_path)
    registry.register_many(tools)

    assert registry.names() == ["read_file", "list_files", "write_file", "edit_file"]

    with pytest.raises(ToolError, match="already registered"):
        registry.register(tools[0])

    defs = registry.definitions()
    assert len(defs) == 4
    assert defs[0].to_openai_schema()["type"] == "function"

    write_msg = registry.execute(
        ToolCall(
            id="call_1",
            name="write_file",
            arguments={"path": "demo.txt", "content": "hello wallie"},
        )
    )
    assert write_msg.role == "tool"
    assert write_msg.tool_call_id == "call_1"
    assert "Wrote 12 characters" in write_msg.content

    read_msg = registry.execute(
        ToolCall(
            id="call_2",
            name="read_file",
            arguments={"path": "demo.txt"},
        )
    )
    assert read_msg.content == "1: hello wallie"

    unknown_msg = registry.execute(
        ToolCall(id="call_3", name="delete_everything", arguments={})
    )
    assert unknown_msg.content.startswith("Error: Unknown tool")

    bad_arg_msg = registry.execute(
        ToolCall(id="call_4", name="read_file", arguments={"wrong_param": "demo.txt"})
    )
    assert bad_arg_msg.content.startswith("Error:")

    escape_msg = registry.execute(
        ToolCall(id="call_5", name="read_file", arguments={"path": "../secret.txt"})
    )
    assert "outside the workspace" in escape_msg.content
