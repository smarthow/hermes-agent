from __future__ import annotations

import shutil

from tools.file_tools import patch_tool, write_file_tool
from tools.workspace_quota import (
    is_read_only_command, is_workspace_cleanup_command, workspace_write_denial,
)


def _enable_quota(monkeypatch, workspace, *, free=64 * 1024**2):
    monkeypatch.setenv("TERMINAL_CWD", str(workspace))
    monkeypatch.setenv("SMARTHOW_WORKSPACE_QUOTA_BYTES", str(6 * 1024**3))
    monkeypatch.setenv("SMARTHOW_MIN_FREE_BYTES", str(512 * 1024**2))
    monkeypatch.setattr(
        "tools.workspace_quota.shutil.disk_usage",
        lambda _path: shutil._ntuple_diskusage(8 * 1024**3, 8 * 1024**3 - free, free),
    )


def test_capacity_guard_blocks_writes_but_keeps_read_commands(monkeypatch, tmp_path):
    _enable_quota(monkeypatch, tmp_path)

    assert "sem capacidade" in workspace_write_denial(incoming_bytes=1)
    assert is_read_only_command("ls -la") is True
    assert is_read_only_command("git status --short") is True
    assert is_read_only_command("printf value > output.txt") is False
    assert is_read_only_command("python script.py") is False
    assert is_read_only_command("find . -exec python writer.py ;") is False
    assert is_read_only_command("sort input.txt -o output.txt") is False
    assert is_read_only_command("git diff --output=changes.txt") is False
    assert is_read_only_command("ls\npython writer.py") is False
    assert is_read_only_command("ls & python writer.py") is False
    assert is_workspace_cleanup_command(f"rm -rf {tmp_path / 'cache'}") is True
    assert is_workspace_cleanup_command("rm -rf /") is False


def test_file_tools_enforce_capacity_before_mutating(monkeypatch, tmp_path):
    _enable_quota(monkeypatch, tmp_path)
    target = tmp_path / "blocked.txt"

    write_result = write_file_tool(str(target), "new content")
    patch_result = patch_tool(
        mode="replace", path=str(target), old_string="old", new_string="new",
    )

    assert "sem capacidade" in write_result
    assert "sem capacidade" in patch_result
    assert not target.exists()


def test_terminal_and_execute_code_cannot_bypass_capacity(monkeypatch, tmp_path):
    _enable_quota(monkeypatch, tmp_path)
    from tools import code_execution_tool
    from tools.terminal_tool import terminal_tool

    monkeypatch.setattr(code_execution_tool, "SANDBOX_AVAILABLE", True)
    terminal_result = terminal_tool(f"printf data > {tmp_path / 'terminal.txt'}")
    code_result = code_execution_tool.execute_code("open('code.txt', 'w').write('data')")

    assert "sem capacidade" in terminal_result
    assert "sem capacidade" in code_result
    assert not (tmp_path / "terminal.txt").exists()
    assert not (tmp_path / "code.txt").exists()


def test_delete_only_patch_can_recover_space(monkeypatch, tmp_path):
    target = tmp_path / "old-cache.txt"
    target.write_text("delete me", encoding="utf-8")
    _enable_quota(monkeypatch, tmp_path)

    result = patch_tool(
        mode="patch",
        patch=f"*** Begin Patch\n*** Delete File: {target}\n*** End Patch",
    )

    assert "error" not in result.lower()
    assert not target.exists()


def test_quota_allows_replacement_without_double_counting_existing_file(monkeypatch, tmp_path):
    target = tmp_path / "existing.txt"
    target.write_bytes(b"x" * 128)
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("SMARTHOW_WORKSPACE_QUOTA_BYTES", "128")
    monkeypatch.setenv("SMARTHOW_MIN_FREE_BYTES", "0")
    monkeypatch.setattr(
        "tools.workspace_quota.shutil.disk_usage",
        lambda _path: shutil._ntuple_diskusage(1024, 128, 896),
    )

    assert workspace_write_denial(incoming_bytes=128, target_path=str(target)) is None
