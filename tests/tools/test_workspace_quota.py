from __future__ import annotations

import shutil
import threading

import pytest

from tools.file_tools import patch_tool, write_file_tool
from tools.workspace_quota import (
    execute_workspace_cleanup,
    invalidate_workspace_size_cache, is_read_only_command,
    prepare_workspace_cleanup,
    workspace_write_denial,
    workspace_write_reservation,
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
    assert is_read_only_command("ls -la") is False
    assert is_read_only_command("./ls -la") is False
    assert is_read_only_command("/tmp/ls -la") is False
    assert is_read_only_command("git status --short") is False
    assert is_read_only_command("printf value > output.txt") is False
    assert is_read_only_command("python script.py") is False
    assert is_read_only_command("find . -exec python writer.py ;") is False
    assert is_read_only_command("sort input.txt -o output.txt") is False
    assert is_read_only_command("sort input.txt -ooutput.txt") is False
    assert is_read_only_command("git diff") is False
    assert is_read_only_command("git show") is False
    assert is_read_only_command("uniq input.bin output.bin") is False
    assert is_read_only_command("git branch new") is False
    assert is_read_only_command("find . -fprint0 output.bin") is False
    assert is_read_only_command("file --compile -m custom.magic") is False
    assert is_read_only_command("rg --pre 'touch /tmp/marker' x README.md") is False
    assert is_read_only_command("rg --pre=writer x README.md") is False
    assert is_read_only_command("ls\npython writer.py") is False
    assert is_read_only_command("ls & python writer.py") is False


def test_file_tools_enforce_capacity_before_mutating(monkeypatch, tmp_path):
    _enable_quota(monkeypatch, tmp_path)
    target = tmp_path / "blocked.txt"

    write_result = write_file_tool(str(target), "new content")
    target.write_text("old", encoding="utf-8")
    patch_result = patch_tool(
        mode="replace", path=str(target), old_string="old", new_string="new",
    )

    assert "sem capacidade" in write_result
    assert "sem capacidade" in patch_result
    assert target.read_text(encoding="utf-8") == "old"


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


def test_terminal_cleanup_uses_explicit_workdir_for_containment(monkeypatch, tmp_path):
    from tools.terminal_tool import terminal_tool

    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    victim = outside / "victim"
    victim.write_text("keep", encoding="utf-8")
    _enable_quota(monkeypatch, workspace)

    result = terminal_tool("rm victim", workdir=str(outside))

    assert "sem capacidade" in result
    assert victim.exists()


def test_terminal_can_structurally_remove_workspace_tree_at_capacity(monkeypatch, tmp_path):
    from tools.terminal_tool import terminal_tool

    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "large.bin").write_bytes(b"x" * 128)
    _enable_quota(monkeypatch, tmp_path)

    result = terminal_tool("rm -rf cache", workdir=str(tmp_path), force=True)

    assert '"exit_code": 0' in result
    assert not cache.exists()


def test_structured_cleanup_never_follows_workspace_symlinks(tmp_path):
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    victim = outside / "victim"
    victim.write_text("keep", encoding="utf-8")
    link = workspace / "outside-link"
    link.symlink_to(outside, target_is_directory=True)

    unsafe_plan = prepare_workspace_cleanup(
        "rm -rf outside-link/victim", workspace_root=workspace,
        command_cwd=workspace,
    )
    assert unsafe_plan is not None
    with pytest.raises(OSError):
        execute_workspace_cleanup(unsafe_plan)
    assert victim.exists()

    link_plan = prepare_workspace_cleanup(
        "rm -f outside-link", workspace_root=workspace, command_cwd=workspace,
    )
    assert link_plan is not None
    assert execute_workspace_cleanup(link_plan) == 1
    assert not link.exists()
    assert outside.exists()

    broken = workspace / "broken-link"
    broken.symlink_to(outside / "missing")
    broken_plan = prepare_workspace_cleanup(
        "rm -f broken-link", workspace_root=workspace, command_cwd=workspace,
    )
    assert broken_plan is not None
    assert execute_workspace_cleanup(broken_plan) == 1
    assert not broken.exists()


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


def test_atomic_replacement_reserves_full_temporary_file_headroom(monkeypatch, tmp_path):
    target = tmp_path / "existing.txt"
    target.write_bytes(b"x" * 1024)
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("SMARTHOW_WORKSPACE_QUOTA_BYTES", "5000")
    monkeypatch.setenv("SMARTHOW_MIN_FREE_BYTES", "512")
    monkeypatch.setattr(
        "tools.workspace_quota.shutil.disk_usage",
        lambda _path: shutil._ntuple_diskusage(10_000, 9_400, 600),
    )

    result = write_file_tool(str(target), "y" * 1024)

    assert "sem capacidade" in result
    assert target.read_bytes() == b"x" * 1024


def test_concurrent_reservations_cannot_jointly_exceed_quota(monkeypatch, tmp_path):
    (tmp_path / "existing.bin").write_bytes(b"x" * 80)
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("SMARTHOW_WORKSPACE_QUOTA_BYTES", "100")
    monkeypatch.setenv("SMARTHOW_MIN_FREE_BYTES", "0")
    monkeypatch.setattr(
        "tools.workspace_quota.shutil.disk_usage",
        lambda _path: shutil._ntuple_diskusage(1000, 80, 920),
    )
    entered = threading.Event()
    release = threading.Event()
    results: list[str | None] = []

    def first_writer():
        with workspace_write_reservation(incoming_bytes=15) as (denial, _commit):
            results.append(denial)
            entered.set()
            release.wait(timeout=2)

    thread = threading.Thread(target=first_writer)
    thread.start()
    assert entered.wait(timeout=2)
    with workspace_write_reservation(incoming_bytes=15) as (denial, _commit):
        results.append(denial)
    release.set()
    thread.join(timeout=2)

    assert results[0] is None
    assert "sem capacidade" in (results[1] or "")


def test_file_tool_uses_session_workspace_instead_of_global_cwd(monkeypatch, tmp_path):
    from tools import terminal_tool

    global_workspace = tmp_path / "global"
    session_workspace = tmp_path / "session"
    global_workspace.mkdir()
    session_workspace.mkdir()
    monkeypatch.setenv("TERMINAL_CWD", str(global_workspace))
    monkeypatch.setenv("SMARTHOW_WORKSPACE_QUOTA_BYTES", "1024")
    monkeypatch.setenv("SMARTHOW_MIN_FREE_BYTES", "100")
    terminal_tool.register_task_env_overrides("session-quota", {"cwd": str(session_workspace)})
    monkeypatch.setattr(
        "tools.workspace_quota.shutil.disk_usage",
        lambda path: (
            shutil._ntuple_diskusage(1000, 950, 50)
            if str(path) == str(global_workspace)
            else shutil._ntuple_diskusage(1000, 100, 900)
        ),
    )

    try:
        result = write_file_tool("created.txt", "ok", task_id="session-quota")
        assert "error" not in result.lower()
        assert (session_workspace / "created.txt").read_text(encoding="utf-8") == "ok"
        assert not (global_workspace / "created.txt").exists()
    finally:
        terminal_tool.clear_session_cwd("session-quota")
        terminal_tool._task_env_overrides.pop("session-quota", None)


def test_quota_keeps_assigned_root_after_session_changes_directory(monkeypatch, tmp_path):
    from tools import terminal_tool

    workspace = tmp_path / "workspace"
    nested = workspace / "empty"
    nested.mkdir(parents=True)
    (workspace / "existing.bin").write_bytes(b"x" * 80)
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path / "wrong-global"))
    monkeypatch.setenv("SMARTHOW_WORKSPACE_QUOTA_BYTES", "100")
    monkeypatch.setenv("SMARTHOW_MIN_FREE_BYTES", "0")
    monkeypatch.setattr(
        "tools.workspace_quota.shutil.disk_usage",
        lambda _path: shutil._ntuple_diskusage(1000, 80, 920),
    )
    terminal_tool.register_task_env_overrides("session-nested", {"cwd": str(workspace)})
    terminal_tool.record_session_cwd("session-nested", str(nested))

    try:
        result = write_file_tool("new.bin", "y" * 30, task_id="session-nested")
        assert "sem capacidade" in result
        assert not (nested / "new.bin").exists()
    finally:
        terminal_tool.clear_session_cwd("session-nested")
        terminal_tool._task_env_overrides.pop("session-nested", None)


def test_nested_replacement_uses_resolved_target_but_root_quota(monkeypatch, tmp_path):
    from tools import terminal_tool

    workspace = tmp_path / "workspace"
    nested = workspace / "nested"
    nested.mkdir(parents=True)
    (workspace / "sibling.bin").write_bytes(b"x" * 80)
    target = nested / "file.bin"
    target.write_bytes(b"a" * 20)
    monkeypatch.setenv("TERMINAL_CWD", str(workspace))
    monkeypatch.setenv("SMARTHOW_WORKSPACE_QUOTA_BYTES", "100")
    monkeypatch.setenv("SMARTHOW_MIN_FREE_BYTES", "0")
    monkeypatch.setattr(
        "tools.workspace_quota.shutil.disk_usage",
        lambda _path: shutil._ntuple_diskusage(1000, 100, 900),
    )
    terminal_tool.register_task_env_overrides("session-replace", {"cwd": str(workspace)})
    terminal_tool.record_session_cwd("session-replace", str(nested))

    try:
        result = write_file_tool("file.bin", "b" * 20, task_id="session-replace")
        assert "error" not in result.lower()
        assert target.read_bytes() == b"b" * 20
    finally:
        terminal_tool.clear_session_cwd("session-replace")
        terminal_tool._task_env_overrides.pop("session-replace", None)


def test_workspace_size_scan_is_cached_between_file_checks(monkeypatch, tmp_path):
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("SMARTHOW_WORKSPACE_QUOTA_BYTES", "1024")
    monkeypatch.setenv("SMARTHOW_MIN_FREE_BYTES", "0")
    monkeypatch.setattr(
        "tools.workspace_quota.shutil.disk_usage",
        lambda _path: shutil._ntuple_diskusage(2048, 0, 2048),
    )
    calls = 0

    def measured(_root):
        nonlocal calls
        calls += 1
        return 0

    monkeypatch.setattr("tools.workspace_quota._workspace_size", measured)

    assert workspace_write_denial(incoming_bytes=1) is None
    assert workspace_write_denial(incoming_bytes=1) is None
    assert calls == 1


def test_slow_scan_cache_timestamp_starts_after_scan(monkeypatch, tmp_path):
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("SMARTHOW_WORKSPACE_QUOTA_BYTES", "1024")
    monkeypatch.setenv("SMARTHOW_MIN_FREE_BYTES", "0")
    monkeypatch.setattr(
        "tools.workspace_quota.shutil.disk_usage",
        lambda _path: shutil._ntuple_diskusage(2048, 0, 2048),
    )
    clock = iter([0.0, 2.0, 2.1])
    monkeypatch.setattr("tools.workspace_quota.time.monotonic", lambda: next(clock))
    calls = 0

    def slow_scan(_root):
        nonlocal calls
        calls += 1
        return 0

    monkeypatch.setattr("tools.workspace_quota._workspace_size", slow_scan)

    assert workspace_write_denial(incoming_bytes=1) is None
    assert workspace_write_denial(incoming_bytes=1) is None
    assert calls == 1


def test_uncached_arbitrary_write_check_does_not_poison_file_cache(monkeypatch, tmp_path):
    (tmp_path / "existing.bin").write_bytes(b"x" * 80)
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("SMARTHOW_WORKSPACE_QUOTA_BYTES", "100")
    monkeypatch.setenv("SMARTHOW_MIN_FREE_BYTES", "0")
    monkeypatch.setattr(
        "tools.workspace_quota.shutil.disk_usage",
        lambda _path: shutil._ntuple_diskusage(1000, 80, 920),
    )

    assert workspace_write_denial(incoming_bytes=1) is None
    invalidate_workspace_size_cache(tmp_path)
    assert workspace_write_denial(use_cache=False) is None
    (tmp_path / "terminal-output.bin").write_bytes(b"y" * 15)

    assert "sem capacidade" in (
        workspace_write_denial(incoming_bytes=15) or ""
    )


def test_symlink_replacement_counts_link_entry_not_target(monkeypatch, tmp_path):
    target = tmp_path / "target.bin"
    link = tmp_path / "link.bin"
    target.write_bytes(b"x" * 80)
    link.symlink_to(target.name)
    current_size = target.stat().st_size + link.lstat().st_size
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("SMARTHOW_WORKSPACE_QUOTA_BYTES", "100")
    monkeypatch.setenv("SMARTHOW_MIN_FREE_BYTES", "0")
    monkeypatch.setattr(
        "tools.workspace_quota.shutil.disk_usage",
        lambda _path: shutil._ntuple_diskusage(1000, current_size, 1000 - current_size),
    )

    result = write_file_tool(str(link), "y" * 30)

    assert "sem capacidade" in result
    assert link.is_symlink()
    assert target.read_bytes() == b"x" * 80


def test_file_quota_precheck_preserves_surrogateescape_content(monkeypatch, tmp_path):
    monkeypatch.delenv("SMARTHOW_WORKSPACE_QUOTA_BYTES", raising=False)
    monkeypatch.delenv("SMARTHOW_MIN_FREE_BYTES", raising=False)
    target = tmp_path / "binary.txt"

    result = write_file_tool(str(target), "\udc80")

    assert "error" not in result.lower()
    assert target.read_bytes() == b"\x80"

    target.write_bytes(b"old")
    patch_result = patch_tool(
        mode="replace", path=str(target), old_string="old", new_string="\udc80",
    )
    assert isinstance(patch_result, str)
    assert "UnicodeEncodeError" not in patch_result


def test_v4a_move_enforces_only_cross_boundary_growth(monkeypatch, tmp_path):
    from tools.environments.local import LocalEnvironment
    from tools.file_operations import ShellFileOperations
    from tools.workspace_quota import workspace_root_scope

    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    (workspace / "existing.bin").write_bytes(b"x" * 80)
    inbound = outside / "inbound.bin"
    inbound.write_bytes(b"y" * 30)
    monkeypatch.setenv("TERMINAL_CWD", str(workspace))
    monkeypatch.setenv("SMARTHOW_WORKSPACE_QUOTA_BYTES", "100")
    monkeypatch.setenv("SMARTHOW_MIN_FREE_BYTES", "0")
    monkeypatch.setattr(
        "tools.workspace_quota.shutil.disk_usage",
        lambda _path: shutil._ntuple_diskusage(1000, 110, 890),
    )

    file_ops = ShellFileOperations(
        LocalEnvironment(cwd=str(workspace)), cwd=str(workspace),
    )
    with workspace_root_scope(workspace):
        inbound_result = file_ops.move_file(
            str(inbound), str(workspace / "moved-in.bin"),
        )
    assert "sem capacidade" in (inbound_result.error or "")
    assert inbound.exists()

    outbound = workspace / "existing.bin"
    with workspace_root_scope(workspace):
        outbound_result = file_ops.move_file(
            str(outbound), str(outside / "moved-out.bin"),
        )
    assert outbound_result.error is None
    assert (outside / "moved-out.bin").exists()


def test_v4a_move_allows_verified_empty_imports(monkeypatch, tmp_path):
    from tools.environments.local import LocalEnvironment
    from tools.file_operations import ShellFileOperations
    from tools.workspace_quota import workspace_root_scope

    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    empty_file = outside / "empty.txt"
    empty_dir = outside / "empty-dir"
    empty_file.touch()
    empty_dir.mkdir()
    monkeypatch.setenv("TERMINAL_CWD", str(workspace))
    monkeypatch.setenv("SMARTHOW_WORKSPACE_QUOTA_BYTES", "1")
    monkeypatch.setenv("SMARTHOW_MIN_FREE_BYTES", "0")
    monkeypatch.setattr(
        "tools.workspace_quota.shutil.disk_usage",
        lambda _path: shutil._ntuple_diskusage(1000, 0, 1000),
    )

    file_ops = ShellFileOperations(
        LocalEnvironment(cwd=str(workspace)), cwd=str(workspace),
    )
    with workspace_root_scope(workspace):
        file_result = file_ops.move_file(
            str(empty_file), str(workspace / "empty.txt"),
        )
        dir_result = file_ops.move_file(
            str(empty_dir), str(workspace / "empty-dir"),
        )

    assert file_result.error is None
    assert dir_result.error is None
    assert (workspace / "empty.txt").is_file()
    assert (workspace / "empty-dir").is_dir()


def test_docker_runtime_move_maps_destination_to_host_quota_root(monkeypatch, tmp_path):
    from tools.workspace_quota import workspace_root_scope

    host_root = tmp_path / "host-workspace"
    host_root.mkdir()
    (host_root / "existing.bin").write_bytes(b"x" * 80)
    monkeypatch.setenv("SMARTHOW_WORKSPACE_QUOTA_BYTES", "100")
    monkeypatch.setenv("SMARTHOW_MIN_FREE_BYTES", "0")
    monkeypatch.setattr(
        "tools.workspace_quota.shutil.disk_usage",
        lambda _path: shutil._ntuple_diskusage(1000, 80, 920),
    )

    with workspace_root_scope(host_root, runtime_root="/workspace"):
        with workspace_write_reservation(
            incoming_bytes=1, workspace_root=host_root,
        ) as (_denial, _commit):
            pass
        from tools.workspace_quota import workspace_move_reservation
        with workspace_move_reservation(
            "/tmp/large.bin", "/workspace/large.bin", incoming_bytes=30,
        ) as (denial, _commit):
            assert "sem capacidade" in (denial or "")


def test_delete_invalidates_cached_workspace_size(monkeypatch, tmp_path):
    from tools.environments.local import LocalEnvironment
    from tools.file_operations import ShellFileOperations
    from tools.workspace_quota import workspace_root_scope

    file_ops = ShellFileOperations(
        LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path),
    )
    keep = tmp_path / "keep.bin"
    remove = tmp_path / "remove.bin"
    keep.write_bytes(b"k" * 50)
    remove.write_bytes(b"r" * 50)
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    from tools.workspace_quota import _workspace_size
    initial_size = _workspace_size(tmp_path)
    monkeypatch.setenv("SMARTHOW_WORKSPACE_QUOTA_BYTES", str(initial_size))
    monkeypatch.setenv("SMARTHOW_MIN_FREE_BYTES", "0")
    monkeypatch.setattr(
        "tools.workspace_quota.shutil.disk_usage",
        lambda _path: shutil._ntuple_diskusage(
            initial_size + 10_000, initial_size, 10_000,
        ),
    )
    assert workspace_write_denial() is None
    with workspace_root_scope(tmp_path):
        assert file_ops.delete_file(str(remove)).error is None

    with workspace_write_reservation(
        incoming_bytes=40, workspace_root=tmp_path,
    ) as (denial, _commit):
        assert denial is None


def test_shrinking_replacement_updates_cached_size(monkeypatch, tmp_path):
    target = tmp_path / "large.bin"
    target.write_bytes(b"x" * 80)
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("SMARTHOW_WORKSPACE_QUOTA_BYTES", "100")
    monkeypatch.setenv("SMARTHOW_MIN_FREE_BYTES", "0")
    monkeypatch.setattr(
        "tools.workspace_quota.shutil.disk_usage",
        lambda _path: shutil._ntuple_diskusage(1000, 80, 920),
    )
    assert workspace_write_denial() is None

    shrink = write_file_tool(str(target), "s" * 20)
    followup = write_file_tool(str(tmp_path / "followup.bin"), "f" * 70)

    assert "error" not in shrink.lower()
    assert "error" not in followup.lower()


def test_execute_code_uses_docker_host_mount_for_capacity(monkeypatch, tmp_path):
    from tools import code_execution_tool

    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE", "true")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setattr(code_execution_tool, "SANDBOX_AVAILABLE", True)
    seen = {}

    def capture(*, workspace_root=None, **_kwargs):
        seen["root"] = workspace_root
        return "blocked for probe"

    monkeypatch.setattr("tools.workspace_quota.workspace_write_denial", capture)

    result = code_execution_tool.execute_code("print('never runs')")
    assert "blocked for probe" in result
    assert seen["root"] == str(tmp_path)


def test_workspace_cache_and_reservations_are_bounded(monkeypatch, tmp_path):
    import tools.workspace_quota as quota_module

    monkeypatch.setenv("SMARTHOW_WORKSPACE_QUOTA_BYTES", "100")
    monkeypatch.setenv("SMARTHOW_MIN_FREE_BYTES", "0")
    monkeypatch.setattr(quota_module, "_workspace_size", lambda _root: 0)
    monkeypatch.setattr(
        quota_module.shutil,
        "disk_usage",
        lambda _path: shutil._ntuple_diskusage(1000, 0, 1000),
    )
    clock = 0.0
    monkeypatch.setattr(quota_module.time, "monotonic", lambda: clock)

    for index in range(quota_module._SIZE_CACHE_MAX_ROOTS + 10):
        root = tmp_path / f"root-{index}"
        root.mkdir()
        assert workspace_write_denial(workspace_root=root) is None

    assert len(quota_module._SIZE_CACHE) <= quota_module._SIZE_CACHE_MAX_ROOTS
    root = tmp_path / "reservation-root"
    root.mkdir()
    with workspace_write_reservation(
        incoming_bytes=1, workspace_root=root,
    ) as (denial, _commit):
        assert denial is None
    key = str(root.resolve())
    assert key not in quota_module._RESERVED_GROWTH
    assert key not in quota_module._RESERVED_PEAK
