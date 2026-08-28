"""SmartHow workspace write guard for capacity-constrained runtimes."""

from __future__ import annotations

import os
import shlex
import shutil
from pathlib import Path


_READ_ONLY_COMMANDS = {
    "cat", "cut", "df", "du", "file", "find", "grep", "head", "ls",
    "pwd", "readlink", "realpath", "rg", "sort", "stat", "tail", "uniq", "wc",
}
_READ_ONLY_GIT = {"branch", "diff", "log", "show", "status"}
_SHELL_CONTROL_TOKENS = (">", "<", "|", ";", "&", "\n", "\r", "`", "$(")


def _configured_limit(name: str) -> int | None:
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if value >= 0 else None


def _workspace_root() -> Path | None:
    raw = os.getenv("TERMINAL_CWD", "").strip()
    return Path(raw).expanduser() if raw else None


def _workspace_size(root: Path) -> int:
    total = 0
    for current, _directories, files in os.walk(root, followlinks=False):
        for filename in files:
            try:
                total += (Path(current) / filename).lstat().st_size
            except OSError:
                continue
    return total


def workspace_write_denial(
    *, incoming_bytes: int = 0, target_path: str | None = None,
) -> str | None:
    """Return an actionable denial when a new write would exhaust capacity."""
    quota = _configured_limit("SMARTHOW_WORKSPACE_QUOTA_BYTES")
    reserve = _configured_limit("SMARTHOW_MIN_FREE_BYTES")
    root = _workspace_root()
    if quota is None or reserve is None or root is None:
        return None
    try:
        usage = shutil.disk_usage(root)
        workspace_bytes = _workspace_size(root)
    except OSError:
        return (
            "Workspace capacity could not be verified, so new writes are blocked. "
            "Reading and exporting existing files is still available."
        )
    replaced_bytes = 0
    if target_path:
        try:
            candidate = Path(target_path).expanduser()
            if not candidate.is_absolute():
                candidate = root / candidate
            replaced_bytes = candidate.stat().st_size if candidate.is_file() else 0
        except OSError:
            replaced_bytes = 0
    growth = max(0, incoming_bytes - replaced_bytes)
    effective_quota = max(0, min(quota, usage.total - reserve))
    if workspace_bytes + growth <= effective_quota and usage.free - growth >= reserve:
        return None
    return (
        "Workspace sem capacidade para novas gravações. Exclua arquivos ou solicite "
        "aumento do sandbox; leitura e exportação continuam disponíveis."
    )


def is_read_only_command(command: str) -> bool:
    """Conservative allowlist used only while the disk write guard is active."""
    if any(token in command for token in _SHELL_CONTROL_TOKENS):
        return False
    try:
        parts = shlex.split(command)
    except ValueError:
        return False
    if not parts:
        return True
    executable = Path(parts[0]).name
    if executable == "find" and any(
        part in {"-delete", "-exec", "-execdir", "-fprint", "-fprintf", "-fls"}
        for part in parts[1:]
    ):
        return False
    if executable == "sort" and any(
        part == "-o" or part.startswith("--output") for part in parts[1:]
    ):
        return False
    if executable in _READ_ONLY_COMMANDS:
        return True
    return (
        executable == "git"
        and len(parts) > 1
        and parts[1] in _READ_ONLY_GIT
        and not any(part.startswith("--output") for part in parts[2:])
    )


def is_workspace_cleanup_command(command: str) -> bool:
    """Allow explicit ``rm`` targets contained by the assigned workspace."""
    if any(token in command for token in _SHELL_CONTROL_TOKENS):
        return False
    root = _workspace_root()
    if root is None:
        return False
    try:
        parts = shlex.split(command)
        if not parts or Path(parts[0]).name != "rm":
            return False
        targets = [part for part in parts[1:] if part != "--" and not part.startswith("-")]
        resolved_root = root.resolve()
        if not targets or any(any(char in target for char in "*?[") for target in targets):
            return False
        for target in targets:
            candidate = Path(target).expanduser()
            if not candidate.is_absolute():
                candidate = root / candidate
            candidate = candidate.resolve(strict=False)
            if candidate == resolved_root or resolved_root not in candidate.parents:
                return False
        return True
    except (OSError, ValueError):
        return False
