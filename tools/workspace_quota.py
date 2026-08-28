"""SmartHow workspace write guard for capacity-constrained runtimes."""

from __future__ import annotations

import os
import shlex
import shutil
import stat
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Callable, Iterator


_SHELL_CONTROL_TOKENS = (
    ">", "<", "|", ";", "&", "\n", "\r", "`", "$", "{", "}",
)
_SIZE_CACHE_TTL_SECONDS = 1.0
_SIZE_CACHE_MAX_ROOTS = 128
_CAPACITY_LOCK = threading.RLock()
_SIZE_CACHE: dict[str, tuple[float, int]] = {}
_RESERVED_GROWTH: dict[str, int] = {}
_RESERVED_PEAK: dict[str, int] = {}
_UNSAFE_CACHE_ROOTS: dict[str, float] = {}
_ACTIVE_WORKSPACE_ROOT: ContextVar[Path | None] = ContextVar(
    "workspace_quota_root", default=None,
)
_ACTIVE_RUNTIME_ROOT: ContextVar[Path | None] = ContextVar(
    "workspace_quota_runtime_root", default=None,
)


def _configured_limit(name: str) -> int | None:
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if value >= 0 else None


def _workspace_root(explicit: str | Path | None = None) -> Path | None:
    if explicit:
        return Path(explicit).expanduser()
    active = _ACTIVE_WORKSPACE_ROOT.get()
    if active is not None:
        return active
    raw = os.getenv("TERMINAL_CWD", "").strip()
    return Path(raw).expanduser() if raw else None


@contextmanager
def workspace_root_scope(
    root: str | Path | None, *, runtime_root: str | Path | None = None,
) -> Iterator[None]:
    """Use the session's authoritative workspace for nested file operations."""
    token = _ACTIVE_WORKSPACE_ROOT.set(_workspace_root(root))
    runtime_token = _ACTIVE_RUNTIME_ROOT.set(
        Path(runtime_root).expanduser() if runtime_root else None,
    )
    try:
        yield
    finally:
        _ACTIVE_RUNTIME_ROOT.reset(runtime_token)
        _ACTIVE_WORKSPACE_ROOT.reset(token)


def _workspace_size(root: Path) -> int:
    total = 0
    for current, _directories, files in os.walk(root, followlinks=False):
        for filename in files:
            try:
                total += (Path(current) / filename).lstat().st_size
            except OSError:
                continue
    return total


def _cached_workspace_size(root: Path, *, use_cache: bool = True) -> int:
    key = str(root.resolve(strict=False))
    now = time.monotonic()
    if key in _UNSAFE_CACHE_ROOTS:
        use_cache = False
    cached = _SIZE_CACHE.get(key)
    if use_cache and cached and now - cached[0] <= _SIZE_CACHE_TTL_SECONDS:
        return cached[1]
    size = _workspace_size(root)
    if use_cache:
        expired = [
            cached_key for cached_key, (sampled_at, _size) in _SIZE_CACHE.items()
            if now - sampled_at > _SIZE_CACHE_TTL_SECONDS
        ]
        for cached_key in expired:
            _SIZE_CACHE.pop(cached_key, None)
        if len(_SIZE_CACHE) >= _SIZE_CACHE_MAX_ROOTS and key not in _SIZE_CACHE:
            oldest = min(_SIZE_CACHE, key=lambda cached_key: _SIZE_CACHE[cached_key][0])
            _SIZE_CACHE.pop(oldest, None)
        _SIZE_CACHE[key] = (time.monotonic(), size)
    return size


def _capacity_state(
    *, incoming_bytes: int, target_path: str | None,
    workspace_root: str | Path | None, peak_bytes: int | None,
    use_cache: bool = True,
) -> tuple[str | None, str | None, int, int, int]:
    quota = _configured_limit("SMARTHOW_WORKSPACE_QUOTA_BYTES")
    reserve = _configured_limit("SMARTHOW_MIN_FREE_BYTES")
    root = _workspace_root(workspace_root)
    if quota is None or reserve is None or root is None:
        return None, None, 0, 0, 0
    key = str(root.resolve(strict=False))
    try:
        usage = shutil.disk_usage(root)
        workspace_bytes = _cached_workspace_size(root, use_cache=use_cache)
    except OSError:
        return (
            "Workspace capacity could not be verified, so new writes are blocked. "
            "Reading and exporting existing files is still available.",
            None, 0, 0, 0,
        )
    replaced_bytes = 0
    if target_path:
        try:
            candidate = Path(target_path).expanduser()
            if not candidate.is_absolute():
                candidate = root / candidate
            stat_result = candidate.lstat()
            replaced_bytes = stat_result.st_size if not candidate.is_dir() else 0
        except OSError:
            replaced_bytes = 0
    size_delta = max(0, incoming_bytes) - replaced_bytes
    growth = max(0, size_delta)
    peak = max(growth, max(0, peak_bytes if peak_bytes is not None else growth))
    reserved_growth = _RESERVED_GROWTH.get(key, 0)
    reserved_peak = _RESERVED_PEAK.get(key, 0)
    effective_quota = max(0, min(quota, usage.total - reserve))
    if (
        workspace_bytes + reserved_growth + growth <= effective_quota
        and usage.free - reserved_peak - peak >= reserve
    ):
        return None, key, growth, peak, size_delta
    return (
        "Workspace sem capacidade para novas gravações. Exclua arquivos ou solicite "
        "aumento do sandbox; leitura e exportação continuam disponíveis.",
        None, 0, 0, 0,
    )


def workspace_write_denial(
    *, incoming_bytes: int = 0, target_path: str | None = None,
    workspace_root: str | Path | None = None, peak_bytes: int | None = None,
    use_cache: bool = True,
) -> str | None:
    """Return an actionable denial when a new write would exhaust capacity."""
    with _CAPACITY_LOCK:
        denial, _key, _growth, _peak, _size_delta = _capacity_state(
            incoming_bytes=incoming_bytes,
            target_path=target_path,
            workspace_root=workspace_root,
            peak_bytes=peak_bytes,
            use_cache=use_cache,
        )
        return denial


def invalidate_workspace_size_cache(workspace_root: str | Path | None) -> None:
    """Forget a measurement before arbitrary code may mutate the workspace."""
    root = _workspace_root(workspace_root)
    if root is None:
        return
    key = str(root.resolve(strict=False))
    with _CAPACITY_LOCK:
        _SIZE_CACHE.pop(key, None)


def mark_workspace_cache_unsafe(workspace_root: str | Path | None) -> None:
    """Disable caching after opaque/background code can keep mutating a root."""
    root = _workspace_root(workspace_root)
    if root is None:
        return
    key = str(root.resolve(strict=False))
    with _CAPACITY_LOCK:
        _SIZE_CACHE.pop(key, None)
        if len(_UNSAFE_CACHE_ROOTS) >= _SIZE_CACHE_MAX_ROOTS and key not in _UNSAFE_CACHE_ROOTS:
            oldest = min(_UNSAFE_CACHE_ROOTS, key=_UNSAFE_CACHE_ROOTS.get)
            _UNSAFE_CACHE_ROOTS.pop(oldest, None)
        _UNSAFE_CACHE_ROOTS[key] = time.monotonic()


@contextmanager
def workspace_write_reservation(
    *, incoming_bytes: int, target_path: str | None = None,
    workspace_root: str | Path | None = None, peak_bytes: int | None = None,
) -> Iterator[tuple[str | None, Callable[[], None]]]:
    """Atomically reserve quota/headroom until a central write finishes."""
    key: str | None = None
    growth = peak = size_delta = 0
    committed = False

    def commit() -> None:
        nonlocal committed
        committed = True

    with _CAPACITY_LOCK:
        denial, key, growth, peak, size_delta = _capacity_state(
            incoming_bytes=incoming_bytes,
            target_path=target_path,
            workspace_root=workspace_root,
            peak_bytes=peak_bytes,
        )
        if key is not None:
            _RESERVED_GROWTH[key] = _RESERVED_GROWTH.get(key, 0) + growth
            _RESERVED_PEAK[key] = _RESERVED_PEAK.get(key, 0) + peak
    try:
        yield denial, commit
    finally:
        if key is not None:
            with _CAPACITY_LOCK:
                remaining_growth = max(0, _RESERVED_GROWTH.get(key, 0) - growth)
                remaining_peak = max(0, _RESERVED_PEAK.get(key, 0) - peak)
                if remaining_growth:
                    _RESERVED_GROWTH[key] = remaining_growth
                else:
                    _RESERVED_GROWTH.pop(key, None)
                if remaining_peak:
                    _RESERVED_PEAK[key] = remaining_peak
                else:
                    _RESERVED_PEAK.pop(key, None)
                cached = _SIZE_CACHE.get(key)
                if committed and cached:
                    _SIZE_CACHE[key] = (
                        time.monotonic(), max(0, cached[1] + size_delta),
                    )
                else:
                    _SIZE_CACHE.pop(key, None)


def _path_size(path: Path) -> int | None:
    try:
        if path.is_dir() and not path.is_symlink():
            return _workspace_size(path)
        return path.lstat().st_size
    except OSError:
        return None


@contextmanager
def workspace_move_reservation(
    source_path: str, target_path: str, *, incoming_bytes: int | None = None,
) -> Iterator[tuple[str | None, Callable[[], None]]]:
    """Reserve only moves that import bytes across the workspace boundary."""
    root = _workspace_root()
    if root is None:
        yield None, lambda: None
        return
    root_abs = Path(os.path.abspath(root))
    runtime_root = _ACTIVE_RUNTIME_ROOT.get()
    source = Path(source_path).expanduser()
    target = Path(target_path).expanduser()

    def host_path(path: Path) -> Path:
        if runtime_root is not None:
            runtime_abs = Path(os.path.abspath(
                path if path.is_absolute() else runtime_root / path,
            ))
            runtime_base = Path(os.path.abspath(runtime_root))
            try:
                relative = runtime_abs.relative_to(runtime_base)
            except ValueError:
                return runtime_abs
            return root_abs / relative
        return Path(os.path.abspath(
            path if path.is_absolute() else root_abs / path,
        ))

    source_abs = host_path(source)
    target_abs = host_path(target)
    source_inside = source_abs == root_abs or root_abs in source_abs.parents
    target_inside = target_abs == root_abs or root_abs in target_abs.parents
    if source_inside and not target_inside:
        yield None, lambda: invalidate_workspace_size_cache(root_abs)
        return
    if source_inside or not target_inside:
        yield None, lambda: None
        return
    measured_bytes = incoming_bytes
    if measured_bytes is None:
        measured_bytes = _path_size(source_abs)
    if measured_bytes is None:
        yield (
            "Workspace capacity could not be verified, so this imported move is blocked.",
            lambda: None,
        )
        return
    with workspace_write_reservation(
        incoming_bytes=measured_bytes,
        peak_bytes=measured_bytes,
        target_path=str(target_abs),
        workspace_root=root_abs,
    ) as reservation:
        yield reservation


def is_read_only_command(command: str) -> bool:
    """Return true only for an empty shell command.

    Shell commands cannot be classified as read-only from argv alone: PATH can
    be shadowed and several common readers support executable hooks. At disk
    pressure, callers should use the structured read tools instead.
    """
    if any(token in command for token in _SHELL_CONTROL_TOKENS):
        return False
    try:
        parts = shlex.split(command)
    except ValueError:
        return False
    return not parts


def prepare_workspace_cleanup(
    command: str, *, workspace_root: str | Path | None = None,
    command_cwd: str | Path | None = None,
    runtime_workspace_root: str | Path | None = None,
) -> tuple[Path, list[tuple[str, ...]], bool, bool] | None:
    """Parse a literal rm request into beneath-root path components."""
    if any(token in command for token in _SHELL_CONTROL_TOKENS):
        return None
    root = _workspace_root(workspace_root)
    if root is None:
        return None
    try:
        parts = shlex.split(command)
    except ValueError:
        return None
    if not parts or parts[0] not in {"rm", "/bin/rm", "/usr/bin/rm"}:
        return None

    recursive = False
    force = False
    targets: list[str] = []
    options = True
    for part in parts[1:]:
        if options and part == "--":
            options = False
            continue
        if options and part.startswith("-"):
            if part in {"--recursive", "--force"}:
                recursive = recursive or part == "--recursive"
                force = force or part == "--force"
                continue
            flags = part[1:]
            if not flags or any(flag not in "rRf" for flag in flags):
                return None
            recursive = recursive or "r" in flags or "R" in flags
            force = force or "f" in flags
            continue
        targets.append(part)
    if not targets:
        return None

    root_abs = Path(os.path.abspath(root))
    runtime_abs = (
        Path(os.path.abspath(runtime_workspace_root))
        if runtime_workspace_root else None
    )
    cwd_abs = Path(os.path.abspath(command_cwd or root_abs))
    relative_targets: list[tuple[str, ...]] = []
    for raw_target in targets:
        target = Path(raw_target).expanduser()
        if target.is_absolute() and runtime_abs is not None:
            try:
                relative = target.relative_to(runtime_abs)
            except ValueError:
                pass
            else:
                target = root_abs / relative
        elif not target.is_absolute():
            base = cwd_abs
            if runtime_abs is not None:
                try:
                    relative_cwd = cwd_abs.relative_to(runtime_abs)
                except ValueError:
                    pass
                else:
                    base = root_abs / relative_cwd
            target = base / target
        target_abs = Path(os.path.abspath(target))
        try:
            relative = target_abs.relative_to(root_abs)
        except ValueError:
            return None
        if not relative.parts:
            return None
        relative_targets.append(tuple(relative.parts))
    return root_abs, relative_targets, recursive, force


def execute_workspace_cleanup(
    plan: tuple[Path, list[tuple[str, ...]], bool, bool],
) -> int:
    """Delete literal entries beneath a pinned root without following symlinks."""
    root, targets, recursive, force = plan
    directory_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    nofollow = getattr(os, "O_NOFOLLOW", 0)

    def remove_entry(parent_fd: int, name: str) -> int:
        try:
            entry_stat = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        except FileNotFoundError:
            if force:
                return 0
            raise
        if not stat.S_ISDIR(entry_stat.st_mode):
            os.unlink(name, dir_fd=parent_fd)
            return 1
        if not recursive:
            raise IsADirectoryError(name)
        child_fd = os.open(name, directory_flags | nofollow, dir_fd=parent_fd)
        removed = 0
        try:
            for child in os.listdir(child_fd):
                removed += remove_entry(child_fd, child)
        finally:
            os.close(child_fd)
        os.rmdir(name, dir_fd=parent_fd)
        return removed + 1

    root_fd = os.open(root, directory_flags)
    removed = 0
    try:
        for components in targets:
            parent_fd = root_fd
            opened: list[int] = []
            try:
                for component in components[:-1]:
                    parent_fd = os.open(
                        component, directory_flags | nofollow, dir_fd=parent_fd,
                    )
                    opened.append(parent_fd)
                removed += remove_entry(parent_fd, components[-1])
            finally:
                for descriptor in reversed(opened):
                    os.close(descriptor)
    finally:
        os.close(root_fd)
    invalidate_workspace_size_cache(root)
    return removed
