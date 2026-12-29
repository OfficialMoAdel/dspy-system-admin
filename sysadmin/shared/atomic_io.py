"""Dependency-free atomic file I/O and safe filename primitives (stdlib only)."""
from __future__ import annotations

import contextlib
import os
import re
import secrets
import tempfile
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_.-]+")
_DEFAULT_FCNTL = object()


def safe_filename(raw_id: str, suffix: str = ".json") -> str:
    """Sanitize an arbitrary identifier into a traversal-safe filename."""
    cleaned = _SAFE_ID_RE.sub("_", str(raw_id or "unknown")).strip("._")
    return f"{cleaned or 'unknown'}{suffix}"


def is_posix() -> bool:
    """Return True on non-Windows platforms supporting POSIX permissions and fd semantics."""
    return os.name != "nt"


def sanitize_utf8_with_bytes(text: str) -> tuple[str, bytes]:
    """Replace lone UTF-16 surrogates with '?' and return ``(sanitized_str, utf8_bytes)``.

    ``json.dumps(..., ensure_ascii=False)`` can emit lone surrogates (for example from
    corrupted kernel/subprocess output) that raise ``UnicodeEncodeError`` during strict
    UTF-8 writes. Returning the encoded bytes lets callers reuse ``len(utf8_bytes)``
    without encoding twice.
    """
    data = text.encode("utf-8", errors="replace")
    return data.decode("utf-8"), data


def sanitize_utf8(text: str) -> str:
    """Replace lone UTF-16 surrogates with '?' so strict UTF-8 writes cannot fail."""
    return sanitize_utf8_with_bytes(text)[0]


@contextlib.contextmanager
def exclusive_file_lock(
    path: str | Path,
    *,
    thread_lock: threading.Lock,
    create_parent: bool = True,
    on_lock_unavailable: Callable[[OSError], None] | None = None,
    fcntl_module: Any = _DEFAULT_FCNTL,
) -> Iterator[None]:
    """Acquire ``thread_lock`` and, when ``fcntl`` is available, a sidecar POSIX ``flock``.

    On Windows (where ``fcntl`` is unavailable) or filesystems that reject locking,
    degrades cleanly to ``thread_lock`` only and invokes ``on_lock_unavailable`` on ``OSError``.
    """
    # Avoid re-wrapping an existing Path via Path(path): on Windows tests that
    # patch os.name="posix", Path(...) attempts to instantiate PosixPath and raises.
    target = path.expanduser() if isinstance(path, Path) else Path(path).expanduser()
    lock_path = target.parent / f".{target.name}.lock"
    active_fcntl = fcntl if fcntl_module is _DEFAULT_FCNTL else fcntl_module
    with thread_lock:
        if active_fcntl is None or (not create_parent and not target.parent.is_dir()):
            yield
            return
        lock_fd: int | None = None
        try:
            if create_parent:
                target.parent.mkdir(parents=True, exist_ok=True)
            lock_fd = os.open(
                str(lock_path),
                os.O_CREAT | os.O_RDWR,
                0o600,
            )
            active_fcntl.flock(lock_fd, active_fcntl.LOCK_EX)
        except OSError as e:
            if lock_fd is not None:
                with contextlib.suppress(OSError):
                    os.close(lock_fd)
                lock_fd = None
            if on_lock_unavailable is not None:
                on_lock_unavailable(e)
        try:
            yield
        finally:
            if lock_fd is not None:
                with contextlib.suppress(OSError):
                    active_fcntl.flock(lock_fd, active_fcntl.LOCK_UN)
                with contextlib.suppress(OSError):
                    os.close(lock_fd)


def write_text_atomic(
    path: str | Path,
    content: str,
    *,
    mode: int = 0o600,
    fsync: bool = True,
    newline: str | None = None,
    restrictive_create: bool = True,
) -> None:
    """Atomically write UTF-8 text via exclusive temp file + optional fsync + ``os.replace``.

    On POSIX with ``restrictive_create=True``, creates an unpredictable exclusive
    temporary file via ``tempfile.mkstemp`` (``O_CREAT | O_EXCL``, initial ``0o600``)
    and enforces ``mode`` via ``os.fchmod`` on the open descriptor before writing,
    eliminating symlink-following and world-readable permission windows.
    With ``restrictive_create=False`` (or on Windows), opens an unpredictable
    exclusive temp file via ``Path.open("x")`` (``O_CREAT | O_EXCL``) followed by
    ``os.chmod`` on POSIX before atomic rename.

    Cleans up any open file descriptor and partial temporary file on any failure
    (including non-``OSError`` exceptions such as ``UnicodeEncodeError`` or
    ``ValueError``) before re-raising.
    """
    out_path = Path(path).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    posix = is_posix()
    fd: int | None = None
    fd_owned = False
    tmp_path: Path | None = None

    try:
        if restrictive_create and posix:
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{out_path.name}.",
                suffix=".tmp",
                dir=str(out_path.parent),
            )
            tmp_path = Path(tmp_name)
            fd_owned = True
            fchmod_ok = False
            if hasattr(os, "fchmod"):
                with contextlib.suppress(OSError):
                    os.fchmod(fd, mode)
                    fchmod_ok = True
            f = os.fdopen(fd, "w", encoding="utf-8", newline=newline)
            fd_owned = False
            with f:
                f.write(content)
                f.flush()
                if fsync:
                    os.fsync(f.fileno())
            if not fchmod_ok:
                with contextlib.suppress(OSError):
                    os.chmod(tmp_path, mode)
        else:
            tmp_path = out_path.parent / f".{out_path.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
            try:
                f_ctx = tmp_path.open("x", encoding="utf-8", newline=newline)
            except FileExistsError:
                tmp_path = None
                raise
            with f_ctx as f:
                f.write(content)
                f.flush()
                if fsync:
                    os.fsync(f.fileno())
            if posix:
                with contextlib.suppress(OSError):
                    os.chmod(tmp_path, mode)

        os.replace(tmp_path, out_path)
    except BaseException:
        if fd_owned and fd is not None:
            with contextlib.suppress(OSError):
                os.close(fd)
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
        raise
