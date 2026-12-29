"""Dependency-free atomic file I/O and safe filename primitives (stdlib only)."""
from __future__ import annotations

import contextlib
import os
import re
import secrets
import tempfile
from pathlib import Path

_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def safe_filename(raw_id: str, suffix: str = ".json") -> str:
    """Sanitize an arbitrary identifier into a traversal-safe filename."""
    cleaned = _SAFE_ID_RE.sub("_", str(raw_id or "unknown")).strip("._")
    return f"{cleaned or 'unknown'}{suffix}"


def _is_posix() -> bool:
    return os.name != "nt"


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
    is_posix = _is_posix()
    fd: int | None = None
    fd_owned = False
    tmp_path: Path | None = None

    try:
        if restrictive_create and is_posix:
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
            if is_posix:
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
