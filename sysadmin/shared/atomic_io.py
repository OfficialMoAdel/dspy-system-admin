"""Dependency-free atomic file I/O and safe filename primitives (stdlib only)."""
from __future__ import annotations

import contextlib
import os
import re
import threading
from pathlib import Path

_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def safe_filename(raw_id: str, suffix: str = ".json") -> str:
    """Sanitize an arbitrary identifier into a traversal-safe filename."""
    cleaned = _SAFE_ID_RE.sub("_", str(raw_id or "unknown")).strip("._")
    return f"{cleaned or 'unknown'}{suffix}"


def write_text_atomic(
    path: str | Path,
    content: str,
    *,
    mode: int = 0o600,
    fsync: bool = True,
    newline: str | None = None,
    restrictive_create: bool = True,
) -> None:
    """Atomically write UTF-8 text via temp file + optional fsync + ``os.replace``.

    On POSIX, ``restrictive_create=True`` opens the temporary file directly with
    ``os.open(..., mode)`` to avoid any world-readable window (used for ``0o600``
    state and forensic files). ``restrictive_create=False`` uses ``Path.open()``
    followed by ``os.chmod`` (used for ``0o644`` textfile metrics).

    Raises ``OSError`` after cleaning up any partial temp file on failure.
    """
    out_path = Path(path).expanduser()
    tmp_path = out_path.parent / f".{out_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"

    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if restrictive_create and os.name != "nt":
            fd = os.open(
                str(tmp_path),
                os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
                mode,
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8", newline=newline) as f:
                    f.write(content)
                    f.flush()
                    if fsync:
                        os.fsync(f.fileno())
            finally:
                with contextlib.suppress(OSError):
                    os.chmod(tmp_path, mode)
        else:
            with tmp_path.open("w", encoding="utf-8", newline=newline) as f:
                f.write(content)
                f.flush()
                if fsync:
                    os.fsync(f.fileno())
            if os.name != "nt":
                with contextlib.suppress(OSError):
                    os.chmod(tmp_path, mode)

        os.replace(tmp_path, out_path)
        if os.name != "nt":
            with contextlib.suppress(OSError):
                os.chmod(out_path, mode)
    except OSError:
        with contextlib.suppress(OSError):
            if tmp_path.exists():
                tmp_path.unlink()
        raise
