"""Dependency-free audit.jsonl record reader and field-parsing primitives (stdlib only)."""
from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def parse_non_negative_float(raw: Any) -> float | None:
    """Parse a finite non-negative float, rejecting booleans and invalid values."""
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(val) or val < 0.0:
        return None
    return val


def parse_non_negative_int(raw: Any, default: int = 0) -> int:
    """Parse a finite non-negative integer, rejecting booleans, fractional floats, and invalid values."""
    if raw is None or isinstance(raw, bool):
        return default
    if isinstance(raw, float):
        if not math.isfinite(raw) or not raw.is_integer():
            return default
        val = int(raw)
        return val if val >= 0 else default
    if isinstance(raw, int):
        return raw if raw >= 0 else default
    try:
        val = int(raw)
    except (TypeError, ValueError, OverflowError):
        return default
    return val if val >= 0 else default


def _as_dict(raw: Any) -> dict[str, Any]:
    return raw if isinstance(raw, dict) else {}


def parse_iso_ts(raw: str | None) -> datetime | None:
    """Parse an ISO-8601 timestamp string into a UTC-aware ``datetime``."""
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def infer_domain(rec: dict[str, Any], *, metrics: dict[str, Any] | None = None) -> str:
    """Infer incident domain from an audit record and its metrics without misclassifying errors/intents as wifi."""
    dom = rec.get("domain")
    if dom:
        return str(dom)

    m = _as_dict(rec.get("metrics") if metrics is None else metrics)
    if "unit" in m or "active_state" in m:
        return "systemd"
    if "mount" in m or "space_pct" in m or "inode_pct" in m:
        return "disk"
    if any(k in m for k in ("interface", "rx_mbps", "tx_mbps", "signal")) or rec.get("interface"):
        return "wifi"

    stage = str(rec.get("stage") or "").strip().lower()
    if ":" in stage:
        stage_dom = stage.split(":", 1)[1].strip()
        if stage_dom in ("systemd", "disk", "wifi"):
            return stage_dom

    params = _as_dict(rec.get("params"))
    if "service" in params:
        return "systemd"
    if "mount" in params:
        return "disk"
    if "iface" in params or "interface" in params:
        return "wifi"

    return "unknown"


def infer_target(
    rec: dict[str, Any],
    domain: str,
    *,
    metrics: dict[str, Any] | None = None,
    include_interface: bool = True,
    systemd_default: str = "unknown",
) -> str:
    """Infer target identifier from an audit record and domain metrics."""
    target = (rec.get("target") or rec.get("interface")) if include_interface else rec.get("target")
    if target:
        return str(target)
    m = _as_dict(rec.get("metrics") if metrics is None else metrics)
    if domain == "systemd":
        return str(m.get("unit", systemd_default))
    if domain == "disk":
        return str(m.get("mount", "/"))
    return str(m.get("interface", "unknown"))


def list_audit_files(
    path: str | Path,
    *,
    include_rotated: bool = True,
) -> list[Path]:
    """Return existing audit JSONL files in chronological order (oldest rotated ``.<N>..1`` -> active)."""
    audit_path = Path(path).expanduser()
    rotated: list[tuple[int, Path]] = []
    if include_rotated:
        parent = audit_path.parent
        prefix = f"{audit_path.name}."
        try:
            if parent.is_dir():
                for entry in parent.iterdir():
                    name = entry.name
                    if not name.startswith(prefix):
                        continue
                    suffix = name[len(prefix) :]
                    if suffix.isascii() and suffix.isdigit():
                        idx = int(suffix)
                        if idx >= 1 and entry.is_file():
                            rotated.append((idx, entry))
        except OSError:
            pass
    # Descending backup index: .5 -> .4 -> ... -> .1 (oldest first)
    rotated.sort(key=lambda item: item[0], reverse=True)
    files = [entry for _, entry in rotated]
    if audit_path.is_file():
        files.append(audit_path)
    return files


def iter_audit_records(
    path: str | Path,
    *,
    on_malformed: Callable[[int, str], None] | None = None,
    on_malformed_file: Callable[[Path, int, str], None] | None = None,
    include_rotated: bool = True,
) -> Iterator[tuple[int, dict[str, Any]]]:
    """Stream ``(line_no, record)`` line-by-line across rotated backups and active ``audit.jsonl``.

    ``line_no`` is 1-based physical line numbering within each file. Both ``JSONDecodeError``
    and valid non-dict JSON values trigger ``on_malformed(line_no, raw_line)`` and/or
    ``on_malformed_file(file_path, line_no, raw_line)``. Undecodable byte sequences are replaced
    so damaged lines degrade to malformed entries rather than crashing callers, and concurrent
    log rotation between existence check and open skips vanished files cleanly.
    """
    for fpath in list_audit_files(path, include_rotated=include_rotated):
        try:
            fh = fpath.open("r", encoding="utf-8", errors="replace")
        except FileNotFoundError:
            continue
        with fh:
            for line_no, raw_line in enumerate(fh, start=1):
                raw_no_nl = raw_line.rstrip("\r\n")
                line = raw_no_nl.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    if on_malformed_file is not None:
                        on_malformed_file(fpath, line_no, raw_no_nl)
                    if on_malformed is not None:
                        on_malformed(line_no, raw_no_nl)
                    continue
                if not isinstance(rec, dict):
                    if on_malformed_file is not None:
                        on_malformed_file(fpath, line_no, raw_no_nl)
                    if on_malformed is not None:
                        on_malformed(line_no, raw_no_nl)
                    continue
                yield line_no, rec


def read_audit_records(
    path: str | Path,
    *,
    on_malformed: Callable[[int, str], None] | None = None,
    on_malformed_file: Callable[[Path, int, str], None] | None = None,
    include_rotated: bool = True,
) -> tuple[list[dict[str, Any]], int]:
    """Read all valid dict JSONL records from ``path`` (and rotated backups), returning ``(records, malformed_count)``."""
    records: list[dict[str, Any]] = []
    malformed = 0

    def _handle_malformed(fpath: Path, line_no: int, raw_line: str) -> None:
        nonlocal malformed
        malformed += 1
        if on_malformed_file is not None:
            on_malformed_file(fpath, line_no, raw_line)
        if on_malformed is not None:
            on_malformed(line_no, raw_line)

    for _line_no, rec in iter_audit_records(
        path,
        on_malformed_file=_handle_malformed,
        include_rotated=include_rotated,
    ):
        records.append(rec)
    return records, malformed
