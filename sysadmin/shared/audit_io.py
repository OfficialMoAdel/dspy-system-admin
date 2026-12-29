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
    """Infer incident domain from an audit record and its metrics."""
    dom = rec.get("domain")
    if dom:
        return str(dom)
    m = _as_dict(rec.get("metrics") if metrics is None else metrics)
    if "unit" in m or "active_state" in m:
        return "systemd"
    if "mount" in m or "space_pct" in m:
        return "disk"
    return "wifi"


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


def iter_audit_records(
    path: str | Path,
    *,
    on_malformed: Callable[[int, str], None] | None = None,
) -> Iterator[tuple[int, dict[str, Any]]]:
    """Stream ``(line_no, record)`` line-by-line for every valid JSON object line in ``audit.jsonl``.

    ``line_no`` is 1-based physical file line numbering. Both ``JSONDecodeError``
    and valid non-dict JSON values trigger ``on_malformed(line_no, raw_line)``.
    Undecodable byte sequences are replaced so damaged lines degrade to malformed
    entries rather than crashing callers, and concurrent log rotation between
    existence check and open terminates iteration cleanly.
    """
    audit_path = Path(path).expanduser()
    if not audit_path.is_file():
        return
    try:
        fh = audit_path.open("r", encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return
    with fh:
        for line_no, raw_line in enumerate(fh, start=1):
            raw_no_nl = raw_line.rstrip("\r\n")
            line = raw_no_nl.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                if on_malformed is not None:
                    on_malformed(line_no, raw_no_nl)
                continue
            if not isinstance(rec, dict):
                if on_malformed is not None:
                    on_malformed(line_no, raw_no_nl)
                continue
            yield line_no, rec


def read_audit_records(
    path: str | Path,
    *,
    on_malformed: Callable[[int, str], None] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Read all valid dict JSONL records from ``path``, returning ``(records, malformed_count)``."""
    records: list[dict[str, Any]] = []
    malformed = 0

    def _handle_malformed(line_no: int, raw_line: str) -> None:
        nonlocal malformed
        malformed += 1
        if on_malformed is not None:
            on_malformed(line_no, raw_line)

    for _line_no, rec in iter_audit_records(path, on_malformed=_handle_malformed):
        records.append(rec)
    return records, malformed
