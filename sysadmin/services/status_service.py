"""Read-only daemon status aggregation and text formatting service (zero dspy imports)."""
from __future__ import annotations

import time
from collections import deque
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..shared.audit_io import iter_audit_records, parse_non_negative_float
from ..storage.audit import DEFAULT_PATH as DEFAULT_AUDIT_PATH
from ..storage.state import DEFAULT_STATE_PATH, StateStore

_RECENT_INCIDENT_EVENTS = ("decision", "escalation", "shadow_action", "llm_unavailable")


def _safe_non_negative_int(raw: Any) -> int:
    if raw is None or isinstance(raw, bool):
        return 0
    try:
        return max(0, int(raw))
    except (TypeError, ValueError, OverflowError):
        return 0


def collect_status_summary(
    *,
    state_path: str | Path | None,
    audit_path: str | Path | None,
    cooldown: float,
    default_domains: Sequence[str],
    limit: int = 5,
    now: float | None = None,
) -> dict[str, Any]:
    """Collect active plugins, cooldowns, escalation halts, and recent incidents."""
    resolved_state_path = state_path or DEFAULT_STATE_PATH
    resolved_audit_path = Path(audit_path or DEFAULT_AUDIT_PATH).expanduser()
    store = StateStore(resolved_state_path)
    state = store.load()
    current_ts = time.time() if now is None else float(now)

    targets = state.get("targets") or {}
    active_halts: list[dict[str, Any]] = []
    active_cooldowns: list[dict[str, Any]] = []

    for key, entry in sorted(targets.items()):
        if not isinstance(entry, dict):
            continue
        if entry.get("halted"):
            halted_at = parse_non_negative_float(entry.get("halted_at")) or 0.0
            elapsed = max(0, int(current_ts - halted_at)) if halted_at > 0 else 0
            raw_attempts = entry.get("attempts")
            active_halts.append(
                {
                    "target": key,
                    "reason": entry.get("halt_reason", ""),
                    "elapsed_sec": elapsed,
                    "attempts": len(raw_attempts) if isinstance(raw_attempts, list) else 0,
                    "reminders": _safe_non_negative_int(entry.get("reminder_count")),
                }
            )
        last_ts = parse_non_negative_float(entry.get("last_action_ts")) or 0.0
        if last_ts > 0.0 and (current_ts - last_ts) < cooldown:
            active_cooldowns.append(
                {
                    "target": key,
                    "remaining_sec": int(cooldown - (current_ts - last_ts)),
                }
            )

    bounded_limit = max(1, int(limit))
    recent_buf: deque[dict[str, Any]] = deque(maxlen=bounded_limit)
    for _line_no, rec in iter_audit_records(resolved_audit_path):
        if rec.get("event") in _RECENT_INCIDENT_EVENTS:
            recent_buf.append(rec)
    recent_incidents = list(recent_buf)

    return {
        "state_path": str(store.path),
        "audit_path": str(resolved_audit_path),
        "updated_at": state.get("updated_at"),
        "mode": state.get("mode", "enforce"),
        "active_plugins": state.get("active_plugins") or list(default_domains),
        "active_halts": active_halts,
        "active_cooldowns": active_cooldowns,
        "recent_incidents": recent_incidents,
    }


def format_status_summary(summary: dict[str, Any]) -> str:
    """Format a status summary dict into human-readable CLI output."""
    active_halts = summary.get("active_halts") or []
    active_cooldowns = summary.get("active_cooldowns") or []
    recent_incidents = summary.get("recent_incidents") or []

    lines = [
        "SysAdmin Agent Status:",
        f"  State file:      {summary['state_path']}",
        f"  Last updated:    {summary['updated_at'] or 'never'}",
        f"  Mode:            {summary['mode']}",
        f"  Active plugins:  {', '.join(summary['active_plugins']) or 'none'}",
        f"\nActive Escalation Halts ({len(active_halts)}):",
    ]
    if not active_halts:
        lines.append("  None")
    else:
        for h in active_halts:
            lines.append(
                f"  - {h['target']} (halted {h['elapsed_sec']}s ago, attempts={h['attempts']}, "
                f"reminders={h['reminders']}): {h['reason']}"
            )
            lines.append(f"    Clear with: sysadmin ack {h['target']}")

    lines.append(f"\nActive Cooldowns ({len(active_cooldowns)}):")
    if not active_cooldowns:
        lines.append("  None")
    else:
        for c in active_cooldowns:
            lines.append(f"  - {c['target']}: {c['remaining_sec']}s remaining")

    lines.append(f"\nRecent Incidents (last {len(recent_incidents)}):")
    if not recent_incidents:
        lines.append("  None")
    else:
        for rec in recent_incidents:
            ev = rec.get("event")
            dom = rec.get("domain", "?")
            tgt = rec.get("target") or rec.get("interface") or "?"
            ts = rec.get("ts", "")
            decision = rec.get("decision")
            detail = (
                rec.get("would_execute")
                or rec.get("reason")
                or (decision.get("action", "") if isinstance(decision, dict) else "")
            )
            lines.append(f"  - [{ts}] {ev} {dom}:{tgt} -> {detail}")

    return "\n".join(lines)
