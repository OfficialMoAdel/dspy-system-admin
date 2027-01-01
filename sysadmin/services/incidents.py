"""Read-only, strictly validated incident query engine over audit.jsonl and forensic snapshots (`sysadmin incidents`)."""
from __future__ import annotations

import json
import math
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ..config.constants import VALID_DOMAINS
from ..shared.atomic_io import safe_filename
from ..shared.audit_io import (
    infer_domain,
    infer_target,
    iter_audit_records,
    list_audit_files,
    parse_iso_ts,
    parse_non_negative_float,
)
from ..shared.log_collector import wrap_untrusted_logs
from ..storage.forensics import DEFAULT_FORENSICS_DIR

ALLOWED_DOMAINS: frozenset[str] = frozenset(VALID_DOMAINS)
ALLOWED_MODES: frozenset[str] = frozenset({"enforce", "shadow", "dry_run"})
ALLOWED_EVENTS: frozenset[str] = frozenset(
    {
        "decision",
        "intent",
        "action",
        "verification",
        "escalation",
        "shadow_action",
        "llm_unavailable",
        "forensic_snapshot",
        "config_drift",
        "correlated_hold",
        "human_resolution",
        "error",
        "halt_cleared",
    }
)

MIN_LIMIT = 1
MAX_LIMIT = 200
MAX_DAYS = 3650.0
DEFAULT_FORENSIC_EXCERPT_CHARS = 1200

_INCIDENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")
_TARGET_RE = re.compile(r"^[A-Za-z0-9_./:@-]{1,128}\Z")


def validate_query_params(
    *,
    days: float = 7.0,
    limit: int = 20,
    domain: str | None = None,
    target: str | None = None,
    incident_id: str | None = None,
    event: str | None = None,
    mode: str | None = None,
) -> dict[str, Any]:
    """Validate and normalize incident query filters against strict allowlists and bounds.

    Raises ValueError on any out-of-bounds, unknown, or unsafe (e.g. path-traversal) input.
    """
    if isinstance(days, bool):
        raise TypeError("days must be a number between 0 and 3650, not bool")
    try:
        days_f = float(days)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid days value: {days!r}") from exc
    if not math.isfinite(days_f) or days_f < 0.0 or days_f > MAX_DAYS:
        raise ValueError(f"days must be between 0 and {int(MAX_DAYS)}, got {days!r}")

    if isinstance(limit, bool) or not isinstance(limit, int):
        raise TypeError(f"limit must be an integer between {MIN_LIMIT} and {MAX_LIMIT}, got {limit!r}")
    if limit < MIN_LIMIT or limit > MAX_LIMIT:
        raise ValueError(f"limit must be between {MIN_LIMIT} and {MAX_LIMIT}, got {limit}")

    norm_domain: str | None = None
    if domain is not None:
        norm_domain = str(domain).strip().lower()
        if norm_domain not in ALLOWED_DOMAINS:
            allowed = ", ".join(sorted(ALLOWED_DOMAINS))
            raise ValueError(f"Unsupported domain {domain!r}; expected one of: {allowed}")

    norm_mode: str | None = None
    if mode is not None:
        norm_mode = str(mode).strip().lower()
        if norm_mode not in ALLOWED_MODES:
            allowed = ", ".join(sorted(ALLOWED_MODES))
            raise ValueError(f"Unsupported mode {mode!r}; expected one of: {allowed}")

    norm_event: str | None = None
    if event is not None:
        norm_event = str(event).strip().lower()
        if norm_event not in ALLOWED_EVENTS:
            allowed = ", ".join(sorted(ALLOWED_EVENTS))
            raise ValueError(f"Unsupported event {event!r}; expected one of: {allowed}")

    norm_incident_id: str | None = None
    if incident_id is not None:
        raw_id = str(incident_id).strip()
        if (
            not raw_id
            or ".." in raw_id
            or "/" in raw_id
            or "\\" in raw_id
            or not _INCIDENT_ID_RE.match(raw_id)
        ):
            raise ValueError(
                f"Invalid incident_id {incident_id!r}: must match ^[A-Za-z0-9][A-Za-z0-9_.-]{{0,127}}$ with no '..'"
            )
        norm_incident_id = raw_id

    norm_target: str | None = None
    if target is not None:
        raw_target = str(target).strip()
        if not raw_target or ".." in raw_target or "\\" in raw_target or not _TARGET_RE.match(raw_target):
            raise ValueError(f"Invalid target {target!r}: disallowed characters or path traversal")
        norm_target = raw_target

    return {
        "days": days_f,
        "limit": limit,
        "domain": norm_domain,
        "target": norm_target,
        "incident_id": norm_incident_id,
        "event": norm_event,
        "mode": norm_mode,
    }


def _load_forensic_snapshot(
    forensics_dir: Path,
    incident_id: str,
    *,
    max_excerpt_chars: int = DEFAULT_FORENSIC_EXCERPT_CHARS,
) -> dict[str, Any]:
    """Safely load a pre-action forensic snapshot bounded inside `forensics_dir`.

    Never raises on missing or corrupt JSON files; wraps untrusted log/probe excerpts
    inside explicit non-instruction boundaries (`P2-6`).
    """
    base_dir = forensics_dir.expanduser().resolve()
    filename = safe_filename(incident_id)
    candidate = (base_dir / filename).resolve()

    try:
        candidate.relative_to(base_dir)
    except ValueError:
        return {
            "available": False,
            "path": str(candidate),
            "error": "path_outside_forensics_dir",
        }

    if not candidate.is_file():
        return {
            "available": False,
            "path": str(candidate),
            "error": "not_found",
        }

    try:
        raw = candidate.read_text(encoding="utf-8")
        data = json.loads(raw)
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "available": False,
            "path": str(candidate),
            "error": f"unreadable_snapshot: {exc}",
        }

    if not isinstance(data, dict):
        return {
            "available": False,
            "path": str(candidate),
            "error": "invalid_snapshot_structure",
        }

    raw_probes = data.get("probes")
    probes_raw: dict[str, Any] = raw_probes if isinstance(raw_probes, dict) else {}
    probe_keys = sorted(str(k) for k in probes_raw)
    probe_budget = max(200, max_excerpt_chars // max(1, len(probe_keys)))
    probes_excerpt = {
        str(k): wrap_untrusted_logs(str(v), max_chars=probe_budget)
        for k, v in probes_raw.items()
    }
    recent_logs_raw = str(data.get("recent_logs") or "")

    return {
        "available": True,
        "path": str(candidate),
        "ts": data.get("ts"),
        "planned_action": data.get("planned_action"),
        "probe_keys": probe_keys,
        "recent_logs_excerpt": wrap_untrusted_logs(recent_logs_raw, max_chars=max_excerpt_chars),
        "probes_excerpt": probes_excerpt,
    }


def _summarize_timeline_step(rec: dict[str, Any]) -> dict[str, Any]:
    event = str(rec.get("event", "unknown"))
    step: dict[str, Any] = {
        "ts": rec.get("ts"),
        "event": event,
    }
    if event == "decision":
        raw_diag = rec.get("diag")
        diag: dict[str, Any] = raw_diag if isinstance(raw_diag, dict) else {}
        raw_dec = rec.get("decision")
        dec: dict[str, Any] = raw_dec if isinstance(raw_dec, dict) else {}
        step["issue_detected"] = bool(diag.get("issue_detected", False))
        step["issue_type"] = diag.get("issue_type")
        step["severity"] = diag.get("severity")
        step["action"] = dec.get("action")
        step["confidence"] = dec.get("confidence")
        step["reason"] = rec.get("reason")
        lat_ms = parse_non_negative_float(rec.get("llm_latency_ms"))
        if lat_ms is not None:
            step["llm_latency_ms"] = lat_ms
    elif event == "shadow_action":
        step["would_execute"] = rec.get("would_execute") or rec.get("action")
        step["reason"] = rec.get("reason")
    elif event == "intent":
        step["action"] = rec.get("action")
    elif event == "action":
        step["action"] = rec.get("action")
        step["success"] = bool(rec.get("success", False))
        if rec.get("failed_step") is not None:
            step["failed_step"] = rec.get("failed_step")
        if rec.get("stderr"):
            step["stderr_excerpt"] = wrap_untrusted_logs(str(rec["stderr"]), max_chars=400)
    elif event == "verification":
        step["action"] = rec.get("action")
        step["recovered"] = bool(rec.get("recovered", False))
    elif event == "escalation":
        step["reason"] = rec.get("reason")
        step["notified"] = bool(rec.get("notified", False))
    elif event == "forensic_snapshot":
        step["snapshot_path"] = rec.get("snapshot_path")
    elif event == "config_drift":
        step["window_sec"] = rec.get("window_sec")
        step["changed_files"] = rec.get("changed_files") or []
    elif event == "correlated_hold":
        step["held_by"] = rec.get("held_by") or []
        step["reason"] = rec.get("reason")
        if rec.get("correlation_id"):
            step["correlation_id"] = rec["correlation_id"]
    elif event == "human_resolution":
        step["resolution"] = rec.get("resolution")
        step["reason"] = rec.get("reason")
        step["actor"] = rec.get("actor")
        step["recovered"] = bool(rec.get("recovered", True))
        if rec.get("verified_issue_type"):
            step["verified_issue_type"] = rec["verified_issue_type"]
        if rec.get("verified_action"):
            step["verified_action"] = rec["verified_action"]
    elif event == "error":
        step["stage"] = rec.get("stage")
        step["error"] = rec.get("error")
    elif event == "llm_unavailable":
        step["consecutive_failures"] = rec.get("consecutive_failures")
        step["error"] = rec.get("error")
    elif event == "halt_cleared":
        step["reason"] = rec.get("reason")
    return step


def _build_incident_record(
    inc_id: str,
    records: list[tuple[datetime | None, int, dict[str, Any]]],
) -> dict[str, Any]:
    ordered = sorted(
        records,
        key=lambda item: (item[0] is None, item[0] or datetime.min.replace(tzinfo=timezone.utc), item[1]),
    )
    first_rec = ordered[0][2]
    dom = infer_domain(first_rec)
    tgt = infer_target(first_rec, dom)
    rec_mode = str(first_rec.get("mode", "enforce"))
    simulated = any(bool(r.get("simulated", False)) for _, _, r in ordered)

    valid_timestamps = [ts for ts, _, _ in ordered if ts is not None]
    started_dt = min(valid_timestamps) if valid_timestamps else None
    ended_dt = max(valid_timestamps) if valid_timestamps else None
    duration_sec = (
        round((ended_dt - started_dt).total_seconds(), 2)
        if started_dt is not None and ended_dt is not None and ended_dt >= started_dt
        else None
    )

    decision_dt: datetime | None = None
    recovered_dt: datetime | None = None
    diagnosis: dict[str, Any] | None = None
    decision: dict[str, Any] | None = None
    llm_latency_ms: float | None = None
    shadow_action: str | None = None
    actions: list[dict[str, Any]] = []
    verification: dict[str, Any] | None = None
    escalated = False
    escalation_reason: str | None = None
    forensic_snapshot_path: str | None = None
    correlation_id: str | None = None
    event_types: list[str] = []
    timeline: list[dict[str, Any]] = []

    for ts, _, rec in ordered:
        ev = str(rec.get("event", "unknown"))
        event_types.append(ev)
        timeline.append(_summarize_timeline_step(rec))

        # Prefer explicit domain/target if an earlier record lacked it
        if rec.get("domain"):
            dom = str(rec["domain"])
        if rec.get("target"):
            tgt = str(rec["target"])
        if rec.get("correlation_id") and correlation_id is None:
            correlation_id = str(rec["correlation_id"])

        if ev == "decision":
            if decision_dt is None and ts is not None:
                decision_dt = ts
            raw_diag = rec.get("diag")
            diag: dict[str, Any] = raw_diag if isinstance(raw_diag, dict) else {}
            raw_dec = rec.get("decision")
            dec: dict[str, Any] = raw_dec if isinstance(raw_dec, dict) else {}
            diagnosis = {
                "issue_detected": bool(diag.get("issue_detected", False)),
                "issue_type": diag.get("issue_type"),
                "severity": diag.get("severity"),
            }
            decision = {
                "action": dec.get("action"),
                "confidence": dec.get("confidence"),
                "reason": rec.get("reason"),
            }
            lat_ms = parse_non_negative_float(rec.get("llm_latency_ms"))
            if lat_ms is not None and llm_latency_ms is None:
                llm_latency_ms = lat_ms

        elif ev == "shadow_action":
            shadow_action = str(rec.get("would_execute") or rec.get("action") or "none")

        elif ev == "action":
            actions.append(
                {
                    "ts": rec.get("ts"),
                    "action": rec.get("action"),
                    "success": bool(rec.get("success", False)),
                    "failed_step": rec.get("failed_step"),
                }
            )

        elif ev == "verification":
            recovered = bool(rec.get("recovered", False))
            verification = {
                "ts": rec.get("ts"),
                "action": rec.get("action"),
                "recovered": recovered,
            }
            if recovered and recovered_dt is None and ts is not None:
                recovered_dt = ts

        elif ev == "escalation":
            escalated = True
            escalation_reason = str(rec.get("reason") or "")

        elif ev == "forensic_snapshot" and rec.get("snapshot_path"):
            forensic_snapshot_path = str(rec["snapshot_path"])

    mttr_sec: float | None = None
    if decision_dt is not None and recovered_dt is not None and recovered_dt >= decision_dt:
        mttr_sec = round((recovered_dt - decision_dt).total_seconds(), 2)

    return {
        "incident_id": inc_id,
        "correlation_id": correlation_id,
        "domain": dom,
        "target": tgt,
        "mode": rec_mode,
        "simulated": simulated,
        "started_at": started_dt.isoformat() if started_dt else None,
        "ended_at": ended_dt.isoformat() if ended_dt else None,
        "duration_sec": duration_sec,
        "mttr_sec": mttr_sec,
        "llm_latency_ms": llm_latency_ms,
        "event_types": event_types,
        "diagnosis": diagnosis,
        "decision": decision,
        "shadow_action": shadow_action,
        "actions": actions,
        "verification": verification,
        "escalated": escalated,
        "escalation_reason": escalation_reason,
        "forensic_snapshot_path": forensic_snapshot_path,
        "forensics": None,
        "timeline": timeline,
    }


def query_incidents(
    audit_path: str | Path,
    *,
    days: float = 7.0,
    limit: int = 20,
    domain: str | None = None,
    target: str | None = None,
    incident_id: str | None = None,
    event: str | None = None,
    mode: str | None = None,
    include_simulated: bool = True,
    with_forensics: bool = False,
    forensics_dir: str | Path = DEFAULT_FORENSICS_DIR,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Query and correlate audit.jsonl incidents using strictly validated read-only filters."""
    norm = validate_query_params(
        days=days,
        limit=limit,
        domain=domain,
        target=target,
        incident_id=incident_id,
        event=event,
        mode=mode,
    )

    path = Path(audit_path).expanduser()
    f_dir = Path(forensics_dir).expanduser()
    base_now = now or datetime.now(timezone.utc)
    if base_now.tzinfo is None:
        base_now = base_now.replace(tzinfo=timezone.utc)
    now_utc = base_now.astimezone(timezone.utc)
    cutoff = now_utc - timedelta(days=norm["days"]) if norm["days"] > 0 else None

    malformed_lines = 0
    grouped: dict[str, list[tuple[datetime | None, int, dict[str, Any]]]] = {}

    def _count_malformed(_line_no: int, _raw: str) -> None:
        nonlocal malformed_lines
        malformed_lines += 1

    stream_seq = 0
    for _line_no, rec in iter_audit_records(path, on_malformed=_count_malformed):
        stream_seq += 1
        ts = parse_iso_ts(rec.get("ts"))
        if cutoff is not None and ts is not None and ts < cutoff:
            continue

        rec_mode = str(rec.get("mode", "enforce"))
        if norm["mode"] and rec_mode != norm["mode"]:
            continue
        if not include_simulated and bool(rec.get("simulated", False)):
            continue

        raw_inc = rec.get("incident_id")
        inc_key = str(raw_inc).strip() if raw_inc else f"legacy-{stream_seq}"
        if norm["incident_id"] and inc_key != norm["incident_id"]:
            continue

        grouped.setdefault(inc_key, []).append((ts, stream_seq, rec))

    matched: list[dict[str, Any]] = []
    for inc_key, recs in grouped.items():
        # Pre-check event filter before building full timeline/forensics
        if norm["event"] and not any(str(r.get("event", "")).lower() == norm["event"] for _, _, r in recs):
            continue

        item = _build_incident_record(inc_key, recs)
        if norm["domain"] and item["domain"] != norm["domain"]:
            continue
        if norm["target"] and item["target"] != norm["target"]:
            continue
        matched.append(item)

    matched.sort(
        key=lambda item: (item["started_at"] or "", item["incident_id"]),
        reverse=True,
    )
    total_matched = len(matched)
    limited = matched[: norm["limit"]]
    if with_forensics:
        for item in limited:
            item["forensics"] = _load_forensic_snapshot(f_dir, item["incident_id"])

    return {
        "audit_path": str(path),
        "file_exists": bool(list_audit_files(path)),
        "generated_at": now_utc.isoformat(),
        "filters": {
            **norm,
            "include_simulated": include_simulated,
            "with_forensics": with_forensics,
        },
        "total_matched": total_matched,
        "returned": len(limited),
        "malformed_lines": malformed_lines,
        "incidents": limited,
    }


def format_incidents(result: dict[str, Any]) -> str:
    """Format a query_incidents() result into readable operator text."""
    lines: list[str] = []
    flt = result["filters"]
    lines.append(
        f"SysAdmin Incidents (window={flt['days']:g}d, matched={result['total_matched']}, "
        f"showing={result['returned']})"
    )
    lines.append(f"  Audit file: {result['audit_path']}")
    if not result["file_exists"]:
        lines.append("  Status:     Audit file does not exist yet (0 incidents).")
        return "\n".join(lines)
    if not result["incidents"]:
        lines.append("  No incidents matched the provided filters.")
        return "\n".join(lines)

    for inc in result["incidents"]:
        header = (
            f"\n- [{inc['incident_id']}] {inc['domain']}:{inc['target']} "
            f"(mode={inc['mode']}, started={inc['started_at'] or 'unknown'})"
        )
        lines.append(header)
        meta: list[str] = []
        if inc["duration_sec"] is not None:
            meta.append(f"duration={inc['duration_sec']}s")
        if inc["mttr_sec"] is not None:
            meta.append(f"mttr={inc['mttr_sec']}s")
        if inc["llm_latency_ms"] is not None:
            meta.append(f"llm={inc['llm_latency_ms']}ms")
        meta.append("events=" + "->".join(inc["event_types"]))
        lines.append("  " + " | ".join(meta))

        if inc["diagnosis"]:
            d = inc["diagnosis"]
            lines.append(
                f"  Diagnosis: issue={d['issue_detected']} ({d['issue_type']}/{d['severity']})"
            )
        if inc["shadow_action"]:
            lines.append(f"  Shadow:    would_execute={inc['shadow_action']}")
        if inc["actions"]:
            act_str = ", ".join(
                f"{a['action']}({'ok' if a['success'] else 'fail'})" for a in inc["actions"]
            )
            lines.append(f"  Actions:   {act_str}")
        if inc["verification"]:
            v = inc["verification"]
            lines.append(f"  Verify:    recovered={v['recovered']} ({v['action']})")
        if inc["escalated"]:
            lines.append(f"  Escalated: {inc['escalation_reason'] or 'yes'}")
        if inc["forensics"] is not None:
            f_info = inc["forensics"]
            if f_info.get("available"):
                probes = ", ".join(f_info.get("probe_keys") or []) or "none"
                lines.append(f"  Forensics: {f_info['path']} (probes: {probes})")
            else:
                lines.append(f"  Forensics: unavailable ({f_info.get('error', 'unknown')})")

    return "\n".join(lines)
