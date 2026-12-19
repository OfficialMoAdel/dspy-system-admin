"""Shadow-mode and production audit log accuracy/activity summarizer (`sysadmin report`)."""
from __future__ import annotations

import json
import logging
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


def _parse_iso_ts(raw: str | None) -> datetime | None:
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


def _infer_domain(rec: dict[str, Any]) -> str:
    dom = rec.get("domain")
    if dom:
        return str(dom)
    metrics = rec.get("metrics") or {}
    if "unit" in metrics or "active_state" in metrics:
        return "systemd"
    if "mount" in metrics or "space_pct" in metrics:
        return "disk"
    return "wifi"


def _infer_target(rec: dict[str, Any], domain: str) -> str:
    target = rec.get("target") or rec.get("interface")
    if target:
        return str(target)
    metrics = rec.get("metrics") or {}
    if domain == "systemd":
        return str(metrics.get("unit", "unknown"))
    if domain == "disk":
        return str(metrics.get("mount", "/"))
    return str(metrics.get("interface", "unknown"))


def generate_report(
    audit_path: str | Path,
    *,
    days: float = 7.0,
    mode: str | None = None,
    domain: str | None = None,
    include_simulated: bool = True,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Summarize audit.jsonl events over the last `days` days per domain/target and mode."""
    path = Path(audit_path).expanduser()
    now_utc = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    cutoff = now_utc - timedelta(days=max(0.0, float(days))) if days > 0 else None

    total_records = 0
    malformed_lines = 0
    decisions_total = 0
    issues_detected = 0
    healthy_diagnoses = 0
    shadow_actions: Counter[str] = Counter()
    executed_actions: Counter[str] = Counter()
    executed_succeeded = 0
    executed_failed = 0
    verifications_recovered = 0
    verifications_unrecovered = 0
    escalations = 0
    llm_unavailable = 0
    forensic_snapshots = 0
    errors = 0
    by_mode: Counter[str] = Counter()
    by_issue_type: Counter[str] = Counter()
    by_target: dict[str, dict[str, Any]] = {}

    def _target_bucket(dom: str, tgt: str) -> dict[str, Any]:
        key = f"{dom}:{tgt}"
        if key not in by_target:
            by_target[key] = {
                "domain": dom,
                "target": tgt,
                "decisions": 0,
                "issues_detected": 0,
                "shadow_actions": {},
                "executed_actions": {},
                "escalations": 0,
                "recovered": 0,
                "unrecovered": 0,
            }
        return by_target[key]

    if path.is_file():
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                malformed_lines += 1
                continue
            if not isinstance(rec, dict):
                malformed_lines += 1
                continue

            ts = _parse_iso_ts(rec.get("ts"))
            if cutoff is not None and ts is not None and ts < cutoff:
                continue

            rec_mode = str(rec.get("mode", "enforce"))
            if mode and rec_mode != mode:
                continue
            if not include_simulated and bool(rec.get("simulated", False)):
                continue

            dom = _infer_domain(rec)
            if domain and dom != domain:
                continue

            tgt = _infer_target(rec, dom)
            total_records += 1
            by_mode[rec_mode] += 1
            event = rec.get("event")

            if event == "decision":
                decisions_total += 1
                bucket = _target_bucket(dom, tgt)
                bucket["decisions"] += 1
                diag = rec.get("diag") or {}
                if diag.get("issue_detected"):
                    issues_detected += 1
                    bucket["issues_detected"] += 1
                    itype = str(diag.get("issue_type", "unknown"))
                    by_issue_type[itype] += 1
                else:
                    healthy_diagnoses += 1

            elif event == "shadow_action":
                action = str(rec.get("would_execute") or rec.get("action") or "none")
                shadow_actions[action] += 1
                bucket = _target_bucket(dom, tgt)
                bucket["shadow_actions"][action] = bucket["shadow_actions"].get(action, 0) + 1

            elif event == "action":
                action = str(rec.get("action", "unknown"))
                executed_actions[action] += 1
                if rec.get("success"):
                    executed_succeeded += 1
                else:
                    executed_failed += 1
                bucket = _target_bucket(dom, tgt)
                bucket["executed_actions"][action] = bucket["executed_actions"].get(action, 0) + 1

            elif event == "verification":
                bucket = _target_bucket(dom, tgt)
                if rec.get("recovered"):
                    verifications_recovered += 1
                    bucket["recovered"] += 1
                else:
                    verifications_unrecovered += 1
                    bucket["unrecovered"] += 1

            elif event == "escalation":
                escalations += 1
                bucket = _target_bucket(dom, tgt)
                bucket["escalations"] += 1

            elif event == "llm_unavailable":
                llm_unavailable += 1

            elif event == "forensic_snapshot":
                forensic_snapshots += 1

            elif event == "error":
                errors += 1

    return {
        "audit_path": str(path),
        "file_exists": path.is_file(),
        "window_days": days,
        "mode_filter": mode,
        "domain_filter": domain,
        "generated_at": now_utc.isoformat(),
        "total_records": total_records,
        "malformed_lines": malformed_lines,
        "by_mode": dict(by_mode),
        "decisions": {
            "total": decisions_total,
            "issues_detected": issues_detected,
            "healthy": healthy_diagnoses,
            "by_issue_type": dict(by_issue_type.most_common()),
        },
        "shadow_would_execute": dict(shadow_actions.most_common()),
        "executed_actions": {
            "counts": dict(executed_actions.most_common()),
            "succeeded": executed_succeeded,
            "failed": executed_failed,
        },
        "verifications": {
            "recovered": verifications_recovered,
            "unrecovered": verifications_unrecovered,
        },
        "escalations": escalations,
        "llm_unavailable": llm_unavailable,
        "forensic_snapshots": forensic_snapshots,
        "errors": errors,
        "targets": dict(sorted(by_target.items())),
    }


def format_report(summary: dict[str, Any]) -> str:
    """Format a report summary dict into a readable operator terminal table."""
    lines: list[str] = []
    lines.append(f"SysAdmin Audit Report (last {summary['window_days']:g} days)")
    lines.append(f"  Audit file:        {summary['audit_path']}")
    if not summary["file_exists"]:
        lines.append("  Status:            Audit file does not exist yet (0 events).")
        return "\n".join(lines)

    modes_str = (
        ", ".join(f"{k}={v}" for k, v in sorted(summary["by_mode"].items()))
        if summary["by_mode"]
        else "none"
    )
    dec = summary["decisions"]
    exe = summary["executed_actions"]
    ver = summary["verifications"]

    lines.append(f"  Records analyzed:  {summary['total_records']} (modes: {modes_str})")
    lines.append(
        f"  Decisions:         {dec['total']} total "
        f"({dec['issues_detected']} issues, {dec['healthy']} healthy)"
    )
    if dec["by_issue_type"]:
        issues_str = ", ".join(f"{k}={v}" for k, v in dec["by_issue_type"].items())
        lines.append(f"  Issue types:       {issues_str}")

    if summary["shadow_would_execute"]:
        sh_str = ", ".join(f"{k}={v}" for k, v in summary["shadow_would_execute"].items())
        lines.append(f"  Shadow would-run:  {sh_str}")

    if exe["counts"]:
        ex_str = ", ".join(f"{k}={v}" for k, v in exe["counts"].items())
        lines.append(
            f"  Executed actions:  {ex_str} "
            f"(ok={exe['succeeded']}, failed={exe['failed']})"
        )

    if ver["recovered"] or ver["unrecovered"]:
        lines.append(
            f"  Verifications:     {ver['recovered']} recovered, {ver['unrecovered']} unrecovered"
        )

    lines.append(
        f"  Escalations:       {summary['escalations']} | "
        f"LLM unavailable: {summary['llm_unavailable']} | "
        f"Forensics: {summary['forensic_snapshots']} | "
        f"Errors: {summary['errors']}"
    )

    if summary["targets"]:
        lines.append("\nPer-Target Breakdown:")
        for key, info in summary["targets"].items():
            parts = [
                f"decisions={info['decisions']}",
                f"issues={info['issues_detected']}",
            ]
            if info["shadow_actions"]:
                s = ",".join(f"{a}:{n}" for a, n in info["shadow_actions"].items())
                parts.append(f"would_run=[{s}]")
            if info["executed_actions"]:
                e = ",".join(f"{a}:{n}" for a, n in info["executed_actions"].items())
                parts.append(f"ran=[{e}]")
            if info["escalations"]:
                parts.append(f"escalations={info['escalations']}")
            if info["recovered"] or info["unrecovered"]:
                parts.append(f"verify={info['recovered']}ok/{info['unrecovered']}fail")
            lines.append(f"  - {key}: " + ", ".join(parts))

    return "\n".join(lines)
