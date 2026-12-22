"""Shadow-mode and production audit log accuracy/activity summarizer (`sysadmin report`)."""
from __future__ import annotations

import json
import logging
import math
from collections import Counter
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute nearest-rank percentile in pure Python (zero external dependencies).

    Raises ValueError on empty input or out-of-range percentile (`pct` must be in `(0, 100]`).
    """
    if not values:
        raise ValueError("percentile() requires at least one value")
    pct_f = float(pct)
    if not math.isfinite(pct_f) or pct_f <= 0.0 or pct_f > 100.0:
        raise ValueError(f"pct must be a finite number in (0, 100], got {pct!r}")
    ordered = sorted(float(v) for v in values)
    n = len(ordered)
    rank = max(1, min(n, math.ceil(pct_f * n / 100.0)))
    return ordered[rank - 1]


def _summarize_metric(values: Sequence[float], *, suffix: str) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            f"avg_{suffix}": None,
            f"p50_{suffix}": None,
            f"p95_{suffix}": None,
            f"max_{suffix}": None,
        }
    vals = [float(v) for v in values]
    return {
        "count": len(vals),
        f"avg_{suffix}": round(sum(vals) / len(vals), 2),
        f"p50_{suffix}": round(percentile(vals, 50.0), 2),
        f"p95_{suffix}": round(percentile(vals, 95.0), 2),
        f"max_{suffix}": round(max(vals), 2),
    }


def _safe_rate(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return round(numerator / denominator, 4)


def _parse_non_negative_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val) or val < 0.0:
        return None
    return val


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
    config_drifts = 0
    correlated_holds = 0
    human_resolutions = 0
    errors = 0
    by_mode: Counter[str] = Counter()
    by_issue_type: Counter[str] = Counter()
    by_target: dict[str, dict[str, Any]] = {}

    # Track per-incident timestamps for MTTR correlation & LLM latency samples
    incident_decision_ts: dict[str, tuple[datetime, str]] = {}
    incident_recovered_ts: dict[str, datetime] = {}
    llm_latencies_ms: list[float] = []
    target_latencies_ms: dict[str, list[float]] = {}
    target_mttr_sec: dict[str, list[float]] = {}
    target_action_counts: dict[str, list[int]] = {}  # key -> [succeeded, failed]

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
            target_latencies_ms[key] = []
            target_mttr_sec[key] = []
            target_action_counts[key] = [0, 0]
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
            target_key = f"{dom}:{tgt}"
            inc_id_raw = rec.get("incident_id")
            inc_id = str(inc_id_raw).strip() if inc_id_raw else ""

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

                if inc_id and ts is not None:
                    prev = incident_decision_ts.get(inc_id)
                    if prev is None or ts < prev[0]:
                        incident_decision_ts[inc_id] = (ts, target_key)

                lat_ms = _parse_non_negative_float(rec.get("llm_latency_ms"))
                if lat_ms is not None:
                    llm_latencies_ms.append(lat_ms)
                    target_latencies_ms[target_key].append(lat_ms)

            elif event == "shadow_action":
                action = str(rec.get("would_execute") or rec.get("action") or "none")
                shadow_actions[action] += 1
                bucket = _target_bucket(dom, tgt)
                bucket["shadow_actions"][action] = bucket["shadow_actions"].get(action, 0) + 1

            elif event == "action":
                action = str(rec.get("action", "unknown"))
                executed_actions[action] += 1
                bucket = _target_bucket(dom, tgt)
                if rec.get("success"):
                    executed_succeeded += 1
                    target_action_counts[target_key][0] += 1
                else:
                    executed_failed += 1
                    target_action_counts[target_key][1] += 1
                bucket["executed_actions"][action] = bucket["executed_actions"].get(action, 0) + 1

            elif event == "verification":
                bucket = _target_bucket(dom, tgt)
                if rec.get("recovered"):
                    verifications_recovered += 1
                    bucket["recovered"] += 1
                    if inc_id and ts is not None:
                        prev_rec_ts = incident_recovered_ts.get(inc_id)
                        if prev_rec_ts is None or ts < prev_rec_ts:
                            incident_recovered_ts[inc_id] = ts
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

            elif event == "config_drift":
                config_drifts += 1

            elif event == "correlated_hold":
                correlated_holds += 1

            elif event == "human_resolution":
                human_resolutions += 1

            elif event == "error":
                errors += 1

    # Correlate MTTR samples per incident_id (first decision -> first recovered verification)
    overall_mttr_sec: list[float] = []
    for inc_id, (dec_ts, t_key) in incident_decision_ts.items():
        rec_ts = incident_recovered_ts.get(inc_id)
        if rec_ts is None:
            continue
        delta_sec = (rec_ts - dec_ts).total_seconds()
        if delta_sec >= 0.0:
            overall_mttr_sec.append(delta_sec)
            if t_key in target_mttr_sec:
                target_mttr_sec[t_key].append(delta_sec)

    # Enrich each target bucket with reliability rates, MTTR, and LLM latency stats
    for t_key, info in by_target.items():
        ok_cnt, fail_cnt = target_action_counts.get(t_key, [0, 0])
        info["action_success_rate"] = _safe_rate(ok_cnt, ok_cnt + fail_cnt)
        info["recovery_rate"] = _safe_rate(info["recovered"], info["recovered"] + info["unrecovered"])
        info["mttr"] = _summarize_metric(target_mttr_sec.get(t_key, []), suffix="sec")
        info["llm_latency"] = _summarize_metric(target_latencies_ms.get(t_key, []), suffix="ms")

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
        "reliability": {
            "action_success_rate": _safe_rate(executed_succeeded, executed_succeeded + executed_failed),
            "recovery_rate": _safe_rate(verifications_recovered, verifications_recovered + verifications_unrecovered),
        },
        "mttr": _summarize_metric(overall_mttr_sec, suffix="sec"),
        "llm_latency": _summarize_metric(llm_latencies_ms, suffix="ms"),
        "escalations": escalations,
        "llm_unavailable": llm_unavailable,
        "forensic_snapshots": forensic_snapshots,
        "config_drifts": config_drifts,
        "correlated_holds": correlated_holds,
        "human_resolutions": human_resolutions,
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
    rel = summary.get("reliability") or {}
    mttr = summary.get("mttr") or {}
    lat = summary.get("llm_latency") or {}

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
        rate_str = (
            f", {rel['action_success_rate'] * 100:.0f}% ok"
            if rel.get("action_success_rate") is not None
            else ""
        )
        lines.append(
            f"  Executed actions:  {ex_str} "
            f"(ok={exe['succeeded']}, failed={exe['failed']}{rate_str})"
        )

    if ver["recovered"] or ver["unrecovered"]:
        rec_rate = (
            f" ({rel['recovery_rate'] * 100:.0f}%)"
            if rel.get("recovery_rate") is not None
            else ""
        )
        lines.append(
            f"  Verifications:     {ver['recovered']} recovered, {ver['unrecovered']} unrecovered{rec_rate}"
        )

    if mttr.get("count", 0) > 0:
        lines.append(
            f"  MTTR:              n={mttr['count']}, avg={mttr['avg_sec']}s, "
            f"p50={mttr['p50_sec']}s, p95={mttr['p95_sec']}s, max={mttr['max_sec']}s"
        )

    if lat.get("count", 0) > 0:
        lines.append(
            f"  LLM latency:       n={lat['count']}, avg={lat['avg_ms']}ms, "
            f"p50={lat['p50_ms']}ms, p95={lat['p95_ms']}ms, max={lat['max_ms']}ms"
        )

    drift_part = (
        f" | Config drifts: {summary['config_drifts']}"
        if summary.get("config_drifts", 0) > 0
        else ""
    )
    hold_part = (
        f" | Correlated holds: {summary['correlated_holds']}"
        if summary.get("correlated_holds", 0) > 0
        else ""
    )
    human_part = (
        f" | Human resolutions: {summary['human_resolutions']}"
        if summary.get("human_resolutions", 0) > 0
        else ""
    )
    lines.append(
        f"  Escalations:       {summary['escalations']} | "
        f"LLM unavailable: {summary['llm_unavailable']} | "
        f"Forensics: {summary['forensic_snapshots']}{drift_part}{hold_part}{human_part} | "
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
                rate_part = (
                    f" ({info['recovery_rate'] * 100:.0f}%)"
                    if info.get("recovery_rate") is not None
                    else ""
                )
                parts.append(f"verify={info['recovered']}ok/{info['unrecovered']}fail{rate_part}")
            t_mttr = info.get("mttr") or {}
            if t_mttr.get("count", 0) > 0:
                parts.append(f"mttr_p95={t_mttr['p95_sec']}s")
            t_lat = info.get("llm_latency") or {}
            if t_lat.get("count", 0) > 0:
                parts.append(f"llm_p95={t_lat['p95_ms']}ms")
            lines.append(f"  - {key}: " + ", ".join(parts))

    return "\n".join(lines)
