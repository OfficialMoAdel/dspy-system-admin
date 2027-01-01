"""Shadow-mode and production audit log accuracy/activity summarizer (`sysadmin report`)."""
from __future__ import annotations

import logging
import math
from collections import Counter
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ..shared.audit_io import (
    infer_domain,
    infer_target,
    iter_audit_records,
    list_audit_files,
    parse_iso_ts,
    parse_non_negative_float,
)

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


class _ReportAccumulator:
    """Encapsulates per-event aggregation state for ``generate_report()``."""

    def __init__(
        self,
        *,
        path: Path,
        days: float,
        mode: str | None,
        domain: str | None,
        include_simulated: bool,
        now_utc: datetime,
    ) -> None:
        self.path = path
        self.days = days
        self.mode = mode
        self.domain = domain
        self.include_simulated = include_simulated
        self.now_utc = now_utc
        self.cutoff = now_utc - timedelta(days=max(0.0, float(days))) if days > 0 else None

        self.total_records = 0
        self.malformed_lines = 0
        self.decisions_total = 0
        self.issues_detected = 0
        self.healthy_diagnoses = 0
        self.shadow_actions: Counter[str] = Counter()
        self.executed_actions: Counter[str] = Counter()
        self.executed_succeeded = 0
        self.executed_failed = 0
        self.verifications_recovered = 0
        self.verifications_unrecovered = 0
        self.escalations = 0
        self.llm_unavailable = 0
        self.forensic_snapshots = 0
        self.config_drifts = 0
        self.correlated_holds = 0
        self.human_resolutions = 0
        self.errors = 0
        self.by_mode: Counter[str] = Counter()
        self.by_issue_type: Counter[str] = Counter()
        self.by_target: dict[str, dict[str, Any]] = {}

        self._incident_decision_ts: dict[str, tuple[datetime, str]] = {}
        self._incident_recovered_ts: dict[str, datetime] = {}
        self._llm_latencies_ms: list[float] = []
        self._target_latencies_ms: dict[str, list[float]] = {}
        self._target_action_counts: dict[str, list[int]] = {}  # key -> [succeeded, failed]

    def _target_bucket(self, dom: str, tgt: str) -> dict[str, Any]:
        key = f"{dom}:{tgt}"
        if key not in self.by_target:
            self.by_target[key] = {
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
            self._target_latencies_ms[key] = []
            self._target_action_counts[key] = [0, 0]
        return self.by_target[key]

    def ingest(self, rec: dict[str, Any]) -> None:
        ts = parse_iso_ts(rec.get("ts"))
        if self.cutoff is not None and ts is not None and ts < self.cutoff:
            return

        rec_mode = str(rec.get("mode", "enforce"))
        if self.mode and rec_mode != self.mode:
            return
        if not self.include_simulated and bool(rec.get("simulated", False)):
            return

        dom = infer_domain(rec)
        if self.domain and dom != self.domain:
            return

        tgt = infer_target(rec, dom)
        target_key = f"{dom}:{tgt}"
        inc_id_raw = rec.get("incident_id")
        inc_id = str(inc_id_raw).strip() if inc_id_raw else ""

        self.total_records += 1
        self.by_mode[rec_mode] += 1
        event = rec.get("event")

        if event == "decision":
            self._on_decision(rec, dom, tgt, target_key, inc_id, ts)
        elif event == "shadow_action":
            self._on_shadow_action(rec, dom, tgt)
        elif event == "action":
            self._on_action(rec, dom, tgt, target_key)
        elif event == "verification":
            self._on_verification(rec, dom, tgt, inc_id, ts)
        elif event == "escalation":
            self.escalations += 1
            self._target_bucket(dom, tgt)["escalations"] += 1
        elif event == "llm_unavailable":
            self.llm_unavailable += 1
        elif event == "forensic_snapshot":
            self.forensic_snapshots += 1
        elif event == "config_drift":
            self.config_drifts += 1
        elif event == "correlated_hold":
            self.correlated_holds += 1
        elif event == "human_resolution":
            self.human_resolutions += 1
        elif event == "error":
            self.errors += 1

    def _on_decision(
        self,
        rec: dict[str, Any],
        dom: str,
        tgt: str,
        target_key: str,
        inc_id: str,
        ts: datetime | None,
    ) -> None:
        self.decisions_total += 1
        bucket = self._target_bucket(dom, tgt)
        bucket["decisions"] += 1
        raw_diag = rec.get("diag")
        diag = raw_diag if isinstance(raw_diag, dict) else {}
        if diag.get("issue_detected"):
            self.issues_detected += 1
            bucket["issues_detected"] += 1
            itype = str(diag.get("issue_type", "unknown"))
            self.by_issue_type[itype] += 1
        else:
            self.healthy_diagnoses += 1

        if inc_id and ts is not None:
            prev = self._incident_decision_ts.get(inc_id)
            if prev is None or ts < prev[0]:
                self._incident_decision_ts[inc_id] = (ts, target_key)

        lat_ms = parse_non_negative_float(rec.get("llm_latency_ms"))
        if lat_ms is not None:
            self._llm_latencies_ms.append(lat_ms)
            self._target_latencies_ms[target_key].append(lat_ms)

    def _on_shadow_action(self, rec: dict[str, Any], dom: str, tgt: str) -> None:
        action = str(rec.get("would_execute") or rec.get("action") or "none")
        self.shadow_actions[action] += 1
        bucket = self._target_bucket(dom, tgt)
        bucket["shadow_actions"][action] = bucket["shadow_actions"].get(action, 0) + 1

    def _on_action(self, rec: dict[str, Any], dom: str, tgt: str, target_key: str) -> None:
        action = str(rec.get("action", "unknown"))
        self.executed_actions[action] += 1
        bucket = self._target_bucket(dom, tgt)
        if rec.get("success"):
            self.executed_succeeded += 1
            self._target_action_counts[target_key][0] += 1
        else:
            self.executed_failed += 1
            self._target_action_counts[target_key][1] += 1
        bucket["executed_actions"][action] = bucket["executed_actions"].get(action, 0) + 1

    def _on_verification(
        self,
        rec: dict[str, Any],
        dom: str,
        tgt: str,
        inc_id: str,
        ts: datetime | None,
    ) -> None:
        bucket = self._target_bucket(dom, tgt)
        if rec.get("recovered"):
            self.verifications_recovered += 1
            bucket["recovered"] += 1
            if inc_id and ts is not None:
                prev_rec_ts = self._incident_recovered_ts.get(inc_id)
                if prev_rec_ts is None or ts < prev_rec_ts:
                    self._incident_recovered_ts[inc_id] = ts
        else:
            self.verifications_unrecovered += 1
            bucket["unrecovered"] += 1

    def to_summary(self) -> dict[str, Any]:
        # Correlate MTTR samples per incident_id (first decision -> first recovered verification)
        overall_mttr_sec: list[float] = []
        target_mttr_sec: dict[str, list[float]] = {}
        for inc_id, (dec_ts, t_key) in self._incident_decision_ts.items():
            rec_ts = self._incident_recovered_ts.get(inc_id)
            if rec_ts is None:
                continue
            delta_sec = (rec_ts - dec_ts).total_seconds()
            if delta_sec >= 0.0:
                overall_mttr_sec.append(delta_sec)
                target_mttr_sec.setdefault(t_key, []).append(delta_sec)

        # Build pure per-target summary copies (idempotent across repeated to_summary() calls)
        targets_out: dict[str, dict[str, Any]] = {}
        for t_key, raw_info in sorted(self.by_target.items()):
            info = {
                **raw_info,
                "shadow_actions": dict(raw_info["shadow_actions"]),
                "executed_actions": dict(raw_info["executed_actions"]),
            }
            ok_cnt, fail_cnt = self._target_action_counts.get(t_key, [0, 0])
            info["action_success_rate"] = _safe_rate(ok_cnt, ok_cnt + fail_cnt)
            info["recovery_rate"] = _safe_rate(info["recovered"], info["recovered"] + info["unrecovered"])
            info["mttr"] = _summarize_metric(target_mttr_sec.get(t_key, []), suffix="sec")
            info["llm_latency"] = _summarize_metric(self._target_latencies_ms.get(t_key, []), suffix="ms")
            targets_out[t_key] = info

        return {
            "audit_path": str(self.path),
            "file_exists": bool(list_audit_files(self.path)),
            "window_days": self.days,
            "mode_filter": self.mode,
            "domain_filter": self.domain,
            "generated_at": self.now_utc.isoformat(),
            "total_records": self.total_records,
            "malformed_lines": self.malformed_lines,
            "by_mode": dict(self.by_mode),
            "decisions": {
                "total": self.decisions_total,
                "issues_detected": self.issues_detected,
                "healthy": self.healthy_diagnoses,
                "by_issue_type": dict(self.by_issue_type.most_common()),
            },
            "shadow_would_execute": dict(self.shadow_actions.most_common()),
            "executed_actions": {
                "counts": dict(self.executed_actions.most_common()),
                "succeeded": self.executed_succeeded,
                "failed": self.executed_failed,
            },
            "verifications": {
                "recovered": self.verifications_recovered,
                "unrecovered": self.verifications_unrecovered,
            },
            "reliability": {
                "action_success_rate": _safe_rate(
                    self.executed_succeeded, self.executed_succeeded + self.executed_failed
                ),
                "recovery_rate": _safe_rate(
                    self.verifications_recovered,
                    self.verifications_recovered + self.verifications_unrecovered,
                ),
            },
            "mttr": _summarize_metric(overall_mttr_sec, suffix="sec"),
            "llm_latency": _summarize_metric(self._llm_latencies_ms, suffix="ms"),
            "escalations": self.escalations,
            "llm_unavailable": self.llm_unavailable,
            "forensic_snapshots": self.forensic_snapshots,
            "config_drifts": self.config_drifts,
            "correlated_holds": self.correlated_holds,
            "human_resolutions": self.human_resolutions,
            "errors": self.errors,
            "targets": targets_out,
        }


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
    base_now = now or datetime.now(timezone.utc)
    if base_now.tzinfo is None:
        base_now = base_now.replace(tzinfo=timezone.utc)
    now_utc = base_now.astimezone(timezone.utc)
    acc = _ReportAccumulator(
        path=path,
        days=days,
        mode=mode,
        domain=domain,
        include_simulated=include_simulated,
        now_utc=now_utc,
    )

    def _count_malformed(_line_no: int, _raw_line: str) -> None:
        acc.malformed_lines += 1

    for _line_no, rec in iter_audit_records(path, on_malformed=_count_malformed):
        acc.ingest(rec)
    return acc.to_summary()


def format_report(summary: dict[str, Any]) -> str:
    """Format a report summary dict into a readable operator terminal table."""
    lines: list[str] = []
    window_label = (
        f"last {summary['window_days']:g} days"
        if summary["window_days"] > 0
        else "all time"
    )
    lines.append(f"SysAdmin Audit Report ({window_label})")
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
