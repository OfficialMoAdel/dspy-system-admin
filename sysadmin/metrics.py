"""Zero-port Prometheus textfile collector exporter (`.prom` for `node_exporter`)."""
from __future__ import annotations

import contextlib
import logging
import os
import socket
import threading
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import __version__
from .report import generate_report
from .state import StateStore

log = logging.getLogger(__name__)

DEFAULT_METRICS_PATH = "/var/lib/node_exporter/textfile_collector/sysadmin.prom"


def _escape_label(value: Any) -> str:
    """Escape a Prometheus label value according to the text exposition format."""
    text = str(value)
    return text.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _fmt_labels(labels: dict[str, Any] | None) -> str:
    if not labels:
        return ""
    inner = ",".join(f'{k}="{_escape_label(v)}"' for k, v in labels.items())
    return "{" + inner + "}"


def _fmt_number(value: float | int) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    return f"{float(value):.6g}"


def render_prometheus_metrics(
    report_summary: dict[str, Any],
    state_data: dict[str, Any] | None = None,
    *,
    now: float | None = None,
    host: str | None = None,
) -> str:
    """Render audit summary and live state.json into Prometheus textfile exposition format."""
    now_ts = time.time() if now is None else float(now)
    hostname = host or socket.gethostname()
    state = state_data if isinstance(state_data, dict) else {}
    mode = str(state.get("mode") or report_summary.get("mode_filter") or "enforce")

    lines: list[str] = []

    def add_family(
        name: str,
        help_text: str,
        metric_type: str,
        samples: list[tuple[dict[str, Any] | None, float | int]],
    ) -> None:
        if not samples:
            return
        lines.append(f"# HELP {name} {help_text}")
        lines.append(f"# TYPE {name} {metric_type}")
        for labels, val in samples:
            lines.append(f"{name}{_fmt_labels(labels)} {_fmt_number(val)}")

    add_family(
        "sysadmin_agent_info",
        "Static metadata about the DSPy System Admin Agent instance.",
        "gauge",
        [({"version": __version__, "mode": mode, "host": hostname}, 1)],
    )
    add_family(
        "sysadmin_metrics_exported_timestamp_seconds",
        "Unix timestamp when this Prometheus textfile snapshot was written.",
        "gauge",
        [(None, round(now_ts, 3))],
    )

    decisions = report_summary.get("decisions") or {}
    add_family(
        "sysadmin_decisions_total",
        "Total IncidentDiagnoser decisions recorded in audit.jsonl by outcome.",
        "counter",
        [
            ({"outcome": "issue_detected"}, int(decisions.get("issues_detected", 0))),
            ({"outcome": "healthy"}, int(decisions.get("healthy", 0))),
        ],
    )

    by_issue = decisions.get("by_issue_type") or {}
    if by_issue:
        add_family(
            "sysadmin_issues_by_type_total",
            "Total detected incidents grouped by diagnosed issue_type.",
            "counter",
            [({"issue_type": k}, int(v)) for k, v in sorted(by_issue.items())],
        )

    exe = report_summary.get("executed_actions") or {}
    exe_counts = exe.get("counts") or {}
    if exe_counts:
        add_family(
            "sysadmin_actions_executed_total",
            "Total executed whitelisted remediation actions by action name.",
            "counter",
            [({"action": k}, int(v)) for k, v in sorted(exe_counts.items())],
        )
    add_family(
        "sysadmin_actions_outcome_total",
        "Total executed remediation actions by execution outcome.",
        "counter",
        [
            ({"outcome": "succeeded"}, int(exe.get("succeeded", 0))),
            ({"outcome": "failed"}, int(exe.get("failed", 0))),
        ],
    )

    shadow_counts = report_summary.get("shadow_would_execute") or {}
    if shadow_counts:
        add_family(
            "sysadmin_shadow_actions_total",
            "Total actions that would have been executed in --shadow mode.",
            "counter",
            [({"action": k}, int(v)) for k, v in sorted(shadow_counts.items())],
        )

    ver = report_summary.get("verifications") or {}
    add_family(
        "sysadmin_verifications_total",
        "Total closed-loop post-remediation verifications by recovery outcome.",
        "counter",
        [
            ({"outcome": "recovered"}, int(ver.get("recovered", 0))),
            ({"outcome": "unrecovered"}, int(ver.get("unrecovered", 0))),
        ],
    )

    add_family(
        "sysadmin_escalations_total",
        "Total escalation alerts emitted by the agent.",
        "counter",
        [(None, int(report_summary.get("escalations", 0)))],
    )
    add_family(
        "sysadmin_llm_unavailable_total",
        "Total rate-limited LLM unavailability alerts recorded.",
        "counter",
        [(None, int(report_summary.get("llm_unavailable", 0)))],
    )
    add_family(
        "sysadmin_forensic_snapshots_total",
        "Total pre-action forensic snapshots captured.",
        "counter",
        [(None, int(report_summary.get("forensic_snapshots", 0)))],
    )
    add_family(
        "sysadmin_config_drifts_total",
        "Total Config-Drift Gate triggers blocking auto-restart after recent config changes.",
        "counter",
        [(None, int(report_summary.get("config_drifts", 0)))],
    )
    add_family(
        "sysadmin_correlated_holds_total",
        "Total cross-domain correlation holds deferring downstream restarts.",
        "counter",
        [(None, int(report_summary.get("correlated_holds", 0)))],
    )
    add_family(
        "sysadmin_human_resolutions_total",
        "Total verified human-in-the-loop resolutions recorded via ChatOps or CLI.",
        "counter",
        [(None, int(report_summary.get("human_resolutions", 0)))],
    )
    add_family(
        "sysadmin_errors_total",
        "Total runtime errors logged to audit.jsonl.",
        "counter",
        [(None, int(report_summary.get("errors", 0)))],
    )

    mttr = report_summary.get("mttr") or {}
    if int(mttr.get("count", 0)) > 0:
        add_family(
            "sysadmin_mttr_seconds",
            "Mean/percentile time to recovery in seconds across recovered incidents.",
            "gauge",
            [
                ({"stat": "avg"}, float(mttr["avg_sec"])),
                ({"stat": "p50"}, float(mttr["p50_sec"])),
                ({"stat": "p95"}, float(mttr["p95_sec"])),
                ({"stat": "max"}, float(mttr["max_sec"])),
            ],
        )

    lat = report_summary.get("llm_latency") or {}
    if int(lat.get("count", 0)) > 0:
        add_family(
            "sysadmin_llm_latency_ms",
            "LLM IncidentDiagnoser call latency statistics in milliseconds.",
            "gauge",
            [
                ({"stat": "avg"}, float(lat["avg_ms"])),
                ({"stat": "p50"}, float(lat["p50_ms"])),
                ({"stat": "p95"}, float(lat["p95_ms"])),
                ({"stat": "max"}, float(lat["max_ms"])),
            ],
        )

    rel = report_summary.get("reliability") or {}
    if rel.get("action_success_rate") is not None:
        add_family(
            "sysadmin_action_success_rate",
            "Ratio of succeeded remediation actions (0.0 to 1.0).",
            "gauge",
            [(None, float(rel["action_success_rate"]))],
        )
    if rel.get("recovery_rate") is not None:
        add_family(
            "sysadmin_recovery_rate",
            "Ratio of post-action verifications reporting recovery (0.0 to 1.0).",
            "gauge",
            [(None, float(rel["recovery_rate"]))],
        )

    # Live operational state gauges from state.json
    targets_map = state.get("targets") if isinstance(state.get("targets"), dict) else {}
    active_halts = 0
    active_cooldowns = 0
    target_halted_samples: list[tuple[dict[str, Any] | None, int]] = []
    for raw_key, entry in sorted(targets_map.items()):
        if not isinstance(entry, dict):
            continue
        dom = str(entry.get("domain") or (raw_key.split(":", 1)[0] if ":" in raw_key else "unknown"))
        tgt = str(entry.get("target") or (raw_key.split(":", 1)[1] if ":" in raw_key else raw_key))
        halted = bool(entry.get("halted", False))
        if halted:
            active_halts += 1
        esc_until = float(entry.get("escalated_until", 0.0) or 0.0)
        if not halted and esc_until > now_ts:
            active_cooldowns += 1
        target_halted_samples.append(({"domain": dom, "target": tgt}, 1 if halted else 0))

    add_family(
        "sysadmin_active_halts",
        "Number of targets currently halted pending recovery or operator acknowledgment.",
        "gauge",
        [(None, active_halts)],
    )
    add_family(
        "sysadmin_active_cooldowns",
        "Number of non-halted targets currently in active escalation cooldown.",
        "gauge",
        [(None, active_cooldowns)],
    )
    if target_halted_samples:
        add_family(
            "sysadmin_target_halted",
            "1 if the target currently has an active escalation halt, 0 otherwise.",
            "gauge",
            target_halted_samples,
        )

    chatops_state = state.get("chatops") if isinstance(state.get("chatops"), dict) else {}
    raw_tickets = chatops_state.get("tickets") if isinstance(chatops_state.get("tickets"), dict) else {}
    if raw_tickets:
        ticket_counts: Counter[str] = Counter()
        for t in raw_tickets.values():
            if isinstance(t, dict):
                ticket_counts[str(t.get("status", "unknown"))] += 1
        add_family(
            "sysadmin_chatops_tickets",
            "Current count of persisted ChatOps escalation tickets by status.",
            "gauge",
            [({"status": st}, int(cnt)) for st, cnt in sorted(ticket_counts.items())],
        )

    return "\n".join(lines) + "\n"


def write_textfile_atomic(path: str | Path, content: str) -> bool:
    """Atomically write a `.prom` file via temp file + `os.replace()` (0644, ENOSPC-safe)."""
    out_path = Path(path).expanduser()
    tmp_path = out_path.parent / f".{out_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with tmp_path.open("w", encoding="utf-8", newline="\n") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        if os.name != "nt":
            with contextlib.suppress(OSError):
                os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, out_path)
        if os.name != "nt":
            with contextlib.suppress(OSError):
                os.chmod(out_path, 0o644)
        return True
    except OSError as e:
        log.warning("Failed to write Prometheus textfile metrics to %s: %s", out_path, e)
        with contextlib.suppress(OSError):
            if tmp_path.exists():
                tmp_path.unlink()
        return False


class PrometheusTextfileExporter:
    """Zero-port exporter writing `.prom` metrics for Prometheus `node_exporter` textfile collector."""

    def __init__(
        self,
        output_path: str | Path,
        *,
        audit_path: str | Path | None = None,
        state_store: StateStore | None = None,
        window_days: float = 0.0,
        include_simulated: bool = False,
        host: str | None = None,
        clock: Callable[[], float] | None = None,
    ):
        self.output_path = Path(output_path).expanduser()
        self.audit_path = Path(audit_path).expanduser() if audit_path is not None else None
        self.state_store = state_store
        self.window_days = max(0.0, float(window_days))
        self.include_simulated = bool(include_simulated)
        self.host = host
        self._clock = clock or time.time

    def render(self) -> str:
        summary = (
            generate_report(
                audit_path=self.audit_path,
                days=self.window_days,
                include_simulated=self.include_simulated,
            )
            if self.audit_path is not None
            else {}
        )
        state_data = self.state_store.load() if self.state_store is not None else None
        return render_prometheus_metrics(
            summary,
            state_data,
            now=self._clock(),
            host=self.host,
        )

    def export(self) -> bool:
        """Render and atomically write `.prom` metrics; never raises on I/O errors."""
        try:
            content = self.render()
        except Exception as e:
            log.warning("Failed rendering Prometheus metrics: %s", e)
            return False
        return write_textfile_atomic(self.output_path, content)
