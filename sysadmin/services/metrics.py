"""Zero-port Prometheus textfile collector exporter (`.prom` for `node_exporter`)."""
from __future__ import annotations

import logging
import socket
import time
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .. import __version__
from ..config.constants import DEFAULT_COOLDOWN
from ..shared.atomic_io import write_text_atomic
from ..shared.audit_io import list_audit_files, parse_non_negative_float
from ..storage.state import StateStore
from .report import generate_report

log = logging.getLogger(__name__)

DEFAULT_METRICS_PATH = "/var/lib/node_exporter/textfile_collector/sysadmin.prom"
DEFAULT_IDLE_REWRITE_INTERVAL = 60.0
DEFAULT_WINDOW_CACHE_TTL = 60.0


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
    cooldown: float = DEFAULT_COOLDOWN,
) -> str:
    """Render audit summary and live state.json into Prometheus textfile exposition format."""
    now_ts = time.time() if now is None else float(now)
    hostname = host or socket.gethostname()
    state = state_data if isinstance(state_data, dict) else {}
    mode = str(state.get("mode") or report_summary.get("mode_filter") or "enforce")
    window_days = parse_non_negative_float(report_summary.get("window_days")) or 0.0
    is_windowed = window_days > 0.0
    count_metric_type = "gauge" if is_windowed else "counter"
    eff_cooldown = max(0.0, float(cooldown))

    def _count_name(base: str) -> str:
        """Keep all-time counters as ``sysadmin_<base>_total`` and windowed gauges as ``sysadmin_window_<base>``."""
        return f"sysadmin_window_{base}" if is_windowed else f"sysadmin_{base}_total"

    def _count_help(all_time_help: str) -> str:
        if not is_windowed:
            return all_time_help
        return f"{all_time_help.rstrip('.')} (rolling lookback window)."

    lines: list[str] = []

    def add_family(
        name: str,
        help_text: str,
        metric_type: str,
        samples: Sequence[tuple[dict[str, Any] | None, float | int]],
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
    if is_windowed:
        add_family(
            "sysadmin_metrics_window_days",
            "Configured lookback window in days for rolling sysadmin_window_* gauge metrics.",
            "gauge",
            [(None, window_days)],
        )

    decisions = report_summary.get("decisions") or {}
    add_family(
        _count_name("decisions"),
        _count_help("Total IncidentDiagnoser decisions recorded in audit.jsonl by outcome."),
        count_metric_type,
        [
            ({"outcome": "issue_detected"}, int(decisions.get("issues_detected", 0))),
            ({"outcome": "healthy"}, int(decisions.get("healthy", 0))),
        ],
    )

    by_issue = decisions.get("by_issue_type") or {}
    if by_issue:
        add_family(
            _count_name("issues_by_type"),
            _count_help("Total detected incidents grouped by diagnosed issue_type."),
            count_metric_type,
            [({"issue_type": k}, int(v)) for k, v in sorted(by_issue.items())],
        )

    exe = report_summary.get("executed_actions") or {}
    exe_counts = exe.get("counts") or {}
    if exe_counts:
        add_family(
            _count_name("actions_executed"),
            _count_help("Total executed whitelisted remediation actions by action name."),
            count_metric_type,
            [({"action": k}, int(v)) for k, v in sorted(exe_counts.items())],
        )
    add_family(
        _count_name("actions_outcome"),
        _count_help("Total executed remediation actions by execution outcome."),
        count_metric_type,
        [
            ({"outcome": "succeeded"}, int(exe.get("succeeded", 0))),
            ({"outcome": "failed"}, int(exe.get("failed", 0))),
        ],
    )

    shadow_counts = report_summary.get("shadow_would_execute") or {}
    if shadow_counts:
        add_family(
            _count_name("shadow_actions"),
            _count_help("Total actions that would have been executed in --shadow mode."),
            count_metric_type,
            [({"action": k}, int(v)) for k, v in sorted(shadow_counts.items())],
        )

    ver = report_summary.get("verifications") or {}
    add_family(
        _count_name("verifications"),
        _count_help("Total closed-loop post-remediation verifications by recovery outcome."),
        count_metric_type,
        [
            ({"outcome": "recovered"}, int(ver.get("recovered", 0))),
            ({"outcome": "unrecovered"}, int(ver.get("unrecovered", 0))),
        ],
    )

    add_family(
        _count_name("escalations"),
        _count_help("Total escalation alerts emitted by the agent."),
        count_metric_type,
        [(None, int(report_summary.get("escalations", 0)))],
    )
    add_family(
        _count_name("llm_unavailable"),
        _count_help("Total rate-limited LLM unavailability alerts recorded."),
        count_metric_type,
        [(None, int(report_summary.get("llm_unavailable", 0)))],
    )
    add_family(
        _count_name("forensic_snapshots"),
        _count_help("Total pre-action forensic snapshots captured."),
        count_metric_type,
        [(None, int(report_summary.get("forensic_snapshots", 0)))],
    )
    add_family(
        _count_name("config_drifts"),
        _count_help("Total Config-Drift Gate triggers blocking auto-restart after recent config changes."),
        count_metric_type,
        [(None, int(report_summary.get("config_drifts", 0)))],
    )
    add_family(
        _count_name("correlated_holds"),
        _count_help("Total cross-domain correlation holds deferring downstream restarts."),
        count_metric_type,
        [(None, int(report_summary.get("correlated_holds", 0)))],
    )
    add_family(
        _count_name("human_resolutions"),
        _count_help("Total verified human-in-the-loop resolutions recorded via ChatOps or CLI."),
        count_metric_type,
        [(None, int(report_summary.get("human_resolutions", 0)))],
    )
    add_family(
        _count_name("errors"),
        _count_help("Total runtime errors logged to audit.jsonl."),
        count_metric_type,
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
    raw_targets = state.get("targets")
    targets_map: dict[str, Any] = raw_targets if isinstance(raw_targets, dict) else {}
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
        esc_until = parse_non_negative_float(entry.get("escalated_until")) or 0.0
        last_action_ts = parse_non_negative_float(entry.get("last_action_ts")) or 0.0
        in_esc_cooldown = esc_until > now_ts
        in_action_cooldown = (
            eff_cooldown > 0.0 and last_action_ts > 0.0 and (now_ts - last_action_ts) < eff_cooldown
        )
        if not halted and (in_esc_cooldown or in_action_cooldown):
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
        "Number of non-halted targets currently in active escalation or action cooldown.",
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

    raw_chatops = state.get("chatops")
    chatops_state: dict[str, Any] = raw_chatops if isinstance(raw_chatops, dict) else {}
    raw_tickets_val = chatops_state.get("tickets")
    raw_tickets: dict[str, Any] = raw_tickets_val if isinstance(raw_tickets_val, dict) else {}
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
    try:
        write_text_atomic(
            out_path,
            content,
            mode=0o644,
            fsync=True,
            newline="\n",
            restrictive_create=False,
        )
        return True
    except OSError as e:
        log.warning("Failed to write Prometheus textfile metrics to %s: %s", out_path, e)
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
        cooldown: float = DEFAULT_COOLDOWN,
        min_rewrite_interval: float = DEFAULT_IDLE_REWRITE_INTERVAL,
    ):
        self.output_path = Path(output_path).expanduser()
        self.audit_path = Path(audit_path).expanduser() if audit_path is not None else None
        self.state_store = state_store
        self.window_days = max(0.0, float(window_days))
        self.include_simulated = bool(include_simulated)
        self.host = host
        self._clock = clock or time.time
        self.cooldown = max(0.0, float(cooldown))
        self.min_rewrite_interval = max(0.0, float(min_rewrite_interval))

        self._cached_audit_sig: tuple[tuple[str, int, int, int], ...] | None = None
        self._cached_summary: dict[str, Any] = {}
        self._cached_summary_ts: float = 0.0
        self._last_written_audit_sig: tuple[tuple[str, int, int, int], ...] | None = None
        self._last_written_state_sig: tuple[int, int, int] | None = None
        self._last_write_ts: float = 0.0
        self._next_cooldown_expiry: float | None = None

    def _audit_files_signature(self) -> tuple[tuple[str, int, int, int], ...]:
        if self.audit_path is None:
            return ()
        sig: list[tuple[str, int, int, int]] = []
        for fpath in list_audit_files(self.audit_path, include_rotated=True):
            try:
                st = fpath.stat()
            except OSError:
                continue
            sig.append((str(fpath), st.st_ino, st.st_size, st.st_mtime_ns))
        return tuple(sig)

    def _state_file_signature(self) -> tuple[int, int, int] | None:
        if self.state_store is None:
            return None
        try:
            st = self.state_store.path.stat()
        except OSError:
            return None
        return (st.st_ino, st.st_size, st.st_mtime_ns)

    def _compute_next_cooldown_expiry(
        self,
        state_data: dict[str, Any] | None,
        now_ts: float,
    ) -> float | None:
        if not isinstance(state_data, dict):
            return None
        targets_map = state_data.get("targets")
        if not isinstance(targets_map, dict):
            return None
        expiries: list[float] = []
        for entry in targets_map.values():
            if not isinstance(entry, dict) or entry.get("halted"):
                continue
            esc_until = parse_non_negative_float(entry.get("escalated_until")) or 0.0
            if esc_until > now_ts:
                expiries.append(esc_until)
            last_ts = parse_non_negative_float(entry.get("last_action_ts")) or 0.0
            if self.cooldown > 0.0 and last_ts > 0.0:
                act_expiry = last_ts + self.cooldown
                if act_expiry > now_ts:
                    expiries.append(act_expiry)
        return min(expiries) if expiries else None

    def _get_report_summary(
        self,
        now_ts: float,
        audit_sig: tuple[tuple[str, int, int, int], ...],
    ) -> dict[str, Any]:
        if self.audit_path is None:
            return {}
        window_cache_fresh = (
            self.window_days <= 0.0
            or (now_ts - self._cached_summary_ts) < DEFAULT_WINDOW_CACHE_TTL
        )
        if self._cached_audit_sig == audit_sig and window_cache_fresh:
            return self._cached_summary
        now_dt = datetime.fromtimestamp(now_ts, tz=timezone.utc)
        summary = generate_report(
            audit_path=self.audit_path,
            days=self.window_days,
            include_simulated=self.include_simulated,
            now=now_dt,
        )
        self._cached_audit_sig = audit_sig
        self._cached_summary = summary
        self._cached_summary_ts = now_ts
        return summary

    def render(self) -> str:
        now_ts = float(self._clock())
        audit_sig = self._audit_files_signature()
        summary = self._get_report_summary(now_ts, audit_sig)
        state_data = self.state_store.load() if self.state_store is not None else None
        return render_prometheus_metrics(
            summary,
            state_data,
            now=now_ts,
            host=self.host,
            cooldown=self.cooldown,
        )

    def export(self, *, force: bool = False) -> bool:
        """Render and atomically write `.prom` metrics on change or periodic refresh; never raises on I/O errors."""
        try:
            now_ts = float(self._clock())
            audit_sig = self._audit_files_signature()
            state_sig = self._state_file_signature()
            due = (
                force
                or self._last_write_ts <= 0.0
                or audit_sig != self._last_written_audit_sig
                or state_sig != self._last_written_state_sig
                or (self._next_cooldown_expiry is not None and now_ts >= self._next_cooldown_expiry)
                or self.min_rewrite_interval <= 0.0
                or (now_ts - self._last_write_ts) >= self.min_rewrite_interval
            )
            if not due:
                return True
            summary = self._get_report_summary(now_ts, audit_sig)
            state_data = self.state_store.load() if self.state_store is not None else None
            content = render_prometheus_metrics(
                summary,
                state_data,
                now=now_ts,
                host=self.host,
                cooldown=self.cooldown,
            )
        except Exception as e:
            log.warning("Failed rendering Prometheus metrics: %s", e)
            return False

        ok = write_textfile_atomic(self.output_path, content)
        if ok:
            self._last_written_audit_sig = audit_sig
            self._last_written_state_sig = state_sig
            self._last_write_ts = now_ts
            self._next_cooldown_expiry = self._compute_next_cooldown_expiry(state_data, now_ts)
        return ok
