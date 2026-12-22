"""Multi-domain closed-loop orchestrator powered by single-LLM IncidentDiagnoser + deterministic PolicyEngine."""
from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Callable
from typing import Any

from .agent import IncidentDiagnoser
from .audit import AuditLogger
from .chatops import ChatOpsManager, ChatOpsOutcome, ChatOpsTicket, OperatorAction
from .config_drift import ConfigDriftGate, ConfigDriftResult
from .constants import (
    CONFIDENCE_THRESHOLD,
    DEFAULT_COOLDOWN,
    DEFAULT_ESCALATION_COOLDOWN,
    DEFAULT_ESCALATION_WEBHOOK,
    DEFAULT_ESCALATION_WINDOW,
    DEFAULT_LLM_ALERT_COOLDOWN,
    DEFAULT_LLM_FAILURE_THRESHOLD,
    DEFAULT_MAX_ESCALATION_ATTEMPTS,
    DEFAULT_POLL_INTERVAL,
    DEFAULT_POST_RESET_SLEEP,
)
from .correlation import EventCorrelator, ScheduledCandidate
from .escalation import RemediationTracker, send_escalation_alert_detailed
from .executor import SecureExecutor
from .forensics import ForensicCollector
from .metrics import PrometheusTextfileExporter
from .plugins.base import DomainPlugin, HealthCandidate, IncidentEvent
from .policy import PolicyEngine
from .signatures import ActionDecision, DiagnosisResult
from .state import StateStore, make_target_key, parse_target_key

log = logging.getLogger(__name__)

ESCALATE_ONLY_ISSUE_TYPES: frozenset[str] = frozenset(
    {
        "disk_data_growth",
        "disk_inode_exhaustion",
        "service_config_error",
    }
)

_CONFIG_ERROR_HINTS: tuple[str, ...] = (
    "configuration file",
    "bad configuration",
    "syntax error",
    "unexpected '}'",
    "test failed",
    "invalid option",
    "unknown directive",
)


def _deterministic_fallback_diagnosis(event: IncidentEvent) -> DiagnosisResult | None:
    """Strictly opt-in fallback diagnosis for unambiguous high-severity events when LLM is unreachable."""
    m = event.metrics or {}
    logs_low = (event.recent_logs or "").lower()

    if event.domain == "systemd":
        if not event.auto_remediate_allowed:
            return None
        if any(hint in logs_low for hint in _CONFIG_ERROR_HINTS):
            return DiagnosisResult(
                issue_detected=True,
                issue_type="service_config_error",
                severity="critical",
            )
        if m.get("active_state") == "failed" or m.get("crash_loop"):
            return DiagnosisResult(
                issue_detected=True,
                issue_type="service_crash",
                severity="critical",
            )
        return None

    if event.domain == "wifi":
        state = str(m.get("state", "")).lower()
        rx = float(m.get("rx_mbps", 0.0) or 0.0)
        tx = float(m.get("tx_mbps", 0.0) or 0.0)
        if state == "down":
            return DiagnosisResult(
                issue_detected=True,
                issue_type="interface_down",
                severity="critical",
            )
        if state == "up" and rx < 10.0 and tx >= 50.0:
            return DiagnosisResult(
                issue_detected=True,
                issue_type="wifi_rx_degraded",
                severity="critical",
            )
        return None

    # Disk cleanup requires disambiguating journal vs cache vs database growth — never guess without LLM.
    return None


class MultiDomainOrchestrator:
    """Polls multiple DomainPlugins and executes closed-loop, least-privilege remediation.

    Production path executes a single LLM call (`IncidentDiagnoser`) per triggered incident,
    delegates action selection + safety gating to deterministic `PolicyEngine`, persists
    cooldowns/halts to `state.json`, supports `--shadow` mode, captures pre-action forensics,
    and emits rate-limited `llm_unavailable` alerts when the LLM endpoint is down.
    """

    def __init__(
        self,
        plugins: list[DomainPlugin],
        executor: SecureExecutor,
        audit: AuditLogger,
        diagnoser: IncidentDiagnoser | Callable[..., Any] | None = None,
        policy_engine: PolicyEngine | None = None,
        wifi_agent: Callable[..., Any] | None = None,
        domain_agent: Callable[..., Any] | None = None,
        interval: float = DEFAULT_POLL_INTERVAL,
        cooldown: float = DEFAULT_COOLDOWN,
        post_reset_sleep: float = DEFAULT_POST_RESET_SLEEP,
        escalation_window: float = DEFAULT_ESCALATION_WINDOW,
        max_escalation_attempts: int = DEFAULT_MAX_ESCALATION_ATTEMPTS,
        escalation_cooldown: float = DEFAULT_ESCALATION_COOLDOWN,
        webhook_url: str = DEFAULT_ESCALATION_WEBHOOK,
        skip_verify: bool = False,
        dry_run: bool = False,
        shadow: bool = False,
        state_store: StateStore | None = None,
        halt_until_ack: bool = True,
        forensics: ForensicCollector | None = None,
        llm_failure_threshold: int = DEFAULT_LLM_FAILURE_THRESHOLD,
        llm_alert_cooldown: float = DEFAULT_LLM_ALERT_COOLDOWN,
        deterministic_fallback: bool = False,
        config_drift_gate: ConfigDriftGate | None = None,
        correlator: EventCorrelator | None = None,
        correlation_window: float = 0.0,
        enable_correlation: bool = True,
        chatops: ChatOpsManager | None = None,
        metrics_exporter: PrometheusTextfileExporter | None = None,
        clock: Callable[[], float] | None = None,
    ):
        self.plugins = {p.name: p for p in plugins}
        self.executor = executor
        self.audit = audit
        self.diagnoser = diagnoser
        self.policy_engine = policy_engine or PolicyEngine()
        # Backward-compatibility hooks for legacy callers/tests passing tuple-returning agents
        self.wifi_agent = wifi_agent
        self.domain_agent = domain_agent
        self.interval = max(0.0, float(interval))
        self.cooldown = max(0.0, float(cooldown))
        self.post_reset_sleep = max(0.0, float(post_reset_sleep))
        self.escalation_window = escalation_window
        self.max_escalation_attempts = max_escalation_attempts
        self.escalation_cooldown = escalation_cooldown
        self.webhook_url = webhook_url
        self.skip_verify = skip_verify
        self.dry_run = bool(dry_run)
        self.shadow = bool(shadow)
        self.state_store = state_store
        self.halt_until_ack = bool(halt_until_ack)
        self.forensics = forensics
        self.llm_failure_threshold = max(1, int(llm_failure_threshold))
        self.llm_alert_cooldown = max(0.0, float(llm_alert_cooldown))
        self.deterministic_fallback = bool(deterministic_fallback)
        self.config_drift_gate = config_drift_gate
        self.chatops = chatops
        self.metrics_exporter = metrics_exporter
        self.correlator = (
            correlator
            if correlator is not None
            else EventCorrelator(
                window_sec=correlation_window,
                enabled_domains=self.plugins.keys(),
                enabled=enable_correlation,
            )
        )
        self._clock = clock or time.time

        self._trackers: dict[tuple[str, str], RemediationTracker] = {}
        self._last_action_ts: dict[tuple[str, str], float] = {}
        self._consecutive_llm_failures: int = 0
        self._last_llm_alert_ts: float = 0.0
        self._running = False
        self._stop_event = threading.Event()

        if self.config_drift_gate is not None and "systemd" in self.plugins:
            systemd_plugin = self.plugins["systemd"]
            watched_svcs = sorted(getattr(systemd_plugin, "allowed_services", ()) or ())
            try:
                self.config_drift_gate.prime(watched_svcs or None)
            except Exception as e:
                log.warning("ConfigDriftGate startup prime failed (%s); continuing", e)

        if self.state_store is not None:
            self._load_persisted_state()
            self._persist_state(self._now())
        if self.metrics_exporter is not None:
            self.metrics_exporter.export()

    def _now(self) -> float:
        return float(self._clock())

    def _mode_name(self) -> str:
        if self.shadow:
            return "shadow"
        if self.dry_run:
            return "dry_run"
        return "enforce"

    def _get_tracker(self, domain: str, target: str) -> RemediationTracker:
        key = (domain, target)
        if key not in self._trackers:
            plugin = self.plugins.get(domain)
            tiers = list(plugin.remediation_tiers) if plugin is not None else []
            self._trackers[key] = RemediationTracker(
                window_seconds=self.escalation_window,
                max_attempts=self.max_escalation_attempts,
                escalation_cooldown=self.escalation_cooldown,
                tiers=tiers,
                halt_until_ack=self.halt_until_ack,
            )
        return self._trackers[key]

    def _load_persisted_state(self) -> None:
        if self.state_store is None:
            return
        data = self.state_store.load()
        targets = data.get("targets") or {}
        for raw_key, entry in targets.items():
            if not isinstance(entry, dict):
                continue
            try:
                domain, target = parse_target_key(raw_key)
            except ValueError:
                continue
            tracker = self._get_tracker(domain, target)
            tracker.load_state_dict(entry)
            last_ts = float(entry.get("last_action_ts", 0.0) or 0.0)
            if last_ts > 0.0:
                self._last_action_ts[(domain, target)] = last_ts
        if self.chatops is not None and isinstance(data.get("chatops"), dict):
            self.chatops.load_state_dict(data["chatops"])

    def _persist_state(self, now: float) -> None:
        if self.state_store is None:
            return
        existing = self.state_store.load()
        targets_map: dict[str, Any] = dict(existing.get("targets") or {})
        all_keys = set(self._trackers.keys()) | set(self._last_action_ts.keys())
        for domain, target in all_keys:
            canonical = make_target_key(domain, target)
            tracker = self._get_tracker(domain, target)
            entry = tracker.to_state_dict(now)
            entry["domain"] = domain
            entry["target"] = target
            entry["last_action_ts"] = float(self._last_action_ts.get((domain, target), 0.0))
            targets_map[canonical] = entry

        chatops_state = (
            self.chatops.to_state_dict()
            if self.chatops is not None
            else existing.get("chatops", {"telegram_offset": 0, "tickets": {}})
        )
        payload = {
            "active_plugins": sorted(self.plugins.keys()),
            "mode": self._mode_name(),
            "targets": targets_map,
            "chatops": chatops_state,
        }
        self.state_store.save(payload)

    def _sync_external_ack_if_needed(self, domain: str, target: str) -> None:
        """If `sysadmin ack` cleared a halt in state.json from another process, honor it."""
        if self.state_store is None:
            return
        tracker = self._get_tracker(domain, target)
        if not tracker.halted:
            return
        data = self.state_store.load()
        entry = (data.get("targets") or {}).get(make_target_key(domain, target))
        if isinstance(entry, dict) and not entry.get("halted", False):
            log.info("Detected external `sysadmin ack` for %s:%s; clearing in-memory halt", domain, target)
            tracker.clear_halt()

    def _is_throttled(self, domain: str, target: str, now: float) -> bool:
        self._sync_external_ack_if_needed(domain, target)
        tracker = self._get_tracker(domain, target)
        if tracker.is_escalated(now):
            if tracker.should_remind(now):
                reminder_num = tracker.reminder_count + 1
                backoff = tracker.record_reminder(now)
                reminder_reason = (
                    f"[Reminder #{reminder_num}] Target {domain}:{target} remains halted "
                    f"(next reminder in {int(backoff)}s; run `sysadmin ack {domain}:{target}` to clear): "
                    f"{tracker.halt_reason}"
                )
                log.warning("%s", reminder_reason)
                alert = send_escalation_alert_detailed(
                    iface=target,
                    reason=reminder_reason,
                    webhook_url=self.webhook_url,
                    dry_run=self.dry_run or self.shadow,
                    domain=domain,
                )
                self.audit.log_escalation(
                    iface=target,
                    reason=reminder_reason,
                    attempts=tracker.to_audit_list(now),
                    notified=alert.notified,
                    domain=domain,
                    webhook_notified=alert.webhook_notified,
                    desktop_notified=alert.desktop_notified,
                )
                self._persist_state(now)
            else:
                log.warning(
                    "Escalation halt active for %s:%s (halted=%s, next_reminder=%ds)",
                    domain,
                    target,
                    tracker.halted,
                    tracker.escalation_remaining(now),
                )
            return True

        last_ts = self._last_action_ts.get((domain, target), 0.0)
        if last_ts > 0.0 and (now - last_ts) < self.cooldown:
            remaining = int(self.cooldown - (now - last_ts))
            log.info("Cooldown active for %s:%s (%ds remaining)", domain, target, remaining)
            return True
        return False

    def _suggest_hitl_action(
        self,
        event: IncidentEvent,
        diag: DiagnosisResult | None,
    ) -> str | None:
        """Select a safe, whitelisted action to offer for human Approve & Execute (or None when unsafe)."""
        if not event.auto_remediate_allowed:
            return None
        if diag is not None and diag.issue_type in ("disk_data_growth", "disk_inode_exhaustion"):
            return None
        plugin = self.plugins.get(event.domain)
        tiers = getattr(plugin, "remediation_tiers", ()) if plugin is not None else ()
        return str(tiers[0]) if tiers else None

    def _escalate_target(
        self,
        event: IncidentEvent,
        tracker: RemediationTracker,
        esc_reason: str,
        now: float,
        incident_id: str,
        *,
        correlation_id: str | None = None,
        diag: DiagnosisResult | None = None,
        forensic_path: Any | None = None,
        proposed_action: str | None = None,
    ) -> None:
        alert = send_escalation_alert_detailed(
            iface=event.target,
            reason=esc_reason,
            webhook_url=self.webhook_url,
            dry_run=self.dry_run or self.shadow,
            domain=event.domain,
        )

        chatops_notified = False
        if self.chatops is not None and self.chatops.enabled:
            snap_ref = forensic_path
            if snap_ref is None and self.forensics is not None and diag is not None:
                snap_ref = self._capture_forensics(
                    incident_id=incident_id,
                    event=event,
                    action="escalate",
                    diag=diag,
                )
            hitl_action = (
                proposed_action
                if proposed_action is not None
                else self._suggest_hitl_action(event, diag)
            )
            chatops_res = self.chatops.notify_escalation(
                incident_id=incident_id,
                domain=event.domain,
                target=event.target,
                diagnosis=diag.model_dump() if diag is not None else {},
                proposed_action=hitl_action,
                reason=esc_reason,
                forensic_snapshot=snap_ref,
                recent_logs=event.recent_logs,
                correlation_id=correlation_id,
            )
            chatops_notified = chatops_res.notified

        self.audit.log_escalation(
            iface=event.target,
            reason=esc_reason,
            attempts=tracker.to_audit_list(now),
            notified=alert.notified or chatops_notified,
            domain=event.domain,
            webhook_notified=alert.webhook_notified or chatops_notified,
            desktop_notified=alert.desktop_notified,
            incident_id=incident_id,
            correlation_id=correlation_id,
        )
        tracker.mark_escalated(now, reason=esc_reason)
        self._persist_state(now)

    def process_chatops_action(self, op: OperatorAction) -> ChatOpsOutcome:
        """Apply a single operator ChatOps decision (from Telegram poll or Slack interaction)."""
        if self.chatops is None:
            return ChatOpsOutcome(
                ok=False,
                verb=op.verb,
                token=op.token,
                incident_id=None,
                domain=None,
                target=None,
                message="ChatOps manager is not configured.",
            )

        def _on_approve(ticket: ChatOpsTicket) -> tuple[bool, bool]:
            action_name = str(ticket.proposed_action or "")
            executed = self.executor.execute_for_target(
                action_name,
                ticket.target,
                f"[ChatOps Approved by {op.actor}] {ticket.reason}",
                incident_id=ticket.incident_id,
            )
            exec_now = self._now()
            self._last_action_ts[(ticket.domain, ticket.target)] = exec_now

            recovered = False
            plugin = self.plugins.get(ticket.domain)
            if executed and plugin is not None:
                if self.skip_verify:
                    recovered = True
                else:
                    if self.post_reset_sleep > 0 and not self._stop_event.is_set():
                        self._stop_event.wait(timeout=self.post_reset_sleep)
                    try:
                        ver = plugin.verify(ticket.target)
                        recovered = bool(ver.recovered)
                        self.audit.log_plugin_verification(
                            domain=ticket.domain,
                            target=ticket.target,
                            action=action_name,
                            recovered=recovered,
                            details=ver.details,
                            attempt=1,
                            incident_id=ticket.incident_id,
                        )
                    except Exception as e:
                        log.exception("ChatOps post-approval verify failed for %s:%s", ticket.domain, ticket.target)
                        self.audit.log_error(f"verify:{ticket.domain}", str(e), incident_id=ticket.incident_id)
                        recovered = False

            tracker = self._get_tracker(ticket.domain, ticket.target)
            if recovered:
                tracker.clear_halt()
                self.audit.log_halt_cleared(
                    ticket.domain,
                    ticket.target,
                    f"Recovered after ChatOps approval by {op.actor}",
                    incident_id=ticket.incident_id,
                )
                self.correlator.mark_root_resolved(
                    ticket.domain,
                    ticket.target,
                    exec_now,
                    correlation_id=ticket.correlation_id,
                )
            else:
                tracker.record(action_name, executed=executed, recovered=False, now=exec_now)
            return executed, recovered

        def _on_snooze(ticket: ChatOpsTicket, seconds: float) -> None:
            now = self._now()
            tracker = self._get_tracker(ticket.domain, ticket.target)
            tracker.snooze(now, seconds)
            self._last_action_ts[(ticket.domain, ticket.target)] = now

        def _on_resolve(ticket: ChatOpsTicket, reason: str) -> None:
            now = self._now()
            tracker = self._get_tracker(ticket.domain, ticket.target)
            tracker.clear_halt()
            self._last_action_ts.pop((ticket.domain, ticket.target), None)
            self.audit.log_halt_cleared(
                ticket.domain,
                ticket.target,
                f"Resolved manually by {op.actor}: {reason}",
                incident_id=ticket.incident_id,
            )
            self.correlator.mark_root_resolved(
                ticket.domain,
                ticket.target,
                now,
                correlation_id=ticket.correlation_id,
            )

        outcome = self.chatops.apply_operator_action(
            op,
            on_approve=_on_approve,
            on_snooze=_on_snooze,
            on_resolve=_on_resolve,
            audit=self.audit,
        )
        self._persist_state(self._now())
        return outcome

    def poll_chatops(self) -> list[ChatOpsOutcome]:
        """Poll outbound Telegram updates and process any authorized operator interactions."""
        if self.chatops is None or not self.chatops.telegram_enabled:
            return []
        actions = self.chatops.poll_telegram()
        outcomes = [self.process_chatops_action(op) for op in actions]
        if actions or outcomes:
            self._persist_state(self._now())
        return outcomes

    def _handle_llm_failure(
        self,
        event: IncidentEvent,
        plugin: DomainPlugin,
        tracker: RemediationTracker,
        error: Exception,
        incident_id: str,
        *,
        config_drift: ConfigDriftResult | None = None,
    ) -> tuple[DiagnosisResult, ActionDecision, str, bool] | None:
        """Track consecutive LLM errors, emit rate-limited `llm_unavailable` alert, and run opt-in fallback."""
        now = self._now()
        self._consecutive_llm_failures += 1
        err_text = str(error)
        self.audit.log_error(f"agent:{event.domain}", err_text, incident_id=incident_id)

        fallback_diag = _deterministic_fallback_diagnosis(event) if self.deterministic_fallback else None
        fallback_plan = None
        if fallback_diag is not None:
            fallback_plan = self.policy_engine.decide(
                domain=event.domain,
                target=event.target,
                diagnosis=fallback_diag,
                auto_remediate_allowed=event.auto_remediate_allowed,
                attempt_history=tracker.failed_attempts(now),
                tiers=list(plugin.remediation_tiers),
                max_attempts=self.max_escalation_attempts,
                policy_note=event.policy_note,
                config_drift=config_drift,
            )

        if self._consecutive_llm_failures >= self.llm_failure_threshold:
            cooldown_elapsed = (
                self._last_llm_alert_ts <= 0.0
                or (now - self._last_llm_alert_ts) >= self.llm_alert_cooldown
            )
            if cooldown_elapsed:
                alert_reason = (
                    f"[llm_unavailable] {self._consecutive_llm_failures} consecutive LLM failures "
                    f"(latest on {event.domain}:{event.target}): {err_text}"
                )
                alert = send_escalation_alert_detailed(
                    iface=event.target,
                    reason=alert_reason,
                    webhook_url=self.webhook_url,
                    dry_run=self.dry_run or self.shadow,
                    domain="llm",
                )
                self._last_llm_alert_ts = now
                self.audit.log_llm_unavailable(
                    domain=event.domain,
                    target=event.target,
                    consecutive_failures=self._consecutive_llm_failures,
                    error=err_text,
                    notified=alert.notified,
                    fallback_action=fallback_plan.action if fallback_plan is not None else None,
                    incident_id=incident_id,
                )

        if fallback_diag is not None and fallback_plan is not None:
            reason = f"[Deterministic Fallback - LLM unavailable] {fallback_plan.reason}"
            return fallback_diag, fallback_plan.to_action_decision(), reason, True
        return None

    def _diagnose_and_plan(
        self,
        event: IncidentEvent,
        plugin: DomainPlugin,
        tracker: RemediationTracker,
        prev_summary: str,
        *,
        config_drift: ConfigDriftResult | None = None,
    ) -> tuple[DiagnosisResult, ActionDecision, str, bool]:
        """Run single-LLM diagnosis + PolicyEngine (or legacy tuple agent if explicitly supplied).

        Returns `(diag, dec, reason, used_policy_engine)`.
        """
        if self.diagnoser is not None:
            diag = self.diagnoser(
                domain=event.domain,
                target=event.target,
                metrics=event.metrics,
                recent_logs=event.recent_logs,
                known_issues=plugin.known_issues,
            )
            if diag is None:
                raise RuntimeError("LLM returned None diagnosis")
            post_now = self._now()
            plan = self.policy_engine.decide(
                domain=event.domain,
                target=event.target,
                diagnosis=diag,
                auto_remediate_allowed=event.auto_remediate_allowed,
                attempt_history=tracker.failed_attempts(post_now),
                tiers=list(plugin.remediation_tiers),
                max_attempts=self.max_escalation_attempts,
                policy_note=event.policy_note,
                config_drift=config_drift,
            )
            return diag, plan.to_action_decision(), plan.reason, True

        if event.domain == "wifi" and self.wifi_agent is not None:
            m = event.metrics
            diag, dec, reason = self.wifi_agent(
                m["interface"],
                m["state"],
                m["rx_mbps"],
                m["tx_mbps"],
                m["signal"],
                recent_logs=event.recent_logs,
                previous_attempts=prev_summary,
            )
            return diag, dec, reason, False

        if self.domain_agent is not None:
            diag, dec, reason = self.domain_agent(
                domain=event.domain,
                target=event.target,
                metrics=event.metrics,
                recent_logs=event.recent_logs,
                known_issues=plugin.known_issues,
                previous_attempts=prev_summary,
                auto_remediate_allowed=event.auto_remediate_allowed,
            )
            return diag, dec, reason, False

        raise RuntimeError("IncidentDiagnoser is not configured")

    def _capture_forensics(
        self,
        *,
        incident_id: str,
        event: IncidentEvent,
        action: str,
        diag: DiagnosisResult,
    ) -> Any | None:
        if self.forensics is None:
            return None
        try:
            snap_path = self.forensics.capture(
                incident_id=incident_id,
                domain=event.domain,
                target=event.target,
                action=action,
                metrics=event.metrics,
                recent_logs=event.recent_logs,
                diagnosis=diag.model_dump(),
            )
            if snap_path is not None:
                self.audit.log_forensic_snapshot(
                    domain=event.domain,
                    target=event.target,
                    action=action,
                    snapshot_path=str(snap_path),
                    incident_id=incident_id,
                )
            return snap_path
        except Exception as e:
            log.warning("Forensic capture failed for %s:%s (%s); continuing", event.domain, event.target, e)
            return None

    def handle_event(
        self,
        event: IncidentEvent,
        *,
        correlation_id: str | None = None,
    ) -> str:
        plugin = self.plugins[event.domain]
        key = (event.domain, event.target)
        tracker = self._get_tracker(event.domain, event.target)
        now = self._now()

        if self._is_throttled(event.domain, event.target, now):
            return "throttled"

        incident_id = str(uuid.uuid4())
        prev_summary = tracker.summary(now)
        if event.policy_note:
            prev_summary = f"{prev_summary} | POLICY: {event.policy_note}"

        config_drift: ConfigDriftResult | None = None
        if event.domain == "systemd" and self.config_drift_gate is not None:
            try:
                config_drift = self.config_drift_gate.check(event.target)
                if config_drift.drifted:
                    log.warning(
                        "Config-Drift Gate triggered for %s:%s — %s",
                        event.domain,
                        event.target,
                        config_drift.summary(),
                    )
                    self.audit.log_config_drift(
                        domain=event.domain,
                        target=event.target,
                        changed_files=[f.to_dict() for f in config_drift.changed_files],
                        window_sec=config_drift.window_sec,
                        incident_id=incident_id,
                    )
            except Exception as e:
                log.warning("ConfigDriftGate check failed for %s:%s (%s); continuing", event.domain, event.target, e)
                config_drift = None

        llm_latency_ms: float | None = None
        diag_start = time.perf_counter()
        try:
            diag, dec, reason, used_policy = self._diagnose_and_plan(
                event=event,
                plugin=plugin,
                tracker=tracker,
                prev_summary=prev_summary,
                config_drift=config_drift,
            )
            llm_latency_ms = round((time.perf_counter() - diag_start) * 1000.0, 2)
            self._consecutive_llm_failures = 0
        except Exception as e:
            log.exception("Agent failed during %s:%s diagnosis", event.domain, event.target)
            fallback_result = self._handle_llm_failure(
                event,
                plugin,
                tracker,
                e,
                incident_id,
                config_drift=config_drift,
            )
            if fallback_result is None:
                return "llm_failed"
            diag, dec, reason, used_policy = fallback_result

        post_llm_now = self._now()
        self.audit.log_decision(
            diag.model_dump(),
            dec.model_dump(),
            reason,
            metrics=event.metrics,
            recent_logs=event.recent_logs,
            previous_attempts=prev_summary,
            domain=event.domain,
            target=event.target,
            incident_id=incident_id,
            llm_latency_ms=llm_latency_ms,
            correlation_id=correlation_id,
        )

        # 1. Healthy diagnosis: clear transient counter and return
        if not diag.issue_detected:
            log.info("Diagnosis healthy for %s:%s; no action needed", event.domain, event.target)
            plugin.reset_target(event.target)
            return "healthy"

        # 2. Deterministic safety gates MUST run before `dec.action == "none"` or confidence checks
        force_escalate_by_issue = diag.issue_type in ESCALATE_ONLY_ISSUE_TYPES
        force_escalate_by_drift = bool(
            event.domain == "systemd" and config_drift is not None and config_drift.drifted
        )
        if not event.auto_remediate_allowed or force_escalate_by_issue or force_escalate_by_drift:
            if used_policy:
                esc_reason = reason
            elif force_escalate_by_drift and config_drift is not None:
                esc_reason = (
                    f"[Config-Drift Gate] {event.domain}:{event.target} "
                    f"({diag.issue_type}/{diag.severity}): {config_drift.summary()} — "
                    "blocking auto-restart as likely config/deployment regression"
                )
            else:
                policy_tag = (
                    "[Hybrid Policy - Monitor Only]"
                    if not event.auto_remediate_allowed
                    else f"[Issue Policy - {diag.issue_type}]"
                )
                esc_reason = (
                    f"{policy_tag} {event.domain}:{event.target} "
                    f"({diag.issue_type}/{diag.severity}): {reason}"
                )
            if self.shadow:
                log.info("[SHADOW] Would have escalated %s:%s: %s", event.domain, event.target, esc_reason)
                self.audit.log_shadow_action(
                    domain=event.domain,
                    target=event.target,
                    action="escalate",
                    reason=esc_reason,
                    incident_id=incident_id,
                    correlation_id=correlation_id,
                )
                self._last_action_ts[key] = post_llm_now
                self._persist_state(post_llm_now)
                plugin.reset_target(event.target)
                return "shadow"

            log.warning("Escalating %s:%s: %s", event.domain, event.target, esc_reason)
            self._escalate_target(
                event,
                tracker,
                esc_reason,
                post_llm_now,
                incident_id,
                correlation_id=correlation_id,
                diag=diag,
            )
            plugin.reset_target(event.target)
            return "escalated"

        # 3. Confirmed issue on auto-remediable target, but action is none or low confidence:
        #    apply cooldown & track attempt to prevent infinite LLM burn loops.
        if dec.action == "none" or dec.confidence <= CONFIDENCE_THRESHOLD:
            log.warning(
                "No action executed for %s:%s despite issue_detected=True (action=%s, confidence=%.2f); applying cooldown",
                event.domain,
                event.target,
                dec.action,
                dec.confidence,
            )
            tracker.record(dec.action, executed=False, recovered=False, now=post_llm_now)
            self._last_action_ts[key] = post_llm_now
            self._persist_state(post_llm_now)
            plugin.reset_target(event.target)
            if not self.shadow and tracker.should_escalate(post_llm_now):
                esc_reason = (
                    f"Repeated undecided/low-confidence diagnoses for {event.domain}:{event.target} "
                    f"({diag.issue_type}, last action={dec.action}, confidence={dec.confidence:.2f})"
                )
                log.error("Escalating %s:%s: %s", event.domain, event.target, esc_reason)
                self._escalate_target(
                    event,
                    tracker,
                    esc_reason,
                    post_llm_now,
                    incident_id,
                    correlation_id=correlation_id,
                    diag=diag,
                )
                return "escalated"
            return "no_action"

        resolved_action = dec.action if used_policy else tracker.resolve_action(dec.action, post_llm_now)
        if resolved_action == "escalate":
            if self.shadow:
                log.info("[SHADOW] Would have escalated %s:%s: %s", event.domain, event.target, reason)
                self.audit.log_shadow_action(
                    domain=event.domain,
                    target=event.target,
                    action="escalate",
                    reason=reason,
                    incident_id=incident_id,
                    correlation_id=correlation_id,
                )
                self._last_action_ts[key] = post_llm_now
                self._persist_state(post_llm_now)
                plugin.reset_target(event.target)
                return "shadow"

            log.error("Escalating %s:%s: %s", event.domain, event.target, reason)
            self._escalate_target(
                event,
                tracker,
                reason,
                post_llm_now,
                incident_id,
                correlation_id=correlation_id,
                diag=diag,
            )
            plugin.reset_target(event.target)
            return "escalated"

        # 4. Shadow Mode: log what WOULD have been executed without calling SecureExecutor / sudo
        if self.shadow:
            log.info(
                "[SHADOW] Would have executed %s action '%s' on '%s' (confidence=%.2f)",
                event.domain,
                resolved_action,
                event.target,
                dec.confidence,
            )
            self.audit.log_shadow_action(
                domain=event.domain,
                target=event.target,
                action=resolved_action,
                reason=reason,
                incident_id=incident_id,
                correlation_id=correlation_id,
            )
            self._last_action_ts[key] = post_llm_now
            self._persist_state(post_llm_now)
            plugin.reset_target(event.target)
            return "shadow"

        # 5. Pre-action forensic snapshot (fast, bounded, ENOSPC-safe — never blocks remediation)
        snap_path = self._capture_forensics(
            incident_id=incident_id,
            event=event,
            action=resolved_action,
            diag=diag,
        )

        log.info(
            "Executing %s action '%s' on '%s' (confidence=%.2f)",
            event.domain,
            resolved_action,
            event.target,
            dec.confidence,
        )
        executed = self.executor.execute_for_target(
            resolved_action,
            event.target,
            reason,
            incident_id=incident_id,
        )
        exec_result = self.executor.last_result
        post_exec_now = self._now()
        self._last_action_ts[key] = post_exec_now
        plugin.reset_target(event.target)

        if not executed and exec_result is not None and exec_result.permission_denied:
            tracker.record(
                resolved_action,
                executed=False,
                recovered=False,
                now=post_exec_now,
                permission_error=True,
            )
            esc_reason = (
                f"[Sudoers Permission Error] '{resolved_action}' denied for {event.domain}:{event.target}: "
                f"{exec_result.stderr}"
            )
            log.error("Escalating %s:%s: %s", event.domain, event.target, esc_reason)
            self._escalate_target(
                event,
                tracker,
                esc_reason,
                post_exec_now,
                incident_id,
                correlation_id=correlation_id,
                diag=diag,
                forensic_path=snap_path,
                proposed_action="",
            )
            return "escalated"

        if executed and self.post_reset_sleep > 0 and not self._stop_event.is_set():
            self._stop_event.wait(timeout=self.post_reset_sleep)

        if self.skip_verify:
            tracker.record(resolved_action, executed=executed, recovered=executed, now=post_exec_now)
            self._persist_state(post_exec_now)
            return "recovered" if executed else "unrecovered"

        ver = None
        if executed:
            try:
                ver = plugin.verify(event.target)
            except Exception as e:
                log.exception("Verification failed for %s:%s", event.domain, event.target)
                self.audit.log_error(f"verify:{event.domain}", str(e), incident_id=incident_id)
                ver = None

        recovered = bool(ver.recovered) if ver is not None else False
        verify_now = self._now()
        attempt_num = len(tracker.failed_attempts(verify_now)) + 1
        tracker.record(resolved_action, executed=executed, recovered=recovered, now=verify_now)
        self._persist_state(verify_now)

        if ver is not None:
            if event.domain == "wifi" and {"state", "rx_mbps", "tx_mbps", "signal", "ping_ok"} <= set(ver.details):
                self.audit.log_verification(
                    action=resolved_action,
                    recovered=ver.recovered,
                    state=ver.details["state"],
                    rx_mbps=ver.details["rx_mbps"],
                    tx_mbps=ver.details["tx_mbps"],
                    signal=ver.details["signal"],
                    ping_ok=ver.details["ping_ok"],
                    attempt=attempt_num,
                    incident_id=incident_id,
                    domain="wifi",
                    target=event.target,
                )
            else:
                self.audit.log_plugin_verification(
                    domain=event.domain,
                    target=event.target,
                    action=resolved_action,
                    recovered=ver.recovered,
                    details=ver.details,
                    attempt=attempt_num,
                    incident_id=incident_id,
                )

        if tracker.should_escalate(verify_now):
            esc_now = self._now()
            esc_reason = (
                f"Exhausted {self.max_escalation_attempts} unrecovered remediation attempts "
                f"for {event.domain}:{event.target}"
            )
            self._escalate_target(
                event,
                tracker,
                esc_reason,
                esc_now,
                incident_id,
                correlation_id=correlation_id,
                diag=diag,
                forensic_path=snap_path,
                proposed_action=resolved_action,
            )
            return "escalated"

        return "recovered" if recovered else "unrecovered"

    def _check_halted_targets_recovered(
        self,
        plugin: DomainPlugin,
        unhealthy_targets: set[str],
    ) -> None:
        """Auto-clear escalation halt when a previously halted target is observed healthy."""
        for (domain, target), tracker in list(self._trackers.items()):
            if domain != plugin.name or not tracker.halted:
                continue
            if target in unhealthy_targets:
                continue
            try:
                ver = plugin.verify(target)
            except Exception:
                continue
            if ver.recovered:
                log.info("Halted target %s:%s observed healthy; clearing escalation halt", domain, target)
                tracker.clear_halt()
                self._last_action_ts.pop((domain, target), None)
                self.audit.log_halt_cleared(domain, target, "Observed healthy during poll cycle")
                now = self._now()
                self.correlator.mark_root_resolved(domain, target, now)
                self._persist_state(now)

    def _collect_and_handle(self, scheduled: ScheduledCandidate) -> tuple[bool, str]:
        """Gate throttling, lazily collect context, and handle a single scheduled candidate.

        Returns `(handled_flag, outcome_status)`.
        """
        candidate = scheduled.candidate
        plugin = self.plugins[candidate.domain]
        if self._is_throttled(candidate.domain, candidate.target, self._now()):
            return False, "throttled"
        try:
            event = plugin.collect_context(candidate)
        except Exception as e:
            log.exception(
                "Plugin '%s' failed collecting context for %s",
                plugin.name,
                candidate.target,
            )
            self.audit.log_error(f"collect:{plugin.name}", str(e))
            return False, "collect_error"

        outcome = self.handle_event(event, correlation_id=scheduled.correlation_id)
        return True, outcome

    def run_once(self) -> int:
        handled = 0
        # Step 0: Process any pending two-way ChatOps operator actions (Approve / Snooze / Resolve)
        if not self._stop_event.is_set() and self.chatops is not None:
            try:
                self.poll_chatops()
            except Exception as e:
                log.warning("ChatOps poll failed (%s); continuing monitoring cycle", e)

        all_candidates: list[HealthCandidate] = []
        polled_ok_domains: set[str] = set()

        # Step 1: Cheap check_health() across ALL plugins first so cross-domain correlation sees every domain
        for plugin in self.plugins.values():
            if self._stop_event.is_set():
                break
            try:
                candidates: list[HealthCandidate] = plugin.check_health()
            except Exception as e:
                log.exception("Plugin '%s' failed during health check", plugin.name)
                self.audit.log_error(f"poll:{plugin.name}", str(e))
                continue

            polled_ok_domains.add(plugin.name)
            unhealthy_targets = {c.target for c in candidates}
            self._check_halted_targets_recovered(plugin, unhealthy_targets)

            # Sync external acks for halted root-cause targets before checking root-cause health
            halted_targets: set[str] = set()
            for (dom, tgt), tracker in list(self._trackers.items()):
                if dom != plugin.name:
                    continue
                self._sync_external_ack_if_needed(dom, tgt)
                if tracker.halted:
                    halted_targets.add(tgt)

            self.correlator.sync_root_health(plugin.name, unhealthy_targets, halted_targets, self._now())
            all_candidates.extend(candidates)

        if self._stop_event.is_set():
            return handled

        # Step 2: Partition into causal Phase A (root-cause / independent: disk -> wifi) and Phase B (downstream: systemd)
        phase_a, phase_b_raw = self.correlator.partition_and_prioritize(all_candidates, self._now())

        # Step 3: Phase A — Remediate root-cause & independent domains first
        for scheduled in phase_a:
            if self._stop_event.is_set():
                break
            cand = scheduled.candidate
            did_handle, outcome = self._collect_and_handle(scheduled)
            if did_handle:
                handled += 1

            now = self._now()
            if self.correlator.is_root_cause_domain(cand.domain):
                if outcome in ("recovered", "healthy"):
                    self.correlator.mark_root_resolved(
                        cand.domain,
                        cand.target,
                        now,
                        correlation_id=scheduled.correlation_id,
                    )
                else:
                    self.correlator.mark_root_active(
                        cand.domain,
                        cand.target,
                        now,
                        reason=outcome,
                        correlation_id=scheduled.correlation_id,
                    )

        if self._stop_event.is_set():
            return handled

        # Step 4: Phase B — Evaluate downstream candidates (hold while root cause active, or buffer in window)
        ready_b, held_b, buffering_b = self.correlator.evaluate_downstream(
            phase_b_raw,
            self._now(),
            polled_healthy_domains=polled_ok_domains,
        )

        for pending in buffering_b:
            log.debug(
                "Buffering downstream %s:%s inside %.1fs correlation window",
                pending.candidate.domain,
                pending.candidate.target,
                self.correlator.window_sec,
            )

        for held in held_b:
            cand = held.candidate
            if self._is_throttled(cand.domain, cand.target, self._now()):
                continue
            log.warning("%s", held.reason)
            if held.should_audit:
                self.audit.log_correlated_hold(
                    domain=cand.domain,
                    target=cand.target,
                    held_by=list(held.held_by),
                    reason=held.reason,
                    incident_id=str(uuid.uuid4()),
                    correlation_id=held.correlation_id,
                )

        for scheduled in ready_b:
            if self._stop_event.is_set():
                break
            did_handle, _outcome = self._collect_and_handle(scheduled)
            if did_handle:
                handled += 1

        if self.metrics_exporter is not None:
            self.metrics_exporter.export()

        return handled

    def run_loop(self, max_cycles: int = 0) -> None:
        self._running = True
        self._stop_event.clear()
        cycles = 0
        log.info(
            "Starting multi-domain monitor for plugins=%s (mode=%s, interval=%.1fs)",
            list(self.plugins.keys()),
            self._mode_name(),
            self.interval,
        )
        while self._running and not self._stop_event.is_set():
            self.run_once()
            cycles += 1
            if max_cycles > 0 and cycles >= max_cycles:
                log.info("Reached max_cycles=%d, stopping multi-domain monitor", max_cycles)
                break
            if self._running and self.interval > 0:
                self._stop_event.wait(timeout=self.interval)

    def stop(self) -> None:
        self._running = False
        self._stop_event.set()
