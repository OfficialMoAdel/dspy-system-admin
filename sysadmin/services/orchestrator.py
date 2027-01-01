"""Multi-domain closed-loop orchestrator powered by single-LLM IncidentDiagnoser + deterministic PolicyEngine."""
from __future__ import annotations

import logging
import os
import socket
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..clients.chatops import ChatOpsOutcome, OperatorAction
from ..clients.executor import SecureExecutor
from ..clients.notifier import EscalationNotifier
from ..config.constants import (
    CONFIDENCE_THRESHOLD,
    DEFAULT_COOLDOWN,
    DEFAULT_ESCALATION_COOLDOWN,
    DEFAULT_ESCALATION_WEBHOOK,
    DEFAULT_ESCALATION_WINDOW,
    DEFAULT_LLM_ALERT_COOLDOWN,
    DEFAULT_LLM_BACKOFF_BASE,
    DEFAULT_LLM_BACKOFF_MAX,
    DEFAULT_LLM_FAILURE_THRESHOLD,
    DEFAULT_MAX_ESCALATION_ATTEMPTS,
    DEFAULT_POLL_INTERVAL,
    DEFAULT_POST_RESET_SLEEP,
)
from ..plugins.base import DomainPlugin, HealthCandidate, IncidentEvent, PluginVerification
from ..storage.audit import AuditLogger
from ..storage.forensics import ForensicCollector
from ..storage.state import StateStore
from .agent import IncidentDiagnoser
from .chatops_bridge import ChatOpsActionBridge
from .chatops_service import ChatOpsManager
from .config_drift import ConfigDriftGate, ConfigDriftResult
from .correlation import EventCorrelator, ScheduledCandidate
from .escalation import RemediationTracker
from .fallback import FallbackDiagnoser, LlmHealthGuard
from .metrics import PrometheusTextfileExporter
from .policy import (
    DOMAIN_ISSUE_TO_ACTION,
    PolicyEngine,
    format_config_drift_escalation_reason,
)
from .signatures import ActionDecision, DiagnosisResult
from .target_state import OrchestratorRuntimeConfig, TargetStateCoordinator

log = logging.getLogger(__name__)

DEFAULT_WATCHDOG_SLICE_SEC = 5.0


def sd_notify(state: str, *, socket_path: str | None = None) -> bool:
    """Send a zero-dependency ``sd_notify`` datagram (e.g. ``READY=1``, ``WATCHDOG=1``) to ``NOTIFY_SOCKET``.

    Returns ``True`` when a datagram was sent, or ``False`` when ``NOTIFY_SOCKET`` is unset,
    ``AF_UNIX`` is unavailable, or the send fails (never raises).
    """
    addr = (socket_path if socket_path is not None else os.environ.get("NOTIFY_SOCKET", "")).strip()
    if not addr or not state or not hasattr(socket, "AF_UNIX"):
        return False
    target: str = "\0" + addr[1:] if addr.startswith("@") else addr
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
            sock.sendto(state.encode("utf-8"), target)
        return True
    except OSError as exc:
        log.debug("sd_notify(%r) failed on %s: %s", state, addr, exc)
        return False

ESCALATE_ONLY_ISSUE_TYPES: frozenset[str] = frozenset(
    issue_type
    for domain_map in DOMAIN_ISSUE_TO_ACTION.values()
    for issue_type, action in domain_map.items()
    if action is None
)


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
        llm_backoff_base: float = DEFAULT_LLM_BACKOFF_BASE,
        llm_backoff_max: float = DEFAULT_LLM_BACKOFF_MAX,
        deterministic_fallback: bool = False,
        config_drift_gate: ConfigDriftGate | None = None,
        correlator: EventCorrelator | None = None,
        correlation_window: float = 0.0,
        enable_correlation: bool = True,
        chatops: ChatOpsManager | None = None,
        metrics_exporter: PrometheusTextfileExporter | None = None,
        clock: Callable[[], float] | None = None,
        runtime_config: OrchestratorRuntimeConfig | None = None,
        notifier: EscalationNotifier | None = None,
        sd_notify_fn: Callable[[str], bool] | None = None,
        watchdog_slice_sec: float = DEFAULT_WATCHDOG_SLICE_SEC,
    ) -> None:
        cfg = runtime_config or OrchestratorRuntimeConfig(
            interval=max(0.0, float(interval)),
            cooldown=max(0.0, float(cooldown)),
            post_reset_sleep=max(0.0, float(post_reset_sleep)),
            escalation_window=escalation_window,
            max_escalation_attempts=max_escalation_attempts,
            escalation_cooldown=escalation_cooldown,
            webhook_url=webhook_url,
            skip_verify=skip_verify,
            dry_run=bool(dry_run),
            shadow=bool(shadow),
            halt_until_ack=bool(halt_until_ack),
            llm_failure_threshold=max(1, int(llm_failure_threshold)),
            llm_alert_cooldown=max(0.0, float(llm_alert_cooldown)),
            llm_backoff_base=max(0.0, float(llm_backoff_base)),
            llm_backoff_max=max(0.0, float(llm_backoff_max)),
            deterministic_fallback=bool(deterministic_fallback),
            correlation_window=correlation_window,
            enable_correlation=enable_correlation,
        )
        self.runtime_config = cfg
        self.plugins = {p.name: p for p in plugins}
        self.executor = executor
        self.audit = audit
        self.diagnoser = diagnoser
        self.policy_engine = policy_engine or PolicyEngine()
        # Backward-compatibility hooks for legacy callers/tests passing tuple-returning agents
        self.wifi_agent = wifi_agent
        self.domain_agent = domain_agent
        self.interval = cfg.interval
        self.cooldown = cfg.cooldown
        self.post_reset_sleep = cfg.post_reset_sleep
        self.escalation_window = cfg.escalation_window
        self.max_escalation_attempts = cfg.max_escalation_attempts
        self.escalation_cooldown = cfg.escalation_cooldown
        self.webhook_url = cfg.webhook_url
        self.skip_verify = cfg.skip_verify
        self.dry_run = cfg.dry_run
        self.shadow = cfg.shadow
        self.state_store = state_store
        self.halt_until_ack = cfg.halt_until_ack
        self.forensics = forensics
        self.llm_failure_threshold = cfg.llm_failure_threshold
        self.llm_alert_cooldown = cfg.llm_alert_cooldown
        self.deterministic_fallback = cfg.deterministic_fallback
        self.config_drift_gate = config_drift_gate
        self.chatops = chatops
        self.metrics_exporter = metrics_exporter
        self.correlator = (
            correlator
            if correlator is not None
            else EventCorrelator(
                window_sec=cfg.correlation_window,
                enabled_domains=self.plugins.keys(),
                enabled=cfg.enable_correlation,
            )
        )
        self._clock = clock or time.time
        self.notifier = notifier or EscalationNotifier(
            webhook_url=cfg.webhook_url,
            dry_run=cfg.dry_run or cfg.shadow,
        )

        self._state_coordinator = TargetStateCoordinator(
            plugins=self.plugins,
            audit=self.audit,
            correlator=self.correlator,
            runtime_config=cfg,
            clock=self._now,
            notifier=self.notifier,
            state_store=self.state_store,
            chatops=self.chatops,
        )
        self._llm_health_guard = LlmHealthGuard(
            audit=self.audit,
            policy_engine=self.policy_engine,
            runtime_config=cfg,
            clock=self._now,
            notifier=self.notifier,
            fallback_diagnoser=FallbackDiagnoser(),
        )
        self._running = False
        self._stop_event = threading.Event()
        self._sd_notify_fn = sd_notify_fn
        self._watchdog_slice_sec = max(0.05, float(watchdog_slice_sec))
        self._chatops_bridge = ChatOpsActionBridge(
            chatops=self.chatops,
            plugins=self.plugins,
            executor=self.executor,
            audit=self.audit,
            correlator=self.correlator,
            state_coordinator=self._state_coordinator,
            runtime_config=cfg,
            stop_event=self._stop_event,
            clock=self._now,
            watchdog_ping=self._ping_watchdog,
            watchdog_enabled=self._sd_notify_enabled,
            sleep_fn=self._sleep_with_watchdog,
        )

        if self.config_drift_gate is not None and "systemd" in self.plugins:
            systemd_plugin = self.plugins["systemd"]
            allowed_svcs = set(getattr(systemd_plugin, "allowed_services", ()) or ())
            custom_svcs = set(getattr(self.config_drift_gate, "custom_services", ()) or ())
            watched_svcs = sorted(allowed_svcs | custom_svcs)
            try:
                self.config_drift_gate.prime(watched_svcs or None)
            except Exception as e:
                log.warning("ConfigDriftGate startup prime failed (%s); continuing", e)

        if self.state_store is not None:
            self._state_coordinator.load()
            self._state_coordinator.persist(self._now())
        if self.metrics_exporter is not None:
            self.metrics_exporter.export()

    def _now(self) -> float:
        return float(self._clock())

    def _sd_notify_enabled(self) -> bool:
        return self._sd_notify_fn is not None or bool(os.environ.get("NOTIFY_SOCKET", "").strip())

    def _notify_systemd(self, state: str) -> bool:
        if self._sd_notify_fn is not None:
            try:
                return bool(self._sd_notify_fn(state))
            except Exception as exc:
                log.debug("Custom sd_notify(%r) callback failed: %s", state, exc)
                return False
        return sd_notify(state)

    def _ping_watchdog(self) -> None:
        if self._sd_notify_enabled():
            self._notify_systemd("WATCHDOG=1")

    def _sleep_with_watchdog(self, seconds: float) -> None:
        total = max(0.0, float(seconds))
        if total <= 0.0 or self._stop_event.is_set():
            return
        if not self._sd_notify_enabled() or total <= self._watchdog_slice_sec:
            self._stop_event.wait(timeout=total)
            if not self._stop_event.is_set():
                self._ping_watchdog()
            return
        deadline = time.monotonic() + total
        while not self._stop_event.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                break
            self._stop_event.wait(timeout=min(self._watchdog_slice_sec, remaining))
            if not self._stop_event.is_set():
                self._ping_watchdog()

    def _get_tracker(self, domain: str, target: str) -> RemediationTracker:
        return self._state_coordinator.get_tracker(domain, target)

    def _persist_state(self, now: float) -> None:
        self._state_coordinator.persist(now)

    def _is_throttled(self, domain: str, target: str, now: float) -> bool:
        return self._state_coordinator.is_throttled(domain, target, now)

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
        forensic_path: Path | str | dict[str, Any] | None = None,
        proposed_action: str | None = None,
    ) -> None:
        alert = self.notifier.send_detailed(
            iface=event.target,
            reason=esc_reason,
            dry_run=self.dry_run or self.shadow,
            domain=event.domain,
        )
        chatops_notified = self._chatops_bridge.notify_escalation(
            event=event,
            esc_reason=esc_reason,
            incident_id=incident_id,
            correlation_id=correlation_id,
            diag=diag,
            forensic_path=forensic_path,
            proposed_action=proposed_action,
            capture_forensics_fn=self._capture_forensics if self.forensics is not None else None,
        )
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
        return self._chatops_bridge.process_action(op)

    def poll_chatops(self) -> list[ChatOpsOutcome]:
        """Poll outbound Telegram updates and process any authorized operator interactions."""
        return self._chatops_bridge.poll()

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
    ) -> Path | None:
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

    def _check_config_drift(self, event: IncidentEvent, incident_id: str) -> ConfigDriftResult | None:
        if event.domain != "systemd" or self.config_drift_gate is None:
            return None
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
            return config_drift
        except Exception as e:
            log.warning("ConfigDriftGate check failed for %s:%s (%s); continuing", event.domain, event.target, e)
            return None

    def _record_shadow_action(
        self,
        *,
        event: IncidentEvent,
        plugin: DomainPlugin,
        action: str,
        reason: str,
        now: float,
        incident_id: str,
        correlation_id: str | None,
        log_msg: str,
        log_args: tuple[Any, ...],
    ) -> str:
        log.info(log_msg, *log_args)
        self.audit.log_shadow_action(
            domain=event.domain,
            target=event.target,
            action=action,
            reason=reason,
            incident_id=incident_id,
            correlation_id=correlation_id,
        )
        self._state_coordinator.record_action(event.domain, event.target, now)
        self._persist_state(now)
        plugin.reset_target(event.target)
        return "shadow"

    def _audit_verification(
        self,
        *,
        event: IncidentEvent,
        action: str,
        ver: PluginVerification,
        attempt_num: int,
        incident_id: str,
    ) -> None:
        if event.domain == "wifi" and {"state", "rx_mbps", "tx_mbps", "signal", "ping_ok"} <= set(ver.details):
            self.audit.log_verification(
                action=action,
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
            return
        self.audit.log_plugin_verification(
            domain=event.domain,
            target=event.target,
            action=action,
            recovered=ver.recovered,
            details=ver.details,
            attempt=attempt_num,
            incident_id=incident_id,
        )

    def _execute_and_verify(
        self,
        *,
        event: IncidentEvent,
        plugin: DomainPlugin,
        tracker: RemediationTracker,
        diag: DiagnosisResult,
        dec: ActionDecision,
        resolved_action: str,
        reason: str,
        incident_id: str,
        correlation_id: str | None,
    ) -> str:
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
        self._ping_watchdog()
        exec_kwargs: dict[str, Any] = {"incident_id": incident_id}
        if self._sd_notify_enabled():
            exec_kwargs["heartbeat_cb"] = self._ping_watchdog
        exec_result = self.executor.execute_detailed(
            resolved_action,
            event.target,
            reason,
            **exec_kwargs,
        )
        self._ping_watchdog()
        executed = exec_result.success
        post_exec_now = self._now()
        self._state_coordinator.record_action(event.domain, event.target, post_exec_now)
        plugin.reset_target(event.target)

        if not executed and exec_result.permission_denied:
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
            self._sleep_with_watchdog(self.post_reset_sleep)

        if self.skip_verify:
            tracker.record(resolved_action, executed=executed, recovered=executed, now=post_exec_now)
            self._persist_state(post_exec_now)
            if not executed and tracker.should_escalate(post_exec_now):
                esc_now = self._now()
                esc_reason = (
                    f"Exhausted {self.max_escalation_attempts} failed remediation attempts "
                    f"for {event.domain}:{event.target} (--skip-verify)"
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
            return "recovered" if executed else "unrecovered"

        ver = None
        if executed:
            try:
                ver = plugin.verify(event.target)
            except Exception as e:
                log.exception("Verification failed for %s:%s", event.domain, event.target)
                self.audit.log_error(
                    f"verify:{event.domain}",
                    str(e),
                    domain=event.domain,
                    target=event.target,
                    incident_id=incident_id,
                )
                ver = None
            finally:
                self._ping_watchdog()

        recovered = bool(ver.recovered) if ver is not None else False
        verify_now = self._now()
        attempt_num = len(tracker.failed_attempts(verify_now)) + 1
        tracker.record(resolved_action, executed=executed, recovered=recovered, now=verify_now)
        self._persist_state(verify_now)

        if ver is not None:
            self._audit_verification(
                event=event,
                action=resolved_action,
                ver=ver,
                attempt_num=attempt_num,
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

    def _build_safety_gate_escalation_reason(
        self,
        *,
        event: IncidentEvent,
        diag: DiagnosisResult,
        reason: str,
        used_policy: bool,
        config_drift: ConfigDriftResult | None,
        force_escalate_by_drift: bool,
    ) -> str:
        if used_policy:
            return reason
        if force_escalate_by_drift and config_drift is not None:
            return format_config_drift_escalation_reason(
                domain=event.domain,
                target=event.target,
                issue_type=diag.issue_type,
                severity=diag.severity,
                drift_detail=config_drift.summary(),
            )
        policy_tag = (
            "[Hybrid Policy - Monitor Only]"
            if not event.auto_remediate_allowed
            else f"[Issue Policy - {diag.issue_type}]"
        )
        return f"{policy_tag} {event.domain}:{event.target} ({diag.issue_type}/{diag.severity}): {reason}"

    def _escalate_or_shadow(
        self,
        *,
        event: IncidentEvent,
        plugin: DomainPlugin,
        tracker: RemediationTracker,
        diag: DiagnosisResult,
        reason: str,
        now: float,
        incident_id: str,
        correlation_id: str | None,
        error_level: bool = False,
    ) -> str:
        if self.shadow:
            return self._record_shadow_action(
                event=event, plugin=plugin, action="escalate", reason=reason, now=now,
                incident_id=incident_id, correlation_id=correlation_id,
                log_msg="[SHADOW] Would have escalated %s:%s: %s",
                log_args=(event.domain, event.target, reason),
            )
        if error_level:
            log.error("Escalating %s:%s: %s", event.domain, event.target, reason)
        else:
            log.warning("Escalating %s:%s: %s", event.domain, event.target, reason)
        self._escalate_target(
            event, tracker, reason, now, incident_id, correlation_id=correlation_id, diag=diag
        )
        plugin.reset_target(event.target)
        return "escalated"

    def _handle_undecided_diagnosis(
        self,
        *,
        event: IncidentEvent,
        plugin: DomainPlugin,
        tracker: RemediationTracker,
        diag: DiagnosisResult,
        dec: ActionDecision,
        now: float,
        incident_id: str,
        correlation_id: str | None,
    ) -> str:
        log.warning(
            "No action executed for %s:%s despite issue_detected=True (action=%s, confidence=%.2f); applying cooldown",
            event.domain, event.target, dec.action, dec.confidence,
        )
        tracker.record(dec.action, executed=False, recovered=False, now=now)
        self._state_coordinator.record_action(event.domain, event.target, now)
        self._persist_state(now)
        plugin.reset_target(event.target)
        if not self.shadow and tracker.should_escalate(now):
            esc_reason = (
                f"Repeated undecided/low-confidence diagnoses for {event.domain}:{event.target} "
                f"({diag.issue_type}, last action={dec.action}, confidence={dec.confidence:.2f})"
            )
            log.error("Escalating %s:%s: %s", event.domain, event.target, esc_reason)
            self._escalate_target(
                event, tracker, esc_reason, now, incident_id, correlation_id=correlation_id, diag=diag
            )
            return "escalated"
        return "no_action"

    def handle_event(
        self,
        event: IncidentEvent,
        *,
        correlation_id: str | None = None,
    ) -> str:
        plugin = self.plugins[event.domain]
        tracker = self._get_tracker(event.domain, event.target)
        now = self._now()
        if self._is_throttled(event.domain, event.target, now):
            return "throttled"

        incident_id = str(uuid.uuid4())
        prev_summary = tracker.summary(now)
        if event.policy_note:
            prev_summary = f"{prev_summary} | POLICY: {event.policy_note}"
        config_drift = self._check_config_drift(event, incident_id)

        llm_latency_ms: float | None = None
        if self._llm_health_guard.is_in_backoff(now):
            fallback_result = self._llm_health_guard.try_fallback_plan(
                event,
                plugin,
                tracker,
                config_drift=config_drift,
                now=now,
            )
            if fallback_result is None:
                log.info(
                    "Skipping LLM diagnosis for %s:%s during circuit-breaker backoff (%.0fs remaining)",
                    event.domain,
                    event.target,
                    self._llm_health_guard.backoff_remaining(now),
                )
                return "llm_backoff"
            diag, dec, reason, used_policy = fallback_result
        else:
            self._ping_watchdog()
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
                self._llm_health_guard.record_success()
            except Exception as e:
                log.exception("Agent failed during %s:%s diagnosis", event.domain, event.target)
                fallback_result = self._llm_health_guard.handle_failure(
                    event, plugin, tracker, e, incident_id, config_drift=config_drift
                )
                if fallback_result is None:
                    self._ping_watchdog()
                    return "llm_failed"
                diag, dec, reason, used_policy = fallback_result
            finally:
                self._ping_watchdog()

        post_llm_now = self._now()
        self.audit.log_decision(
            diag.model_dump(), dec.model_dump(), reason,
            metrics=event.metrics, recent_logs=event.recent_logs, previous_attempts=prev_summary,
            domain=event.domain, target=event.target, incident_id=incident_id,
            llm_latency_ms=llm_latency_ms, correlation_id=correlation_id,
        )
        if not diag.issue_detected:
            log.info("Diagnosis healthy for %s:%s; no action needed", event.domain, event.target)
            plugin.reset_target(event.target)
            return "healthy"

        force_escalate_by_issue = diag.issue_type in ESCALATE_ONLY_ISSUE_TYPES
        force_escalate_by_drift = bool(event.domain == "systemd" and config_drift is not None and config_drift.drifted)
        if not event.auto_remediate_allowed or force_escalate_by_issue or force_escalate_by_drift:
            esc_reason = self._build_safety_gate_escalation_reason(
                event=event, diag=diag, reason=reason, used_policy=used_policy,
                config_drift=config_drift, force_escalate_by_drift=force_escalate_by_drift,
            )
            return self._escalate_or_shadow(
                event=event, plugin=plugin, tracker=tracker, diag=diag, reason=esc_reason,
                now=post_llm_now, incident_id=incident_id, correlation_id=correlation_id, error_level=False,
            )

        if dec.action == "none" or dec.confidence <= CONFIDENCE_THRESHOLD:
            return self._handle_undecided_diagnosis(
                event=event, plugin=plugin, tracker=tracker, diag=diag, dec=dec,
                now=post_llm_now, incident_id=incident_id, correlation_id=correlation_id,
            )

        resolved_action = dec.action if used_policy else tracker.resolve_action(dec.action, post_llm_now)
        if resolved_action == "escalate":
            return self._escalate_or_shadow(
                event=event, plugin=plugin, tracker=tracker, diag=diag, reason=reason,
                now=post_llm_now, incident_id=incident_id, correlation_id=correlation_id, error_level=True,
            )

        if self.shadow:
            return self._record_shadow_action(
                event=event, plugin=plugin, action=resolved_action, reason=reason, now=post_llm_now,
                incident_id=incident_id, correlation_id=correlation_id,
                log_msg="[SHADOW] Would have executed %s action '%s' on '%s' (confidence=%.2f)",
                log_args=(event.domain, resolved_action, event.target, dec.confidence),
            )

        return self._execute_and_verify(
            event=event, plugin=plugin, tracker=tracker, diag=diag, dec=dec,
            resolved_action=resolved_action, reason=reason, incident_id=incident_id, correlation_id=correlation_id,
        )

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
            self.audit.log_error(
                f"collect:{plugin.name}",
                str(e),
                domain=plugin.name,
                target=candidate.target,
            )
            return False, "collect_error"

        outcome = self.handle_event(event, correlation_id=scheduled.correlation_id)
        return True, outcome

    def run_once(self) -> int:
        handled = 0
        # Sync external CLI acks/resolutions across all domains BEFORE Step 0 ChatOps polling/persistence
        if not self._stop_event.is_set():
            self._state_coordinator.sync_all_external_acks()

        # Step 0: Process any pending two-way ChatOps operator actions (Approve / Snooze / Resolve)
        if not self._stop_event.is_set() and self.chatops is not None:
            try:
                self.poll_chatops()
            except Exception as e:
                log.warning("ChatOps poll failed (%s); continuing monitoring cycle", e)

        if self._stop_event.is_set():
            return handled

        if self.config_drift_gate is not None:
            try:
                self.config_drift_gate.refresh_if_due(self._now())
            except Exception as e:
                log.warning("ConfigDriftGate periodic refresh failed (%s); continuing", e)

        all_candidates: list[HealthCandidate] = []
        polled_ok_domains: set[str] = set()
        anomalous_by_domain: dict[str, set[str]] = {}
        failed_by_domain: dict[str, set[str]] = {}

        # Step 1: Cheap check_health_detailed() across ALL plugins first so cross-domain correlation sees every domain
        # Sync external acks once before checking halted recovery across plugins (avoids N redundant state.json loads)
        if not self._stop_event.is_set() and self.chatops is not None:
            self._state_coordinator.sync_all_external_acks()

        for plugin in self.plugins.values():
            if self._stop_event.is_set():
                break
            try:
                health = plugin.check_health_detailed()
            except Exception as e:
                log.exception("Plugin '%s' failed during health check", plugin.name)
                self.audit.log_error(f"poll:{plugin.name}", str(e), domain=plugin.name)
                continue

            candidates = list(health.triggered_candidates)
            unhealthy_targets = set(health.anomalous_targets) | {c.target for c in candidates}
            failed_targets = set(health.failed_targets)

            if health.poll_ok:
                polled_ok_domains.add(plugin.name)
            anomalous_by_domain[plugin.name] = unhealthy_targets
            failed_by_domain[plugin.name] = failed_targets

            self._state_coordinator.check_halted_recovered(
                plugin,
                unhealthy_targets,
                poll_ok=health.poll_ok,
                failed_targets=failed_targets,
            )

            halted_targets = {
                tgt
                for (dom, tgt), tr in self._state_coordinator.iter_trackers()
                if dom == plugin.name and tr.halted
            }

            self.correlator.sync_root_health(
                plugin.name,
                unhealthy_targets,
                halted_targets,
                self._now(),
                poll_ok=health.poll_ok,
                failed_targets=failed_targets,
            )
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
        self._ping_watchdog()

        # Step 4: Phase B — Evaluate downstream candidates (hold while root cause active, or buffer in window)
        ready_b, held_b, buffering_b = self.correlator.evaluate_downstream(
            phase_b_raw,
            self._now(),
            polled_ok_domains=polled_ok_domains,
            anomalous_by_domain=anomalous_by_domain,
            failed_targets_by_domain=failed_by_domain,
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

        self._ping_watchdog()
        return handled

    def run_loop(self, max_cycles: int = 0) -> None:
        self._running = True
        self._stop_event.clear()
        cycles = 0
        log.info(
            "Starting multi-domain monitor for plugins=%s (mode=%s, interval=%.1fs)",
            list(self.plugins.keys()),
            self.runtime_config.mode_name,
            self.interval,
        )
        if self._sd_notify_enabled():
            self._notify_systemd("READY=1")
        while self._running and not self._stop_event.is_set():
            self._ping_watchdog()
            self.run_once()
            cycles += 1
            if max_cycles > 0 and cycles >= max_cycles:
                log.info("Reached max_cycles=%d, stopping multi-domain monitor", max_cycles)
                break
            if self._running and self.interval > 0:
                self._sleep_with_watchdog(self.interval)

    def stop(self) -> None:
        self._running = False
        self._stop_event.set()
