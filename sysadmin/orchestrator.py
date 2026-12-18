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
from .constants import (
    CONFIDENCE_THRESHOLD,
    DEFAULT_COOLDOWN,
    DEFAULT_ESCALATION_COOLDOWN,
    DEFAULT_ESCALATION_WEBHOOK,
    DEFAULT_ESCALATION_WINDOW,
    DEFAULT_MAX_ESCALATION_ATTEMPTS,
    DEFAULT_POLL_INTERVAL,
    DEFAULT_POST_RESET_SLEEP,
)
from .escalation import RemediationTracker, send_escalation_alert_detailed
from .executor import SecureExecutor
from .plugins.base import DomainPlugin, HealthCandidate, IncidentEvent
from .policy import PolicyEngine
from .signatures import ActionDecision, DiagnosisResult

log = logging.getLogger(__name__)

ESCALATE_ONLY_ISSUE_TYPES: frozenset[str] = frozenset(
    {
        "disk_data_growth",
        "disk_inode_exhaustion",
        "service_config_error",
    }
)


class MultiDomainOrchestrator:
    """Polls multiple DomainPlugins and executes closed-loop, least-privilege remediation.

    Production path executes a single LLM call (`IncidentDiagnoser`) per triggered incident
    and delegates action selection + safety gating to deterministic `PolicyEngine`.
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
        self.dry_run = dry_run
        self._trackers: dict[tuple[str, str], RemediationTracker] = {}
        self._last_action_ts: dict[tuple[str, str], float] = {}
        self._running = False
        self._stop_event = threading.Event()

    def _get_tracker(self, domain: str, target: str) -> RemediationTracker:
        key = (domain, target)
        if key not in self._trackers:
            plugin = self.plugins[domain]
            self._trackers[key] = RemediationTracker(
                window_seconds=self.escalation_window,
                max_attempts=self.max_escalation_attempts,
                escalation_cooldown=self.escalation_cooldown,
                tiers=list(plugin.remediation_tiers),
            )
        return self._trackers[key]

    def _is_throttled(self, domain: str, target: str, now: float) -> bool:
        tracker = self._get_tracker(domain, target)
        if tracker.is_escalated(now):
            log.warning(
                "Escalation halt active for %s:%s (%ds remaining)",
                domain,
                target,
                tracker.escalation_remaining(now),
            )
            return True

        last_ts = self._last_action_ts.get((domain, target), 0.0)
        if last_ts > 0.0 and (now - last_ts) < self.cooldown:
            remaining = int(self.cooldown - (now - last_ts))
            log.info("Cooldown active for %s:%s (%ds remaining)", domain, target, remaining)
            return True
        return False

    def _escalate_target(
        self,
        event: IncidentEvent,
        tracker: RemediationTracker,
        esc_reason: str,
        now: float,
        incident_id: str,
    ) -> None:
        alert = send_escalation_alert_detailed(
            iface=event.target,
            reason=esc_reason,
            webhook_url=self.webhook_url,
            dry_run=self.dry_run,
            domain=event.domain,
        )
        self.audit.log_escalation(
            iface=event.target,
            reason=esc_reason,
            attempts=tracker.to_audit_list(now),
            notified=alert.notified,
            domain=event.domain,
            webhook_notified=alert.webhook_notified,
            desktop_notified=alert.desktop_notified,
            incident_id=incident_id,
        )
        tracker.mark_escalated(now)

    def _diagnose_and_plan(
        self,
        event: IncidentEvent,
        plugin: DomainPlugin,
        tracker: RemediationTracker,
        prev_summary: str,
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
            post_now = time.monotonic()
            plan = self.policy_engine.decide(
                domain=event.domain,
                target=event.target,
                diagnosis=diag,
                auto_remediate_allowed=event.auto_remediate_allowed,
                attempt_history=tracker.failed_attempts(post_now),
                tiers=list(plugin.remediation_tiers),
                max_attempts=self.max_escalation_attempts,
                policy_note=event.policy_note,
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

    def handle_event(self, event: IncidentEvent) -> None:
        plugin = self.plugins[event.domain]
        key = (event.domain, event.target)
        tracker = self._get_tracker(event.domain, event.target)
        now = time.monotonic()

        if self._is_throttled(event.domain, event.target, now):
            return

        incident_id = str(uuid.uuid4())
        prev_summary = tracker.summary(now)
        if event.policy_note:
            prev_summary = f"{prev_summary} | POLICY: {event.policy_note}"

        try:
            diag, dec, reason, used_policy = self._diagnose_and_plan(
                event=event,
                plugin=plugin,
                tracker=tracker,
                prev_summary=prev_summary,
            )
        except Exception as e:
            log.exception("Agent failed during %s:%s diagnosis", event.domain, event.target)
            self.audit.log_error(f"agent:{event.domain}", str(e), incident_id=incident_id)
            return

        post_llm_now = time.monotonic()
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
        )

        # 1. Healthy diagnosis: clear transient counter and return
        if not diag.issue_detected:
            log.info("Diagnosis healthy for %s:%s; no action needed", event.domain, event.target)
            plugin.reset_target(event.target)
            return

        # 2. Deterministic safety gates MUST run before `dec.action == "none"` or confidence checks
        force_escalate_by_issue = diag.issue_type in ESCALATE_ONLY_ISSUE_TYPES
        if not event.auto_remediate_allowed or force_escalate_by_issue:
            if used_policy:
                esc_reason = reason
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
            log.warning("Escalating %s:%s: %s", event.domain, event.target, esc_reason)
            self._escalate_target(event, tracker, esc_reason, post_llm_now, incident_id)
            plugin.reset_target(event.target)
            return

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
            plugin.reset_target(event.target)
            if tracker.should_escalate(post_llm_now):
                esc_reason = (
                    f"Repeated undecided/low-confidence diagnoses for {event.domain}:{event.target} "
                    f"({diag.issue_type}, last action={dec.action}, confidence={dec.confidence:.2f})"
                )
                log.error("Escalating %s:%s: %s", event.domain, event.target, esc_reason)
                self._escalate_target(event, tracker, esc_reason, post_llm_now, incident_id)
            return

        resolved_action = dec.action if used_policy else tracker.resolve_action(dec.action, post_llm_now)
        if resolved_action == "escalate":
            log.error("Escalating %s:%s: %s", event.domain, event.target, reason)
            self._escalate_target(event, tracker, reason, post_llm_now, incident_id)
            plugin.reset_target(event.target)
            return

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
        post_exec_now = time.monotonic()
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
            self._escalate_target(event, tracker, esc_reason, post_exec_now, incident_id)
            return

        if executed and self.post_reset_sleep > 0 and not self._stop_event.is_set():
            self._stop_event.wait(timeout=self.post_reset_sleep)

        if self.skip_verify:
            tracker.record(resolved_action, executed=executed, recovered=executed)
            return

        ver = None
        if executed:
            try:
                ver = plugin.verify(event.target)
            except Exception as e:
                log.exception("Verification failed for %s:%s", event.domain, event.target)
                self.audit.log_error(f"verify:{event.domain}", str(e), incident_id=incident_id)
                ver = None

        recovered = bool(ver.recovered) if ver is not None else False
        verify_now = time.monotonic()
        attempt_num = len(tracker.failed_attempts(verify_now)) + 1
        tracker.record(resolved_action, executed=executed, recovered=recovered, now=verify_now)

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
            esc_now = time.monotonic()
            esc_reason = (
                f"Exhausted {self.max_escalation_attempts} unrecovered remediation attempts "
                f"for {event.domain}:{event.target}"
            )
            self._escalate_target(event, tracker, esc_reason, esc_now, incident_id)

    def run_once(self) -> int:
        handled = 0
        for plugin in self.plugins.values():
            if self._stop_event.is_set():
                break
            try:
                candidates: list[HealthCandidate] = plugin.check_health()
            except Exception as e:
                log.exception("Plugin '%s' failed during health check", plugin.name)
                self.audit.log_error(f"poll:{plugin.name}", str(e))
                continue

            for candidate in candidates:
                if self._stop_event.is_set():
                    break
                # Gate cooldown/escalation BEFORE expensive collect_context() (journalctl/systemctl show/du)
                if self._is_throttled(candidate.domain, candidate.target, time.monotonic()):
                    continue
                try:
                    event = plugin.collect_context(candidate)
                except Exception as e:
                    log.exception(
                        "Plugin '%s' failed collecting context for %s",
                        plugin.name,
                        candidate.target,
                    )
                    self.audit.log_error(f"collect:{plugin.name}", str(e))
                    continue

                self.handle_event(event)
                handled += 1
        return handled

    def run_loop(self, max_cycles: int = 0) -> None:
        self._running = True
        self._stop_event.clear()
        cycles = 0
        log.info(
            "Starting multi-domain monitor for plugins=%s (interval=%.1fs)",
            list(self.plugins.keys()),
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
