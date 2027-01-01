"""Bridge translating ChatOps operator actions into orchestrator execution, snooze, and resolution."""
from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from ..clients.chatops import ChatOpsOutcome, ChatOpsTicket, OperatorAction
from .chatops_service import ChatOpsManager
from .policy import DOMAIN_ISSUE_TO_ACTION

if TYPE_CHECKING:
    from pathlib import Path

    from ..clients.executor import SecureExecutor
    from ..plugins.base import DomainPlugin, IncidentEvent
    from ..storage.audit import AuditLogger
    from .correlation import EventCorrelator
    from .signatures import DiagnosisResult
    from .target_state import OrchestratorRuntimeConfig, TargetStateCoordinator

log = logging.getLogger(__name__)


class ChatOpsActionBridge:
    """Executes verified ChatOps Approve / Snooze / Resolve callbacks against orchestrator state."""

    def __init__(
        self,
        *,
        chatops: ChatOpsManager | None,
        plugins: dict[str, DomainPlugin],
        executor: SecureExecutor,
        audit: AuditLogger,
        correlator: EventCorrelator,
        state_coordinator: TargetStateCoordinator,
        runtime_config: OrchestratorRuntimeConfig,
        stop_event: threading.Event,
        clock: Callable[[], float],
        watchdog_ping: Callable[[], None] | None = None,
        watchdog_enabled: Callable[[], bool] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self._chatops = chatops
        self._plugins = plugins
        self._executor = executor
        self._audit = audit
        self._correlator = correlator
        self._state_coordinator = state_coordinator
        self._config = runtime_config
        self._stop_event = stop_event
        self._clock = clock
        self._watchdog_ping = watchdog_ping
        self._watchdog_enabled = watchdog_enabled
        self._sleep_fn = sleep_fn

    def _is_watchdog_enabled(self) -> bool:
        if self._watchdog_ping is None:
            return False
        if self._watchdog_enabled is not None:
            return bool(self._watchdog_enabled())
        return True

    def _ping_watchdog(self) -> None:
        if self._is_watchdog_enabled() and self._watchdog_ping is not None:
            self._watchdog_ping()

    def suggest_hitl_action(
        self,
        event: IncidentEvent,
        diag: DiagnosisResult | None,
    ) -> str | None:
        """Select a safe, whitelisted action to offer for human Approve & Execute (or None when unsafe)."""
        if not event.auto_remediate_allowed:
            return None

        tracker = self._state_coordinator.get_tracker(event.domain, event.target)
        failed = tracker.failed_attempts(float(self._clock()))
        if any(a.permission_error for a in failed):
            return None

        if diag is not None:
            if diag.issue_type in ("disk_data_growth", "disk_inode_exhaustion"):
                return None
            domain_map = DOMAIN_ISSUE_TO_ACTION.get(event.domain)
            if domain_map is None or diag.issue_type not in domain_map:
                return None
            mapped = domain_map[diag.issue_type]
            if mapped is not None:
                return str(mapped)
            # For whitelisted systemd escalations (e.g. service_config_error), allow operator to approve Tier 1 restart
            # after fixing config; for non-systemd escalate-only issues, return None.
            if event.domain != "systemd":
                return None

        plugin = self._plugins.get(event.domain)
        tiers = getattr(plugin, "remediation_tiers", ()) if plugin is not None else ()
        return str(tiers[0]) if tiers else None

    def notify_escalation(
        self,
        *,
        event: IncidentEvent,
        esc_reason: str,
        incident_id: str,
        correlation_id: str | None = None,
        diag: DiagnosisResult | None = None,
        forensic_path: Path | str | dict[str, Any] | None = None,
        proposed_action: str | None = None,
        capture_forensics_fn: Callable[..., Any] | None = None,
    ) -> bool:
        """Send an interactive ChatOps escalation ticket if configured; returns whether notified."""
        if self._chatops is None or not self._chatops.enabled:
            return False
        snap_ref = forensic_path
        if snap_ref is None and capture_forensics_fn is not None and diag is not None:
            snap_ref = capture_forensics_fn(
                incident_id=incident_id,
                event=event,
                action="escalate",
                diag=diag,
            )
        hitl_action = (
            proposed_action
            if proposed_action is not None
            else self.suggest_hitl_action(event, diag)
        )
        chatops_res = self._chatops.notify_escalation(
            incident_id=incident_id,
            domain=event.domain,
            target=event.target,
            diagnosis=diag.model_dump() if diag is not None else {},
            proposed_action=hitl_action,
            reason=esc_reason,
            forensic_snapshot=snap_ref,
            recent_logs=event.recent_logs,
            correlation_id=correlation_id,
            mode=self._config.mode_name,
            simulated=bool(getattr(self._audit, "simulated", False)),
        )
        return bool(chatops_res.notified)

    def _approve_ticket(self, ticket: ChatOpsTicket, *, actor: str) -> tuple[bool, bool]:
        action_name = str(ticket.proposed_action or "")
        self._ping_watchdog()
        exec_kwargs: dict[str, Any] = {"incident_id": ticket.incident_id}
        if self._is_watchdog_enabled():
            exec_kwargs["heartbeat_cb"] = self._ping_watchdog
        executed = self._executor.execute_detailed(
            action_name,
            ticket.target,
            f"[ChatOps Approved by {actor}] {ticket.reason}",
            **exec_kwargs,
        ).success
        self._ping_watchdog()
        exec_now = float(self._clock())
        self._state_coordinator.record_action(ticket.domain, ticket.target, exec_now)

        recovered = False
        plugin = self._plugins.get(ticket.domain)
        if executed and plugin is not None:
            if self._config.skip_verify:
                recovered = True
            else:
                if self._config.post_reset_sleep > 0 and not self._stop_event.is_set():
                    if self._sleep_fn is not None:
                        self._sleep_fn(self._config.post_reset_sleep)
                    else:
                        self._stop_event.wait(timeout=self._config.post_reset_sleep)
                try:
                    ver = plugin.verify(ticket.target)
                    recovered = bool(ver.recovered)
                    self._audit.log_plugin_verification(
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
                    self._audit.log_error(
                        f"verify:{ticket.domain}",
                        str(e),
                        domain=ticket.domain,
                        target=ticket.target,
                        incident_id=ticket.incident_id,
                    )
                    recovered = False
                finally:
                    self._ping_watchdog()

        tracker = self._state_coordinator.get_tracker(ticket.domain, ticket.target)
        if recovered:
            tracker.clear_halt()
            self._audit.log_halt_cleared(
                ticket.domain,
                ticket.target,
                f"Recovered after ChatOps approval by {actor}",
                incident_id=ticket.incident_id,
            )
            self._correlator.mark_root_resolved(
                ticket.domain,
                ticket.target,
                exec_now,
                correlation_id=ticket.correlation_id,
            )
        else:
            tracker.record(action_name, executed=executed, recovered=False, now=exec_now)
        return executed, recovered

    def _snooze_ticket(self, ticket: ChatOpsTicket, seconds: float) -> None:
        now = float(self._clock())
        tracker = self._state_coordinator.get_tracker(ticket.domain, ticket.target)
        tracker.snooze(now, seconds)
        self._state_coordinator.record_action(ticket.domain, ticket.target, now)

    def _resolve_ticket(self, ticket: ChatOpsTicket, *, actor: str, reason: str) -> None:
        now = float(self._clock())
        tracker = self._state_coordinator.get_tracker(ticket.domain, ticket.target)
        tracker.clear_halt()
        self._state_coordinator.clear_cooldown(ticket.domain, ticket.target)
        self._audit.log_halt_cleared(
            ticket.domain,
            ticket.target,
            f"Resolved manually by {actor}: {reason}",
            incident_id=ticket.incident_id,
        )
        self._correlator.mark_root_resolved(
            ticket.domain,
            ticket.target,
            now,
            correlation_id=ticket.correlation_id,
        )

    def process_action(self, op: OperatorAction, *, _persist: bool = True) -> ChatOpsOutcome:
        """Apply a single operator ChatOps decision (from Telegram poll or Slack interaction)."""
        if self._chatops is None:
            return ChatOpsOutcome(
                ok=False,
                verb=op.verb,
                token=op.token,
                incident_id=None,
                domain=None,
                target=None,
                message="ChatOps manager is not configured.",
            )

        self._state_coordinator.sync_external_chatops()
        outcome = self._chatops.apply_operator_action(
            op,
            on_approve=lambda ticket: self._approve_ticket(ticket, actor=op.actor),
            on_snooze=self._snooze_ticket,
            on_resolve=lambda ticket, reason: self._resolve_ticket(ticket, actor=op.actor, reason=reason),
            audit=self._audit,
        )
        if _persist:
            self._state_coordinator.persist(float(self._clock()))
        return outcome

    def poll(self) -> list[ChatOpsOutcome]:
        """Poll outbound Telegram updates and process any authorized operator interactions."""
        if self._chatops is None or not self._chatops.telegram_enabled:
            return []
        prev_offset = self._chatops.telegram_client.offset
        actions = self._chatops.poll_telegram()
        outcomes: list[ChatOpsOutcome] = []
        for op in actions:
            try:
                outcomes.append(self.process_action(op, _persist=False))
            except Exception:
                log.exception("ChatOps action %s failed for token %s", op.verb, op.token)
            finally:
                self._ping_watchdog()
        if actions or self._chatops.telegram_client.offset != prev_offset:
            self._state_coordinator.sync_all_external_acks()
            self._state_coordinator.persist(float(self._clock()))
        return outcomes
