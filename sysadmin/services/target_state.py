"""Per-target remediation state, cooldowns, external-ack sync, and persistence coordinator."""
from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..config.constants import (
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
from ..shared.audit_io import parse_non_negative_float
from ..storage.state import StateStore, make_target_key, parse_target_key
from .escalation import RemediationTracker

if TYPE_CHECKING:
    from ..clients.notifier import EscalationNotifier
    from ..plugins.base import DomainPlugin
    from ..storage.audit import AuditLogger
    from .chatops_service import ChatOpsManager
    from .correlation import EventCorrelator

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class OrchestratorRuntimeConfig:
    """Scalar runtime thresholds and mode flags for ``MultiDomainOrchestrator``."""

    interval: float = DEFAULT_POLL_INTERVAL
    cooldown: float = DEFAULT_COOLDOWN
    post_reset_sleep: float = DEFAULT_POST_RESET_SLEEP
    escalation_window: float = DEFAULT_ESCALATION_WINDOW
    max_escalation_attempts: int = DEFAULT_MAX_ESCALATION_ATTEMPTS
    escalation_cooldown: float = DEFAULT_ESCALATION_COOLDOWN
    webhook_url: str = DEFAULT_ESCALATION_WEBHOOK
    skip_verify: bool = False
    dry_run: bool = False
    shadow: bool = False
    halt_until_ack: bool = True
    llm_failure_threshold: int = DEFAULT_LLM_FAILURE_THRESHOLD
    llm_alert_cooldown: float = DEFAULT_LLM_ALERT_COOLDOWN
    deterministic_fallback: bool = False
    correlation_window: float = 0.0
    enable_correlation: bool = True

    @property
    def mode_name(self) -> str:
        if self.shadow:
            return "shadow"
        if self.dry_run:
            return "dry_run"
        return "enforce"


class TargetStateCoordinator:
    """Owns per-target ``RemediationTracker`` instances, cooldowns, throttling, and ``state.json`` I/O."""

    def __init__(
        self,
        *,
        plugins: dict[str, DomainPlugin],
        audit: AuditLogger,
        correlator: EventCorrelator,
        runtime_config: OrchestratorRuntimeConfig,
        clock: Callable[[], float],
        notifier: EscalationNotifier,
        state_store: StateStore | None = None,
        chatops: ChatOpsManager | None = None,
    ) -> None:
        self._plugins = plugins
        self._audit = audit
        self._correlator = correlator
        self._config = runtime_config
        self._clock = clock
        self._notifier = notifier
        self._state_store = state_store
        self._chatops = chatops
        self._trackers: dict[tuple[str, str], RemediationTracker] = {}
        self._last_action_ts: dict[tuple[str, str], float] = {}

    def get_tracker(self, domain: str, target: str) -> RemediationTracker:
        key = (domain, target)
        if key not in self._trackers:
            plugin = self._plugins.get(domain)
            tiers = list(plugin.remediation_tiers) if plugin is not None else []
            self._trackers[key] = RemediationTracker(
                window_seconds=self._config.escalation_window,
                max_attempts=self._config.max_escalation_attempts,
                escalation_cooldown=self._config.escalation_cooldown,
                tiers=tiers,
                halt_until_ack=self._config.halt_until_ack,
            )
        return self._trackers[key]

    def record_action(self, domain: str, target: str, ts: float) -> None:
        self._last_action_ts[(domain, target)] = ts

    def clear_cooldown(self, domain: str, target: str) -> None:
        self._last_action_ts.pop((domain, target), None)

    def iter_trackers(self) -> list[tuple[tuple[str, str], RemediationTracker]]:
        return list(self._trackers.items())

    def load(self) -> None:
        if self._state_store is None:
            return
        data = self._state_store.load()
        targets = data.get("targets") or {}
        for raw_key, entry in targets.items():
            if not isinstance(entry, dict):
                continue
            try:
                domain, target = parse_target_key(raw_key)
            except ValueError:
                continue
            tracker = self.get_tracker(domain, target)
            tracker.load_state_dict(entry)
            last_ts = parse_non_negative_float(entry.get("last_action_ts")) or 0.0
            if last_ts > 0.0:
                self._last_action_ts[(domain, target)] = last_ts
        if self._chatops is not None and isinstance(data.get("chatops"), dict):
            self._chatops.load_state_dict(data["chatops"])

    def persist(self, now: float) -> None:
        if self._state_store is None:
            return

        def _merge_state(existing: dict[str, Any]) -> None:
            targets_map: dict[str, Any] = dict(existing.get("targets") or {})
            all_keys = set(self._trackers.keys()) | set(self._last_action_ts.keys())
            for domain, target in all_keys:
                canonical = make_target_key(domain, target)
                tracker = self.get_tracker(domain, target)
                entry = tracker.to_state_dict(now)
                entry["domain"] = domain
                entry["target"] = target
                entry["last_action_ts"] = float(self._last_action_ts.get((domain, target), 0.0))
                targets_map[canonical] = entry

            chatops_state = (
                self._chatops.merge_from_disk(existing.get("chatops"))
                if self._chatops is not None
                else existing.get("chatops", {"telegram_offset": 0, "tickets": {}})
            )
            existing["active_plugins"] = sorted(self._plugins.keys())
            existing["mode"] = self._config.mode_name
            existing["targets"] = targets_map
            existing["chatops"] = chatops_state

        self._state_store.update(_merge_state)

    def sync_external_chatops(self) -> None:
        """Merge externally persisted ChatOps ticket resolutions/offsets into in-memory ChatOps state."""
        if self._state_store is None or self._chatops is None:
            return
        data = self._state_store.load()
        self._chatops.merge_from_disk(data.get("chatops"))

    def sync_external_ack(self, domain: str, target: str) -> None:
        """If ``sysadmin ack`` cleared a halt in state.json from another process, honor it."""
        if self._state_store is None:
            return
        tracker = self.get_tracker(domain, target)
        if not tracker.halted:
            return
        data = self._state_store.load()
        entry = (data.get("targets") or {}).get(make_target_key(domain, target))
        if isinstance(entry, dict) and not entry.get("halted", False):
            log.info("Detected external `sysadmin ack` for %s:%s; clearing in-memory halt", domain, target)
            tracker.clear_halt()

    def sync_all_external_acks(self, domain: str) -> set[str]:
        """Sync external acks for all trackers in ``domain`` and return still-halted targets."""
        halted_targets: set[str] = set()
        for (dom, tgt), tracker in self.iter_trackers():
            if dom != domain:
                continue
            self.sync_external_ack(dom, tgt)
            if tracker.halted:
                halted_targets.add(tgt)
        return halted_targets

    def is_throttled(self, domain: str, target: str, now: float) -> bool:
        self.sync_external_ack(domain, target)
        tracker = self.get_tracker(domain, target)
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
                alert = self._notifier.send_detailed(
                    iface=target,
                    reason=reminder_reason,
                    dry_run=self._config.dry_run or self._config.shadow,
                    domain=domain,
                )
                self._audit.log_escalation(
                    iface=target,
                    reason=reminder_reason,
                    attempts=tracker.to_audit_list(now),
                    notified=alert.notified,
                    domain=domain,
                    webhook_notified=alert.webhook_notified,
                    desktop_notified=alert.desktop_notified,
                )
                self.persist(now)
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
        if last_ts > 0.0 and (now - last_ts) < self._config.cooldown:
            remaining = int(self._config.cooldown - (now - last_ts))
            log.info("Cooldown active for %s:%s (%ds remaining)", domain, target, remaining)
            return True
        return False

    def check_halted_recovered(self, plugin: DomainPlugin, unhealthy_targets: set[str]) -> None:
        """Auto-clear escalation halt when a previously halted target is observed healthy."""
        for (domain, target), tracker in self.iter_trackers():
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
                self.clear_cooldown(domain, target)
                self._audit.log_halt_cleared(domain, target, "Observed healthy during poll cycle")
                now = float(self._clock())
                self._correlator.mark_root_resolved(domain, target, now)
                self.persist(now)
