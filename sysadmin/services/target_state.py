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
    DEFAULT_LLM_BACKOFF_BASE,
    DEFAULT_LLM_BACKOFF_MAX,
    DEFAULT_LLM_FAILURE_THRESHOLD,
    DEFAULT_MAX_ESCALATION_ATTEMPTS,
    DEFAULT_POLL_INTERVAL,
    DEFAULT_POST_RESET_SLEEP,
)
from ..shared.audit_io import parse_non_negative_float, parse_non_negative_int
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
    llm_backoff_base: float = DEFAULT_LLM_BACKOFF_BASE
    llm_backoff_max: float = DEFAULT_LLM_BACKOFF_MAX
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

    def _apply_external_ack_entry(
        self,
        domain: str,
        target: str,
        tracker: RemediationTracker,
        entry: Any,
    ) -> bool:
        if not isinstance(entry, dict):
            return False
        disk_ack_seq = parse_non_negative_int(entry.get("ack_seq"), 0)
        if disk_ack_seq > tracker.ack_seq:
            log.info(
                "Detected external ack/resolve (ack_seq %d -> %d) for %s:%s; clearing in-memory halt and cooldown",
                tracker.ack_seq,
                disk_ack_seq,
                domain,
                target,
            )
            tracker.ack_seq = disk_ack_seq
            tracker.clear_halt()
            self.clear_cooldown(domain, target)
            return True
        if tracker.halted and not entry.get("halted", False):
            log.info(
                "Detected external `sysadmin ack` for %s:%s; clearing in-memory halt and cooldown",
                domain,
                target,
            )
            tracker.clear_halt()
            self.clear_cooldown(domain, target)
            return True
        return False

    def persist(self, now: float) -> None:
        if self._state_store is None:
            return

        def _merge_state(existing: dict[str, Any]) -> None:
            targets_map: dict[str, Any] = dict(existing.get("targets") or {})
            all_keys = set(self._trackers.keys()) | set(self._last_action_ts.keys())
            for domain, target in all_keys:
                canonical = make_target_key(domain, target)
                tracker = self.get_tracker(domain, target)
                disk_entry = targets_map.get(canonical)
                if isinstance(disk_entry, dict):
                    disk_ack_seq = parse_non_negative_int(disk_entry.get("ack_seq"), 0)
                    if disk_ack_seq > tracker.ack_seq:
                        log.info(
                            "Preserving external ack/resolve on disk (ack_seq %d -> %d) for %s:%s during persist",
                            tracker.ack_seq,
                            disk_ack_seq,
                            domain,
                            target,
                        )
                        tracker.ack_seq = disk_ack_seq
                        tracker.clear_halt()
                        self.clear_cooldown(domain, target)
                        targets_map[canonical] = disk_entry
                        continue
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

    def sync_external_ack(
        self,
        domain: str,
        target: str,
        *,
        state_data: dict[str, Any] | None = None,
    ) -> None:
        """If ``sysadmin ack`` or ``sysadmin resolve`` cleared a halt/cooldown in state.json, honor it."""
        if self._state_store is None:
            return
        tracker = self.get_tracker(domain, target)
        has_cooldown = self._last_action_ts.get((domain, target), 0.0) > 0.0
        if not tracker.halted and not has_cooldown:
            return
        data = state_data if state_data is not None else self._state_store.load()
        entry = (data.get("targets") or {}).get(make_target_key(domain, target))
        self._apply_external_ack_entry(domain, target, tracker, entry)

    def sync_all_external_acks(
        self,
        domain: str | None = None,
        *,
        state_data: dict[str, Any] | None = None,
    ) -> set[str]:
        """Sync external acks for trackers in ``domain`` (or all domains when ``None``) and return still-halted targets."""
        halted_targets: set[str] = set()
        all_keys = set(self._trackers.keys()) | set(self._last_action_ts.keys())
        if state_data is not None:
            data: dict[str, Any] | None = state_data
        else:
            data = self._state_store.load() if (self._state_store is not None and all_keys) else None
        for dom, tgt in sorted(all_keys):
            if domain is not None and dom != domain:
                continue
            tracker = self.get_tracker(dom, tgt)
            if data is not None:
                entry = (data.get("targets") or {}).get(make_target_key(dom, tgt))
                self._apply_external_ack_entry(dom, tgt, tracker, entry)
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
                chatops_notified = (
                    self._chatops.send_reminder(domain, target, reminder_reason)
                    if self._chatops is not None and self._chatops.enabled
                    else False
                )
                self._audit.log_escalation(
                    iface=target,
                    reason=reminder_reason,
                    attempts=tracker.to_audit_list(now),
                    notified=alert.notified or chatops_notified,
                    domain=domain,
                    webhook_notified=alert.webhook_notified or chatops_notified,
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

    def check_halted_recovered(
        self,
        plugin: DomainPlugin,
        unhealthy_targets: set[str],
        *,
        poll_ok: bool = True,
        failed_targets: set[str] | None = None,
    ) -> None:
        """Auto-clear escalation halt when a previously halted target is observed healthy."""
        if not poll_ok:
            return
        failed = failed_targets or set()
        for (domain, target), tracker in self.iter_trackers():
            if domain != plugin.name or not tracker.halted:
                continue
            if target in unhealthy_targets or target in failed:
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
