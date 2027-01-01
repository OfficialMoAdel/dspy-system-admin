"""Deterministic opt-in fallback diagnosis and LLM unavailability health guard."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

from ..config.constants import (
    DEFAULT_MIN_TX_MBPS,
    DEFAULT_RX_THRESHOLD,
    DEFAULT_TX_RX_RATIO,
)
from ..shared.audit_io import parse_non_negative_float
from .signatures import ActionDecision, DiagnosisResult

if TYPE_CHECKING:
    from ..clients.notifier import EscalationNotifier
    from ..plugins.base import DomainPlugin, IncidentEvent
    from ..storage.audit import AuditLogger
    from .config_drift import ConfigDriftResult
    from .escalation import RemediationTracker
    from .policy import PolicyEngine
    from .target_state import OrchestratorRuntimeConfig

CONFIG_ERROR_HINTS: tuple[str, ...] = (
    "configuration file",
    "bad configuration",
    "syntax error",
    "unexpected '}'",
    "test failed",
    "invalid option",
    "unknown directive",
)


def _diagnose_systemd_fallback(event: IncidentEvent) -> DiagnosisResult | None:
    m = event.metrics or {}
    logs_low = (event.recent_logs or "").lower()
    if any(hint in logs_low for hint in CONFIG_ERROR_HINTS):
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


def _diagnose_wifi_fallback(event: IncidentEvent) -> DiagnosisResult | None:
    m = event.metrics or {}
    state = str(m.get("state", "")).lower()
    if state == "down":
        return DiagnosisResult(
            issue_detected=True,
            issue_type="interface_down",
            severity="critical",
        )
    rx = parse_non_negative_float(m.get("rx_mbps"))
    tx = parse_non_negative_float(m.get("tx_mbps"))
    if rx is None or tx is None:
        return None
    if (
        state == "up"
        and rx < DEFAULT_RX_THRESHOLD
        and tx >= DEFAULT_MIN_TX_MBPS
        and (tx / max(rx, 0.1)) > DEFAULT_TX_RX_RATIO
    ):
        return DiagnosisResult(
            issue_detected=True,
            issue_type="wifi_rx_degraded",
            severity="critical",
        )
    return None


FallbackHandler = Callable[["IncidentEvent"], DiagnosisResult | None]

FALLBACK_HANDLERS_BY_DOMAIN: dict[str, FallbackHandler] = {
    "systemd": _diagnose_systemd_fallback,
    "wifi": _diagnose_wifi_fallback,
    # Disk cleanup requires disambiguating journal vs cache vs database growth — never guess without LLM.
}


class FallbackDiagnoser:
    """Extensible registry-based deterministic fallback diagnoser for LLM outages."""

    def __init__(self, handlers: Mapping[str, FallbackHandler] | None = None) -> None:
        self._handlers: dict[str, FallbackHandler] = dict(FALLBACK_HANDLERS_BY_DOMAIN)
        if handlers:
            self._handlers.update(handlers)

    def diagnose(self, event: IncidentEvent) -> DiagnosisResult | None:
        handler = self._handlers.get(event.domain)
        if handler is None:
            return None
        return handler(event)


_DEFAULT_FALLBACK_DIAGNOSER = FallbackDiagnoser()


def deterministic_fallback_diagnosis(event: IncidentEvent) -> DiagnosisResult | None:
    """Strictly opt-in fallback diagnosis for unambiguous high-severity events when LLM is unreachable."""
    return _DEFAULT_FALLBACK_DIAGNOSER.diagnose(event)


class LlmHealthGuard:
    """Tracks consecutive LLM errors, emits rate-limited alerts, and runs opt-in deterministic fallback."""

    def __init__(
        self,
        *,
        audit: AuditLogger,
        policy_engine: PolicyEngine,
        runtime_config: OrchestratorRuntimeConfig,
        clock: Callable[[], float],
        notifier: EscalationNotifier,
        fallback_diagnoser: FallbackDiagnoser | None = None,
    ) -> None:
        self._audit = audit
        self._policy_engine = policy_engine
        self._config = runtime_config
        self._clock = clock
        self._notifier = notifier
        self._fallback_diagnoser = fallback_diagnoser or FallbackDiagnoser()
        self._consecutive_failures: int = 0
        self._last_alert_ts: float = 0.0
        self._backoff_until: float = 0.0

    @property
    def consecutive_failures(self) -> int:
        return self._consecutive_failures

    @property
    def backoff_until(self) -> float:
        return self._backoff_until

    def is_in_backoff(self, now: float | None = None) -> bool:
        """Return True while the LLM circuit-breaker backoff window is open."""
        ts = float(self._clock()) if now is None else float(now)
        return self._backoff_until > 0.0 and ts < self._backoff_until

    def backoff_remaining(self, now: float | None = None) -> float:
        ts = float(self._clock()) if now is None else float(now)
        return max(0.0, self._backoff_until - ts)

    def record_success(self) -> None:
        """Reset consecutive LLM failure counter and circuit-breaker backoff after a healthy call."""
        self._consecutive_failures = 0
        self._backoff_until = 0.0

    def try_fallback_plan(
        self,
        event: IncidentEvent,
        plugin: DomainPlugin,
        tracker: RemediationTracker,
        *,
        config_drift: ConfigDriftResult | None = None,
        now: float | None = None,
    ) -> tuple[DiagnosisResult, ActionDecision, str, bool] | None:
        """Run opt-in deterministic fallback + PolicyEngine without calling the LLM."""
        if not self._config.deterministic_fallback:
            return None
        ts = float(self._clock()) if now is None else float(now)
        fallback_diag = self._fallback_diagnoser.diagnose(event)
        if fallback_diag is None:
            return None
        fallback_plan = self._policy_engine.decide(
            domain=event.domain,
            target=event.target,
            diagnosis=fallback_diag,
            auto_remediate_allowed=event.auto_remediate_allowed,
            attempt_history=tracker.failed_attempts(ts),
            tiers=list(plugin.remediation_tiers),
            max_attempts=self._config.max_escalation_attempts,
            policy_note=event.policy_note,
            config_drift=config_drift,
        )
        reason = f"[Deterministic Fallback - LLM unavailable] {fallback_plan.reason}"
        return fallback_diag, fallback_plan.to_action_decision(), reason, True

    def handle_failure(
        self,
        event: IncidentEvent,
        plugin: DomainPlugin,
        tracker: RemediationTracker,
        error: Exception,
        incident_id: str,
        *,
        config_drift: ConfigDriftResult | None = None,
    ) -> tuple[DiagnosisResult, ActionDecision, str, bool] | None:
        """Track consecutive LLM errors, open threshold-gated backoff, emit alerts, and run opt-in fallback."""
        now = float(self._clock())
        self._consecutive_failures += 1
        err_text = str(error)
        self._audit.log_error(
            f"agent:{event.domain}",
            err_text,
            domain=event.domain,
            target=event.target,
            incident_id=incident_id,
        )

        fallback_result = self.try_fallback_plan(
            event,
            plugin,
            tracker,
            config_drift=config_drift,
            now=now,
        )

        if self._consecutive_failures >= self._config.llm_failure_threshold:
            if self._config.llm_backoff_base > 0.0 and self._config.llm_backoff_max > 0.0:
                exponent = min(self._consecutive_failures - self._config.llm_failure_threshold, 10)
                delay = min(
                    self._config.llm_backoff_base * (2**exponent),
                    self._config.llm_backoff_max,
                )
                self._backoff_until = now + delay

            cooldown_elapsed = (
                self._last_alert_ts <= 0.0
                or (now - self._last_alert_ts) >= self._config.llm_alert_cooldown
            )
            if cooldown_elapsed:
                alert_reason = (
                    f"[llm_unavailable] {self._consecutive_failures} consecutive LLM failures "
                    f"(latest on {event.domain}:{event.target}): {err_text}"
                )
                alert = self._notifier.send_detailed(
                    iface=event.target,
                    reason=alert_reason,
                    dry_run=self._config.dry_run or self._config.shadow,
                    domain="llm",
                )
                self._last_alert_ts = now
                self._audit.log_llm_unavailable(
                    domain=event.domain,
                    target=event.target,
                    consecutive_failures=self._consecutive_failures,
                    error=err_text,
                    notified=alert.notified,
                    fallback_action=fallback_result[1].action if fallback_result is not None else None,
                    incident_id=incident_id,
                )

        return fallback_result
