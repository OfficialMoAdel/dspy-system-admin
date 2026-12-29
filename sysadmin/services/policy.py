"""Deterministic PolicyEngine mapping structured diagnoses + attempt history to safe remediation plans."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..config.constants import (
    DEFAULT_MAX_ESCALATION_ATTEMPTS,
    REMEDIATION_TIERS_BY_DOMAIN,
    get_action_spec,
)
from .escalation import AttemptRecord
from .signatures import ActionDecision, AllowedActionName, DiagnosisResult

if TYPE_CHECKING:
    from .config_drift import ConfigDriftResult


def format_config_drift_escalation_reason(
    domain: str,
    target: str,
    issue_type: str,
    severity: str,
    drift_detail: str,
) -> str:
    """Format canonical Config-Drift Gate escalation reason shared across PolicyEngine and orchestrator."""
    return (
        f"[Config-Drift Gate] {domain}:{target} "
        f"({issue_type}/{severity}): {drift_detail} — "
        "blocking auto-restart as likely config/deployment regression"
    )

# Explicit per-domain mapping from issue_type to initial automated action (None = always escalate)
DOMAIN_ISSUE_TO_ACTION: dict[str, dict[str, AllowedActionName | None]] = {
    "wifi": {
        "wifi_rx_degraded": "wifi_reset",
        "interface_down": "wifi_up",
        "auth_or_dhcp_error": "nmcli_reconnect",
        "firmware_hang": "driver_reload",
    },
    "systemd": {
        "service_crash": "service_restart",
        "service_oom": "service_restart",  # Allowed at most once; repeated OOM escalates
        "service_config_error": None,
        "service_dependency_error": None,
    },
    "disk": {
        "disk_journal_bloat": "journal_vacuum",
        "disk_cache_bloat": "pkg_cache_clean",
        "disk_inode_exhaustion": None,
        "disk_data_growth": None,
    },
}


@dataclass(frozen=True)
class ActionPlan:
    """Deterministic remediation plan emitted by PolicyEngine."""

    action: AllowedActionName
    reason: str
    escalate: bool = False
    confidence: float = 1.0
    tier: int = 0

    def to_action_decision(self) -> ActionDecision:
        """Convert plan into an ActionDecision record for audit/eval compatibility."""
        return ActionDecision(action=self.action, confidence=self.confidence)


class PolicyEngine:
    """Deterministic, zero-LLM policy router preventing cross-domain action hallucinations."""

    def decide(
        self,
        domain: str,
        target: str,
        diagnosis: DiagnosisResult,
        *,
        auto_remediate_allowed: bool = True,
        attempt_history: Sequence[AttemptRecord] | None = None,
        tiers: Sequence[str] | None = None,
        max_attempts: int = DEFAULT_MAX_ESCALATION_ATTEMPTS,
        policy_note: str = "",
        config_drift: ConfigDriftResult | None = None,
    ) -> ActionPlan:
        """Map a structured DiagnosisResult and attempt history to an ActionPlan."""
        # 1. Healthy diagnosis -> no action
        if not diagnosis.issue_detected or diagnosis.issue_type == "none":
            return ActionPlan(action="none", reason="No issue detected", escalate=False, tier=0)

        # 2. Hybrid monitor-only gate (unlisted service / non-whitelisted mount)
        if not auto_remediate_allowed:
            suffix = f" ({policy_note})" if policy_note else ""
            return ActionPlan(
                action="escalate",
                reason=(
                    f"[Hybrid Policy - Monitor Only] {domain}:{target} "
                    f"({diagnosis.issue_type}/{diagnosis.severity}){suffix}"
                ),
                escalate=True,
                tier=4,
            )

        # 2b. Config-Drift Gate (P3-1): block auto-restart when watched service config recently changed
        if domain == "systemd" and config_drift is not None and config_drift.drifted:
            return ActionPlan(
                action="escalate",
                reason=format_config_drift_escalation_reason(
                    domain=domain,
                    target=target,
                    issue_type=diagnosis.issue_type,
                    severity=diagnosis.severity,
                    drift_detail=config_drift.summary(),
                ),
                escalate=True,
                tier=4,
            )

        # 3. Domain + issue_type deterministic lookup (blocks cross-domain issue/action mismatch)
        domain_map = DOMAIN_ISSUE_TO_ACTION.get(domain)
        if domain_map is None:
            return ActionPlan(
                action="escalate",
                reason=f"[Policy Guard] Unsupported domain '{domain}' for target '{target}'",
                escalate=True,
                tier=4,
            )

        if diagnosis.issue_type not in domain_map:
            return ActionPlan(
                action="escalate",
                reason=(
                    f"[Policy Guard] Cross-domain or unknown issue_type '{diagnosis.issue_type}' "
                    f"for domain '{domain}' on '{target}'"
                ),
                escalate=True,
                tier=4,
            )

        proposed = domain_map[diagnosis.issue_type]
        if proposed is None:
            return ActionPlan(
                action="escalate",
                reason=(
                    f"[Issue Policy - {diagnosis.issue_type}] {domain}:{target} "
                    f"({diagnosis.severity}) requires human intervention"
                ),
                escalate=True,
                tier=4,
            )

        # 4. Attempt history, permission-error halt, OOM cap, and tier promotion
        failed = [a for a in (attempt_history or ()) if not a.recovered]
        if any(a.permission_error for a in failed):
            return ActionPlan(
                action="escalate",
                reason=(
                    f"[Sudoers Permission Error] Prior permission denial on {domain}:{target}; "
                    "halting tier promotion"
                ),
                escalate=True,
                tier=4,
            )

        if len(failed) >= max_attempts:
            return ActionPlan(
                action="escalate",
                reason=(
                    f"Exhausted {max_attempts} unrecovered remediation attempts "
                    f"for {domain}:{target}"
                ),
                escalate=True,
                tier=4,
            )

        if diagnosis.issue_type == "service_oom" and len(failed) >= 1:
            return ActionPlan(
                action="escalate",
                reason=(
                    f"[Issue Policy - service_oom] Repeated OOM termination on {domain}:{target}; "
                    "escalating after initial restart"
                ),
                escalate=True,
                tier=4,
            )

        domain_tiers = (
            tuple(tiers) if tiers is not None else tuple(REMEDIATION_TIERS_BY_DOMAIN.get(domain, ()))
        )
        tried = {a.action for a in failed if a.executed}
        promoted_from: str | None = None

        if proposed in tried:
            if proposed in domain_tiers:
                idx = domain_tiers.index(proposed)
                next_tier = next((c for c in domain_tiers[idx + 1 :] if c not in tried), None)
            else:
                next_tier = next((c for c in domain_tiers if c not in tried), None)

            if next_tier is None:
                return ActionPlan(
                    action="escalate",
                    reason=(
                        f"All remediation tiers exhausted for {domain}:{target} "
                        f"after failed '{proposed}'"
                    ),
                    escalate=True,
                    tier=4,
                )
            promoted_from = proposed
            proposed = next_tier  # type: ignore[assignment]

        # 5. Structural cross-domain & auto_remediate guard
        spec = get_action_spec(proposed)
        if spec is None or spec.domain != domain or not spec.auto_remediate:
            return ActionPlan(
                action="escalate",
                reason=(
                    f"[Policy Guard] Blocked disallowed or cross-domain action '{proposed}' "
                    f"for domain '{domain}'"
                ),
                escalate=True,
                tier=4,
            )

        tier = spec.tier
        if promoted_from is not None:
            reason = (
                f"Tier {tier} policy promotion '{promoted_from}' -> '{proposed}' "
                f"for {domain}:{target} ({diagnosis.issue_type}/{diagnosis.severity})"
            )
        else:
            reason = (
                f"Tier {tier} policy action '{proposed}' "
                f"for {domain}:{target} ({diagnosis.issue_type}/{diagnosis.severity})"
            )

        return ActionPlan(action=proposed, reason=reason, escalate=False, tier=tier)
