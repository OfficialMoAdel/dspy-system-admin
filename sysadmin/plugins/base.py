"""Base interfaces for modular Linux SysAdmin domain plugins."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar


@dataclass
class HealthCandidate:
    """Lightweight triggered anomaly candidate returned by `check_health()` before expensive log collection."""

    domain: str
    target: str
    metrics: dict[str, Any]
    auto_remediate_allowed: bool = True
    policy_note: str = ""
    precollected_logs: str | None = None


@dataclass
class HealthCheckResult:
    """Detailed per-tick health check result preserving below-threshold anomalies and collector errors."""

    triggered_candidates: list[HealthCandidate] = field(default_factory=list)
    anomalous_targets: set[str] = field(default_factory=set)
    poll_ok: bool = True
    failed_targets: set[str] = field(default_factory=set)


@dataclass
class IncidentEvent:
    """Normalized anomaly event with collected diagnostic context, ready for IncidentDiagnoser."""

    domain: str
    target: str
    metrics: dict[str, Any]
    recent_logs: str
    auto_remediate_allowed: bool = True
    policy_note: str = ""


@dataclass
class PluginVerification:
    """Closed-loop post-remediation verification result for any domain."""

    recovered: bool
    details: dict[str, Any] = field(default_factory=dict)


class DomainPlugin(ABC):
    """Abstract base class for self-healing SysAdmin domain plugins.

    Plugins should separate cheap per-tick health checks (`check_health`) from
    expensive log/context collection (`collect_context`) so cooldown/halted
    targets incur zero `journalctl`/`systemctl show`/`du` subprocess overhead.
    """

    name: str = "base"
    known_issues: str = ""
    remediation_tiers: ClassVar[tuple[str, ...]] = ()
    allowed_action_names: ClassVar[tuple[str, ...]] = ()

    def check_health(self) -> list[HealthCandidate]:
        """Cheap per-tick check; defaults to wrapping `poll()` for simple/stub plugins."""
        return [
            HealthCandidate(
                domain=ev.domain,
                target=ev.target,
                metrics=ev.metrics,
                auto_remediate_allowed=ev.auto_remediate_allowed,
                policy_note=ev.policy_note,
                precollected_logs=ev.recent_logs,
            )
            for ev in self.poll()
        ]

    def check_health_detailed(self) -> HealthCheckResult:
        """Detailed per-tick check preserving below-threshold anomalies and collector failures.

        Defaults to wrapping ``check_health()`` so custom and stub plugins remain compatible.
        """
        candidates = self.check_health()
        return HealthCheckResult(
            triggered_candidates=candidates,
            anomalous_targets={c.target for c in candidates},
            poll_ok=True,
            failed_targets=set(),
        )

    def collect_context(self, candidate: HealthCandidate) -> IncidentEvent:
        """Lazily gather diagnostic logs/properties for a triggered, non-cooled-down candidate."""
        return IncidentEvent(
            domain=candidate.domain,
            target=candidate.target,
            metrics=candidate.metrics,
            recent_logs=candidate.precollected_logs or "",
            auto_remediate_allowed=candidate.auto_remediate_allowed,
            policy_note=candidate.policy_note,
        )

    @abstractmethod
    def poll(self) -> list[IncidentEvent]:
        """Run one full check + context collection cycle and return triggered incidents."""

    @abstractmethod
    def verify(self, target: str) -> PluginVerification:
        """Verify whether remediation restored healthy state for `target`."""

    @abstractmethod
    def reset_target(self, target: str) -> None:
        """Reset consecutive failure counters for `target` after handling."""
