"""Base interfaces for modular Linux SysAdmin domain plugins."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar


@dataclass
class IncidentEvent:
    """Normalized anomaly event emitted by any domain plugin."""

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
    """Abstract base class for self-healing SysAdmin domain plugins."""

    name: str = "base"
    known_issues: str = ""
    remediation_tiers: ClassVar[tuple[str, ...]] = ()
    allowed_action_names: ClassVar[tuple[str, ...]] = ()

    @abstractmethod
    def poll(self) -> list[IncidentEvent]:
        """Run one deterministic check cycle and return triggered incidents."""

    @abstractmethod
    def verify(self, target: str) -> PluginVerification:
        """Verify whether remediation restored healthy state for `target`."""

    @abstractmethod
    def reset_target(self, target: str) -> None:
        """Reset consecutive failure counters for `target` after handling."""
