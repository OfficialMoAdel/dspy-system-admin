"""WiFi domain plugin wrapping the MT7925 monitor, log collector, and verifier."""
from __future__ import annotations

from typing import ClassVar

from ..config.constants import (
    DEFAULT_GATEWAY,
    DEFAULT_INTERFACE,
    DEFAULT_MAX_FAILURES,
    KNOWN_WIFI_ISSUES,
    REMEDIATION_TIERS,
)
from ..shared.log_collector import LogCollector, SimulatedLogCollector
from .base import DomainPlugin, HealthCandidate, HealthCheckResult, IncidentEvent, PluginVerification
from .monitor import NetworkMonitor, SimulatedNetworkMonitor
from .verifier import NetworkVerifier, SimulatedNetworkVerifier


class WiFiPlugin(DomainPlugin):
    """Domain plugin for Linux WiFi interface monitoring and tiered recovery."""

    name = "wifi"
    known_issues = KNOWN_WIFI_ISSUES
    remediation_tiers: ClassVar[tuple[str, ...]] = tuple(REMEDIATION_TIERS)
    allowed_action_names: ClassVar[tuple[str, ...]] = (
        "wifi_reset",
        "nmcli_reconnect",
        "driver_reload",
        "wifi_up",
    )

    def __init__(
        self,
        iface: str = DEFAULT_INTERFACE,
        gateway: str = DEFAULT_GATEWAY,
        max_failures: int = DEFAULT_MAX_FAILURES,
        simulate: bool = False,
    ):
        self.simulate = simulate
        if simulate:
            self.monitor: NetworkMonitor = SimulatedNetworkMonitor(
                iface=iface, interval=0.0, max_failures=max_failures
            )
            self.iface = self.monitor.iface
            self.log_collector: LogCollector = SimulatedLogCollector(iface=self.iface)
            self.verifier: NetworkVerifier = SimulatedNetworkVerifier(
                monitor=self.monitor, gateway=gateway
            )
        else:
            self.monitor = NetworkMonitor(
                iface=iface, interval=0.0, max_failures=max_failures
            )
            self.iface = self.monitor.iface
            self.log_collector = LogCollector(iface=self.iface)
            self.verifier = NetworkVerifier(monitor=self.monitor, gateway=gateway)

    def check_health_detailed(self) -> HealthCheckResult:
        m, poll_ok = self.monitor.collect_detailed()
        if not poll_ok:
            return HealthCheckResult(
                triggered_candidates=[],
                anomalous_targets=set(),
                poll_ok=False,
                failed_targets={self.monitor.iface},
            )
        anomalous, triggered = self.monitor.check_sample_detailed(m)
        anomalous_targets = {m.interface} if anomalous else set()
        if not triggered:
            return HealthCheckResult(
                triggered_candidates=[],
                anomalous_targets=anomalous_targets,
                poll_ok=True,
                failed_targets=set(),
            )
        return HealthCheckResult(
            triggered_candidates=[
                HealthCandidate(
                    domain=self.name,
                    target=m.interface,
                    metrics=m.to_dict(),
                    auto_remediate_allowed=True,
                )
            ],
            anomalous_targets=anomalous_targets,
            poll_ok=True,
            failed_targets=set(),
        )

    def check_health(self) -> list[HealthCandidate]:
        return self.check_health_detailed().triggered_candidates

    def collect_context(self, candidate: HealthCandidate) -> IncidentEvent:
        logs = candidate.precollected_logs if candidate.precollected_logs is not None else self.log_collector.collect()
        return IncidentEvent(
            domain=self.name,
            target=candidate.target,
            metrics=dict(candidate.metrics),
            recent_logs=logs,
            auto_remediate_allowed=candidate.auto_remediate_allowed,
            policy_note=candidate.policy_note,
        )

    def poll(self) -> list[IncidentEvent]:
        return [self.collect_context(c) for c in self.check_health()]

    def verify(self, target: str) -> PluginVerification:
        ver = self.verifier.verify()
        return PluginVerification(
            recovered=ver.recovered,
            details={
                "state": ver.metrics.state,
                "rx_mbps": ver.metrics.rx_mbps,
                "tx_mbps": ver.metrics.tx_mbps,
                "signal": ver.metrics.signal,
                "ping_ok": ver.ping_ok,
            },
        )

    def reset_target(self, target: str) -> None:
        self.monitor.reset_failures()
