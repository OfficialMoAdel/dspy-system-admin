"""WiFi domain plugin wrapping the MT7925 monitor, log collector, and verifier."""
from __future__ import annotations

from typing import ClassVar

from ..constants import (
    DEFAULT_GATEWAY,
    DEFAULT_INTERFACE,
    DEFAULT_MAX_FAILURES,
    KNOWN_WIFI_ISSUES,
    REMEDIATION_TIERS,
)
from ..log_collector import LogCollector, SimulatedLogCollector
from ..monitor import NetworkMonitor, SimulatedNetworkMonitor
from ..verifier import NetworkVerifier, SimulatedNetworkVerifier
from .base import DomainPlugin, IncidentEvent, PluginVerification


class WiFiPlugin(DomainPlugin):
    """Domain plugin for Linux WiFi interface monitoring and tiered recovery."""

    name = "wifi"
    known_issues = KNOWN_WIFI_ISSUES
    remediation_tiers: ClassVar[tuple[str, ...]] = tuple(REMEDIATION_TIERS)
    allowed_action_names: ClassVar[tuple[str, ...]] = (
        "wifi_reset",
        "nmcli_reconnect",
        "driver_reload",
        "wifi_down",
        "wifi_up",
    )

    def __init__(
        self,
        iface: str = DEFAULT_INTERFACE,
        gateway: str = DEFAULT_GATEWAY,
        max_failures: int = DEFAULT_MAX_FAILURES,
        simulate: bool = False,
    ):
        self.iface = iface
        self.simulate = simulate
        if simulate:
            self.monitor: NetworkMonitor = SimulatedNetworkMonitor(
                iface=iface, interval=0.0, max_failures=max_failures
            )
            self.log_collector: LogCollector = SimulatedLogCollector(iface=iface)
            self.verifier: NetworkVerifier = SimulatedNetworkVerifier(
                monitor=self.monitor, gateway=gateway
            )
        else:
            self.monitor = NetworkMonitor(
                iface=iface, interval=0.0, max_failures=max_failures
            )
            self.log_collector = LogCollector(iface=iface)
            self.verifier = NetworkVerifier(monitor=self.monitor, gateway=gateway)

    def poll(self) -> list[IncidentEvent]:
        m = self.monitor.collect()
        if not self.monitor.check_sample(m):
            return []
        logs = self.log_collector.collect()
        return [
            IncidentEvent(
                domain=self.name,
                target=m.interface,
                metrics=m.to_dict(),
                recent_logs=logs,
                auto_remediate_allowed=True,
            )
        ]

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
