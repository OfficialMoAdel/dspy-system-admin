"""Closed-loop post-remediation verification (metrics + gateway ping)."""
from __future__ import annotations

import logging
import platform
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass

from .constants import DEFAULT_GATEWAY
from .monitor import Metrics, NetworkMonitor

log = logging.getLogger(__name__)


@dataclass
class VerificationResult:
    recovered: bool
    metrics: Metrics
    ping_ok: bool


class NetworkVerifier:
    """Verifies whether a remediation action actually restored healthy WiFi connectivity."""

    def __init__(
        self,
        monitor: NetworkMonitor,
        gateway: str = DEFAULT_GATEWAY,
        ping_timeout: int = 2,
    ):
        self.monitor = monitor
        self.gateway = gateway
        self.ping_timeout = max(1, int(ping_timeout))

    def ping_gateway(self) -> bool:
        """Cross-platform single-packet ping check to the default gateway."""
        is_windows = platform.system().lower() == "windows"
        if is_windows:
            cmd = ["ping", "-n", "1", "-w", str(self.ping_timeout * 1000), self.gateway]
        else:
            cmd = ["ping", "-c", "1", "-W", str(self.ping_timeout), self.gateway]
        try:
            subprocess.run(cmd, capture_output=True, check=True, timeout=self.ping_timeout + 3)
            return True
        except Exception:
            return False

    def verify(self) -> VerificationResult:
        """Collect fresh metrics and verify both link health and gateway reachability."""
        m = self.monitor.collect()
        metrics_ok = not self.monitor.detect_anomaly(m)
        ping_ok = self.ping_gateway() if metrics_ok else False
        recovered = metrics_ok and ping_ok
        log.info(
            "Verification result: recovered=%s (state=%s, rx=%.1f, tx=%.1f, ping_ok=%s)",
            recovered,
            m.state,
            m.rx_mbps,
            m.tx_mbps,
            ping_ok,
        )
        return VerificationResult(recovered=recovered, metrics=m, ping_ok=ping_ok)


class SimulatedNetworkVerifier(NetworkVerifier):
    """Cross-platform verifier simulator for testing closed-loop & escalation on Windows."""

    def __init__(
        self,
        monitor: NetworkMonitor,
        outcomes: Iterable[VerificationResult] | None = None,
        gateway: str = DEFAULT_GATEWAY,
    ):
        super().__init__(monitor=monitor, gateway=gateway)
        self._outcomes = list(outcomes) if outcomes is not None else [
            VerificationResult(
                recovered=True,
                metrics=Metrics(monitor.iface, "up", 580.0, 576.0, -44),
                ping_ok=True,
            )
        ]
        self._index = 0

    def verify(self) -> VerificationResult:
        res = self._outcomes[self._index % len(self._outcomes)]
        self._index += 1
        log.info(
            "Simulated verification #%d: recovered=%s (rx=%.1f, ping_ok=%s)",
            self._index,
            res.recovered,
            res.metrics.rx_mbps,
            res.ping_ok,
        )
        return res
