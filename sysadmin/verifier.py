"""Closed-loop post-remediation verification (metrics + interface-pinned gateway ping)."""
from __future__ import annotations

import logging
import platform
import re
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass

from .constants import DEFAULT_GATEWAY
from .distro import resolve_binary
from .monitor import Metrics, NetworkMonitor

log = logging.getLogger(__name__)

_ROUTE_VIA_RE = re.compile(r"\bdefault\s+via\s+([0-9a-fA-F.:]+)\b")


def detect_default_gateway(iface: str | None = None) -> str | None:
    """Auto-detect the default gateway IP from the Linux routing table."""
    ip_bin = resolve_binary("ip", "/usr/sbin/ip")
    cmds: list[list[str]] = []
    if iface:
        cmds.append([ip_bin, "route", "show", "default", "dev", iface])
    cmds.append([ip_bin, "route", "show", "default"])

    for cmd in cmds:
        try:
            r = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=3)
            if r.returncode != 0:
                continue
            m = _ROUTE_VIA_RE.search(r.stdout or "")
            if m:
                return m.group(1)
        except Exception as e:
            log.debug("Gateway auto-detection failed for %s: %s", cmd, e)
    return None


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
        gateway: str | None = DEFAULT_GATEWAY,
        ping_timeout: int = 2,
    ):
        self.monitor = monitor
        self.gateway = (gateway or "").strip()
        self.ping_timeout = max(1, int(ping_timeout))

    def _resolve_gateway(self) -> str:
        if self.gateway:
            return self.gateway
        detected = detect_default_gateway(self.monitor.iface)
        if detected:
            return detected
        return DEFAULT_GATEWAY

    def ping_gateway(self) -> bool:
        """Cross-platform single-packet ping check pinned to `monitor.iface` on Linux."""
        gw = self._resolve_gateway()
        is_windows = platform.system().lower() == "windows"
        if is_windows:
            cmd = ["ping", "-n", "1", "-w", str(self.ping_timeout * 1000), gw]
        else:
            cmd = ["ping"]
            if self.monitor.iface:
                cmd.extend(["-I", self.monitor.iface])
            cmd.extend(["-c", "1", "-W", str(self.ping_timeout), gw])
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
