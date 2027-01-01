"""Network monitor for WiFi health (Linux live + cross-platform simulator)."""
from __future__ import annotations

import logging
import re
import subprocess
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from ..config.constants import (
    DEFAULT_MAX_FAILURES,
    DEFAULT_POLL_INTERVAL,
    DEFAULT_RX_THRESHOLD,
    DEFAULT_TX_RX_RATIO,
)
from ..config.constants import DEFAULT_MIN_TX_MBPS as DEFAULT_MIN_TX_MBPS
from ..shared.distro import resolve_binary
from ..shared.validation import SAFE_IFACE_RE

log = logging.getLogger(__name__)

_BITRATE_RE_TEMPLATE = r"{label} bitrate:\s+([\d.]+)(?:\s*(kBit/s|MBit/s|GBit/s))?"


def _parse_bitrate_mbps(out: str, label: str) -> float:
    m = re.search(_BITRATE_RE_TEMPLATE.format(label=label), out, re.IGNORECASE)
    if not m:
        return 0.0
    val = float(m.group(1))
    unit = (m.group(2) or "MBit/s").lower()
    if unit == "kbit/s":
        return round(val / 1000.0, 4)
    if unit == "gbit/s":
        return round(val * 1000.0, 4)
    return val


@dataclass
class Metrics:
    interface: str
    state: str
    rx_mbps: float
    tx_mbps: float
    signal: int

    def to_dict(self) -> dict:
        return {
            "interface": self.interface,
            "state": self.state,
            "rx_mbps": self.rx_mbps,
            "tx_mbps": self.tx_mbps,
            "signal": self.signal,
        }


class NetworkMonitor:
    def __init__(
        self,
        iface: str,
        interval: float = DEFAULT_POLL_INTERVAL,
        rx_threshold: float = DEFAULT_RX_THRESHOLD,
        ratio_threshold: float = DEFAULT_TX_RX_RATIO,
        max_failures: int = DEFAULT_MAX_FAILURES,
        min_tx_mbps: float = DEFAULT_MIN_TX_MBPS,
    ):
        clean_iface = str(iface or "").strip()
        if not SAFE_IFACE_RE.match(clean_iface):
            raise ValueError(f"Invalid WiFi interface name: {iface!r}")
        self.iface = clean_iface
        self.interval = interval
        self.rx_thresh = rx_threshold
        self.ratio_thresh = ratio_threshold
        self.min_tx_mbps = float(min_tx_mbps)
        self.max_failures = max(1, int(max_failures))
        self._consecutive_failures = 0
        self._running = False
        self._stop_event = threading.Event()

    def _get_state_checked(self) -> tuple[str, bool]:
        if not SAFE_IFACE_RE.match(self.iface):
            log.warning("Refusing invalid WiFi interface name for operstate read: %r", self.iface)
            return "unknown", False
        p = Path(f"/sys/class/net/{self.iface}/operstate")
        try:
            state = p.read_text(encoding="utf-8").strip()
            return (state, True) if state else ("unknown", False)
        except Exception as e:
            log.warning("WiFi operstate read failed for %s: %s", self.iface, e)
            return "unknown", False

    def _get_state(self) -> str:
        state, _ok = self._get_state_checked()
        return state

    def _get_link_info_checked(self) -> tuple[float, float, int, bool]:
        iw_bin = resolve_binary("iw", "/usr/sbin/iw")
        try:
            r = subprocess.run(
                [iw_bin, "dev", self.iface, "link"],
                check=False,
                capture_output=True,
                text=True,
                timeout=5,
            )
            if r.returncode != 0:
                log.warning("iw dev %s link exited with rc=%d", self.iface, r.returncode)
                return 0.0, 0.0, -100, False
            out = r.stdout or ""
        except Exception as e:
            log.warning("iw dev %s link failed: %s", self.iface, e)
            return 0.0, 0.0, -100, False
        rx = _parse_bitrate_mbps(out, "rx")
        tx = _parse_bitrate_mbps(out, "tx")
        sig = re.search(r"signal:\s+(-?\d+)", out)
        return (
            rx,
            tx,
            int(sig.group(1)) if sig else -100,
            True,
        )

    def _get_link_info(self) -> tuple[float, float, int]:
        rx, tx, sig, _ok = self._get_link_info_checked()
        return rx, tx, sig

    def collect_detailed(self) -> tuple[Metrics, bool]:
        """Collect WiFi metrics alongside ``poll_ok``.

        ``operstate`` must succeed for a valid poll; when the interface is ``up``,
        ``iw dev <iface> link`` must also succeed so missing/timed-out ``iw`` does
        not fabricate a 0.0/0.0 Mbps anomaly. When ``operstate != "up"`` (e.g.
        ``down`` or ``dormant``), ``iw`` routinely exits non-zero and must not
        suppress ``interface_down`` detection.
        """
        state, state_ok = self._get_state_checked()
        rx, tx, sig, link_ok = self._get_link_info_checked()
        poll_ok = state_ok and (state != "up" or link_ok)
        return Metrics(self.iface, state, rx, tx, sig), poll_ok

    def collect(self) -> Metrics:
        m, _ok = self.collect_detailed()
        return m

    def detect_anomaly(self, m: Metrics) -> bool:
        if m.state != "up":
            log.info("Anomaly detected: state=%s", m.state)
            return True
        if m.rx_mbps == 0.0 and m.tx_mbps == 0.0:
            log.info("Anomaly detected: interface up but link disconnected (0.0/0.0 Mbps)")
            return True
        if m.rx_mbps < self.rx_thresh and m.tx_mbps >= self.min_tx_mbps:
            ratio = m.tx_mbps / max(m.rx_mbps, 0.1)
            if ratio > self.ratio_thresh:
                log.info("Anomaly detected: TX/RX=%.1f", ratio)
                return True
        return False

    def reset_failures(self):
        self._consecutive_failures = 0

    def check_sample_detailed(self, m: Metrics) -> tuple[bool, bool]:
        """Evaluate one sample and return ``(is_anomalous, triggered)``."""
        if self.detect_anomaly(m):
            self._consecutive_failures += 1
            log.warning(
                "Consecutive anomaly %d/%d on %s",
                self._consecutive_failures,
                self.max_failures,
                m.interface,
            )
            return True, self._consecutive_failures >= self.max_failures

        if self._consecutive_failures > 0:
            log.info("Interface %s returned to healthy state", m.interface)
        self._consecutive_failures = 0
        return False, False

    def check_sample(self, m: Metrics) -> bool:
        """Evaluate one sample and return True only when consecutive failures reach max_failures."""
        _anomalous, triggered = self.check_sample_detailed(m)
        return triggered

    def run_loop(
        self,
        on_anomaly: Callable[[Metrics], None],
        max_cycles: int = 0,
    ):
        self._running = True
        self._stop_event.clear()
        cycles = 0
        log.info(
            "Starting monitor for %s (interval=%.1fs, max_failures=%d)",
            self.iface,
            self.interval,
            self.max_failures,
        )
        while self._running and not self._stop_event.is_set():
            m = self.collect()
            if self.check_sample(m):
                on_anomaly(m)
            cycles += 1
            if max_cycles > 0 and cycles >= max_cycles:
                log.info("Reached max_cycles=%d, stopping monitor", max_cycles)
                break
            if self._running and self.interval > 0:
                self._stop_event.wait(timeout=self.interval)

    def stop(self):
        self._running = False
        self._stop_event.set()


class SimulatedNetworkMonitor(NetworkMonitor):
    """Cross-platform monitor simulator for testing on Windows/macOS without Linux WiFi hardware."""

    def __init__(
        self,
        iface: str,
        interval: float = 1.0,
        rx_threshold: float = DEFAULT_RX_THRESHOLD,
        ratio_threshold: float = DEFAULT_TX_RX_RATIO,
        max_failures: int = DEFAULT_MAX_FAILURES,
        samples: Iterable[Metrics] | None = None,
    ):
        super().__init__(
            iface=iface,
            interval=interval,
            rx_threshold=rx_threshold,
            ratio_threshold=ratio_threshold,
            max_failures=max_failures,
        )
        self._samples = list(samples) if samples is not None else self._default_scenario(iface)
        self._index = 0

    @staticmethod
    def _default_scenario(iface: str) -> list[Metrics]:
        return [
            Metrics(iface, "up", 540.0, 576.0, -44),
            Metrics(iface, "up", 6.0, 258.0, -45),
            Metrics(iface, "up", 510.0, 540.0, -45),
            Metrics(iface, "up", 6.0, 258.0, -45),
            Metrics(iface, "up", 6.0, 260.0, -46),
            Metrics(iface, "up", 6.0, 258.0, -45),
            Metrics(iface, "up", 6.0, 258.0, -45),
            Metrics(iface, "up", 600.0, 576.0, -44),
        ]

    def collect(self) -> Metrics:
        m = self._samples[self._index % len(self._samples)]
        self._index += 1
        log.info("Simulated sample #%d: %s", self._index, m)
        return m

    def collect_detailed(self) -> tuple[Metrics, bool]:
        return self.collect(), True
