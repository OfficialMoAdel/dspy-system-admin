#!/usr/bin/env python3
"""Simple fallback network watchdog - restarts WiFi when gateway ping fails."""
from __future__ import annotations

import logging
import subprocess
import threading
import time

from ..config.constants import DEFAULT_GATEWAY, DEFAULT_INTERFACE
from ..shared.distro import resolve_binary
from ..shared.net import ping_host

log = logging.getLogger(__name__)

DEFAULT_INTERVAL = 10
DEFAULT_FAILURES = 3
DEFAULT_COOLDOWN = 60
DEFAULT_POST_RESET_SLEEP = 10
CMD_TIMEOUT_SEC = 15


def ping(host: str, iface: str | None = None, timeout: int = 2) -> bool:
    """Return True if host is reachable (with strict subprocess timeout)."""
    return ping_host(host, iface=iface, timeout=timeout)


def reset_wifi(iface: str) -> bool:
    """Reset WiFi interface (down then up) with resolved binary paths and timeouts."""
    sudo_bin = resolve_binary("sudo", "/usr/bin/sudo")
    ip_bin = resolve_binary("ip", "/usr/sbin/ip")
    try:
        subprocess.run(
            [sudo_bin, "-n", ip_bin, "link", "set", iface, "down"],
            check=True,
            timeout=CMD_TIMEOUT_SEC,
        )
        time.sleep(1)
        subprocess.run(
            [sudo_bin, "-n", ip_bin, "link", "set", iface, "up"],
            check=True,
            timeout=CMD_TIMEOUT_SEC,
        )
        return True
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError) as e:
        log.error("Reset failed: %s", e)
        return False


def run(
    gateway: str = DEFAULT_GATEWAY,
    iface: str = DEFAULT_INTERFACE,
    interval: int = DEFAULT_INTERVAL,
    max_failures: int = DEFAULT_FAILURES,
    cooldown: int = DEFAULT_COOLDOWN,
    post_reset_sleep: int = DEFAULT_POST_RESET_SLEEP,
    max_cycles: int = 0,
    stop_event: threading.Event | None = None,
):
    """Main watchdog loop (supports graceful stop_event and bounded max_cycles)."""
    ev = stop_event or threading.Event()
    failures = 0
    last_reset = 0.0
    cycles = 0
    log.info("Watching %s, pinging %s every %ds", iface, gateway, interval)

    while not ev.is_set():
        if ping(gateway, iface=iface):
            if failures > 0:
                log.info("Connection restored")
            failures = 0
        else:
            failures += 1
            log.warning("Ping failed (%d/%d)", failures, max_failures)

            if failures >= max_failures:
                now = time.monotonic()
                if last_reset == 0.0 or (now - last_reset) > cooldown:
                    log.warning("Connection lost, resetting %s", iface)
                    if reset_wifi(iface):
                        log.info("Reset complete")
                        last_reset = time.monotonic()
                        failures = 0
                        ev.wait(timeout=post_reset_sleep)
                else:
                    remain = int(cooldown - (now - last_reset))
                    log.info("Cooldown active, %ds remaining", remain)

        cycles += 1
        if max_cycles > 0 and cycles >= max_cycles:
            break
        ev.wait(timeout=interval)
