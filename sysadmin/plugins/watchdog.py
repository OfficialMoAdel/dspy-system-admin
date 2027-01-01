#!/usr/bin/env python3
"""Simple fallback network watchdog - restarts WiFi when gateway ping fails (zero LLM required)."""
from __future__ import annotations

import logging
import subprocess
import threading
import time
from typing import TYPE_CHECKING

from ..config.constants import DEFAULT_GATEWAY, DEFAULT_INTERFACE
from ..shared.distro import resolve_binary
from ..shared.net import ping_host
from ..shared.validation import SAFE_IFACE_RE

if TYPE_CHECKING:
    from ..storage.audit import AuditLogger

log = logging.getLogger(__name__)

DEFAULT_INTERVAL = 10
DEFAULT_FAILURES = 3
DEFAULT_COOLDOWN = 60
DEFAULT_POST_RESET_SLEEP = 10
CMD_TIMEOUT_SEC = 15
DEFAULT_UP_RETRIES = 2


def _validate_iface(iface: str) -> str:
    clean = str(iface or "").strip()
    if not clean or not SAFE_IFACE_RE.match(clean):
        raise ValueError(
            f"Invalid WiFi interface '{iface}': must start with an alphanumeric character "
            "and contain no path traversal or shell metacharacters."
        )
    return clean


def ping(host: str, iface: str | None = None, timeout: int = 2) -> bool:
    """Return True if host is reachable (with strict subprocess timeout)."""
    clean_iface = _validate_iface(iface) if iface is not None else None
    return ping_host(host, iface=clean_iface, timeout=timeout)


def reset_wifi(
    iface: str,
    *,
    up_retries: int = DEFAULT_UP_RETRIES,
    retry_delay: float = 1.0,
    audit: AuditLogger | None = None,
) -> bool:
    """Reset WiFi interface (down then up, retrying ``up`` on failure) with resolved binary paths."""
    clean_iface = _validate_iface(iface)
    sudo_bin = resolve_binary("sudo", "/usr/bin/sudo")
    ip_bin = resolve_binary("ip", "/usr/sbin/ip")
    down_cmd = [sudo_bin, "-n", ip_bin, "link", "set", clean_iface, "down"]
    up_cmd = [sudo_bin, "-n", ip_bin, "link", "set", clean_iface, "up"]

    if audit is not None:
        audit.log_intent(
            "wifi_reset",
            {"iface": clean_iface},
            [down_cmd, up_cmd],
            "watchdog gateway ping failure",
            domain="wifi",
            target=clean_iface,
        )

    try:
        subprocess.run(down_cmd, check=True, timeout=CMD_TIMEOUT_SEC)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError) as e:
        log.error("Reset down step failed for %s: %s", clean_iface, e)
        if audit is not None:
            audit.log_action(
                "wifi_reset",
                False,
                getattr(e, "returncode", -1),
                str(e),
                domain="wifi",
                target=clean_iface,
                failed_step=0,
            )
        return False

    if retry_delay > 0:
        time.sleep(retry_delay)

    attempts = max(1, 1 + max(0, int(up_retries)))
    last_err: Exception | None = None
    for attempt in range(attempts):
        try:
            subprocess.run(up_cmd, check=True, timeout=CMD_TIMEOUT_SEC)
            if audit is not None:
                audit.log_action(
                    "wifi_reset",
                    True,
                    0,
                    "",
                    domain="wifi",
                    target=clean_iface,
                )
            return True
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError) as e:
            last_err = e
            log.warning(
                "Reset up step failed for %s (attempt %d/%d): %s",
                clean_iface,
                attempt + 1,
                attempts,
                e,
            )
            if attempt + 1 < attempts and retry_delay > 0:
                time.sleep(retry_delay)

    log.error("Reset up step exhausted retries for %s: %s", clean_iface, last_err)
    if audit is not None:
        audit.log_action(
            "wifi_reset",
            False,
            getattr(last_err, "returncode", -1),
            str(last_err or "up failed"),
            domain="wifi",
            target=clean_iface,
            failed_step=1,
        )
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
    audit: AuditLogger | None = None,
):
    """Main watchdog loop (validates iface, supports graceful stop_event, optional audit, and max_cycles)."""
    clean_iface = _validate_iface(iface)
    ev = stop_event or threading.Event()
    failures = 0
    last_reset = 0.0
    cycles = 0
    log.info("Watching %s, pinging %s every %ds", clean_iface, gateway, interval)

    while not ev.is_set():
        if ping(gateway, iface=clean_iface):
            if failures > 0:
                log.info("Connection restored")
            failures = 0
        else:
            failures += 1
            log.warning("Ping failed (%d/%d)", failures, max_failures)

            if failures >= max_failures:
                now = time.monotonic()
                if last_reset == 0.0 or (now - last_reset) > cooldown:
                    log.warning("Connection lost, resetting %s", clean_iface)
                    if reset_wifi(clean_iface, audit=audit):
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
