#!/usr/bin/env python3
"""Simple network watchdog - restarts WiFi when connection is lost."""
from __future__ import annotations

import argparse
import logging
import subprocess
import time

log = logging.getLogger(__name__)

DEFAULT_GATEWAY = "192.168.8.1"
DEFAULT_INTERFACE = "wlP9s9"
DEFAULT_INTERVAL = 10
DEFAULT_FAILURES = 3
DEFAULT_COOLDOWN = 60
DEFAULT_POST_RESET_SLEEP = 10


def ping(host: str, timeout: int = 2) -> bool:
    """Return True if host is reachable."""
    try:
        subprocess.run(
            ["ping", "-c", "1", "-W", str(timeout), host],
            capture_output=True,
            check=True,
        )
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def reset_wifi(iface: str) -> bool:
    """Reset WiFi interface (down then up)."""
    try:
        subprocess.run(
            ["/usr/bin/sudo", "-n", "/usr/sbin/ip", "link", "set", iface, "down"],
            check=True,
        )
        time.sleep(1)
        subprocess.run(
            ["/usr/bin/sudo", "-n", "/usr/sbin/ip", "link", "set", iface, "up"],
            check=True,
        )
        return True
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        log.error("Reset failed: %s", e)
        return False


def run(
    gateway: str,
    iface: str,
    interval: int,
    max_failures: int,
    cooldown: int,
    post_reset_sleep: int,
):
    """Main watchdog loop."""
    failures = 0
    last_reset = 0.0
    log.info("Watching %s, pinging %s every %ds", iface, gateway, interval)

    while True:
        if ping(gateway):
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
                        last_reset = now
                        failures = 0
                        time.sleep(post_reset_sleep)
                else:
                    remain = int(cooldown - (now - last_reset))
                    log.info("Cooldown active, %ds remaining", remain)

        time.sleep(interval)


def main():
    ap = argparse.ArgumentParser(description="Network watchdog")
    ap.add_argument("--gateway", default=DEFAULT_GATEWAY)
    ap.add_argument("--interface", default=DEFAULT_INTERFACE)
    ap.add_argument("--interval", type=int, default=DEFAULT_INTERVAL)
    ap.add_argument("--failures", type=int, default=DEFAULT_FAILURES)
    ap.add_argument("--cooldown", type=int, default=DEFAULT_COOLDOWN)
    ap.add_argument("--post-reset-sleep", type=int, default=DEFAULT_POST_RESET_SLEEP)
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s: %(message)s",
    )
    run(
        args.gateway,
        args.interface,
        args.interval,
        args.failures,
        args.cooldown,
        args.post_reset_sleep,
    )


if __name__ == "__main__":
    main()
