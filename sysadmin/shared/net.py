"""Dependency-free cross-platform network reachability helpers (stdlib only)."""
from __future__ import annotations

import platform
import subprocess


def ping_host(host: str, *, iface: str | None = None, timeout: int = 2) -> bool:
    """Return True if ``host`` responds to a single ICMP echo (optionally pinned to ``iface`` on Linux)."""
    is_windows = platform.system().lower() == "windows"
    if is_windows:
        cmd = ["ping", "-n", "1", "-w", str(timeout * 1000), host]
    else:
        cmd = ["ping"]
        if iface:
            cmd.extend(["-I", iface])
        cmd.extend(["-c", "1", "-W", str(timeout), host])
    try:
        subprocess.run(
            cmd,
            capture_output=True,
            check=True,
            timeout=timeout + 3,
        )
        return True
    except Exception:
        return False
