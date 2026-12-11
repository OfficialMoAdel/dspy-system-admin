"""Constants and environment configuration for sysadmin agent."""
from __future__ import annotations

import os
from pathlib import Path


def load_env_file(env_path: str | Path | None = None) -> Path | None:
    """Load environment variables from a .env file without overriding existing env vars."""
    candidates: list[Path] = []
    if env_path is not None:
        candidates.append(Path(env_path).expanduser())
    else:
        candidates.append(Path.cwd() / ".env")
        candidates.append(Path(__file__).resolve().parent.parent / ".env")

    target = next((p for p in candidates if p.is_file()), None)
    if target is None:
        return None

    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(dotenv_path=target, override=False)
        return target
    except ImportError:
        pass

    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)

    return target


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


LOADED_ENV_PATH = load_env_file()

# LLM defaults
DEFAULT_OLLAMA_MODEL = "ollama_chat/qwen3:1.7b"
DEFAULT_MODEL = os.getenv("LLM_MODEL", DEFAULT_OLLAMA_MODEL)
DEFAULT_OPENROUTER_BASE = os.getenv("OPENROUTER_API_BASE", "https://openrouter.ai/api/v1")
DEFAULT_OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
DEFAULT_TEMPERATURE = _env_float("LLM_TEMPERATURE", 0.0)
DEFAULT_MAX_TOKENS = _env_int("LLM_MAX_TOKENS", 4096)
DEFAULT_COMPILED_AGENT_PATH = os.getenv("SYSADMIN_COMPILED_AGENT", "")

# Monitor, verification & escalation defaults
DEFAULT_INTERFACE = "wlP9s9"
DEFAULT_GATEWAY = os.getenv("DEFAULT_GATEWAY", "192.168.8.1")
DEFAULT_POLL_INTERVAL = 10.0
DEFAULT_COOLDOWN = 300.0
DEFAULT_MAX_FAILURES = 3
DEFAULT_POST_RESET_SLEEP = 10.0
CMD_STEP_DELAY = 1.0
DEFAULT_RX_THRESHOLD = 10.0
DEFAULT_TX_RX_RATIO = 10.0
CONFIDENCE_THRESHOLD = 0.7

# Log collection & tiered escalation defaults
DEFAULT_LOG_LINES = 25
DEFAULT_MAX_LOG_CHARS = 2000
DEFAULT_ESCALATION_WINDOW = 1800.0
DEFAULT_MAX_ESCALATION_ATTEMPTS = 3
DEFAULT_ESCALATION_COOLDOWN = 1800.0
DEFAULT_ESCALATION_WEBHOOK = os.getenv("ESCALATION_WEBHOOK_URL", "")

# Tiered remediation order (safest -> most intrusive)
REMEDIATION_TIERS = ["wifi_reset", "nmcli_reconnect", "driver_reload"]

ALLOWED_ACTIONS = {
    "wifi_reset": {
        "tier": 1,
        "desc": "Level 1: Reset WiFi interface (ip link down then up)",
        "cmds": [
            "/usr/sbin/ip link set {iface} down",
            "/usr/sbin/ip link set {iface} up",
        ],
        "ifaces": ["wlP9s9"],
    },
    "nmcli_reconnect": {
        "tier": 2,
        "desc": "Level 2: Reconnect WiFi & renew DHCP via NetworkManager",
        "cmds": [
            "/usr/bin/nmcli device disconnect {iface}",
            "/usr/bin/nmcli device connect {iface}",
        ],
        "ifaces": ["wlP9s9"],
    },
    "driver_reload": {
        "tier": 3,
        "desc": "Level 3: Reload MediaTek mt7925e kernel driver for firmware hang",
        "cmds": [
            "/usr/sbin/modprobe -r mt7925e",
            "/usr/sbin/modprobe mt7925e",
        ],
        "ifaces": ["wlP9s9"],
    },
    "wifi_down": {
        "tier": 1,
        "desc": "Bring WiFi interface down",
        "cmds": ["/usr/sbin/ip link set {iface} down"],
        "ifaces": ["wlP9s9"],
    },
    "wifi_up": {
        "tier": 1,
        "desc": "Bring WiFi interface up",
        "cmds": ["/usr/sbin/ip link set {iface} up"],
        "ifaces": ["wlP9s9"],
    },
}

KNOWN_WIFI_ISSUES = """MediaTek MT7925 WiFi issues & tiered recovery:
1. wifi_rx_degraded (critical): RX bitrate drops <= 10 Mbit/s while TX stays high (150+ Mbit/s). Fix: wifi_reset (Level 1).
2. interface_down (critical): Interface operstate is down with 0 Mbps. Fix: wifi_up (Level 1).
3. auth_or_dhcp_error (warning/critical): NetworkManager logs show WPA auth failure, deauth loop, or DHCP lease timeout. Fix: nmcli_reconnect (Level 2).
4. firmware_hang (critical): Kernel dmesg shows mt7925e firmware crash, MCU timeout, or command queue hang. Fix: driver_reload (Level 3).
5. Escalation: If previous remediation attempts failed to restore connectivity, escalate to the next tier or choose escalate after repeated failures.
"""


def get_allowed_interfaces() -> set[str]:
    """Return all network interfaces permitted across ALLOWED_ACTIONS."""
    ifaces: set[str] = set()
    for spec in ALLOWED_ACTIONS.values():
        ifaces.update(spec.get("ifaces", []))
    return ifaces
