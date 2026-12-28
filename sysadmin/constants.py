"""Constants and environment configuration for sysadmin agent."""
from __future__ import annotations

import os
from pathlib import Path

from .distro import detect_package_manager, get_pkg_clean_command, resolve_binary
from .log_collector import DEFAULT_LOG_LINES as DEFAULT_LOG_LINES
from .log_collector import DEFAULT_MAX_LOG_CHARS as DEFAULT_MAX_LOG_CHARS


def parse_env_file(env_path: str | Path | None = None) -> tuple[Path | None, dict[str, str]]:
    """Parse a .env file into a dict without mutating os.environ.

    When `env_path` is explicitly provided, only that file is checked and
    FileNotFoundError is raised if it does not exist. When `env_path` is None,
    falls back to `./.env` then the package root `.env`.
    """
    if env_path is not None:
        target = Path(env_path).expanduser()
        if not target.is_file():
            raise FileNotFoundError(f"Env file not found: {target}")
    else:
        candidates = [
            Path.cwd() / ".env",
            Path(__file__).resolve().parent.parent / ".env",
        ]
        target = next((p for p in candidates if p.is_file()), None)
        if target is None:
            return None, {}

    values: dict[str, str] = {}
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key:
            values[key] = value
    return target, values


def load_env_file(env_path: str | Path | None = None, *, override: bool = False) -> Path | None:
    """Load environment variables from a .env file into os.environ (opt-in, never called at import time)."""
    target, values = parse_env_file(env_path)
    if target is None:
        return None
    for key, value in values.items():
        if override:
            os.environ[key] = value
        else:
            os.environ.setdefault(key, value)
    return target


# Static defaults (resolved with CLI > OS env > --env-file > defaults via AppConfig.load)
DEFAULT_OLLAMA_MODEL = "ollama_chat/qwen3:1.7b"
DEFAULT_MODEL = DEFAULT_OLLAMA_MODEL
DEFAULT_OPENROUTER_BASE = "https://openrouter.ai/api/v1"
DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS = 4096
DEFAULT_COMPILED_AGENT_PATH = ""

# Monitor, verification & escalation defaults
DEFAULT_INTERFACE = "wlP9s9"
DEFAULT_WIFI_DRIVER = "mt7925e"
DEFAULT_GATEWAY = "192.168.8.1"
DEFAULT_POLL_INTERVAL = 10.0
DEFAULT_COOLDOWN = 300.0
DEFAULT_MAX_FAILURES = 3
DEFAULT_POST_RESET_SLEEP = 10.0
CMD_STEP_DELAY = 1.0
DEFAULT_RX_THRESHOLD = 10.0
DEFAULT_TX_RX_RATIO = 10.0
CONFIDENCE_THRESHOLD = 0.7

# Log collection & tiered escalation defaults
DEFAULT_ESCALATION_WINDOW = 1800.0
DEFAULT_MAX_ESCALATION_ATTEMPTS = 3
DEFAULT_ESCALATION_COOLDOWN = 1800.0
DEFAULT_ESCALATION_WEBHOOK = ""
DEFAULT_LLM_FAILURE_THRESHOLD = 3
DEFAULT_LLM_ALERT_COOLDOWN = 900.0

# Server-first default domains (v2.0.0); wifi is explicit opt-in via --domains wifi
VALID_DOMAINS: tuple[str, ...] = ("systemd", "disk", "wifi")
DEFAULT_DOMAINS = ["systemd", "disk"]

# Systemd (hybrid: monitor all, auto-remediate whitelist only) & Disk plugin defaults
DEFAULT_ALLOWED_SERVICES = ["nginx.service", "postgresql.service", "docker.service"]
DEFAULT_IGNORED_SERVICES: list[str] = []
DEFAULT_DISK_MOUNTS = ["/"]
DEFAULT_DISK_SPACE_THRESHOLD = 85.0
DEFAULT_DISK_INODE_THRESHOLD = 85.0
DEFAULT_CONFIG_DRIFT_WINDOW = 900.0  # 15 minutes
DEFAULT_CORRELATION_WINDOW = 12.0  # 10-15s cross-domain aggregation window
DEFAULT_CHATOPS_SNOOZE_SEC = 3600.0  # 1 hour operator snooze
DEFAULT_CHATOPS_TICKET_TTL = 3600.0  # 1 hour approval ticket TTL

# Tiered remediation order (safest -> most intrusive)
REMEDIATION_TIERS = ["wifi_reset", "nmcli_reconnect", "driver_reload"]
DETECTED_PKG_MANAGER = detect_package_manager()

REMEDIATION_TIERS_BY_DOMAIN = {
    "wifi": list(REMEDIATION_TIERS),
    "systemd": ["service_restart"],
    "disk": ["journal_vacuum", "pkg_cache_clean"],
}

ALLOWED_ACTIONS = {
    # --- WiFi Domain ---
    "wifi_reset": {
        "domain": "wifi",
        "tier": 1,
        "param_key": "iface",
        "auto_remediate": True,
        "paired": True,
        "desc": "Level 1: Reset WiFi interface (ip link down then up)",
        "cmds": [
            f"{resolve_binary('ip', '/usr/sbin/ip')} link set {{iface}} down",
            f"{resolve_binary('ip', '/usr/sbin/ip')} link set {{iface}} up",
        ],
        "ifaces": [DEFAULT_INTERFACE],
    },
    "nmcli_reconnect": {
        "domain": "wifi",
        "tier": 2,
        "param_key": "iface",
        "auto_remediate": True,
        "paired": True,
        "desc": "Level 2: Reconnect WiFi & renew DHCP via NetworkManager",
        "cmds": [
            f"{resolve_binary('nmcli', '/usr/bin/nmcli')} device disconnect {{iface}}",
            f"{resolve_binary('nmcli', '/usr/bin/nmcli')} device connect {{iface}}",
        ],
        "ifaces": [DEFAULT_INTERFACE],
    },
    "driver_reload": {
        "domain": "wifi",
        "tier": 3,
        "param_key": "iface",
        "auto_remediate": True,
        "paired": True,
        "desc": "Level 3: Reload WiFi kernel driver for firmware hang",
        "cmds": [
            f"{resolve_binary('modprobe', '/usr/sbin/modprobe')} -r {{driver}}",
            f"{resolve_binary('modprobe', '/usr/sbin/modprobe')} {{driver}}",
        ],
        "ifaces": [DEFAULT_INTERFACE],
    },
    "wifi_down": {
        "domain": "wifi",
        "tier": 1,
        "param_key": "iface",
        "auto_remediate": False,
        "desc": "Manual CLI only: Bring WiFi interface down",
        "cmds": [f"{resolve_binary('ip', '/usr/sbin/ip')} link set {{iface}} down"],
        "ifaces": [DEFAULT_INTERFACE],
    },
    "wifi_up": {
        "domain": "wifi",
        "tier": 1,
        "param_key": "iface",
        "auto_remediate": True,
        "desc": "Bring WiFi interface up",
        "cmds": [f"{resolve_binary('ip', '/usr/sbin/ip')} link set {{iface}} up"],
        "ifaces": [DEFAULT_INTERFACE],
    },
    # --- Systemd Domain (Hybrid: explicit whitelist only) ---
    "service_restart": {
        "domain": "systemd",
        "tier": 1,
        "param_key": "service",
        "desc": "Level 1: Restart a whitelisted systemd service",
        "cmds": [f"{resolve_binary('systemctl', '/usr/bin/systemctl')} restart {{service}}"],
        "allowed_targets": list(DEFAULT_ALLOWED_SERVICES),
    },
    "service_reload": {
        "domain": "systemd",
        "tier": 2,
        "param_key": "service",
        "auto_remediate": False,
        "desc": "Manual CLI only: Reload configuration of a whitelisted systemd service",
        "cmds": [f"{resolve_binary('systemctl', '/usr/bin/systemctl')} reload {{service}}"],
        "allowed_targets": list(DEFAULT_ALLOWED_SERVICES),
    },
    # --- Disk Domain (Safe bounded cleanup only) ---
    "journal_vacuum": {
        "domain": "disk",
        "tier": 1,
        "param_key": "mount",
        "desc": "Level 1: Vacuum systemd journal logs down to 500M",
        "cmds": [f"{resolve_binary('journalctl', '/usr/bin/journalctl')} --vacuum-size=500M"],
        "allowed_targets": ["/", "/var", "/var/log"],
    },
    "pkg_cache_clean": {
        "domain": "disk",
        "tier": 2,
        "param_key": "mount",
        "desc": (
            f"Level 2: Clean cached package archives ({DETECTED_PKG_MANAGER.cache_dir}) "
            f"using {DETECTED_PKG_MANAGER.label}"
        ),
        "cmds": [get_pkg_clean_command(profile=DETECTED_PKG_MANAGER)],
        "allowed_targets": ["/", "/var", "/var/log"],
    },
    "apt_clean": {
        "domain": "disk",
        "tier": 2,
        "param_key": "mount",
        "auto_remediate": False,
        "desc": "Level 2 (legacy manual alias): Clean cached apt package archives (/var/cache/apt/archives)",
        "cmds": [f"{resolve_binary('apt-get', '/usr/bin/apt-get')} clean"],
        "allowed_targets": ["/", "/var", "/var/log"],
    },
}

KNOWN_WIFI_ISSUES = """MediaTek MT7925 WiFi issues & tiered recovery:
1. wifi_rx_degraded (critical): RX bitrate drops <= 10 Mbit/s while TX stays high (150+ Mbit/s). Fix: wifi_reset (Level 1).
2. interface_down (critical): Interface operstate is down with 0 Mbps. Fix: wifi_up (Level 1).
3. auth_or_dhcp_error (warning/critical): NetworkManager logs show WPA auth failure, deauth loop, or DHCP lease timeout. Fix: nmcli_reconnect (Level 2).
4. firmware_hang (critical): Kernel dmesg shows mt7925e firmware crash, MCU timeout, or command queue hang. Fix: driver_reload (Level 3).
5. Escalation: If previous remediation attempts failed to restore connectivity, escalate to the next tier or choose escalate after repeated failures.
"""

KNOWN_SYSTEMD_ISSUES = """Linux systemd service issues & hybrid remediation policy:
1. service_crash (critical): Service exited unexpectedly (SEGV, SIGKILL, transient exit-code) with no config syntax errors. Fix: service_restart (Level 1) ONLY if auto_remediate_allowed is true; otherwise escalate.
2. service_config_error (critical): Logs show configuration syntax error, bad option, or failed config test. NEVER restart blindly; choose escalate so a human fixes the config.
3. service_oom (critical): Logs show Out-Of-Memory (OOM-killer) termination. Prefer escalate (or service_restart once if whitelisted and first attempt).
4. service_dependency_error (warning/critical): Upstream dependency (DB/socket/port conflict) unavailable. Choose escalate if port is already in use or dependency is down.
5. Hybrid security rule: If metrics show auto_remediate_allowed=false, ALWAYS diagnose the root cause accurately and choose escalate.
"""

KNOWN_DISK_ISSUES = """Linux disk space & inode issues and safe bounded remediation:
1. disk_journal_bloat (warning/critical): /var/log/journal or journalctl --disk-usage consumes gigabytes of space on '/'. Fix: journal_vacuum (Level 1).
2. disk_cache_bloat (warning/critical): Package manager cache (/var/cache/apt/archives, /var/cache/dnf, /var/cache/yum, /var/cache/zypp, /var/cache/pacman/pkg) consumes significant space on '/'. Fix: pkg_cache_clean (Level 2).
3. disk_inode_exhaustion (critical): inode_pct >= threshold (e.g. millions of tiny files in spool/tmp). Choose escalate for safe human inspection.
4. disk_data_growth (critical): Disk usage is driven by databases (/var/lib/postgresql, /var/lib/docker) or user data. NEVER delete data; choose escalate immediately.
"""

KNOWN_ISSUES_BY_DOMAIN: dict[str, str] = {
    "wifi": KNOWN_WIFI_ISSUES,
    "systemd": KNOWN_SYSTEMD_ISSUES,
    "disk": KNOWN_DISK_ISSUES,
}


def get_allowed_interfaces() -> set[str]:
    """Return all network interfaces permitted across ALLOWED_ACTIONS."""
    ifaces: set[str] = set()
    for spec in ALLOWED_ACTIONS.values():
        ifaces.update(spec.get("ifaces", []))
    return ifaces


def get_allowed_actions_for_domain(domain: str, *, automated_only: bool = False) -> dict[str, dict]:
    """Return subset of ALLOWED_ACTIONS belonging to a specific domain."""
    return {
        name: spec
        for name, spec in ALLOWED_ACTIONS.items()
        if spec.get("domain", "wifi") == domain
        and (not automated_only or spec.get("auto_remediate", True))
    }


def get_automated_actions(domain: str | None = None) -> dict[str, dict]:
    """Return actions permitted for automated LLM remediation (excluding manual/legacy-only actions)."""
    if domain is not None:
        return get_allowed_actions_for_domain(domain, automated_only=True)
    return {
        name: spec
        for name, spec in ALLOWED_ACTIONS.items()
        if spec.get("auto_remediate", True)
    }
