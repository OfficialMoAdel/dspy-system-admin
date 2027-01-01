"""Constants and typed action specifications for sysadmin agent (zero import-time I/O)."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from ..shared import distro
from ..shared.env_io import load_env_file as load_env_file
from ..shared.env_io import parse_env_file as parse_env_file
from ..shared.log_collector import DEFAULT_LOG_LINES as DEFAULT_LOG_LINES
from ..shared.log_collector import DEFAULT_MAX_LOG_CHARS as DEFAULT_MAX_LOG_CHARS

# Static defaults (resolved with CLI > OS env > --env-file > defaults via AppConfig.load)
DEFAULT_OLLAMA_MODEL = "ollama_chat/qwen3:1.7b"
DEFAULT_MODEL = DEFAULT_OLLAMA_MODEL
DEFAULT_OPENROUTER_BASE = "https://openrouter.ai/api/v1"
DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS = 4096
DEFAULT_LLM_TIMEOUT = 30.0
DEFAULT_LLM_MAX_RETRIES = 1
GEPA_MIN_LLM_TIMEOUT = 120.0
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
DEFAULT_MIN_TX_MBPS = 50.0
DEFAULT_TX_RX_RATIO = 10.0
CONFIDENCE_THRESHOLD = 0.7

# Log collection & tiered escalation defaults
DEFAULT_ESCALATION_WINDOW = 1800.0
DEFAULT_MAX_ESCALATION_ATTEMPTS = 3
DEFAULT_ESCALATION_COOLDOWN = 1800.0
DEFAULT_ESCALATION_WEBHOOK = ""
DEFAULT_LLM_FAILURE_THRESHOLD = 3
DEFAULT_LLM_ALERT_COOLDOWN = 900.0
DEFAULT_LLM_BACKOFF_BASE = 30.0
DEFAULT_LLM_BACKOFF_MAX = 300.0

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

REMEDIATION_TIERS_BY_DOMAIN = {
    "wifi": list(REMEDIATION_TIERS),
    "systemd": ["service_restart"],
    "disk": ["journal_vacuum", "pkg_cache_clean"],
}


@dataclass(frozen=True)
class CommandTemplate:
    """Lazy command specification resolved to an absolute binary path at execution time."""

    binary: str
    fallback_path: str
    args_template: str
    use_pkg_clean: bool = False


@dataclass(frozen=True)
class ActionSpec:
    """Typed specification for a whitelisted remediation action."""

    name: str
    domain: Literal["wifi", "systemd", "disk"]
    tier: int
    param_key: Literal["iface", "service", "mount"]
    desc: str
    commands: tuple[CommandTemplate, ...]
    allowed_targets: tuple[str, ...]
    auto_remediate: bool = True
    paired: bool = False
    dynamic_pkg_desc: bool = False
    timeout_sec: int = 30


ACTION_SPECS: dict[str, ActionSpec] = {
    # --- WiFi Domain ---
    "wifi_reset": ActionSpec(
        name="wifi_reset",
        domain="wifi",
        tier=1,
        param_key="iface",
        auto_remediate=True,
        paired=True,
        desc="Level 1: Reset WiFi interface (ip link down then up)",
        commands=(
            CommandTemplate("ip", "/usr/sbin/ip", "link set {iface} down"),
            CommandTemplate("ip", "/usr/sbin/ip", "link set {iface} up"),
        ),
        allowed_targets=(DEFAULT_INTERFACE,),
    ),
    "nmcli_reconnect": ActionSpec(
        name="nmcli_reconnect",
        domain="wifi",
        tier=2,
        param_key="iface",
        auto_remediate=True,
        paired=True,
        desc="Level 2: Reconnect WiFi & renew DHCP via NetworkManager",
        commands=(
            CommandTemplate("nmcli", "/usr/bin/nmcli", "device disconnect {iface}"),
            CommandTemplate("nmcli", "/usr/bin/nmcli", "device connect {iface}"),
        ),
        allowed_targets=(DEFAULT_INTERFACE,),
        timeout_sec=90,
    ),
    "driver_reload": ActionSpec(
        name="driver_reload",
        domain="wifi",
        tier=3,
        param_key="iface",
        auto_remediate=True,
        paired=True,
        desc="Level 3: Reload WiFi kernel driver for firmware hang",
        commands=(
            CommandTemplate("modprobe", "/usr/sbin/modprobe", "-r {driver}"),
            CommandTemplate("modprobe", "/usr/sbin/modprobe", "{driver}"),
        ),
        allowed_targets=(DEFAULT_INTERFACE,),
        timeout_sec=60,
    ),
    "wifi_down": ActionSpec(
        name="wifi_down",
        domain="wifi",
        tier=1,
        param_key="iface",
        auto_remediate=False,
        desc="Manual CLI only: Bring WiFi interface down",
        commands=(CommandTemplate("ip", "/usr/sbin/ip", "link set {iface} down"),),
        allowed_targets=(DEFAULT_INTERFACE,),
    ),
    "wifi_up": ActionSpec(
        name="wifi_up",
        domain="wifi",
        tier=1,
        param_key="iface",
        auto_remediate=True,
        desc="Bring WiFi interface up",
        commands=(CommandTemplate("ip", "/usr/sbin/ip", "link set {iface} up"),),
        allowed_targets=(DEFAULT_INTERFACE,),
    ),
    # --- Systemd Domain (Hybrid: explicit whitelist only) ---
    "service_restart": ActionSpec(
        name="service_restart",
        domain="systemd",
        tier=1,
        param_key="service",
        desc="Level 1: Restart a whitelisted systemd service",
        commands=(CommandTemplate("systemctl", "/usr/bin/systemctl", "restart {service}"),),
        allowed_targets=tuple(DEFAULT_ALLOWED_SERVICES),
        timeout_sec=90,
    ),
    "service_reload": ActionSpec(
        name="service_reload",
        domain="systemd",
        tier=2,
        param_key="service",
        auto_remediate=False,
        desc="Manual CLI only: Reload configuration of a whitelisted systemd service",
        commands=(CommandTemplate("systemctl", "/usr/bin/systemctl", "reload {service}"),),
        allowed_targets=tuple(DEFAULT_ALLOWED_SERVICES),
        timeout_sec=60,
    ),
    # --- Disk Domain (Safe bounded cleanup only) ---
    "journal_vacuum": ActionSpec(
        name="journal_vacuum",
        domain="disk",
        tier=1,
        param_key="mount",
        desc="Level 1: Vacuum systemd journal logs down to 500M",
        commands=(CommandTemplate("journalctl", "/usr/bin/journalctl", "--vacuum-size=500M"),),
        allowed_targets=("/", "/var", "/var/log"),
        timeout_sec=60,
    ),
    "pkg_cache_clean": ActionSpec(
        name="pkg_cache_clean",
        domain="disk",
        tier=2,
        param_key="mount",
        desc="Level 2: Clean cached package archives",
        commands=(CommandTemplate("", "", "", use_pkg_clean=True),),
        allowed_targets=("/", "/var", "/var/log"),
        dynamic_pkg_desc=True,
        timeout_sec=90,
    ),
    "apt_clean": ActionSpec(
        name="apt_clean",
        domain="disk",
        tier=2,
        param_key="mount",
        auto_remediate=False,
        desc="Level 2 (legacy manual alias): Clean cached apt package archives (/var/cache/apt/archives)",
        commands=(CommandTemplate("apt-get", "/usr/bin/apt-get", "clean"),),
        allowed_targets=("/", "/var", "/var/log"),
        timeout_sec=90,
    ),
}


def get_action_spec(name: str) -> ActionSpec | None:
    """Return the typed ``ActionSpec`` for ``name``, or ``None`` if unknown."""
    return ACTION_SPECS.get(name)


def resolve_action_commands(
    spec: ActionSpec,
    *,
    pkg_manager: str | None = None,
    resolve_binary_fn: Callable[[str, str], str] | None = None,
) -> list[str]:
    """Lazily resolve ``spec.commands`` into concrete command templates with absolute binary paths."""
    resolver = resolve_binary_fn or distro.resolve_binary
    resolved: list[str] = []
    for tpl in spec.commands:
        if tpl.use_pkg_clean:
            resolved.append(distro.get_pkg_clean_command(override=pkg_manager))
        else:
            binary = resolver(tpl.binary, tpl.fallback_path)
            resolved.append(f"{binary} {tpl.args_template}".strip())
    return resolved


def get_action_description(spec: ActionSpec, *, pkg_manager: str | None = None) -> str:
    """Return the human-readable action description, lazily resolving distro cache info if needed."""
    if spec.dynamic_pkg_desc:
        pm = distro.detect_package_manager(override=pkg_manager)
        return f"Level 2: Clean cached package archives ({pm.cache_dir}) using {pm.label}"
    return spec.desc


def _spec_to_legacy_dict(spec: ActionSpec, *, pkg_manager: str | None = None) -> dict[str, Any]:
    """Materialize the legacy ``ALLOWED_ACTIONS`` dict shape lazily for external compatibility."""
    entry: dict[str, Any] = {
        "domain": spec.domain,
        "tier": spec.tier,
        "param_key": spec.param_key,
        "auto_remediate": spec.auto_remediate,
        "desc": get_action_description(spec, pkg_manager=pkg_manager),
        "cmds": resolve_action_commands(spec, pkg_manager=pkg_manager),
    }
    if spec.paired:
        entry["paired"] = True
    if spec.param_key == "iface":
        entry["ifaces"] = list(spec.allowed_targets)
    else:
        entry["allowed_targets"] = list(spec.allowed_targets)
    return entry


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
    """Return all network interfaces permitted across ``ACTION_SPECS``."""
    ifaces: set[str] = set()
    for spec in ACTION_SPECS.values():
        if spec.param_key == "iface":
            ifaces.update(spec.allowed_targets)
    return ifaces


def get_allowed_actions_for_domain(domain: str, *, automated_only: bool = False) -> dict[str, dict[str, Any]]:
    """Return subset of action specs belonging to a specific domain in legacy dict format."""
    return {
        name: _spec_to_legacy_dict(spec)
        for name, spec in ACTION_SPECS.items()
        if spec.domain == domain and (not automated_only or spec.auto_remediate)
    }


def get_automated_actions(domain: str | None = None) -> dict[str, dict[str, Any]]:
    """Return actions permitted for automated LLM remediation (excluding manual/legacy-only actions)."""
    if domain is not None:
        return get_allowed_actions_for_domain(domain, automated_only=True)
    return {
        name: _spec_to_legacy_dict(spec)
        for name, spec in ACTION_SPECS.items()
        if spec.auto_remediate
    }


def __getattr__(name: str) -> Any:
    if name == "DETECTED_PKG_MANAGER":
        return distro.detect_package_manager()
    if name == "ALLOWED_ACTIONS":
        return {action_name: _spec_to_legacy_dict(spec) for action_name, spec in ACTION_SPECS.items()}
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
