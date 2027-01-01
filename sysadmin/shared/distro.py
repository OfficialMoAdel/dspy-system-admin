"""Multi-distro Linux package manager detection, binary path resolution, and sudoers generator."""
from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from .units import partition_service_units
from .validation import (
    SAFE_DRIVER_RE,
    SAFE_IFACE_RE,
    SAFE_USER_RE,
)


@dataclass(frozen=True)
class PackageManagerProfile:
    """Profile describing a Linux distribution's safe package-cache cleanup command."""

    name: str
    binary_name: str
    default_binary_path: str
    clean_args: tuple[str, ...]
    cache_dir: str
    label: str

    def clean_command(self, binary_path: str | None = None) -> str:
        path = binary_path or self.default_binary_path
        args = " ".join(self.clean_args)
        return f"{path} {args}".strip()


PACKAGE_MANAGERS: dict[str, PackageManagerProfile] = {
    "apt": PackageManagerProfile(
        name="apt",
        binary_name="apt-get",
        default_binary_path="/usr/bin/apt-get",
        clean_args=("clean",),
        cache_dir="/var/cache/apt/archives",
        label="Debian / Ubuntu (apt)",
    ),
    "dnf": PackageManagerProfile(
        name="dnf",
        binary_name="dnf",
        default_binary_path="/usr/bin/dnf",
        clean_args=("clean", "all"),
        cache_dir="/var/cache/dnf",
        label="RHEL / Rocky / Alma / Fedora (dnf)",
    ),
    "yum": PackageManagerProfile(
        name="yum",
        binary_name="yum",
        default_binary_path="/usr/bin/yum",
        clean_args=("clean", "all"),
        cache_dir="/var/cache/yum",
        label="CentOS / Legacy RHEL (yum)",
    ),
    "zypper": PackageManagerProfile(
        name="zypper",
        binary_name="zypper",
        default_binary_path="/usr/bin/zypper",
        clean_args=("clean", "--all"),
        cache_dir="/var/cache/zypp",
        label="openSUSE / SLES (zypper)",
    ),
    "pacman": PackageManagerProfile(
        name="pacman",
        binary_name="paccache",
        default_binary_path="/usr/bin/paccache",
        clean_args=("-rk2",),
        cache_dir="/var/cache/pacman/pkg",
        label="Arch Linux (paccache)",
    ),
}

_DETECTION_ORDER: tuple[str, ...] = ("apt", "dnf", "yum", "zypper", "pacman")


def parse_os_release(content: str) -> dict[str, str]:
    """Parse /etc/os-release key=value pairs into a dict."""
    data: dict[str, str] = {}
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key:
            data[key] = value
    return data


def resolve_binary(
    name: str,
    default_path: str,
    which_fn: Callable[[str], str | None] | None = None,
) -> str:
    """Resolve an absolute Linux binary path, falling back to default_path on Windows or when absent."""
    if which_fn is None:
        if os.name == "nt":
            return default_path
        which_fn = shutil.which

    found = which_fn(name)
    if found and found.startswith("/"):
        return found
    return default_path


def _match_os_release_to_pm(os_info: dict[str, str]) -> str | None:
    tokens: set[str] = set()
    for field in ("ID", "ID_LIKE"):
        raw = os_info.get(field, "").lower()
        tokens.update(raw.split())

    if tokens & {"debian", "ubuntu", "linuxmint", "pop", "kali", "raspbian"}:
        return "apt"
    if tokens & {"rhel", "fedora", "centos", "rocky", "almalinux", "ol", "amzn"}:
        return "dnf"
    if tokens & {"opensuse", "opensuse-leap", "opensuse-tumbleweed", "sles", "suse"}:
        return "zypper"
    if tokens & {"arch", "manjaro", "endeavouros", "cachyos"}:
        return "pacman"
    return None


def detect_package_manager(
    override: str | None = None,
    os_release_path: Path | str = "/etc/os-release",
    which_fn: Callable[[str], str | None] | None = None,
) -> PackageManagerProfile:
    """Detect the host Linux package manager profile (apt, dnf, yum, zypper, or pacman).

    Priority:
      1. Explicit `override` or `SYSADMIN_PKG_MANAGER` environment variable.
      2. Installed binary detection via `which_fn` (on POSIX or when `which_fn` is injected).
      3. `/etc/os-release` ID / ID_LIKE heuristics.
      4. Default fallback to `apt` for safe cross-platform simulation.
    """
    chosen = (override or os.getenv("SYSADMIN_PKG_MANAGER", "")).strip().lower()
    if chosen:
        if chosen not in PACKAGE_MANAGERS:
            valid = ", ".join(sorted(PACKAGE_MANAGERS))
            raise ValueError(f"Unsupported package manager '{chosen}'. Valid: {valid}")
        return PACKAGE_MANAGERS[chosen]

    active_which = which_fn if which_fn is not None else (None if os.name == "nt" else shutil.which)
    if active_which is not None:
        for pm_key in _DETECTION_ORDER:
            profile = PACKAGE_MANAGERS[pm_key]
            found = active_which(profile.binary_name)
            if found:
                return profile

    try:
        os_path = Path(os_release_path)
        if os_path.is_file():
            os_info = parse_os_release(os_path.read_text(encoding="utf-8"))
            matched = _match_os_release_to_pm(os_info)
            if matched:
                return PACKAGE_MANAGERS[matched]
    except OSError:
        pass

    return PACKAGE_MANAGERS["apt"]


def get_pkg_clean_command(
    profile: PackageManagerProfile | None = None,
    override: str | None = None,
    which_fn: Callable[[str], str | None] | None = None,
) -> str:
    """Return the absolute package-cache cleanup command for the detected or specified distro."""
    pm = profile or detect_package_manager(override=override, which_fn=which_fn)
    binary = resolve_binary(pm.binary_name, pm.default_binary_path, which_fn=which_fn)
    return pm.clean_command(binary)


def generate_sudoers(
    user: str = "sysadmin-agent",
    iface: str = "wlP9s9",
    allowed_services: Iterable[str] | None = None,
    domains: Iterable[str] = ("wifi", "systemd", "disk"),
    pkg_manager: str | None = None,
    wifi_driver: str = "mt7925e",
    which_fn: Callable[[str], str | None] | None = None,
    include_reload: bool = False,
) -> str:
    """Generate a least-privilege sudoers file with distro-accurate absolute binary paths."""
    clean_user = user.strip()
    if not clean_user or not SAFE_USER_RE.match(clean_user):
        raise ValueError(
            f"Invalid sudoers user '{user}': must match ^[a-z_][a-z0-9_-]{{0,31}}$ with no spaces or metacharacters."
        )

    domain_set = {d.strip().lower() for d in domains if d and d.strip()}
    if not domain_set:
        raise ValueError("At least one domain must be specified.")

    clean_iface = iface.strip()
    clean_driver = wifi_driver.strip()
    if "wifi" in domain_set:
        if not clean_iface or not SAFE_IFACE_RE.match(clean_iface):
            raise ValueError(
                f"Invalid WiFi interface '{iface}': must start with an alphanumeric character, "
                "contain no '..', and match ^(?!.*\\.\\.)[A-Za-z0-9][A-Za-z0-9_.:-]{0,14}$."
            )
        if not clean_driver or not SAFE_DRIVER_RE.match(clean_driver):
            raise ValueError(
                f"Invalid WiFi kernel driver '{wifi_driver}': must start with an alphanumeric character "
                "and match ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$."
            )

    validated_services: list[str] = []
    if "systemd" in domain_set:
        validated_services, invalid_services = partition_service_units(allowed_services)
        if invalid_services:
            svc, unit = invalid_services[0]
            raise ValueError(
                f"Invalid systemd service '{svc}' (normalized '{unit}'): only .service units are allowed and "
                "wildcards, spaces, and shell/sudoers metacharacters are forbidden."
            )

    pm = detect_package_manager(override=pkg_manager, which_fn=which_fn)

    ip_bin = resolve_binary("ip", "/usr/sbin/ip", which_fn=which_fn)
    nmcli_bin = resolve_binary("nmcli", "/usr/bin/nmcli", which_fn=which_fn)
    modprobe_bin = resolve_binary("modprobe", "/usr/sbin/modprobe", which_fn=which_fn)
    systemctl_bin = resolve_binary("systemctl", "/usr/bin/systemctl", which_fn=which_fn)
    journalctl_bin = resolve_binary("journalctl", "/usr/bin/journalctl", which_fn=which_fn)
    pkg_clean_cmd = get_pkg_clean_command(profile=pm, which_fn=which_fn)

    lines: list[str] = [
        f"# DSPy System Admin - Generated least-privilege sudoers ({pm.label})",
        "# Validate first: sudo visudo -cf /path/to/sysadmin.sudoers",
        "# Install:        sudo install -m 440 /path/to/sysadmin.sudoers /etc/sudoers.d/sysadmin",
        "",
    ]
    aliases: list[str] = []

    if "wifi" in domain_set:
        lines.extend(
            [
                f"# --- WiFi Domain ({clean_driver}) ---",
                f"Cmnd_Alias SYSADMIN_WIFI_L1 = {ip_bin} link set {clean_iface} down, {ip_bin} link set {clean_iface} up",
                "",
                f"Cmnd_Alias SYSADMIN_WIFI_L2 = {nmcli_bin} device disconnect {clean_iface}, {nmcli_bin} device connect {clean_iface}",
                "",
                f"Cmnd_Alias SYSADMIN_WIFI_L3 = {modprobe_bin} -r {clean_driver}, {modprobe_bin} {clean_driver}",
                "",
            ]
        )
        aliases.extend(["SYSADMIN_WIFI_L1", "SYSADMIN_WIFI_L2", "SYSADMIN_WIFI_L3"])

    if "systemd" in domain_set and validated_services:
        svc_cmds: list[str] = []
        for unit in validated_services:
            svc_cmds.append(f"{systemctl_bin} restart {unit}")
            if include_reload:
                svc_cmds.append(f"{systemctl_bin} reload {unit}")
        lines.extend(
            [
                "# --- Systemd Domain (Hybrid: explicit service whitelist ONLY - NEVER use wildcards) ---",
                f"Cmnd_Alias SYSADMIN_SYSTEMD = {', '.join(svc_cmds)}",
                "",
            ]
        )
        aliases.append("SYSADMIN_SYSTEMD")

    if "disk" in domain_set:
        lines.extend(
            [
                "# --- Disk Domain (Safe bounded cleanup ONLY - NEVER grant rm) ---",
                f"Cmnd_Alias SYSADMIN_DISK = {journalctl_bin} --vacuum-size=500M, {pkg_clean_cmd}",
                "",
            ]
        )
        aliases.append("SYSADMIN_DISK")

    if not aliases:
        raise ValueError("No sudoers command aliases generated; enable at least one domain with valid targets.")

    lines.append(f"{clean_user} ALL=(root) NOPASSWD: {', '.join(aliases)}")
    return "\n".join(lines) + "\n"
