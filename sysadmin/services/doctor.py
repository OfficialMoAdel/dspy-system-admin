"""Read-only preflight diagnostics (`sysadmin doctor`) for Debian/Ubuntu & RHEL/Rocky Linux hosts."""
from __future__ import annotations

import getpass
import json
import os
import platform
import shutil
import stat
import subprocess
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from ..config import AppConfig
from ..shared.distro import detect_package_manager, get_pkg_clean_command, resolve_binary
from ..shared.http import http_get_text
from ..shared.units import normalize_unit_name, partition_service_units

CheckStatus = Literal["OK", "WARN", "FAIL"]


@dataclass
class CheckResult:
    name: str
    status: CheckStatus
    detail: str
    fix: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _default_run_cmd(cmd: list[str], timeout: int = 5) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return proc.returncode, (proc.stdout or ""), (proc.stderr or "")
    except FileNotFoundError:
        return 127, "", f"{cmd[0]}: command not found"
    except subprocess.TimeoutExpired:
        return 124, "", f"{cmd[0]}: timed out after {timeout}s"
    except Exception as e:
        return -1, "", str(e)


def _default_get_groups(user: str, run_cmd: Callable[[list[str], int], tuple[int, str, str]]) -> set[str]:
    rc, out, _ = run_cmd(["id", "-nG", user], 5)
    if rc == 0 and out.strip():
        return set(out.strip().split())
    return set()


def _check_service_user_and_journal_group(
    service_user: str,
    *,
    is_linux: bool,
    get_groups_fn: Callable[[str], set[str]],
) -> CheckResult:
    if not is_linux:
        return CheckResult(
            name="service_user_journal_group",
            status="WARN",
            detail=f"Non-Linux host detected; skipping systemd-journal group check for '{service_user}'.",
        )
    groups = get_groups_fn(service_user)
    if service_user == "root" or "systemd-journal" in groups or "adm" in groups:
        grp_list = ", ".join(sorted(groups)) if groups else "root"
        return CheckResult(
            name="service_user_journal_group",
            status="OK",
            detail=f"User '{service_user}' has journal read membership ({grp_list}).",
        )
    if not groups:
        return CheckResult(
            name="service_user_journal_group",
            status="FAIL",
            detail=f"User '{service_user}' does not exist or groups could not be queried.",
            fix=f"sudo useradd -r -s /usr/sbin/nologin {service_user} && sudo usermod -aG systemd-journal {service_user}",
        )
    return CheckResult(
        name="service_user_journal_group",
        status="FAIL",
        detail=f"User '{service_user}' is missing from 'systemd-journal' group (groups: {', '.join(sorted(groups))}).",
        fix=f"sudo usermod -aG systemd-journal {service_user}",
    )


def _check_journalctl_k(
    service_user: str,
    *,
    is_linux: bool,
    run_cmd: Callable[[list[str], int], tuple[int, str, str]],
    current_user: str | None = None,
) -> CheckResult:
    if not is_linux:
        return CheckResult(
            name="journalctl_kernel_access",
            status="WARN",
            detail="Non-Linux host; skipping journalctl -k readability check.",
        )
    invoker = (current_user or service_user).strip()
    if invoker != service_user and invoker != "root":
        return CheckResult(
            name="journalctl_kernel_access",
            status="WARN",
            detail=(
                f"Invoking user '{invoker}' differs from --user '{service_user}'; "
                f"journalctl -k would only verify '{invoker}'."
            ),
            fix=f"Run as service user: sudo -u {service_user} sysadmin doctor --user {service_user}",
        )
    rc, _out, err = run_cmd(["journalctl", "-k", "-n", "1", "--no-pager"], 5)
    if rc == 0:
        if invoker == "root" and service_user != "root":
            return CheckResult(
                name="journalctl_kernel_access",
                status="WARN",
                detail=(
                    f"journalctl -k succeeded as 'root', not as '{service_user}'; "
                    "re-run as the service user to verify unprivileged journal read access."
                ),
                fix=f"sudo -u {service_user} sysadmin doctor --user {service_user}",
            )
        return CheckResult(
            name="journalctl_kernel_access",
            status="OK",
            detail="journalctl -k is readable by current user.",
        )
    if rc == 127:
        return CheckResult(
            name="journalctl_kernel_access",
            status="FAIL",
            detail="journalctl binary not found on PATH.",
            fix="Install systemd / ensure /usr/bin/journalctl is available.",
        )
    return CheckResult(
        name="journalctl_kernel_access",
        status="FAIL",
        detail=f"journalctl -k failed (rc={rc}): {(err or 'permission denied').strip()[:160]}",
        fix=f"sudo usermod -aG systemd-journal {service_user}",
    )


def _check_env_file_permissions(
    env_file_path: str | None,
    *,
    is_linux: bool,
    stat_fn: Callable[[Path], Any],
) -> CheckResult:
    if not env_file_path:
        return CheckResult(
            name="env_file_permissions",
            status="WARN",
            detail="No .env file detected (relying on OS environment or defaults).",
            fix="Copy .env.example to .env and lock permissions: cp .env.example .env && chmod 600 .env",
        )
    path = Path(env_file_path).expanduser()
    try:
        st = stat_fn(path)
    except OSError as e:
        return CheckResult(
            name="env_file_permissions",
            status="FAIL",
            detail=f"Configured .env file cannot be inspected ({path}): {e}",
            fix=f"Ensure {path} exists and run: chmod 600 {path}",
        )
    if not is_linux:
        return CheckResult(
            name="env_file_permissions",
            status="OK",
            detail=f".env file found at {path} (POSIX 0600 check applies on Linux).",
        )
    mode = stat.S_IMODE(st.st_mode)
    if mode & (stat.S_IRWXG | stat.S_IRWXO):
        return CheckResult(
            name="env_file_permissions",
            status="FAIL",
            detail=f".env file {path} has overly permissive mode {oct(mode)} (expected 0o600).",
            fix=f"chmod 600 {path}",
        )
    return CheckResult(
        name="env_file_permissions",
        status="OK",
        detail=f".env file {path} permissions are secure ({oct(mode)}).",
    )


def _expected_sudoers_markers(
    cfg: AppConfig,
    *,
    which_fn: Callable[[str], str | None],
) -> list[str]:
    markers: list[str] = []
    if "systemd" in cfg.domains:
        systemctl_bin = resolve_binary("systemctl", "/usr/bin/systemctl", which_fn=which_fn)
        for svc in cfg.allowed_services:
            clean = normalize_unit_name(svc)
            if clean:
                markers.append(f"{systemctl_bin} restart {clean}")
    if "disk" in cfg.domains:
        journalctl_bin = resolve_binary("journalctl", "/usr/bin/journalctl", which_fn=which_fn)
        markers.append(f"{journalctl_bin} --vacuum-size=500M")
        markers.append(get_pkg_clean_command(override=cfg.pkg_manager, which_fn=which_fn))
    if "wifi" in cfg.domains:
        ip_bin = resolve_binary("ip", "/usr/sbin/ip", which_fn=which_fn)
        nmcli_bin = resolve_binary("nmcli", "/usr/bin/nmcli", which_fn=which_fn)
        modprobe_bin = resolve_binary("modprobe", "/usr/sbin/modprobe", which_fn=which_fn)
        markers.append(f"{ip_bin} link set {cfg.wifi_interface} down")
        markers.append(f"{ip_bin} link set {cfg.wifi_interface} up")
        markers.append(f"{nmcli_bin} device disconnect {cfg.wifi_interface}")
        markers.append(f"{nmcli_bin} device connect {cfg.wifi_interface}")
        markers.append(f"{modprobe_bin} -r {cfg.wifi_driver}")
        markers.append(f"{modprobe_bin} {cfg.wifi_driver}")
    return markers


def _sudoers_output_has_nopasswd_rule(out: str, marker: str) -> bool:
    """Return True only when ``marker`` appears under an active ``NOPASSWD:`` tag on a sudoers rule line.

    ``sudo -l`` wraps long command lists at ~80 columns (``def_colwidth``) without repeating
    ``NOPASSWD:`` on continuation lines, so wrapped logical rules are re-joined before evaluating
    comma-separated ``NOPASSWD:`` / ``PASSWD:`` tag segments.
    """
    norm_marker = " ".join(marker.split())
    rules: list[str] = []
    rule_indent: int | None = None
    for raw_line in out.splitlines():
        expanded = raw_line.expandtabs(8)
        line = expanded.strip()
        if not line:
            rule_indent = None
            continue
        indent = len(expanded) - len(expanded.lstrip(" "))
        if line.startswith("(") or line.startswith(("NOPASSWD:", "PASSWD:")):
            rules.append(line)
            rule_indent = indent
            continue
        if rule_indent is not None and rules:
            is_indented_cont = indent > rule_indent or (
                indent == rule_indent and rule_indent > 0 and not line.endswith(":")
            )
            is_unindented_cont = indent == rule_indent == 0 and (
                rules[-1].endswith(",") or rules[-1].endswith(":")
            )
            if is_indented_cont or is_unindented_cont:
                rules[-1] = f"{rules[-1]} {line}"
                continue
        rule_indent = None

    for line in rules:
        if "NOPASSWD:" not in line:
            continue
        nopasswd_active = False
        for segment in line.split(","):
            seg = " ".join(segment.split())
            if "NOPASSWD:" in seg:
                nopasswd_active = True
                seg = seg.split("NOPASSWD:", 1)[1].strip()
            elif "PASSWD:" in seg:
                nopasswd_active = False
                continue
            if nopasswd_active and norm_marker in seg:
                return True
    return False


def _format_preview(items: list[str], limit: int = 3) -> str:
    extra = f" (+{len(items) - limit} more)" if len(items) > limit else ""
    return f"{', '.join(items[:limit])}{extra}"


def _invalid_allowed_services(cfg: AppConfig) -> list[str]:
    if "systemd" not in cfg.domains:
        return []
    _valid, invalid_pairs = partition_service_units(cfg.allowed_services)
    return [raw for raw, _unit in invalid_pairs]


def _check_sudoers(
    cfg: AppConfig,
    service_user: str,
    *,
    is_linux: bool,
    run_cmd: Callable[[list[str], int], tuple[int, str, str]],
    which_fn: Callable[[str], str | None],
    current_user: str | None = None,
) -> CheckResult:
    invalid_units = _invalid_allowed_services(cfg)
    if invalid_units:
        return CheckResult(
            name="sudoers_rules",
            status="FAIL",
            detail=(
                f"Unsupported or invalid systemd unit(s) in SYSADMIN_ALLOWED_SERVICES: "
                f"{_format_preview(invalid_units)} "
                "(only valid *.service units without spaces, wildcards, or metacharacters are allowed)."
            ),
            fix=(
                "Update SYSADMIN_ALLOWED_SERVICES to include only valid *.service units "
                "(remove non-.service entries such as .timer/.socket and fix any spaces, wildcards, or invalid characters)."
            ),
        )
    domains_csv = ",".join(cfg.domains)
    gen_fix = (
        f'TMP="$(mktemp)" && trap \'rm -f "$TMP"\' EXIT && '
        f"sysadmin generate-sudoers --user {service_user} --domains {domains_csv} "
        f'--output "$TMP" && sudo visudo -cf "$TMP" && '
        f'sudo install -m 0440 "$TMP" /etc/sudoers.d/sysadmin'
    )
    if not is_linux:
        return CheckResult(
            name="sudoers_rules",
            status="WARN",
            detail="Non-Linux host; skipping sudo -n -l verification.",
            fix=gen_fix,
        )
    invoker = (current_user or service_user).strip()
    if invoker != service_user and invoker != "root":
        return CheckResult(
            name="sudoers_rules",
            status="WARN",
            detail=(
                f"Invoking user '{invoker}' differs from --user '{service_user}'; "
                f"sudo -n -l only inspects '{invoker}'."
            ),
            fix=f"Run as service user: sudo -u {service_user} sysadmin doctor --user {service_user}",
        )
    sudo_cmd = (
        ["sudo", "-n", "-l", "-U", service_user]
        if (invoker == "root" and service_user != "root")
        else ["sudo", "-n", "-l"]
    )
    rc, out, err = run_cmd(sudo_cmd, 5)
    if rc != 0:
        return CheckResult(
            name="sudoers_rules",
            status="FAIL",
            detail=f"{' '.join(sudo_cmd)} failed (rc={rc}): {(err or out).strip()[:160]}",
            fix=gen_fix,
        )
    expected = _expected_sudoers_markers(cfg, which_fn=which_fn)
    missing = [m for m in expected if not _sudoers_output_has_nopasswd_rule(out, m)]
    if missing:
        return CheckResult(
            name="sudoers_rules",
            status="FAIL",
            detail=f"Missing {len(missing)} expected NOPASSWD sudo rule(s): {_format_preview(missing)}",
            fix=gen_fix,
        )
    return CheckResult(
        name="sudoers_rules",
        status="OK",
        detail=f"{' '.join(sudo_cmd)} matches all {len(expected)} configured NOPASSWD action rule(s).",
    )


def _check_llm_endpoint(
    cfg: AppConfig,
    *,
    http_get: Callable[[str, float], tuple[int, str]],
) -> CheckResult:
    model = cfg.llm_model
    low = model.lower()
    if low.startswith(("ollama/", "ollama_chat/")):
        base = cfg.ollama_host.rstrip("/")
        url = f"{base}/api/tags"
        status, body = http_get(url, 3.0)
        if status != 200:
            return CheckResult(
                name="llm_endpoint",
                status="FAIL",
                detail=f"Ollama endpoint unreachable at {url} ({body[:120]}).",
                fix=f"sudo systemctl enable --now ollama && ollama pull {model.split('/', 1)[1]}",
            )
        target_model = model.split("/", 1)[1]
        try:
            parsed = json.loads(body)
        except ValueError:
            return CheckResult(
                name="llm_endpoint",
                status="WARN",
                detail=f"Ollama endpoint at {url} returned HTTP 200 with invalid JSON.",
                fix=f"Verify OLLAMA_HOST ({base}) points to a running Ollama server.",
            )
        if not isinstance(parsed, dict) or not isinstance(parsed.get("models"), list):
            return CheckResult(
                name="llm_endpoint",
                status="WARN",
                detail=f"Ollama endpoint at {url} returned HTTP 200 with unexpected payload (missing 'models' list).",
                fix=f"Verify OLLAMA_HOST ({base}) points to a running Ollama server.",
            )
        names = [str(m.get("name", "")) for m in parsed["models"] if isinstance(m, dict)]
        if not any(n == target_model or n.startswith(f"{target_model}:") for n in names):
            return CheckResult(
                name="llm_endpoint",
                status="WARN",
                detail=f"Ollama reachable at {base}, but model '{target_model}' not found in /api/tags.",
                fix=f"ollama pull {target_model}",
            )
        return CheckResult(
            name="llm_endpoint",
            status="OK",
            detail=f"Ollama reachable at {base} with model '{target_model}'.",
        )

    if low.startswith("openrouter/"):
        if cfg.openrouter_api_key or cfg.llm_api_key:
            return CheckResult(
                name="llm_endpoint",
                status="OK",
                detail=f"OpenRouter model '{model}' configured with API key.",
            )
        return CheckResult(
            name="llm_endpoint",
            status="FAIL",
            detail=f"OpenRouter model '{model}' selected, but OPENROUTER_API_KEY / LLM_API_KEY is missing.",
            fix="Set OPENROUTER_API_KEY in .env (chmod 600 .env).",
        )

    if low.startswith("gemini/"):
        if cfg.gemini_api_key or cfg.llm_api_key:
            return CheckResult(
                name="llm_endpoint",
                status="OK",
                detail=f"Gemini model '{model}' configured with API key.",
            )
        return CheckResult(
            name="llm_endpoint",
            status="FAIL",
            detail=f"Gemini model '{model}' selected, but GEMINI_API_KEY / LLM_API_KEY is missing.",
            fix="Set GEMINI_API_KEY in .env (chmod 600 .env).",
        )

    return CheckResult(
        name="llm_endpoint",
        status="OK",
        detail=f"LLM model '{model}' configured.",
    )


def _check_package_manager(
    cfg: AppConfig,
    *,
    is_linux: bool,
    which_fn: Callable[[str], str | None],
) -> CheckResult:
    try:
        pm = detect_package_manager(override=cfg.pkg_manager, which_fn=which_fn)
    except ValueError as e:
        return CheckResult(
            name="package_manager",
            status="FAIL",
            detail=str(e),
            fix="Set SYSADMIN_PKG_MANAGER to one of: apt, dnf, yum, zypper, pacman.",
        )

    if not is_linux:
        return CheckResult(
            name="package_manager",
            status="OK",
            detail=f"Detected package manager profile: {pm.label} ({pm.clean_command()}).",
        )

    found = which_fn(pm.binary_name)
    if not found:
        return CheckResult(
            name="package_manager",
            status="WARN",
            detail=f"Package manager '{pm.name}' selected, but binary '{pm.binary_name}' not found on PATH.",
            fix=f"Install '{pm.binary_name}' or override --pkg-manager for this distro.",
        )
    return CheckResult(
        name="package_manager",
        status="OK",
        detail=f"Detected {pm.label} at {found} (clean: {pm.clean_command(found)}).",
    )


def _check_selinux_context(
    *,
    is_linux: bool,
    run_cmd: Callable[[list[str], int], tuple[int, str, str]],
    executable_path: str | None = None,
) -> CheckResult:
    if not is_linux:
        return CheckResult(
            name="selinux_context",
            status="OK",
            detail="Non-Linux host; SELinux check not applicable.",
        )
    rc, out, _ = run_cmd(["getenforce"], 5)
    if rc != 0:
        return CheckResult(
            name="selinux_context",
            status="OK",
            detail="SELinux not active on this host.",
        )
    mode = out.strip()
    if mode.lower() != "enforcing":
        return CheckResult(
            name="selinux_context",
            status="OK",
            detail=f"SELinux mode is '{mode}' (not Enforcing).",
        )
    target_bin = executable_path or sys.executable
    rc_ls, out_ls, err_ls = run_cmd(["ls", "-Z", target_bin], 5)
    if rc_ls != 0:
        return CheckResult(
            name="selinux_context",
            status="WARN",
            detail=f"SELinux is Enforcing, but failed to inspect context of {target_bin}: {err_ls.strip()}",
            fix=f"sudo chcon -t bin_t {target_bin}",
        )
    if "bin_t" in out_ls:
        return CheckResult(
            name="selinux_context",
            status="OK",
            detail=f"SELinux Enforcing: {target_bin} has bin_t label ({out_ls.strip()}).",
        )
    return CheckResult(
        name="selinux_context",
        status="FAIL",
        detail=f"SELinux Enforcing: {target_bin} lacks 'bin_t' context ({out_ls.strip()}).",
        fix=f"sudo semanage fcontext -a -t bin_t '{Path(target_bin).parent}(/.*)?' && sudo restorecon -Rv {Path(target_bin).parent}",
    )


def _check_config_drift_readability(
    cfg: AppConfig,
    service_user: str,
    *,
    is_linux: bool,
    probe_fn: Callable[[AppConfig], list[str]],
    current_user: str | None = None,
) -> CheckResult | None:
    if "systemd" not in cfg.domains or cfg.config_drift_window <= 0:
        return None
    if not is_linux:
        return CheckResult(
            name="config_drift_readability",
            status="OK",
            detail="Non-Linux host; skipping config-drift path readability check.",
        )
    invoker = (current_user or service_user).strip()
    unreadable = probe_fn(cfg)
    if unreadable:
        return CheckResult(
            name="config_drift_readability",
            status="WARN",
            detail=(
                f"Config-Drift Gate cannot read {len(unreadable)} watched config path(s) "
                f"(PermissionError): {_format_preview(unreadable)}."
            ),
            fix=(
                f"Grant read access (e.g. group membership or ACL) for '{service_user}' on those paths, "
                "or narrow SYSADMIN_CONFIG_DRIFT_PATHS to readable config directories."
            ),
        )
    if invoker != service_user:
        return CheckResult(
            name="config_drift_readability",
            status="WARN",
            detail=(
                f"Watched config-drift paths were probed as '{invoker}', not as '{service_user}'; "
                "re-run as the service user to verify unprivileged read access."
            ),
            fix=f"sudo -u {service_user} sysadmin doctor --user {service_user}",
        )
    return CheckResult(
        name="config_drift_readability",
        status="OK",
        detail="All existing watched config-drift paths are readable.",
    )


def _check_telegram_auth(cfg: AppConfig) -> CheckResult | None:
    chat_id = (cfg.telegram_chat_id or "").strip()
    if not chat_id:
        return None
    if cfg.telegram_poll and chat_id.startswith("-") and not cfg.telegram_allowed_users:
        return CheckResult(
            name="telegram_auth",
            status="WARN",
            detail=(
                f"Telegram group chat '{chat_id}' is configured with empty SYSADMIN_TELEGRAM_ALLOWED_USERS; "
                "all interactive actions (approve/snooze/resolve) will fail closed."
            ),
            fix=(
                "Set SYSADMIN_TELEGRAM_ALLOWED_USERS=<comma-separated Telegram user IDs> in .env "
                "(or set SYSADMIN_TELEGRAM_POLL=false for send-only alerts)."
            ),
        )
    return CheckResult(
        name="telegram_auth",
        status="OK",
        detail=(
            f"Telegram chat '{chat_id}' auth policy configured "
            f"(poll={'enabled' if cfg.telegram_poll else 'disabled'}, "
            f"allowed_users={len(cfg.telegram_allowed_users)})."
        ),
    )


def _check_wifi_tools(
    cfg: AppConfig,
    *,
    is_linux: bool,
    which_fn: Callable[[str], str | None],
) -> CheckResult | None:
    if "wifi" not in cfg.domains:
        return None
    if not is_linux:
        return CheckResult(
            name="wifi_tools",
            status="OK",
            detail="Non-Linux host; skipping WiFi binary presence check.",
        )
    required = ("iw", "ip", "nmcli", "modprobe")
    missing = [tool for tool in required if not which_fn(tool)]
    if missing:
        return CheckResult(
            name="wifi_tools",
            status="WARN",
            detail=f"Missing WiFi domain tool(s) on PATH: {', '.join(missing)}.",
            fix="Install required WiFi utilities (iw, iproute2, NetworkManager/nmcli, kmod/modprobe).",
        )
    return CheckResult(
        name="wifi_tools",
        status="OK",
        detail=f"All WiFi domain tools present ({', '.join(required)}).",
    )


def run_doctor(
    cfg: AppConfig,
    *,
    service_user: str | None = None,
    current_user: str | None = None,
    run_cmd: Callable[[list[str], int], tuple[int, str, str]] | None = None,
    which_fn: Callable[[str], str | None] | None = None,
    http_get: Callable[[str, float], tuple[int, str]] | None = None,
    stat_fn: Callable[[Path], Any] | None = None,
    get_groups_fn: Callable[[str], set[str]] | None = None,
    platform_name: str | None = None,
    executable_path: str | None = None,
    config_drift_probe: Callable[[AppConfig], list[str]] | None = None,
) -> list[CheckResult]:
    """Run all read-only preflight checks and return structured CheckResults."""
    from .config_drift import check_config_drift_readability

    plat = (platform_name or platform.system()).lower()
    is_linux = plat == "linux"
    runner = run_cmd or _default_run_cmd
    which = which_fn or (shutil.which if is_linux else (lambda _name: None))
    getter = http_get or http_get_text
    statter = stat_fn or os.stat
    invoker = (current_user or getpass.getuser()).strip()
    user = (service_user or invoker).strip()
    groups_fn = get_groups_fn or (lambda u: _default_get_groups(u, runner))
    drift_probe = config_drift_probe or check_config_drift_readability

    results = [
        _check_service_user_and_journal_group(user, is_linux=is_linux, get_groups_fn=groups_fn),
        _check_journalctl_k(user, is_linux=is_linux, run_cmd=runner, current_user=invoker),
        _check_env_file_permissions(cfg.env_file_path, is_linux=is_linux, stat_fn=statter),
        _check_sudoers(cfg, user, is_linux=is_linux, run_cmd=runner, which_fn=which, current_user=invoker),
        _check_llm_endpoint(cfg, http_get=getter),
        _check_package_manager(cfg, is_linux=is_linux, which_fn=which),
        _check_selinux_context(is_linux=is_linux, run_cmd=runner, executable_path=executable_path),
    ]
    wifi_check = _check_wifi_tools(cfg, is_linux=is_linux, which_fn=which)
    if wifi_check is not None:
        results.append(wifi_check)
    drift_check = _check_config_drift_readability(
        cfg,
        user,
        is_linux=is_linux,
        probe_fn=drift_probe,
        current_user=invoker,
    )
    if drift_check is not None:
        results.append(drift_check)
    tg_check = _check_telegram_auth(cfg)
    if tg_check is not None:
        results.append(tg_check)
    return results


def has_failures(results: list[CheckResult]) -> bool:
    return any(r.status == "FAIL" for r in results)


def format_doctor_report(results: list[CheckResult]) -> str:
    """Format doctor results into an operator-friendly [OK]/[WARN]/[FAIL] checklist."""
    lines = ["SysAdmin Preflight Diagnostics (`sysadmin doctor`):"]
    counts = {"OK": 0, "WARN": 0, "FAIL": 0}
    for res in results:
        counts[res.status] += 1
        lines.append(f"  [{res.status:<4}] {res.name}: {res.detail}")
        if res.fix and res.status != "OK":
            lines.append(f"         Fix: {res.fix}")
    lines.append(
        f"\nSummary: {counts['OK']} OK, {counts['WARN']} WARN, {counts['FAIL']} FAIL"
    )
    return "\n".join(lines)
