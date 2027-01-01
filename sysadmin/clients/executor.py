"""Secure executor for whitelisted tiered sudo commands across domains."""
from __future__ import annotations

import contextlib
import logging
import os
import shlex
import signal
import subprocess
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from ..config.constants import (
    CMD_STEP_DELAY,
    DEFAULT_WIFI_DRIVER,
    ActionSpec,
    get_action_spec,
    resolve_action_commands,
)
from ..shared.distro import resolve_binary
from ..shared.validation import SAFE_DRIVER_RE, SAFE_IFACE_RE, SAFE_SERVICE_RE
from ..storage.audit import AuditLogger

log = logging.getLogger(__name__)

_SUDO_PERMISSION_MARKERS = (
    "a password is required",
    "not allowed to execute",
    "not in the sudoers file",
    "permission denied",
)


@dataclass
class ExecutionResult:
    """Structured outcome of the most recent executor invocation."""

    action: str
    success: bool
    rc: int
    domain: str | None = None
    target: str | None = None
    failed_step: int | None = None
    permission_denied: bool = False
    recovered_step1: bool = False
    stderr: str = ""


def _is_sudo_permission_error(rc: int, stderr: str) -> bool:
    if rc == 0:
        return False
    low = (stderr or "").lower()
    return any(marker in low for marker in _SUDO_PERMISSION_MARKERS)


def _terminate_popen(proc: subprocess.Popen[str]) -> None:
    """Forcefully terminate a subprocess (and its POSIX process group) and reap/close pipes cleanly."""
    if proc.poll() is None:
        sigkill = getattr(signal, "SIGKILL", None)
        getpgid = getattr(os, "getpgid", None)
        killpg = getattr(os, "killpg", None)
        if os.name == "posix" and sigkill is not None and callable(getpgid) and callable(killpg):
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                killpg(getpgid(proc.pid), sigkill)
        if proc.poll() is None:
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                proc.kill()
    try:
        proc.communicate(timeout=5)
    except Exception:
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                with contextlib.suppress(Exception):
                    stream.close()
        with contextlib.suppress(Exception):
            proc.wait(timeout=1)


class SecureExecutor:
    def __init__(
        self,
        audit: AuditLogger,
        dry_run: bool = False,
        step_delay: float = CMD_STEP_DELAY,
        allowed_services: Iterable[str] | None = None,
        allowed_interfaces: Iterable[str] | None = None,
        wifi_driver: str = DEFAULT_WIFI_DRIVER,
        pkg_manager: str | None = None,
        automated: bool = False,
        recovery_retries: int = 1,
    ):
        self.audit = audit
        self.dry_run = dry_run
        self.step_delay = max(0.0, float(step_delay))
        self.allowed_services: set[str] | None = (
            {s.strip() for s in allowed_services if s and s.strip()}
            if allowed_services is not None
            else None
        )
        self.allowed_interfaces: set[str] | None = (
            {i.strip() for i in allowed_interfaces if i and i.strip()}
            if allowed_interfaces is not None
            else None
        )
        clean_driver = (wifi_driver or DEFAULT_WIFI_DRIVER).strip()
        if not SAFE_DRIVER_RE.match(clean_driver):
            raise ValueError(f"Invalid wifi_driver '{wifi_driver}'")
        self.wifi_driver = clean_driver
        self.pkg_manager = pkg_manager
        self.automated = automated
        self.recovery_retries = max(0, int(recovery_retries))
        self.last_result: ExecutionResult | None = None

    def _validate_target(self, action: str, spec: ActionSpec, target: str) -> tuple[str, bool]:
        param_key = spec.param_key
        if param_key == "iface":
            if not SAFE_IFACE_RE.match(target):
                return param_key, False
            allowed = (
                self.allowed_interfaces
                if self.allowed_interfaces is not None
                else set(spec.allowed_targets)
            )
            return param_key, target in allowed

        if param_key == "service":
            if not SAFE_SERVICE_RE.match(target):
                return param_key, False
            allowed = (
                self.allowed_services
                if self.allowed_services is not None
                else set(spec.allowed_targets)
            )
            return param_key, target in allowed

        if param_key == "mount":
            allowed = set(spec.allowed_targets)
            return param_key, target in allowed

        return param_key, False

    def _build_cmds_for_target(
        self,
        action: str,
        target: str,
        *,
        automated: bool | None = None,
    ) -> tuple[str, list[list[str]]] | None:
        spec = get_action_spec(action)
        if spec is None:
            log.warning("Action '%s' not in whitelist", action)
            return None
        is_automated = self.automated if automated is None else automated
        if is_automated and not spec.auto_remediate:
            log.warning("Action '%s' is manual/legacy-only and blocked in automated mode", action)
            return None

        param_key, ok = self._validate_target(action, spec, target)
        if not ok:
            log.warning("Target '%s' (%s) not allowed for action '%s'", target, param_key, action)
            return None

        raw_cmds = resolve_action_commands(spec, pkg_manager=self.pkg_manager)
        fmt_vars = {param_key: target, "driver": self.wifi_driver}
        sudo_bin = resolve_binary("sudo", "/usr/bin/sudo")
        result: list[list[str]] = []
        for c in raw_cmds:
            formatted = c.format(**fmt_vars)
            result.append([sudo_bin, "-n", *shlex.split(formatted)])
        return param_key, result

    def _build_cmds(self, action: str, iface: str) -> list[list[str]] | None:
        """Backward-compatible helper for WiFi interface actions."""
        built = self._build_cmds_for_target(action, iface)
        return built[1] if built is not None else None

    def _run_single_cmd(
        self,
        cmd: list[str],
        *,
        timeout: float = 30.0,
        heartbeat_cb: Callable[[], None] | None = None,
        heartbeat_interval: float = 5.0,
    ) -> tuple[bool, int, str]:
        if heartbeat_cb is None:
            try:
                r = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=timeout)
                if r.returncode == 0:
                    return True, 0, ""
                return False, r.returncode, (r.stderr or "").strip()
            except subprocess.TimeoutExpired as e:
                return False, -1, f"Command timed out after {e.timeout}s"
            except Exception as e:
                return False, -1, str(e)

        proc: subprocess.Popen[str] | None = None
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=(os.name == "posix"),
            )
            deadline = time.monotonic() + max(0.001, float(timeout))
            slice_sec = max(0.05, float(heartbeat_interval))
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    _terminate_popen(proc)
                    return False, -1, f"Command timed out after {timeout}s"
                try:
                    _stdout, stderr = proc.communicate(timeout=min(slice_sec, remaining))
                    break
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(Exception):
                        heartbeat_cb()
            with contextlib.suppress(Exception):
                heartbeat_cb()
            if proc.returncode == 0:
                return True, 0, ""
            return False, int(proc.returncode or 1), (stderr or "").strip()
        except Exception as e:
            if proc is not None and proc.poll() is None:
                _terminate_popen(proc)
            return False, -1, str(e)

    def execute_detailed(
        self,
        action: str,
        target: str,
        reason: str = "",
        *,
        automated: bool | None = None,
        incident_id: str | None = None,
        heartbeat_cb: Callable[[], None] | None = None,
    ) -> ExecutionResult:
        """Execute a whitelisted action and return the structured ``ExecutionResult`` directly."""
        spec = get_action_spec(action)
        domain = spec.domain if spec is not None else None
        built = self._build_cmds_for_target(action, target, automated=automated)
        if built is None:
            result = ExecutionResult(
                action=action,
                success=False,
                rc=-1,
                domain=domain,
                target=target,
                stderr="not allowed",
            )
            self.last_result = result
            self.audit.log_action(
                action,
                False,
                -1,
                "not allowed",
                domain=domain,
                target=target,
                incident_id=incident_id,
            )
            return result

        param_key, cmds = built
        self.audit.log_intent(
            action,
            {param_key: target},
            cmds,
            reason,
            domain=domain,
            target=target,
            incident_id=incident_id,
        )

        if self.dry_run:
            for cmd in cmds:
                log.info("DRY RUN: %s", " ".join(cmd))
            result = ExecutionResult(
                action=action, success=True, rc=0, domain=domain, target=target
            )
            self.last_result = result
            self.audit.log_action(
                action,
                True,
                0,
                "dry run",
                domain=domain,
                target=target,
                incident_id=incident_id,
            )
            return result

        is_paired = bool(spec and spec.paired) and len(cmds) > 1
        cmd_timeout = float(spec.timeout_sec) if spec is not None else 30.0
        recovered_step1 = False

        for idx, cmd in enumerate(cmds):
            if idx > 0 and self.step_delay > 0:
                time.sleep(self.step_delay)

            ok, rc, stderr = self._run_single_cmd(cmd, timeout=cmd_timeout, heartbeat_cb=heartbeat_cb)
            if not ok and is_paired and idx > 0 and self.recovery_retries > 0:
                log.warning(
                    "Paired recovery step %d failed for %s (%s); retrying up to %d time(s) to avoid leaving target degraded",
                    idx,
                    action,
                    stderr or f"rc={rc}",
                    self.recovery_retries,
                )
                for _attempt in range(self.recovery_retries):
                    if self.step_delay > 0:
                        time.sleep(self.step_delay)
                    ok, rc, stderr = self._run_single_cmd(cmd, timeout=cmd_timeout, heartbeat_cb=heartbeat_cb)
                    if ok:
                        recovered_step1 = True
                        log.info("Paired recovery step %d succeeded on retry for %s", idx, action)
                        break

            if not ok:
                perm_denied = idx == 0 and _is_sudo_permission_error(rc, stderr)
                log.error(
                    "Command failed at step %d (rc=%d): %s | stderr=%s",
                    idx,
                    rc,
                    " ".join(cmd),
                    stderr,
                )
                result = ExecutionResult(
                    action=action,
                    success=False,
                    rc=rc,
                    domain=domain,
                    target=target,
                    failed_step=idx,
                    permission_denied=perm_denied,
                    stderr=stderr,
                )
                self.last_result = result
                audit_reason = stderr if rc == -1 and stderr else reason
                self.audit.log_action(
                    action,
                    False,
                    rc,
                    audit_reason,
                    stderr=stderr,
                    domain=domain,
                    target=target,
                    failed_step=idx,
                    incident_id=incident_id,
                )
                return result

        result = ExecutionResult(
            action=action,
            success=True,
            rc=0,
            domain=domain,
            target=target,
            recovered_step1=recovered_step1,
        )
        self.last_result = result
        self.audit.log_action(
            action,
            True,
            0,
            reason,
            domain=domain,
            target=target,
            incident_id=incident_id,
        )
        return result

    def execute_for_target(
        self,
        action: str,
        target: str,
        reason: str = "",
        *,
        automated: bool | None = None,
        incident_id: str | None = None,
        heartbeat_cb: Callable[[], None] | None = None,
    ) -> bool:
        """Execute a whitelisted action for any domain target (iface, systemd unit, or mount)."""
        return self.execute_detailed(
            action,
            target,
            reason,
            automated=automated,
            incident_id=incident_id,
            heartbeat_cb=heartbeat_cb,
        ).success

    def execute(
        self,
        action: str,
        iface: str,
        reason: str = "",
        *,
        incident_id: str | None = None,
        heartbeat_cb: Callable[[], None] | None = None,
    ) -> bool:
        """Backward-compatible WiFi execution wrapper."""
        return self.execute_for_target(
            action,
            iface,
            reason,
            incident_id=incident_id,
            heartbeat_cb=heartbeat_cb,
        )
