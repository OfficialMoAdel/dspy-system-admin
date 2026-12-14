"""Secure executor for whitelisted tiered sudo commands across domains."""
from __future__ import annotations

import logging
import re
import shlex
import subprocess
import time
from collections.abc import Iterable

from .audit import AuditLogger
from .constants import ALLOWED_ACTIONS, CMD_STEP_DELAY
from .distro import get_pkg_clean_command

log = logging.getLogger(__name__)

_SAFE_SERVICE_RE = re.compile(r"^[A-Za-z0-9@_.:-]+\.service$")


class SecureExecutor:
    def __init__(
        self,
        audit: AuditLogger,
        dry_run: bool = False,
        step_delay: float = CMD_STEP_DELAY,
        allowed_services: Iterable[str] | None = None,
        pkg_manager: str | None = None,
    ):
        self.audit = audit
        self.dry_run = dry_run
        self.step_delay = max(0.0, float(step_delay))
        self.allowed_services: set[str] | None = (
            {s.strip() for s in allowed_services if s and s.strip()}
            if allowed_services is not None
            else None
        )
        self.pkg_manager = pkg_manager

    def _validate_target(self, action: str, spec: dict, target: str) -> tuple[str, bool]:
        param_key = spec.get("param_key", "iface")
        if param_key == "iface":
            ok = target in spec.get("ifaces", [])
            return param_key, ok

        if param_key == "service":
            if not _SAFE_SERVICE_RE.match(target):
                return param_key, False
            allowed = (
                self.allowed_services
                if self.allowed_services is not None
                else set(spec.get("allowed_targets", []))
            )
            return param_key, target in allowed

        if param_key == "mount":
            allowed = set(spec.get("allowed_targets", []))
            return param_key, target in allowed

        return param_key, False

    def _build_cmds_for_target(self, action: str, target: str) -> tuple[str, list[list[str]]] | None:
        if action not in ALLOWED_ACTIONS:
            log.warning("Action '%s' not in whitelist", action)
            return None
        spec = ALLOWED_ACTIONS[action]
        param_key, ok = self._validate_target(action, spec, target)
        if not ok:
            log.warning("Target '%s' (%s) not allowed for action '%s'", target, param_key, action)
            return None
        raw_cmds = (
            [get_pkg_clean_command(override=self.pkg_manager)]
            if action == "pkg_cache_clean" and self.pkg_manager
            else spec["cmds"]
        )
        result: list[list[str]] = []
        for c in raw_cmds:
            formatted = c.format(**{param_key: target})
            result.append(["/usr/bin/sudo", "-n", *shlex.split(formatted)])
        return param_key, result

    def _build_cmds(self, action: str, iface: str) -> list[list[str]] | None:
        """Backward-compatible helper for WiFi interface actions."""
        built = self._build_cmds_for_target(action, iface)
        return built[1] if built is not None else None

    def execute_for_target(self, action: str, target: str, reason: str = "") -> bool:
        """Execute a whitelisted action for any domain target (iface, systemd unit, or mount)."""
        built = self._build_cmds_for_target(action, target)
        if built is None:
            self.audit.log_action(action, False, -1, "not allowed")
            return False

        param_key, cmds = built
        self.audit.log_intent(action, {param_key: target}, cmds, reason)

        if self.dry_run:
            for cmd in cmds:
                log.info("DRY RUN: %s", " ".join(cmd))
            self.audit.log_action(action, True, 0, "dry run")
            return True

        for idx, cmd in enumerate(cmds):
            if idx > 0 and self.step_delay > 0:
                time.sleep(self.step_delay)
            try:
                r = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=30)
                if r.returncode != 0:
                    stderr = (r.stderr or "").strip()
                    log.error(
                        "Command failed (rc=%d): %s | stderr=%s",
                        r.returncode,
                        " ".join(cmd),
                        stderr,
                    )
                    self.audit.log_action(
                        action, False, r.returncode, reason, stderr=stderr
                    )
                    return False
            except subprocess.TimeoutExpired as e:
                err = f"Command timed out after {e.timeout}s"
                log.error("%s: %s", err, " ".join(cmd))
                self.audit.log_action(action, False, -1, err, stderr=err)
                return False
            except Exception as e:
                log.error("Execution failed: %s", e)
                self.audit.log_action(action, False, -1, str(e), stderr=str(e))
                return False

        self.audit.log_action(action, True, 0, reason)
        return True

    def execute(self, action: str, iface: str, reason: str = "") -> bool:
        """Backward-compatible WiFi execution wrapper."""
        return self.execute_for_target(action, iface, reason)
