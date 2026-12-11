"""Secure executor for whitelisted tiered sudo commands."""
from __future__ import annotations

import logging
import shlex
import subprocess
import time

from .audit import AuditLogger
from .constants import ALLOWED_ACTIONS, CMD_STEP_DELAY

log = logging.getLogger(__name__)


class SecureExecutor:
    def __init__(
        self,
        audit: AuditLogger,
        dry_run: bool = False,
        step_delay: float = CMD_STEP_DELAY,
    ):
        self.audit = audit
        self.dry_run = dry_run
        self.step_delay = max(0.0, float(step_delay))

    def _build_cmds(self, action: str, iface: str) -> list[list[str]] | None:
        if action not in ALLOWED_ACTIONS:
            log.warning("Action '%s' not in whitelist", action)
            return None
        spec = ALLOWED_ACTIONS[action]
        if iface not in spec["ifaces"]:
            log.warning("Interface '%s' not allowed for action '%s'", iface, action)
            return None
        result: list[list[str]] = []
        for c in spec["cmds"]:
            result.append(["/usr/bin/sudo", "-n"] + shlex.split(c.format(iface=iface)))
        return result

    def execute(self, action: str, iface: str, reason: str = "") -> bool:
        cmds = self._build_cmds(action, iface)
        if cmds is None:
            self.audit.log_action(action, False, -1, "not allowed")
            return False

        self.audit.log_intent(action, {"iface": iface}, cmds, reason)

        if self.dry_run:
            for cmd in cmds:
                log.info("DRY RUN: %s", " ".join(cmd))
            self.audit.log_action(action, True, 0, "dry run")
            return True

        for idx, cmd in enumerate(cmds):
            if idx > 0 and self.step_delay > 0:
                time.sleep(self.step_delay)
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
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
