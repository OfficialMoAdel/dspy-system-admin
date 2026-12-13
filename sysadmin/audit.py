"""JSONL audit logger for security compliance and closed-loop telemetry."""
from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

DEFAULT_PATH = "~/.local/share/sysadmin/audit.jsonl"
MAX_STDERR_LEN = 500
MAX_LOG_SNIPPET_LEN = 1200


class AuditLogger:
    def __init__(self, path: str = DEFAULT_PATH):
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _write(self, record: dict):
        record["ts"] = datetime.now(UTC).isoformat()
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def log_intent(
        self,
        action: str,
        params: dict,
        cmds: Sequence[Sequence[str]] | Sequence[str],
        reason: str,
    ):
        """Log intended command(s) prior to execution."""
        cmd_strings = (
            [" ".join(cmds)]  # type: ignore[arg-type]
            if cmds and isinstance(cmds[0], str)
            else [" ".join(c) for c in cmds]  # type: ignore[arg-type]
        )

        self._write(
            {
                "event": "intent",
                "action": action,
                "params": params,
                "cmds": cmd_strings,
                "cmd": cmd_strings[0] if cmd_strings else "",
                "reason": reason,
            }
        )

    def log_action(
        self,
        action: str,
        success: bool,
        rc: int,
        reason: str,
        stderr: str = "",
    ):
        """Log execution result including truncated stderr on failure."""
        record = {
            "event": "action",
            "action": action,
            "success": success,
            "rc": rc,
            "reason": reason,
        }
        if stderr:
            record["stderr"] = stderr[:MAX_STDERR_LEN]
        self._write(record)

    def log_decision(
        self,
        diag: dict,
        decision: dict,
        reason: str,
        metrics: dict | None = None,
        recent_logs: str = "",
        previous_attempts: str = "",
        domain: str | None = None,
        target: str | None = None,
    ):
        record = {
            "event": "decision",
            "diag": diag,
            "decision": decision,
            "reason": reason,
        }
        if domain is not None:
            record["domain"] = domain
        if target is not None:
            record["target"] = target
        if metrics is not None:
            record["metrics"] = metrics
        if recent_logs:
            record["recent_logs"] = recent_logs[:MAX_LOG_SNIPPET_LEN]
        if previous_attempts:
            record["previous_attempts"] = previous_attempts[:MAX_STDERR_LEN]
        self._write(record)

    def log_verification(
        self,
        action: str,
        recovered: bool,
        state: str,
        rx_mbps: float,
        tx_mbps: float,
        signal: int,
        ping_ok: bool,
        attempt: int = 1,
    ):
        """Log closed-loop post-action verification outcome for WiFi."""
        self._write(
            {
                "event": "verification",
                "action": action,
                "recovered": recovered,
                "state": state,
                "rx_mbps": rx_mbps,
                "tx_mbps": tx_mbps,
                "signal": signal,
                "ping_ok": ping_ok,
                "attempt": attempt,
            }
        )

    def log_plugin_verification(
        self,
        domain: str,
        target: str,
        action: str,
        recovered: bool,
        details: dict,
        attempt: int = 1,
    ):
        """Log closed-loop post-action verification outcome for any domain plugin."""
        self._write(
            {
                "event": "verification",
                "domain": domain,
                "target": target,
                "action": action,
                "recovered": recovered,
                "details": details,
                "attempt": attempt,
            }
        )

    def log_escalation(
        self,
        iface: str,
        reason: str,
        attempts: list[dict],
        notified: bool,
        domain: str | None = None,
    ):
        """Log escalation event when automated remediation is halted."""
        record = {
            "event": "escalation",
            "interface": iface,
            "target": iface,
            "reason": reason[:MAX_STDERR_LEN],
            "attempts": attempts,
            "notified": notified,
        }
        if domain is not None:
            record["domain"] = domain
        self._write(record)

    def log_error(self, stage: str, error: str):
        """Log runtime errors without crashing the daemon."""
        self._write({"event": "error", "stage": stage, "error": error[:MAX_STDERR_LEN]})
