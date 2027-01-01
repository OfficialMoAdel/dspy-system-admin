"""JSONL audit logger with bounded rotation, incident correlation, and ENOSPC resilience."""
from __future__ import annotations

import contextlib
import json
import logging
import os
import socket
import threading
import weakref
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..shared.atomic_io import exclusive_file_lock, is_posix, sanitize_utf8_with_bytes

log = logging.getLogger(__name__)

DEFAULT_PATH = "~/.local/share/sysadmin/audit.jsonl"
DEFAULT_MAX_BYTES = 10 * 1024 * 1024  # 10 MiB per audit file
DEFAULT_BACKUP_COUNT = 5
MAX_STDERR_LEN = 500
MAX_LOG_SNIPPET_LEN = 1200


class _PathLock:
    """Weak-referenceable wrapper around ``threading.Lock`` for per-path registries."""

    def __init__(self) -> None:
        self.lock = threading.Lock()


_PATH_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: weakref.WeakValueDictionary[Path, _PathLock] = weakref.WeakValueDictionary()


def _acquire_path_lock(path: Path) -> _PathLock:
    """Return a shared ``_PathLock`` keyed by resolved path without leaking unused entries."""
    key = path.resolve(strict=False)
    with _PATH_LOCKS_GUARD:
        entry = _PATH_LOCKS.get(key)
        if entry is None:
            entry = _PathLock()
            _PATH_LOCKS[key] = entry
        return entry


class AuditLogger:
    """Append-only JSONL audit logger with bounded rotation and ENOSPC resilience.

    In-process serialization uses a weak-referenced lock registry keyed by resolved
    audit file path so separate ``AuditLogger`` instances targeting the same file do
    not race on rotation. Cross-process rotation and append safety on POSIX uses a
    sidecar ``fcntl.flock`` lock (degrading to the in-process per-path thread lock
    on Windows or lock-hostile filesystems, where rotation cannot be serialized
    across processes).
    """

    def __init__(
        self,
        path: str = DEFAULT_PATH,
        *,
        mode: str = "enforce",
        simulated: bool = False,
        host: str | None = None,
        max_bytes: int = DEFAULT_MAX_BYTES,
        backup_count: int = DEFAULT_BACKUP_COUNT,
    ):
        self.path = Path(path).expanduser()
        self.mode = mode
        self.simulated = bool(simulated)
        self.host = host or socket.gethostname()
        self.max_bytes = max(0, int(max_bytes))
        self.backup_count = max(0, int(backup_count))
        self._path_lock = _acquire_path_lock(self.path)
        self._lock = self._path_lock.lock
        self._lock_warned = False
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            log.warning("Unable to create audit directory %s: %s", self.path.parent, e)

    def _warn_lock_unavailable(self, exc: OSError) -> None:
        if not self._lock_warned:
            self._lock_warned = True
            log.warning(
                "AuditLogger file lock unavailable for %s (%s); continuing with in-process thread lock only",
                self.path,
                exc,
            )
        else:
            log.debug(
                "AuditLogger file lock unavailable for %s (%s); continuing with thread lock",
                self.path,
                exc,
            )

    def _rotate_if_needed(self, incoming_bytes: int) -> None:
        if self.max_bytes <= 0 or not self.path.exists():
            return
        try:
            current_size = self.path.stat().st_size
        except OSError:
            return
        if current_size + incoming_bytes <= self.max_bytes:
            return

        if self.backup_count == 0:
            with contextlib.suppress(OSError):
                self.path.unlink()
            return

        for idx in range(self.backup_count - 1, 0, -1):
            src = Path(f"{self.path}.{idx}")
            dst = Path(f"{self.path}.{idx + 1}")
            if src.exists():
                with contextlib.suppress(OSError):
                    src.replace(dst)

        first_backup = Path(f"{self.path}.1")
        with contextlib.suppress(OSError):
            self.path.replace(first_backup)
            if is_posix():
                with contextlib.suppress(OSError):
                    os.chmod(first_backup, 0o600)

    def _write(self, record: dict, *, incident_id: str | None = None) -> bool:
        """Append a JSONL record under per-path thread + POSIX ``flock`` without mutating `record`."""
        payload = dict(record)
        payload["ts"] = datetime.now(timezone.utc).isoformat()
        payload.setdefault("host", self.host)
        payload.setdefault("mode", self.mode)
        payload.setdefault("simulated", self.simulated)
        if incident_id is not None:
            payload["incident_id"] = incident_id
        try:
            raw_line = json.dumps(payload, ensure_ascii=False, default=str) + "\n"
            line, line_bytes = sanitize_utf8_with_bytes(raw_line)
            with exclusive_file_lock(
                self.path,
                thread_lock=self._lock,
                create_parent=True,
                on_lock_unavailable=self._warn_lock_unavailable,
            ):
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._rotate_if_needed(len(line_bytes))
                if is_posix():
                    fd = os.open(
                        str(self.path),
                        os.O_WRONLY | os.O_CREAT | os.O_APPEND,
                        0o600,
                    )
                    fd_owned = True
                    fchmod_ok = False
                    try:
                        if hasattr(os, "fchmod"):
                            with contextlib.suppress(OSError):
                                os.fchmod(fd, 0o600)
                                fchmod_ok = True
                        f = os.fdopen(fd, "a", encoding="utf-8")
                        fd_owned = False
                        with f:
                            f.write(line)
                    finally:
                        if fd_owned:
                            with contextlib.suppress(OSError):
                                os.close(fd)
                        if not fchmod_ok:
                            with contextlib.suppress(OSError):
                                os.chmod(self.path, 0o600)
                else:
                    with self.path.open("a", encoding="utf-8") as f:
                        f.write(line)
            return True
        except Exception as e:
            log.warning(
                "Audit write failed for %s (%s); fallback event=%s",
                self.path,
                e,
                payload.get("event"),
            )
            return False

    def log_intent(
        self,
        action: str,
        params: dict,
        cmds: Sequence[Sequence[str]] | Sequence[str],
        reason: str,
        *,
        domain: str | None = None,
        target: str | None = None,
        incident_id: str | None = None,
    ):
        """Log intended command(s) prior to execution."""
        cmd_strings = (
            [" ".join(cmds)]  # type: ignore[arg-type]
            if cmds and isinstance(cmds[0], str)
            else [" ".join(c) for c in cmds]  # type: ignore[arg-type]
        )

        record: dict[str, Any] = {
            "event": "intent",
            "action": action,
            "params": params,
            "cmds": cmd_strings,
            "cmd": cmd_strings[0] if cmd_strings else "",
            "reason": reason,
        }
        if domain is not None:
            record["domain"] = domain
        if target is not None:
            record["target"] = target
        self._write(record, incident_id=incident_id)

    def log_action(
        self,
        action: str,
        success: bool,
        rc: int,
        reason: str,
        stderr: str = "",
        domain: str | None = None,
        target: str | None = None,
        failed_step: int | None = None,
        *,
        incident_id: str | None = None,
    ):
        """Log execution result including truncated stderr and optional domain/target/step metadata."""
        record: dict = {
            "event": "action",
            "action": action,
            "success": success,
            "rc": rc,
            "reason": reason,
        }
        if domain is not None:
            record["domain"] = domain
        if target is not None:
            record["target"] = target
        if failed_step is not None:
            record["failed_step"] = failed_step
        if stderr:
            record["stderr"] = stderr[:MAX_STDERR_LEN]
        self._write(record, incident_id=incident_id)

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
        *,
        incident_id: str | None = None,
        llm_latency_ms: float | None = None,
        correlation_id: str | None = None,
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
        if llm_latency_ms is not None and llm_latency_ms >= 0:
            record["llm_latency_ms"] = round(float(llm_latency_ms), 2)
        if correlation_id:
            record["correlation_id"] = correlation_id
        self._write(record, incident_id=incident_id)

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
        *,
        incident_id: str | None = None,
        domain: str = "wifi",
        target: str | None = None,
    ):
        """Log closed-loop post-action verification outcome for WiFi."""
        record: dict = {
            "event": "verification",
            "domain": domain,
            "action": action,
            "recovered": recovered,
            "state": state,
            "rx_mbps": rx_mbps,
            "tx_mbps": tx_mbps,
            "signal": signal,
            "ping_ok": ping_ok,
            "attempt": attempt,
        }
        if target is not None:
            record["target"] = target
        self._write(record, incident_id=incident_id)

    def log_plugin_verification(
        self,
        domain: str,
        target: str,
        action: str,
        recovered: bool,
        details: dict,
        attempt: int = 1,
        *,
        incident_id: str | None = None,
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
            },
            incident_id=incident_id,
        )

    def log_escalation(
        self,
        iface: str,
        reason: str,
        attempts: list[dict],
        notified: bool,
        domain: str | None = None,
        webhook_notified: bool | None = None,
        desktop_notified: bool | None = None,
        *,
        incident_id: str | None = None,
        correlation_id: str | None = None,
    ):
        """Log escalation event when automated remediation is halted."""
        record: dict = {
            "event": "escalation",
            "interface": iface,
            "target": iface,
            "reason": reason[:MAX_STDERR_LEN],
            "attempts": attempts,
            "notified": notified,
        }
        if domain is not None:
            record["domain"] = domain
        if webhook_notified is not None:
            record["webhook_notified"] = webhook_notified
        if desktop_notified is not None:
            record["desktop_notified"] = desktop_notified
        if correlation_id:
            record["correlation_id"] = correlation_id
        self._write(record, incident_id=incident_id)

    def log_error(
        self,
        stage: str,
        error: str,
        *,
        domain: str | None = None,
        target: str | None = None,
        incident_id: str | None = None,
    ):
        """Log runtime errors without crashing the daemon."""
        record: dict[str, Any] = {
            "event": "error",
            "stage": stage,
            "error": error[:MAX_STDERR_LEN],
        }
        if domain is not None:
            record["domain"] = domain
        if target is not None:
            record["target"] = target
        self._write(record, incident_id=incident_id)

    def log_shadow_action(
        self,
        domain: str,
        target: str,
        action: str,
        reason: str,
        *,
        incident_id: str | None = None,
        correlation_id: str | None = None,
    ):
        """Log what action would have been executed in --shadow mode without calling sudo."""
        record: dict = {
            "event": "shadow_action",
            "mode": "shadow",
            "domain": domain,
            "target": target,
            "action": action,
            "would_execute": action,
            "message": f"would have executed {action} on {domain}:{target}",
            "reason": reason[:MAX_STDERR_LEN],
        }
        if correlation_id:
            record["correlation_id"] = correlation_id
        self._write(record, incident_id=incident_id)

    def log_llm_unavailable(
        self,
        domain: str,
        target: str,
        consecutive_failures: int,
        error: str,
        notified: bool,
        *,
        fallback_action: str | None = None,
        incident_id: str | None = None,
    ):
        """Log rate-limited LLM unavailability alert (e.g. Ollama down / OOM / timeout)."""
        record: dict = {
            "event": "llm_unavailable",
            "domain": domain,
            "target": target,
            "consecutive_failures": int(consecutive_failures),
            "error": error[:MAX_STDERR_LEN],
            "notified": bool(notified),
        }
        if fallback_action is not None:
            record["fallback_action"] = fallback_action
        self._write(record, incident_id=incident_id)

    def log_forensic_snapshot(
        self,
        domain: str,
        target: str,
        action: str,
        snapshot_path: str,
        *,
        incident_id: str | None = None,
    ):
        """Link a captured pre-action forensic snapshot to an incident_id."""
        self._write(
            {
                "event": "forensic_snapshot",
                "domain": domain,
                "target": target,
                "action": action,
                "snapshot_path": snapshot_path,
            },
            incident_id=incident_id,
        )

    def log_halt_cleared(
        self,
        domain: str,
        target: str,
        reason: str,
        *,
        incident_id: str | None = None,
    ):
        """Log automatic or manual clearing of an escalation halt."""
        self._write(
            {
                "event": "halt_cleared",
                "domain": domain,
                "target": target,
                "reason": reason[:MAX_STDERR_LEN],
            },
            incident_id=incident_id,
        )

    def log_config_drift(
        self,
        domain: str,
        target: str,
        changed_files: list[dict],
        window_sec: float,
        *,
        incident_id: str | None = None,
    ):
        """Log a Config-Drift Gate trigger blocking auto-remediation after recent config changes."""
        self._write(
            {
                "event": "config_drift",
                "domain": domain,
                "target": target,
                "window_sec": float(window_sec),
                "changed_files": list(changed_files),
            },
            incident_id=incident_id,
        )

    def log_correlated_hold(
        self,
        domain: str,
        target: str,
        held_by: list[str],
        reason: str,
        *,
        incident_id: str | None = None,
        correlation_id: str | None = None,
    ):
        """Log a cross-domain correlation hold deferring downstream remediation while a root cause is active."""
        record: dict = {
            "event": "correlated_hold",
            "domain": domain,
            "target": target,
            "held_by": list(held_by),
            "reason": reason[:MAX_STDERR_LEN],
        }
        if correlation_id:
            record["correlation_id"] = correlation_id
        self._write(record, incident_id=incident_id)

    def log_human_resolution(
        self,
        domain: str,
        target: str,
        resolution: str,
        reason: str,
        *,
        actor: str = "operator",
        verified_issue_type: str | None = None,
        verified_severity: str | None = None,
        verified_action: str | None = None,
        recovered: bool = True,
        ticket_token: str | None = None,
        incident_id: str | None = None,
        correlation_id: str | None = None,
    ):
        """Log verified human-in-the-loop resolution (ChatOps or CLI) for audit & DSPy ground-truth feedback."""
        record: dict = {
            "event": "human_resolution",
            "domain": domain,
            "target": target,
            "resolution": str(resolution),
            "reason": str(reason)[:MAX_STDERR_LEN],
            "actor": str(actor),
            "recovered": bool(recovered),
        }
        if verified_issue_type is not None:
            record["verified_issue_type"] = verified_issue_type
        if verified_severity is not None:
            record["verified_severity"] = verified_severity
        if verified_action is not None:
            record["verified_action"] = verified_action
        if ticket_token:
            record["ticket_token"] = ticket_token
        if correlation_id:
            record["correlation_id"] = correlation_id
        self._write(record, incident_id=incident_id)
