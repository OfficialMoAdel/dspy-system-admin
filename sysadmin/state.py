"""Atomic persistent state store (`state.json`) for cooldowns, attempts, and escalation halts."""
from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .shared.atomic_io import write_text_atomic

log = logging.getLogger(__name__)

DEFAULT_STATE_PATH = "~/.local/share/sysadmin/state.json"
STATE_SCHEMA_VERSION = 1


def make_target_key(domain: str, target: str) -> str:
    """Build canonical `<domain>:<target>` state key."""
    return f"{domain.strip()}:{target.strip()}"


def parse_target_key(raw: str) -> tuple[str, str]:
    """Parse canonical `<domain>:<target>` string into `(domain, target)`."""
    if ":" not in raw:
        raise ValueError(
            f"Invalid target '{raw}': expected '<domain>:<target>' (e.g. 'systemd:nginx.service', 'disk:/', 'wifi:wlP9s9')."
        )
    domain, target = raw.split(":", 1)
    domain = domain.strip()
    target = target.strip()
    if not domain or not target:
        raise ValueError(
            f"Invalid target '{raw}': both domain and target must be non-empty."
        )
    return domain, target


def _default_state() -> dict[str, Any]:
    return {
        "version": STATE_SCHEMA_VERSION,
        "updated_at": None,
        "active_plugins": [],
        "mode": "enforce",
        "targets": {},
        "chatops": {"telegram_offset": 0, "tickets": {}},
    }


class StateStore:
    """Thread-safe JSON state store using atomic write-and-rename (`os.replace`)."""

    def __init__(self, path: str | Path = DEFAULT_STATE_PATH):
        self.path = Path(path).expanduser()
        self._lock = threading.Lock()

    def load(self) -> dict[str, Any]:
        """Load persisted state from disk; returns empty default state if absent or corrupt."""
        with self._lock:
            if not self.path.is_file():
                return _default_state()
            try:
                raw = self.path.read_text(encoding="utf-8")
                data = json.loads(raw)
                if not isinstance(data, dict):
                    raise TypeError("State root must be a JSON object")
            except (OSError, ValueError, TypeError) as e:
                log.warning("Failed to load state from %s (%s); starting fresh", self.path, e)
                return _default_state()

        state = _default_state()
        state["version"] = int(data.get("version", STATE_SCHEMA_VERSION))
        state["updated_at"] = data.get("updated_at")
        plugins = data.get("active_plugins")
        if isinstance(plugins, list):
            state["active_plugins"] = [str(p) for p in plugins]
        mode = data.get("mode")
        if isinstance(mode, str) and mode:
            state["mode"] = mode
        targets = data.get("targets")
        if isinstance(targets, dict):
            state["targets"] = targets
        chatops = data.get("chatops")
        if isinstance(chatops, dict):
            state["chatops"] = chatops
        return state

    def save(self, data: dict[str, Any]) -> bool:
        """Atomically persist state via temp file + fsync + `os.replace` (ENOSPC-safe)."""
        payload = dict(data)
        payload["version"] = STATE_SCHEMA_VERSION
        payload["updated_at"] = datetime.now(timezone.utc).isoformat()
        encoded = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"

        with self._lock:
            try:
                write_text_atomic(
                    self.path,
                    encoded,
                    mode=0o600,
                    fsync=True,
                    restrictive_create=True,
                )
                return True
            except OSError as e:
                log.warning("Failed to persist state to %s: %s", self.path, e)
                return False

    def ack(self, target_key: str) -> tuple[bool, str]:
        """Clear an escalation halt (and failed attempts) for `<domain>:<target>` or `all`."""
        state = self.load()
        targets: dict[str, Any] = state.get("targets", {})

        if target_key.strip().lower() == "all":
            cleared = 0
            for _k, entry in targets.items():
                if isinstance(entry, dict) and (entry.get("halted") or entry.get("escalated_until", 0.0) > 0):
                    entry["halted"] = False
                    entry["halt_reason"] = ""
                    entry["halted_at"] = 0.0
                    entry["escalated_until"] = 0.0
                    entry["reminder_count"] = 0
                    entry["attempts"] = []
                    cleared += 1
            if cleared == 0:
                return False, "No active escalation halts to acknowledge."
            if not self.save(state):
                return False, f"Failed to write updated state to {self.path}."
            return True, f"Acknowledged and cleared {cleared} halted target(s)."

        domain, target = parse_target_key(target_key)
        canonical = make_target_key(domain, target)
        entry = targets.get(canonical)
        if not isinstance(entry, dict):
            return False, f"Target '{canonical}' not found in {self.path}."

        was_halted = bool(entry.get("halted")) or float(entry.get("escalated_until") or 0.0) > 0.0
        if not was_halted:
            return False, f"Target '{canonical}' is not currently halted."

        entry["halted"] = False
        entry["halt_reason"] = ""
        entry["halted_at"] = 0.0
        entry["escalated_until"] = 0.0
        entry["reminder_count"] = 0
        entry["attempts"] = []
        if not self.save(state):
            return False, f"Failed to write updated state to {self.path}."
        return True, f"Acknowledged halt for '{canonical}'. Automated remediation re-enabled."
