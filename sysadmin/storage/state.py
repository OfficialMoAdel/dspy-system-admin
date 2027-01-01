"""Atomic persistent state store (`state.json`) for cooldowns, attempts, and escalation halts."""
from __future__ import annotations

import contextlib
import json
import logging
import threading
import weakref
from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

from ..shared.atomic_io import exclusive_file_lock, write_text_atomic
from ..shared.audit_io import parse_non_negative_int
from ..shared.units import normalize_unit_name

log = logging.getLogger(__name__)

DEFAULT_STATE_PATH = "~/.local/share/sysadmin/state.json"
STATE_SCHEMA_VERSION = 1

_T = TypeVar("_T")


class _StatePathLock:
    """Weak-referenceable wrapper around ``threading.Lock`` for per-path state registries."""

    def __init__(self) -> None:
        self.lock = threading.Lock()


_STATE_PATH_LOCKS_GUARD = threading.Lock()
_STATE_PATH_LOCKS: weakref.WeakValueDictionary[Path, _StatePathLock] = weakref.WeakValueDictionary()


def _get_state_path_lock(path: Path) -> _StatePathLock:
    key = path.resolve(strict=False)
    with _STATE_PATH_LOCKS_GUARD:
        holder = _STATE_PATH_LOCKS.get(key)
        if holder is None:
            holder = _StatePathLock()
            _STATE_PATH_LOCKS[key] = holder
        return holder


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
    """Thread- and POSIX process-safe JSON state store using atomic write-and-rename (``os.replace``).

    Cross-process exclusion uses ``fcntl.flock`` on POSIX; on Windows (where ``fcntl`` is
    unavailable) or filesystems that reject locking, operations degrade to an in-process
    ``threading.Lock`` only.
    """

    def __init__(self, path: str | Path = DEFAULT_STATE_PATH):
        self.path = Path(path).expanduser()
        self._lock_holder = _get_state_path_lock(self.path)
        self._lock = self._lock_holder.lock
        self._lock_warned = False

    def _warn_lock_unavailable(self, exc: OSError) -> None:
        if not self._lock_warned:
            self._lock_warned = True
            log.warning(
                "StateStore file lock unavailable for %s (%s); continuing with in-process thread lock only",
                self.path,
                exc,
            )
        else:
            log.debug("StateStore file lock unavailable for %s (%s); continuing with thread lock", self.path, exc)

    @contextlib.contextmanager
    def _exclusive_lock(self, *, create_parent: bool = True) -> Iterator[None]:
        """Acquire in-process threading lock and, on POSIX, a cross-process ``fcntl.flock`` lock."""
        with exclusive_file_lock(
            self.path,
            thread_lock=self._lock,
            create_parent=create_parent,
            on_lock_unavailable=self._warn_lock_unavailable,
        ):
            yield

    def _load_unlocked(self) -> dict[str, Any]:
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
        state["version"] = parse_non_negative_int(
            data.get("version", STATE_SCHEMA_VERSION),
            STATE_SCHEMA_VERSION,
        )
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

    def _save_unlocked(self, data: dict[str, Any]) -> bool:
        payload = dict(data)
        payload["version"] = STATE_SCHEMA_VERSION
        payload["updated_at"] = datetime.now(timezone.utc).isoformat()
        encoded = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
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

    def load(self) -> dict[str, Any]:
        """Load persisted state from disk; returns empty default state if absent or corrupt."""
        with self._lock:
            return self._load_unlocked()

    def save(self, data: dict[str, Any]) -> bool:
        """Atomically persist state via temp file + fsync + `os.replace` (ENOSPC-safe)."""
        with self._exclusive_lock(create_parent=True):
            return self._save_unlocked(data)

    def update(
        self,
        mutator: Callable[[dict[str, Any]], _T],
        *,
        save_if: Callable[[_T], bool] | None = None,
    ) -> tuple[bool, _T]:
        """Atomically load, mutate, and persist state under the exclusive store lock.

        ``mutator`` runs while both ``self._lock`` (non-reentrant ``threading.Lock``) and
        the POSIX ``fcntl.flock`` lock are held. It must only modify the passed ``state``
        dict in-place, must NEVER re-enter ``load()``, ``save()``, ``update()``, or ``ack()``
        on the same ``StateStore`` instance (which will deadlock), and should avoid blocking
        or network I/O.
        """
        with self._exclusive_lock(create_parent=True):
            state = self._load_unlocked()
            result = mutator(state)
            if save_if is not None and not save_if(result):
                return False, result
            return self._save_unlocked(state), result

    @staticmethod
    def _clear_halt_entry(entry: dict[str, Any]) -> None:
        entry["halted"] = False
        entry["halt_reason"] = ""
        entry["halted_at"] = 0.0
        entry["escalated_until"] = 0.0
        entry["reminder_count"] = 0
        entry["attempts"] = []
        entry["last_action_ts"] = 0.0
        entry["ack_seq"] = parse_non_negative_int(entry.get("ack_seq"), 0) + 1

    @classmethod
    def _is_entry_halted(cls, entry: dict[str, Any]) -> bool:
        if entry.get("halted"):
            return True
        try:
            return float(entry.get("escalated_until") or 0.0) > 0.0
        except (TypeError, ValueError, OverflowError):
            return False

    @classmethod
    def clear_halt_in_state(
        cls,
        state: dict[str, Any],
        target_key: str,
        *,
        state_path: Path | None = None,
    ) -> tuple[bool, str, bool]:
        """Clear halt on ``state`` in-place; returns ``(ok, message, modified)``."""
        targets = state.get("targets")
        if not isinstance(targets, dict):
            targets = {}
            state["targets"] = targets

        if target_key.strip().lower() == "all":
            cleared = 0
            for _k, entry in targets.items():
                if isinstance(entry, dict) and cls._is_entry_halted(entry):
                    cls._clear_halt_entry(entry)
                    cleared += 1
            if cleared == 0:
                return False, "No active escalation halts to acknowledge.", False
            return True, f"Acknowledged and cleared {cleared} halted target(s).", True

        domain, raw_target = parse_target_key(target_key)
        target = normalize_unit_name(raw_target) if domain == "systemd" else raw_target
        canonical = make_target_key(domain, target)
        entry = targets.get(canonical)
        if not isinstance(entry, dict) and target != raw_target:
            legacy_key = make_target_key(domain, raw_target)
            entry = targets.get(legacy_key)
            if isinstance(entry, dict):
                canonical = legacy_key
        if not isinstance(entry, dict):
            suffix = f" in {state_path}" if state_path is not None else ""
            return False, f"Target '{canonical}' not found{suffix}.", False

        if not cls._is_entry_halted(entry):
            return False, f"Target '{canonical}' is not currently halted.", False

        cls._clear_halt_entry(entry)
        return True, f"Acknowledged halt for '{canonical}'. Automated remediation re-enabled.", True

    def ack(self, target_key: str) -> tuple[bool, str]:
        """Clear an escalation halt (and failed attempts) for `<domain>:<target>` or `all`."""
        with self._exclusive_lock(create_parent=False):
            state = self._load_unlocked()
            ok, message, modified = self.clear_halt_in_state(state, target_key, state_path=self.path)
            if not modified:
                return ok, message
            if not self._save_unlocked(state):
                return False, f"Failed to write updated state to {self.path}."
            return True, message
