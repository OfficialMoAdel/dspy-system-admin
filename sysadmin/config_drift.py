"""Deterministic Config-Drift Gate (P3-1) tracking config mtimes & SHA-256 checksums."""
from __future__ import annotations

import hashlib
import logging
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .plugins.systemd_plugin import normalize_unit_name

log = logging.getLogger(__name__)

DEFAULT_CONFIG_DRIFT_WINDOW = 900.0  # 15 minutes
DEFAULT_MAX_FILES_PER_PATH = 500
DEFAULT_MAX_FILE_BYTES = 2 * 1024 * 1024  # 2 MiB hashing cap
_FUTURE_MTIME_TOLERANCE_SEC = 60.0
_SKIP_DIR_NAMES: frozenset[str] = frozenset({".git", "__pycache__"})

DEFAULT_SERVICE_CONFIG_PATHS: dict[str, tuple[str, ...]] = {
    "nginx.service": ("/etc/nginx",),
    "postgresql.service": (
        "/etc/postgresql",
        "/var/lib/pgsql/data/postgresql.conf",
        "/var/lib/pgsql/data/pg_hba.conf",
    ),
    "docker.service": ("/etc/docker",),
    "apache2.service": ("/etc/apache2",),
    "httpd.service": ("/etc/httpd",),
    "redis-server.service": ("/etc/redis",),
    "redis.service": ("/etc/redis", "/etc/redis.conf"),
    "sshd.service": ("/etc/ssh",),
    "caddy.service": ("/etc/caddy",),
    "traefik.service": ("/etc/traefik",),
    "mariadb.service": ("/etc/mysql", "/etc/my.cnf", "/etc/my.cnf.d"),
    "mysql.service": ("/etc/mysql", "/etc/my.cnf"),
}


@dataclass(frozen=True)
class ChangedConfigFile:
    """Single config file detected as changed within the drift window."""

    path: str
    change_type: str  # "modified" | "added" | "deleted" | "recent_mtime"
    age_sec: float
    sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "change_type": self.change_type,
            "age_sec": round(float(self.age_sec), 2),
            "sha256": self.sha256,
        }


@dataclass(frozen=True)
class ConfigDriftResult:
    """Deterministic Config-Drift Gate evaluation result for a service."""

    drifted: bool
    service: str
    window_sec: float
    watched_paths: tuple[str, ...] = ()
    changed_files: tuple[ChangedConfigFile, ...] = ()

    def summary(self, max_files: int = 3) -> str:
        if not self.drifted or not self.changed_files:
            return f"No config drift detected for {self.service} within {self.window_sec:g}s"
        shown = self.changed_files[: max(1, max_files)]
        parts = [f"{f.path} ({f.change_type}, {round(f.age_sec)}s ago)" for f in shown]
        extra = len(self.changed_files) - len(shown)
        if extra > 0:
            parts.append(f"+{extra} more")
        return (
            f"Recent config change(s) within {round(self.window_sec)}s window: "
            + ", ".join(parts)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "drifted": self.drifted,
            "service": self.service,
            "window_sec": self.window_sec,
            "watched_paths": list(self.watched_paths),
            "changed_files": [f.to_dict() for f in self.changed_files],
        }


@dataclass(frozen=True)
class _FileFingerprint:
    mtime_ns: int
    size: int
    sha256: str | None


def parse_config_drift_paths(
    raw: str | Mapping[str, Sequence[str] | str] | Sequence[str] | None,
) -> dict[str, list[str]]:
    """Parse service->config-path mappings from CLI/env strings, sequences, or dicts.

    Supported string entries (comma-separated):
      - `nginx.service=/etc/nginx`
      - `nginx=/etc/nginx;/etc/ssl/nginx` (normalizes `nginx` -> `nginx.service`)
      - `*=/etc/custom-configs` or plain `/etc/custom-configs` (wildcard watched for all services)
    """
    result: dict[str, list[str]] = {}
    if not raw:
        return result

    def _add(key: str, path_str: str) -> None:
        cleaned = path_str.strip()
        if not cleaned:
            return
        norm_key = "*" if key.strip() == "*" else normalize_unit_name(key)
        bucket = result.setdefault(norm_key, [])
        if cleaned not in bucket:
            bucket.append(cleaned)

    if isinstance(raw, Mapping):
        for svc, paths in raw.items():
            if isinstance(paths, str):
                for p in paths.split(";"):
                    _add(str(svc), p)
            else:
                for p in paths:
                    _add(str(svc), str(p))
        return result

    entries: list[str]
    if isinstance(raw, str):
        entries = [part.strip() for part in raw.split(",") if part.strip()]
    else:
        entries = []
        for item in raw:
            for part in str(item).split(","):
                if part.strip():
                    entries.append(part.strip())

    for entry in entries:
        if "=" in entry:
            svc_part, paths_part = entry.split("=", 1)
            svc_clean = svc_part.strip()
            if not svc_clean:
                continue
            for p in paths_part.split(";"):
                _add(svc_clean, p)
        else:
            for p in entry.split(";"):
                _add("*", p)

    return result


def _hash_file_sha256(path: Path, max_bytes: int) -> str | None:
    try:
        size = path.stat().st_size
        if size > max_bytes:
            return None
        h = hashlib.sha256()
        with path.open("rb") as f:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


class ConfigDriftGate:
    """Tracks config file mtimes and SHA-256 checksums to block restarts after recent config edits.

    Combines:
    - Cold-start protection: files modified within `window_sec` before the first scan are flagged
      as `recent_mtime`.
    - Live content-drift protection: subsequent scans compare SHA-256 digests (falling back to
      `(mtime_ns, size)` for oversized files) so edits are caught even if mtime is preserved,
      while pure `touch` with unchanged content does not cause false positives.
    - Deletion & addition detection within watched directories.
    - Graceful resilience to missing paths and `PermissionError` on unreadable files.
    """

    def __init__(
        self,
        service_paths: Mapping[str, Sequence[str] | str] | Sequence[str] | str | None = None,
        *,
        window_sec: float = DEFAULT_CONFIG_DRIFT_WINDOW,
        include_defaults: bool = True,
        max_files_per_path: int = DEFAULT_MAX_FILES_PER_PATH,
        max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
        clock: Callable[[], float] | None = None,
    ):
        self.window_sec = max(0.0, float(window_sec))
        self.max_files_per_path = max(1, int(max_files_per_path))
        self.max_file_bytes = max(1024, int(max_file_bytes))
        self._clock = clock or time.time

        merged: dict[str, list[str]] = {}
        if include_defaults:
            for svc, paths in DEFAULT_SERVICE_CONFIG_PATHS.items():
                merged[svc] = list(paths)

        custom = parse_config_drift_paths(service_paths)
        for svc, paths in custom.items():
            # Explicit per-service overrides replace defaults for that service; wildcard appends
            if svc == "*":
                bucket = merged.setdefault("*", [])
                for p in paths:
                    if p not in bucket:
                        bucket.append(p)
            else:
                merged[svc] = list(paths)

        self._service_paths: dict[str, tuple[str, ...]] = {
            svc: tuple(paths) for svc, paths in merged.items()
        }

        # State per watched root path
        self._initialized_roots: set[str] = set()
        self._root_files: dict[str, dict[str, _FileFingerprint]] = {}
        # Active drift events per file_path -> (changed_at_epoch, change_type, sha256)
        self._drift_events: dict[str, tuple[float, str, str | None]] = {}

    def _now(self) -> float:
        return float(self._clock())

    def paths_for_service(self, service: str) -> tuple[str, ...]:
        """Resolve watched config paths for `service`, handling instanced units (`foo@bar.service`)."""
        unit = normalize_unit_name(service)
        collected: list[str] = []

        def _extend(paths: Sequence[str]) -> None:
            for p in paths:
                if p not in collected:
                    collected.append(p)

        if unit in self._service_paths:
            _extend(self._service_paths[unit])

        # Instanced unit fallback: nginx@site.com.service -> nginx@.service -> nginx.service
        if "@" in unit:
            prefix = unit.split("@", 1)[0]
            for fallback_unit in (f"{prefix}@.service", f"{prefix}.service"):
                if fallback_unit in self._service_paths:
                    _extend(self._service_paths[fallback_unit])

        if "*" in self._service_paths:
            _extend(self._service_paths["*"])

        return tuple(collected)

    def _scan_root(self, root_str: str) -> dict[str, _FileFingerprint]:
        root = Path(root_str).expanduser()
        files: dict[str, _FileFingerprint] = {}

        try:
            exists = root.exists()
        except OSError:
            return files
        if not exists:
            return files

        def _record_file(fp: Path) -> None:
            try:
                st = fp.stat()
            except OSError as e:
                log.debug("ConfigDriftGate skipping unreadable %s: %s", fp, e)
                return
            sha = _hash_file_sha256(fp, self.max_file_bytes)
            files[str(fp)] = _FileFingerprint(
                mtime_ns=st.st_mtime_ns,
                size=st.st_size,
                sha256=sha,
            )

        if root.is_file():
            _record_file(root)
            return files

        if root.is_dir():
            count = 0
            try:
                for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
                    dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIR_NAMES)
                    for fname in sorted(filenames):
                        if count >= self.max_files_per_path:
                            log.debug(
                                "ConfigDriftGate reached max_files_per_path=%d under %s",
                                self.max_files_per_path,
                                root,
                            )
                            return files
                        fp = Path(dirpath) / fname
                        if fp.is_symlink():
                            continue
                        _record_file(fp)
                        count += 1
            except OSError as e:
                log.debug("ConfigDriftGate walk interrupted for %s: %s", root, e)

        return files

    def _refresh_root(self, root_str: str, now: float) -> set[str]:
        """Scan `root_str`, update baseline & drift events, and return all tracked file paths for this root."""
        current = self._scan_root(root_str)
        initialized = root_str in self._initialized_roots
        previous = self._root_files.get(root_str, {})
        tracked_paths: set[str] = set(current.keys()) | set(previous.keys())

        if not initialized:
            # Cold-start scan: record baseline and flag files whose mtime is already within window_sec
            for fpath, fp in current.items():
                mtime_sec = fp.mtime_ns / 1_000_000_000.0
                if mtime_sec <= now + _FUTURE_MTIME_TOLERANCE_SEC:
                    age = max(0.0, now - mtime_sec)
                    if age <= self.window_sec:
                        self._drift_events[fpath] = (min(mtime_sec, now), "recent_mtime", fp.sha256)
            self._initialized_roots.add(root_str)
            self._root_files[root_str] = current
            return tracked_paths

        # Subsequent live scan: diff against stored baseline
        for fpath, fp in current.items():
            prev_fp = previous.get(fpath)
            if prev_fp is None:
                self._drift_events[fpath] = (now, "added", fp.sha256)
                continue

            if prev_fp.sha256 is not None and fp.sha256 is not None:
                # Both hashed: content checksum is authoritative (ignores pure `touch` with no byte change)
                if prev_fp.sha256 != fp.sha256:
                    self._drift_events[fpath] = (now, "modified", fp.sha256)
            else:
                # Oversized or unreadable fallback: compare (mtime_ns, size)
                if prev_fp.mtime_ns != fp.mtime_ns or prev_fp.size != fp.size:
                    self._drift_events[fpath] = (now, "modified", fp.sha256)

        for fpath in previous:
            if fpath not in current:
                self._drift_events[fpath] = (now, "deleted", None)

        self._root_files[root_str] = current
        return tracked_paths

    def prime(self, services: Sequence[str] | None = None) -> None:
        """Capture initial config baselines for the given services (or all configured roots)."""
        if self.window_sec <= 0.0:
            return
        now = self._now()
        roots: list[str] = []
        if services is not None:
            for svc in services:
                for p in self.paths_for_service(svc):
                    if p not in roots:
                        roots.append(p)
        else:
            for paths in self._service_paths.values():
                for p in paths:
                    if p not in roots:
                        roots.append(p)
        for root_str in roots:
            self._refresh_root(root_str, now)

    def check(self, service: str) -> ConfigDriftResult:
        """Check whether any watched config path for `service` changed within `window_sec`."""
        unit = normalize_unit_name(service)
        watched = self.paths_for_service(unit)
        if self.window_sec <= 0.0 or not watched:
            return ConfigDriftResult(
                drifted=False,
                service=unit,
                window_sec=self.window_sec,
                watched_paths=watched,
                changed_files=(),
            )

        now = self._now()
        relevant_files: set[str] = set()
        for root_str in watched:
            relevant_files.update(self._refresh_root(root_str, now))

        # Prune expired drift events and collect active ones belonging to this service's roots
        expired: list[str] = []
        active: list[ChangedConfigFile] = []
        for fpath, (changed_at, change_type, sha) in self._drift_events.items():
            age = max(0.0, now - changed_at)
            if age > self.window_sec:
                expired.append(fpath)
                continue
            if fpath in relevant_files or any(
                fpath == r or fpath.startswith(str(Path(r).expanduser()) + os.sep) for r in watched
            ):
                active.append(
                    ChangedConfigFile(
                        path=fpath,
                        change_type=change_type,
                        age_sec=round(age, 2),
                        sha256=sha,
                    )
                )

        for fpath in expired:
            self._drift_events.pop(fpath, None)

        active.sort(key=lambda item: (item.age_sec, item.path))
        return ConfigDriftResult(
            drifted=bool(active),
            service=unit,
            window_sec=self.window_sec,
            watched_paths=watched,
            changed_files=tuple(active),
        )
