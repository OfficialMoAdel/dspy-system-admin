"""Deterministic Config-Drift Gate (P3-1) tracking config mtimes & SHA-256 checksums."""
from __future__ import annotations

import errno
import hashlib
import logging
import os
import stat
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..shared.units import normalize_unit_name

if TYPE_CHECKING:
    from ..config.settings import AppConfig

log = logging.getLogger(__name__)

DEFAULT_CONFIG_DRIFT_WINDOW = 900.0  # 15 minutes
DEFAULT_CONFIG_DRIFT_REFRESH_INTERVAL = 60.0  # periodic stat-first baseline refresh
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
    ino: int = 0
    link_target: str | None = None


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


def _probe_file_readable(
    path: Path,
    *,
    on_permission_error: Callable[[Path, PermissionError], None] | None = None,
) -> None:
    """Verify read access to ``path`` with a 1-byte read (avoids full SHA-256 I/O during doctor probes)."""
    try:
        with path.open("rb") as f:
            f.read(1)
    except PermissionError as exc:
        if on_permission_error is not None:
            on_permission_error(path, exc)
    except OSError:
        return


def _hash_file_sha256(
    path: Path,
    max_bytes: int,
    *,
    known_size: int | None = None,
    on_permission_error: Callable[[Path, PermissionError], None] | None = None,
) -> str | None:
    try:
        size = known_size if known_size is not None else path.stat().st_size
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
    except PermissionError as exc:
        if on_permission_error is not None:
            on_permission_error(path, exc)
        return None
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
        for svc, custom_paths in custom.items():
            # Explicit per-service overrides replace defaults for that service; wildcard appends
            if svc == "*":
                bucket = merged.setdefault("*", [])
                for p in custom_paths:
                    if p not in bucket:
                        bucket.append(p)
            else:
                merged[svc] = list(custom_paths)

        self._service_paths: dict[str, tuple[str, ...]] = {
            svc: tuple(paths) for svc, paths in merged.items()
        }
        self._custom_services: tuple[str, ...] = tuple(sorted(custom.keys()))

        # State per watched root path
        self._initialized_roots: set[str] = set()
        self._root_files: dict[str, dict[str, _FileFingerprint]] = {}
        self._root_last_scan_ts: dict[str, float] = {}
        self._last_periodic_refresh_ts: float = 0.0
        # Active drift events per file_path -> (changed_at_epoch, change_type, sha256)
        self._drift_events: dict[str, tuple[float, str, str | None]] = {}
        # Permission-denied watched paths discovered during scans
        self._unreadable_paths: set[str] = set()
        self._warned_unreadable: set[str] = set()

    @property
    def custom_services(self) -> tuple[str, ...]:
        """Return configured custom service keys (including ``"*"`` if present)."""
        return self._custom_services

    @property
    def unreadable_paths(self) -> tuple[str, ...]:
        """Return sorted watched paths that failed with ``PermissionError`` during scanning."""
        return tuple(sorted(self._unreadable_paths))

    def _record_unreadable(self, path: Path | str, exc: PermissionError) -> None:
        key = str(path)
        self._unreadable_paths.add(key)
        log.debug("ConfigDriftGate permission denied on %s: %s", key, exc)

    def _emit_unreadable_warning(self) -> None:
        new_paths = sorted(self._unreadable_paths - self._warned_unreadable)
        if not new_paths:
            return
        self._warned_unreadable.update(new_paths)
        preview = ", ".join(new_paths[:5])
        extra = f" (+{len(new_paths) - 5} more)" if len(new_paths) > 5 else ""
        log.warning(
            "ConfigDriftGate cannot read %d watched config path(s) (PermissionError): %s%s",
            len(new_paths),
            preview,
            extra,
        )

    def _now(self) -> float:
        return float(self._clock())

    def paths_for_service(self, service: str) -> tuple[str, ...]:
        """Resolve watched config paths for `service`, handling instanced units (`foo@bar.service`)."""
        if service.strip() == "*":
            return self._service_paths.get("*", ())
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

    def _scan_root(
        self,
        root_str: str,
        *,
        previous: Mapping[str, _FileFingerprint] | None = None,
        stat_first: bool = False,
        unreadable_out: set[str] | None = None,
        read_probe_only: bool = False,
    ) -> dict[str, _FileFingerprint]:
        root = Path(root_str).expanduser()
        files: dict[str, _FileFingerprint] = {}

        def _mark_unreadable(path: Path | str, exc: PermissionError) -> None:
            self._record_unreadable(path, exc)
            if unreadable_out is not None:
                unreadable_out.add(str(path))

        try:
            root_lst = os.lstat(root)
        except FileNotFoundError:
            return files
        except PermissionError as exc:
            _mark_unreadable(root, exc)
            return files
        except OSError as exc:
            log.debug("ConfigDriftGate skipping root %s: %s", root, exc)
            return files

        def _record_entry(fp: Path, lst: os.stat_result | None = None) -> None:
            fpath_str = str(fp)
            prev_fp = previous.get(fpath_str) if previous is not None else None
            if lst is None:
                try:
                    lst = os.lstat(fp)
                except FileNotFoundError:
                    return
                except PermissionError as exc:
                    _mark_unreadable(fp, exc)
                    return
                except OSError as exc:
                    log.debug("ConfigDriftGate skipping unreadable %s: %s", fp, exc)
                    return

            if stat.S_ISLNK(lst.st_mode):
                try:
                    link_target = os.readlink(fp)
                except PermissionError as exc:
                    _mark_unreadable(fp, exc)
                    return
                except OSError as exc:
                    log.debug("ConfigDriftGate skipping unreadable symlink %s: %s", fp, exc)
                    return

                try:
                    target_st = fp.stat()
                except FileNotFoundError:
                    # Dangling symlink: track link metadata without raising
                    files[fpath_str] = _FileFingerprint(
                        mtime_ns=lst.st_mtime_ns,
                        size=lst.st_size,
                        sha256=None,
                        ino=lst.st_ino,
                        link_target=link_target,
                    )
                    return
                except PermissionError as exc:
                    _mark_unreadable(fp, exc)
                    if prev_fp is not None and prev_fp.link_target == link_target:
                        # Preserve prior target-based fingerprint so a transient PermissionError
                        # does not switch fingerprint basis and fabricate a `modified` drift event.
                        files[fpath_str] = prev_fp
                    else:
                        files[fpath_str] = _FileFingerprint(
                            mtime_ns=lst.st_mtime_ns,
                            size=lst.st_size,
                            sha256=None,
                            ino=lst.st_ino,
                            link_target=link_target,
                        )
                    return
                except OSError as exc:
                    if exc.errno == errno.ELOOP:
                        files[fpath_str] = _FileFingerprint(
                            mtime_ns=lst.st_mtime_ns,
                            size=lst.st_size,
                            sha256=None,
                            ino=lst.st_ino,
                            link_target=link_target,
                        )
                        return
                    log.debug("ConfigDriftGate skipping symlink target %s: %s", fp, exc)
                    return

                if not stat.S_ISREG(target_st.st_mode):
                    # Never open FIFOs, sockets, devices, or recurse symlinked directories
                    files[fpath_str] = _FileFingerprint(
                        mtime_ns=lst.st_mtime_ns,
                        size=0,
                        sha256=None,
                        ino=lst.st_ino,
                        link_target=link_target,
                    )
                    return

                eff_mtime_ns = max(lst.st_mtime_ns, target_st.st_mtime_ns)
                eff_size = target_st.st_size
                eff_ino = target_st.st_ino
                if read_probe_only:
                    _probe_file_readable(fp, on_permission_error=_mark_unreadable)
                    sha = None
                elif (
                    stat_first
                    and prev_fp is not None
                    and prev_fp.mtime_ns == eff_mtime_ns
                    and prev_fp.size == eff_size
                    and prev_fp.ino == eff_ino
                    and prev_fp.link_target == link_target
                ):
                    sha = prev_fp.sha256
                else:
                    sha = _hash_file_sha256(
                        fp,
                        self.max_file_bytes,
                        known_size=eff_size,
                        on_permission_error=_mark_unreadable,
                    )
                files[fpath_str] = _FileFingerprint(
                    mtime_ns=eff_mtime_ns,
                    size=eff_size,
                    sha256=sha,
                    ino=eff_ino,
                    link_target=link_target,
                )
                return

            if not stat.S_ISREG(lst.st_mode):
                return

            eff_mtime_ns = lst.st_mtime_ns
            eff_size = lst.st_size
            eff_ino = lst.st_ino
            if read_probe_only:
                _probe_file_readable(fp, on_permission_error=_mark_unreadable)
                sha = None
            elif (
                stat_first
                and prev_fp is not None
                and prev_fp.mtime_ns == eff_mtime_ns
                and prev_fp.size == eff_size
                and prev_fp.ino == eff_ino
                and prev_fp.link_target is None
            ):
                sha = prev_fp.sha256
            else:
                sha = _hash_file_sha256(
                    fp,
                    self.max_file_bytes,
                    known_size=eff_size,
                    on_permission_error=_mark_unreadable,
                )
            files[fpath_str] = _FileFingerprint(
                mtime_ns=eff_mtime_ns,
                size=eff_size,
                sha256=sha,
                ino=eff_ino,
                link_target=None,
            )

        walk_dir = stat.S_ISDIR(root_lst.st_mode)
        if stat.S_ISLNK(root_lst.st_mode):
            # Record the root symlink itself (catches link repointing) and, when it points
            # to a directory, walk its children below without recursing nested dir symlinks.
            _record_entry(root, root_lst)
            try:
                walk_dir = stat.S_ISDIR(root.stat().st_mode)
            except PermissionError as exc:
                _mark_unreadable(root, exc)
                walk_dir = False
            except OSError:
                walk_dir = False
            if not walk_dir:
                return files
        elif stat.S_ISREG(root_lst.st_mode):
            _record_entry(root, root_lst)
            return files

        if walk_dir:
            count = 0

            def _on_walk_error(exc: OSError) -> None:
                if isinstance(exc, PermissionError):
                    _mark_unreadable(exc.filename or root, exc)
                else:
                    log.debug("ConfigDriftGate walk error under %s: %s", root, exc)

            try:
                for dirpath, dirnames, filenames in os.walk(
                    root, followlinks=False, onerror=_on_walk_error
                ):
                    dir_path_obj = Path(dirpath)
                    kept_dirs: list[str] = []
                    for d in sorted(dirnames):
                        if d in _SKIP_DIR_NAMES:
                            continue
                        sub_p = dir_path_obj / d
                        # Never descend into symlinked directories; record link entry only if within file cap
                        if sub_p.is_symlink():
                            if count < self.max_files_per_path:
                                _record_entry(sub_p)
                                count += 1
                            continue
                        kept_dirs.append(d)
                    dirnames[:] = kept_dirs
                    for fname in sorted(filenames):
                        if count >= self.max_files_per_path:
                            log.debug(
                                "ConfigDriftGate reached max_files_per_path=%d under %s",
                                self.max_files_per_path,
                                root,
                            )
                            return files
                        fp = dir_path_obj / fname
                        _record_entry(fp)
                        count += 1
            except PermissionError as exc:
                _mark_unreadable(exc.filename or root, exc)
            except OSError as exc:
                log.debug("ConfigDriftGate walk interrupted for %s: %s", root, exc)

        return files

    @staticmethod
    def _resolve_change_ts(
        mtime_ns: int,
        *,
        last_scan_ts: float,
        now: float,
        prev_mtime_ns: int | None = None,
    ) -> float:
        mtime_sec = mtime_ns / 1_000_000_000.0
        if prev_mtime_ns is not None and mtime_ns <= prev_mtime_ns:
            return now
        if last_scan_ts <= mtime_sec <= now:
            return mtime_sec
        return now

    def _refresh_root(
        self,
        root_str: str,
        now: float,
        *,
        stat_first: bool = False,
        read_probe_only: bool = False,
    ) -> set[str]:
        """Scan `root_str`, update baseline & drift events, and return all tracked file paths for this root."""
        initialized = root_str in self._initialized_roots
        previous = self._root_files.get(root_str, {})
        unreadable_in_scan: set[str] = set()
        current = self._scan_root(
            root_str,
            previous=previous if initialized else None,
            stat_first=stat_first,
            unreadable_out=unreadable_in_scan,
            read_probe_only=read_probe_only,
        )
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
            self._root_last_scan_ts[root_str] = now
            return tracked_paths

        last_scan_ts = self._root_last_scan_ts.get(root_str, now)

        # Subsequent live scan: diff against stored baseline
        for fpath, fp in current.items():
            prev_fp = previous.get(fpath)
            if prev_fp is None:
                changed_at = self._resolve_change_ts(fp.mtime_ns, last_scan_ts=last_scan_ts, now=now)
                self._drift_events[fpath] = (changed_at, "added", fp.sha256)
                continue

            if prev_fp.link_target != fp.link_target:
                changed_at = self._resolve_change_ts(
                    fp.mtime_ns, last_scan_ts=last_scan_ts, now=now, prev_mtime_ns=prev_fp.mtime_ns
                )
                self._drift_events[fpath] = (changed_at, "modified", fp.sha256)
                continue

            if prev_fp.sha256 is not None and fp.sha256 is not None:
                # Both hashed: content checksum is authoritative (ignores pure `touch` with no byte change)
                if prev_fp.sha256 != fp.sha256:
                    changed_at = self._resolve_change_ts(
                        fp.mtime_ns, last_scan_ts=last_scan_ts, now=now, prev_mtime_ns=prev_fp.mtime_ns
                    )
                    self._drift_events[fpath] = (changed_at, "modified", fp.sha256)
            else:
                # Oversized, unreadable, or dangling symlink fallback: compare (mtime_ns, size)
                if prev_fp.mtime_ns != fp.mtime_ns or prev_fp.size != fp.size:
                    changed_at = self._resolve_change_ts(
                        fp.mtime_ns, last_scan_ts=last_scan_ts, now=now, prev_mtime_ns=prev_fp.mtime_ns
                    )
                    self._drift_events[fpath] = (changed_at, "modified", fp.sha256)

        def _is_under_unreadable(fpath: str) -> bool:
            if not unreadable_in_scan:
                return False
            for unreadable_path in unreadable_in_scan:
                if fpath == unreadable_path or fpath.startswith(unreadable_path.rstrip(os.sep) + os.sep):
                    return True
            return False

        for fpath, prev_fp in previous.items():
            if fpath not in current:
                if _is_under_unreadable(fpath):
                    # Preserve baseline for unreadable files/subtrees rather than fabricating `deleted` drift
                    current[fpath] = prev_fp
                else:
                    self._drift_events[fpath] = (now, "deleted", None)

        self._root_files[root_str] = current
        self._root_last_scan_ts[root_str] = now
        return tracked_paths

    def prime(self, services: Sequence[str] | None = None, *, read_probe_only: bool = False) -> None:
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
            self._refresh_root(root_str, now, stat_first=False, read_probe_only=read_probe_only)
        self._last_periodic_refresh_ts = now
        self._emit_unreadable_warning()

    def refresh_if_due(
        self,
        now: float | None = None,
        *,
        interval: float = DEFAULT_CONFIG_DRIFT_REFRESH_INTERVAL,
    ) -> bool:
        """Run a lightweight stat-first baseline refresh across primed roots when ``interval`` has elapsed."""
        if self.window_sec <= 0.0 or not self._initialized_roots:
            return False
        cur_now = self._now() if now is None else float(now)
        if interval > 0.0 and self._last_periodic_refresh_ts > 0.0 and (
            cur_now - self._last_periodic_refresh_ts
        ) < interval:
            return False
        for root_str in sorted(self._initialized_roots):
            self._refresh_root(root_str, cur_now, stat_first=True)
        expired = [
            fpath
            for fpath, (changed_at, _ctype, _sha) in self._drift_events.items()
            if max(0.0, cur_now - changed_at) > self.window_sec
        ]
        for fpath in expired:
            self._drift_events.pop(fpath, None)
        self._last_periodic_refresh_ts = cur_now
        self._emit_unreadable_warning()
        return True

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


def check_config_drift_readability(cfg: AppConfig) -> list[str]:
    """Scan configured ``ConfigDriftGate`` paths for ``cfg`` and return sorted unreadable paths."""
    if "systemd" not in cfg.domains or cfg.config_drift_window <= 0:
        return []
    gate = ConfigDriftGate(
        service_paths=cfg.config_drift_paths or None,
        window_sec=cfg.config_drift_window,
        include_defaults=True,
    )
    services = sorted(set(cfg.allowed_services) | set(gate.custom_services))
    gate.prime(services or None, read_probe_only=True)
    return list(gate.unreadable_paths)
