"""Disk space & inode monitoring domain plugin with safe bounded cleanup actions."""
from __future__ import annotations

import logging
import subprocess
from collections.abc import Iterable
from typing import ClassVar

from ..config.constants import (
    DEFAULT_DISK_INODE_THRESHOLD,
    DEFAULT_DISK_MOUNTS,
    DEFAULT_DISK_SPACE_THRESHOLD,
    DEFAULT_MAX_FAILURES,
    DEFAULT_MAX_LOG_CHARS,
    KNOWN_DISK_ISSUES,
    REMEDIATION_TIERS_BY_DOMAIN,
)
from ..shared.disk_io import MAX_TOP_DU_LINES as MAX_TOP_DU_LINES
from ..shared.disk_io import extract_unreadable_du_paths
from ..shared.distro import detect_package_manager
from ..shared.log_collector import sanitize_untrusted_logs
from .base import DomainPlugin, HealthCandidate, HealthCheckResult, IncidentEvent, PluginVerification

log = logging.getLogger(__name__)

SAFE_CLEANUP_MOUNTS: frozenset[str] = frozenset({"/", "/var", "/var/log"})
TOP_INSPECTION_DIRS: tuple[str, ...] = ("/var/lib", "/var/log", "/tmp")
DEFAULT_DU_TIMEOUT = 10

_extract_unreadable_du_paths = extract_unreadable_du_paths  # Backward-compatible alias


def parse_df_percent(df_output: str) -> float | None:
    """Parse percentage (e.g. '91%') from POSIX `df -P` or `df -i` output."""
    lines = [line.strip() for line in df_output.splitlines() if line.strip()]
    if len(lines) < 2:
        return None
    for token in reversed(lines[-1].split()):
        if token.endswith("%"):
            raw = token[:-1]
            if raw.isascii() and raw.isdigit():
                return float(raw)
    return None


def _parse_du_mb_lines(du_output: str, limit: int = MAX_TOP_DU_LINES) -> list[str]:
    """Parse `du -x -m --max-depth=1` lines, ignore unreadable warnings, sort descending by MiB."""
    parsed: list[tuple[int, str]] = []
    for raw_line in du_output.splitlines():
        line = raw_line.strip()
        if not line or "permission denied" in line.lower():
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        size_token, path = parts
        if size_token.isascii() and size_token.isdigit():
            parsed.append((int(size_token), f"{size_token}M\t{path}"))
    parsed.sort(key=lambda item: item[0], reverse=True)
    return [entry for _, entry in parsed[:limit]]


class DiskPlugin(DomainPlugin):
    """Domain plugin for Linux disk space and inode monitoring.

    Only permits safe, bounded remediation actions (`journal_vacuum`, `pkg_cache_clean`)
    on `/`, `/var`, and `/var/log`, and escalates when usage is caused by databases or
    user data (never `rm -rf`).
    """

    name = "disk"
    known_issues = KNOWN_DISK_ISSUES
    remediation_tiers: ClassVar[tuple[str, ...]] = tuple(REMEDIATION_TIERS_BY_DOMAIN["disk"])
    allowed_action_names: ClassVar[tuple[str, ...]] = ("journal_vacuum", "pkg_cache_clean")

    def __init__(
        self,
        mounts: Iterable[str] | None = None,
        space_threshold: float = DEFAULT_DISK_SPACE_THRESHOLD,
        inode_threshold: float = DEFAULT_DISK_INODE_THRESHOLD,
        max_failures: int = DEFAULT_MAX_FAILURES,
        max_log_chars: int = DEFAULT_MAX_LOG_CHARS,
        simulate: bool = False,
        simulated_samples: list[dict] | None = None,
        pkg_manager: str | None = None,
        du_timeout: int = DEFAULT_DU_TIMEOUT,
    ):
        dedup_mounts: list[str] = []
        seen_mounts: set[str] = set()
        for m in mounts if mounts is not None else DEFAULT_DISK_MOUNTS:
            cleaned = m.strip() if m else ""
            if cleaned and cleaned not in seen_mounts:
                seen_mounts.add(cleaned)
                dedup_mounts.append(cleaned)
        self.mounts = dedup_mounts or ["/"]
        self.space_threshold = float(space_threshold)
        self.inode_threshold = float(inode_threshold)
        self.max_failures = max(1, int(max_failures))
        self.max_log_chars = max(200, int(max_log_chars))
        self.simulate = simulate
        self.pkg_manager = detect_package_manager(override=pkg_manager)
        self.du_timeout = max(1, int(du_timeout))
        self._failure_counts: dict[str, int] = {}
        self._sim_samples = (
            list(simulated_samples)
            if simulated_samples is not None
            else self._default_simulated_samples()
        )
        self._sim_index = 0

    @staticmethod
    def _default_simulated_samples() -> list[dict]:
        return [
            {"mount": "/", "space_pct": 54.0, "inode_pct": 18.0, "logs": "Disk healthy."},
            {
                "mount": "/",
                "space_pct": 91.0,
                "inode_pct": 24.0,
                "logs": (
                    "[journalctl --disk-usage]\n"
                    "Archived and active journals take up 4.8G in the file system.\n"
                    "[du /var/log]\n"
                    "4.8G /var/log/journal\n"
                    "120M /var/cache/apt/archives"
                ),
            },
            {
                "mount": "/",
                "space_pct": 93.0,
                "inode_pct": 28.0,
                "logs": (
                    "[journalctl --disk-usage]\n"
                    "Archived and active journals take up 120.0M in the file system.\n"
                    "[du /var/lib]\n"
                    "42G /var/lib/postgresql/16/main"
                ),
            },
        ]

    def _run_cmd(self, cmd: list[str], timeout: int = 5) -> tuple[int, str, str]:
        try:
            r = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=timeout)
            return r.returncode, (r.stdout or ""), (r.stderr or "")
        except Exception as e:
            log.debug("disk command %s unavailable: %s", cmd[0], e)
            return -1, "", ""

    def collect_mount_metrics(self, mount: str) -> dict:
        """Collect space and inode usage percentages; return explicit error instead of 0.0% on df failure."""
        rc_s, space_out, _ = self._run_cmd(["df", "-P", mount])
        rc_i, inode_out, _ = self._run_cmd(["df", "-i", mount])
        space_pct = parse_df_percent(space_out) if rc_s == 0 else None
        inode_pct = parse_df_percent(inode_out) if rc_i == 0 else None

        metrics: dict = {
            "mount": mount,
            "space_pct": space_pct,
            "inode_pct": inode_pct,
            "space_threshold": self.space_threshold,
            "inode_threshold": self.inode_threshold,
        }
        if space_pct is None and inode_pct is None:
            metrics["error"] = f"df_failed(space_rc={rc_s},inode_rc={rc_i})"
        elif space_pct is None:
            metrics["error"] = f"df_space_failed(rc={rc_s})"
        return metrics

    def collect_disk_context(self, mount: str) -> str:
        """Collect bounded read-only disk usage diagnostics (journal, pkg cache, top dirs, unreadable dirs)."""
        sections: list[str] = []
        rc_j, out_j, _ = self._run_cmd(["journalctl", "--disk-usage"])
        if rc_j == 0 and out_j.strip():
            sections.append("[journalctl --disk-usage]\n" + out_j.strip())

        _, out_d, err_d = self._run_cmd(
            ["du", "-sh", "/var/log/journal", self.pkg_manager.cache_dir],
            timeout=self.du_timeout,
        )
        if out_d.strip():
            clean_lines = [
                ln.strip()
                for ln in out_d.splitlines()
                if ln.strip() and "permission denied" not in ln.lower()
            ]
            if clean_lines:
                sections.append("[du cleanup-targets]\n" + "\n".join(clean_lines))

        inspect_dirs = (
            list(TOP_INSPECTION_DIRS)
            if mount in SAFE_CLEANUP_MOUNTS
            else [mount]
        )
        # Bounded depth-1 MiB scan; `du` may exit 1 on partial Permission denied while printing valid stdout + stderr
        _, out_top, err_top = self._run_cmd(
            ["du", "-x", "-m", "--max-depth=1", *inspect_dirs],
            timeout=self.du_timeout,
        )
        top_lines = _parse_du_mb_lines(out_top)
        unreadable_paths = extract_unreadable_du_paths(err_top, out_top, err_d, out_d)
        if unreadable_paths:
            unreadable_block = (
                "[unreadable-dirs (likely root/service data)]\n" + "\n".join(unreadable_paths)
            )
            # Place unreadable-dirs before [top-dirs] and bound its size so tail truncation
            # in sanitize_untrusted_logs() always preserves primary disk diagnostics.
            sections.append(unreadable_block[: max(80, self.max_log_chars // 2)])

        if top_lines:
            sections.append("[top-dirs]\n" + "\n".join(top_lines))

        if not sections:
            return f"High disk utilization detected on mount {mount}; no detailed breakdown available."
        return sanitize_untrusted_logs("\n".join(sections), max_chars=self.max_log_chars)

    def is_anomalous(self, metrics: dict) -> bool:
        space = metrics.get("space_pct")
        inodes = metrics.get("inode_pct")
        if space is not None and float(space) >= self.space_threshold:
            return True
        return inodes is not None and float(inodes) >= self.inode_threshold

    def check_health_detailed(self) -> HealthCheckResult:
        candidates: list[HealthCandidate] = []
        anomalous_targets: set[str] = set()
        failed_targets: set[str] = set()

        if self.simulate:
            sample = self._sim_samples[self._sim_index % len(self._sim_samples)]
            self._sim_index += 1
            items = [
                (
                    sample["mount"],
                    {
                        "mount": sample["mount"],
                        "space_pct": float(sample["space_pct"]),
                        "inode_pct": float(sample["inode_pct"]),
                        "space_threshold": self.space_threshold,
                        "inode_threshold": self.inode_threshold,
                    },
                    sample.get("logs", ""),
                )
            ]
        else:
            items = [(m, self.collect_mount_metrics(m), None) for m in self.mounts]

        for mount, metrics, sim_logs in items:
            if self.is_anomalous(metrics):
                anomalous_targets.add(mount)
                count = self._failure_counts.get(mount, 0) + 1
                self._failure_counts[mount] = count
                log.warning(
                    "Consecutive disk anomaly %d/%d on %s (space=%s%%, inodes=%s%%)",
                    count,
                    self.max_failures,
                    mount,
                    metrics.get("space_pct"),
                    metrics.get("inode_pct"),
                )
                if count >= self.max_failures:
                    allowed = mount in SAFE_CLEANUP_MOUNTS
                    candidates.append(
                        HealthCandidate(
                            domain=self.name,
                            target=mount,
                            metrics=metrics,
                            auto_remediate_allowed=allowed,
                            policy_note=(
                                ""
                                if allowed
                                else f"Mount '{mount}' is outside safe cleanup policy ({sorted(SAFE_CLEANUP_MOUNTS)}); diagnose and escalate."
                            ),
                            precollected_logs=sim_logs,
                        )
                    )
            elif metrics.get("error"):
                log.warning("Disk collector error on %s: %s", mount, metrics["error"])
                failed_targets.add(mount)
                continue
            else:
                if self._failure_counts.pop(mount, 0) > 0:
                    log.info("Disk mount %s returned below threshold", mount)

        polled_targets = {m for m, _metrics, _logs in items}
        poll_ok = not (polled_targets and polled_targets <= failed_targets)
        return HealthCheckResult(
            triggered_candidates=candidates,
            anomalous_targets=anomalous_targets,
            poll_ok=poll_ok,
            failed_targets=failed_targets,
        )

    def check_health(self) -> list[HealthCandidate]:
        return self.check_health_detailed().triggered_candidates

    def collect_context(self, candidate: HealthCandidate) -> IncidentEvent:
        logs = (
            candidate.precollected_logs
            if candidate.precollected_logs is not None
            else self.collect_disk_context(candidate.target)
        )
        return IncidentEvent(
            domain=self.name,
            target=candidate.target,
            metrics=dict(candidate.metrics),
            recent_logs=sanitize_untrusted_logs(logs, max_chars=self.max_log_chars),
            auto_remediate_allowed=candidate.auto_remediate_allowed,
            policy_note=candidate.policy_note,
        )

    def poll(self) -> list[IncidentEvent]:
        return [self.collect_context(c) for c in self.check_health()]

    def verify(self, target: str) -> PluginVerification:
        if self.simulate:
            return PluginVerification(
                recovered=True,
                details={
                    "mount": target,
                    "space_pct": 62.0,
                    "inode_pct": 21.0,
                    "simulated": True,
                },
            )
        metrics = self.collect_mount_metrics(target)
        if metrics.get("error") or metrics.get("space_pct") is None:
            return PluginVerification(recovered=False, details=metrics)
        recovered = not self.is_anomalous(metrics)
        return PluginVerification(recovered=recovered, details=metrics)

    def reset_target(self, target: str) -> None:
        self._failure_counts.pop(target, None)
