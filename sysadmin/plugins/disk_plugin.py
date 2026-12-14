"""Disk space & inode monitoring domain plugin with safe bounded cleanup actions."""
from __future__ import annotations

import logging
import subprocess
from collections.abc import Iterable
from typing import ClassVar

from ..constants import (
    DEFAULT_DISK_INODE_THRESHOLD,
    DEFAULT_DISK_MOUNTS,
    DEFAULT_DISK_SPACE_THRESHOLD,
    DEFAULT_MAX_FAILURES,
    DEFAULT_MAX_LOG_CHARS,
    KNOWN_DISK_ISSUES,
    REMEDIATION_TIERS_BY_DOMAIN,
)
from ..distro import detect_package_manager
from .base import DomainPlugin, IncidentEvent, PluginVerification

log = logging.getLogger(__name__)


def parse_df_percent(df_output: str) -> float | None:
    """Parse percentage (e.g. '91%') from POSIX `df -P` or `df -i` output."""
    lines = [line.strip() for line in df_output.splitlines() if line.strip()]
    if len(lines) < 2:
        return None
    for token in reversed(lines[-1].split()):
        if token.endswith("%"):
            raw = token[:-1]
            if raw.isdigit():
                return float(raw)
    return None


class DiskPlugin(DomainPlugin):
    """Domain plugin for Linux disk space and inode monitoring.

    Only permits safe, bounded remediation actions (`journal_vacuum`, `pkg_cache_clean`)
    and escalates when usage is caused by databases or user data (never `rm -rf`).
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
    ):
        self.mounts = [
            m.strip()
            for m in (mounts if mounts is not None else DEFAULT_DISK_MOUNTS)
            if m and m.strip()
        ] or ["/"]
        self.space_threshold = float(space_threshold)
        self.inode_threshold = float(inode_threshold)
        self.max_failures = max(1, int(max_failures))
        self.max_log_chars = max(200, int(max_log_chars))
        self.simulate = simulate
        self.pkg_manager = detect_package_manager(override=pkg_manager)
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

    def _run_cmd(self, cmd: list[str], timeout: int = 5) -> tuple[int, str]:
        try:
            r = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=timeout)
            return r.returncode, (r.stdout or "")
        except Exception as e:
            log.debug("disk command %s unavailable: %s", cmd[0], e)
            return -1, ""

    def collect_mount_metrics(self, mount: str) -> dict:
        _, space_out = self._run_cmd(["df", "-P", mount])
        _, inode_out = self._run_cmd(["df", "-i", mount])
        space_pct = parse_df_percent(space_out)
        inode_pct = parse_df_percent(inode_out)
        return {
            "mount": mount,
            "space_pct": space_pct if space_pct is not None else 0.0,
            "inode_pct": inode_pct if inode_pct is not None else 0.0,
            "space_threshold": self.space_threshold,
            "inode_threshold": self.inode_threshold,
        }

    def collect_disk_context(self, mount: str) -> str:
        """Collect bounded read-only disk usage diagnostics (journal size + /var/log summary)."""
        sections: list[str] = []
        rc_j, out_j = self._run_cmd(["journalctl", "--disk-usage"])
        if rc_j == 0 and out_j.strip():
            sections.append("[journalctl --disk-usage]\n" + out_j.strip())

        _, out_d = self._run_cmd(["du", "-sh", "/var/log/journal", self.pkg_manager.cache_dir])
        if out_d.strip():
            sections.append("[du]\n" + out_d.strip())

        if not sections:
            return f"High disk utilization detected on mount {mount}; no detailed breakdown available."
        return "\n".join(sections)[-self.max_log_chars :]

    def is_anomalous(self, metrics: dict) -> bool:
        return (
            float(metrics.get("space_pct", 0.0)) >= self.space_threshold
            or float(metrics.get("inode_pct", 0.0)) >= self.inode_threshold
        )

    def poll(self) -> list[IncidentEvent]:
        events: list[IncidentEvent] = []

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
            items = [(m, self.collect_mount_metrics(m), "") for m in self.mounts]

        for mount, metrics, sim_logs in items:
            if self.is_anomalous(metrics):
                count = self._failure_counts.get(mount, 0) + 1
                self._failure_counts[mount] = count
                log.warning(
                    "Consecutive disk anomaly %d/%d on %s (space=%.1f%%, inodes=%.1f%%)",
                    count,
                    self.max_failures,
                    mount,
                    metrics["space_pct"],
                    metrics["inode_pct"],
                )
                if count >= self.max_failures:
                    logs = sim_logs if self.simulate else self.collect_disk_context(mount)
                    events.append(
                        IncidentEvent(
                            domain=self.name,
                            target=mount,
                            metrics=metrics,
                            recent_logs=logs[: self.max_log_chars],
                            auto_remediate_allowed=(mount == "/"),
                            policy_note=(
                                ""
                                if mount == "/"
                                else f"Mount '{mount}' is outside safe root cleanup policy; diagnose and escalate."
                            ),
                        )
                    )
            else:
                if self._failure_counts.pop(mount, 0) > 0:
                    log.info("Disk mount %s returned below threshold", mount)

        return events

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
        recovered = not self.is_anomalous(metrics)
        return PluginVerification(recovered=recovered, details=metrics)

    def reset_target(self, target: str) -> None:
        self._failure_counts.pop(target, None)
