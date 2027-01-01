"""Bounded, ENOSPC-safe pre-action forensic snapshots (`artifacts/forensics/<incident_id>.json`)."""
from __future__ import annotations

import contextlib
import json
import logging
import subprocess
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..shared.atomic_io import safe_filename, sanitize_utf8, write_text_atomic
from ..shared.disk_io import extract_unreadable_du_paths

log = logging.getLogger(__name__)

DEFAULT_FORENSICS_DIR = "artifacts/forensics"
DEFAULT_MAX_SNAPSHOTS = 50
DEFAULT_SECTION_MAX_CHARS = 4000

ProbeSpecProvider = Callable[[str], list[tuple[str, list[str]]]]


def _systemd_probes(target: str) -> list[tuple[str, list[str]]]:
    return [
        ("systemctl_status", ["systemctl", "status", target, "--no-pager", "-n", "20"]),
        ("journal_tail", ["journalctl", "-u", target, "-n", "30", "--no-pager", "-o", "short"]),
        ("memory_summary", ["free", "-m"]),
        ("listening_sockets", ["ss", "-tuln"]),
    ]


def _disk_probes(_target: str) -> list[tuple[str, list[str]]]:
    return [
        ("df_space", ["df", "-hP"]),
        ("df_inodes", ["df", "-i"]),
        ("top_dirs", ["du", "-x", "-m", "--max-depth=1", "/var/log", "/var/lib", "/tmp"]),
    ]


def _wifi_probes(target: str) -> list[tuple[str, list[str]]]:
    return [
        ("ip_link", ["ip", "-s", "link", "show", target]),
        ("iw_link", ["iw", "dev", target, "link"]),
        ("ip_route", ["ip", "route"]),
    ]


def _default_fallback_probes(_target: str) -> list[tuple[str, list[str]]]:
    return [("uptime", ["uptime"])]


DEFAULT_PROBE_SPECS_BY_DOMAIN: dict[str, ProbeSpecProvider] = {
    "systemd": _systemd_probes,
    "disk": _disk_probes,
    "wifi": _wifi_probes,
}


class ForensicCollector:
    """Captures fast, bounded read-only system state immediately before live remediation.

    Never raises or blocks remediation on subprocess errors or ENOSPC.
    Enforces a strict retention cap (`max_snapshots`) and `0600` permissions on POSIX.
    """

    def __init__(
        self,
        output_dir: str | Path = DEFAULT_FORENSICS_DIR,
        *,
        max_snapshots: int = DEFAULT_MAX_SNAPSHOTS,
        timeout: int = 3,
        max_section_chars: int = DEFAULT_SECTION_MAX_CHARS,
        simulate: bool = False,
        probe_providers: Mapping[str, ProbeSpecProvider] | None = None,
    ):
        self.output_dir = Path(output_dir).expanduser()
        self.max_snapshots = max(1, int(max_snapshots))
        self.timeout = max(1, int(timeout))
        self.max_section_chars = max(200, int(max_section_chars))
        self.simulate = bool(simulate)
        self._probe_providers: dict[str, ProbeSpecProvider] = dict(DEFAULT_PROBE_SPECS_BY_DOMAIN)
        if probe_providers:
            self._probe_providers.update(probe_providers)

    def _run_probe(self, cmd: list[str]) -> str:
        try:
            proc = subprocess.run(
                cmd,
                check=False,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=self.timeout,
            )
            out = (proc.stdout or "").strip()
            err = (proc.stderr or "").strip()
            if not out and err:
                if cmd and cmd[0] == "du":
                    du_summary = self._summarize_probe_stderr(cmd, err, max_chars=self.max_section_chars)
                    if du_summary:
                        return du_summary[: self.max_section_chars]
                return err[: self.max_section_chars]
            if out and err:
                err_budget = min(300, max(64, self.max_section_chars // 2))
                err_summary = self._summarize_probe_stderr(cmd, err, max_chars=err_budget)
                if err_summary:
                    header = f"\n{err_summary}"[: max(1, self.max_section_chars // 2)]
                    if len(out) + len(header) <= self.max_section_chars:
                        return out + header
                    out_budget = max(0, self.max_section_chars - len(header))
                    if out_budget > 0:
                        return (out[:out_budget] + header)[: self.max_section_chars]
                    return header.lstrip("\n")[: self.max_section_chars]
            return out[: self.max_section_chars]
        except Exception as e:
            return f"<probe unavailable: {e}>"[: self.max_section_chars]

    @staticmethod
    def _summarize_probe_stderr(cmd: list[str], err: str, *, max_chars: int = 300) -> str:
        budget = max(32, int(max_chars))
        if cmd and cmd[0] == "du":
            unreadable = extract_unreadable_du_paths(err)
            if unreadable:
                summary = "[unreadable-dirs (likely root/service data)]\n" + "\n".join(unreadable)
                return summary[:budget]
        err_lines = [ln.strip() for ln in err.splitlines() if ln.strip()][:5]
        if not err_lines:
            return ""
        summary = "[stderr]\n" + "\n".join(err_lines)
        return summary[:budget]

    def _collect_probes(self, domain: str, target: str) -> dict[str, str]:
        if self.simulate:
            return {
                "simulated": f"Simulated forensic snapshot for {domain}:{target}",
            }

        provider = self._probe_providers.get(domain, _default_fallback_probes)
        try:
            return {name: self._run_probe(cmd) for name, cmd in provider(target)}
        except Exception as e:
            return {"probe_error": f"<probe provider failed: {e}>"[: self.max_section_chars]}

    def _enforce_retention(self) -> None:
        try:
            files = sorted(
                (p for p in self.output_dir.glob("*.json") if p.is_file()),
                key=lambda p: (p.stat().st_mtime_ns, p.name),
            )
            excess = len(files) - self.max_snapshots
            for old in files[: max(0, excess)]:
                with contextlib.suppress(OSError):
                    old.unlink()
        except OSError as e:
            log.debug("Forensic snapshot retention cleanup skipped: %s", e)

    def capture(
        self,
        *,
        incident_id: str,
        domain: str,
        target: str,
        action: str,
        metrics: dict[str, Any] | None = None,
        recent_logs: str = "",
        diagnosis: dict[str, Any] | None = None,
    ) -> Path | None:
        """Capture and save a bounded forensic snapshot; returns Path or None on failure."""
        try:
            payload = {
                "ts": datetime.now(timezone.utc).isoformat(),
                "incident_id": incident_id,
                "domain": domain,
                "target": target,
                "planned_action": action,
                "diagnosis": diagnosis or {},
                "metrics": metrics or {},
                "recent_logs": (recent_logs or "")[: self.max_section_chars],
                "probes": self._collect_probes(domain, target),
            }
            encoded = json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n"
            encoded = sanitize_utf8(encoded)
            out_path = self.output_dir / safe_filename(incident_id)
            write_text_atomic(
                out_path,
                encoded,
                mode=0o600,
                fsync=False,
                restrictive_create=True,
            )
            self._enforce_retention()
            return out_path
        except Exception as e:
            log.warning(
                "Forensic snapshot write failed for incident %s (%s); continuing remediation",
                incident_id,
                e,
            )
            return None
