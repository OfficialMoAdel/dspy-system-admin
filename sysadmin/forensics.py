"""Bounded, ENOSPC-safe pre-action forensic snapshots (`artifacts/forensics/<incident_id>.json`)."""
from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

DEFAULT_FORENSICS_DIR = "artifacts/forensics"
DEFAULT_MAX_SNAPSHOTS = 50
DEFAULT_SECTION_MAX_CHARS = 4000
_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def _safe_filename(incident_id: str) -> str:
    cleaned = _SAFE_ID_RE.sub("_", str(incident_id or "unknown")).strip("._")
    return f"{cleaned or 'unknown'}.json"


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
    ):
        self.output_dir = Path(output_dir).expanduser()
        self.max_snapshots = max(1, int(max_snapshots))
        self.timeout = max(1, int(timeout))
        self.max_section_chars = max(200, int(max_section_chars))
        self.simulate = bool(simulate)

    def _run_probe(self, cmd: list[str]) -> str:
        try:
            proc = subprocess.run(
                cmd,
                check=False,
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
            out = (proc.stdout or "").strip()
            if not out and proc.stderr:
                out = proc.stderr.strip()
            return out[: self.max_section_chars]
        except Exception as e:
            return f"<probe unavailable: {e}>"[: self.max_section_chars]

    def _collect_probes(self, domain: str, target: str) -> dict[str, str]:
        if self.simulate:
            return {
                "simulated": f"Simulated forensic snapshot for {domain}:{target}",
            }

        probes: dict[str, str] = {}
        if domain == "systemd":
            probes["systemctl_status"] = self._run_probe(
                ["systemctl", "status", target, "--no-pager", "-n", "20"]
            )
            probes["journal_tail"] = self._run_probe(
                ["journalctl", "-u", target, "-n", "30", "--no-pager", "-o", "short"]
            )
            probes["memory_summary"] = self._run_probe(["free", "-m"])
            probes["listening_sockets"] = self._run_probe(["ss", "-tuln"])
        elif domain == "disk":
            probes["df_space"] = self._run_probe(["df", "-hP"])
            probes["df_inodes"] = self._run_probe(["df", "-i"])
            probes["top_dirs"] = self._run_probe(
                ["du", "-x", "-m", "--max-depth=1", "/var/log", "/var/lib", "/tmp"]
            )
        elif domain == "wifi":
            probes["ip_link"] = self._run_probe(["ip", "-s", "link", "show", target])
            probes["iw_link"] = self._run_probe(["iw", "dev", target, "link"])
            probes["ip_route"] = self._run_probe(["ip", "route"])
        else:
            probes["uptime"] = self._run_probe(["uptime"])
        return probes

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
        encoded = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        out_path = self.output_dir / _safe_filename(incident_id)
        tmp_path = self.output_dir / f".{out_path.name}.{os.getpid()}.tmp"

        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            if os.name != "nt":
                fd = os.open(
                    str(tmp_path),
                    os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
                    0o600,
                )
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as f:
                        f.write(encoded)
                        f.flush()
                finally:
                    with contextlib.suppress(OSError):
                        os.chmod(tmp_path, 0o600)
            else:
                with tmp_path.open("w", encoding="utf-8") as f:
                    f.write(encoded)
                    f.flush()

            os.replace(tmp_path, out_path)
            if os.name != "nt":
                with contextlib.suppress(OSError):
                    os.chmod(out_path, 0o600)

            self._enforce_retention()
            return out_path
        except OSError as e:
            log.warning(
                "Forensic snapshot write failed for incident %s (%s); continuing remediation",
                incident_id,
                e,
            )
            with contextlib.suppress(OSError):
                if tmp_path.exists():
                    tmp_path.unlink()
            return None
