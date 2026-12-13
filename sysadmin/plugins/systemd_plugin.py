"""Hybrid systemd domain plugin: monitors ALL failed units, auto-remediates ONLY whitelisted services."""
from __future__ import annotations

import logging
import subprocess
from collections.abc import Iterable
from typing import ClassVar

from ..constants import (
    DEFAULT_ALLOWED_SERVICES,
    DEFAULT_IGNORED_SERVICES,
    DEFAULT_LOG_LINES,
    DEFAULT_MAX_FAILURES,
    DEFAULT_MAX_LOG_CHARS,
    KNOWN_SYSTEMD_ISSUES,
    REMEDIATION_TIERS_BY_DOMAIN,
)
from .base import DomainPlugin, IncidentEvent, PluginVerification

log = logging.getLogger(__name__)


def normalize_unit_name(name: str) -> str:
    """Normalize a systemd unit name to include the .service suffix if omitted."""
    clean = name.strip()
    if clean and "." not in clean:
        return f"{clean}.service"
    return clean


class SystemdPlugin(DomainPlugin):
    """Hybrid systemd plugin.

    - Read-only monitoring covers ALL failed systemd services (excluding ignored_units).
    - Automated remediation is strictly restricted to `allowed_services`.
    - Any failed service outside `allowed_services` is diagnosed by DSPy and escalated
      to a human administrator without executing systemctl commands.
    """

    name = "systemd"
    known_issues = KNOWN_SYSTEMD_ISSUES
    remediation_tiers: ClassVar[tuple[str, ...]] = tuple(REMEDIATION_TIERS_BY_DOMAIN["systemd"])
    allowed_action_names: ClassVar[tuple[str, ...]] = ("service_restart", "service_reload")

    def __init__(
        self,
        allowed_services: Iterable[str] | None = None,
        ignored_units: Iterable[str] | None = None,
        max_failures: int = DEFAULT_MAX_FAILURES,
        log_lines: int = DEFAULT_LOG_LINES,
        max_log_chars: int = DEFAULT_MAX_LOG_CHARS,
        simulate: bool = False,
        simulated_scenarios: list[dict] | None = None,
    ):
        self.allowed_services = {
            normalize_unit_name(s)
            for s in (
                allowed_services
                if allowed_services is not None
                else DEFAULT_ALLOWED_SERVICES
            )
            if s and s.strip()
        }
        self.ignored_units = {
            normalize_unit_name(s)
            for s in (
                ignored_units
                if ignored_units is not None
                else DEFAULT_IGNORED_SERVICES
            )
            if s and s.strip()
        }
        self.max_failures = max(1, int(max_failures))
        self.log_lines = max(5, int(log_lines))
        self.max_log_chars = max(200, int(max_log_chars))
        self.simulate = simulate
        self._failure_counts: dict[str, int] = {}
        self._sim_scenarios = (
            list(simulated_scenarios)
            if simulated_scenarios is not None
            else self._default_simulated_scenarios()
        )
        self._sim_index = 0

    @staticmethod
    def _default_simulated_scenarios() -> list[dict]:
        return [
            {"failed": []},
            {
                "failed": [
                    {
                        "unit": "nginx.service",
                        "active_state": "failed",
                        "sub_state": "failed",
                        "result": "exit-code",
                        "exec_main_status": 1,
                        "n_restarts": 3,
                        "logs": (
                            "[journalctl nginx.service]\n"
                            "nginx[1240]: worker process 1245 exited on signal 11 (SEGV)\n"
                            "systemd[1]: nginx.service: Failed with result 'exit-code'."
                        ),
                    }
                ]
            },
            {
                "failed": [
                    {
                        "unit": "sshd.service",
                        "active_state": "failed",
                        "sub_state": "failed",
                        "result": "exit-code",
                        "exec_main_status": 255,
                        "n_restarts": 1,
                        "logs": (
                            "[journalctl sshd.service]\n"
                            "sshd[912]: /etc/ssh/sshd_config line 42: Bad configuration option: PermitRoot\n"
                            "systemd[1]: sshd.service: Main process exited, code=exited, status=255/EXCEPTION"
                        ),
                    }
                ]
            },
        ]

    def _run_cmd(self, cmd: list[str], timeout: int = 5) -> tuple[int, str]:
        try:
            r = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=timeout)
            return r.returncode, (r.stdout or "")
        except Exception as e:
            log.debug("systemd command %s unavailable: %s", cmd[0], e)
            return -1, ""

    def list_failed_units(self) -> list[str]:
        """Return all failed systemd service unit names (excluding ignored_units)."""
        rc, out = self._run_cmd(
            [
                "systemctl",
                "list-units",
                "--type=service",
                "--state=failed",
                "--no-legend",
                "--plain",
            ]
        )
        if rc != 0:
            return []
        units: list[str] = []
        for line in out.splitlines():
            parts = line.split()
            if not parts:
                continue
            unit = normalize_unit_name(parts[0])
            if unit not in self.ignored_units:
                units.append(unit)
        return units

    def inspect_unit(self, unit: str) -> dict:
        """Collect read-only systemctl properties for a single unit."""
        rc, out = self._run_cmd(
            [
                "systemctl",
                "show",
                unit,
                "-p",
                "ActiveState,SubState,Result,ExecMainStatus,NRestarts",
            ]
        )
        props: dict[str, str] = {}
        if rc == 0:
            for line in out.splitlines():
                if "=" in line:
                    k, v = line.split("=", 1)
                    props[k.strip()] = v.strip()

        def _to_int(val: str | None) -> int:
            try:
                return int(val or 0)
            except ValueError:
                return 0

        return {
            "unit": unit,
            "active_state": props.get("ActiveState", "unknown"),
            "sub_state": props.get("SubState", "unknown"),
            "result": props.get("Result", "unknown"),
            "exec_main_status": _to_int(props.get("ExecMainStatus")),
            "n_restarts": _to_int(props.get("NRestarts")),
        }

    def collect_unit_logs(self, unit: str) -> str:
        """Collect bounded recent journalctl logs for `unit`."""
        rc, out = self._run_cmd(
            [
                "journalctl",
                "-u",
                unit,
                "-n",
                str(self.log_lines),
                "--no-pager",
                "-o",
                "short",
            ]
        )
        text = out.strip()
        if rc != 0 or not text:
            return f"No recent journalctl entries available for {unit}."
        combined = f"[journalctl {unit}]\n{text}"
        return combined[-self.max_log_chars :]

    def is_auto_remediate_allowed(self, unit: str) -> bool:
        return normalize_unit_name(unit) in self.allowed_services

    def _build_event(self, unit: str, metrics: dict, logs: str) -> IncidentEvent:
        allowed = self.is_auto_remediate_allowed(unit)
        policy_note = (
            ""
            if allowed
            else (
                f"Hybrid policy: '{unit}' is NOT in allowed_services whitelist. "
                "Diagnose the root cause from logs and choose 'escalate' for human review."
            )
        )
        metrics_out = dict(metrics)
        metrics_out["auto_remediate_allowed"] = allowed
        return IncidentEvent(
            domain=self.name,
            target=unit,
            metrics=metrics_out,
            recent_logs=logs[: self.max_log_chars],
            auto_remediate_allowed=allowed,
            policy_note=policy_note,
        )

    def poll(self) -> list[IncidentEvent]:
        if self.simulate:
            scenario = self._sim_scenarios[self._sim_index % len(self._sim_scenarios)]
            self._sim_index += 1
            failed_entries = [
                entry
                for entry in scenario.get("failed", [])
                if normalize_unit_name(entry["unit"]) not in self.ignored_units
            ]
            active_failed = {normalize_unit_name(e["unit"]) for e in failed_entries}
        else:
            failed_units = self.list_failed_units()
            active_failed = set(failed_units)
            failed_entries = []
            for u in failed_units:
                info = self.inspect_unit(u)
                info["logs"] = self.collect_unit_logs(u)
                failed_entries.append(info)

        for tracked in list(self._failure_counts.keys()):
            if tracked not in active_failed:
                log.info("systemd unit %s returned to healthy state", tracked)
                self._failure_counts.pop(tracked, None)

        events: list[IncidentEvent] = []
        for entry in failed_entries:
            unit = normalize_unit_name(entry["unit"])
            count = self._failure_counts.get(unit, 0) + 1
            self._failure_counts[unit] = count
            log.warning(
                "Consecutive systemd failure %d/%d on %s (result=%s)",
                count,
                self.max_failures,
                unit,
                entry.get("result", "unknown"),
            )
            if count >= self.max_failures:
                logs = entry.get("logs", f"No recent journalctl entries available for {unit}.")
                metrics = {k: v for k, v in entry.items() if k != "logs"}
                metrics["unit"] = unit
                events.append(self._build_event(unit, metrics, logs))

        return events

    def verify(self, target: str) -> PluginVerification:
        unit = normalize_unit_name(target)
        if self.simulate:
            return PluginVerification(
                recovered=True,
                details={"unit": unit, "active_state": "active", "simulated": True},
            )
        rc, out = self._run_cmd(["systemctl", "is-active", unit])
        state = out.strip() or "unknown"
        recovered = rc == 0 and state == "active"
        return PluginVerification(
            recovered=recovered,
            details={"unit": unit, "active_state": state},
        )

    def reset_target(self, target: str) -> None:
        self._failure_counts.pop(normalize_unit_name(target), None)
