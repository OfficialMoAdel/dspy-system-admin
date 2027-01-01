"""Hybrid systemd domain plugin: monitors ALL failed & crash-looping units, auto-remediates ONLY whitelisted services."""
from __future__ import annotations

import logging
import subprocess
from collections.abc import Iterable
from typing import ClassVar

from ..config.constants import (
    DEFAULT_ALLOWED_SERVICES,
    DEFAULT_IGNORED_SERVICES,
    DEFAULT_LOG_LINES,
    DEFAULT_MAX_FAILURES,
    DEFAULT_MAX_LOG_CHARS,
    KNOWN_SYSTEMD_ISSUES,
    REMEDIATION_TIERS_BY_DOMAIN,
)
from ..shared.log_collector import sanitize_untrusted_logs
from ..shared.units import KNOWN_UNIT_SUFFIXES as KNOWN_UNIT_SUFFIXES
from ..shared.units import normalize_unit_name as normalize_unit_name
from .base import DomainPlugin, HealthCandidate, HealthCheckResult, IncidentEvent, PluginVerification

log = logging.getLogger(__name__)


class SystemdPlugin(DomainPlugin):
    """Hybrid systemd plugin.

    - Read-only monitoring covers ALL failed AND crash-looping (`activating`/`auto-restart`
      with increasing `NRestarts`) systemd services (excluding `ignored_units`).
    - Automated remediation is strictly restricted to `allowed_services` (`service_restart` only;
      never `service_reload` on failed units).
    - Expensive context collection (`systemctl show` + `journalctl`) runs lazily via
      `collect_context()` ONLY after `max_failures` is reached and target is not in cooldown/halt.
    """

    name = "systemd"
    known_issues = KNOWN_SYSTEMD_ISSUES
    remediation_tiers: ClassVar[tuple[str, ...]] = tuple(REMEDIATION_TIERS_BY_DOMAIN["systemd"])
    allowed_action_names: ClassVar[tuple[str, ...]] = ("service_restart",)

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
        self._last_n_restarts: dict[str, int] = {}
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

    def _list_failed_units_checked(self) -> tuple[bool, list[str]]:
        """Return ``(poll_ok, failed_units)`` for all failed systemd services (excluding ignored_units)."""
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
            return False, []
        units: list[str] = []
        for line in out.splitlines():
            parts = line.split()
            if not parts:
                continue
            unit = normalize_unit_name(parts[0])
            if unit not in self.ignored_units:
                units.append(unit)
        return True, units

    def list_failed_units(self) -> list[str]:
        """Return all failed systemd service unit names (excluding ignored_units)."""
        _ok, units = self._list_failed_units_checked()
        return units

    def _list_auto_restart_units_checked(self) -> tuple[bool, list[str]]:
        """Return ``(poll_ok, auto_restart_units)`` for services in activating/auto-restart state."""
        rc, out = self._run_cmd(
            [
                "systemctl",
                "list-units",
                "--type=service",
                "--state=activating",
                "--no-legend",
                "--plain",
            ]
        )
        if rc != 0:
            return False, []
        units: list[str] = []
        for line in out.splitlines():
            parts = line.split()
            if len(parts) < 4:
                continue
            unit = normalize_unit_name(parts[0])
            sub_state = parts[3].strip().lower()
            if sub_state == "auto-restart" and unit not in self.ignored_units:
                units.append(unit)
        return True, units

    def list_auto_restart_units(self) -> list[str]:
        """Return systemd services currently in activating/auto-restart state (potential crash loops)."""
        _ok, units = self._list_auto_restart_units_checked()
        return units

    def _get_unit_n_restarts_checked(self, unit: str) -> tuple[bool, int]:
        """Read ``NRestarts`` for an auto-restart unit, returning ``(ok, n_restarts)``."""
        rc, out = self._run_cmd(["systemctl", "show", unit, "-p", "NRestarts", "--value"])
        if rc != 0:
            return False, 0
        raw = out.strip()
        if raw.startswith("NRestarts="):
            raw = raw.split("=", 1)[1].strip()
        try:
            return True, int(raw)
        except ValueError:
            log.warning("Unparseable NRestarts value for %s: %r", unit, out.strip())
            return False, 0

    def get_unit_n_restarts(self, unit: str) -> int:
        """Read only NRestarts for a candidate auto-restart unit."""
        _ok, val = self._get_unit_n_restarts_checked(unit)
        return val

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
        return sanitize_untrusted_logs(combined, max_chars=self.max_log_chars)

    def is_auto_remediate_allowed(self, unit: str) -> bool:
        return normalize_unit_name(unit) in self.allowed_services

    def _policy_note(self, unit: str, allowed: bool) -> str:
        if allowed:
            return ""
        return (
            f"Hybrid policy: '{unit}' is NOT in allowed_services whitelist. "
            "Diagnose the root cause from logs and choose 'escalate' for human review."
        )

    def _build_event(self, unit: str, metrics: dict, logs: str) -> IncidentEvent:
        allowed = self.is_auto_remediate_allowed(unit)
        metrics_out = dict(metrics)
        metrics_out["unit"] = unit
        metrics_out["auto_remediate_allowed"] = allowed
        return IncidentEvent(
            domain=self.name,
            target=unit,
            metrics=metrics_out,
            recent_logs=sanitize_untrusted_logs(logs, max_chars=self.max_log_chars),
            auto_remediate_allowed=allowed,
            policy_note=self._policy_note(unit, allowed),
        )

    def _evaluate_crash_loop_tick(self, unit: str, n_restarts: int) -> bool:
        """Return True if unit is observed with strictly increasing NRestarts across ticks."""
        prev = self._last_n_restarts.get(unit)
        self._last_n_restarts[unit] = n_restarts
        return prev is not None and n_restarts > prev

    def check_health_detailed(self) -> HealthCheckResult:
        """Cheap per-tick check preserving below-threshold anomalies and collector failures."""
        unhealthy_entries: list[dict] = []
        active_tracked: set[str] = set()
        failed_targets: set[str] = set()

        if self.simulate:
            scenario = self._sim_scenarios[self._sim_index % len(self._sim_scenarios)]
            self._sim_index += 1
            for raw_entry in scenario.get("failed", []):
                unit = normalize_unit_name(raw_entry["unit"])
                if unit in self.ignored_units:
                    continue
                active_tracked.add(unit)
                active_state = raw_entry.get("active_state", "failed")
                sub_state = raw_entry.get("sub_state", "failed")
                if active_state == "activating" and sub_state == "auto-restart":
                    n_restarts = int(raw_entry.get("n_restarts", 0))
                    if self._evaluate_crash_loop_tick(unit, n_restarts):
                        entry = dict(raw_entry)
                        entry["unit"] = unit
                        entry["crash_loop"] = True
                        unhealthy_entries.append(entry)
                else:
                    entry = dict(raw_entry)
                    entry["unit"] = unit
                    unhealthy_entries.append(entry)
        else:
            failed_ok, failed_units = self._list_failed_units_checked()
            auto_ok, auto_units = self._list_auto_restart_units_checked()
            if not failed_ok or not auto_ok:
                log.warning(
                    "systemd collector error (failed_ok=%s, auto_restart_ok=%s); preserving failure counters",
                    failed_ok,
                    auto_ok,
                )
                return HealthCheckResult(
                    triggered_candidates=[],
                    anomalous_targets=set(),
                    poll_ok=False,
                    failed_targets=set(),
                )

            seen: set[str] = set()
            for unit in failed_units:
                seen.add(unit)
                active_tracked.add(unit)
                unhealthy_entries.append(
                    {
                        "unit": unit,
                        "active_state": "failed",
                        "sub_state": "failed",
                        "_needs_inspect": True,
                    }
                )

            for unit in auto_units:
                if unit in seen:
                    continue
                active_tracked.add(unit)
                nr_ok, n_restarts = self._get_unit_n_restarts_checked(unit)
                if not nr_ok:
                    log.warning("systemctl show NRestarts failed for %s; preserving counters", unit)
                    failed_targets.add(unit)
                    continue
                if self._evaluate_crash_loop_tick(unit, n_restarts):
                    unhealthy_entries.append(
                        {
                            "unit": unit,
                            "active_state": "activating",
                            "sub_state": "auto-restart",
                            "n_restarts": n_restarts,
                            "crash_loop": True,
                            "_needs_inspect": True,
                        }
                    )

        for tracked in list(self._failure_counts.keys()):
            if tracked not in active_tracked:
                log.info("systemd unit %s returned to healthy state", tracked)
                self._failure_counts.pop(tracked, None)
        for tracked in list(self._last_n_restarts.keys()):
            if tracked not in active_tracked:
                self._last_n_restarts.pop(tracked, None)

        candidates: list[HealthCandidate] = []
        anomalous_targets: set[str] = set()
        for entry in unhealthy_entries:
            unit = normalize_unit_name(entry["unit"])
            anomalous_targets.add(unit)
            count = self._failure_counts.get(unit, 0) + 1
            self._failure_counts[unit] = count
            log.warning(
                "Consecutive systemd failure %d/%d on %s (state=%s/%s)",
                count,
                self.max_failures,
                unit,
                entry.get("active_state", "failed"),
                entry.get("sub_state", "failed"),
            )
            if count >= self.max_failures:
                allowed = self.is_auto_remediate_allowed(unit)
                pre_logs = entry.get("logs")
                metrics = {k: v for k, v in entry.items() if k != "logs"}
                metrics["unit"] = unit
                metrics["auto_remediate_allowed"] = allowed
                candidates.append(
                    HealthCandidate(
                        domain=self.name,
                        target=unit,
                        metrics=metrics,
                        auto_remediate_allowed=allowed,
                        policy_note=self._policy_note(unit, allowed),
                        precollected_logs=pre_logs,
                    )
                )

        return HealthCheckResult(
            triggered_candidates=candidates,
            anomalous_targets=anomalous_targets,
            poll_ok=True,
            failed_targets=failed_targets,
        )

    def check_health(self) -> list[HealthCandidate]:
        return self.check_health_detailed().triggered_candidates

    def collect_context(self, candidate: HealthCandidate) -> IncidentEvent:
        """Lazily run `systemctl show` and `journalctl` ONLY for non-cooled-down triggered units."""
        unit = normalize_unit_name(candidate.target)
        metrics = dict(candidate.metrics)
        needs_inspect = bool(metrics.pop("_needs_inspect", False))

        if self.simulate:
            logs = candidate.precollected_logs or f"No recent journalctl entries available for {unit}."
            return self._build_event(unit, metrics, logs)

        if needs_inspect:
            inspected = self.inspect_unit(unit)
            if metrics.get("crash_loop"):
                inspected["crash_loop"] = True
            metrics = inspected

        logs = candidate.precollected_logs or self.collect_unit_logs(unit)
        return self._build_event(unit, metrics, logs)

    def poll(self) -> list[IncidentEvent]:
        return [self.collect_context(c) for c in self.check_health()]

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
        unit = normalize_unit_name(target)
        self._failure_counts.pop(unit, None)
        self._last_n_restarts.pop(unit, None)
