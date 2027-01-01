"""Tests for P3-2 / P2-5: Cross-Domain Event Correlation using real DiskPlugin & SystemdPlugin."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sysadmin import cli
from sysadmin.clients.executor import SecureExecutor
from sysadmin.config import AppConfig
from sysadmin.plugins.base import HealthCandidate
from sysadmin.plugins.disk_plugin import DiskPlugin
from sysadmin.plugins.systemd_plugin import SystemdPlugin
from sysadmin.plugins.wifi_plugin import WiFiPlugin
from sysadmin.services.correlation import DEFAULT_CORRELATION_WINDOW, EventCorrelator
from sysadmin.services.incidents import query_incidents
from sysadmin.services.orchestrator import MultiDomainOrchestrator
from sysadmin.services.report import format_report, generate_report
from sysadmin.services.signatures import DiagnosisResult
from sysadmin.storage.audit import AuditLogger
from sysadmin.storage.state import StateStore


class _RealHostSim:
    """Mutable fake subprocess responder for real DiskPlugin(max_failures=3) & SystemdPlugin(max_failures=3)."""

    def __init__(
        self,
        *,
        disk_pct: dict[str, int] | None = None,
        failed_services: set[str] | None = None,
        disk_errors: set[str] | None = None,
        systemd_error: bool = False,
    ) -> None:
        self.disk_pct: dict[str, int] = dict(disk_pct or {"/": 40})
        self.failed_services: set[str] = set(failed_services or ())
        self.disk_errors: set[str] = set(disk_errors or ())
        self.systemd_error: bool = bool(systemd_error)

    def run(self, cmd: list[str], **_kw) -> subprocess.CompletedProcess[str]:
        exe = cmd[0]
        if exe == "df":
            mount = cmd[-1]
            if mount in self.disk_errors:
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=f"df: {mount}: stale mount")
            pct = self.disk_pct.get(mount, 40)
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=(
                    "Filesystem 1024-blocks Used Available Capacity Mounted on\n"
                    f"/dev/sda1 100000 {pct * 1000} {(100 - pct) * 1000} {pct}% {mount}\n"
                ),
                stderr="",
            )
        if exe == "du":
            return subprocess.CompletedProcess(cmd, 0, stdout="4200\t/var/log/journal\n", stderr="")
        if exe == "systemctl":
            if self.systemd_error:
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="dbus timeout")
            if "--state=failed" in cmd:
                lines = [f"{svc} loaded failed failed {svc}" for svc in sorted(self.failed_services)]
                return subprocess.CompletedProcess(cmd, 0, stdout=("\n".join(lines) + "\n") if lines else "", stderr="")
            if "--state=activating" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            if "is-active" in cmd:
                unit = cmd[-1]
                if unit in self.failed_services:
                    return subprocess.CompletedProcess(cmd, 3, stdout="failed\n", stderr="")
                return subprocess.CompletedProcess(cmd, 0, stdout="active\n", stderr="")
            if "show" in cmd:
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout="ActiveState=failed\nSubState=failed\nResult=exit-code\nExecMainStatus=1\nNRestarts=1\n",
                    stderr="",
                )
        if exe == "journalctl":
            if "--disk-usage" in cmd:
                return subprocess.CompletedProcess(
                    cmd, 0, stdout="Archived and active journals take up 4.2G in the file system.\n", stderr=""
                )
            return subprocess.CompletedProcess(cmd, 0, stdout="worker exited on signal 11\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")


def _read_audit(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class TestCrossDomainCausalPriorityAndHolding:
    def test_simultaneous_disk_remediated_before_systemd_even_when_systemd_registered_first(self, tmp_path):
        audit_path = tmp_path / "audit.jsonl"
        audit = AuditLogger(str(audit_path), mode="dry_run")
        exe = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"], automated=True)

        # Real DiskPlugin(max_failures=3) & SystemdPlugin(max_failures=3), registering systemd FIRST
        host = _RealHostSim(disk_pct={"/": 96}, failed_services={"nginx.service"})
        systemd_plugin = SystemdPlugin(allowed_services=["nginx.service"], max_failures=3, simulate=False)
        disk_plugin = DiskPlugin(mounts=["/"], space_threshold=85.0, max_failures=3, simulate=False)

        orig_exec = exe.execute_detailed

        def exec_and_recover(action, target, reason="", **kw):
            res = orig_exec(action, target, reason, **kw)
            if action == "journal_vacuum":
                host.disk_pct["/"] = 45
            elif action == "service_restart":
                host.failed_services.discard(target)
            return res

        call_order: list[str] = []

        def fake_diagnoser(*, domain: str, target: str, **_kw) -> DiagnosisResult:
            call_order.append(f"{domain}:{target}")
            if domain == "disk":
                return DiagnosisResult(issue_detected=True, issue_type="disk_journal_bloat", severity="critical")
            return DiagnosisResult(issue_detected=True, issue_type="service_crash", severity="critical")

        clock = [1000.0]
        orch = MultiDomainOrchestrator(
            plugins=[systemd_plugin, disk_plugin],
            executor=exe,
            audit=audit,
            diagnoser=fake_diagnoser,
            cooldown=0.0,
            post_reset_sleep=0.0,
            dry_run=True,
            correlation_window=12.0,
            clock=lambda: clock[0],
        )

        with (
            patch("subprocess.run", side_effect=host.run),
            patch.object(exe, "execute_detailed", side_effect=exec_and_recover),
        ):
            # Ticks 1 & 2 build consecutive failure counters (1/3, 2/3)
            assert orch.run_once() == 0
            clock[0] += 10.0
            assert orch.run_once() == 0
            clock[0] += 10.0
            # Tick 3 (3/3): disk remediates & recovers first, then systemd restarts!
            handled = orch.run_once()

        assert handled == 2
        assert call_order == ["disk:/", "systemd:nginx.service"]

        records = _read_audit(audit_path)
        actions = [r for r in records if r["event"] == "action"]
        assert [(a["domain"], a["action"]) for a in actions] == [
            ("disk", "journal_vacuum"),
            ("systemd", "service_restart"),
        ]
        decisions = [r for r in records if r["event"] == "decision"]
        assert len(decisions) == 2
        assert decisions[0].get("correlation_id") is not None
        assert decisions[0]["correlation_id"] == decisions[1]["correlation_id"]

    def test_holds_systemd_while_root_cause_disk_escalates_and_releases_after_disk_recovers(self, tmp_path):
        audit_path = tmp_path / "audit.jsonl"
        audit = AuditLogger(str(audit_path), mode="enforce")
        exe = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"], automated=True)

        host = _RealHostSim(disk_pct={"/": 96}, failed_services={"nginx.service"})
        systemd_plugin = SystemdPlugin(allowed_services=["nginx.service"], max_failures=3, simulate=False)
        disk_plugin = DiskPlugin(mounts=["/"], space_threshold=85.0, max_failures=3, simulate=False)

        def fake_diagnoser(*, domain: str, **_kw) -> DiagnosisResult:
            if domain == "disk":
                return DiagnosisResult(issue_detected=True, issue_type="disk_data_growth", severity="critical")
            return DiagnosisResult(issue_detected=True, issue_type="service_crash", severity="critical")

        clock = [1000.0]
        orch = MultiDomainOrchestrator(
            plugins=[systemd_plugin, disk_plugin],
            executor=exe,
            audit=audit,
            diagnoser=fake_diagnoser,
            cooldown=0.0,
            post_reset_sleep=0.0,
            dry_run=True,
            correlation_window=0.0,
            clock=lambda: clock[0],
        )

        with (
            patch("subprocess.run", side_effect=host.run),
            patch.object(systemd_plugin, "collect_context", wraps=systemd_plugin.collect_context) as spy_sys_collect,
            patch("sysadmin.clients.notifier.EscalationNotifier.send_detailed") as mock_alert,
        ):
            mock_alert.return_value = SimpleNamespace(notified=True, webhook_notified=True, desktop_notified=False)

            # Ticks 1 & 2: below max_failures=3
            assert orch.run_once() == 0
            clock[0] += 10.0
            assert orch.run_once() == 0
            clock[0] += 10.0

            # Tick 3 (3/3): disk escalates -> nginx.service is HELD (zero collect_context, zero restart!)
            handled3 = orch.run_once()
            assert handled3 == 1
            assert spy_sys_collect.call_count == 0

            records1 = _read_audit(audit_path)
            holds1 = [r for r in records1 if r["event"] == "correlated_hold"]
            assert len(holds1) == 1
            assert holds1[0]["domain"] == "systemd"
            assert holds1[0]["target"] == "nginx.service"
            assert holds1[0]["held_by"] == ["disk:/"]
            disk_esc = next(r for r in records1 if r["event"] == "escalation")
            assert holds1[0]["correlation_id"] == disk_esc["correlation_id"]

            # Tick 4 (10s later): disk still full/halted -> nginx stays HELD without audit spam
            clock[0] += 10.0
            handled4 = orch.run_once()
            assert handled4 == 0
            assert spy_sys_collect.call_count == 0
            holds2 = [r for r in _read_audit(audit_path) if r["event"] == "correlated_hold"]
            assert len(holds2) == 1

            # Tick 5: operator frees disk space -> disk healthy -> halt clears -> nginx released & restarts!
            clock[0] += 10.0
            host.disk_pct["/"] = 45
            handled5 = orch.run_once()
            assert handled5 == 1
            assert spy_sys_collect.call_count == 1

        records_final = _read_audit(audit_path)
        actions = [r for r in records_final if r["event"] == "action"]
        assert len(actions) == 1
        assert actions[0]["domain"] == "systemd"
        assert actions[0]["action"] == "service_restart"

        rep = generate_report(audit_path, days=0)
        assert rep["correlated_holds"] == 1
        assert "Correlated holds: 1" in format_report(rep)

        inc_holds = query_incidents(audit_path, days=0, event="correlated_hold")
        assert inc_holds["returned"] == 1
        assert inc_holds["incidents"][0]["correlation_id"] == holds1[0]["correlation_id"]
        assert inc_holds["incidents"][0]["timeline"][0]["held_by"] == ["disk:/"]

    def test_persisted_disk_halt_from_state_json_still_holds_systemd_after_restart(self, tmp_path):
        state_path = tmp_path / "state.json"
        audit_path = tmp_path / "audit.jsonl"
        store = StateStore(state_path)
        clock = [2000.0]

        host = _RealHostSim(disk_pct={"/": 96}, failed_services=set())

        # Run 1: disk:/ reaches max_failures=3, escalates, and persists halt into state.json
        audit1 = AuditLogger(str(audit_path), mode="enforce")
        exe1 = SecureExecutor(audit1, dry_run=True, allowed_services=["nginx.service"], automated=True)
        disk1 = DiskPlugin(mounts=["/"], space_threshold=85.0, max_failures=3, simulate=False)
        systemd1 = SystemdPlugin(allowed_services=["nginx.service"], max_failures=3, simulate=False)
        orch1 = MultiDomainOrchestrator(
            plugins=[systemd1, disk1],
            executor=exe1,
            audit=audit1,
            diagnoser=MagicMock(
                return_value=DiagnosisResult(issue_detected=True, issue_type="disk_data_growth", severity="critical")
            ),
            state_store=store,
            cooldown=0.0,
            post_reset_sleep=0.0,
            dry_run=True,
            clock=lambda: clock[0],
        )
        with (
            patch("subprocess.run", side_effect=host.run),
            patch("sysadmin.clients.notifier.EscalationNotifier.send_detailed") as mock_alert,
        ):
            mock_alert.return_value = SimpleNamespace(notified=True, webhook_notified=True, desktop_notified=False)
            for _ in range(3):
                orch1.run_once()
                clock[0] += 10.0

        # Run 2 (simulated daemon restart): nginx fails while disk:/ stays 96% full and halted in state.json
        clock[0] += 30.0
        host.failed_services.add("nginx.service")
        audit2 = AuditLogger(str(audit_path), mode="enforce")
        exe2 = SecureExecutor(audit2, dry_run=True, allowed_services=["nginx.service"], automated=True)
        disk2 = DiskPlugin(mounts=["/"], space_threshold=85.0, max_failures=3, simulate=False)
        systemd2 = SystemdPlugin(allowed_services=["nginx.service"], max_failures=3, simulate=False)
        orch2 = MultiDomainOrchestrator(
            plugins=[systemd2, disk2],
            executor=exe2,
            audit=audit2,
            diagnoser=MagicMock(
                return_value=DiagnosisResult(issue_detected=True, issue_type="service_crash", severity="critical")
            ),
            state_store=StateStore(state_path),
            cooldown=0.0,
            post_reset_sleep=0.0,
            dry_run=True,
            clock=lambda: clock[0],
        )
        with (
            patch("subprocess.run", side_effect=host.run),
            patch.object(systemd2, "collect_context", wraps=systemd2.collect_context) as spy_sys2,
        ):
            for _ in range(3):
                handled = orch2.run_once()
                assert handled == 0
                clock[0] += 10.0
            assert spy_sys2.call_count == 0

        holds = [r for r in _read_audit(audit_path) if r["event"] == "correlated_hold"]
        assert len(holds) == 1
        assert holds[0]["held_by"] == ["disk:/"]


class TestAggregationWindow:
    def test_staggered_disk_alert_within_window_preempts_buffered_systemd_restart(self, tmp_path):
        audit_path = tmp_path / "audit.jsonl"
        audit = AuditLogger(str(audit_path), mode="enforce")
        exe = SecureExecutor(audit, dry_run=True, allowed_services=["postgresql.service"], automated=True)

        host = _RealHostSim(disk_pct={"/var": 40}, failed_services={"postgresql.service"})
        systemd_plugin = SystemdPlugin(allowed_services=["postgresql.service"], max_failures=3, simulate=False)
        disk_plugin = DiskPlugin(mounts=["/var"], space_threshold=85.0, max_failures=3, simulate=False)

        def fake_diagnoser(*, domain: str, **_kw) -> DiagnosisResult:
            if domain == "disk":
                return DiagnosisResult(issue_detected=True, issue_type="disk_data_growth", severity="critical")
            return DiagnosisResult(issue_detected=True, issue_type="service_crash", severity="critical")

        clock = [5000.0]
        orch = MultiDomainOrchestrator(
            plugins=[systemd_plugin, disk_plugin],
            executor=exe,
            audit=audit,
            diagnoser=fake_diagnoser,
            cooldown=0.0,
            post_reset_sleep=0.0,
            dry_run=True,
            correlation_window=12.0,
            clock=lambda: clock[0],
        )

        with (
            patch("subprocess.run", side_effect=host.run),
            patch.object(systemd_plugin, "collect_context", wraps=systemd_plugin.collect_context) as spy_sys,
            patch("sysadmin.clients.notifier.EscalationNotifier.send_detailed") as mock_alert,
        ):
            mock_alert.return_value = SimpleNamespace(notified=True, webhook_notified=True, desktop_notified=False)

            # Ticks 1 & 2: postgresql 1/3, 2/3; disk starts failing on tick 2 (1/3)
            assert orch.run_once() == 0
            clock[0] = 5002.0
            host.disk_pct["/var"] = 96
            assert orch.run_once() == 0

            # Tick 3 (t=5004): postgresql hits 3/3 -> buffered in 12s window; disk is 2/3
            clock[0] = 5004.0
            assert orch.run_once() == 0
            assert orch.correlator.pending_count == 1
            assert spy_sys.call_count == 0

            # Tick 4 (t=5008, within 12s window): disk:/var hits 3/3 and escalates -> postgresql transitions to HELD!
            clock[0] = 5008.0
            assert orch.run_once() == 1
            assert spy_sys.call_count == 0

        records = _read_audit(audit_path)
        assert any(r["event"] == "escalation" and r["domain"] == "disk" for r in records)
        assert any(
            r["event"] == "correlated_hold"
            and r["target"] == "postgresql.service"
            and r["held_by"] == ["disk:/var"]
            for r in records
        )
        assert not any(r["event"] == "action" and r["domain"] == "systemd" for r in records)

    def test_buffered_systemd_flushes_after_window_when_no_disk_issue_arrives(self, tmp_path):
        audit_path = tmp_path / "audit.jsonl"
        audit = AuditLogger(str(audit_path), mode="dry_run")
        exe = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"], automated=True)

        host = _RealHostSim(disk_pct={"/": 40}, failed_services={"nginx.service"})
        systemd_plugin = SystemdPlugin(allowed_services=["nginx.service"], max_failures=3, simulate=False)
        disk_plugin = DiskPlugin(mounts=["/"], space_threshold=85.0, max_failures=3, simulate=False)

        clock = [6000.0]
        orch = MultiDomainOrchestrator(
            plugins=[systemd_plugin, disk_plugin],
            executor=exe,
            audit=audit,
            diagnoser=MagicMock(
                return_value=DiagnosisResult(issue_detected=True, issue_type="service_crash", severity="critical")
            ),
            cooldown=0.0,
            post_reset_sleep=0.0,
            dry_run=True,
            correlation_window=12.0,
            clock=lambda: clock[0],
        )

        with (
            patch("subprocess.run", side_effect=host.run),
            patch.object(systemd_plugin, "collect_context", wraps=systemd_plugin.collect_context) as spy_sys,
        ):
            # Build 3/3 failures -> buffered at t=6000
            assert orch.run_once() == 0
            assert orch.run_once() == 0
            assert orch.run_once() == 0
            assert orch.correlator.pending_count == 1
            assert spy_sys.call_count == 0

            # t=6008 (8s < 12s) -> still buffered
            clock[0] = 6008.0
            assert orch.run_once() == 0
            assert spy_sys.call_count == 0

            # t=6012 (12s >= 12s) -> flushed and restarted normally
            clock[0] = 6012.0
            assert orch.run_once() == 1
            assert spy_sys.call_count == 1
            assert orch.correlator.pending_count == 0

    def test_buffered_systemd_drops_silently_if_service_self_recovers_before_window_expires(self, tmp_path):
        audit_path = tmp_path / "audit.jsonl"
        audit = AuditLogger(str(audit_path), mode="dry_run")
        exe = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"], automated=True)

        host = _RealHostSim(disk_pct={"/": 40}, failed_services={"nginx.service"})
        systemd_plugin = SystemdPlugin(allowed_services=["nginx.service"], max_failures=3, simulate=False)
        disk_plugin = DiskPlugin(mounts=["/"], space_threshold=85.0, max_failures=3, simulate=False)

        clock = [7000.0]
        orch = MultiDomainOrchestrator(
            plugins=[systemd_plugin, disk_plugin],
            executor=exe,
            audit=audit,
            diagnoser=MagicMock(),
            cooldown=0.0,
            post_reset_sleep=0.0,
            dry_run=True,
            correlation_window=12.0,
            clock=lambda: clock[0],
        )

        with (
            patch("subprocess.run", side_effect=host.run),
            patch.object(systemd_plugin, "collect_context", wraps=systemd_plugin.collect_context) as spy_sys,
        ):
            for _ in range(3):
                assert orch.run_once() == 0
            assert orch.correlator.pending_count == 1

            # Service recovers on its own at t=7005 -> pending entry cleared, zero actions
            clock[0] = 7005.0
            host.failed_services.clear()
            assert orch.run_once() == 0
            assert orch.correlator.pending_count == 0
            assert spy_sys.call_count == 0

    def test_single_domain_systemd_never_buffers_even_with_positive_correlation_window(self, tmp_path):
        audit_path = tmp_path / "audit.jsonl"
        audit = AuditLogger(str(audit_path), mode="dry_run")
        exe = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"], automated=True)

        host = _RealHostSim(failed_services={"nginx.service"})
        systemd_plugin = SystemdPlugin(allowed_services=["nginx.service"], max_failures=3, simulate=False)

        orch = MultiDomainOrchestrator(
            plugins=[systemd_plugin],  # No disk plugin enabled
            executor=exe,
            audit=audit,
            diagnoser=MagicMock(
                return_value=DiagnosisResult(issue_detected=True, issue_type="service_crash", severity="critical")
            ),
            cooldown=0.0,
            post_reset_sleep=0.0,
            dry_run=True,
            correlation_window=15.0,
        )
        with (
            patch("subprocess.run", side_effect=host.run),
            patch.object(systemd_plugin, "collect_context", wraps=systemd_plugin.collect_context) as spy_sys,
        ):
            assert orch.run_once() == 0
            assert orch.run_once() == 0
            # Executes immediately on 3/3 threshold tick without waiting 15s
            assert orch.run_once() == 1
            assert spy_sys.call_count == 1


class TestShadowModeAndConfigCliCorrelation:
    def test_shadow_mode_holds_systemd_when_disk_would_remediate(self, tmp_path):
        audit_path = tmp_path / "shadow.jsonl"
        audit = AuditLogger(str(audit_path), mode="shadow")
        exe = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"], automated=True)

        host = _RealHostSim(disk_pct={"/": 96}, failed_services={"nginx.service"})
        systemd_plugin = SystemdPlugin(allowed_services=["nginx.service"], max_failures=3, simulate=False)
        disk_plugin = DiskPlugin(mounts=["/"], space_threshold=85.0, max_failures=3, simulate=False)

        def fake_diagnoser(*, domain: str, **_kw) -> DiagnosisResult:
            if domain == "disk":
                return DiagnosisResult(issue_detected=True, issue_type="disk_journal_bloat", severity="critical")
            return DiagnosisResult(issue_detected=True, issue_type="service_crash", severity="critical")

        orch = MultiDomainOrchestrator(
            plugins=[systemd_plugin, disk_plugin],
            executor=exe,
            audit=audit,
            diagnoser=fake_diagnoser,
            cooldown=0.0,
            post_reset_sleep=0.0,
            shadow=True,
            correlation_window=0.0,
        )
        with (
            patch("subprocess.run", side_effect=host.run),
            patch.object(systemd_plugin, "collect_context", wraps=systemd_plugin.collect_context) as spy_sys,
        ):
            assert orch.run_once() == 0
            assert orch.run_once() == 0
            handled = orch.run_once()
            assert handled == 1
            assert spy_sys.call_count == 0

        records = _read_audit(audit_path)
        assert any(r["event"] == "shadow_action" and r["would_execute"] == "journal_vacuum" for r in records)
        assert any(r["event"] == "correlated_hold" and r["target"] == "nginx.service" for r in records)

    def test_disable_correlation_preserves_registration_order_without_holding(self):
        c_sys = HealthCandidate(domain="systemd", target="nginx.service", metrics={})
        c_disk = HealthCandidate(domain="disk", target="/", metrics={})
        correlator = EventCorrelator(
            window_sec=12.0,
            enabled_domains=("systemd", "disk"),
            enabled=False,
        )
        phase_a, phase_b = correlator.partition_and_prioritize([c_sys, c_disk], now=100.0)
        assert [s.candidate.domain for s in phase_a] == ["systemd", "disk"]
        assert phase_b == []

    def test_app_config_and_cli_wire_correlation_window_and_no_correlation(self, tmp_path):
        env_file = tmp_path / "corr.env"
        env_file.write_text("SYSADMIN_CORRELATION_WINDOW=15\n", encoding="utf-8")

        cfg = AppConfig.load(env_path=env_file, environ={})
        assert cfg.correlation_window == 15.0
        assert AppConfig.load(env_path=None, environ={}).correlation_window == DEFAULT_CORRELATION_WINDOW

        captured: dict = {}

        class FakeOrch:
            def __init__(self, plugins, executor, audit, **kwargs):
                captured["kwargs"] = kwargs

            def run_loop(self, max_cycles=0):
                pass

            def stop(self):
                pass

        with (
            patch("sysadmin.services.agent.configure_lm"),
            patch("sysadmin.services.orchestrator.MultiDomainOrchestrator", FakeOrch),
            patch.object(
                sys,
                "argv",
                [
                    "sysadmin",
                    "daemon",
                    "--domains",
                    "systemd,disk",
                    "--env-file",
                    str(env_file),
                    "--audit-path",
                    str(tmp_path / "audit.jsonl"),
                    "--correlation-window",
                    "14",
                    "--dry-run",
                    "--max-cycles",
                    "1",
                ],
            ),
        ):
            cli.main()
        assert captured["kwargs"]["runtime_config"].correlation_window == 14.0
        assert captured["kwargs"]["runtime_config"].enable_correlation is True

        with (
            patch("sysadmin.services.agent.configure_lm"),
            patch("sysadmin.services.orchestrator.MultiDomainOrchestrator", FakeOrch),
            patch.object(
                sys,
                "argv",
                [
                    "sysadmin",
                    "daemon",
                    "--domains",
                    "systemd,disk",
                    "--audit-path",
                    str(tmp_path / "audit.jsonl"),
                    "--no-correlation",
                    "--dry-run",
                    "--max-cycles",
                    "1",
                ],
            ),
        ):
            cli.main()
        assert captured["kwargs"]["runtime_config"].correlation_window == 0.0
        assert captured["kwargs"]["runtime_config"].enable_correlation is False


class TestP02RealPluginCorrelationAndCollectorErrors:
    def test_real_disk_and_systemd_plugins_keep_postgresql_held_across_ticks_3_to_6(self, tmp_path):
        audit_path = tmp_path / "audit.jsonl"
        audit = AuditLogger(str(audit_path), mode="enforce")
        exe = SecureExecutor(
            audit,
            dry_run=True,
            allowed_services=["postgresql.service"],
            automated=True,
        )

        host = _RealHostSim(disk_pct={"/": 95}, failed_services={"postgresql.service"})
        disk_plugin = DiskPlugin(mounts=["/"], space_threshold=85.0, max_failures=3, simulate=False)
        systemd_plugin = SystemdPlugin(
            allowed_services=["postgresql.service"], max_failures=3, simulate=False
        )

        def fake_diagnoser(*, domain: str, **_kw):
            if domain == "disk":
                return DiagnosisResult(issue_detected=True, issue_type="disk_journal_bloat", severity="critical")
            return DiagnosisResult(issue_detected=True, issue_type="service_crash", severity="critical")

        clock = [1000.0]
        orch = MultiDomainOrchestrator(
            plugins=[systemd_plugin, disk_plugin],
            executor=exe,
            audit=audit,
            diagnoser=fake_diagnoser,
            cooldown=0.0,
            post_reset_sleep=0.0,
            dry_run=True,
            correlation_window=0.0,
            clock=lambda: clock[0],
        )

        with patch("subprocess.run", side_effect=host.run):
            for _tick in range(1, 7):
                clock[0] += 10.0
                orch.run_once()

        records = _read_audit(audit_path)
        restarted_pg = [
            r for r in records if r["event"] == "action" and r["action"] == "service_restart"
        ]
        assert restarted_pg == [], "postgresql.service must remain held while disk:/ stays 95% full"
        assert any(r["event"] == "correlated_hold" and r["target"] == "postgresql.service" for r in records)
        assert ("disk", "/") in orch.correlator._active_roots

    def test_collector_errors_preserve_root_causes_holds_and_counters(self, tmp_path):
        audit_path = tmp_path / "audit.jsonl"
        audit = AuditLogger(str(audit_path), mode="enforce")
        exe = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"], automated=True)

        host = _RealHostSim(disk_pct={"/": 95, "/data": 40}, failed_services={"nginx.service"})
        disk_plugin = DiskPlugin(mounts=["/", "/data"], space_threshold=85.0, max_failures=2, simulate=False)
        systemd_plugin = SystemdPlugin(allowed_services=["nginx.service"], max_failures=2, simulate=False)

        clock = [2000.0]
        orch = MultiDomainOrchestrator(
            plugins=[systemd_plugin, disk_plugin],
            executor=exe,
            audit=audit,
            diagnoser=MagicMock(
                return_value=DiagnosisResult(issue_detected=True, issue_type="disk_journal_bloat", severity="critical")
            ),
            cooldown=0.0,
            post_reset_sleep=0.0,
            dry_run=True,
            correlation_window=0.0,
            clock=lambda: clock[0],
        )

        with patch("subprocess.run", side_effect=host.run):
            # Tick 1 & 2: disk:/ hits max_failures=2 and stays active; nginx.service is held
            orch.run_once()
            clock[0] += 10.0
            orch.run_once()
            assert ("disk", "/") in orch.correlator._active_roots
            assert ("systemd", "nginx.service") in orch.correlator._pending

            # Tick 3: transient df error on / AND systemctl rc=1 -> root cause, hold, and counters survive!
            host.disk_errors.add("/")
            host.systemd_error = True
            prev_systemd_count = systemd_plugin._failure_counts.get("nginx.service", 0)
            clock[0] += 10.0
            orch.run_once()

            assert ("disk", "/") in orch.correlator._active_roots
            assert ("systemd", "nginx.service") in orch.correlator._pending
            assert systemd_plugin._failure_counts.get("nginx.service", 0) == prev_systemd_count

            # Tick 4: /data df error must NOT block / recovery when / returns healthy
            host.disk_errors.discard("/")
            host.disk_pct["/"] = 40
            host.disk_errors.add("/data")
            host.systemd_error = False
            clock[0] += 10.0
            orch.run_once()
            assert ("disk", "/") not in orch.correlator._active_roots

    def test_wifi_collector_errors_do_not_trigger_false_wifi_reset(self):
        plugin = WiFiPlugin(iface="wlP9s9", max_failures=1, simulate=False)

        # 1. Unreadable operstate -> poll_ok=False, zero triggered candidates
        with (
            patch("sysadmin.plugins.monitor.Path.read_text", side_effect=OSError("ENODEV")),
            patch(
                "sysadmin.plugins.monitor.subprocess.run",
                return_value=subprocess.CompletedProcess(
                    ["iw"],
                    0,
                    stdout="signal: -50 dBm\nrx bitrate: 300 MBit/s\ntx bitrate: 300 MBit/s\n",
                    stderr="",
                ),
            ),
        ):
            res = plugin.check_health_detailed()
            assert res.poll_ok is False
            assert res.triggered_candidates == []
            assert res.anomalous_targets == set()
            assert res.failed_targets == {"wlP9s9"}
            assert plugin.monitor._consecutive_failures == 0

        # 2. iw timeout -> poll_ok=False, zero triggered candidates
        with (
            patch("sysadmin.plugins.monitor.Path.read_text", return_value="up\n"),
            patch(
                "sysadmin.plugins.monitor.subprocess.run",
                side_effect=subprocess.TimeoutExpired(["iw"], 5),
            ),
        ):
            res2 = plugin.check_health_detailed()
            assert res2.poll_ok is False
            assert res2.triggered_candidates == []
            assert res2.failed_targets == {"wlP9s9"}
            assert plugin.monitor._consecutive_failures == 0

    def test_wifi_down_interface_triggers_anomaly_when_iw_exits_nonzero_and_normalizes_iface(self):
        plugin = WiFiPlugin(iface="  wlP9s9  ", max_failures=1, simulate=False)
        assert plugin.iface == "wlP9s9"

        # 1. Interface is down and `iw dev wlP9s9 link` exits non-zero ("Network is down (-100)")
        #    -> poll_ok MUST remain True so interface_down anomaly is detected and triggered!
        with (
            patch("sysadmin.plugins.monitor.Path.read_text", return_value="down\n"),
            patch(
                "sysadmin.plugins.monitor.subprocess.run",
                return_value=subprocess.CompletedProcess(
                    ["iw"],
                    156,
                    stdout="",
                    stderr="command failed: Network is down (-100)\n",
                ),
            ),
        ):
            res_down = plugin.check_health_detailed()
            assert res_down.poll_ok is True
            assert res_down.failed_targets == set()
            assert res_down.anomalous_targets == {"wlP9s9"}
            assert len(res_down.triggered_candidates) == 1
            cand = res_down.triggered_candidates[0]
            assert cand.target == "wlP9s9"
            assert cand.metrics["state"] == "down"

        # 2. Interface is dormant and `iw` times out -> still detects non-up state anomaly
        plugin.reset_target("wlP9s9")
        with (
            patch("sysadmin.plugins.monitor.Path.read_text", return_value="dormant\n"),
            patch(
                "sysadmin.plugins.monitor.subprocess.run",
                side_effect=subprocess.TimeoutExpired(["iw"], 5),
            ),
        ):
            res_dormant = plugin.check_health_detailed()
            assert res_dormant.poll_ok is True
            assert res_dormant.anomalous_targets == {"wlP9s9"}
            assert len(res_dormant.triggered_candidates) == 1

        # 3. Interface is up and `iw` exits non-zero -> collector error (poll_ok=False), normalized failed_targets
        plugin.reset_target("wlP9s9")
        with (
            patch("sysadmin.plugins.monitor.Path.read_text", return_value="up\n"),
            patch(
                "sysadmin.plugins.monitor.subprocess.run",
                return_value=subprocess.CompletedProcess(["iw"], 1, stdout="", stderr="iw error"),
            ),
        ):
            res_up_err = plugin.check_health_detailed()
            assert res_up_err.poll_ok is False
            assert res_up_err.triggered_candidates == []
            assert res_up_err.failed_targets == {"wlP9s9"}
