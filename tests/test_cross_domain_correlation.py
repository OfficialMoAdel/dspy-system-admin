"""Tests for P3-2: Cross-Domain Event Correlation (aggregation window, causal priority, root-cause holding)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sysadmin import cli
from sysadmin.clients.executor import SecureExecutor
from sysadmin.config import AppConfig
from sysadmin.plugins.base import DomainPlugin, HealthCandidate, IncidentEvent, PluginVerification
from sysadmin.services.correlation import DEFAULT_CORRELATION_WINDOW, EventCorrelator
from sysadmin.services.incidents import query_incidents
from sysadmin.services.orchestrator import MultiDomainOrchestrator
from sysadmin.services.report import format_report, generate_report
from sysadmin.services.signatures import DiagnosisResult
from sysadmin.storage.audit import AuditLogger
from sysadmin.storage.state import StateStore


class _ControllablePlugin(DomainPlugin):
    """Test plugin with controllable health/verification state and lazy-collection counters."""

    def __init__(
        self,
        domain: str,
        target: str,
        *,
        tiers: tuple[str, ...],
        actions: tuple[str, ...],
        unhealthy: bool = True,
        verify_recovered: bool = True,
        metrics: dict | None = None,
        logs: str = "sample log",
    ):
        self.name = domain
        self.target = target
        self.known_issues = f"{domain}_issues"
        self.remediation_tiers = tiers
        self.allowed_action_names = actions
        self.unhealthy = unhealthy
        self.verify_recovered = verify_recovered
        self.metrics = metrics or (
            {"mount": target, "space_pct": 96.0, "inode_pct": 20.0}
            if domain == "disk"
            else {"unit": target, "active_state": "failed"}
        )
        self.logs = logs
        self.collect_calls = 0
        self.reset_calls = 0

    def check_health(self) -> list[HealthCandidate]:
        if not self.unhealthy:
            return []
        return [
            HealthCandidate(
                domain=self.name,
                target=self.target,
                metrics=dict(self.metrics),
                auto_remediate_allowed=True,
            )
        ]

    def collect_context(self, candidate: HealthCandidate) -> IncidentEvent:
        self.collect_calls += 1
        return IncidentEvent(
            domain=candidate.domain,
            target=candidate.target,
            metrics=dict(candidate.metrics),
            recent_logs=self.logs,
            auto_remediate_allowed=candidate.auto_remediate_allowed,
        )

    def poll(self) -> list[IncidentEvent]:
        return [self.collect_context(c) for c in self.check_health()]

    def verify(self, target: str) -> PluginVerification:
        if self.verify_recovered:
            self.unhealthy = False
        return PluginVerification(recovered=self.verify_recovered, details={"target": target})

    def reset_target(self, target: str) -> None:
        self.reset_calls += 1


def _read_audit(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class TestCrossDomainCausalPriorityAndHolding:
    def test_simultaneous_disk_remediated_before_systemd_even_when_systemd_registered_first(self, tmp_path):
        audit_path = tmp_path / "audit.jsonl"
        audit = AuditLogger(str(audit_path), mode="dry_run")
        exe = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"], automated=True)

        # Register systemd FIRST (matching production DEFAULT_DOMAINS=["systemd", "disk"])
        systemd_plugin = _ControllablePlugin(
            "systemd",
            "nginx.service",
            tiers=("service_restart",),
            actions=("service_restart",),
            unhealthy=True,
            verify_recovered=True,
        )
        disk_plugin = _ControllablePlugin(
            "disk",
            "/",
            tiers=("journal_vacuum", "pkg_cache_clean"),
            actions=("journal_vacuum", "pkg_cache_clean"),
            unhealthy=True,
            verify_recovered=True,
        )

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

        handled = orch.run_once()
        assert handled == 2
        # Causal order strictly enforced: disk:/ BEFORE systemd:nginx.service
        assert call_order == ["disk:/", "systemd:nginx.service"]

        records = _read_audit(audit_path)
        actions = [r for r in records if r["event"] == "action"]
        assert [(a["domain"], a["action"]) for a in actions] == [
            ("disk", "journal_vacuum"),
            ("systemd", "service_restart"),
        ]
        # Both decisions share the exact same correlation_id
        decisions = [r for r in records if r["event"] == "decision"]
        assert len(decisions) == 2
        assert decisions[0].get("correlation_id") is not None
        assert decisions[0]["correlation_id"] == decisions[1]["correlation_id"]

    def test_holds_systemd_while_root_cause_disk_escalates_and_releases_after_disk_recovers(self, tmp_path):
        audit_path = tmp_path / "audit.jsonl"
        audit = AuditLogger(str(audit_path), mode="enforce")
        exe = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"], automated=True)

        systemd_plugin = _ControllablePlugin(
            "systemd",
            "nginx.service",
            tiers=("service_restart",),
            actions=("service_restart",),
            unhealthy=True,
            verify_recovered=True,
        )
        disk_plugin = _ControllablePlugin(
            "disk",
            "/",
            tiers=("journal_vacuum", "pkg_cache_clean"),
            actions=("journal_vacuum", "pkg_cache_clean"),
            unhealthy=True,
            verify_recovered=False,
        )

        def fake_diagnoser(*, domain: str, **_kw) -> DiagnosisResult:
            if domain == "disk":
                # Escalate-only root cause -> disk remains active & halted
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

        with patch("sysadmin.clients.notifier.EscalationNotifier.send_detailed") as mock_alert:
            mock_alert.return_value = SimpleNamespace(notified=True, webhook_notified=True, desktop_notified=False)

            # Tick 1: disk escalates -> nginx.service is HELD (no collect_context, no restart!)
            handled1 = orch.run_once()
            assert handled1 == 1
            assert systemd_plugin.collect_calls == 0
            assert systemd_plugin.reset_calls == 0

            records1 = _read_audit(audit_path)
            holds1 = [r for r in records1 if r["event"] == "correlated_hold"]
            assert len(holds1) == 1
            assert holds1[0]["domain"] == "systemd"
            assert holds1[0]["target"] == "nginx.service"
            assert holds1[0]["held_by"] == ["disk:/"]
            disk_esc = next(r for r in records1 if r["event"] == "escalation")
            assert holds1[0]["correlation_id"] == disk_esc["correlation_id"]

            # Tick 2 (10s later): disk still unhealthy/halted -> nginx stays HELD without audit spam
            clock[0] += 10.0
            handled2 = orch.run_once()
            assert handled2 == 0
            assert systemd_plugin.collect_calls == 0
            holds2 = [r for r in _read_audit(audit_path) if r["event"] == "correlated_hold"]
            assert len(holds2) == 1  # rate-limited (no duplicate hold spam)

            # Tick 3: operator frees disk space -> disk becomes healthy -> halt clears -> nginx released & restarts!
            clock[0] += 10.0
            disk_plugin.unhealthy = False
            disk_plugin.verify_recovered = True
            handled3 = orch.run_once()
            assert handled3 == 1
            assert systemd_plugin.collect_calls == 1

        records_final = _read_audit(audit_path)
        actions = [r for r in records_final if r["event"] == "action"]
        assert len(actions) == 1
        assert actions[0]["domain"] == "systemd"
        assert actions[0]["action"] == "service_restart"

        # Verify report.py & incidents.py handle correlated_hold and correlation_id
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

        # Run 1: disk:/ escalates and persists halt into state.json
        audit1 = AuditLogger(str(audit_path), mode="enforce")
        exe1 = SecureExecutor(audit1, dry_run=True, allowed_services=["nginx.service"], automated=True)
        disk1 = _ControllablePlugin(
            "disk", "/", tiers=("journal_vacuum",), actions=("journal_vacuum",), unhealthy=True, verify_recovered=False
        )
        systemd1 = _ControllablePlugin(
            "systemd", "nginx.service", tiers=("service_restart",), actions=("service_restart",), unhealthy=False
        )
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
        with patch("sysadmin.clients.notifier.EscalationNotifier.send_detailed") as mock_alert:
            mock_alert.return_value = SimpleNamespace(notified=True, webhook_notified=True, desktop_notified=False)
            orch1.run_once()

        # Run 2 (simulated daemon restart): nginx fails while disk:/ is still halted in state.json
        clock[0] += 30.0
        audit2 = AuditLogger(str(audit_path), mode="enforce")
        exe2 = SecureExecutor(audit2, dry_run=True, allowed_services=["nginx.service"], automated=True)
        disk2 = _ControllablePlugin(
            "disk", "/", tiers=("journal_vacuum",), actions=("journal_vacuum",), unhealthy=True, verify_recovered=False
        )
        systemd2 = _ControllablePlugin(
            "systemd", "nginx.service", tiers=("service_restart",), actions=("service_restart",), unhealthy=True
        )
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
        handled = orch2.run_once()
        assert handled == 0
        assert systemd2.collect_calls == 0
        holds = [r for r in _read_audit(audit_path) if r["event"] == "correlated_hold"]
        assert len(holds) == 1
        assert holds[0]["held_by"] == ["disk:/"]


class TestAggregationWindow:
    def test_staggered_disk_alert_within_window_preempts_buffered_systemd_restart(self, tmp_path):
        audit_path = tmp_path / "audit.jsonl"
        audit = AuditLogger(str(audit_path), mode="enforce")
        exe = SecureExecutor(audit, dry_run=True, allowed_services=["postgresql.service"], automated=True)

        systemd_plugin = _ControllablePlugin(
            "systemd",
            "postgresql.service",
            tiers=("service_restart",),
            actions=("service_restart",),
            unhealthy=True,
            verify_recovered=True,
        )
        disk_plugin = _ControllablePlugin(
            "disk",
            "/var",
            tiers=("journal_vacuum",),
            actions=("journal_vacuum",),
            unhealthy=False,  # Quiet on tick 1; fires 5s later!
            verify_recovered=False,
        )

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

        with patch("sysadmin.clients.notifier.EscalationNotifier.send_detailed") as mock_alert:
            mock_alert.return_value = SimpleNamespace(notified=True, webhook_notified=True, desktop_notified=False)

            # t=5000: postgresql fails, disk quiet -> buffered inside 12s window
            assert orch.run_once() == 0
            assert orch.correlator.pending_count == 1
            assert systemd_plugin.collect_calls == 0

            # t=5005 (within 12s window): disk:/var fires and escalates -> postgresql transitions to HELD!
            clock[0] = 5005.0
            disk_plugin.unhealthy = True
            assert orch.run_once() == 1
            assert systemd_plugin.collect_calls == 0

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

        systemd_plugin = _ControllablePlugin(
            "systemd", "nginx.service", tiers=("service_restart",), actions=("service_restart",), unhealthy=True
        )
        disk_plugin = _ControllablePlugin(
            "disk", "/", tiers=("journal_vacuum",), actions=("journal_vacuum",), unhealthy=False
        )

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

        # t=6000 -> buffered
        assert orch.run_once() == 0
        # t=6008 (8s < 12s) -> still buffered
        clock[0] = 6008.0
        assert orch.run_once() == 0
        assert systemd_plugin.collect_calls == 0

        # t=6012 (12s >= 12s) -> flushed and restarted normally
        clock[0] = 6012.0
        assert orch.run_once() == 1
        assert systemd_plugin.collect_calls == 1
        assert orch.correlator.pending_count == 0

    def test_buffered_systemd_drops_silently_if_service_self_recovers_before_window_expires(self, tmp_path):
        audit_path = tmp_path / "audit.jsonl"
        audit = AuditLogger(str(audit_path), mode="dry_run")
        exe = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"], automated=True)

        systemd_plugin = _ControllablePlugin(
            "systemd", "nginx.service", tiers=("service_restart",), actions=("service_restart",), unhealthy=True
        )
        disk_plugin = _ControllablePlugin(
            "disk", "/", tiers=("journal_vacuum",), actions=("journal_vacuum",), unhealthy=False
        )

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

        assert orch.run_once() == 0
        assert orch.correlator.pending_count == 1

        # Service recovers on its own at t=7005 -> pending entry cleared, zero actions
        clock[0] = 7005.0
        systemd_plugin.unhealthy = False
        assert orch.run_once() == 0
        assert orch.correlator.pending_count == 0
        assert systemd_plugin.collect_calls == 0

    def test_single_domain_systemd_never_buffers_even_with_positive_correlation_window(self, tmp_path):
        audit_path = tmp_path / "audit.jsonl"
        audit = AuditLogger(str(audit_path), mode="dry_run")
        exe = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"], automated=True)
        systemd_plugin = _ControllablePlugin(
            "systemd", "nginx.service", tiers=("service_restart",), actions=("service_restart",), unhealthy=True
        )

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
        # Executes immediately on first tick without waiting 15s
        assert orch.run_once() == 1
        assert systemd_plugin.collect_calls == 1


class TestShadowModeAndConfigCliCorrelation:
    def test_shadow_mode_holds_systemd_when_disk_would_remediate(self, tmp_path):
        audit_path = tmp_path / "shadow.jsonl"
        audit = AuditLogger(str(audit_path), mode="shadow")
        exe = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"], automated=True)

        systemd_plugin = _ControllablePlugin(
            "systemd", "nginx.service", tiers=("service_restart",), actions=("service_restart",), unhealthy=True
        )
        disk_plugin = _ControllablePlugin(
            "disk", "/", tiers=("journal_vacuum",), actions=("journal_vacuum",), unhealthy=True
        )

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
        handled = orch.run_once()
        assert handled == 1
        assert systemd_plugin.collect_calls == 0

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
        assert captured["kwargs"]["correlation_window"] == 14.0
        assert captured["kwargs"]["enable_correlation"] is True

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
        assert captured["kwargs"]["correlation_window"] == 0.0
        assert captured["kwargs"]["enable_correlation"] is False
