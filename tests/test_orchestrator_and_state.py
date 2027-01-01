"""Tests for MultiDomainOrchestrator, AuditLogger, escalation, persistent state, shadow mode, LLM resilience, and forensics."""
from __future__ import annotations

import errno
import io
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from sysadmin import cli
from sysadmin.clients.executor import SecureExecutor
from sysadmin.plugins import DiskPlugin, SystemdPlugin
from sysadmin.plugins.base import DomainPlugin, HealthCandidate, IncidentEvent, PluginVerification
from sysadmin.services.audit_dataset import audit_to_dspy_examples, extract_verified_incidents
from sysadmin.services.escalation import (
    RemediationTracker,
    send_escalation_alert,
    send_escalation_alert_detailed,
    validate_webhook_url,
)
from sysadmin.services.orchestrator import MultiDomainOrchestrator
from sysadmin.services.report import format_report, generate_report
from sysadmin.services.signatures import ActionDecision, DiagnosisResult
from sysadmin.storage.audit import AuditLogger
from sysadmin.storage.forensics import ForensicCollector
from sysadmin.storage.state import StateStore, parse_target_key


class TestRemediationTracker:
    def test_promotes_tier_on_repeated_failed_action(self):
        tracker = RemediationTracker(window_seconds=1800, max_attempts=3)
        t = 100.0
        assert tracker.resolve_action("wifi_reset", now=t) == "wifi_reset"
        tracker.record("wifi_reset", executed=True, recovered=False, now=t)

        # Second attempt with same proposed action promotes to Tier 2
        assert tracker.resolve_action("wifi_reset", now=t + 10) == "nmcli_reconnect"
        tracker.record("nmcli_reconnect", executed=True, recovered=False, now=t + 10)

        # Third attempt promotes to Tier 3
        assert tracker.resolve_action("nmcli_reconnect", now=t + 20) == "driver_reload"
        tracker.record("driver_reload", executed=True, recovered=False, now=t + 20)

        # Exhausted max_attempts -> escalate
        assert tracker.should_escalate(now=t + 25) is True
        assert tracker.resolve_action("driver_reload", now=t + 25) == "escalate"

    def test_recovery_clears_attempt_history(self):
        tracker = RemediationTracker(window_seconds=1800, max_attempts=3)
        tracker.record("wifi_reset", executed=True, recovered=False, now=100.0)
        assert len(tracker.failed_attempts(now=105.0)) == 1
        tracker.record("nmcli_reconnect", executed=True, recovered=True, now=110.0)
        assert len(tracker.failed_attempts(now=115.0)) == 0
        assert "first attempt" in tracker.summary(now=115.0)

    def test_escalation_cooldown_expires(self):
        tracker = RemediationTracker(escalation_cooldown=60)
        tracker.mark_escalated(now=100.0)
        assert tracker.is_escalated(now=130.0) is True
        assert tracker.escalation_remaining(now=130.0) == 30
        assert tracker.is_escalated(now=161.0) is False

    def test_dry_run_alert_succeeds(self):
        assert send_escalation_alert("wlP9s9", "3 failures", dry_run=True) is True


class _StubPlugin(DomainPlugin):
    name = "systemd"
    known_issues = "stub"
    remediation_tiers = ("service_restart",)
    allowed_action_names = ("service_restart",)

    def __init__(self, domain_name: str = "systemd", tiers: tuple[str, ...] = ("service_restart",)):
        self.name = domain_name
        self.remediation_tiers = tiers
        self.allowed_action_names = tiers
        self.reset_calls: list[str] = []
        self.verify_result = PluginVerification(recovered=True, details={"ok": True})

    def poll(self) -> list[IncidentEvent]:
        return []

    def verify(self, target: str) -> PluginVerification:
        return self.verify_result

    def reset_target(self, target: str) -> None:
        self.reset_calls.append(target)


class TestAuditLoggerHardening:
    def test_enospc_does_not_crash_disk_plugin_journal_vacuum(self, tmp_path, monkeypatch):
        audit_file = tmp_path / "audit.jsonl"
        audit = AuditLogger(str(audit_file))

        def fail_enospc(*_args, **_kwargs):
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(Path, "open", fail_enospc)
        if os.name != "nt":
            monkeypatch.setattr(os, "open", fail_enospc)

        disk_plugin = _StubPlugin(domain_name="disk", tiers=("journal_vacuum", "pkg_cache_clean"))
        disk_plugin.verify_result = PluginVerification(recovered=True, details={"space_pct": 62.0})
        executor = SecureExecutor(audit, dry_run=True, automated=True)
        executed_actions: list[tuple[str, str]] = []
        orig_exec = executor.execute_detailed

        def spy_exec(action, target, reason="", **kw):
            executed_actions.append((action, target))
            return orig_exec(action, target, reason, **kw)

        executor.execute_detailed = spy_exec  # type: ignore[method-assign]

        def fake_domain_agent(**_kw):
            return (
                DiagnosisResult(issue_detected=True, issue_type="disk_journal_bloat", severity="critical"),
                ActionDecision(action="journal_vacuum", confidence=0.95),
                "Journald exceeded cap",
            )

        orch = MultiDomainOrchestrator(
            plugins=[disk_plugin],
            executor=executor,
            audit=audit,
            domain_agent=fake_domain_agent,  # type: ignore[arg-type]
            post_reset_sleep=0.0,
            dry_run=True,
        )
        event = IncidentEvent(
            domain="disk",
            target="/",
            metrics={"mount": "/", "space_pct": 100.0},
            recent_logs="journalctl --disk-usage: 3.2G",
            auto_remediate_allowed=True,
        )
        # Must NOT raise OSError(ENOSPC) and must still execute journal_vacuum
        orch.handle_event(event)
        assert executed_actions == [("journal_vacuum", "/")]
        assert disk_plugin.reset_calls == ["/"]

    def test_audit_write_does_not_mutate_caller_dict(self, tmp_path):
        audit = AuditLogger(str(tmp_path / "audit.jsonl"))
        caller_record = {"event": "custom", "value": 42}
        assert audit._write(caller_record) is True
        assert "ts" not in caller_record

    def test_audit_posix_sets_0600_permissions(self, tmp_path, monkeypatch):
        audit = AuditLogger(str(tmp_path / "audit.jsonl"))
        open_calls: list[tuple] = []
        chmod_calls: list[tuple] = []

        def fake_os_open(path, flags, mode):
            open_calls.append((path, flags, mode))
            return 99

        def fake_os_fdopen(fd, mode, encoding="utf-8"):
            return io.StringIO()

        def fake_chmod(path, mode):
            chmod_calls.append((str(path), mode))

        monkeypatch.setattr("sysadmin.storage.audit.os.name", "posix")
        monkeypatch.setattr("sysadmin.storage.audit.os.open", fake_os_open)
        monkeypatch.setattr("sysadmin.storage.audit.os.fdopen", fake_os_fdopen)
        monkeypatch.setattr("sysadmin.storage.audit.os.chmod", fake_chmod)

        assert audit._write({"event": "perm_check"}) is True
        assert open_calls and open_calls[0][2] == 0o600
        assert chmod_calls == [(str(audit.path), 0o600)]


class TestOrchestratorSafetyGatesAndLowConfidenceLoop:
    def test_unlisted_service_with_action_none_still_escalates(self, tmp_path):
        audit = AuditLogger(str(tmp_path / "audit.jsonl"))
        plugin = _StubPlugin(domain_name="systemd", tiers=("service_restart",))
        executor = SecureExecutor(audit, dry_run=True, automated=True)

        def fake_agent(**_kw):
            return (
                DiagnosisResult(issue_detected=True, issue_type="service_crash", severity="critical"),
                ActionDecision(action="none", confidence=0.9),
                "Service is monitor-only",
            )

        orch = MultiDomainOrchestrator(
            plugins=[plugin],
            executor=executor,
            audit=audit,
            domain_agent=fake_agent,  # type: ignore[arg-type]
            post_reset_sleep=0.0,
            dry_run=True,
        )
        orch.handle_event(
            IncidentEvent(
                domain="systemd",
                target="sshd.service",
                metrics={"unit": "sshd.service", "active_state": "failed"},
                recent_logs="sshd crashed",
                auto_remediate_allowed=False,
            )
        )
        records = [json.loads(line) for line in (tmp_path / "audit.jsonl").read_text().splitlines()]
        esc = [r for r in records if r["event"] == "escalation"]
        assert len(esc) == 1
        assert esc[0]["target"] == "sshd.service"
        assert "Monitor Only" in esc[0]["reason"]

    def test_disk_data_growth_with_action_none_still_escalates(self, tmp_path):
        audit = AuditLogger(str(tmp_path / "audit.jsonl"))
        plugin = _StubPlugin(domain_name="disk", tiers=("journal_vacuum", "pkg_cache_clean"))
        executor = SecureExecutor(audit, dry_run=True, automated=True)

        def fake_agent(**_kw):
            return (
                DiagnosisResult(issue_detected=True, issue_type="disk_data_growth", severity="critical"),
                ActionDecision(action="none", confidence=0.85),
                "Database volume growing",
            )

        orch = MultiDomainOrchestrator(
            plugins=[plugin],
            executor=executor,
            audit=audit,
            domain_agent=fake_agent,  # type: ignore[arg-type]
            post_reset_sleep=0.0,
            dry_run=True,
        )
        orch.handle_event(
            IncidentEvent(
                domain="disk",
                target="/",
                metrics={"mount": "/", "space_pct": 94.0},
                recent_logs="/var/lib/postgresql 45G",
                auto_remediate_allowed=True,
            )
        )
        records = [json.loads(line) for line in (tmp_path / "audit.jsonl").read_text().splitlines()]
        esc = [r for r in records if r["event"] == "escalation"]
        assert len(esc) == 1
        assert "disk_data_growth" in esc[0]["reason"]
        assert [r for r in records if r["event"] == "action"] == []

    def test_repeated_low_confidence_applies_cooldown_and_escalates(self, tmp_path):
        audit = AuditLogger(str(tmp_path / "audit.jsonl"))
        plugin = _StubPlugin(domain_name="systemd", tiers=("service_restart",))
        executor = SecureExecutor(audit, dry_run=True, automated=True)
        calls = 0

        def fake_agent(**_kw):
            nonlocal calls
            calls += 1
            return (
                DiagnosisResult(issue_detected=True, issue_type="service_crash", severity="warning"),
                ActionDecision(action="service_restart", confidence=0.4),
                "Uncertain root cause",
            )

        event = IncidentEvent(
            domain="systemd",
            target="nginx.service",
            metrics={"unit": "nginx.service"},
            recent_logs="ambiguous error",
            auto_remediate_allowed=True,
        )

        # First verify cooldown blocks immediate back-to-back LLM calls
        orch_cd = MultiDomainOrchestrator(
            plugins=[plugin],
            executor=executor,
            audit=audit,
            domain_agent=fake_agent,  # type: ignore[arg-type]
            cooldown=300.0,
            max_escalation_attempts=2,
            post_reset_sleep=0.0,
            dry_run=True,
        )
        orch_cd.handle_event(event)
        orch_cd.handle_event(event)
        assert calls == 1

        # With cooldown=0, repeated low-confidence diagnoses escalate after max_escalation_attempts
        calls = 0
        orch_esc = MultiDomainOrchestrator(
            plugins=[plugin],
            executor=executor,
            audit=audit,
            domain_agent=fake_agent,  # type: ignore[arg-type]
            cooldown=0.0,
            max_escalation_attempts=2,
            post_reset_sleep=0.0,
            dry_run=True,
        )
        orch_esc.handle_event(event)
        orch_esc.handle_event(event)
        orch_esc.handle_event(event)  # Halted by escalation
        assert calls == 2
        records = [json.loads(line) for line in (tmp_path / "audit.jsonl").read_text().splitlines()]
        esc = [r for r in records if r["event"] == "escalation"]
        assert len(esc) == 1
        assert "low-confidence" in esc[0]["reason"]


class TestEscalationAlertAndWebhookValidation:
    def test_nonzero_notify_send_without_webhook_returns_false(self):
        failed_proc = subprocess.CompletedProcess(["notify-send"], 1, stdout=b"", stderr=b"no display")
        with patch("sysadmin.clients.notifier.subprocess.run", return_value=failed_proc):
            res = send_escalation_alert_detailed("wlP9s9", "3 failures", webhook_url="", dry_run=False)
            ok = send_escalation_alert("wlP9s9", "3 failures", webhook_url="", dry_run=False)
        assert res.notified is False
        assert res.webhook_notified is False
        assert res.desktop_notified is False
        assert ok is False

    @pytest.mark.parametrize(
        "bad_url",
        ["file:///etc/passwd", "ftp://example.com/hook", "javascript:alert(1)", "http://", "not-a-url"],
    )
    def test_invalid_webhook_schemes_rejected_without_urlopen(self, bad_url):
        assert validate_webhook_url(bad_url) is False
        with (
            patch("sysadmin.shared.http._open_http") as mock_open,
            patch("sysadmin.clients.notifier.subprocess.run", side_effect=FileNotFoundError),
        ):
            res = send_escalation_alert_detailed("wlP9s9", "test", webhook_url=bad_url, dry_run=False)
        mock_open.assert_not_called()
        assert res.webhook_notified is False
        assert res.notified is False

    def test_valid_https_webhook_sets_webhook_notified_and_audit_fields(self, tmp_path):
        class _FakeResp:
            status = 204

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

        with (
            patch("sysadmin.shared.http._open_http", return_value=_FakeResp()),
            patch("sysadmin.clients.notifier.subprocess.run", return_value=SimpleNamespace(returncode=1)),
        ):
            res = send_escalation_alert_detailed(
                "nginx.service",
                "restart failed",
                webhook_url="https://hooks.example.test/sysadmin",
                dry_run=False,
                domain="systemd",
            )
        assert res.notified is True
        assert res.webhook_notified is True
        assert res.desktop_notified is False

        audit = AuditLogger(str(tmp_path / "audit.jsonl"))
        audit.log_escalation(
            iface="nginx.service",
            reason="restart failed",
            attempts=[],
            notified=res.notified,
            domain="systemd",
            webhook_notified=res.webhook_notified,
            desktop_notified=res.desktop_notified,
        )
        rec = json.loads((tmp_path / "audit.jsonl").read_text(encoding="utf-8").splitlines()[0])
        assert rec["notified"] is True
        assert rec["webhook_notified"] is True
        assert rec["desktop_notified"] is False


class TestMultiDomainOrchestrator:
    def test_hybrid_systemd_remediates_whitelisted_and_hard_gates_unlisted(self, tmp_path):
        audit_file = tmp_path / "audit.jsonl"
        audit = AuditLogger(str(audit_file))
        executor = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"])

        scenarios = [
            {
                "failed": [
                    {"unit": "nginx.service", "result": "exit-code", "logs": "worker segfault"},
                    {"unit": "sshd.service", "result": "exit-code", "logs": "bad config"},
                ]
            }
        ]
        plugin = SystemdPlugin(
            allowed_services=["nginx.service"],
            max_failures=1,
            simulate=True,
            simulated_scenarios=scenarios,
        )

        # Even if LLM mistakenly proposes service_restart for sshd.service, orchestrator MUST hard-gate to escalate
        fake_domain_agent = MagicMock(
            side_effect=[
                (
                    DiagnosisResult(issue_detected=True, issue_type="service_crash", severity="critical"),
                    ActionDecision(action="service_restart", confidence=0.95),
                    "Worker crashed; restart whitelisted nginx.service",
                ),
                (
                    DiagnosisResult(issue_detected=True, issue_type="service_config_error", severity="critical"),
                    ActionDecision(action="service_restart", confidence=0.95),
                    "Bad sshd_config line 42",
                ),
            ]
        )

        orch = MultiDomainOrchestrator(
            plugins=[plugin],
            executor=executor,
            audit=audit,
            domain_agent=fake_domain_agent,
            interval=0.0,
            cooldown=0.0,
            post_reset_sleep=0.0,
            dry_run=True,
        )
        handled = orch.run_once()
        assert handled == 2

        records = [json.loads(line) for line in audit_file.read_text(encoding="utf-8").splitlines()]
        intents = [r for r in records if r["event"] == "intent"]
        escalations = [r for r in records if r["event"] == "escalation"]
        verifications = [r for r in records if r["event"] == "verification"]

        # Only nginx.service was executed and verified
        assert len(intents) == 1
        assert intents[0]["params"] == {"service": "nginx.service"}
        assert len(verifications) == 1
        assert verifications[0]["target"] == "nginx.service"
        assert verifications[0]["recovered"] is True

        # sshd.service was diagnosed and escalated without any systemctl execution
        assert len(escalations) == 1
        assert escalations[0]["target"] == "sshd.service"
        assert "Hybrid Policy" in escalations[0]["reason"]

    def test_disk_journal_bloat_executes_vacuum_and_verifies(self, tmp_path):
        audit_file = tmp_path / "disk_audit.jsonl"
        audit = AuditLogger(str(audit_file))
        executor = SecureExecutor(audit, dry_run=True)

        plugin = DiskPlugin(
            space_threshold=85.0,
            max_failures=1,
            simulate=True,
            simulated_samples=[
                {"mount": "/", "space_pct": 92.0, "inode_pct": 22.0, "logs": "4.8G /var/log/journal"}
            ],
        )
        fake_domain_agent = MagicMock(
            return_value=(
                DiagnosisResult(issue_detected=True, issue_type="disk_journal_bloat", severity="critical"),
                ActionDecision(action="journal_vacuum", confidence=0.92),
                "Journal logs consuming 4.8G on /",
            )
        )
        orch = MultiDomainOrchestrator(
            plugins=[plugin],
            executor=executor,
            audit=audit,
            domain_agent=fake_domain_agent,
            interval=0.0,
            cooldown=0.0,
            post_reset_sleep=0.0,
            dry_run=True,
        )
        assert orch.run_once() == 1

        records = [json.loads(line) for line in audit_file.read_text(encoding="utf-8").splitlines()]
        intents = [r for r in records if r["event"] == "intent"]
        verifications = [r for r in records if r["event"] == "verification"]
        assert len(intents) == 1
        assert intents[0]["action"] == "journal_vacuum"
        assert verifications[0]["domain"] == "disk"
        assert verifications[0]["recovered"] is True

    def test_disk_data_growth_forces_escalation_without_vacuum(self, tmp_path):
        audit_file = tmp_path / "disk_data_audit.jsonl"
        audit = AuditLogger(str(audit_file))
        executor = SecureExecutor(audit, dry_run=True)

        plugin = DiskPlugin(
            space_threshold=85.0,
            max_failures=1,
            simulate=True,
            simulated_samples=[
                {"mount": "/", "space_pct": 93.0, "inode_pct": 28.0, "logs": "42G /var/lib/postgresql/16/main"}
            ],
        )
        fake_domain_agent = MagicMock(
            return_value=(
                DiagnosisResult(issue_detected=True, issue_type="disk_data_growth", severity="critical"),
                ActionDecision(action="journal_vacuum", confidence=0.90),
                "PostgreSQL data directory driving disk usage",
            )
        )
        orch = MultiDomainOrchestrator(
            plugins=[plugin],
            executor=executor,
            audit=audit,
            domain_agent=fake_domain_agent,
            interval=0.0,
            cooldown=0.0,
            post_reset_sleep=0.0,
            dry_run=True,
        )
        assert orch.run_once() == 1

        records = [json.loads(line) for line in audit_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        intents = [r for r in records if r["event"] == "intent"]
        escalations = [r for r in records if r["event"] == "escalation"]
        assert len(intents) == 0
        assert len(escalations) == 1
        assert escalations[0]["target"] == "/"
        assert "Issue Policy - disk_data_growth" in escalations[0]["reason"]

    def test_whitelisted_service_config_error_forces_escalation(self, tmp_path):
        audit_file = tmp_path / "nginx_cfg_audit.jsonl"
        audit = AuditLogger(str(audit_file))
        executor = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"])

        plugin = SystemdPlugin(
            allowed_services=["nginx.service"],
            max_failures=1,
            simulate=True,
            simulated_scenarios=[
                {"failed": [{"unit": "nginx.service", "result": "exit-code", "logs": "nginx.conf syntax error"}]}
            ],
        )
        fake_domain_agent = MagicMock(
            return_value=(
                DiagnosisResult(issue_detected=True, issue_type="service_config_error", severity="critical"),
                ActionDecision(action="service_restart", confidence=0.95),
                "Invalid nginx.conf directive",
            )
        )
        orch = MultiDomainOrchestrator(
            plugins=[plugin],
            executor=executor,
            audit=audit,
            domain_agent=fake_domain_agent,
            interval=0.0,
            cooldown=0.0,
            post_reset_sleep=0.0,
            dry_run=True,
        )
        assert orch.run_once() == 1

        records = [json.loads(line) for line in audit_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        intents = [r for r in records if r["event"] == "intent"]
        escalations = [r for r in records if r["event"] == "escalation"]
        assert len(intents) == 0
        assert len(escalations) == 1
        assert escalations[0]["target"] == "nginx.service"
        assert "Issue Policy - service_config_error" in escalations[0]["reason"]


class _RaisingPlugin(DomainPlugin):
    name = "broken"
    known_issues = "broken"
    remediation_tiers = ()
    allowed_action_names = ()

    def poll(self) -> list[IncidentEvent]:
        raise RuntimeError("boom during poll")

    def verify(self, target: str) -> PluginVerification:
        raise RuntimeError("boom during verify")

    def reset_target(self, target: str) -> None:
        pass


class _HealthyOneShotPlugin(DomainPlugin):
    name = "disk"
    known_issues = "disk"
    remediation_tiers = ("journal_vacuum",)
    allowed_action_names = ("journal_vacuum",)

    def __init__(self, fail_verify: bool = False):
        self.fail_verify = fail_verify
        self.emitted = False

    def poll(self) -> list[IncidentEvent]:
        if self.emitted:
            return []
        self.emitted = True
        return [
            IncidentEvent(
                domain="disk",
                target="/",
                metrics={"mount": "/", "space_pct": 92.0, "inode_pct": 15.0},
                recent_logs="4.5G /var/log/journal",
                auto_remediate_allowed=True,
            )
        ]

    def verify(self, target: str) -> PluginVerification:
        if self.fail_verify:
            raise RuntimeError("verify crashed")
        return PluginVerification(recovered=True, details={"mount": target, "space_pct": 60.0})

    def reset_target(self, target: str) -> None:
        pass


class TestOrchestratorIsolationAndUnification:
    def test_raising_plugin_does_not_halt_sibling_plugins(self, tmp_path):
        audit_file = tmp_path / "audit.jsonl"
        audit = AuditLogger(str(audit_file))
        exe = SecureExecutor(audit, dry_run=True, automated=True)

        sibling = _HealthyOneShotPlugin()
        fake_diag = MagicMock(
            return_value=DiagnosisResult(
                issue_detected=True, issue_type="disk_journal_bloat", severity="critical"
            )
        )
        orch = MultiDomainOrchestrator(
            plugins=[_RaisingPlugin(), sibling],
            executor=exe,
            audit=audit,
            diagnoser=fake_diag,
            cooldown=0.0,
            post_reset_sleep=0.0,
            dry_run=True,
        )
        handled = orch.run_once()
        assert handled == 1
        assert fake_diag.call_count == 1

        records = [json.loads(ln) for ln in audit_file.read_text(encoding="utf-8").splitlines()]
        errors = [r for r in records if r["event"] == "error"]
        intents = [r for r in records if r["event"] == "intent"]
        assert len(errors) == 1
        assert errors[0]["stage"] == "poll:broken"
        assert len(intents) == 1
        assert intents[0]["action"] == "journal_vacuum"

    def test_verify_exception_is_isolated_and_logged(self, tmp_path):
        audit_file = tmp_path / "audit.jsonl"
        audit = AuditLogger(str(audit_file))
        exe = SecureExecutor(audit, dry_run=True, automated=True)

        plugin = _HealthyOneShotPlugin(fail_verify=True)
        fake_diag = MagicMock(
            return_value=DiagnosisResult(
                issue_detected=True, issue_type="disk_journal_bloat", severity="critical"
            )
        )
        orch = MultiDomainOrchestrator(
            plugins=[plugin],
            executor=exe,
            audit=audit,
            diagnoser=fake_diag,
            cooldown=0.0,
            post_reset_sleep=0.0,
            dry_run=True,
        )
        assert orch.run_once() == 1
        records = [json.loads(ln) for ln in audit_file.read_text(encoding="utf-8").splitlines()]
        verify_errors = [r for r in records if r["event"] == "error" and r["stage"] == "verify:disk"]
        assert len(verify_errors) == 1


class TestAuditRotationAndMultiDomainCorrelation:
    def test_audit_log_rotation_bounds_file_size(self, tmp_path):
        audit_path = tmp_path / "audit.jsonl"
        audit = AuditLogger(str(audit_path), max_bytes=250, backup_count=2)
        for idx in range(15):
            audit.log_error("rot", f"event-{idx}-" + ("x" * 60))

        assert audit_path.exists()
        assert (tmp_path / "audit.jsonl.1").exists()
        assert (tmp_path / "audit.jsonl.2").exists()
        assert not (tmp_path / "audit.jsonl.3").exists()

    def test_interleaved_multidomain_correlation_by_incident_id_and_filters_sim_dryrun(self, tmp_path):
        audit_path = tmp_path / "audit.jsonl"
        prod_audit = AuditLogger(str(audit_path), mode="enforce", simulated=False)
        sim_audit = AuditLogger(str(audit_path), mode="enforce", simulated=True)
        dry_audit = AuditLogger(str(audit_path), mode="dry_run", simulated=False)

        # Interleaved incident A (wifi), B (systemd), C (disk)
        prod_audit.log_decision(
            diag={"issue_detected": True, "issue_type": "wifi_rx_degraded", "severity": "critical"},
            decision={"action": "wifi_reset", "confidence": 1.0},
            reason="wifi",
            metrics={"interface": "wlP9s9", "state": "up", "rx_mbps": 5.0, "tx_mbps": 300.0, "signal": -50},
            domain="wifi",
            target="wlP9s9",
            incident_id="inc-wifi-1",
        )
        prod_audit.log_decision(
            diag={"issue_detected": True, "issue_type": "service_crash", "severity": "critical"},
            decision={"action": "service_restart", "confidence": 1.0},
            reason="systemd",
            metrics={"unit": "nginx.service", "active_state": "failed"},
            domain="systemd",
            target="nginx.service",
            incident_id="inc-sys-1",
        )
        prod_audit.log_decision(
            diag={"issue_detected": True, "issue_type": "disk_journal_bloat", "severity": "critical"},
            decision={"action": "journal_vacuum", "confidence": 1.0},
            reason="disk",
            metrics={"mount": "/var", "space_pct": 91.0, "inode_pct": 12.0},
            domain="disk",
            target="/var",
            incident_id="inc-disk-1",
        )
        # Simulated & dry-run entries that must be excluded by default
        sim_audit.log_decision(
            diag={"issue_detected": False, "issue_type": "none", "severity": "none"},
            decision={"action": "none", "confidence": 1.0},
            reason="sim healthy",
            metrics={"mount": "/", "space_pct": 40.0},
            domain="disk",
            target="/",
            incident_id="inc-sim-1",
        )
        dry_audit.log_decision(
            diag={"issue_detected": False, "issue_type": "none", "severity": "none"},
            decision={"action": "none", "confidence": 1.0},
            reason="dry healthy",
            metrics={"mount": "/", "space_pct": 40.0},
            domain="disk",
            target="/",
            incident_id="inc-dry-1",
        )

        # Out-of-order verifications correlated strictly by incident_id
        prod_audit.log_plugin_verification(
            "disk", "/var", "journal_vacuum", True, {"space_pct": 61.0}, incident_id="inc-disk-1"
        )
        prod_audit.log_verification(
            "wifi_reset", True, "up", 550.0, 560.0, -45, True, incident_id="inc-wifi-1", target="wlP9s9"
        )
        prod_audit.log_plugin_verification(
            "systemd", "nginx.service", "service_restart", True, {"active_state": "active"}, incident_id="inc-sys-1"
        )

        incidents = extract_verified_incidents(audit_path, only_recovered=True)
        assert len(incidents) == 3
        by_id = {inc["incident_id"]: inc for inc in incidents}
        assert by_id["inc-wifi-1"]["domain"] == "wifi"
        assert by_id["inc-wifi-1"]["expected_action"] == "wifi_reset"
        assert by_id["inc-sys-1"]["domain"] == "systemd"
        assert by_id["inc-sys-1"]["expected_action"] == "service_restart"
        assert by_id["inc-disk-1"]["domain"] == "disk"
        assert by_id["inc-disk-1"]["expected_action"] == "journal_vacuum"

        # Multi-domain incident DSPy examples parse cleanly without KeyError
        inc_examples = audit_to_dspy_examples(audit_path, target="incident", only_recovered=True)
        assert len(inc_examples) == 3

        # Including simulated & dry_run exposes the extra 2 entries
        with_all = extract_verified_incidents(
            audit_path, only_recovered=True, include_simulated=True, include_dry_run=True
        )
        assert len(with_all) == 5


class _StubServicePlugin(DomainPlugin):
    name = "systemd"
    known_issues = "systemd issues"
    remediation_tiers = ("service_restart",)
    allowed_action_names = ("service_restart",)

    def __init__(
        self,
        *,
        target: str = "nginx.service",
        healthy: bool = False,
        verify_recovered: bool = False,
        auto_remediate_allowed: bool = True,
        logs: str = "nginx worker segfault",
    ):
        self.target = target
        self.healthy = healthy
        self.verify_recovered = verify_recovered
        self.auto_remediate_allowed = auto_remediate_allowed
        self.logs = logs
        self.collect_calls = 0

    def check_health(self) -> list[HealthCandidate]:
        if self.healthy:
            return []
        return [
            HealthCandidate(
                domain=self.name,
                target=self.target,
                metrics={"unit": self.target, "active_state": "failed", "sub_state": "failed"},
                auto_remediate_allowed=self.auto_remediate_allowed,
                precollected_logs=self.logs,
            )
        ]

    def collect_context(self, candidate: HealthCandidate) -> IncidentEvent:
        self.collect_calls += 1
        return IncidentEvent(
            domain=candidate.domain,
            target=candidate.target,
            metrics=dict(candidate.metrics),
            recent_logs=candidate.precollected_logs or self.logs,
            auto_remediate_allowed=candidate.auto_remediate_allowed,
        )

    def poll(self) -> list[IncidentEvent]:
        return [self.collect_context(c) for c in self.check_health()]

    def verify(self, target: str) -> PluginVerification:
        return PluginVerification(
            recovered=self.healthy or self.verify_recovered,
            details={"unit": target, "active_state": "active" if (self.healthy or self.verify_recovered) else "failed"},
        )

    def reset_target(self, target: str) -> None:
        pass


class _StubDiskPlugin(DomainPlugin):
    name = "disk"
    known_issues = "disk issues"
    remediation_tiers = ("journal_vacuum", "pkg_cache_clean")
    allowed_action_names = ("journal_vacuum", "pkg_cache_clean")

    def poll(self) -> list[IncidentEvent]:
        return [
            IncidentEvent(
                domain="disk",
                target="/",
                metrics={"mount": "/", "space_pct": 93.0, "inode_pct": 20.0},
                recent_logs="6.2G /var/log/journal",
                auto_remediate_allowed=True,
            )
        ]

    def verify(self, target: str) -> PluginVerification:
        return PluginVerification(recovered=True, details={"mount": target, "space_pct": 58.0})

    def reset_target(self, target: str) -> None:
        pass


class TestPersistentStateStatusAndAck:
    def test_state_store_atomic_roundtrip_and_corrupt_recovery(self, tmp_path):
        state_file = tmp_path / "state.json"
        store = StateStore(state_file)
        assert store.save({"active_plugins": ["systemd", "disk"], "mode": "enforce", "targets": {}}) is True
        loaded = store.load()
        assert loaded["active_plugins"] == ["systemd", "disk"]
        assert loaded["updated_at"] is not None

        # Corrupt JSON recovers cleanly without crashing
        state_file.write_text("{corrupt json", encoding="utf-8")
        recovered = store.load()
        assert recovered["targets"] == {}

        # Invalid target key rejected
        with pytest.raises(ValueError, match="<domain>:<target>"):
            parse_target_key("nginx.service")

    def test_halt_survives_restart_stays_halted_past_30m_and_clears_on_ack_or_healthy(self, tmp_path):
        state_path = tmp_path / "state.json"
        audit_path = tmp_path / "audit.jsonl"
        store = StateStore(state_path)
        audit = AuditLogger(str(audit_path))
        exe = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"], automated=True)

        now_box = [1000.0]
        plugin1 = _StubServicePlugin(verify_recovered=False)
        diag = MagicMock(
            return_value=DiagnosisResult(issue_detected=True, issue_type="service_crash", severity="critical")
        )

        # Instance 1: exhaust max_escalation_attempts=1 -> halted and persisted to state.json
        orch1 = MultiDomainOrchestrator(
            plugins=[plugin1],
            executor=exe,
            audit=audit,
            diagnoser=diag,
            cooldown=0.0,
            post_reset_sleep=0.0,
            max_escalation_attempts=1,
            escalation_cooldown=1800.0,
            dry_run=True,
            state_store=store,
            halt_until_ack=True,
            clock=lambda: now_box[0],
        )
        assert orch1.run_once() == 1
        assert diag.call_count == 1

        persisted = store.load()
        assert persisted["targets"]["systemd:nginx.service"]["halted"] is True

        # Instance 2 (simulated daemon restart) past 30 minutes (t = 1000 + 2000 = 3000):
        # MUST remain halted (no re-execution, no LLM call), emits exponential-backoff reminder instead.
        now_box[0] = 3000.0
        plugin2 = _StubServicePlugin(verify_recovered=False)
        diag2 = MagicMock(
            return_value=DiagnosisResult(issue_detected=True, issue_type="service_crash", severity="critical")
        )
        orch2 = MultiDomainOrchestrator(
            plugins=[plugin2],
            executor=exe,
            audit=audit,
            diagnoser=diag2,
            cooldown=0.0,
            post_reset_sleep=0.0,
            max_escalation_attempts=1,
            escalation_cooldown=1800.0,
            dry_run=True,
            state_store=store,
            halt_until_ack=True,
            clock=lambda: now_box[0],
        )
        assert orch2.run_once() == 0
        assert diag2.call_count == 0
        assert store.load()["targets"]["systemd:nginx.service"]["reminder_count"] == 1

        # External `sysadmin ack systemd:nginx.service` clears halt and re-enables remediation
        ok, msg = store.ack("systemd:nginx.service")
        assert ok is True
        assert "Acknowledged" in msg
        assert store.load()["targets"]["systemd:nginx.service"]["halted"] is False

        now_box[0] = 3010.0
        assert orch2.run_once() == 1
        assert diag2.call_count == 1
        assert store.load()["targets"]["systemd:nginx.service"]["halted"] is True

        # Healthy observation automatically clears the halt without needing manual ack
        plugin2.healthy = True
        now_box[0] = 3020.0
        assert orch2.run_once() == 0
        assert store.load()["targets"]["systemd:nginx.service"]["halted"] is False

    def test_cli_status_and_ack_commands(self, tmp_path, capsys):
        state_path = tmp_path / "state.json"
        audit_path = tmp_path / "audit.jsonl"
        store = StateStore(state_path)
        store.save(
            {
                "active_plugins": ["systemd", "disk"],
                "mode": "enforce",
                "targets": {
                    "systemd:nginx.service": {
                        "domain": "systemd",
                        "target": "nginx.service",
                        "halted": True,
                        "halt_reason": "Exhausted attempts",
                        "halted_at": 100.0,
                        "escalated_until": 1900.0,
                        "reminder_count": 1,
                        "attempts": [{"ts": 100.0, "action": "service_restart", "executed": True, "recovered": False}],
                        "last_action_ts": 0.0,
                    }
                },
            }
        )
        AuditLogger(str(audit_path)).log_escalation(
            iface="nginx.service", reason="Exhausted attempts", attempts=[], notified=True, domain="systemd"
        )

        # `sysadmin status --json`
        with patch.object(
            sys,
            "argv",
            ["sysadmin", "status", "--state-path", str(state_path), "--audit-path", str(audit_path), "--json"],
        ):
            cli.main()
        out = json.loads(capsys.readouterr().out)
        assert len(out["active_halts"]) == 1
        assert out["active_halts"][0]["target"] == "systemd:nginx.service"
        assert len(out["recent_incidents"]) == 1

        # `sysadmin ack systemd:nginx.service` exits 0
        with patch.object(
            sys, "argv", ["sysadmin", "ack", "systemd:nginx.service", "--state-path", str(state_path)]
        ):
            with pytest.raises(SystemExit) as exc:
                cli.main()
        assert exc.value.code == 0
        assert store.load()["targets"]["systemd:nginx.service"]["halted"] is False


class TestShadowModeAndReport:
    def test_shadow_mode_records_shadow_actions_with_zero_sudo_invocations(self, tmp_path):
        audit_path = tmp_path / "audit.jsonl"
        audit = AuditLogger(str(audit_path), mode="shadow", simulated=False)
        exe = SecureExecutor(audit, dry_run=False, allowed_services=["nginx.service"], automated=True)
        plugin = _StubServicePlugin(verify_recovered=False)
        diag = MagicMock(
            return_value=DiagnosisResult(issue_detected=True, issue_type="service_crash", severity="critical")
        )

        orch = MultiDomainOrchestrator(
            plugins=[plugin],
            executor=exe,
            audit=audit,
            diagnoser=diag,
            cooldown=0.0,
            post_reset_sleep=0.0,
            dry_run=False,
            shadow=True,
        )

        with patch("sysadmin.clients.executor.subprocess.run") as mock_subproc:
            assert orch.run_once() == 1
            mock_subproc.assert_not_called()

        records = [json.loads(ln) for ln in audit_path.read_text(encoding="utf-8").splitlines()]
        assert [r["event"] for r in records] == ["decision", "shadow_action"]
        assert records[0]["mode"] == "shadow"
        assert records[1]["mode"] == "shadow"
        assert records[1]["would_execute"] == "service_restart"
        assert "would have executed service_restart" in records[1]["message"]

        # Shadow records must NOT pollute training dataset extraction by default
        assert extract_verified_incidents(audit_path, only_recovered=True) == []

    def test_report_summarizes_window_modes_and_targets(self, tmp_path, capsys):
        audit_path = tmp_path / "audit.jsonl"
        now = datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc)
        old_ts = (now - timedelta(days=10)).isoformat()
        recent_ts = (now - timedelta(days=1)).isoformat()

        entries = [
            # Outside 7-day window -> ignored
            {
                "ts": old_ts,
                "event": "decision",
                "mode": "shadow",
                "domain": "disk",
                "target": "/",
                "diag": {"issue_detected": True, "issue_type": "disk_journal_bloat", "severity": "critical"},
                "decision": {"action": "journal_vacuum", "confidence": 1.0},
            },
            # Inside 7-day window: shadow decision + shadow_action
            {
                "ts": recent_ts,
                "event": "decision",
                "mode": "shadow",
                "domain": "systemd",
                "target": "nginx.service",
                "diag": {"issue_detected": True, "issue_type": "service_crash", "severity": "critical"},
                "decision": {"action": "service_restart", "confidence": 1.0},
            },
            {
                "ts": recent_ts,
                "event": "shadow_action",
                "mode": "shadow",
                "domain": "systemd",
                "target": "nginx.service",
                "action": "service_restart",
                "would_execute": "service_restart",
            },
            # Inside 7-day window: enforce escalation
            {
                "ts": recent_ts,
                "event": "escalation",
                "mode": "enforce",
                "domain": "disk",
                "target": "/",
                "reason": "database growth",
            },
        ]
        audit_path.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")

        summary = generate_report(audit_path, days=7.0, now=now)
        assert summary["total_records"] == 3
        assert summary["decisions"]["total"] == 1
        assert summary["decisions"]["issues_detected"] == 1
        assert summary["shadow_would_execute"] == {"service_restart": 1}
        assert summary["escalations"] == 1
        assert "systemd:nginx.service" in summary["targets"]

        rendered = format_report(summary)
        assert "Shadow would-run:  service_restart=1" in rendered
        assert "systemd:nginx.service" in rendered

        # CLI smoke test for `sysadmin report`
        with patch.object(
            sys, "argv", ["sysadmin", "report", "--audit-path", str(audit_path), "--days", "0", "--json"]
        ):
            cli.main()
        cli_json = json.loads(capsys.readouterr().out)
        assert cli_json["total_records"] == 4


class TestLLMUnavailableResilience:
    def test_consecutive_llm_failures_emit_rate_limited_alert_without_spam(self, tmp_path):
        audit_path = tmp_path / "audit.jsonl"
        audit = AuditLogger(str(audit_path))
        exe = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"], automated=True)
        plugin = _StubServicePlugin()
        now_box = [100.0]

        failing_diag = MagicMock(side_effect=ConnectionError("Ollama connection refused"))
        orch = MultiDomainOrchestrator(
            plugins=[plugin],
            executor=exe,
            audit=audit,
            diagnoser=failing_diag,
            cooldown=0.0,
            post_reset_sleep=0.0,
            webhook_url="https://hooks.example.com/alert",
            dry_run=True,
            llm_failure_threshold=2,
            llm_alert_cooldown=600.0,
            clock=lambda: now_box[0],
        )

        with patch("sysadmin.clients.notifier.EscalationNotifier.send_detailed") as mock_alert:
            mock_alert.return_value = SimpleNamespace(notified=True, webhook_notified=True, desktop_notified=False)
            # Failure 1: below threshold (2) -> no llm_unavailable alert yet
            orch.run_once()
            assert mock_alert.call_count == 0
            # Failure 2: threshold reached -> 1 llm_unavailable alert + audit record
            now_box[0] = 110.0
            orch.run_once()
            assert mock_alert.call_count == 1
            assert mock_alert.call_args.kwargs["domain"] == "llm"
            # Failure 3 after 30s backoff expires (still within 600s alert cooldown) -> NO spam
            now_box[0] = 145.0
            orch.run_once()
            assert mock_alert.call_count == 1
            # Failure 4 after 600s alert cooldown & backoff -> sends second alert
            now_box[0] = 750.0
            orch.run_once()
            assert mock_alert.call_count == 2

        records = [json.loads(ln) for ln in audit_path.read_text(encoding="utf-8").splitlines()]
        unavail = [r for r in records if r["event"] == "llm_unavailable"]
        assert len(unavail) == 2
        assert unavail[0]["consecutive_failures"] == 2
        assert unavail[1]["consecutive_failures"] == 4

    def test_p19_llm_circuit_breaker_backoff_schedule_fallback_and_correlator_hold(self, tmp_path):
        audit_path = tmp_path / "audit.jsonl"
        audit = AuditLogger(str(audit_path))
        exe = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"], automated=True)
        plugin = _StubServicePlugin(verify_recovered=True, logs="worker process exited on signal 11")
        now_box = [1000.0]

        failing_diag = MagicMock(side_effect=TimeoutError("Ollama read timeout"))
        orch = MultiDomainOrchestrator(
            plugins=[plugin],
            executor=exe,
            audit=audit,
            diagnoser=failing_diag,
            cooldown=0.0,
            post_reset_sleep=0.0,
            dry_run=True,
            llm_failure_threshold=2,
            llm_backoff_base=30.0,
            llm_backoff_max=300.0,
            deterministic_fallback=False,
            clock=lambda: now_box[0],
        )

        # Failure 1 (< threshold 2): NO backoff yet
        assert orch.handle_event(plugin.poll()[0]) == "llm_failed"
        assert orch._llm_health_guard.is_in_backoff(now_box[0]) is False
        assert failing_diag.call_count == 1

        # Failure 2..6 (>= threshold 2): exponential backoff 30 -> 60 -> 120 -> 240 -> 300 (cap)
        expected_delays = [30.0, 60.0, 120.0, 240.0, 300.0]
        for expected_delay in expected_delays:
            now_box[0] += 1.0
            assert orch.handle_event(plugin.poll()[0]) == "llm_failed"
            assert orch._llm_health_guard.is_in_backoff(now_box[0]) is True
            assert orch._llm_health_guard.backoff_remaining(now_box[0]) == expected_delay

            # Mid-backoff call is skipped with outcome "llm_backoff" and zero LLM calls
            prev_calls = failing_diag.call_count
            now_box[0] += expected_delay - 1.0
            assert orch.handle_event(plugin.poll()[0]) == "llm_backoff"
            assert failing_diag.call_count == prev_calls

            # Advance past backoff window
            now_box[0] += 1.0
            assert orch._llm_health_guard.is_in_backoff(now_box[0]) is False

        # Recovery resets consecutive_failures and backoff immediately
        failing_diag.side_effect = None
        failing_diag.return_value = DiagnosisResult(issue_detected=False, issue_type="none", severity="none")
        assert orch.handle_event(plugin.poll()[0]) == "healthy"
        assert orch._llm_health_guard.consecutive_failures == 0
        assert orch._llm_health_guard.is_in_backoff(now_box[0]) is False

        # With deterministic_fallback=True, open backoff still remediates immediately with ZERO LLM calls
        audit_fb_path = tmp_path / "audit_fb.jsonl"
        audit_fb = AuditLogger(str(audit_fb_path))
        exe_fb = SecureExecutor(audit_fb, dry_run=True, allowed_services=["nginx.service"], automated=True)
        fb_diag = MagicMock(side_effect=TimeoutError("Ollama down"))
        now_fb = [2000.0]
        orch_fb = MultiDomainOrchestrator(
            plugins=[_StubServicePlugin(verify_recovered=True, logs="worker process exited on signal 11")],
            executor=exe_fb,
            audit=audit_fb,
            diagnoser=fb_diag,
            cooldown=0.0,
            post_reset_sleep=0.0,
            dry_run=True,
            llm_failure_threshold=1,
            llm_backoff_base=30.0,
            deterministic_fallback=True,
            clock=lambda: now_fb[0],
        )
        assert orch_fb.run_once() == 1  # triggers LLM failure #1 + fallback remediation + 30s backoff
        assert fb_diag.call_count == 1
        assert orch_fb._llm_health_guard.is_in_backoff(now_fb[0]) is True

        now_fb[0] += 10.0  # still inside 30s backoff
        assert orch_fb.run_once() == 1  # remediates via deterministic fallback WITHOUT calling LLM!
        assert fb_diag.call_count == 1

        # In correlation: root-cause disk returning "llm_backoff" keeps disk:/ active and holds systemd!
        class _DiskStub(DomainPlugin):
            name = "disk"
            remediation_tiers = ("journal_vacuum",)

            def poll(self):
                return [
                    IncidentEvent(
                        domain="disk",
                        target="/",
                        metrics={"mount": "/", "space_pct": 95.0},
                        recent_logs="disk full",
                    )
                ]

            def verify(self, target: str) -> PluginVerification:
                return PluginVerification(recovered=False)

            def reset_target(self, target: str) -> None:
                pass

        now_corr = [3000.0]
        audit_c = AuditLogger(str(tmp_path / "audit_corr.jsonl"))
        exe_c = SecureExecutor(audit_c, dry_run=True, allowed_services=["nginx.service"], automated=True)
        orch_c = MultiDomainOrchestrator(
            plugins=[_DiskStub(), _StubServicePlugin(logs="segfault")],
            executor=exe_c,
            audit=audit_c,
            diagnoser=MagicMock(side_effect=TimeoutError("Ollama down")),
            cooldown=0.0,
            post_reset_sleep=0.0,
            dry_run=True,
            llm_failure_threshold=1,
            llm_backoff_base=60.0,
            deterministic_fallback=False,
            correlation_window=0.0,
            clock=lambda: now_corr[0],
        )
        orch_c.run_once()  # opens backoff
        now_corr[0] += 10.0
        orch_c.run_once()  # disk returns "llm_backoff" -> stays active root, holds nginx.service
        assert ("disk", "/") in orch_c.correlator._active_roots
        corr_recs = [json.loads(ln) for ln in (tmp_path / "audit_corr.jsonl").read_text(encoding="utf-8").splitlines()]
        assert not any(r["event"] == "action" and r["action"] == "service_restart" for r in corr_recs)

    def test_opt_in_deterministic_fallback_remediates_clear_crash_but_escalates_config_error(self, tmp_path):
        audit_path = tmp_path / "audit.jsonl"
        audit = AuditLogger(str(audit_path))
        exe = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"], automated=True)

        # Case 1: clear systemd crash -> service_restart executes via deterministic fallback
        plugin_crash = _StubServicePlugin(verify_recovered=True, logs="worker process exited on signal 11")
        orch = MultiDomainOrchestrator(
            plugins=[plugin_crash],
            executor=exe,
            audit=audit,
            diagnoser=MagicMock(side_effect=TimeoutError("Ollama timed out")),
            cooldown=0.0,
            post_reset_sleep=0.0,
            dry_run=True,
            llm_failure_threshold=1,
            deterministic_fallback=True,
        )
        assert orch.run_once() == 1
        records = [json.loads(ln) for ln in audit_path.read_text(encoding="utf-8").splitlines()]
        assert any(r["event"] == "intent" and r["action"] == "service_restart" for r in records)

        # Case 2: config error in logs -> deterministic fallback classifies as service_config_error -> escalate!
        audit_path2 = tmp_path / "audit2.jsonl"
        audit2 = AuditLogger(str(audit_path2))
        exe2 = SecureExecutor(audit2, dry_run=True, allowed_services=["nginx.service"], automated=True)
        plugin_cfg = _StubServicePlugin(logs="nginx: configuration file /etc/nginx/nginx.conf test failed")
        orch2 = MultiDomainOrchestrator(
            plugins=[plugin_cfg],
            executor=exe2,
            audit=audit2,
            diagnoser=MagicMock(side_effect=TimeoutError("Ollama timed out")),
            cooldown=0.0,
            post_reset_sleep=0.0,
            dry_run=True,
            llm_failure_threshold=1,
            deterministic_fallback=True,
        )
        assert orch2.run_once() == 1
        records2 = [json.loads(ln) for ln in audit_path2.read_text(encoding="utf-8").splitlines()]
        assert not any(r["event"] == "intent" for r in records2)
        assert any(r["event"] == "escalation" for r in records2)


class TestForensicSnapshot:
    def test_forensic_snapshot_linked_by_incident_id_and_enforces_retention(self, tmp_path):
        forensics_dir = tmp_path / "forensics"
        collector = ForensicCollector(output_dir=forensics_dir, max_snapshots=3, simulate=True)

        # Create 5 snapshots -> retention keeps only the 3 newest
        for idx in range(5):
            path = collector.capture(
                incident_id=f"inc-{idx:02d}",
                domain="systemd",
                target="nginx.service",
                action="service_restart",
                metrics={"unit": "nginx.service"},
                recent_logs="segfault",
            )
            assert path is not None and path.exists()

        remaining = sorted(p.name for p in forensics_dir.glob("*.json"))
        assert len(remaining) == 3

        # End-to-end orchestrator links forensic_snapshot to incident_id before executing action
        audit_path = tmp_path / "audit.jsonl"
        audit = AuditLogger(str(audit_path))
        exe = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"], automated=True)
        plugin = _StubServicePlugin(verify_recovered=True)
        diag = MagicMock(
            return_value=DiagnosisResult(issue_detected=True, issue_type="service_crash", severity="critical")
        )
        orch = MultiDomainOrchestrator(
            plugins=[plugin],
            executor=exe,
            audit=audit,
            diagnoser=diag,
            cooldown=0.0,
            post_reset_sleep=0.0,
            dry_run=True,
            forensics=ForensicCollector(output_dir=tmp_path / "orch_forensics", max_snapshots=5, simulate=True),
        )
        assert orch.run_once() == 1

        records = [json.loads(ln) for ln in audit_path.read_text(encoding="utf-8").splitlines()]
        snaps = [r for r in records if r["event"] == "forensic_snapshot"]
        intents = [r for r in records if r["event"] == "intent"]
        assert len(snaps) == 1
        assert len(intents) == 1
        assert snaps[0]["incident_id"] == intents[0]["incident_id"]
        snap_file = Path(snaps[0]["snapshot_path"])
        assert snap_file.is_file()
        snap_data = json.loads(snap_file.read_text(encoding="utf-8"))
        assert snap_data["incident_id"] == intents[0]["incident_id"]
        assert snap_data["planned_action"] == "service_restart"

    def test_forensic_enospc_failure_never_blocks_remediation(self, tmp_path):
        audit_path = tmp_path / "audit.jsonl"
        audit = AuditLogger(str(audit_path))
        exe = SecureExecutor(audit, dry_run=True, automated=True)
        forensics = ForensicCollector(output_dir=tmp_path / "full_disk", simulate=True)
        diag = MagicMock(
            return_value=DiagnosisResult(issue_detected=True, issue_type="disk_journal_bloat", severity="critical")
        )
        orch = MultiDomainOrchestrator(
            plugins=[_StubDiskPlugin()],
            executor=exe,
            audit=audit,
            diagnoser=diag,
            cooldown=0.0,
            post_reset_sleep=0.0,
            dry_run=True,
            forensics=forensics,
        )

        with patch.object(
            ForensicCollector,
            "capture",
            side_effect=OSError(errno.ENOSPC, "No space left on device"),
        ):
            assert orch.run_once() == 1

        records = [json.loads(ln) for ln in audit_path.read_text(encoding="utf-8").splitlines()]
        assert any(r["event"] == "intent" and r["action"] == "journal_vacuum" for r in records)


class TestPhase2FallbackForensicsAndStateRobustness:
    def test_fallback_escalates_monitor_only_systemd_and_guards_wifi_metrics_and_ratio(self, tmp_path):
        from sysadmin.services.fallback import FallbackDiagnoser

        fb = FallbackDiagnoser()
        # #52: Monitor-only systemd crash still produces a diagnosis so PolicyEngine escalates
        mon_only_event = IncidentEvent(
            domain="systemd",
            target="sshd.service",
            metrics={"unit": "sshd.service", "active_state": "failed"},
            recent_logs="sshd segfault",
            auto_remediate_allowed=False,
        )
        diag = fb.diagnose(mon_only_event)
        assert diag is not None and diag.issue_type == "service_crash"

        audit_path = tmp_path / "mon_only_fallback.jsonl"
        audit = AuditLogger(str(audit_path))
        exe = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"], automated=True)
        plugin = _StubServicePlugin(target="sshd.service", auto_remediate_allowed=False, logs="sshd segfault")
        orch = MultiDomainOrchestrator(
            plugins=[plugin],
            executor=exe,
            audit=audit,
            diagnoser=MagicMock(side_effect=TimeoutError("Ollama down")),
            cooldown=0.0,
            post_reset_sleep=0.0,
            dry_run=True,
            llm_failure_threshold=1,
            deterministic_fallback=True,
        )
        assert orch.run_once() == 1
        recs = [json.loads(ln) for ln in audit_path.read_text(encoding="utf-8").splitlines()]
        assert not any(r["event"] == "intent" for r in recs)
        assert any(r["event"] == "escalation" and "Monitor Only" in r["reason"] for r in recs)

        # #24: Corrupt WiFi metrics never crash and never falsely trigger wifi_rx_degraded
        corrupt_wifi = IncidentEvent(
            domain="wifi",
            target="wlP9s9",
            metrics={"state": "up", "rx_mbps": "N/A", "tx_mbps": 120.0},
            recent_logs="",
            auto_remediate_allowed=True,
        )
        assert fb.diagnose(corrupt_wifi) is None

        # #42: TX/RX ratio guard prevents false positive when rx=8.0, tx=55.0 (ratio=6.875 <= 10.0)
        ratio_ok_wifi = IncidentEvent(
            domain="wifi",
            target="wlP9s9",
            metrics={"state": "up", "rx_mbps": 8.0, "tx_mbps": 55.0},
            recent_logs="",
            auto_remediate_allowed=True,
        )
        assert fb.diagnose(ratio_ok_wifi) is None

        ratio_bad_wifi = IncidentEvent(
            domain="wifi",
            target="wlP9s9",
            metrics={"state": "up", "rx_mbps": 5.0, "tx_mbps": 120.0},
            recent_logs="",
            auto_remediate_allowed=True,
        )
        bad_diag = fb.diagnose(ratio_bad_wifi)
        assert bad_diag is not None and bad_diag.issue_type == "wifi_rx_degraded"

    def test_forensic_collector_guards_raising_probe_provider_and_non_serializable_metrics(self, tmp_path):
        def broken_provider(_target: str):
            raise RuntimeError("boom in custom probe")

        collector = ForensicCollector(
            output_dir=tmp_path / "forensics",
            simulate=False,
            probe_providers={"systemd": broken_provider},
        )
        snap_path = collector.capture(
            incident_id="inc-probe-err",
            domain="systemd",
            target="nginx.service",
            action="service_restart",
            metrics={"unit": "nginx.service", "path_obj": tmp_path},
            recent_logs="segfault",
        )
        assert snap_path is not None and snap_path.is_file()
        data = json.loads(snap_path.read_text(encoding="utf-8"))
        assert "boom in custom probe" in data["probes"]["probe_error"]
        assert data["metrics"]["path_obj"] == str(tmp_path)

    def test_target_state_and_status_tolerate_corrupt_state_numerics(self, tmp_path):
        from sysadmin.services.status_service import collect_status_summary, format_status_summary

        state_path = tmp_path / "state.json"
        audit_path = tmp_path / "audit.jsonl"
        state_path.write_text(
            json.dumps(
                {
                    "version": 1,
                    "active_plugins": ["systemd"],
                    "mode": "enforce",
                    "targets": {
                        "systemd:nginx.service": {
                            "halted": True,
                            "halted_at": "bad-ts",
                            "escalated_until": "bad-until",
                            "last_action_ts": "not-a-float",
                            "reminder_count": "oops",
                            "attempts": [{"ts": "bad-attempt-ts", "action": None}],
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        audit_path.write_text(
            json.dumps({"event": "decision", "domain": "systemd", "target": "nginx.service", "decision": "corrupt"})
            + "\n",
            encoding="utf-8",
        )

        # status_service must tolerate raw corrupt fields directly on disk
        summary = collect_status_summary(
            state_path=state_path,
            audit_path=audit_path,
            cooldown=300.0,
            default_domains=["systemd"],
        )
        assert summary["active_halts"][0]["reminders"] == 0
        assert summary["active_halts"][0]["attempts"] == 1
        rendered = format_status_summary(summary)
        assert "systemd:nginx.service" in rendered

        # TargetStateCoordinator.load() + RemediationTracker.load_state_dict() must not crash
        audit = AuditLogger(str(audit_path))
        exe = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"], automated=True)
        orch = MultiDomainOrchestrator(
            plugins=[_StubServicePlugin(healthy=True)],
            executor=exe,
            audit=audit,
            diagnoser=MagicMock(),
            state_store=StateStore(state_path),
            dry_run=True,
        )
        tracker = orch._state_coordinator.get_tracker("systemd", "nginx.service")
        assert tracker.halted is True
        assert tracker.halted_at == 0.0
        assert tracker.reminder_count == 0

    def test_notifier_redacts_invalid_webhook_tokens_and_tolerates_malformed_ipv6(self, caplog):
        import logging

        from sysadmin.clients.notifier import EscalationNotifier

        secret_url = "htps://hooks.slack.com/services/T00/B00/SUPER_SECRET_TOKEN"
        with (
            caplog.at_level(logging.WARNING, logger="sysadmin.clients.notifier"),
            patch("sysadmin.clients.notifier.subprocess.run", side_effect=FileNotFoundError),
        ):
            dry_res = EscalationNotifier(webhook_url=secret_url, dry_run=True).send_detailed(
                "nginx.service", "crash", domain="systemd"
            )
            live_res = EscalationNotifier(webhook_url=secret_url, dry_run=False).send_detailed(
                "nginx.service", "crash", domain="systemd"
            )
            ipv6_dry = EscalationNotifier(webhook_url="http://[::1", dry_run=True).send_detailed(
                "nginx.service", "crash", domain="systemd"
            )
            ipv6_live = EscalationNotifier(webhook_url="http://[::1", dry_run=False).send_detailed(
                "nginx.service", "crash", domain="systemd"
            )

        assert dry_res.webhook_notified is False
        assert live_res.webhook_notified is False
        assert ipv6_dry.webhook_notified is False
        assert ipv6_live.webhook_notified is False
        joined = "\n".join(caplog.messages)
        assert "SUPER_SECRET_TOKEN" not in joined
        assert "htps://hooks.slack.com/<redacted>" in joined

    def test_notifier_redacts_live_webhook_exception_secrets_and_keeps_http_status(self, caplog):
        import logging
        import urllib.error

        from sysadmin.clients.notifier import EscalationNotifier

        live_secret_url = "https://hooks.slack.com/services/T11/B22/LIVE_SECRET_TOKEN"

        def failing_post_secret(_url, _payload, timeout=5.0):
            raise RuntimeError(f"transport failed for {live_secret_url}?bearer=XYZ\x1b[31m")

        def failing_post_http(_url, _payload, timeout=5.0):
            raise urllib.error.HTTPError(
                live_secret_url,
                503,
                "Service Unavailable",
                hdrs=None,  # type: ignore[arg-type]
                fp=None,
            )

        with (
            caplog.at_level(logging.WARNING, logger="sysadmin.clients.notifier"),
            patch("sysadmin.clients.notifier.subprocess.run", side_effect=FileNotFoundError),
        ):
            res_secret = EscalationNotifier(
                webhook_url=live_secret_url,
                dry_run=False,
                http_post=failing_post_secret,
            ).send_detailed("nginx.service", "crash", domain="systemd")
            res_http = EscalationNotifier(
                webhook_url=live_secret_url,
                dry_run=False,
                http_post=failing_post_http,
            ).send_detailed("nginx.service", "crash", domain="systemd")

        assert res_secret.webhook_notified is False
        assert res_http.webhook_notified is False
        joined = "\n".join(caplog.messages)
        assert "LIVE_SECRET_TOKEN" not in joined
        assert "bearer=XYZ" not in joined
        assert "https://hooks.slack.com/<redacted>" in joined
        assert "HTTP 503" in joined
        assert all(not any(ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F for ch in m) for m in caplog.messages)

    def test_reminder_backoff_bounds_tampered_and_large_reminder_counts(self):
        from sysadmin.services.escalation import MAX_REMINDER_COUNT, MAX_REMINDER_INTERVAL, RemediationTracker

        tracker = RemediationTracker(escalation_cooldown=1800.0, halt_until_ack=True)
        tracker.load_state_dict({"halted": True, "reminder_count": 10**4000})
        assert tracker.reminder_count == MAX_REMINDER_COUNT
        backoff = tracker.record_reminder(now=1000.0)
        assert backoff == MAX_REMINDER_INTERVAL
        assert tracker.reminder_count == MAX_REMINDER_COUNT + 1

        long_running = RemediationTracker(escalation_cooldown=1800.0, halt_until_ack=True)
        long_running.load_state_dict({"halted": True, "reminder_count": 5000})
        assert long_running.record_reminder(now=2000.0) == MAX_REMINDER_INTERVAL
        assert long_running.reminder_count == 5001

    def test_forensic_collector_sanitizes_lone_surrogates_and_catches_serialization_errors(self, tmp_path):
        collector = ForensicCollector(output_dir=tmp_path / "forensics", simulate=True)
        snap = collector.capture(
            incident_id="inc-surrogate",
            domain="systemd",
            target="nginx.service",
            action="service_restart",
            metrics={"bad_path": "bad-\udc80-bytes"},
            recent_logs="log-\ud800-tail",
        )
        assert snap is not None and snap.is_file()
        parsed = json.loads(snap.read_text(encoding="utf-8"))
        assert parsed["metrics"]["bad_path"] == "bad-?-bytes"
        assert parsed["recent_logs"] == "log-?-tail"

        class _BoomStr:
            def __str__(self) -> str:
                raise RuntimeError("unstringifiable")

        cyclic: dict[str, object] = {}
        cyclic["self"] = cyclic
        assert (
            collector.capture(
                incident_id="inc-cyclic",
                domain="systemd",
                target="nginx.service",
                action="service_restart",
                metrics=cyclic,
            )
            is None
        )
        assert (
            collector.capture(
                incident_id="inc-boomstr",
                domain="systemd",
                target="nginx.service",
                action="service_restart",
                metrics={"bad": _BoomStr()},
            )
            is None
        )

    def test_state_store_ack_path_formatting_and_one_time_lock_warning(self, tmp_path, monkeypatch, caplog):
        import logging
        from types import SimpleNamespace

        from sysadmin.shared import atomic_io
        from sysadmin.storage import state as state_mod

        state_path = tmp_path / "state.json"
        store = StateStore(state_path)
        assert not hasattr(store, "_lock_path")
        assert not hasattr(state_mod, "fcntl")

        ok, msg = store.ack("systemd:missing.service")
        assert ok is False
        assert msg == f"Target 'systemd:missing.service' not found in {state_path}."

        ok_raw, msg_raw, mod_raw = StateStore.clear_halt_in_state({"targets": {}}, "systemd:missing.service")
        assert (ok_raw, msg_raw, mod_raw) == (False, "Target 'systemd:missing.service' not found.", False)

        fake_fcntl = SimpleNamespace(
            LOCK_EX=2,
            LOCK_UN=8,
            flock=MagicMock(side_effect=OSError("locking unsupported")),
        )
        monkeypatch.setattr(atomic_io, "fcntl", fake_fcntl)
        with caplog.at_level(logging.WARNING, logger="sysadmin.storage.state"):
            assert store.save({"targets": {}}) is True
            assert store.save({"targets": {}}) is True

        lock_warnings = [r for r in caplog.records if "file lock unavailable" in r.getMessage()]
        assert len(lock_warnings) == 1

    def test_escalate_only_issue_types_synced_with_policy_and_escalates_service_dependency_error(self, tmp_path):
        from sysadmin.services.orchestrator import ESCALATE_ONLY_ISSUE_TYPES
        from sysadmin.services.policy import DOMAIN_ISSUE_TO_ACTION

        expected = frozenset(
            issue_type
            for domain_map in DOMAIN_ISSUE_TO_ACTION.values()
            for issue_type, action in domain_map.items()
            if action is None
        )
        assert expected == ESCALATE_ONLY_ISSUE_TYPES
        assert "service_dependency_error" in ESCALATE_ONLY_ISSUE_TYPES

        audit_path = tmp_path / "dep_err.jsonl"
        audit = AuditLogger(str(audit_path))
        exe = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"], automated=True)
        plugin = _StubServicePlugin(target="nginx.service", auto_remediate_allowed=True)

        def legacy_domain_agent(**_kwargs):
            return (
                DiagnosisResult(issue_detected=True, issue_type="service_dependency_error", severity="critical"),
                ActionDecision(action="none", confidence=0.5),
                "upstream database socket missing",
            )

        orch = MultiDomainOrchestrator(
            plugins=[plugin],
            executor=exe,
            audit=audit,
            domain_agent=legacy_domain_agent,
            cooldown=0.0,
            post_reset_sleep=0.0,
            dry_run=True,
        )
        event = IncidentEvent(
            domain="systemd",
            target="nginx.service",
            metrics={"unit": "nginx.service", "active_state": "failed"},
            recent_logs="dependency failed",
            auto_remediate_allowed=True,
        )
        assert orch.handle_event(event) == "escalated"

    def test_audit_logger_thread_safe_concurrent_writes_surrogate_sanitization_and_posix_fd_cleanup(
        self, tmp_path, monkeypatch
    ):
        import os
        import threading

        from sysadmin.storage import audit as audit_mod

        audit_path = tmp_path / "concurrent_audit.jsonl"
        logger = AuditLogger(str(audit_path), max_bytes=1200, backup_count=5)

        results: list[bool] = []
        results_lock = threading.Lock()
        barrier = threading.Barrier(6)

        def worker(tid: int) -> None:
            barrier.wait()
            for seq in range(20):
                ok = logger._write({"event": "error", "stage": f"worker:{tid}", "error": f"msg-{tid}-{seq}-" + ("a" * 30)})
                with results_lock:
                    results.append(ok)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(results) == 120
        assert all(results)
        # Every line across active log and rotated backups must be valid, uncorrupted JSON
        log_files = [audit_path] + [tmp_path / f"concurrent_audit.jsonl.{i}" for i in range(1, 6)]
        parsed_count = 0
        for lf in log_files:
            if lf.is_file():
                for line in lf.read_text(encoding="utf-8").splitlines():
                    parsed = json.loads(line)
                    assert parsed["event"] == "error"
                    parsed_count += 1
        assert parsed_count > 0

        # Lone surrogates sanitize cleanly; cyclic payload degrades to False instead of raising
        surrogate_path = tmp_path / "surrogate_audit.jsonl"
        s_logger = AuditLogger(str(surrogate_path))
        s_logger.log_error("probe", "bad-\udc80-bytes")
        rec = json.loads(surrogate_path.read_text(encoding="utf-8").splitlines()[0])
        assert rec["error"] == "bad-?-bytes"

        cyclic: dict[str, object] = {}
        cyclic["self"] = cyclic
        assert s_logger._write({"event": "custom", "bad": cyclic}) is False

        # Simulated POSIX: failing os.fdopen must close raw fd via os.close and return False
        failed_fds: list[int] = []
        closed_fds: list[int] = []
        real_close = os.close

        def tracking_close(fd: int) -> None:
            closed_fds.append(fd)
            real_close(fd)

        def failing_fdopen(fd: int, *_args, **_kwargs):
            failed_fds.append(fd)
            raise ValueError("simulated fdopen failure")

        monkeypatch.setattr(audit_mod, "is_posix", lambda: True)
        monkeypatch.setattr(audit_mod.os, "fdopen", failing_fdopen)
        monkeypatch.setattr(audit_mod.os, "close", tracking_close)
        assert s_logger._write({"event": "error", "stage": "posix", "error": "should close fd"}) is False
        assert len(failed_fds) == 1
        assert failed_fds[0] in closed_fds

    def test_audit_logger_shared_path_lock_weakref_eviction_and_posix_flock(self, tmp_path, monkeypatch, caplog):
        import gc
        import logging
        import threading
        from types import SimpleNamespace

        from sysadmin.shared import atomic_io
        from sysadmin.storage import audit as audit_mod

        audit_dir = tmp_path / "logs"
        audit_dir.mkdir()
        audit_path = audit_dir / "shared_audit.jsonl"
        alt_path = audit_dir / ".." / "logs" / "shared_audit.jsonl"

        logger_a = AuditLogger(str(audit_path), max_bytes=1200, backup_count=5)
        logger_b = AuditLogger(str(alt_path), max_bytes=1200, backup_count=5)
        assert logger_a._lock is logger_b._lock
        resolved_key = audit_path.resolve(strict=False)
        assert resolved_key in audit_mod._PATH_LOCKS

        results: list[bool] = []
        results_lock = threading.Lock()
        barrier = threading.Barrier(6)

        def worker(tid: int, active: AuditLogger) -> None:
            barrier.wait()
            for seq in range(20):
                ok = active._write(
                    {"event": "error", "stage": f"multi:{tid}", "error": f"msg-{tid}-{seq}-" + ("b" * 30)}
                )
                with results_lock:
                    results.append(ok)

        threads = [threading.Thread(target=worker, args=(i, logger_a if i % 2 == 0 else logger_b)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(results) == 120
        assert all(results)
        log_files = [audit_path] + [audit_dir / f"shared_audit.jsonl.{i}" for i in range(1, 6)]
        parsed_count = 0
        for lf in log_files:
            if lf.is_file():
                for line in lf.read_text(encoding="utf-8").splitlines():
                    parsed = json.loads(line)
                    assert parsed["event"] == "error"
                    parsed_count += 1
        assert parsed_count > 0

        # Ordering check: flock LOCK_EX wraps _rotate_if_needed(), followed by LOCK_UN
        events: list[str] = []
        fake_fcntl = SimpleNamespace(
            LOCK_EX=2,
            LOCK_UN=8,
            flock=lambda _fd, op: events.append("LOCK_EX" if op == 2 else "LOCK_UN"),
        )
        orig_rotate = logger_a._rotate_if_needed

        def tracking_rotate(incoming_bytes: int) -> None:
            events.append("rotate")
            orig_rotate(incoming_bytes)

        monkeypatch.setattr(atomic_io, "fcntl", fake_fcntl)
        monkeypatch.setattr(logger_a, "_rotate_if_needed", tracking_rotate)
        assert logger_a._write({"event": "error", "stage": "order", "error": "ok"}) is True
        assert events == ["LOCK_EX", "rotate", "LOCK_UN"]

        # Rotation chmod check uses shared is_posix() helper
        rot_path = audit_dir / "rot_chmod.jsonl"
        rot_logger = AuditLogger(str(rot_path), max_bytes=10, backup_count=2)
        rot_path.write_text('{"event":"old"}\n', encoding="utf-8")
        chmod_calls: list[tuple[str, int]] = []
        monkeypatch.setattr(audit_mod, "is_posix", lambda: True)
        monkeypatch.setattr(audit_mod.os, "chmod", lambda p, m: chmod_calls.append((str(p), m)))
        rot_logger._rotate_if_needed(20)
        assert any(path.endswith("rot_chmod.jsonl.1") and mode == 0o600 for path, mode in chmod_calls)

        # Degrades cleanly with a single warning when flock raises OSError
        warn_path = audit_dir / "warn_flock.jsonl"
        warn_logger = AuditLogger(str(warn_path))
        failing_fcntl = SimpleNamespace(
            LOCK_EX=2,
            LOCK_UN=8,
            flock=MagicMock(side_effect=OSError("flock unsupported")),
        )
        monkeypatch.setattr(atomic_io, "fcntl", failing_fcntl)
        with caplog.at_level(logging.WARNING, logger="sysadmin.storage.audit"):
            assert warn_logger._write({"event": "error", "stage": "warn", "error": "first"}) is True
            assert warn_logger._write({"event": "error", "stage": "warn", "error": "second"}) is True
        lock_warnings = [r for r in caplog.records if "AuditLogger file lock unavailable" in r.getMessage()]
        assert len(lock_warnings) == 1

        # Dropping all instances allows WeakValueDictionary to evict unused path locks
        ephemeral_path = audit_dir / "ephemeral_audit.jsonl"
        ephemeral_key = ephemeral_path.resolve(strict=False)
        ephemeral_logger = AuditLogger(str(ephemeral_path))
        assert ephemeral_key in audit_mod._PATH_LOCKS
        del ephemeral_logger
        gc.collect()
        assert ephemeral_key not in audit_mod._PATH_LOCKS

    def test_state_store_load_guards_non_finite_bool_and_negative_schema_version(self, tmp_path):
        from sysadmin.shared.audit_io import parse_non_negative_int
        from sysadmin.storage.state import STATE_SCHEMA_VERSION

        assert parse_non_negative_int(10**5000, 0) == 10**5000
        assert parse_non_negative_int("9" * 5000, 0) == 0
        assert parse_non_negative_int(None, 7) == 7
        assert parse_non_negative_int("", 7) == 7
        assert parse_non_negative_int(10.0, 0) == 10
        assert parse_non_negative_int(10.9, 7) == 7
        assert parse_non_negative_int(-1, 7) == 7
        assert parse_non_negative_int(True, 7) == 7

        state_path = tmp_path / "version_state.json"
        store = StateStore(state_path)
        for raw_ver in ("Infinity", "-Infinity", "NaN", "true", "false", "-3", "2.7"):
            state_path.write_text(f'{{"version": {raw_ver}, "targets": {{}}}}', encoding="utf-8")
            assert store.load()["version"] == STATE_SCHEMA_VERSION

        state_path.write_text('{"version": "2", "targets": {}}', encoding="utf-8")
        assert store.load()["version"] == 2
        state_path.write_text('{"version": 0, "targets": {}}', encoding="utf-8")
        assert store.load()["version"] == 0


class TestP04StateStoreAckSeqAndLostUpdateRaces:
    def test_concurrent_external_ack_survives_sibling_persist_recovery_and_telegram_poll(self, tmp_path):
        from sysadmin.services.chatops_service import ChatOpsManager

        audit_path = tmp_path / "audit.jsonl"
        state_path = tmp_path / "state.json"
        store = StateStore(state_path)
        audit = AuditLogger(str(audit_path), mode="enforce")
        exe = SecureExecutor(
            audit,
            dry_run=True,
            allowed_services=["svc-a.service", "svc-b.service"],
            automated=True,
        )

        class _MultiSvcPlugin(DomainPlugin):
            name = "systemd"
            remediation_tiers = ("service_restart",)

            def __init__(self):
                self.recovered_targets: set[str] = set()

            def poll(self):
                return []

            def verify(self, target: str) -> PluginVerification:
                return PluginVerification(recovered=target in self.recovered_targets)

            def reset_target(self, target: str) -> None:
                pass

        plugin = _MultiSvcPlugin()
        tg_updates = [
            {
                "update_id": 500,
                "message": {"chat": {"id": 55501}, "from": {"id": 9001}, "text": "status"},
            }
        ]

        def fake_http(url: str, _payload: dict, _headers=None, _timeout=5.0):
            if url.endswith("/getUpdates"):
                batch = list(tg_updates)
                tg_updates.clear()
                return 200, {"ok": True, "result": batch}
            return 200, {"ok": True, "result": {"message_id": 1}}

        chatops = ChatOpsManager(
            telegram_bot_token="tok",
            telegram_chat_id="55501",
            http_post=fake_http,
        )
        clock = [1000.0]
        orch = MultiDomainOrchestrator(
            plugins=[plugin],
            executor=exe,
            audit=audit,
            diagnoser=MagicMock(),
            state_store=store,
            chatops=chatops,
            cooldown=300.0,
            post_reset_sleep=0.0,
            dry_run=False,
            clock=lambda: clock[0],
        )

        # Halt both A and B and record active cooldown timestamps on both
        tr_a = orch._get_tracker("systemd", "svc-a.service")
        tr_b = orch._get_tracker("systemd", "svc-b.service")
        tr_a.mark_escalated(clock[0], reason="A failed")
        tr_b.mark_escalated(clock[0], reason="B failed")
        orch._state_coordinator.record_action("systemd", "svc-a.service", clock[0])
        orch._state_coordinator.record_action("systemd", "svc-b.service", clock[0])
        orch._state_coordinator.persist(clock[0])

        # External CLI ack clears A (halted=False, last_action_ts=0.0, ack_seq=1)
        ok, _msg = store.ack("systemd:svc-a.service")
        assert ok is True
        disk_after_ack = store.load()["targets"]["systemd:svc-a.service"]
        assert disk_after_ack["halted"] is False
        assert disk_after_ack["last_action_ts"] == 0.0
        assert disk_after_ack["ack_seq"] == 1

        # Daemon has NOT synced A yet: persists B, recovers B, and polls Telegram (offset advances -> persist)
        clock[0] += 10.0
        orch._state_coordinator.persist(clock[0])
        plugin.recovered_targets.add("svc-b.service")
        orch.run_once()

        # Target A must remain unhalted and unthrottled on disk AND in memory
        assert tr_a.halted is False
        assert tr_a.ack_seq == 1
        assert orch._is_throttled("systemd", "svc-a.service", clock[0]) is False
        final_a = store.load()["targets"]["systemd:svc-a.service"]
        assert final_a["halted"] is False
        assert final_a["last_action_ts"] == 0.0
        assert final_a["ack_seq"] == 1

    def test_rehalt_after_external_ack_and_sync_survives_persist_and_daemon_restart(self, tmp_path):
        audit_path = tmp_path / "audit.jsonl"
        state_path = tmp_path / "state.json"
        store = StateStore(state_path)
        audit = AuditLogger(str(audit_path), mode="enforce")
        exe = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"], automated=True)

        clock = [2000.0]
        orch = MultiDomainOrchestrator(
            plugins=[_StubServicePlugin()],
            executor=exe,
            audit=audit,
            diagnoser=MagicMock(),
            state_store=store,
            cooldown=300.0,
            post_reset_sleep=0.0,
            dry_run=True,
            clock=lambda: clock[0],
        )

        # 1. Halt nginx.service and persist
        tr = orch._get_tracker("systemd", "nginx.service")
        tr.mark_escalated(clock[0], reason="first failure")
        orch._state_coordinator.record_action("systemd", "nginx.service", clock[0])
        orch._state_coordinator.persist(clock[0])

        # 2. External CLI ack increments disk ack_seq to 1
        ok, _ = store.ack("systemd:nginx.service")
        assert ok is True

        # 3. Daemon syncs external ack -> adopts ack_seq=1, clears halt and cooldown
        orch._state_coordinator.sync_external_ack("systemd", "nginx.service")
        assert tr.halted is False
        assert tr.ack_seq == 1
        assert orch._is_throttled("systemd", "nginx.service", clock[0] + 5.0) is False

        # 4. Target fails again and re-halts -> persist MUST keep the new halt on disk (no re-halt clobber!)
        clock[0] += 20.0
        tr.mark_escalated(clock[0], reason="second failure")
        orch._state_coordinator.persist(clock[0])
        saved = store.load()["targets"]["systemd:nginx.service"]
        assert saved["halted"] is True
        assert saved["halt_reason"] == "second failure"
        assert saved["ack_seq"] == 1

        # 5. Daemon restarts -> load() restores ack_seq=1 -> subsequent persist() preserves halt
        orch2 = MultiDomainOrchestrator(
            plugins=[_StubServicePlugin()],
            executor=exe,
            audit=audit,
            diagnoser=MagicMock(),
            state_store=store,
            cooldown=300.0,
            post_reset_sleep=0.0,
            dry_run=True,
            clock=lambda: clock[0],
        )
        tr2 = orch2._get_tracker("systemd", "nginx.service")
        assert tr2.halted is True
        assert tr2.ack_seq == 1
        orch2._state_coordinator.persist(clock[0] + 5.0)
        assert store.load()["targets"]["systemd:nginx.service"]["halted"] is True
        assert store.load()["targets"]["systemd:nginx.service"]["ack_seq"] == 1


class TestP22AckNormalizationAndSkipVerifyEscalation:
    def test_ack_systemd_short_name_normalizes_service_suffix(self, tmp_path):
        state_path = tmp_path / "state.json"
        store = StateStore(state_path)
        store.save(
            {
                "version": 1,
                "mode": "enforce",
                "targets": {
                    "systemd:nginx.service": {
                        "domain": "systemd",
                        "target": "nginx.service",
                        "halted": True,
                        "halt_reason": "exhausted",
                        "halted_at": 100.0,
                        "escalated_until": 5000.0,
                        "last_action_ts": 100.0,
                    }
                },
            }
        )
        ok, msg = store.ack("systemd:nginx")
        assert ok is True
        assert "systemd:nginx.service" in msg
        entry = store.load()["targets"]["systemd:nginx.service"]
        assert entry["halted"] is False
        assert entry["last_action_ts"] == 0.0
        assert entry["ack_seq"] == 1

    def test_skip_verify_escalates_on_repeated_failed_executions(self, tmp_path):
        audit_path = tmp_path / "audit.jsonl"
        audit = AuditLogger(str(audit_path), mode="enforce")
        exe = SecureExecutor(audit, dry_run=False, allowed_services=["nginx.service"], automated=True)
        plugin = _StubServicePlugin(verify_recovered=False, logs="segfault")

        clock = [1000.0]
        orch = MultiDomainOrchestrator(
            plugins=[plugin],
            executor=exe,
            audit=audit,
            diagnoser=MagicMock(
                return_value=DiagnosisResult(issue_detected=True, issue_type="service_crash", severity="critical")
            ),
            cooldown=0.0,
            post_reset_sleep=0.0,
            max_escalation_attempts=2,
            skip_verify=True,
            dry_run=False,
            clock=lambda: clock[0],
        )

        # Simulate non-permission execution failure (rc=1) twice -> must escalate on attempt #2
        with (
            patch(
                "sysadmin.clients.executor.subprocess.run",
                return_value=subprocess.CompletedProcess(["sudo"], 1, stdout="", stderr="Job for nginx.service failed"),
            ),
            patch("sysadmin.clients.notifier.EscalationNotifier.send_detailed") as mock_alert,
        ):
            mock_alert.return_value = SimpleNamespace(notified=True, webhook_notified=True, desktop_notified=False)
            assert orch.handle_event(plugin.poll()[0]) == "unrecovered"
            clock[0] += 10.0
            assert orch.handle_event(plugin.poll()[0]) == "escalated"

        tr = orch._get_tracker("systemd", "nginx.service")
        assert tr.halted is True
        records = [json.loads(ln) for ln in audit_path.read_text(encoding="utf-8").splitlines()]
        assert any(r["event"] == "escalation" and "--skip-verify" in r["reason"] for r in records)


class TestP23SystemdNotifyAndHeartbeatSafeExecutor:
    def test_sd_notify_sends_ready_and_watchdog_datagrams_and_handles_abstract_sockets(
        self, tmp_path, monkeypatch
    ):
        import socket

        from sysadmin.services.orchestrator import sd_notify

        # 1. Unset NOTIFY_SOCKET returns False cleanly
        monkeypatch.delenv("NOTIFY_SOCKET", raising=False)
        assert sd_notify("READY=1") is False

        # 2. Real AF_UNIX SOCK_DGRAM round-trip when supported by OS (Linux/macOS)
        if hasattr(socket, "AF_UNIX"):
            sock_path = tmp_path / "notify.sock"
            srv = None
            try:
                srv = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
                srv.bind(str(sock_path))
                srv.settimeout(1.0)
                monkeypatch.setenv("NOTIFY_SOCKET", str(sock_path))
                assert sd_notify("READY=1") is True
                assert sd_notify("WATCHDOG=1") is True
                assert srv.recv(64) == b"READY=1"
                assert srv.recv(64) == b"WATCHDOG=1"
            except OSError:
                # Windows AF_UNIX does not support SOCK_DGRAM; covered by mocked AF_UNIX test below
                pass
            finally:
                if srv is not None:
                    srv.close()

        # 3. Cross-platform verification of AF_UNIX SOCK_DGRAM + abstract @socket translation
        sent_packets: list[tuple[bytes, str]] = []

        class _FakeUnixSock:
            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def sendto(self, data: bytes, addr: str) -> int:
                sent_packets.append((data, addr))
                return len(data)

        from sysadmin.services import orchestrator as orch_mod

        fake_af_unix = getattr(socket, "AF_UNIX", 1)
        monkeypatch.setattr(orch_mod.socket, "AF_UNIX", fake_af_unix, raising=False)
        with patch("sysadmin.services.orchestrator.socket.socket", return_value=_FakeUnixSock()) as mock_sock:
            monkeypatch.setenv("NOTIFY_SOCKET", "@/run/systemd/notify")
            assert sd_notify("READY=1") is True
            assert sd_notify("WATCHDOG=1") is True

        assert mock_sock.call_args_list[0][0] == (fake_af_unix, socket.SOCK_DGRAM)
        assert sent_packets == [
            (b"READY=1", "\0/run/systemd/notify"),
            (b"WATCHDOG=1", "\0/run/systemd/notify"),
        ]

    def test_orchestrator_run_loop_emits_ready_and_watchdog_during_idle_sleep_and_remediation(self, tmp_path):
        audit_path = tmp_path / "audit.jsonl"
        audit = AuditLogger(str(audit_path), mode="enforce")
        exe = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"], automated=True)

        # Idle plugin: 2 cycles with chunked sleep (interval=0.18s, watchdog_slice_sec=0.05s)
        class _IdlePlugin(DomainPlugin):
            name = "systemd"
            remediation_tiers = ("service_restart",)

            def poll(self):
                return []

            def verify(self, target: str) -> PluginVerification:
                return PluginVerification(recovered=True)

            def reset_target(self, target: str) -> None:
                pass

        events: list[str] = []
        orch = MultiDomainOrchestrator(
            plugins=[_IdlePlugin()],
            executor=exe,
            audit=audit,
            diagnoser=MagicMock(),
            interval=0.18,
            cooldown=0.0,
            post_reset_sleep=0.0,
            dry_run=True,
            sd_notify_fn=lambda s: (events.append(s), True)[1],
            watchdog_slice_sec=0.05,
        )
        orch.run_loop(max_cycles=2)
        assert events[0] == "READY=1"
        assert events.count("WATCHDOG=1") >= 5

        # Remediation path emits WATCHDOG=1 around LLM, execute, chunked post_reset_sleep, and verify
        rem_events: list[str] = []
        plugin_fail = _StubServicePlugin(verify_recovered=True, logs="segfault")
        orch_rem = MultiDomainOrchestrator(
            plugins=[plugin_fail],
            executor=exe,
            audit=audit,
            diagnoser=MagicMock(
                return_value=DiagnosisResult(issue_detected=True, issue_type="service_crash", severity="critical")
            ),
            interval=0.0,
            cooldown=0.0,
            post_reset_sleep=0.14,
            dry_run=True,
            sd_notify_fn=lambda s: (rem_events.append(s), True)[1],
            watchdog_slice_sec=0.05,
        )
        assert orch_rem.handle_event(plugin_fail.poll()[0]) == "recovered"
        assert rem_events.count("WATCHDOG=1") >= 6

    def test_executor_run_single_cmd_heartbeat_popen_drains_large_output_and_reaps_timeout(self, tmp_path):
        audit = AuditLogger(str(tmp_path / "audit.jsonl"), mode="enforce")
        exe = SecureExecutor(audit, dry_run=False, automated=True)

        # 1. Slow subprocess emitting >64 KiB stdout -> completes cleanly without pipe deadlock + fires heartbeats
        beats: list[float] = []
        slow_script = (
            "import sys, time; "
            "sys.stdout.write('A' * 70000); sys.stdout.flush(); "
            "time.sleep(0.25); "
            "sys.stdout.write('DONE\\n')"
        )
        ok, rc, err = exe._run_single_cmd(
            [sys.executable, "-c", slow_script],
            timeout=5.0,
            heartbeat_cb=lambda: beats.append(time.monotonic()),
            heartbeat_interval=0.05,
        )
        assert ok is True
        assert rc == 0
        assert err == ""
        assert len(beats) >= 2

        # 2. Timeout in heartbeat Popen path kills and reaps process cleanly
        timeout_beats: list[float] = []
        ok_t, rc_t, err_t = exe._run_single_cmd(
            [sys.executable, "-c", "import time; time.sleep(10)"],
            timeout=0.18,
            heartbeat_cb=lambda: timeout_beats.append(time.monotonic()),
            heartbeat_interval=0.05,
        )
        assert ok_t is False
        assert rc_t == -1
        assert "timed out" in err_t.lower()
        assert len(timeout_beats) >= 1

        # 3. heartbeat_cb=None keeps subprocess.run path intact (preserving existing test mocks)
        with patch(
            "sysadmin.clients.executor.subprocess.run",
            return_value=subprocess.CompletedProcess(["echo"], 0, stdout="ok", stderr=""),
        ) as mock_run:
            assert exe._run_single_cmd(["echo", "ok"], timeout=10) == (True, 0, "")
            mock_run.assert_called_once()

    def test_systemd_unit_files_set_type_notify_and_watchdog_180(self):
        repo_root = Path(__file__).resolve().parent.parent
        for rel in (
            "deploy/sysadmin.service",
            "deploy/ansible/roles/sysadmin_agent/templates/sysadmin.service.j2",
        ):
            content = (repo_root / rel).read_text(encoding="utf-8")
            assert "Type=notify" in content, f"Missing Type=notify in {rel}"
            assert "WatchdogSec=180" in content, f"Missing WatchdogSec=180 in {rel}"
            assert "Type=simple" not in content, f"Stale Type=simple in {rel}"

    def test_chatops_approval_emits_watchdog_heartbeats_during_exec_sleep_and_verify(self, tmp_path):
        from sysadmin.clients.chatops import OperatorAction
        from sysadmin.services.chatops_service import ChatOpsManager

        audit = AuditLogger(str(tmp_path / "audit.jsonl"), mode="enforce")
        exe = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"], automated=True)
        chatops = ChatOpsManager(telegram_bot_token="tok", telegram_chat_id="55501")
        ticket = chatops.create_ticket(
            incident_id="inc-wd-1",
            domain="systemd",
            target="nginx.service",
            diagnosis={"issue_detected": True, "issue_type": "service_crash", "severity": "critical"},
            proposed_action="service_restart",
            reason="crashed",
        )

        # 1. With sd_notify enabled: forwards heartbeat_cb, emits WATCHDOG=1 around execute, chunked sleep, and verify
        seen_heartbeats: list[object] = []
        orig_execute_detailed = exe.execute_detailed

        def spy_execute_detailed(*args, **kwargs):
            seen_heartbeats.append(kwargs.get("heartbeat_cb"))
            cb = kwargs.get("heartbeat_cb")
            if callable(cb):
                cb()
            return orig_execute_detailed(*args, **kwargs)

        events: list[str] = []
        plugin = _StubServicePlugin(verify_recovered=True, logs="segfault")
        orch = MultiDomainOrchestrator(
            plugins=[plugin],
            executor=exe,
            audit=audit,
            diagnoser=MagicMock(),
            chatops=chatops,
            interval=0.0,
            cooldown=0.0,
            post_reset_sleep=0.14,
            dry_run=False,
            sd_notify_fn=lambda s: (events.append(s), True)[1],
            watchdog_slice_sec=0.05,
        )

        with patch.object(exe, "execute_detailed", side_effect=spy_execute_detailed):
            outcome = orch.process_chatops_action(
                OperatorAction(verb="approve", token=ticket.token, actor="telegram:42")
            )

        assert outcome.ok is True
        assert outcome.executed is True
        assert outcome.recovered is True
        assert len(seen_heartbeats) == 1 and callable(seen_heartbeats[0])
        # Pre-exec + heartbeat_cb + post-exec + >=2 chunked sleep slices + post-verify
        assert events.count("WATCHDOG=1") >= 6

        # 2. Without sd_notify enabled: does NOT pass heartbeat_cb (preserves subprocess.run path for existing mocks)
        ticket2 = chatops.create_ticket(
            incident_id="inc-wd-2",
            domain="systemd",
            target="nginx.service",
            diagnosis={"issue_detected": True, "issue_type": "service_crash", "severity": "critical"},
            proposed_action="service_restart",
            reason="crashed again",
        )
        seen_no_sd: list[object] = []

        def spy_no_sd(*args, **kwargs):
            seen_no_sd.append(kwargs.get("heartbeat_cb"))
            return orig_execute_detailed(*args, **kwargs)

        orch_no_sd = MultiDomainOrchestrator(
            plugins=[plugin],
            executor=exe,
            audit=audit,
            diagnoser=MagicMock(),
            chatops=chatops,
            interval=0.0,
            cooldown=0.0,
            post_reset_sleep=0.0,
            dry_run=False,
        )
        with (
            patch.dict("os.environ", {"NOTIFY_SOCKET": ""}),
            patch.object(exe, "execute_detailed", side_effect=spy_no_sd),
        ):
            outcome2 = orch_no_sd.process_chatops_action(
                OperatorAction(verb="approve", token=ticket2.token, actor="telegram:42")
            )

        assert outcome2.ok is True
        assert seen_no_sd == [None]

    def test_executor_forwards_heartbeat_cb_and_terminates_posix_process_group(self, tmp_path):
        from sysadmin.clients.executor import _terminate_popen

        # 1. F41: execute_for_target() and execute() forward heartbeat_cb to execute_detailed()
        audit = AuditLogger(str(tmp_path / "audit.jsonl"), mode="enforce")
        exe = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"], allowed_interfaces=["wlP9s9"])
        hb = lambda: None  # noqa: E731
        seen: list[object] = []
        orig = exe.execute_detailed

        def spy(*args, **kwargs):
            seen.append(kwargs.get("heartbeat_cb"))
            return orig(*args, **kwargs)

        with patch.object(exe, "execute_detailed", side_effect=spy):
            assert exe.execute_for_target("service_restart", "nginx.service", "manual", heartbeat_cb=hb) is True
            assert exe.execute("wifi_up", "wlP9s9", "manual", heartbeat_cb=hb) is True
        assert seen == [hb, hb]

        # 2. F42: _terminate_popen kills process group on POSIX and falls back to proc.kill() cleanly
        fake_proc = MagicMock()
        fake_proc.pid = 4242
        fake_proc.poll.side_effect = [None, None, None]
        fake_proc.communicate.return_value = ("", "")
        with (
            patch("sysadmin.clients.executor.os.name", "posix"),
            patch("sysadmin.clients.executor.signal.SIGKILL", 9, create=True),
            patch("sysadmin.clients.executor.os.getpgid", return_value=4242, create=True) as mock_getpgid,
            patch("sysadmin.clients.executor.os.killpg", side_effect=PermissionError("setuid sudo"), create=True) as mock_killpg,
        ):
            _terminate_popen(fake_proc)
        mock_getpgid.assert_called_once_with(4242)
        mock_killpg.assert_called_once()
        fake_proc.kill.assert_called_once()
        fake_proc.communicate.assert_called_once_with(timeout=5)


