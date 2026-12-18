"""Offline tests for hybrid SystemdPlugin, DiskPlugin, multi-domain SecureExecutor, and MultiDomainOrchestrator."""
import json
from unittest.mock import MagicMock

from sysadmin.audit import AuditLogger
from sysadmin.executor import SecureExecutor
from sysadmin.orchestrator import MultiDomainOrchestrator
from sysadmin.plugins import DiskPlugin, SystemdPlugin, normalize_unit_name
from sysadmin.plugins.disk_plugin import parse_df_percent
from sysadmin.policy import PolicyEngine
from sysadmin.signatures import ActionDecision, DiagnosisResult


class TestSystemdHybridPlugin:
    def test_normalize_unit_name(self):
        assert normalize_unit_name("nginx") == "nginx.service"
        assert normalize_unit_name("nginx.service") == "nginx.service"
        assert normalize_unit_name("backup.timer") == "backup.timer"

    def test_monitors_all_failed_units_but_marks_whitelist_policy(self):
        scenarios = [
            {
                "failed": [
                    {"unit": "nginx.service", "result": "exit-code", "logs": "segfault"},
                    {"unit": "sshd.service", "result": "exit-code", "logs": "bad config"},
                    {"unit": "apt-daily.service", "result": "exit-code", "logs": "ignored"},
                ]
            }
        ]
        plugin = SystemdPlugin(
            allowed_services=["nginx"],
            ignored_units=["apt-daily"],
            max_failures=2,
            simulate=True,
            simulated_scenarios=scenarios,
        )
        # Poll 1: below max_failures
        assert plugin.poll() == []
        # Poll 2: triggers for both nginx (allowed) and sshd (monitor-only), skips apt-daily
        events = plugin.poll()
        by_target = {e.target: e for e in events}
        assert set(by_target.keys()) == {"nginx.service", "sshd.service"}
        assert by_target["nginx.service"].auto_remediate_allowed is True
        assert by_target["sshd.service"].auto_remediate_allowed is False
        assert "NOT in allowed_services" in by_target["sshd.service"].policy_note

    def test_policy_engine_escalates_when_monitor_only(self):
        plan = PolicyEngine().decide(
            domain="systemd",
            target="sshd.service",
            diagnosis=DiagnosisResult(
                issue_detected=True, issue_type="service_crash", severity="critical"
            ),
            auto_remediate_allowed=False,
        )
        assert plan.action == "escalate"
        assert plan.escalate is True


class TestDiskPlugin:
    def test_parse_df_percent(self):
        out = "Filesystem     1024-blocks      Used Available Capacity Mounted on\n/dev/nvme0n1p2   100000000  91000000   9000000      91% /\n"
        assert parse_df_percent(out) == 91.0
        assert parse_df_percent("header only") is None

    def test_disk_triggers_after_consecutive_anomalies_and_restricts_non_root(self):
        samples = [
            {"mount": "/", "space_pct": 90.0, "inode_pct": 20.0, "logs": "4.8G /var/log/journal"},
            {"mount": "/", "space_pct": 91.0, "inode_pct": 20.0, "logs": "4.8G /var/log/journal"},
            {"mount": "/data", "space_pct": 95.0, "inode_pct": 10.0, "logs": "db files"},
            {"mount": "/data", "space_pct": 96.0, "inode_pct": 10.0, "logs": "db files"},
        ]
        plugin = DiskPlugin(
            space_threshold=85.0,
            max_failures=2,
            simulate=True,
            simulated_samples=samples,
        )
        assert plugin.poll() == []
        ev_root = plugin.poll()
        assert len(ev_root) == 1
        assert ev_root[0].target == "/"
        assert ev_root[0].auto_remediate_allowed is True

        assert plugin.poll() == []
        ev_data = plugin.poll()
        assert len(ev_data) == 1
        assert ev_data[0].target == "/data"
        assert ev_data[0].auto_remediate_allowed is False


class TestMultiDomainExecutor:
    def test_systemd_whitelist_and_injection_blocked(self, tmp_path):
        audit = AuditLogger(str(tmp_path / "audit.jsonl"))
        ex = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"])

        assert ex.execute_for_target("service_restart", "nginx.service", "crash") is True
        assert ex.execute_for_target("service_restart", "sshd.service", "not whitelisted") is False
        assert ex.execute_for_target("service_restart", "nginx.service; rm -rf /", "injection") is False

    def test_disk_actions_only_allowed_on_root(self, tmp_path):
        audit = AuditLogger(str(tmp_path / "audit.jsonl"))
        ex = SecureExecutor(audit, dry_run=True)

        assert ex.execute_for_target("journal_vacuum", "/", "bloat") is True
        assert ex.execute_for_target("apt_clean", "/", "cache") is True
        assert ex.execute_for_target("journal_vacuum", "/data", "non-root") is False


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
