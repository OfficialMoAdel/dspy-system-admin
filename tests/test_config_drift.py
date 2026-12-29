"""Tests for P3-1: Deterministic Config-Drift Gate (mtime + SHA-256 checksum tracking)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sysadmin import cli
from sysadmin.clients.executor import SecureExecutor
from sysadmin.config import AppConfig
from sysadmin.plugins.base import DomainPlugin, IncidentEvent, PluginVerification
from sysadmin.services.config_drift import (
    ChangedConfigFile,
    ConfigDriftGate,
    ConfigDriftResult,
    parse_config_drift_paths,
)
from sysadmin.services.incidents import query_incidents
from sysadmin.services.orchestrator import MultiDomainOrchestrator
from sysadmin.services.policy import PolicyEngine
from sysadmin.services.report import format_report, generate_report
from sysadmin.services.signatures import ActionDecision, DiagnosisResult
from sysadmin.storage.audit import AuditLogger


def _set_mtime(path: Path, epoch_sec: float) -> None:
    os.utime(path, (epoch_sec, epoch_sec))


class _StubSystemdPlugin(DomainPlugin):
    name = "systemd"
    known_issues = "service_crash"
    remediation_tiers = ("service_restart",)
    allowed_action_names = ("service_restart",)

    def __init__(self, target: str = "nginx.service", auto_allowed: bool = True):
        self.target = target
        self.auto_allowed = auto_allowed
        self.allowed_services = {target} if auto_allowed else set()
        self.emitted = False

    def poll(self) -> list[IncidentEvent]:
        if self.emitted:
            return []
        self.emitted = True
        return [
            IncidentEvent(
                domain="systemd",
                target=self.target,
                metrics={"unit": self.target, "active_state": "failed", "sub_state": "failed"},
                recent_logs="nginx worker exited with status 1",
                auto_remediate_allowed=self.auto_allowed,
            )
        ]

    def verify(self, target: str) -> PluginVerification:
        return PluginVerification(recovered=True, details={"unit": target, "active_state": "active"})

    def reset_target(self, target: str) -> None:
        pass


class TestParseConfigDriftPaths:
    def test_parses_service_mappings_semicolons_and_wildcards(self):
        parsed = parse_config_drift_paths(
            "nginx=/etc/nginx;/etc/ssl/nginx,postgresql.service=/etc/postgresql,/etc/shared.conf"
        )
        assert parsed == {
            "nginx.service": ["/etc/nginx", "/etc/ssl/nginx"],
            "postgresql.service": ["/etc/postgresql"],
            "*": ["/etc/shared.conf"],
        }

    def test_parses_mapping_and_list_inputs(self):
        assert parse_config_drift_paths({"redis": ["/etc/redis"]}) == {"redis.service": ["/etc/redis"]}
        assert parse_config_drift_paths(["docker=/etc/docker", "*=/etc/common"]) == {
            "docker.service": ["/etc/docker"],
            "*": ["/etc/common"],
        }


class TestConfigDriftGateCore:
    def test_cold_start_flags_recent_mtime_and_ignores_old_files(self, tmp_path):
        cfg_dir = tmp_path / "nginx"
        cfg_dir.mkdir()
        old_conf = cfg_dir / "mime.types"
        new_conf = cfg_dir / "nginx.conf"
        old_conf.write_text("types {}", encoding="utf-8")
        new_conf.write_text("worker_processes auto;", encoding="utf-8")

        now = 1_700_000_000.0
        _set_mtime(old_conf, now - 7200.0)  # 2h ago -> outside 900s window
        _set_mtime(new_conf, now - 120.0)  # 2m ago -> inside 900s window

        gate = ConfigDriftGate(
            {"nginx.service": [str(cfg_dir)]},
            window_sec=900.0,
            include_defaults=False,
            clock=lambda: now,
        )
        res = gate.check("nginx.service")
        assert res.drifted is True
        assert len(res.changed_files) == 1
        assert res.changed_files[0].path == str(new_conf)
        assert res.changed_files[0].change_type == "recent_mtime"
        assert res.changed_files[0].age_sec == 120.0
        assert res.changed_files[0].sha256 is not None

    def test_live_checksum_modification_caught_even_with_preserved_mtime(self, tmp_path):
        cfg_dir = tmp_path / "nginx"
        cfg_dir.mkdir()
        conf = cfg_dir / "nginx.conf"
        conf.write_text("worker_processes 1;", encoding="utf-8")

        clock = [1_700_000_000.0]
        old_mtime = clock[0] - 3600.0
        _set_mtime(conf, old_mtime)

        gate = ConfigDriftGate(
            {"nginx.service": [str(cfg_dir)]},
            window_sec=900.0,
            include_defaults=False,
            clock=lambda: clock[0],
        )
        gate.prime(["nginx.service"])
        assert gate.check("nginx.service").drifted is False

        # Edit content but restore the old mtime (simulating atomic copy / preserved timestamp)
        clock[0] += 60.0
        conf.write_text("worker_processes 4; # bad edit", encoding="utf-8")
        _set_mtime(conf, old_mtime)

        res = gate.check("nginx.service")
        assert res.drifted is True
        assert res.changed_files[0].change_type == "modified"
        assert res.changed_files[0].path == str(conf)

    def test_touch_without_content_change_does_not_false_positive(self, tmp_path):
        cfg_dir = tmp_path / "nginx"
        cfg_dir.mkdir()
        conf = cfg_dir / "nginx.conf"
        conf.write_text("worker_processes 2;", encoding="utf-8")

        clock = [1_700_000_000.0]
        _set_mtime(conf, clock[0] - 3600.0)

        gate = ConfigDriftGate(
            {"nginx.service": [str(cfg_dir)]},
            window_sec=900.0,
            include_defaults=False,
            clock=lambda: clock[0],
        )
        gate.prime(["nginx.service"])

        # Pure mtime bump with identical bytes
        clock[0] += 100.0
        _set_mtime(conf, clock[0])
        assert gate.check("nginx.service").drifted is False

    def test_added_and_deleted_files_trigger_drift_and_expire_after_window(self, tmp_path):
        cfg_dir = tmp_path / "nginx"
        cfg_dir.mkdir()
        base_conf = cfg_dir / "nginx.conf"
        base_conf.write_text("events {}", encoding="utf-8")

        clock = [1_700_000_000.0]
        _set_mtime(base_conf, clock[0] - 7200.0)

        gate = ConfigDriftGate(
            {"nginx.service": [str(cfg_dir)]},
            window_sec=900.0,
            include_defaults=False,
            clock=lambda: clock[0],
        )
        gate.prime(["nginx.service"])
        assert gate.check("nginx.service").drifted is False

        # 1. Add a new file inside watched dir
        clock[0] += 30.0
        extra_conf = cfg_dir / "site.conf"
        extra_conf.write_text("server { listen 80; }", encoding="utf-8")
        res_add = gate.check("nginx.service")
        assert res_add.drifted is True
        assert res_add.changed_files[0].change_type == "added"

        # 2. Advance past window -> drift expires cleanly
        clock[0] += 901.0
        assert gate.check("nginx.service").drifted is False

        # 3. Delete the file -> triggers deleted drift
        clock[0] += 10.0
        extra_conf.unlink()
        res_del = gate.check("nginx.service")
        assert res_del.drifted is True
        assert res_del.changed_files[0].change_type == "deleted"
        assert res_del.changed_files[0].sha256 is None

    def test_instanced_unit_inherits_base_service_paths_and_skips_git_dirs(self, tmp_path):
        cfg_dir = tmp_path / "nginx"
        git_dir = cfg_dir / ".git"
        git_dir.mkdir(parents=True)
        (git_dir / "index").write_text("git-meta", encoding="utf-8")

        site_conf = cfg_dir / "site.conf"
        site_conf.write_text("server {}", encoding="utf-8")

        now = 1_700_000_000.0
        _set_mtime(git_dir / "index", now - 5.0)
        _set_mtime(site_conf, now - 7200.0)

        gate = ConfigDriftGate(
            {"nginx.service": [str(cfg_dir)]},
            window_sec=900.0,
            include_defaults=False,
            clock=lambda: now,
        )
        # .git/index should be ignored, so no drift yet
        assert gate.check("nginx@site.com.service").drifted is False

        # Modify real config -> instanced unit catches it
        site_conf.write_text("server { listen 443; }", encoding="utf-8")
        res = gate.check("nginx@site.com.service")
        assert res.drifted is True
        assert res.service == "nginx@site.com.service"

    def test_missing_paths_and_zero_window_are_graceful(self, tmp_path):
        missing = tmp_path / "nonexistent_dir"
        gate = ConfigDriftGate(
            {"nginx.service": [str(missing)]},
            window_sec=900.0,
            include_defaults=False,
        )
        assert gate.check("nginx.service").drifted is False

        disabled = ConfigDriftGate(
            {"nginx.service": [str(tmp_path)]},
            window_sec=0.0,
            include_defaults=False,
        )
        assert disabled.check("nginx.service").drifted is False


class TestPolicyAndOrchestratorConfigDriftGate:
    def test_policy_engine_deterministically_blocks_restart_on_config_drift(self):
        engine = PolicyEngine()
        diag = DiagnosisResult(issue_detected=True, issue_type="service_crash", severity="critical")
        drift = ConfigDriftResult(
            drifted=True,
            service="nginx.service",
            window_sec=900.0,
            watched_paths=("/etc/nginx",),
            changed_files=(
                ChangedConfigFile(path="/etc/nginx/nginx.conf", change_type="modified", age_sec=45.0),
            ),
        )

        plan = engine.decide(
            domain="systemd",
            target="nginx.service",
            diagnosis=diag,
            auto_remediate_allowed=True,
            config_drift=drift,
        )
        assert plan.action == "escalate"
        assert plan.escalate is True
        assert "[Config-Drift Gate]" in plan.reason
        assert "/etc/nginx/nginx.conf" in plan.reason

        # Non-drifted allows normal restart
        clean_drift = ConfigDriftResult(drifted=False, service="nginx.service", window_sec=900.0)
        plan_ok = engine.decide(
            domain="systemd",
            target="nginx.service",
            diagnosis=diag,
            auto_remediate_allowed=True,
            config_drift=clean_drift,
        )
        assert plan_ok.action == "service_restart"
        assert plan_ok.escalate is False

    def test_orchestrator_blocks_restart_logs_config_drift_and_escalates(self, tmp_path):
        cfg_dir = tmp_path / "etc_nginx"
        cfg_dir.mkdir()
        conf = cfg_dir / "nginx.conf"
        conf.write_text("worker_processes 1;", encoding="utf-8")

        clock = [1_700_000_000.0]
        _set_mtime(conf, clock[0] - 60.0)  # Modified 1 minute ago

        audit_path = tmp_path / "audit.jsonl"
        audit = AuditLogger(str(audit_path), mode="enforce")
        exe = SecureExecutor(audit, dry_run=False, allowed_services=["nginx.service"], automated=True)
        plugin = _StubSystemdPlugin("nginx.service")
        gate = ConfigDriftGate(
            {"nginx.service": [str(cfg_dir)]},
            window_sec=900.0,
            include_defaults=False,
            clock=lambda: clock[0],
        )

        # Even though LLM classifies as restartable service_crash, gate MUST block restart
        diag = DiagnosisResult(issue_detected=True, issue_type="service_crash", severity="critical")
        orch = MultiDomainOrchestrator(
            plugins=[plugin],
            executor=exe,
            audit=audit,
            diagnoser=MagicMock(return_value=diag),
            cooldown=0.0,
            post_reset_sleep=0.0,
            dry_run=False,
            config_drift_gate=gate,
            clock=lambda: clock[0],
        )

        with (
            patch.object(exe, "execute_detailed") as mock_exec,
            patch("sysadmin.clients.notifier.EscalationNotifier.send_detailed") as mock_alert,
        ):
            mock_alert.return_value = SimpleNamespace(notified=True, webhook_notified=True, desktop_notified=False)
            orch.run_once()

        mock_exec.assert_not_called()
        mock_alert.assert_called_once()
        assert "[Config-Drift Gate]" in mock_alert.call_args.kwargs["reason"]

        records = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert [r["event"] for r in records] == ["config_drift", "decision", "escalation"]
        assert len({r["incident_id"] for r in records}) == 1
        assert records[0]["changed_files"][0]["path"] == str(conf)

        # Verify report.py & incidents.py recognize config_drift events cleanly
        rep = generate_report(audit_path, days=0)
        assert rep["config_drifts"] == 1
        assert "Config drifts: 1" in format_report(rep)

        inc_res = query_incidents(audit_path, days=0, event="config_drift")
        assert inc_res["returned"] == 1
        assert inc_res["incidents"][0]["event_types"] == ["config_drift", "decision", "escalation"]

    def test_orchestrator_shadow_mode_and_llm_fallback_both_respect_config_drift_gate(self, tmp_path):
        cfg_dir = tmp_path / "etc_nginx"
        cfg_dir.mkdir()
        conf = cfg_dir / "nginx.conf"
        conf.write_text("server {}", encoding="utf-8")

        clock = [1_700_000_000.0]
        _set_mtime(conf, clock[0] - 30.0)

        # 1. Shadow mode logs shadow_action(would_execute="escalate") without running sudo or webhook
        shadow_audit = tmp_path / "shadow_audit.jsonl"
        audit_s = AuditLogger(str(shadow_audit), mode="shadow")
        exe_s = SecureExecutor(audit_s, dry_run=True, allowed_services=["nginx.service"], automated=True)
        gate_s = ConfigDriftGate(
            {"nginx.service": [str(cfg_dir)]},
            window_sec=900.0,
            include_defaults=False,
            clock=lambda: clock[0],
        )
        orch_s = MultiDomainOrchestrator(
            plugins=[_StubSystemdPlugin("nginx.service")],
            executor=exe_s,
            audit=audit_s,
            diagnoser=MagicMock(
                return_value=DiagnosisResult(issue_detected=True, issue_type="service_crash", severity="critical")
            ),
            cooldown=0.0,
            post_reset_sleep=0.0,
            shadow=True,
            config_drift_gate=gate_s,
            clock=lambda: clock[0],
        )
        with patch.object(exe_s, "execute_detailed") as mock_exec_s:
            orch_s.run_once()
        mock_exec_s.assert_not_called()
        s_recs = [json.loads(line) for line in shadow_audit.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert [r["event"] for r in s_recs] == ["config_drift", "decision", "shadow_action"]
        assert s_recs[2]["would_execute"] == "escalate"
        assert "[Config-Drift Gate]" in s_recs[2]["reason"]

        # 2. LLM unavailable + deterministic_fallback=True STILL blocks restart via Config-Drift Gate
        fb_audit = tmp_path / "fallback_audit.jsonl"
        audit_fb = AuditLogger(str(fb_audit), mode="enforce")
        exe_fb = SecureExecutor(audit_fb, dry_run=False, allowed_services=["nginx.service"], automated=True)
        gate_fb = ConfigDriftGate(
            {"nginx.service": [str(cfg_dir)]},
            window_sec=900.0,
            include_defaults=False,
            clock=lambda: clock[0],
        )
        orch_fb = MultiDomainOrchestrator(
            plugins=[_StubSystemdPlugin("nginx.service")],
            executor=exe_fb,
            audit=audit_fb,
            diagnoser=MagicMock(side_effect=ConnectionError("Ollama down")),
            cooldown=0.0,
            post_reset_sleep=0.0,
            dry_run=False,
            deterministic_fallback=True,
            config_drift_gate=gate_fb,
            clock=lambda: clock[0],
        )
        with (
            patch.object(exe_fb, "execute_detailed") as mock_exec_fb,
            patch("sysadmin.clients.notifier.EscalationNotifier.send_detailed") as mock_alert_fb,
        ):
            mock_alert_fb.return_value = SimpleNamespace(notified=True, webhook_notified=True, desktop_notified=False)
            orch_fb.run_once()
        mock_exec_fb.assert_not_called()
        mock_alert_fb.assert_called_once()
        assert "[Config-Drift Gate]" in mock_alert_fb.call_args.kwargs["reason"]

    def test_legacy_domain_agent_cannot_bypass_config_drift_gate(self, tmp_path):
        cfg_dir = tmp_path / "etc_nginx"
        cfg_dir.mkdir()
        conf = cfg_dir / "nginx.conf"
        conf.write_text("server {}", encoding="utf-8")

        clock = [1_700_000_000.0]
        _set_mtime(conf, clock[0] - 20.0)

        audit_path = tmp_path / "legacy_audit.jsonl"
        audit = AuditLogger(str(audit_path))
        exe = SecureExecutor(audit, dry_run=False, allowed_services=["nginx.service"], automated=True)
        gate = ConfigDriftGate(
            {"nginx.service": [str(cfg_dir)]},
            window_sec=900.0,
            include_defaults=False,
            clock=lambda: clock[0],
        )

        def legacy_agent(**_kw):
            return (
                DiagnosisResult(issue_detected=True, issue_type="service_crash", severity="critical"),
                ActionDecision(action="service_restart", confidence=0.99),
                "restart nginx",
            )

        orch = MultiDomainOrchestrator(
            plugins=[_StubSystemdPlugin("nginx.service")],
            executor=exe,
            audit=audit,
            domain_agent=legacy_agent,
            cooldown=0.0,
            post_reset_sleep=0.0,
            config_drift_gate=gate,
            clock=lambda: clock[0],
        )
        with (
            patch.object(exe, "execute_detailed") as mock_exec,
            patch("sysadmin.clients.notifier.EscalationNotifier.send_detailed") as mock_alert,
        ):
            mock_alert.return_value = SimpleNamespace(notified=True, webhook_notified=True, desktop_notified=False)
            orch.run_once()
        mock_exec.assert_not_called()
        mock_alert.assert_called_once()
        assert "[Config-Drift Gate]" in mock_alert.call_args.kwargs["reason"]


class TestAppConfigAndCliConfigDrift:
    def test_app_config_resolves_config_drift_env_and_cli_precedence(self, tmp_path):
        env_file = tmp_path / "custom.env"
        env_file.write_text(
            "SYSADMIN_CONFIG_DRIFT_WINDOW=600\n"
            "SYSADMIN_CONFIG_DRIFT_PATHS=nginx.service=/etc/nginx,postgresql.service=/etc/postgresql\n",
            encoding="utf-8",
        )

        cfg = AppConfig.load(env_path=env_file, environ={})
        assert cfg.config_drift_window == 600.0
        assert cfg.config_drift_paths == [
            "nginx.service=/etc/nginx",
            "postgresql.service=/etc/postgresql",
        ]

        cfg_cli = AppConfig.load(
            env_path=env_file,
            environ={"SYSADMIN_CONFIG_DRIFT_WINDOW": "1200"},
            cli_overrides={
                "config_drift_window": 300.0,
                "config_drift_paths": "nginx.service=/tmp/nginx",
            },
        )
        assert cfg_cli.config_drift_window == 300.0
        assert cfg_cli.config_drift_paths == ["nginx.service=/tmp/nginx"]

    def test_cli_daemon_wires_config_drift_paths_end_to_end(self, tmp_path):
        cfg_dir = tmp_path / "nginx_cfg"
        cfg_dir.mkdir()
        conf = cfg_dir / "nginx.conf"
        conf.write_text("worker_processes auto;", encoding="utf-8")

        audit_path = tmp_path / "audit.jsonl"
        state_path = tmp_path / "state.json"
        diag = DiagnosisResult(issue_detected=True, issue_type="service_crash", severity="critical")

        with (
            patch("sysadmin.services.agent.configure_lm"),
            patch("sysadmin.services.agent.IncidentDiagnoser", return_value=MagicMock(return_value=diag)),
            patch("sysadmin.clients.notifier.EscalationNotifier.send_detailed") as mock_alert,
            patch.object(
                sys,
                "argv",
                [
                    "sysadmin",
                    "daemon",
                    "--domains",
                    "systemd",
                    "--simulate",
                    "--dry-run",
                    "--interval",
                    "0",
                    "--max-failures",
                    "1",
                    "--max-cycles",
                    "2",
                    "--audit-path",
                    str(audit_path),
                    "--state-path",
                    str(state_path),
                    "--config-drift-window",
                    "900",
                    "--config-drift-paths",
                    f"nginx.service={cfg_dir}",
                ],
            ),
        ):
            mock_alert.return_value = SimpleNamespace(notified=False, webhook_notified=False, desktop_notified=False)
            cli.main()

        records = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        events = [r["event"] for r in records]
        assert "config_drift" in events
        assert "action" not in events
        assert "escalation" in events
