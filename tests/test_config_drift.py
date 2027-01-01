"""Tests for P3-1: Deterministic Config-Drift Gate (mtime + SHA-256 checksum tracking)."""
from __future__ import annotations

import errno
import json
import logging
import os
import stat
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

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


class TestP03ConfigDriftHardening:
    def test_aged_edit_and_addition_expire_by_mtime_while_preserved_old_mtime_package_deploy_triggers_drift(
        self, tmp_path
    ):
        cfg_dir = tmp_path / "nginx"
        cfg_dir.mkdir()
        conf = cfg_dir / "nginx.conf"
        conf.write_text("worker_processes 1;", encoding="utf-8")

        clock = [1_700_000_000.0]
        _set_mtime(conf, clock[0] - 7200.0)

        gate = ConfigDriftGate(
            {"nginx.service": [str(cfg_dir)]},
            window_sec=900.0,
            include_defaults=False,
            clock=lambda: clock[0],
        )
        gate.prime(["nginx.service"])
        assert gate.check("nginx.service").drifted is False

        # Edit on Day 10 (t0 + 100s) + add new file at t0 + 100s, then crash at t0 + 100s + window + 120s
        edit_ts = clock[0] + 100.0
        conf.write_text("worker_processes 2;", encoding="utf-8")
        _set_mtime(conf, edit_ts)
        added = cfg_dir / "site.conf"
        added.write_text("server {}", encoding="utf-8")
        _set_mtime(added, edit_ts)

        clock[0] = edit_ts + 900.0 + 120.0
        res_aged = gate.check("nginx.service")
        assert res_aged.drifted is False

        # Brand-new file dropped with a 6-month-old preserved mtime (dpkg/tar/cp -p deploy) -> MUST trigger drift!
        clock[0] += 30.0
        pkg_file = cfg_dir / "pkg_dropin.conf"
        pkg_file.write_text("gzip on;", encoding="utf-8")
        _set_mtime(pkg_file, clock[0] - 180 * 86400.0)
        res_pkg = gate.check("nginx.service")
        assert res_pkg.drifted is True
        assert res_pkg.changed_files[0].change_type == "added"
        assert res_pkg.changed_files[0].path == str(pkg_file)

        # Expires cleanly after window_sec elapses from detection time
        clock[0] += 901.0
        assert gate.check("nginx.service").drifted is False

    def test_periodic_refresh_is_stat_first_while_check_still_catches_mtime_preserved_edits(self, tmp_path):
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

        # Advance 60s with unchanged metadata -> stat-first refresh performs ZERO SHA-256 file reads
        clock[0] += 60.0
        with patch("sysadmin.services.config_drift._hash_file_sha256") as mock_hash:
            assert gate.refresh_if_due(clock[0], interval=60.0) is True
            mock_hash.assert_not_called()

        # Within interval -> no-op
        clock[0] += 10.0
        assert gate.refresh_if_due(clock[0], interval=60.0) is False

        # Mtime-preserved byte edit -> on-failure check() runs full SHA-256 and catches it!
        clock[0] += 10.0
        conf.write_text("worker_processes 9;", encoding="utf-8")
        _set_mtime(conf, old_mtime)
        res = gate.check("nginx.service")
        assert res.drifted is True
        assert res.changed_files[0].change_type == "modified"

    def test_symlinks_dangling_loops_and_non_regular_targets_safe_mocked(self, tmp_path):
        cfg_dir = tmp_path / "sites-enabled"
        cfg_dir.mkdir()
        link_file = cfg_dir / "app.conf"
        link_file.write_text("placeholder", encoding="utf-8")

        clock = [1_700_000_000.0]
        old_ns = int((clock[0] - 7200.0) * 1e9)
        link_lstat = SimpleNamespace(st_mode=stat.S_IFLNK | 0o777, st_mtime_ns=old_ns, st_size=16, st_ino=101)
        fifo_stat = SimpleNamespace(st_mode=stat.S_IFIFO | 0o600, st_mtime_ns=old_ns, st_size=0, st_ino=202)
        real_lstat = os.lstat

        def fake_lstat(p):
            if str(p) == str(link_file):
                return link_lstat
            return real_lstat(p)

        # 1. Dangling symlink (FileNotFoundError on target stat) -> tracked cleanly, no crash
        with (
            patch("sysadmin.services.config_drift.os.lstat", side_effect=fake_lstat),
            patch("sysadmin.services.config_drift.os.readlink", return_value="../sites-available/missing.conf"),
            patch.object(Path, "stat", side_effect=FileNotFoundError("dangling")),
            patch("sysadmin.services.config_drift._hash_file_sha256") as mock_hash,
        ):
            gate = ConfigDriftGate(
                {"nginx.service": [str(cfg_dir)]},
                window_sec=900.0,
                include_defaults=False,
                clock=lambda: clock[0],
            )
            gate.prime(["nginx.service"])
            mock_hash.assert_not_called()

            # Retarget symlink -> triggers drift
            clock[0] += 30.0
            with patch("sysadmin.services.config_drift.os.readlink", return_value="../sites-available/v2.conf"):
                res = gate.check("nginx.service")
                assert res.drifted is True
                assert res.changed_files[0].change_type == "modified"

        # 2. Symlink loop (ELOOP) -> handled cleanly, no crash
        with (
            patch("sysadmin.services.config_drift.os.lstat", side_effect=fake_lstat),
            patch("sysadmin.services.config_drift.os.readlink", return_value="self.conf"),
            patch.object(Path, "stat", side_effect=OSError(errno.ELOOP, "Too many symbolic links")),
        ):
            gate_loop = ConfigDriftGate(
                {"nginx.service": [str(cfg_dir)]},
                window_sec=900.0,
                include_defaults=False,
                clock=lambda: clock[0],
            )
            gate_loop.prime(["nginx.service"])
            assert gate_loop.check("nginx.service").drifted is False

        # 3. Symlink to FIFO/special file -> NEVER opened or hashed
        with (
            patch("sysadmin.services.config_drift.os.lstat", side_effect=fake_lstat),
            patch("sysadmin.services.config_drift.os.readlink", return_value="/tmp/pipe"),
            patch.object(Path, "stat", return_value=fifo_stat),
            patch("sysadmin.services.config_drift._hash_file_sha256") as mock_hash_fifo,
        ):
            gate_fifo = ConfigDriftGate(
                {"nginx.service": [str(cfg_dir)]},
                window_sec=900.0,
                include_defaults=False,
                clock=lambda: clock[0],
            )
            gate_fifo.prime(["nginx.service"])
            mock_hash_fifo.assert_not_called()

    def test_real_symlink_toggle_retarget_edit_remove_and_no_dir_recursion(self, tmp_path):
        avail = tmp_path / "sites-available"
        enabled = tmp_path / "sites-enabled"
        outside_dir = tmp_path / "outside_dir"
        avail.mkdir()
        enabled.mkdir()
        outside_dir.mkdir()

        site_a = avail / "a.conf"
        site_b = avail / "b.conf"
        site_a.write_text("server { listen 80; }", encoding="utf-8")
        site_b.write_text("server { listen 443; }", encoding="utf-8")
        nested = outside_dir / "nested.conf"
        nested.write_text("should never be walked", encoding="utf-8")

        clock = [1_700_000_000.0]
        old_ts = clock[0] - 7200.0
        for p in (site_a, site_b, nested):
            _set_mtime(p, old_ts)

        dir_link = enabled / "linked_dir"
        try:
            os.symlink(outside_dir, dir_link, target_is_directory=True)
        except OSError:
            pytest.skip("OS does not permit unprivileged symlink creation (e.g. Windows without Developer Mode)")

        gate = ConfigDriftGate(
            {"nginx.service": [str(enabled)]},
            window_sec=900.0,
            include_defaults=False,
            clock=lambda: clock[0],
        )
        gate.prime(["nginx.service"])
        # Symlinked directory must NOT be recursed
        assert str(nested) not in gate._root_files[str(enabled)]

        # 1. Add symlink -> drift ("added")
        clock[0] += 10.0
        site_link = enabled / "app.conf"
        os.symlink(site_a, site_link)
        res_add = gate.check("nginx.service")
        assert res_add.drifted is True
        assert any(f.path == str(site_link) and f.change_type == "added" for f in res_add.changed_files)

        # Expire drift
        clock[0] += 905.0
        assert gate.check("nginx.service").drifted is False

        # 2. Edit target contents -> drift ("modified")
        clock[0] += 10.0
        site_a.write_text("server { listen 8080; }", encoding="utf-8")
        res_edit = gate.check("nginx.service")
        assert res_edit.drifted is True
        assert any(f.path == str(site_link) and f.change_type == "modified" for f in res_edit.changed_files)

        clock[0] += 905.0
        assert gate.check("nginx.service").drifted is False

        # 3. Retarget symlink to site_b -> drift ("modified")
        clock[0] += 10.0
        site_link.unlink()
        os.symlink(site_b, site_link)
        res_retarget = gate.check("nginx.service")
        assert res_retarget.drifted is True
        assert any(f.path == str(site_link) and f.change_type == "modified" for f in res_retarget.changed_files)

        clock[0] += 905.0
        assert gate.check("nginx.service").drifted is False

        # 4. Remove symlink -> drift ("deleted")
        clock[0] += 10.0
        site_link.unlink()
        res_del = gate.check("nginx.service")
        assert res_del.drifted is True
        assert any(f.path == str(site_link) and f.change_type == "deleted" for f in res_del.changed_files)

    def test_permission_error_warns_at_startup_and_doctor_while_missing_paths_are_silent(
        self, tmp_path, caplog
    ):
        from sysadmin.services.doctor import run_doctor

        missing_root = tmp_path / "does_not_exist"
        secret_file = tmp_path / "redis.conf"
        secret_file.write_text("requirepass secret", encoding="utf-8")
        real_open = Path.open

        def deny_secret_open(self, *args, **kwargs):
            if str(self) == str(secret_file):
                raise PermissionError(errno.EACCES, "Permission denied", str(self))
            return real_open(self, *args, **kwargs)

        gate = ConfigDriftGate(
            {"redis.service": [str(secret_file), str(missing_root)]},
            window_sec=900.0,
            include_defaults=False,
        )
        with (
            patch.object(Path, "open", deny_secret_open),
            caplog.at_level(logging.WARNING, logger="sysadmin.services.config_drift"),
        ):
            gate.prime(["redis.service"])

        assert str(secret_file) in gate.unreadable_paths
        assert str(missing_root) not in gate.unreadable_paths
        assert any("PermissionError" in m and str(secret_file) in m for m in caplog.messages)

        # Missing paths alone produce ZERO warnings
        caplog.clear()
        gate_missing = ConfigDriftGate(
            {"nginx.service": [str(missing_root)]},
            window_sec=900.0,
            include_defaults=False,
        )
        with caplog.at_level(logging.WARNING, logger="sysadmin.services.config_drift"):
            gate_missing.prime(["nginx.service"])
        assert gate_missing.unreadable_paths == ()
        assert caplog.messages == []

        # sysadmin doctor reports [WARN] when probe returns unreadable paths
        cfg = AppConfig(domains=["systemd"], allowed_services=["redis.service"])
        results = run_doctor(
            cfg,
            service_user="sysadmin-agent",
            run_cmd=lambda _c, _t: (0, "(root) NOPASSWD: /usr/bin/systemctl restart redis.service\n", ""),
            which_fn=lambda name: f"/usr/bin/{name}",
            http_get=lambda _u, _t: (200, json.dumps({"models": [{"name": "qwen3:1.7b"}]})),
            get_groups_fn=lambda _u: {"systemd-journal"},
            platform_name="Linux",
            config_drift_probe=lambda _c: [str(secret_file)],
        )
        by_name = {r.name: r for r in results}
        assert by_name["config_drift_readability"].status == "WARN"
        assert str(secret_file) in by_name["config_drift_readability"].detail

    def test_orchestrator_primes_union_of_allowed_services_custom_paths_and_wildcard(self, tmp_path):
        custom_dir = tmp_path / "custom_app"
        wild_dir = tmp_path / "shared_cfg"
        custom_dir.mkdir()
        wild_dir.mkdir()
        (custom_dir / "app.conf").write_text("v=1", encoding="utf-8")
        (wild_dir / "global.conf").write_text("g=1", encoding="utf-8")

        clock = [1_700_000_000.0]
        _set_mtime(custom_dir / "app.conf", clock[0] - 7200.0)
        _set_mtime(wild_dir / "global.conf", clock[0] - 7200.0)

        gate = ConfigDriftGate(
            {"custom-app.service": [str(custom_dir)], "*": [str(wild_dir)]},
            window_sec=900.0,
            include_defaults=False,
            clock=lambda: clock[0],
        )

        class _AllowListSystemdPlugin(_StubSystemdPlugin):
            allowed_services = ("nginx.service",)

        audit = AuditLogger(str(tmp_path / "audit.jsonl"))
        exe = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"], automated=True)
        MultiDomainOrchestrator(
            plugins=[_AllowListSystemdPlugin("nginx.service")],
            executor=exe,
            audit=audit,
            diagnoser=MagicMock(),
            config_drift_gate=gate,
            cooldown=0.0,
            post_reset_sleep=0.0,
            dry_run=True,
            clock=lambda: clock[0],
        )
        assert str(custom_dir) in gate._initialized_roots
        assert str(wild_dir) in gate._initialized_roots

    def test_symlinked_directory_root_walks_children_and_detects_edits_and_retarget_mocked(self, tmp_path):
        root_dir = tmp_path / "nginx_link"
        root_dir.mkdir()
        conf = root_dir / "nginx.conf"
        conf.write_text("worker_processes 1;", encoding="utf-8")

        clock = [1_700_000_000.0]
        old_ts = clock[0] - 7200.0
        _set_mtime(conf, old_ts)
        old_ns = int(old_ts * 1e9)
        link_lstat = SimpleNamespace(st_mode=stat.S_IFLNK | 0o777, st_mtime_ns=old_ns, st_size=18, st_ino=501)
        real_lstat = os.lstat

        def fake_lstat(p):
            if str(p) == str(root_dir):
                return link_lstat
            return real_lstat(p)

        link_target = ["/opt/releases/v1/nginx"]
        with (
            patch("sysadmin.services.config_drift.os.lstat", side_effect=fake_lstat),
            patch("sysadmin.services.config_drift.os.readlink", side_effect=lambda _p: link_target[0]),
        ):
            gate = ConfigDriftGate(
                {"nginx.service": [str(root_dir)]},
                window_sec=900.0,
                include_defaults=False,
                clock=lambda: clock[0],
            )
            gate.prime(["nginx.service"])
            assert str(conf) in gate._root_files[str(root_dir)]
            assert str(root_dir) in gate._root_files[str(root_dir)]
            assert gate.check("nginx.service").drifted is False

            # 1. Edit child file inside symlinked directory root -> triggers modified drift
            clock[0] += 10.0
            conf.write_text("worker_processes 4;", encoding="utf-8")
            res_edit = gate.check("nginx.service")
            assert res_edit.drifted is True
            assert any(f.path == str(conf) and f.change_type == "modified" for f in res_edit.changed_files)

            # Expire drift
            clock[0] += 905.0
            assert gate.check("nginx.service").drifted is False

            # 2. Repoint root symlink target -> triggers modified drift on the root link
            clock[0] += 10.0
            link_target[0] = "/opt/releases/v2/nginx"
            res_retarget = gate.check("nginx.service")
            assert res_retarget.drifted is True
            assert any(f.path == str(root_dir) and f.change_type == "modified" for f in res_retarget.changed_files)

    def test_real_symlinked_directory_root_walks_children_without_recursing_nested_dir_symlinks(self, tmp_path):
        target_v1 = tmp_path / "release_v1"
        target_v2 = tmp_path / "release_v2"
        outside_dir = tmp_path / "outside_dir"
        target_v1.mkdir()
        target_v2.mkdir()
        outside_dir.mkdir()

        conf_v1 = target_v1 / "nginx.conf"
        conf_v2 = target_v2 / "nginx.conf"
        nested_outside = outside_dir / "secret.conf"
        conf_v1.write_text("worker_processes 1;", encoding="utf-8")
        conf_v2.write_text("worker_processes 2;", encoding="utf-8")
        nested_outside.write_text("do not walk", encoding="utf-8")

        clock = [1_700_000_000.0]
        old_ts = clock[0] - 7200.0
        for p in (conf_v1, conf_v2, nested_outside):
            _set_mtime(p, old_ts)

        root_link = tmp_path / "etc_nginx"
        nested_link = target_v1 / "linked_sub"
        try:
            os.symlink(target_v1, root_link, target_is_directory=True)
            os.symlink(outside_dir, nested_link, target_is_directory=True)
        except OSError:
            pytest.skip("OS does not permit unprivileged symlink creation (e.g. Windows without Developer Mode)")

        gate = ConfigDriftGate(
            {"nginx.service": [str(root_link)]},
            window_sec=900.0,
            include_defaults=False,
            clock=lambda: clock[0],
        )
        gate.prime(["nginx.service"])
        tracked = gate._root_files[str(root_link)]
        assert str(root_link / "nginx.conf") in tracked
        # Nested symlinked subdirectory inside symlinked root must still NOT be recursed
        assert str(root_link / "linked_sub" / "secret.conf") not in tracked

        # Editing file inside symlinked root triggers drift
        clock[0] += 10.0
        conf_v1.write_text("worker_processes 8;", encoding="utf-8")
        res_edit = gate.check("nginx.service")
        assert res_edit.drifted is True
        assert any(
            f.path == str(root_link / "nginx.conf") and f.change_type == "modified"
            for f in res_edit.changed_files
        )

        # Switching symlinked root to release_v2 triggers drift
        clock[0] += 905.0
        assert gate.check("nginx.service").drifted is False
        clock[0] += 10.0
        root_link.unlink()
        os.symlink(target_v2, root_link, target_is_directory=True)
        res_swap = gate.check("nginx.service")
        assert res_swap.drifted is True
        assert any(f.path == str(root_link) and f.change_type == "modified" for f in res_swap.changed_files)

    def test_permission_error_on_subtree_or_symlink_target_does_not_fabricate_drift(self, tmp_path):
        # 1. F51: Transient PermissionError on a subdirectory suppresses false `deleted` events for files
        #    inside that unreadable subtree, while STILL detecting real deletions of readable sibling files.
        root = tmp_path / "nginx"
        sub = root / "private"
        root.mkdir()
        sub.mkdir()
        main_conf = root / "nginx.conf"
        sub_conf = sub / "tls.conf"
        main_conf.write_text("worker_processes 1;", encoding="utf-8")
        sub_conf.write_text("ssl_protocols TLSv1.3;", encoding="utf-8")

        clock = [1_700_000_000.0]
        old_ts = clock[0] - 7200.0
        _set_mtime(main_conf, old_ts)
        _set_mtime(sub_conf, old_ts)

        gate = ConfigDriftGate(
            {"nginx.service": [str(root)]},
            window_sec=900.0,
            include_defaults=False,
            clock=lambda: clock[0],
        )
        gate.prime(["nginx.service"])
        assert gate.check("nginx.service").drifted is False

        real_walk = os.walk

        def walk_with_denied_private(top, followlinks=False, onerror=None):
            for dirpath, dirnames, filenames in real_walk(top, followlinks=followlinks, onerror=onerror):
                if Path(dirpath) == root and "private" in dirnames:
                    dirnames.remove("private")
                    if onerror is not None:
                        onerror(PermissionError(errno.EACCES, "Permission denied", str(sub)))
                yield dirpath, dirnames, filenames

        # Subdir becomes unreadable -> NO fabricated `deleted` drift for sub_conf, and baseline is preserved
        clock[0] += 10.0
        with patch("sysadmin.services.config_drift.os.walk", side_effect=walk_with_denied_private):
            res_denied = gate.check("nginx.service")
        assert res_denied.drifted is False
        assert str(sub_conf) in gate._root_files[str(root)]

        # Meanwhile, deleting readable sibling main_conf while `private/` is unreadable IS still detected!
        clock[0] += 10.0
        main_conf.unlink()
        with patch("sysadmin.services.config_drift.os.walk", side_effect=walk_with_denied_private):
            res_real_del = gate.check("nginx.service")
        assert res_real_del.drifted is True
        assert [f.path for f in res_real_del.changed_files] == [str(main_conf)]
        assert res_real_del.changed_files[0].change_type == "deleted"

        # 2. F56: Transient PermissionError on symlink target stat preserves previous target fingerprint
        #    and does NOT fabricate a `modified` drift event.
        link_dir = tmp_path / "sites"
        link_dir.mkdir()
        link_file = link_dir / "app.conf"
        link_file.write_text("server { listen 80; }", encoding="utf-8")
        _set_mtime(link_file, old_ts)
        old_ns = int(old_ts * 1e9)
        link_lstat = SimpleNamespace(st_mode=stat.S_IFLNK | 0o777, st_mtime_ns=old_ns - 1000, st_size=12, st_ino=701)
        target_stat = SimpleNamespace(st_mode=stat.S_IFREG | 0o644, st_mtime_ns=old_ns, st_size=21, st_ino=702)
        real_lstat = os.lstat

        def fake_lstat(p):
            if str(p) == str(link_file):
                return link_lstat
            return real_lstat(p)

        real_path_stat = Path.stat
        deny_target = [False]

        def fake_path_stat(self, *args, **kwargs):
            if str(self) == str(link_file):
                if deny_target[0]:
                    raise PermissionError(errno.EACCES, "Permission denied", str(self))
                return target_stat
            return real_path_stat(self, *args, **kwargs)

        with (
            patch("sysadmin.services.config_drift.os.lstat", side_effect=fake_lstat),
            patch("sysadmin.services.config_drift.os.readlink", return_value="../sites-available/app.conf"),
            patch.object(Path, "stat", fake_path_stat),
        ):
            gate_sym = ConfigDriftGate(
                {"nginx.service": [str(link_dir)]},
                window_sec=900.0,
                include_defaults=False,
                clock=lambda: clock[0],
            )
            gate_sym.prime(["nginx.service"])
            prev_sha = gate_sym._root_files[str(link_dir)][str(link_file)].sha256
            assert prev_sha is not None

            deny_target[0] = True
            clock[0] += 10.0
            res_sym = gate_sym.check("nginx.service")
            assert res_sym.drifted is False
            assert gate_sym._root_files[str(link_dir)][str(link_file)].sha256 == prev_sha
