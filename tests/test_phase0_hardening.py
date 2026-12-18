"""Regression tests covering all Phase 0 (P0-1 through P0-9) hardening tasks."""
from __future__ import annotations

import errno
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import tomllib
from pydantic import ValidationError

import sysadmin
from sysadmin import cli
from sysadmin.agent import ActionDecider
from sysadmin.audit import AuditLogger
from sysadmin.config import AppConfig
from sysadmin.constants import get_automated_actions
from sysadmin.distro import generate_sudoers
from sysadmin.escalation import (
    RemediationTracker,
    send_escalation_alert,
    send_escalation_alert_detailed,
    validate_webhook_url,
)
from sysadmin.executor import SecureExecutor
from sysadmin.orchestrator import MultiDomainOrchestrator
from sysadmin.plugins.base import DomainPlugin, IncidentEvent, PluginVerification
from sysadmin.plugins.disk_plugin import DiskPlugin
from sysadmin.plugins.systemd_plugin import SystemdPlugin
from sysadmin.plugins.wifi_plugin import WiFiPlugin
from sysadmin.signatures import ActionDecision, DiagnosisResult

REPO_ROOT = Path(__file__).resolve().parent.parent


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


class TestP01AppConfigAndEnvFile:
    def test_precedence_cli_over_os_env_over_env_file_over_defaults(self, tmp_path):
        env_file = tmp_path / "custom.env"
        env_file.write_text(
            "\n".join(
                [
                    "LLM_MODEL=ollama_chat/file-model",
                    "SYSADMIN_ALLOWED_SERVICES=redis.service,nginx.service",
                    "SYSADMIN_DISK_MOUNTS=/,/var",
                    "ESCALATION_WEBHOOK_URL=https://hooks.example.test/from-file",
                    "SYSADMIN_PKG_MANAGER=dnf",
                    "SYSADMIN_WIFI_INTERFACE=wlan0",
                    "SYSADMIN_ALLOWED_INTERFACES=wlan0,wlan1",
                    "SYSADMIN_WIFI_DRIVER=iwlwifi",
                ]
            ),
            encoding="utf-8",
        )

        # File values apply when OS env & CLI are absent
        cfg = AppConfig.load(env_path=env_file, cli_overrides={}, environ={})
        assert cfg.llm_model == "ollama_chat/file-model"
        assert cfg.allowed_services == ["redis.service", "nginx.service"]
        assert cfg.disk_mounts == ["/", "/var"]
        assert cfg.escalation_webhook_url == "https://hooks.example.test/from-file"
        assert cfg.pkg_manager == "dnf"
        assert cfg.wifi_interface == "wlan0"
        assert cfg.allowed_interfaces == ["wlan0", "wlan1"]
        assert cfg.wifi_driver == "iwlwifi"

        # OS env overrides env-file, CLI overrides both
        cfg2 = AppConfig.load(
            env_path=env_file,
            cli_overrides={"model": "ollama_chat/cli-model", "pkg_manager": "pacman"},
            environ={"LLM_MODEL": "ollama_chat/os-model", "SYSADMIN_PKG_MANAGER": "zypper"},
        )
        assert cfg2.llm_model == "ollama_chat/cli-model"
        assert cfg2.pkg_manager == "pacman"
        cfg3 = AppConfig.load(
            env_path=env_file,
            cli_overrides={},
            environ={"LLM_MODEL": "ollama_chat/os-model"},
        )
        assert cfg3.llm_model == "ollama_chat/os-model"

    def test_daemon_env_file_ignores_conflicting_cwd_env(self, tmp_path, monkeypatch):
        cwd_dir = tmp_path / "unrelated_cwd"
        cwd_dir.mkdir()
        (cwd_dir / ".env").write_text(
            "\n".join(
                [
                    "LLM_MODEL=ollama_chat/wrong-cwd-model",
                    "SYSADMIN_ALLOWED_SERVICES=wrong.service",
                    "SYSADMIN_DISK_MOUNTS=/wrong",
                    "ESCALATION_WEBHOOK_URL=https://wrong.example.test/hook",
                    "SYSADMIN_PKG_MANAGER=apt",
                    "SYSADMIN_WIFI_INTERFACE=wrong0",
                    "SYSADMIN_ALLOWED_INTERFACES=wrong0",
                ]
            ),
            encoding="utf-8",
        )

        custom_dir = tmp_path / "prod_cfg"
        custom_dir.mkdir()
        custom_env = custom_dir / "custom.env"
        custom_env.write_text(
            "\n".join(
                [
                    "LLM_MODEL=ollama_chat/custom-prod-model",
                    "SYSADMIN_ALLOWED_SERVICES=caddy.service,postgres.service",
                    "SYSADMIN_DISK_MOUNTS=/,/srv",
                    "ESCALATION_WEBHOOK_URL=https://prod.example.test/alert",
                    "SYSADMIN_PKG_MANAGER=dnf",
                    "SYSADMIN_WIFI_INTERFACE=wlan0",
                    "SYSADMIN_ALLOWED_INTERFACES=wlan0",
                    "SYSADMIN_WIFI_DRIVER=iwlwifi",
                ]
            ),
            encoding="utf-8",
        )

        # Clear any ambient OS env vars that could mask custom.env
        for key in (
            "LLM_MODEL",
            "SYSADMIN_ALLOWED_SERVICES",
            "SYSADMIN_DISK_MOUNTS",
            "ESCALATION_WEBHOOK_URL",
            "SYSADMIN_PKG_MANAGER",
            "SYSADMIN_WIFI_INTERFACE",
            "SYSADMIN_ALLOWED_INTERFACES",
            "SYSADMIN_WIFI_DRIVER",
        ):
            monkeypatch.delenv(key, raising=False)

        monkeypatch.chdir(cwd_dir)

        captured: dict = {}

        def fake_configure_lm(model=None, temp=None, max_tokens=None, env_path=None, config=None, **_kw):
            captured["model"] = model
            captured["env_path"] = env_path
            captured["config"] = config

        class FakeOrch:
            def __init__(self, plugins, executor, audit, **kwargs):
                captured["plugins"] = plugins
                captured["executor"] = executor
                captured["orch_kwargs"] = kwargs

            def run_loop(self, max_cycles=0):
                captured["max_cycles"] = max_cycles

            def stop(self):
                pass

        with (
            patch("sysadmin.agent.configure_lm", side_effect=fake_configure_lm),
            patch("sysadmin.orchestrator.MultiDomainOrchestrator", FakeOrch),
            patch.object(
                sys,
                "argv",
                [
                    "sysadmin",
                    "daemon",
                    "--domains",
                    "wifi,systemd,disk",
                    "--env-file",
                    str(custom_env),
                    "--audit-path",
                    str(tmp_path / "audit.jsonl"),
                    "--simulate",
                    "--dry-run",
                    "--max-cycles",
                    "1",
                ],
            ),
        ):
            cli.main()

        assert captured["model"] == "ollama_chat/custom-prod-model"
        assert captured["orch_kwargs"]["webhook_url"] == "https://prod.example.test/alert"
        executor: SecureExecutor = captured["executor"]
        assert executor.allowed_services == {"caddy.service", "postgres.service"}
        assert executor.allowed_interfaces == {"wlan0"}
        assert executor.wifi_driver == "iwlwifi"
        assert executor.pkg_manager == "dnf"

        plugins_by_name = {p.name: p for p in captured["plugins"]}
        assert isinstance(plugins_by_name["wifi"], WiFiPlugin)
        assert plugins_by_name["wifi"].iface == "wlan0"
        assert isinstance(plugins_by_name["systemd"], SystemdPlugin)
        assert plugins_by_name["systemd"].allowed_services == {"caddy.service", "postgres.service"}
        assert isinstance(plugins_by_name["disk"], DiskPlugin)
        assert plugins_by_name["disk"].mounts == ["/", "/srv"]
        assert plugins_by_name["disk"].pkg_manager.name == "dnf"

    def test_empty_domains_exits_with_code_2(self):
        with (
            patch.object(sys, "argv", ["sysadmin", "daemon", "--domains", ","]),
            pytest.raises(SystemExit) as exc,
        ):
            cli.main()
        assert exc.value.code == 2

        with (
            patch.object(sys, "argv", ["sysadmin", "generate-sudoers", "--domains", " , "]),
            pytest.raises(SystemExit) as exc2,
        ):
            cli.main()
        assert exc2.value.code == 2

    def test_custom_wifi_driver_and_interface_commands(self, tmp_path):
        audit = AuditLogger(str(tmp_path / "audit.jsonl"))
        exe = SecureExecutor(
            audit,
            dry_run=True,
            allowed_interfaces=["wlan0"],
            wifi_driver="iwlwifi",
        )
        cmds_reset = exe._build_cmds("wifi_reset", "wlan0")
        assert cmds_reset is not None
        assert cmds_reset[0][-3:] == ["set", "wlan0", "down"]
        assert cmds_reset[1][-3:] == ["set", "wlan0", "up"]

        cmds_driver = exe._build_cmds("driver_reload", "wlan0")
        assert cmds_driver is not None
        assert cmds_driver[0][-2:] == ["-r", "iwlwifi"]
        assert cmds_driver[1][-1] == "iwlwifi"


class TestP02AutomatedActionSpace:
    @pytest.mark.parametrize("domain", ["wifi", "systemd", "disk", None])
    def test_wifi_down_and_apt_clean_never_offered_to_llm(self, domain):
        auto_map = get_automated_actions(domain)
        assert "wifi_down" not in auto_map
        assert "apt_clean" not in auto_map

        payload = json.loads(ActionDecider._format_allowed_actions(domain=domain, auto_remediate_allowed=True))
        offered = {item["action"] for item in payload}
        assert "wifi_down" not in offered
        assert "apt_clean" not in offered

    def test_wifi_plugin_excludes_wifi_down(self):
        assert "wifi_down" not in WiFiPlugin.allowed_action_names

    def test_action_decision_schema_rejects_wifi_down_and_apt_clean(self):
        with pytest.raises(ValidationError):
            ActionDecision(action="wifi_down", confidence=0.9)  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            ActionDecision(action="apt_clean", confidence=0.9)  # type: ignore[arg-type]

    def test_automated_executor_blocks_manual_only_actions_but_manual_allows(self, tmp_path):
        audit = AuditLogger(str(tmp_path / "audit.jsonl"))
        auto_exe = SecureExecutor(audit, dry_run=True, automated=True)
        assert auto_exe.execute_for_target("wifi_down", "wlP9s9", "llm") is False
        assert auto_exe.execute_for_target("apt_clean", "/", "llm") is False

        manual_exe = SecureExecutor(audit, dry_run=True, automated=False)
        assert manual_exe.execute_for_target("wifi_down", "wlP9s9", "manual") is True
        assert manual_exe.execute_for_target("apt_clean", "/", "manual") is True


class TestP03AuditLoggerHardening:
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
        orig_exec = executor.execute_for_target

        def spy_exec(action, target, reason="", **kw):
            executed_actions.append((action, target))
            return orig_exec(action, target, reason, **kw)

        executor.execute_for_target = spy_exec  # type: ignore[method-assign]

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

        monkeypatch.setattr("sysadmin.audit.os.name", "posix")
        monkeypatch.setattr("sysadmin.audit.os.open", fake_os_open)
        monkeypatch.setattr("sysadmin.audit.os.fdopen", fake_os_fdopen)
        monkeypatch.setattr("sysadmin.audit.os.chmod", fake_chmod)

        assert audit._write({"event": "perm_check"}) is True
        assert open_calls and open_calls[0][2] == 0o600
        assert chmod_calls == [(str(audit.path), 0o600)]


class TestP04OrchestratorSafetyGatesAndLowConfidenceLoop:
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


class TestP05PairedRecoveryAndSudoPermissionSeparation:
    def test_paired_action_retries_step1_and_recovers(self, tmp_path):
        audit = AuditLogger(str(tmp_path / "audit.jsonl"))
        exe = SecureExecutor(audit, dry_run=False, step_delay=0.0, recovery_retries=2)

        results = [
            subprocess.CompletedProcess(["down"], 0, stdout="", stderr=""),
            subprocess.CompletedProcess(["up"], 1, stdout="", stderr="RTNETLINK answers: Resource temporarily unavailable"),
            subprocess.CompletedProcess(["up"], 0, stdout="", stderr=""),
        ]

        with patch("sysadmin.executor.subprocess.run", side_effect=results) as mock_run:
            ok = exe.execute_for_target("wifi_reset", "wlP9s9", "stuck rx")

        assert ok is True
        assert mock_run.call_count == 3
        assert exe.last_result is not None
        assert exe.last_result.recovered_step1 is True
        records = [json.loads(line) for line in (tmp_path / "audit.jsonl").read_text().splitlines()]
        action_rec = [r for r in records if r["event"] == "action"][-1]
        assert action_rec["success"] is True
        assert action_rec["domain"] == "wifi"
        assert action_rec["target"] == "wlP9s9"

    def test_step0_sudo_permission_denied_records_metadata_and_blocks_tier_promotion(self, tmp_path):
        audit = AuditLogger(str(tmp_path / "audit.jsonl"))
        exe = SecureExecutor(audit, dry_run=False, step_delay=0.0)
        denied = subprocess.CompletedProcess(
            ["/usr/bin/sudo", "-n", "/usr/sbin/ip", "link", "set", "wlP9s9", "down"],
            1,
            stdout="",
            stderr="sudo: a password is required",
        )
        with patch("sysadmin.executor.subprocess.run", return_value=denied):
            ok = exe.execute_for_target("wifi_reset", "wlP9s9", "stuck rx")

        assert ok is False
        assert exe.last_result is not None
        assert exe.last_result.permission_denied is True
        assert exe.last_result.failed_step == 0

        records = [json.loads(line) for line in (tmp_path / "audit.jsonl").read_text().splitlines()]
        action_rec = [r for r in records if r["event"] == "action"][-1]
        assert action_rec["domain"] == "wifi"
        assert action_rec["target"] == "wlP9s9"
        assert action_rec["failed_step"] == 0

        # Tracker must NOT promote to tier 2/3 when permission_error=True
        tracker = RemediationTracker(tiers=["wifi_reset", "nmcli_reconnect", "driver_reload"])
        tracker.record("wifi_reset", executed=False, recovered=False, now=10.0, permission_error=True)
        assert tracker.resolve_action("wifi_reset", now=20.0) == "escalate"

        # End-to-end through orchestrator: escalates immediately on sudo permission error
        plugin = _StubPlugin(domain_name="wifi", tiers=("wifi_reset", "nmcli_reconnect", "driver_reload"))

        def fake_wifi_agent(*_args, **_kw):
            return (
                DiagnosisResult(issue_detected=True, issue_type="wifi_rx_degraded", severity="critical"),
                ActionDecision(action="wifi_reset", confidence=0.95),
                "RX stuck",
            )

        orch = MultiDomainOrchestrator(
            plugins=[plugin],
            executor=exe,
            audit=audit,
            wifi_agent=fake_wifi_agent,  # type: ignore[arg-type]
            post_reset_sleep=0.0,
            dry_run=False,
        )
        def fake_subprocess_run(cmd, **_kw):
            if cmd and cmd[0] == "notify-send":
                raise FileNotFoundError("notify-send not installed")
            return denied

        with patch("subprocess.run", side_effect=fake_subprocess_run):
            orch.handle_event(
                IncidentEvent(
                    domain="wifi",
                    target="wlP9s9",
                    metrics={"interface": "wlP9s9", "state": "up", "rx_mbps": 1.0, "tx_mbps": 400.0, "signal": -55},
                    recent_logs="mt7925e",
                    auto_remediate_allowed=True,
                )
            )

        all_recs = [json.loads(line) for line in (tmp_path / "audit.jsonl").read_text().splitlines()]
        esc = [r for r in all_recs if r["event"] == "escalation"]
        assert len(esc) == 1
        assert "Sudoers Permission Error" in esc[0]["reason"]


class TestP06GracefulSignalHandling:
    def test_sigterm_mid_paired_action_finishes_atomically_and_exits_0(self, tmp_path):
        audit_path = tmp_path / "sigterm_audit.jsonl"
        steps_path = tmp_path / "steps.log"
        script = f"""
import signal, subprocess, sys, threading, time
from pathlib import Path
from unittest.mock import patch
from sysadmin.audit import AuditLogger
from sysadmin.cli import _install_signal_handlers, _restore_signal_handlers
from sysadmin.executor import SecureExecutor
from sysadmin.orchestrator import MultiDomainOrchestrator
from sysadmin.plugins.base import DomainPlugin, IncidentEvent, PluginVerification
from sysadmin.signatures import ActionDecision, DiagnosisResult

steps_file = Path({str(steps_path)!r})
audit = AuditLogger({str(audit_path)!r})
executor = SecureExecutor(audit, dry_run=False, step_delay=0.3, automated=True)

class OneShotWiFiPlugin(DomainPlugin):
    name = "wifi"
    known_issues = "test"
    remediation_tiers = ("wifi_reset",)
    allowed_action_names = ("wifi_reset",)
    def __init__(self):
        self.emitted = False
    def poll(self):
        if self.emitted:
            return []
        self.emitted = True
        return [IncidentEvent(
            domain="wifi",
            target="wlP9s9",
            metrics={{"interface": "wlP9s9", "state": "up", "rx_mbps": 1.0, "tx_mbps": 400.0, "signal": -55}},
            recent_logs="mt7925e",
            auto_remediate_allowed=True,
        )]
    def verify(self, target):
        return PluginVerification(recovered=True, details={{"state": "up", "rx_mbps": 300.0, "tx_mbps": 400.0, "signal": -50, "ping_ok": True}})
    def reset_target(self, target):
        pass

def fake_agent(*_args, **_kw):
    return (
        DiagnosisResult(issue_detected=True, issue_type="wifi_rx_degraded", severity="critical"),
        ActionDecision(action="wifi_reset", confidence=0.95),
        "signal test",
    )

orch = MultiDomainOrchestrator(
    plugins=[OneShotWiFiPlugin()],
    executor=executor,
    audit=audit,
    wifi_agent=fake_agent,
    interval=5.0,
    post_reset_sleep=0.0,
    skip_verify=True,
    dry_run=False,
)

def fake_run(cmd, **_kw):
    with steps_file.open("a", encoding="utf-8") as f:
        f.write(" ".join(cmd) + "\\n")
    if cmd[-1] == "down":
        # Send SIGTERM mid-flight while step_delay=0.3 is sleeping before step 1 ("up")
        threading.Timer(0.1, lambda: signal.raise_signal(signal.SIGTERM)).start()
    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

prev = _install_signal_handlers(orch.stop)
try:
    with patch("sysadmin.executor.subprocess.run", side_effect=fake_run):
        orch.run_loop(max_cycles=10)
finally:
    _restore_signal_handlers(prev)
sys.exit(0)
"""
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert proc.returncode == 0, f"stderr={proc.stderr}"
        steps = steps_path.read_text(encoding="utf-8").splitlines()
        assert len(steps) == 2
        assert steps[0].endswith("down")
        assert steps[1].endswith("up")

        records = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
        action_recs = [r for r in records if r["event"] == "action"]
        assert len(action_recs) == 1
        assert action_recs[0]["action"] == "wifi_reset"
        assert action_recs[0]["success"] is True


class TestP07GenerateSudoersHardening:
    @pytest.mark.parametrize(
        "bad_user",
        ["", "   ", "root ALL=(ALL) NOPASSWD:ALL", "sysadmin;id", "user\nroot", "BadUpper"],
    )
    def test_invalid_user_raises_value_error(self, bad_user):
        with pytest.raises(ValueError, match="Invalid sudoers user"):
            generate_sudoers(user=bad_user, domains=["disk"])

    @pytest.mark.parametrize(
        "bad_iface",
        ["", "wl0, eth0", "wl0; rm -rf /", "wl0\neth0", "a" * 16, "wl*0"],
    )
    def test_invalid_iface_raises_value_error(self, bad_iface):
        with pytest.raises(ValueError, match="Invalid WiFi interface"):
            generate_sudoers(user="sysadmin-agent", iface=bad_iface, domains=["wifi"])

    @pytest.mark.parametrize(
        "bad_driver",
        ["", "mt7925e; id", "mt7925e, foo", "bad driver"],
    )
    def test_invalid_driver_raises_value_error(self, bad_driver):
        with pytest.raises(ValueError, match="Invalid WiFi kernel driver"):
            generate_sudoers(user="sysadmin-agent", wifi_driver=bad_driver, domains=["wifi"])

    @pytest.mark.parametrize(
        "bad_service",
        ["*.service", "nginx*.service", "nginx.service, sshd.service", "nginx;id", "nginx.service\nroot"],
    )
    def test_invalid_service_raises_value_error(self, bad_service):
        with pytest.raises(ValueError, match="Invalid systemd service"):
            generate_sudoers(
                user="sysadmin-agent",
                allowed_services=[bad_service],
                domains=["systemd"],
            )

    def test_cli_generate_sudoers_exits_2_on_empty_services_or_bad_user(self):
        with (
            patch.object(
                sys,
                "argv",
                ["sysadmin", "generate-sudoers", "--domains", "systemd", "--allowed-services", ""],
            ),
            pytest.raises(SystemExit) as exc,
        ):
            cli.main()
        assert exc.value.code == 2

        with (
            patch.object(
                sys,
                "argv",
                ["sysadmin", "generate-sudoers", "--user", "bad;user", "--domains", "disk"],
            ),
            pytest.raises(SystemExit) as exc2,
        ):
            cli.main()
        assert exc2.value.code == 2


class TestP08EscalationAlertAndWebhookValidation:
    def test_nonzero_notify_send_without_webhook_returns_false(self):
        failed_proc = subprocess.CompletedProcess(["notify-send"], 1, stdout=b"", stderr=b"no display")
        with patch("sysadmin.escalation.subprocess.run", return_value=failed_proc):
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
            patch("sysadmin.escalation.urllib.request.urlopen") as mock_open,
            patch("sysadmin.escalation.subprocess.run", side_effect=FileNotFoundError),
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
            patch("sysadmin.escalation.urllib.request.urlopen", return_value=_FakeResp()),
            patch("sysadmin.escalation.subprocess.run", return_value=SimpleNamespace(returncode=1)),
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


class TestP09ManifestsReadmeAndArtifacts:
    def test_readme_has_zero_control_chars_and_no_active_broken_compiled_agent(self):
        readme_path = REPO_ROOT / "README.md"
        raw = readme_path.read_bytes()
        bad_bytes = [b for b in raw if b < 32 and b not in (9, 10, 13)]
        assert bad_bytes == []

        text = raw.decode("utf-8")
        assert "\x07" not in text
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped.startswith("#"):
                assert stripped != "SYSADMIN_COMPILED_AGENT=artifacts/compiled_agent.json"

    def test_deploy_service_matches_production_unit(self):
        unit = (REPO_ROOT / "deploy" / "sysadmin.service").read_text(encoding="utf-8")
        assert "User=sysadmin-agent" in unit
        assert "WorkingDirectory=/opt/dspy-system-admin" in unit
        assert "WantedBy=multi-user.target" in unit
        assert "--env-file /opt/dspy-system-admin/.env" in unit

    def test_stale_artifacts_removed_and_version_consistent(self):
        for stale in (
            "compiled_agent.json",
            "compiled_agent_gepa.json",
            "audit_dataset.jsonl",
            "teacher_traces_gepa.jsonl",
        ):
            assert not (REPO_ROOT / "artifacts" / stale).exists()

        pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        version = pyproject.get("project", {}).get("version") or pyproject["tool"]["poetry"]["version"]
        assert version == sysadmin.__version__ == "1.2.0"
