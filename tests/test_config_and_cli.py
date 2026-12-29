"""Tests for AppConfig, CLI daemon/doctor commands, signal handling, manifests, and Linux CI."""
from __future__ import annotations

import argparse
import json
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib  # type: ignore[no-redef]

import sysadmin
from sysadmin import cli
from sysadmin.cli import cmd_daemon
from sysadmin.clients.executor import SecureExecutor
from sysadmin.config import AppConfig
from sysadmin.plugins.disk_plugin import DiskPlugin
from sysadmin.plugins.monitor import Metrics
from sysadmin.plugins.systemd_plugin import SystemdPlugin
from sysadmin.plugins.verifier import VerificationResult
from sysadmin.plugins.wifi_plugin import WiFiPlugin
from sysadmin.services.doctor import format_doctor_report, has_failures, run_doctor
from sysadmin.services.signatures import DiagnosisResult
from sysadmin.storage.audit import AuditLogger

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_args(tmp_path, **overrides):
    defaults = {
        "domains": "wifi",
        "interface": "wlP9s9",
        "gateway": "192.168.8.1",
        "interval": 0.0,
        "model": "openrouter/liquid/lfm-3-1.7b:free",
        "env_file": None,
        "audit_path": str(tmp_path / "audit.jsonl"),
        "compiled_model": "",
        "cooldown": 0.0,
        "max_failures": 1,
        "post_reset_sleep": 0.0,
        "escalation_window": 1800.0,
        "max_escalation_attempts": 3,
        "escalation_cooldown": 1800.0,
        "webhook_url": "",
        "skip_verify": False,
        "dry_run": True,
        "simulate": True,
        "max_cycles": 3,
    }
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def _read_audit(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class TestClosedLoopAndEscalationDaemon:
    def test_disallowed_interface_exits_before_lm_config(self, tmp_path):
        args = _make_args(tmp_path, interface="eth0")
        with patch("sysadmin.services.agent.configure_lm") as mock_cfg:
            with pytest.raises(SystemExit) as exc:
                cmd_daemon(args)
            assert exc.value.code == 2
            mock_cfg.assert_not_called()

    def test_closed_loop_records_decision_intent_action_and_verification(self, tmp_path):
        args = _make_args(tmp_path, max_failures=2, max_cycles=2, cooldown=300.0)
        bad_samples = [Metrics("wlP9s9", "up", 6.0, 258.0, -45)] * 2
        diag = DiagnosisResult(issue_detected=True, issue_type="wifi_rx_degraded", severity="critical")
        fake_diagnoser = MagicMock(return_value=diag)

        with patch("sysadmin.services.agent.configure_lm"):
            with patch("sysadmin.services.agent.IncidentDiagnoser", return_value=fake_diagnoser):
                with patch(
                    "sysadmin.plugins.monitor.SimulatedNetworkMonitor._default_scenario",
                    return_value=bad_samples,
                ):
                    cmd_daemon(args)

        entries = _read_audit(tmp_path / "audit.jsonl")
        assert [e["event"] for e in entries] == [
            "decision",
            "forensic_snapshot",
            "intent",
            "action",
            "verification",
        ]
        assert entries[0]["metrics"]["rx_mbps"] == 6.0
        assert entries[4]["recovered"] is True
        # All 5 events share a single incident_id and record dry_run/simulated metadata
        inc_ids = {e["incident_id"] for e in entries}
        assert len(inc_ids) == 1
        assert entries[0]["mode"] == "dry_run"
        assert entries[0]["simulated"] is True

    def test_escalates_across_tiers_and_halts_after_max_failed_attempts(self, tmp_path):
        args = _make_args(
            tmp_path,
            max_failures=1,
            max_cycles=5,
            cooldown=0.0,
            max_escalation_attempts=3,
        )
        bad_samples = [Metrics("wlP9s9", "up", 6.0, 258.0, -45)] * 5
        diag = DiagnosisResult(issue_detected=True, issue_type="wifi_rx_degraded", severity="critical")
        fake_diagnoser = MagicMock(return_value=diag)
        failed_ver = VerificationResult(False, Metrics("wlP9s9", "up", 6.0, 258.0, -45), False)

        with patch("sysadmin.services.agent.configure_lm"):
            with patch("sysadmin.services.agent.IncidentDiagnoser", return_value=fake_diagnoser):
                with patch(
                    "sysadmin.plugins.monitor.SimulatedNetworkMonitor._default_scenario",
                    return_value=bad_samples,
                ):
                    with patch(
                        "sysadmin.plugins.verifier.SimulatedNetworkVerifier.verify",
                        return_value=failed_ver,
                    ):
                        cmd_daemon(args)

        entries = _read_audit(tmp_path / "audit.jsonl")
        actions_run = [e["action"] for e in entries if e["event"] == "intent"]
        assert actions_run == ["wifi_reset", "nmcli_reconnect", "driver_reload"]
        escalations = [e for e in entries if e["event"] == "escalation"]
        assert len(escalations) == 1
        # Cycles 4 and 5 were halted by escalation cooldown (single LLM call per active incident)
        assert fake_diagnoser.call_count == 3


class TestAppConfigAndEnvFile:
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

    def test_parse_env_file_falls_back_to_package_root_from_other_cwd(self, tmp_path, monkeypatch):
        from sysadmin.shared import env_io

        assert env_io._PACKAGE_ROOT == REPO_ROOT

        fake_root = tmp_path / "fake_repo"
        fake_root.mkdir()
        root_env = fake_root / ".env"
        root_env.write_text("LLM_MODEL=ollama_chat/root-fallback-model\n", encoding="utf-8")

        other_cwd = tmp_path / "other_cwd"
        other_cwd.mkdir()
        monkeypatch.setattr(env_io, "_PACKAGE_ROOT", fake_root)
        monkeypatch.chdir(other_cwd)

        resolved, values = env_io.parse_env_file(None)
        assert resolved == root_env
        assert values["LLM_MODEL"] == "ollama_chat/root-fallback-model"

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
            patch("sysadmin.services.agent.configure_lm", side_effect=fake_configure_lm),
            patch("sysadmin.services.orchestrator.MultiDomainOrchestrator", FakeOrch),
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


class TestGracefulSignalHandling:
    def test_sigterm_mid_paired_action_finishes_atomically_and_exits_0(self, tmp_path):
        audit_path = tmp_path / "sigterm_audit.jsonl"
        steps_path = tmp_path / "steps.log"
        script = f"""
import signal, subprocess, sys, threading, time
from pathlib import Path
from unittest.mock import patch
from sysadmin.storage.audit import AuditLogger
from sysadmin.cli import _install_signal_handlers, _restore_signal_handlers
from sysadmin.clients.executor import SecureExecutor
from sysadmin.services.orchestrator import MultiDomainOrchestrator
from sysadmin.plugins.base import DomainPlugin, IncidentEvent, PluginVerification
from sysadmin.services.signatures import ActionDecision, DiagnosisResult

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
    with patch("sysadmin.clients.executor.subprocess.run", side_effect=fake_run):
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


class TestManifestsReadmeAndArtifacts:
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
        assert version == sysadmin.__version__ == "2.0.0"


class TestDoctorPreflight:
    def test_doctor_passing_debian_environment(self, tmp_path):
        env_file = tmp_path / ".env"
        env_file.write_text("LLM_MODEL=ollama_chat/qwen3:1.7b\n", encoding="utf-8")
        cfg = AppConfig(
            llm_model="ollama_chat/qwen3:1.7b",
            domains=["systemd", "disk"],
            allowed_services=["nginx.service"],
            env_file_path=str(env_file),
        )

        sudo_out = (
            "(root) NOPASSWD: /usr/bin/systemctl restart nginx.service, "
            "/usr/bin/journalctl --vacuum-size=500M, /usr/bin/apt-get clean\n"
        )

        def fake_run(cmd, _timeout):
            if cmd[:2] == ["journalctl", "-k"]:
                return 0, "kernel msg", ""
            if cmd[:3] == ["sudo", "-n", "-l"]:
                return 0, sudo_out, ""
            if cmd[0] == "getenforce":
                return 127, "", "not found"
            return 0, "", ""

        def fake_which(name):
            return {
                "systemctl": "/usr/bin/systemctl",
                "journalctl": "/usr/bin/journalctl",
                "apt-get": "/usr/bin/apt-get",
            }.get(name)

        def fake_http(_url, _timeout):
            return 200, json.dumps({"models": [{"name": "qwen3:1.7b"}]})

        results = run_doctor(
            cfg,
            service_user="sysadmin-agent",
            run_cmd=fake_run,
            which_fn=fake_which,
            http_get=fake_http,
            stat_fn=lambda _p: SimpleNamespace(st_mode=stat.S_IFREG | 0o600),
            get_groups_fn=lambda _u: {"sysadmin-agent", "systemd-journal"},
            platform_name="Linux",
        )
        assert not has_failures(results)
        assert all(r.status == "OK" for r in results)

    def test_doctor_rhel_failures_and_selinux_enforcing_checks(self, tmp_path):
        env_file = tmp_path / ".env"
        env_file.write_text("LLM_MODEL=ollama_chat/qwen3:1.7b\n", encoding="utf-8")
        cfg = AppConfig(
            llm_model="ollama_chat/qwen3:1.7b",
            domains=["systemd", "disk"],
            allowed_services=["httpd.service"],
            pkg_manager="dnf",
            env_file_path=str(env_file),
        )

        def fake_run(cmd, _timeout):
            if cmd[:2] == ["journalctl", "-k"]:
                return 1, "", "Hint: You are currently not seeing messages from other users and the system."
            if cmd[:3] == ["sudo", "-n", "-l"]:
                return 0, "(root) NOPASSWD: /usr/bin/journalctl --vacuum-size=500M\n", ""
            if cmd[0] == "getenforce":
                return 0, "Enforcing\n", ""
            if cmd[:2] == ["ls", "-Z"]:
                return 0, "unconfined_u:object_r:usr_t:s0 /opt/dspy-system-admin/.venv/bin/python\n", ""
            return 0, "", ""

        def fake_which(name):
            return {
                "systemctl": "/usr/bin/systemctl",
                "journalctl": "/usr/bin/journalctl",
                "dnf": "/usr/bin/dnf",
            }.get(name)

        results = run_doctor(
            cfg,
            service_user="sysadmin-agent",
            run_cmd=fake_run,
            which_fn=fake_which,
            http_get=lambda _u, _t: (0, "Connection refused"),
            stat_fn=lambda _p: SimpleNamespace(st_mode=stat.S_IFREG | 0o644),
            get_groups_fn=lambda _u: {"sysadmin-agent"},
            platform_name="Linux",
            executable_path="/opt/dspy-system-admin/.venv/bin/python",
        )
        by_name = {r.name: r for r in results}
        assert by_name["service_user_journal_group"].status == "FAIL"
        assert "usermod -aG systemd-journal" in by_name["service_user_journal_group"].fix
        assert by_name["journalctl_kernel_access"].status == "FAIL"
        assert by_name["env_file_permissions"].status == "FAIL"
        assert "chmod 600" in by_name["env_file_permissions"].fix
        assert by_name["sudoers_rules"].status == "FAIL"
        assert "generate-sudoers" in by_name["sudoers_rules"].fix
        assert by_name["llm_endpoint"].status == "FAIL"
        assert by_name["package_manager"].status == "OK"
        assert by_name["selinux_context"].status == "FAIL"
        assert "semanage fcontext" in by_name["selinux_context"].fix
        assert has_failures(results) is True

        report_text = format_doctor_report(results)
        assert "[FAIL]" in report_text
        assert "Fix:" in report_text

    def test_doctor_ollama_warn_when_model_not_pulled_and_cli_exit_code(self, tmp_path):
        cfg = AppConfig(llm_model="ollama_chat/qwen3:1.7b", domains=["disk"])
        results = run_doctor(
            cfg,
            http_get=lambda _u, _t: (200, json.dumps({"models": [{"name": "llama3:8b"}]})),
            platform_name="Windows",
        )
        by_name = {r.name: r for r in results}
        assert by_name["llm_endpoint"].status == "WARN"
        assert "ollama pull qwen3:1.7b" in by_name["llm_endpoint"].fix

        with (
            patch("sysadmin.services.doctor.run_doctor", return_value=results),
            patch.object(sys, "argv", ["sysadmin", "doctor"]),
            pytest.raises(SystemExit) as exc,
        ):
            cli.main()
        assert exc.value.code == 0

    def test_doctor_fails_with_actionable_config_fix_on_non_service_allowed_units(self):
        cfg = AppConfig(domains=["systemd"], allowed_services=["nginx", "backup.timer"])
        run_cmd = MagicMock(return_value=(0, "", ""))
        results = run_doctor(
            cfg,
            service_user="sysadmin-agent",
            run_cmd=run_cmd,
            which_fn=lambda name: f"/usr/bin/{name}",
            http_get=lambda _u, _t: (200, json.dumps({"models": [{"name": "qwen3:1.7b"}]})),
            get_groups_fn=lambda _u: {"systemd-journal"},
            platform_name="Linux",
        )
        by_name = {r.name: r for r in results}
        assert by_name["sudoers_rules"].status == "FAIL"
        assert "backup.timer" in by_name["sudoers_rules"].detail
        assert ".service" in by_name["sudoers_rules"].detail
        assert "SYSADMIN_ALLOWED_SERVICES" in by_name["sudoers_rules"].fix
        assert "sysadmin generate-sudoers" not in by_name["sudoers_rules"].fix

    def test_doctor_invalid_units_and_missing_rules_report_counts_and_skip_blanks(self):
        invalid_cfg = AppConfig(
            domains=["systemd"],
            allowed_services=["nginx", "backup.timer", "nginx service", "foo;bar.service", "web*.service", "app.socket"],
        )
        res_invalid = run_doctor(
            invalid_cfg,
            service_user="sysadmin-agent",
            run_cmd=MagicMock(return_value=(0, "", "")),
            which_fn=lambda name: f"/usr/bin/{name}",
            http_get=lambda _u, _t: (200, json.dumps({"models": [{"name": "qwen3:1.7b"}]})),
            get_groups_fn=lambda _u: {"systemd-journal"},
            platform_name="Linux",
        )
        sudo_invalid = {r.name: r for r in res_invalid}["sudoers_rules"]
        assert sudo_invalid.status == "FAIL"
        assert "backup.timer, nginx service, foo;bar.service (+2 more)" in sudo_invalid.detail
        assert "nginx service.service" not in sudo_invalid.detail
        assert "without spaces, wildcards, or metacharacters" in sudo_invalid.detail
        assert "spaces, wildcards, or invalid characters" in sudo_invalid.fix

        # Blank/whitespace entries are skipped identically to generate_sudoers()
        blank_cfg = AppConfig(domains=["systemd"], allowed_services=["nginx", "", "   "])
        res_blank = run_doctor(
            blank_cfg,
            service_user="sysadmin-agent",
            run_cmd=MagicMock(return_value=(0, "/usr/bin/systemctl restart nginx.service\n", "")),
            which_fn=lambda name: f"/usr/bin/{name}",
            http_get=lambda _u, _t: (200, json.dumps({"models": [{"name": "qwen3:1.7b"}]})),
            get_groups_fn=lambda _u: {"systemd-journal"},
            platform_name="Linux",
        )
        sudo_blank = {r.name: r for r in res_blank}["sudoers_rules"]
        assert sudo_blank.status == "OK"

        # 5 missing sudoers rules report (+2 more)
        missing_cfg = AppConfig(
            domains=["systemd"],
            allowed_services=["svc1", "svc2", "svc3", "svc4", "svc5"],
        )
        res_missing = run_doctor(
            missing_cfg,
            service_user="sysadmin-agent",
            run_cmd=MagicMock(return_value=(0, "", "")),
            which_fn=lambda name: f"/usr/bin/{name}",
            http_get=lambda _u, _t: (200, json.dumps({"models": [{"name": "qwen3:1.7b"}]})),
            get_groups_fn=lambda _u: {"systemd-journal"},
            platform_name="Linux",
        )
        sudo_missing = {r.name: r for r in res_missing}["sudoers_rules"]
        assert sudo_missing.status == "FAIL"
        assert "Missing 5 expected NOPASSWD sudo rule(s):" in sudo_missing.detail
        assert "(+2 more)" in sudo_missing.detail

    def test_cli_generate_sudoers_respects_env_domains_and_cli_override(self, tmp_path, monkeypatch, capsys):
        env_file = tmp_path / "sysadmin.env"
        env_file.write_text(
            "SYSADMIN_DOMAINS=wifi,systemd\n"
            "SYSADMIN_WIFI_INTERFACE=wlan0\n"
            "SYSADMIN_ALLOWED_SERVICES=nginx.service\n",
            encoding="utf-8",
        )
        monkeypatch.delenv("SYSADMIN_DOMAINS", raising=False)
        monkeypatch.delenv("SYSADMIN_WIFI_INTERFACE", raising=False)
        monkeypatch.delenv("SYSADMIN_ALLOWED_SERVICES", raising=False)

        with patch.object(sys, "argv", ["sysadmin", "generate-sudoers", "--env-file", str(env_file)]):
            cli.main()
        out_env = capsys.readouterr().out
        assert "SYSADMIN_WIFI_L1" in out_env
        assert "wlan0" in out_env
        assert "SYSADMIN_SYSTEMD" in out_env
        assert "SYSADMIN_DISK" not in out_env

        with patch.object(
            sys,
            "argv",
            ["sysadmin", "generate-sudoers", "--env-file", str(env_file), "--domains", "disk"],
        ):
            cli.main()
        out_cli = capsys.readouterr().out
        assert "SYSADMIN_DISK" in out_cli
        assert "SYSADMIN_WIFI_L1" not in out_cli
        assert "SYSADMIN_SYSTEMD" not in out_cli


class TestServerFirstIdentityAndLinuxCI:
    def test_default_domains_server_first_and_pep621_v2(self):
        cfg = AppConfig()
        assert cfg.domains == ["systemd", "disk"]
        assert "wifi" not in cfg.domains

        pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        assert "project" in pyproject
        assert pyproject["project"]["name"] == "dspy-system-admin"
        assert pyproject["project"]["version"] == sysadmin.__version__ == "2.0.0"
        assert pyproject["project"]["scripts"]["sysadmin"] == "sysadmin.cli:main"

    def test_github_actions_ci_workflow_covers_python_matrix_and_ubuntu_rocky_containers(self):
        ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
        assert ci_path.is_file()
        content = ci_path.read_text(encoding="utf-8")
        assert "ruff check ." in content
        assert "pytest -v" in content
        for py_ver in ("3.10", "3.11", "3.12", "3.13", "3.14"):
            assert py_ver in content
        assert "ubuntu:24.04" in content
        assert "rockylinux:9" in content
        assert "visudo -cf -" in content
        assert "parse_df_percent" in content

    def test_parse_env_file_skips_unmarked_default_root_outside_source_checkout(self, tmp_path, monkeypatch):
        from sysadmin.shared import env_io

        fake_site_packages = tmp_path / "site-packages"
        fake_site_packages.mkdir()
        (fake_site_packages / ".env").write_text("LLM_MODEL=wrong/unrelated\n", encoding="utf-8")

        empty_cwd = tmp_path / "empty_cwd"
        empty_cwd.mkdir()

        # When both _DEFAULT_REPO_ROOT and _PACKAGE_ROOT point to a dir without pyproject.toml
        # (e.g. site-packages), fallback must NOT load an unrelated .env there.
        monkeypatch.setattr(env_io, "_DEFAULT_REPO_ROOT", fake_site_packages)
        monkeypatch.setattr(env_io, "_PACKAGE_ROOT", fake_site_packages)
        monkeypatch.chdir(empty_cwd)

        resolved, values = env_io.parse_env_file(None)
        assert resolved is None
        assert values == {}
