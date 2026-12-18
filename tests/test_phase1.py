"""Comprehensive regression tests covering all Phase 1 tasks (P1-1 through P1-7)."""
from __future__ import annotations

import json
import subprocess
from unittest.mock import MagicMock, patch

from sysadmin import optimize as opt_mod
from sysadmin.audit import AuditLogger
from sysadmin.audit_dataset import audit_to_dspy_examples, extract_verified_incidents
from sysadmin.dataset import (
    build_three_way_splits,
    generate_multidomain_eval_cases,
    split_multidomain_eval_cases,
)
from sysadmin.escalation import AttemptRecord
from sysadmin.executor import SecureExecutor
from sysadmin.log_collector import LogCollector
from sysadmin.monitor import Metrics, NetworkMonitor
from sysadmin.orchestrator import MultiDomainOrchestrator
from sysadmin.plugins.base import DomainPlugin, IncidentEvent, PluginVerification
from sysadmin.plugins.disk_plugin import DiskPlugin
from sysadmin.plugins.systemd_plugin import SystemdPlugin, normalize_unit_name
from sysadmin.policy import PolicyEngine
from sysadmin.signatures import DiagnosisResult
from sysadmin.verifier import NetworkVerifier, detect_default_gateway
from sysadmin.watchdog import ping as watchdog_ping
from sysadmin.watchdog import reset_wifi as watchdog_reset_wifi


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


class TestP11OrchestratorIsolationAndUnification:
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


class TestP12PolicyEngineAndSingleLLM:
    def test_policy_engine_full_branch_coverage_and_cross_domain_impossibility(self):
        pe = PolicyEngine()

        # Healthy -> none
        p_ok = pe.decide(
            "wifi",
            "wlP9s9",
            DiagnosisResult(issue_detected=False, issue_type="none", severity="none"),
        )
        assert p_ok.action == "none" and p_ok.escalate is False

        # Monitor-only -> escalate
        p_mon = pe.decide(
            "systemd",
            "sshd.service",
            DiagnosisResult(issue_detected=True, issue_type="service_crash", severity="critical"),
            auto_remediate_allowed=False,
            policy_note="unlisted",
        )
        assert p_mon.action == "escalate" and p_mon.escalate is True

        # Unsupported domain -> escalate
        p_dom = pe.decide(
            "storage_san",
            "lun0",
            DiagnosisResult(issue_detected=True, issue_type="disk_journal_bloat", severity="critical"),
        )
        assert p_dom.action == "escalate" and "Unsupported domain" in p_dom.reason

        # Cross-domain hallucination (disk issue on wifi domain) -> structurally impossible
        p_cross = pe.decide(
            "wifi",
            "wlP9s9",
            DiagnosisResult(issue_detected=True, issue_type="disk_journal_bloat", severity="critical"),
        )
        assert p_cross.action == "escalate" and "Cross-domain" in p_cross.reason

        # Always-escalate issue types
        for dom, itype in (
            ("systemd", "service_config_error"),
            ("systemd", "service_dependency_error"),
            ("disk", "disk_data_growth"),
            ("disk", "disk_inode_exhaustion"),
        ):
            plan = pe.decide(
                dom,
                "target",
                DiagnosisResult(issue_detected=True, issue_type=itype, severity="critical"),  # type: ignore[arg-type]
            )
            assert plan.action == "escalate" and plan.escalate is True

        # Direct domain mappings
        assert pe.decide("wifi", "wl0", DiagnosisResult(issue_detected=True, issue_type="wifi_rx_degraded", severity="critical")).action == "wifi_reset"
        assert pe.decide("wifi", "wl0", DiagnosisResult(issue_detected=True, issue_type="interface_down", severity="critical")).action == "wifi_up"
        assert pe.decide("wifi", "wl0", DiagnosisResult(issue_detected=True, issue_type="auth_or_dhcp_error", severity="warning")).action == "nmcli_reconnect"
        assert pe.decide("wifi", "wl0", DiagnosisResult(issue_detected=True, issue_type="firmware_hang", severity="critical")).action == "driver_reload"
        assert pe.decide("systemd", "nginx.service", DiagnosisResult(issue_detected=True, issue_type="service_crash", severity="critical")).action == "service_restart"
        assert pe.decide("systemd", "postgresql.service", DiagnosisResult(issue_detected=True, issue_type="service_oom", severity="critical")).action == "service_restart"
        assert pe.decide("disk", "/", DiagnosisResult(issue_detected=True, issue_type="disk_journal_bloat", severity="critical")).action == "journal_vacuum"
        assert pe.decide("disk", "/var", DiagnosisResult(issue_detected=True, issue_type="disk_cache_bloat", severity="warning")).action == "pkg_cache_clean"

        # Repeated OOM escalates after 1 attempt
        oom_repeat = pe.decide(
            "systemd",
            "postgresql.service",
            DiagnosisResult(issue_detected=True, issue_type="service_oom", severity="critical"),
            attempt_history=[AttemptRecord(ts=1.0, action="service_restart", executed=True, recovered=False)],
        )
        assert oom_repeat.action == "escalate" and "service_oom" in oom_repeat.reason

        # Permission error escalates without tier promotion
        perm = pe.decide(
            "wifi",
            "wl0",
            DiagnosisResult(issue_detected=True, issue_type="wifi_rx_degraded", severity="critical"),
            attempt_history=[AttemptRecord(ts=1.0, action="wifi_reset", executed=False, recovered=False, permission_error=True)],
        )
        assert perm.action == "escalate" and "Permission" in perm.reason

        # Tier promotion on wifi (reset -> nmcli -> driver_reload -> escalate)
        p_t2 = pe.decide(
            "wifi",
            "wl0",
            DiagnosisResult(issue_detected=True, issue_type="wifi_rx_degraded", severity="critical"),
            attempt_history=[AttemptRecord(ts=1.0, action="wifi_reset", executed=True, recovered=False)],
        )
        assert p_t2.action == "nmcli_reconnect"
        p_t3 = pe.decide(
            "wifi",
            "wl0",
            DiagnosisResult(issue_detected=True, issue_type="wifi_rx_degraded", severity="critical"),
            attempt_history=[
                AttemptRecord(ts=1.0, action="wifi_reset", executed=True, recovered=False),
                AttemptRecord(ts=2.0, action="nmcli_reconnect", executed=True, recovered=False),
            ],
        )
        assert p_t3.action == "driver_reload"
        # Exhausted max_attempts
        p_max = pe.decide(
            "wifi",
            "wl0",
            DiagnosisResult(issue_detected=True, issue_type="wifi_rx_degraded", severity="critical"),
            attempt_history=[
                AttemptRecord(ts=1.0, action="wifi_reset", executed=True, recovered=False),
                AttemptRecord(ts=2.0, action="nmcli_reconnect", executed=True, recovered=False),
                AttemptRecord(ts=3.0, action="driver_reload", executed=True, recovered=False),
            ],
            max_attempts=3,
        )
        assert p_max.action == "escalate"

        # Systemd exhausted after single service_restart (no service_reload fallback!)
        p_sys_exhaust = pe.decide(
            "systemd",
            "nginx.service",
            DiagnosisResult(issue_detected=True, issue_type="service_crash", severity="critical"),
            attempt_history=[AttemptRecord(ts=1.0, action="service_restart", executed=True, recovered=False)],
            tiers=["service_restart"],
        )
        assert p_sys_exhaust.action == "escalate"

        # Disallowed cross-domain tier injected manually is still blocked by structural guard
        p_bad_tier = pe.decide(
            "systemd",
            "nginx.service",
            DiagnosisResult(issue_detected=True, issue_type="service_crash", severity="critical"),
            attempt_history=[AttemptRecord(ts=1.0, action="service_restart", executed=True, recovered=False)],
            tiers=["service_restart", "wifi_reset"],
        )
        assert p_bad_tier.action == "escalate" and "Policy Guard" in p_bad_tier.reason

    def test_optimize_has_no_duplicate_main_entrypoint(self):
        assert not hasattr(opt_mod, "main")


class TestP13SystemdPluginFixes:
    def test_normalize_unit_name_supports_instanced_units_with_dots(self):
        assert normalize_unit_name("nginx@site.com") == "nginx@site.com.service"
        assert normalize_unit_name("nginx@site.com.service") == "nginx@site.com.service"
        assert normalize_unit_name("app.worker") == "app.worker.service"
        assert normalize_unit_name("backup.timer") == "backup.timer"
        assert normalize_unit_name("docker.socket") == "docker.socket"
        assert normalize_unit_name("var-log.mount") == "var-log.mount"

    def test_no_service_reload_in_systemd_tiers(self):
        assert SystemdPlugin.remediation_tiers == ("service_restart",)
        assert "service_reload" not in SystemdPlugin.allowed_action_names

    def test_detects_crash_looping_auto_restart_service(self):
        plugin = SystemdPlugin(allowed_services=["nginx.service"], max_failures=1, simulate=False)

        def fake_run(cmd, **_kw):
            if "--state=failed" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            if "--state=activating" in cmd:
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout="nginx.service loaded activating auto-restart A high performance web server\n",
                    stderr="",
                )
            if "NRestarts" in cmd and "--value" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout=f"{restarts[0]}\n", stderr="")
            if "show" in cmd:
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout=f"ActiveState=activating\nSubState=auto-restart\nResult=exit-code\nExecMainStatus=1\nNRestarts={restarts[0]}\n",
                    stderr="",
                )
            if cmd[0] == "journalctl":
                return subprocess.CompletedProcess(cmd, 0, stdout="nginx crash\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        restarts = [1]
        with patch("sysadmin.plugins.systemd_plugin.subprocess.run", side_effect=fake_run):
            # Tick 1: baseline NRestarts=1 recorded, not yet increasing
            assert plugin.check_health() == []
            # Tick 2: NRestarts increased to 2 -> crash loop detected!
            restarts[0] = 2
            cands = plugin.check_health()
            assert len(cands) == 1
            assert cands[0].target == "nginx.service"
            assert cands[0].metrics.get("crash_loop") is True
            ev = plugin.collect_context(cands[0])
            assert "nginx crash" in ev.recent_logs

    def test_zero_journalctl_and_systemctl_show_calls_during_cooldown_or_halt(self, tmp_path):
        audit = AuditLogger(str(tmp_path / "audit.jsonl"))
        exe = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"], automated=True)
        plugin = SystemdPlugin(allowed_services=["nginx.service"], max_failures=1, simulate=False)

        called_cmds: list[list[str]] = []

        def fake_run(cmd, **_kw):
            called_cmds.append(list(cmd))
            if "--state=failed" in cmd:
                return subprocess.CompletedProcess(
                    cmd, 0, stdout="nginx.service loaded failed failed nginx\n", stderr=""
                )
            if "--state=activating" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            if "show" in cmd:
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout="ActiveState=failed\nSubState=failed\nResult=exit-code\nExecMainStatus=1\nNRestarts=2\n",
                    stderr="",
                )
            if cmd[0] == "journalctl":
                return subprocess.CompletedProcess(cmd, 0, stdout="segfault\n", stderr="")
            if "is-active" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout="active\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        fake_diag = MagicMock(
            return_value=DiagnosisResult(
                issue_detected=True, issue_type="service_crash", severity="critical"
            )
        )
        orch = MultiDomainOrchestrator(
            plugins=[plugin],
            executor=exe,
            audit=audit,
            diagnoser=fake_diag,
            cooldown=300.0,
            post_reset_sleep=0.0,
            dry_run=True,
        )

        with patch("sysadmin.plugins.systemd_plugin.subprocess.run", side_effect=fake_run):
            # Cycle 1: triggers, collects context once, executes, enters cooldown
            assert orch.run_once() == 1
            called_cmds.clear()
            # Cycle 2: still failed, but in cooldown -> ZERO journalctl or systemctl show calls!
            assert orch.run_once() == 0

        assert not any(c[0] == "journalctl" for c in called_cmds)
        assert not any("show" in c for c in called_cmds)


class TestP14CollectorsMonitorVerifier:
    def test_log_collector_uses_journalctl_k_not_dmesg(self):
        captured: list[list[str]] = []

        def fake_run(cmd, **_kw):
            captured.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0, stdout="mt7925e firmware crash\n", stderr="")

        with patch("sysadmin.log_collector.subprocess.run", side_effect=fake_run):
            out = LogCollector("wlP9s9", since="5 min ago").collect()

        assert len(captured) == 2
        assert captured[1][0] == "journalctl"
        assert "-k" in captured[1]
        assert "--since" in captured[1] and "5 min ago" in captured[1]
        assert "err..warning" in captured[1]
        assert not any(c[0] == "dmesg" for c in captured)
        assert "[kernel]" in out

    def test_monitor_edge_cases_and_unit_parsing(self):
        mon = NetworkMonitor("wlP9s9")
        # up + 0.0/0.0 disconnected state is anomalous
        assert mon.detect_anomaly(Metrics("wlP9s9", "up", 0.0, 0.0, -100)) is True
        # idle 0.0/6.0 below TX floor (50 Mbps) is NOT a false positive
        assert mon.detect_anomaly(Metrics("wlP9s9", "up", 0.0, 6.0, -60)) is False
        # real RX stall with TX >= 50 Mbps IS anomalous
        assert mon.detect_anomaly(Metrics("wlP9s9", "up", 1.0, 150.0, -50)) is True

        # kBit/s and GBit/s parsing + resolved iw binary
        iw_kbit = "signal: -52 dBm\nrx bitrate: 500 kBit/s\ntx bitrate: 1.2 GBit/s\n"
        with (
            patch("sysadmin.monitor.resolve_binary", return_value="/usr/sbin/iw") as mock_res,
            patch("sysadmin.monitor.subprocess.run", return_value=MagicMock(stdout=iw_kbit, returncode=0)) as mock_run,
        ):
            rx, tx, sig = mon._get_link_info()
        mock_res.assert_called_once_with("iw", "/usr/sbin/iw")
        assert mock_run.call_args[0][0][0] == "/usr/sbin/iw"
        assert rx == 0.5
        assert tx == 1200.0
        assert sig == -52

    def test_verifier_passes_interface_pin_on_linux_and_autodetects_gateway(self):
        mon = NetworkMonitor("wlP9s9")
        with (
            patch("sysadmin.verifier.platform.system", return_value="Linux"),
            patch("sysadmin.verifier.subprocess.run") as mock_run,
        ):
            mock_run.side_effect = [
                subprocess.CompletedProcess(["ip"], 0, stdout="default via 10.0.0.1 dev wlP9s9 proto dhcp\n", stderr=""),
                subprocess.CompletedProcess(["ping"], 0, stdout="", stderr=""),
            ]
            assert NetworkVerifier(mon, gateway="").ping_gateway() is True
            ping_cmd = mock_run.call_args_list[1][0][0]
            assert ping_cmd[:3] == ["ping", "-I", "wlP9s9"]
            assert ping_cmd[-1] == "10.0.0.1"

        with patch(
            "sysadmin.verifier.subprocess.run",
            return_value=subprocess.CompletedProcess(["ip"], 0, stdout="default via 192.168.50.1 dev wlan0\n", stderr=""),
        ):
            assert detect_default_gateway("wlan0") == "192.168.50.1"

    def test_executor_resolves_sudo_binary(self, tmp_path):
        audit = AuditLogger(str(tmp_path / "audit.jsonl"))
        exe = SecureExecutor(audit, dry_run=True)
        with patch("sysadmin.executor.resolve_binary", return_value="/sbin/sudo"):
            built = exe._build_cmds_for_target("journal_vacuum", "/")
        assert built is not None
        assert built[1][0][0] == "/sbin/sudo"


class TestP15DiskPluginImprovements:
    def test_var_and_var_log_mounts_allowed_for_safe_cleanup(self, tmp_path):
        audit = AuditLogger(str(tmp_path / "audit.jsonl"))
        exe = SecureExecutor(audit, dry_run=True, automated=True)
        assert exe.execute_for_target("journal_vacuum", "/var", "bloat") is True
        assert exe.execute_for_target("pkg_cache_clean", "/var/log", "cache") is True
        assert exe.execute_for_target("journal_vacuum", "/data", "disallowed") is False

        plugin = DiskPlugin(
            mounts=["/var", "/data"],
            max_failures=1,
            simulate=True,
            simulated_samples=[
                {"mount": "/var", "space_pct": 91.0, "inode_pct": 12.0, "logs": "4G journal"},
            ],
        )
        events = plugin.poll()
        assert len(events) == 1
        assert events[0].target == "/var"
        assert events[0].auto_remediate_allowed is True

    def test_df_failure_returns_error_and_recovered_false(self):
        plugin = DiskPlugin(mounts=["/"], simulate=False)
        with patch(
            "sysadmin.plugins.disk_plugin.subprocess.run",
            return_value=subprocess.CompletedProcess(["df"], 1, stdout="", stderr="df: /mnt: stale"),
        ):
            metrics = plugin.collect_mount_metrics("/")
            assert metrics["space_pct"] is None
            assert "error" in metrics
            ver = plugin.verify("/")
            assert ver.recovered is False
            assert "error" in ver.details

    def test_collect_disk_context_bounded_and_resilient_to_permission_denied(self):
        plugin = DiskPlugin(mounts=["/"], max_log_chars=400, simulate=False)

        def fake_run(cmd, **_kw):
            if cmd[0] == "journalctl":
                return subprocess.CompletedProcess(
                    cmd, 0, stdout="Archived and active journals take up 150.0M in the file system.\n", stderr=""
                )
            if cmd[:2] == ["du", "-sh"]:
                return subprocess.CompletedProcess(
                    cmd, 1, stdout="150M\t/var/log/journal\n", stderr="du: cannot read: Permission denied\n"
                )
            if "--max-depth=1" in cmd:
                return subprocess.CompletedProcess(
                    cmd,
                    1,
                    stdout=(
                        "du: cannot read directory '/var/lib/private': Permission denied\n"
                        "42000\t/var/lib/postgresql\n"
                        "320\t/var/log\n"
                        "12\t/tmp\n"
                    ),
                    stderr="Permission denied",
                )
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with patch("sysadmin.plugins.disk_plugin.subprocess.run", side_effect=fake_run):
            ctx = plugin.collect_disk_context("/")

        assert len(ctx) <= 400
        assert "42000M\t/var/lib/postgresql" in ctx
        assert "Permission denied" not in ctx


class TestP16AuditRotationAndMultiDomainCorrelation:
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


class TestP17EvalHygieneAndWatchdog:
    def test_multidomain_eval_dataset_size_schema_and_disjoint_splits(self):
        cases = generate_multidomain_eval_cases()
        assert len(cases) >= 30
        domains = {c["domain"] for c in cases}
        assert domains == {"wifi", "systemd", "disk"}

        train, val, test = split_multidomain_eval_cases(seed=42)
        train_ids = {c["case_id"] for c in train}
        val_ids = {c["case_id"] for c in val}
        test_ids = {c["case_id"] for c in test}
        assert train_ids.isdisjoint(val_ids)
        assert train_ids.isdisjoint(test_ids)
        assert val_ids.isdisjoint(test_ids)
        assert len(train_ids | val_ids | test_ids) == len(cases)

        t_ex, v_ex, te_ex = build_three_way_splits(target="incident")
        assert {e.case_id for e in t_ex}.isdisjoint({e.case_id for e in v_ex})
        assert {e.case_id for e in v_ex}.isdisjoint({e.case_id for e in te_ex})

    def test_gepa_valset_never_used_for_regression_guard(self, tmp_path):
        fake_compiled = MagicMock()
        fake_gepa = MagicMock()
        fake_gepa.compile.return_value = fake_compiled
        eval_datasets: list = []

        def spy_eval(module, dataset, metric_fn, **_kw):
            eval_datasets.append(dataset)
            return 0.9

        with (
            patch("sysadmin.optimize.configure_lm", return_value=MagicMock()),
            patch("sysadmin.optimize.dspy.GEPA", return_value=fake_gepa),
            patch("sysadmin.optimize.evaluate_module", side_effect=spy_eval),
        ):
            res = opt_mod.run_optimization(
                model="gemini/gemini-2.5-flash",
                target="incident",
                optimizer_name="gepa",
                gepa_max_metric_calls=10,
                output_path=str(tmp_path / "compiled_incident.json"),
            )

        assert res["saved"] is True
        gepa_valset = fake_gepa.compile.call_args.kwargs["valset"]
        gepa_val_ids = {e.case_id for e in gepa_valset}
        assert len(eval_datasets) == 2
        for held_out in eval_datasets:
            held_out_ids = {e.case_id for e in held_out}
            assert held_out_ids.isdisjoint(gepa_val_ids)

    def test_watchdog_enforces_subprocess_timeouts_and_stale_units_removed(self):
        with patch(
            "sysadmin.watchdog.subprocess.run",
            side_effect=subprocess.TimeoutExpired(cmd=["ping"], timeout=5),
        ):
            assert watchdog_ping("192.168.8.1", iface="wlP9s9", timeout=2) is False

        with patch(
            "sysadmin.watchdog.subprocess.run",
            side_effect=subprocess.TimeoutExpired(cmd=["sudo"], timeout=15),
        ):
            assert watchdog_reset_wifi("wlP9s9") is False

        from pathlib import Path

        repo_root = Path(__file__).resolve().parent.parent
        assert not (repo_root / "deploy" / "wifi-watchdog.service").exists()
        assert not (repo_root / "deploy" / "wifi-watchdog-fast.service").exists()
