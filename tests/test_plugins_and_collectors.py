"""Tests for WiFi/systemd/disk domain plugins, metric monitors, log collectors, and verifiers."""
from __future__ import annotations

import subprocess
from unittest.mock import MagicMock, patch

import pytest

from sysadmin.clients.executor import SecureExecutor
from sysadmin.plugins import DiskPlugin, SystemdPlugin, normalize_unit_name
from sysadmin.plugins.disk_plugin import parse_df_percent
from sysadmin.plugins.monitor import Metrics, NetworkMonitor, SimulatedNetworkMonitor
from sysadmin.plugins.verifier import (
    NetworkVerifier,
    SimulatedNetworkVerifier,
    VerificationResult,
    detect_default_gateway,
)
from sysadmin.services.orchestrator import MultiDomainOrchestrator
from sysadmin.services.policy import PolicyEngine
from sysadmin.services.signatures import DiagnosisResult
from sysadmin.shared.log_collector import LogCollector, SimulatedLogCollector
from sysadmin.storage.audit import AuditLogger


@pytest.fixture
def monitor():
    return NetworkMonitor("wlP9s9", rx_threshold=10.0, ratio_threshold=10.0, max_failures=3)


class TestAnomalyDetection:
    def test_healthy_no_anomaly(self, monitor):
        assert monitor.detect_anomaly(Metrics("wlP9s9", "up", 500.0, 500.0, -45)) is False

    def test_interface_down_is_anomaly(self, monitor):
        assert monitor.detect_anomaly(Metrics("wlP9s9", "down", 0.0, 0.0, -100)) is True

    def test_mt7925_bug_detected(self, monitor):
        assert monitor.detect_anomaly(Metrics("wlP9s9", "up", 6.0, 258.0, -45)) is True

    def test_low_rx_low_tx_no_anomaly(self, monitor):
        assert monitor.detect_anomaly(Metrics("wlP9s9", "up", 5.0, 5.0, -80)) is False


class TestLinkInfoAndFailures:
    @patch("subprocess.run")
    def test_parses_connected_and_not_connected_iw(self, mock_run, monitor):
        iw_ok = "signal: -47 dBm\nrx bitrate: 540.4 MBit/s\ntx bitrate: 576.4 MBit/s\n"
        mock_run.return_value = MagicMock(stdout=iw_ok, returncode=0)
        assert monitor._get_link_info() == (540.4, 576.4, -47)

        mock_run.return_value = MagicMock(stdout="Not connected.\n", returncode=0)
        assert monitor._get_link_info() == (0.0, 0.0, -100)

    def test_transient_glitch_resets_counter(self, monitor):
        bad = Metrics("wlP9s9", "up", 6.0, 258.0, -45)
        good = Metrics("wlP9s9", "up", 500.0, 500.0, -45)
        assert monitor.check_sample(bad) is False
        assert monitor.check_sample(bad) is False
        assert monitor.check_sample(good) is False
        assert monitor.check_sample(bad) is False

    def test_simulator_stops_at_max_cycles(self):
        sim = SimulatedNetworkMonitor("wlP9s9", interval=0.0, max_failures=3)
        hits = []
        sim.run_loop(hits.append, max_cycles=8)
        assert len(hits) == 2


class TestLogCollector:
    @patch("subprocess.run")
    def test_filters_only_relevant_wifi_lines_and_caps_length(self, mock_run):
        nm_out = (
            "Dec 11 00:01:00 host NetworkManager: unrelated ethernet message\n"
            "Dec 11 00:01:05 host NetworkManager: dhcp4 (wlP9s9): request timed out\n"
        )
        dmesg_out = (
            "[100.1] usb 1-1: unrelated USB device\n"
            "[100.5] mt7925e 0000:09:00.0: firmware crash detected\n"
        )
        mock_run.side_effect = [
            MagicMock(stdout=nm_out, returncode=0),
            MagicMock(stdout=dmesg_out, returncode=0),
        ]
        collector = LogCollector("wlP9s9", max_chars=500)
        text = collector.collect()
        assert "dhcp4 (wlP9s9)" in text
        assert "firmware crash" in text
        assert "unrelated USB" not in text
        assert len(text) <= 500

    @patch("subprocess.run")
    def test_returns_clean_message_when_commands_unavailable(self, mock_run):
        mock_run.side_effect = FileNotFoundError("journalctl not found")
        collector = LogCollector("wlP9s9")
        text = collector.collect()
        assert "No recent WiFi" in text

    def test_simulated_log_collector_cycles_scenarios(self):
        sim = SimulatedLogCollector("wlP9s9")
        first = sim.collect()
        second = sim.collect()
        third = sim.collect()
        assert "6.0 MBit/s" in first
        assert "dhcp4" in second
        assert "firmware crash" in third


class TestNetworkVerifier:
    @patch("subprocess.run")
    def test_verify_recovers_when_metrics_and_ping_succeed(self, mock_run):
        mon = NetworkMonitor("wlP9s9")
        mon.collect = MagicMock(return_value=Metrics("wlP9s9", "up", 550.0, 576.0, -45))
        mock_run.return_value = MagicMock(returncode=0)

        ver = NetworkVerifier(mon, gateway="192.168.8.1").verify()
        assert ver.recovered is True
        assert ver.ping_ok is True

    @patch("subprocess.run")
    def test_verify_fails_when_metrics_ok_but_ping_fails(self, mock_run):
        mon = NetworkMonitor("wlP9s9")
        mon.collect = MagicMock(return_value=Metrics("wlP9s9", "up", 550.0, 576.0, -45))
        mock_run.side_effect = subprocess.CalledProcessError(1, ["ping"])

        ver = NetworkVerifier(mon, gateway="192.168.8.1").verify()
        assert ver.recovered is False
        assert ver.ping_ok is False

    def test_verify_skips_ping_when_metrics_still_anomalous(self):
        mon = NetworkMonitor("wlP9s9")
        mon.collect = MagicMock(return_value=Metrics("wlP9s9", "up", 6.0, 258.0, -45))
        verifier = NetworkVerifier(mon, gateway="192.168.8.1")
        verifier.ping_gateway = MagicMock(return_value=True)

        ver = verifier.verify()
        assert ver.recovered is False
        verifier.ping_gateway.assert_not_called()

    def test_simulated_verifier_cycles_outcomes(self):
        mon = NetworkMonitor("wlP9s9")
        sim = SimulatedNetworkVerifier(
            mon,
            outcomes=[
                VerificationResult(False, Metrics("wlP9s9", "up", 6.0, 258.0, -45), False),
                VerificationResult(True, Metrics("wlP9s9", "up", 600.0, 576.0, -44), True),
            ],
        )
        assert sim.verify().recovered is False
        assert sim.verify().recovered is True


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


class TestSystemdPluginFixes:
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


class TestCollectorsMonitorVerifier:
    def test_log_collector_uses_journalctl_k_not_dmesg(self):
        captured: list[list[str]] = []

        def fake_run(cmd, **_kw):
            captured.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0, stdout="mt7925e firmware crash\n", stderr="")

        with patch("sysadmin.shared.log_collector.subprocess.run", side_effect=fake_run):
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
            patch("sysadmin.plugins.monitor.resolve_binary", return_value="/usr/sbin/iw") as mock_res,
            patch("sysadmin.plugins.monitor.subprocess.run", return_value=MagicMock(stdout=iw_kbit, returncode=0)) as mock_run,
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
            patch("sysadmin.shared.net.platform.system", return_value="Linux"),
            patch("subprocess.run") as mock_run,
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
            "sysadmin.plugins.verifier.subprocess.run",
            return_value=subprocess.CompletedProcess(["ip"], 0, stdout="default via 192.168.50.1 dev wlan0\n", stderr=""),
        ):
            assert detect_default_gateway("wlan0") == "192.168.50.1"

    def test_executor_resolves_sudo_binary(self, tmp_path):
        audit = AuditLogger(str(tmp_path / "audit.jsonl"))
        exe = SecureExecutor(audit, dry_run=True)
        with patch("sysadmin.clients.executor.resolve_binary", return_value="/sbin/sudo"):
            built = exe._build_cmds_for_target("journal_vacuum", "/")
        assert built is not None
        assert built[1][0][0] == "/sbin/sudo"


class TestDiskPluginImprovements:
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
        plugin = DiskPlugin(mounts=["/"], max_log_chars=400, simulate=False, du_timeout=12)
        seen_timeouts: list[int | None] = []

        def fake_run(cmd, **kw):
            if cmd[0] == "du":
                seen_timeouts.append(kw.get("timeout"))
            if cmd[0] == "journalctl":
                return subprocess.CompletedProcess(
                    cmd, 0, stdout="Archived and active journals take up 150.0M in the file system.\n", stderr=""
                )
            if cmd[:2] == ["du", "-sh"]:
                return subprocess.CompletedProcess(
                    cmd,
                    1,
                    stdout="150M\t/var/log/journal\n",
                    stderr="du: cannot read directory '/var/lib/docker': Permission denied\n",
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
                    stderr="du: cannot read directory '/var/lib/postgresql/16/main': Permission denied\n",
                )
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with patch("sysadmin.plugins.disk_plugin.subprocess.run", side_effect=fake_run):
            ctx = plugin.collect_disk_context("/")

        assert len(ctx) <= 400
        assert "42000M\t/var/lib/postgresql" in ctx
        assert "[unreadable-dirs (likely root/service data)]" in ctx
        assert "/var/lib/postgresql/16/main" in ctx
        assert "/var/lib/private" in ctx
        assert "/var/lib/docker" in ctx
        assert "Permission denied" not in ctx
        assert "du: cannot read" not in ctx
        assert seen_timeouts == [12, 12]

    def test_p19_forensics_preserves_du_stderr_and_executor_uses_action_spec_timeouts(self, tmp_path):
        from sysadmin.storage.forensics import ForensicCollector

        collector = ForensicCollector(output_dir=tmp_path / "forensics", simulate=False)

        def fake_probe_run(cmd, **_kw):
            if cmd[0] == "du":
                return subprocess.CompletedProcess(
                    cmd,
                    1,
                    stdout="320\t/var/log\n",
                    stderr="du: cannot read directory '/var/lib/postgresql': Permission denied\n",
                )
            return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

        with patch("sysadmin.storage.forensics.subprocess.run", side_effect=fake_probe_run):
            probes = collector._collect_probes("disk", "/")
        assert "320\t/var/log" in probes["top_dirs"]
        assert "[unreadable-dirs (likely root/service data)]" in probes["top_dirs"]
        assert "/var/lib/postgresql" in probes["top_dirs"]

        # SecureExecutor forwards per-ActionSpec timeouts (90s restart/pkg_cache, 60s journal_vacuum, 30s wifi)
        audit = AuditLogger(str(tmp_path / "audit.jsonl"))
        exe = SecureExecutor(audit, dry_run=False, allowed_services=["postgresql.service"], automated=True)
        recorded_timeouts: list[tuple[str, int | None]] = []

        def fake_exec_run(cmd, **kw):
            recorded_timeouts.append((cmd[-1], kw.get("timeout")))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with patch("sysadmin.clients.executor.subprocess.run", side_effect=fake_exec_run):
            assert exe.execute_for_target("service_restart", "postgresql.service", "test") is True
            assert exe.execute_for_target("journal_vacuum", "/", "test") is True
            assert exe.execute_for_target("pkg_cache_clean", "/", "test") is True
            assert exe.execute_for_target("wifi_up", "wlP9s9", "test") is True

        assert recorded_timeouts[0][1] == 90
        assert recorded_timeouts[1][1] == 60
        assert recorded_timeouts[2][1] == 90
        assert recorded_timeouts[3][1] == 30

    def test_medium_fixes_nrestarts_parse_failure_partial_df_and_shared_du_extractor(self):
        import ast
        from pathlib import Path

        from sysadmin.shared.disk_io import extract_unreadable_du_paths

        # 1. F40: Unparseable NRestarts returns ok=False, marks unit failed, and preserves baseline counter
        svc = SystemdPlugin(allowed_services=["nginx.service"], max_failures=1, simulate=False)
        svc._last_n_restarts["nginx.service"] = 4

        def fake_systemd_cmd(cmd, timeout=5):
            if "list-units" in cmd and "--state=failed" in cmd:
                return 0, ""
            if "list-units" in cmd and "--state=activating" in cmd:
                return 0, "nginx.service loaded activating auto-restart Nginx\n"
            if "NRestarts" in cmd:
                return 0, "not-a-number\n"
            return 0, ""

        with patch.object(svc, "_run_cmd", side_effect=fake_systemd_cmd):
            res_svc = svc.check_health_detailed()
        assert res_svc.poll_ok is True
        assert "nginx.service" in res_svc.failed_targets
        assert svc._last_n_restarts["nginx.service"] == 4

        # 2. F52: Partial df failure (`df -P` fails, `df -i` healthy) marks mount failed and preserves failure count
        disk = DiskPlugin(mounts=["/"], space_threshold=85.0, inode_threshold=85.0, max_failures=2, simulate=False)
        disk._failure_counts["/"] = 1
        with patch.object(
            disk,
            "collect_mount_metrics",
            return_value={
                "mount": "/",
                "space_pct": None,
                "inode_pct": 20.0,
                "space_threshold": 85.0,
                "inode_threshold": 85.0,
                "error": "df_space_failed(rc=1)",
            },
        ):
            res_partial = disk.check_health_detailed()
        assert res_partial.poll_ok is False
        assert res_partial.failed_targets == {"/"}
        assert res_partial.anomalous_targets == set()
        assert disk._failure_counts["/"] == 1

        # Partial df failure (`df -P` fails) WITH genuine inode exhaustion (>= 85%) STILL triggers anomaly!
        with patch.object(
            disk,
            "collect_mount_metrics",
            return_value={
                "mount": "/",
                "space_pct": None,
                "inode_pct": 95.0,
                "space_threshold": 85.0,
                "inode_threshold": 85.0,
                "error": "df_space_failed(rc=1)",
            },
        ):
            res_inode = disk.check_health_detailed()
        assert res_inode.poll_ok is True
        assert res_inode.anomalous_targets == {"/"}
        assert len(res_inode.triggered_candidates) == 1

        # 3. F46: forensics.py uses shared sysadmin.shared.disk_io without importing from plugins
        forensics_src = (
            Path(__file__).resolve().parent.parent / "sysadmin" / "storage" / "forensics.py"
        ).read_text(encoding="utf-8")
        tree = ast.parse(forensics_src)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert "plugins" not in node.module
        assert extract_unreadable_du_paths("du: cannot read directory '/var/lib/pg': Permission denied") == [
            "/var/lib/pg"
        ]
