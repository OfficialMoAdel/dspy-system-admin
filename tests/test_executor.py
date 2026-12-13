"""Tests for secure executor whitelist validation across all 3 tiers."""
import json
import subprocess
from unittest.mock import MagicMock, patch

import pytest

from sysadmin.audit import AuditLogger
from sysadmin.executor import SecureExecutor


@pytest.fixture
def audit_file(tmp_path):
    return tmp_path / "audit.jsonl"


@pytest.fixture
def executor(audit_file):
    return SecureExecutor(AuditLogger(str(audit_file)), dry_run=True, step_delay=0.0)


def _read_audit(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class TestTieredWhitelist:
    def test_tier1_wifi_reset_commands(self, executor):
        cmds = executor._build_cmds("wifi_reset", "wlP9s9")
        assert cmds == [
            ["/usr/bin/sudo", "-n", "/usr/sbin/ip", "link", "set", "wlP9s9", "down"],
            ["/usr/bin/sudo", "-n", "/usr/sbin/ip", "link", "set", "wlP9s9", "up"],
        ]

    def test_tier2_nmcli_reconnect_commands(self, executor):
        cmds = executor._build_cmds("nmcli_reconnect", "wlP9s9")
        assert cmds == [
            ["/usr/bin/sudo", "-n", "/usr/bin/nmcli", "device", "disconnect", "wlP9s9"],
            ["/usr/bin/sudo", "-n", "/usr/bin/nmcli", "device", "connect", "wlP9s9"],
        ]

    def test_tier3_driver_reload_commands(self, executor):
        cmds = executor._build_cmds("driver_reload", "wlP9s9")
        assert cmds == [
            ["/usr/bin/sudo", "-n", "/usr/sbin/modprobe", "-r", "mt7925e"],
            ["/usr/bin/sudo", "-n", "/usr/sbin/modprobe", "mt7925e"],
        ]

    def test_injection_and_disallowed_blocked(self, executor):
        assert executor._build_cmds("rm_rf_root", "wlP9s9") is None
        assert executor._build_cmds("driver_reload", "eth0") is None
        assert executor._build_cmds("wifi_reset; rm -rf /", "wlP9s9") is None
        assert executor._build_cmds("wifi_reset", "wlP9s9; id") is None


class TestExecute:
    @patch("sysadmin.executor.time.sleep")
    @patch("subprocess.run")
    def test_real_exec_with_step_delay_and_stderr_on_failure(self, mock_run, mock_sleep, audit_file):
        mock_run.return_value = MagicMock(returncode=1, stderr="modprobe: Module in use")
        ex = SecureExecutor(AuditLogger(str(audit_file)), dry_run=False, step_delay=1.0)
        assert ex.execute("driver_reload", "wlP9s9", "fw hang") is False
        entries = _read_audit(audit_file)
        assert entries[0]["event"] == "intent" and len(entries[0]["cmds"]) == 2
        assert entries[1]["event"] == "action" and "Module in use" in entries[1]["stderr"]

    @patch("subprocess.run")
    def test_timeout_logged(self, mock_run, audit_file):
        mock_run.side_effect = subprocess.TimeoutExpired(cmd=["sudo"], timeout=30)
        ex = SecureExecutor(AuditLogger(str(audit_file)), dry_run=False, step_delay=0.0)
        assert ex.execute("wifi_reset", "wlP9s9", "bug") is False
        entries = _read_audit(audit_file)
        assert "timed out" in entries[-1]["stderr"]
