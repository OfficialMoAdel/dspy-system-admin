"""Tests for unified CLI daemon closed-loop verification, tiered escalation, and cooldown via MultiDomainOrchestrator."""
import argparse
import json
from unittest.mock import MagicMock, patch

import pytest

from sysadmin.cli import cmd_daemon
from sysadmin.monitor import Metrics
from sysadmin.signatures import DiagnosisResult
from sysadmin.verifier import VerificationResult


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
        with patch("sysadmin.agent.configure_lm") as mock_cfg:
            with pytest.raises(SystemExit) as exc:
                cmd_daemon(args)
            assert exc.value.code == 2
            mock_cfg.assert_not_called()

    def test_closed_loop_records_decision_intent_action_and_verification(self, tmp_path):
        args = _make_args(tmp_path, max_failures=2, max_cycles=2, cooldown=300.0)
        bad_samples = [Metrics("wlP9s9", "up", 6.0, 258.0, -45)] * 2
        diag = DiagnosisResult(issue_detected=True, issue_type="wifi_rx_degraded", severity="critical")
        fake_diagnoser = MagicMock(return_value=diag)

        with patch("sysadmin.agent.configure_lm"):
            with patch("sysadmin.agent.IncidentDiagnoser", return_value=fake_diagnoser):
                with patch(
                    "sysadmin.monitor.SimulatedNetworkMonitor._default_scenario",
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

        with patch("sysadmin.agent.configure_lm"):
            with patch("sysadmin.agent.IncidentDiagnoser", return_value=fake_diagnoser):
                with patch(
                    "sysadmin.monitor.SimulatedNetworkMonitor._default_scenario",
                    return_value=bad_samples,
                ):
                    with patch(
                        "sysadmin.verifier.SimulatedNetworkVerifier.verify",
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
