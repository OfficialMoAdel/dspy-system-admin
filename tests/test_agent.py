"""Tests for DSPy agent, log-aware diagnosis, tiered routing, and LM configuration."""
from unittest.mock import patch

import pytest

from sysadmin.agent import SysAdminAgent, configure_lm
from sysadmin.signatures import ActionDecision, DiagnosisResult


class TestAgentNoneHandling:
    def test_agent_raises_on_none_diagnosis(self):
        agent = SysAdminAgent()
        with patch.object(agent.diagnoser, "forward", return_value=None):
            with pytest.raises(RuntimeError, match="LLM returned None diagnosis"):
                agent("wlP9s9", "up", 6.0, 258.0, -45)

    def test_agent_raises_on_none_decision(self):
        agent = SysAdminAgent()
        issue = DiagnosisResult(
            issue_detected=True, issue_type="wifi_rx_degraded", severity="critical"
        )
        with patch.object(agent.diagnoser, "forward", return_value=issue):
            with patch.object(agent.decider, "forward", return_value=(None, "")):
                with pytest.raises(RuntimeError, match="LLM returned None decision"):
                    agent("wlP9s9", "up", 6.0, 258.0, -45)


class TestAgentWithMockedLLM:
    def test_no_issue_returns_none_action_without_calling_decider(self):
        agent = SysAdminAgent()
        no_issue = DiagnosisResult(issue_detected=False, issue_type="none", severity="none")
        with patch.object(agent.diagnoser, "forward", return_value=no_issue):
            with patch.object(agent.decider, "forward") as mock_decider:
                diag, dec, reason = agent("wlP9s9", "up", 500.0, 500.0, -45)
                assert diag.issue_detected is False
                assert dec.action == "none"
                assert reason == "No issue"
                mock_decider.assert_not_called()

    def test_passes_logs_and_previous_attempts_through_pipeline(self):
        agent = SysAdminAgent()
        issue = DiagnosisResult(
            issue_detected=True, issue_type="firmware_hang", severity="critical"
        )
        expected_dec = ActionDecision(action="driver_reload", confidence=0.95)
        with patch.object(agent.diagnoser, "forward", return_value=issue) as mock_diag:
            with patch.object(
                agent.decider,
                "forward",
                return_value=(expected_dec, "MCU hung in dmesg"),
            ) as mock_dec:
                diag, dec, reason = agent(
                    "wlP9s9",
                    "down",
                    0.0,
                    0.0,
                    -100,
                    recent_logs="mt7925e firmware crash",
                    previous_attempts="#1: wifi_reset (recovered=False)",
                )
                assert diag == issue
                assert dec == expected_dec
                assert "MCU" in reason
                assert mock_diag.call_args.kwargs["recent_logs"] == "mt7925e firmware crash"
                mock_dec.assert_called_once_with(
                    issue, previous_attempts="#1: wifi_reset (recovered=False)"
                )

    def test_compiled_path_loads_when_file_exists(self, tmp_path):
        compiled = tmp_path / "compiled_agent.json"
        compiled.write_text("{}", encoding="utf-8")
        with patch.object(SysAdminAgent, "load") as mock_load:
            SysAdminAgent(compiled_path=str(compiled))
            mock_load.assert_called_once_with(str(compiled))


class TestConfigureLM:
    def test_openrouter_missing_key_raises(self, monkeypatch):
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        monkeypatch.delenv("LLM_API_KEY", raising=False)
        with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
            configure_lm(model="openrouter/liquid/lfm-3-1.7b:free")

    def test_gemini_missing_key_raises(self, monkeypatch):
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.delenv("LLM_API_KEY", raising=False)
        with pytest.raises(ValueError, match="GEMINI_API_KEY"):
            configure_lm(model="gemini/gemini-2.5-flash")

    @patch("sysadmin.agent.dspy.configure")
    @patch("sysadmin.agent.dspy.LM")
    def test_gemini_passes_api_key(self, mock_lm, mock_configure, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
        configure_lm(model="gemini/gemini-2.5-flash")
        assert mock_lm.call_args[0][0] == "gemini/gemini-2.5-flash"
        assert mock_lm.call_args[1]["api_key"] == "test-gemini-key"
        mock_configure.assert_called_once()


class TestActionDeciderFormatting:
    def test_allowed_actions_payload_includes_tiers_and_descriptions(self):
        import json

        from sysadmin.agent import ActionDecider

        payload = json.loads(ActionDecider._format_allowed_actions())
        by_name = {item["action"]: item for item in payload}
        assert by_name["wifi_reset"]["tier"] == 1
        assert by_name["nmcli_reconnect"]["tier"] == 2
        assert by_name["driver_reload"]["tier"] == 3
        assert by_name["escalate"]["tier"] == 4
        assert by_name["none"]["tier"] == 0
        assert "Level 1" in by_name["wifi_reset"]["desc"]
