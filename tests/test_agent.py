"""Tests for unified IncidentDiagnoser, single-LLM SysAdminAgent + PolicyEngine, and LM configuration."""
from unittest.mock import patch

import pytest

from sysadmin.agent import IncidentDiagnoser, SysAdminAgent, configure_lm
from sysadmin.signatures import DiagnosisResult


class TestAgentNoneHandling:
    def test_agent_raises_on_none_diagnosis(self):
        agent = SysAdminAgent()
        with patch.object(agent.diagnoser, "forward", return_value=None):
            with pytest.raises(RuntimeError, match="LLM returned None diagnosis"):
                agent("wlP9s9", "up", 6.0, 258.0, -45)


class TestAgentWithMockedLLM:
    def test_no_issue_returns_none_action_via_policy_engine(self):
        agent = SysAdminAgent()
        no_issue = DiagnosisResult(issue_detected=False, issue_type="none", severity="none")
        with patch.object(agent.diagnoser, "forward", return_value=no_issue) as mock_diag:
            diag, dec, reason = agent("wlP9s9", "up", 500.0, 500.0, -45)
            assert diag.issue_detected is False
            assert dec.action == "none"
            assert "No issue" in reason
            assert mock_diag.call_count == 1

    def test_single_llm_call_routes_firmware_hang_to_driver_reload(self):
        agent = SysAdminAgent()
        issue = DiagnosisResult(
            issue_detected=True, issue_type="firmware_hang", severity="critical"
        )
        with patch.object(agent.diagnoser, "forward", return_value=issue) as mock_diag:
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
            assert dec.action == "driver_reload"
            assert "driver_reload" in reason
            assert mock_diag.call_count == 1
            assert mock_diag.call_args.kwargs["recent_logs"] == "mt7925e firmware crash"

    def test_compiled_path_loads_when_compatible_file_exists(self, tmp_path):
        compiled = tmp_path / "compiled_diagnoser.json"
        compiled.write_text('{"predict": {"demos": []}}', encoding="utf-8")
        with patch.object(IncidentDiagnoser, "load") as mock_load:
            diag = IncidentDiagnoser(compiled_path=str(compiled))
            mock_load.assert_called_once_with(str(compiled))
            assert diag.compiled_loaded is True

    def test_incompatible_legacy_compiled_artifact_logs_warning_without_crashing(self, tmp_path, caplog):
        compiled = tmp_path / "legacy_agent.json"
        compiled.write_text('{"diagnoser.predict": {}, "decider.predict": {}}', encoding="utf-8")
        with patch.object(IncidentDiagnoser, "load") as mock_load:
            diag = IncidentDiagnoser(compiled_path=str(compiled))
            mock_load.assert_not_called()
            assert diag.compiled_loaded is False
        assert "incompatible with IncidentDiagnoser" in caplog.text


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
