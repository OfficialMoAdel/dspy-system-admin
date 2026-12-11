"""Tests for fault-first stratified dataset, strict metrics, and regression guard."""
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sysadmin.dataset import build_splits, generate_examples
from sysadmin.optimize import agent_metric, diagnoser_metric, run_optimization
from sysadmin.signatures import ActionDecision, DiagnosisResult


class TestDatasetGeneration:
    def test_generate_examples_starts_with_faults_and_covers_all_6_scenarios(self):
        recs = generate_examples(n=1, seed=42)
        assert len(recs) == 6
        # First 4 are faults so BootstrapFewShot learns remediation traces early
        assert all(r["diagnosis"].issue_detected is True for r in recs[:4])
        assert all(r["diagnosis"].issue_detected is False for r in recs[4:])
        actions = [r["expected_action"] for r in recs]
        assert set(actions) == {"wifi_reset", "nmcli_reconnect", "driver_reload", "wifi_up", "none"}

    def test_splits_include_recent_logs_and_previous_attempts(self):
        train, val = build_splits(target="agent", train_n=1, val_n=1)
        assert len(train) == 6 and len(val) == 6
        assert "recent_logs" in train[0].inputs()
        assert "previous_attempts" in train[0].inputs()


class TestMetricsAndRegressionGuard:
    def test_strict_trace_metrics(self):
        ex = SimpleNamespace(
            diagnosis=DiagnosisResult(issue_detected=True, issue_type="firmware_hang", severity="critical"),
            expected_action="driver_reload",
        )
        good = (
            DiagnosisResult(issue_detected=True, issue_type="firmware_hang", severity="critical"),
            ActionDecision(action="driver_reload", confidence=0.95),
            "fw crash",
        )
        wrong_tier = (
            DiagnosisResult(issue_detected=True, issue_type="firmware_hang", severity="critical"),
            ActionDecision(action="wifi_reset", confidence=0.9),
            "wrong tier",
        )
        assert diagnoser_metric(ex, good[0], trace=["t"]) is True
        assert agent_metric(ex, good, trace=["t"]) is True
        assert agent_metric(ex, wrong_tier, trace=["t"]) is False
        assert agent_metric(ex, wrong_tier, trace=None) == 0.65

    def test_regression_guard_skips_saving_worse_compiled_model(self, tmp_path):
        out_file = tmp_path / "compiled_agent.json"
        fake_opt = MagicMock()
        fake_opt.compile.return_value = MagicMock()

        with patch("sysadmin.optimize.configure_lm"):
            with patch("sysadmin.optimize.dspy.BootstrapFewShot", return_value=fake_opt):
                with patch("sysadmin.optimize.evaluate_module", side_effect=[0.85, 0.70]):
                    res = run_optimization(
                        model="openrouter/liquid/lfm-3-1.7b:free",
                        target="agent",
                        output_path=str(out_file),
                        force_save=False,
                    )
        assert res["saved"] is False
        assert not out_file.exists()

    def test_force_save_overrides_regression_guard(self, tmp_path):
        out_file = tmp_path / "compiled_agent.json"
        fake_compiled = MagicMock()
        fake_opt = MagicMock()
        fake_opt.compile.return_value = fake_compiled

        with patch("sysadmin.optimize.configure_lm"):
            with patch("sysadmin.optimize.dspy.BootstrapFewShot", return_value=fake_opt):
                with patch("sysadmin.optimize.evaluate_module", side_effect=[0.85, 0.70]):
                    res = run_optimization(
                        model="openrouter/liquid/lfm-3-1.7b:free",
                        target="agent",
                        output_path=str(out_file),
                        force_save=True,
                    )
        assert res["saved"] is True
        fake_compiled.save.assert_called_once_with(str(out_file))
