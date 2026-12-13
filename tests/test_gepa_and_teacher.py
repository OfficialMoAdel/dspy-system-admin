"""Tests for dspy.GEPA reflective feedback metrics and Teacher Traces JSONL export."""
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from sysadmin.optimize import (
    gepa_agent_feedback_metric,
    gepa_diagnoser_feedback_metric,
    run_optimization,
)
from sysadmin.signatures import ActionDecision, DiagnosisResult
from sysadmin.teacher_export import collect_teacher_traces, export_teacher_traces


class TestGEPAFeedbackMetrics:
    def _example(self):
        return SimpleNamespace(
            diagnosis=DiagnosisResult(
                issue_detected=True, issue_type="firmware_hang", severity="critical"
            ),
            expected_action="driver_reload",
        )

    def test_gepa_diagnoser_feedback_explains_mismatch(self):
        ex = self._example()
        wrong = DiagnosisResult(
            issue_detected=True, issue_type="wifi_rx_degraded", severity="warning"
        )
        res = gepa_diagnoser_feedback_metric(ex, wrong)
        assert res.score == 0.5
        assert "firmware_hang" in res.feedback
        assert "critical" in res.feedback

    def test_gepa_agent_feedback_predictor_specific_routing(self):
        ex = self._example()
        pred = (
            DiagnosisResult(issue_detected=True, issue_type="firmware_hang", severity="critical"),
            ActionDecision(action="wifi_reset", confidence=0.8),
            "Tried L1 first",
        )
        diag_fb = gepa_agent_feedback_metric(ex, pred, pred_name="diagnoser.predict")
        dec_fb = gepa_agent_feedback_metric(ex, pred, pred_name="decider.predict")
        assert diag_fb.score == 0.65
        assert "matched" in diag_fb.feedback.lower()
        assert "driver_reload" in dec_fb.feedback

    def test_gepa_optimizer_passes_single_budget_knob_and_valset(self, tmp_path):
        out_file = tmp_path / "compiled_gepa.json"
        fake_compiled = MagicMock()
        fake_gepa = MagicMock()
        fake_gepa.compile.return_value = fake_compiled

        with patch("sysadmin.optimize.configure_lm", return_value=MagicMock()):
            with patch("sysadmin.optimize.dspy.GEPA", return_value=fake_gepa) as mock_gepa_cls:
                with patch("sysadmin.optimize.evaluate_module", side_effect=[0.80, 0.95]):
                    res = run_optimization(
                        model="gemini/gemini-3.5-flash-lite",
                        target="agent",
                        optimizer_name="gepa",
                        gepa_max_metric_calls=20,
                        output_path=str(out_file),
                    )
        assert res["saved"] is True
        kwargs = mock_gepa_cls.call_args.kwargs
        assert kwargs["max_metric_calls"] == 20
        assert "auto" not in kwargs
        assert "valset" in fake_gepa.compile.call_args.kwargs

    def test_gepa_missing_package_raises_actionable_error(self):
        with patch("sysadmin.optimize.configure_lm", return_value=MagicMock()):
            with patch("sysadmin.optimize.dspy.GEPA", side_effect=ImportError("no gepa")):
                with pytest.raises(ImportError, match="pip install gepa"):
                    run_optimization(
                        model="gemini/gemini-3.5-flash-lite",
                        optimizer_name="gepa",
                        skip_eval=True,
                    )


class TestTeacherTracesExport:
    def _make_example(self, issue_detected=True, itype="wifi_rx_degraded", sev="critical", action="wifi_reset"):
        class FakeEx:
            def __init__(self):
                self.diagnosis = DiagnosisResult(
                    issue_detected=issue_detected, issue_type=itype, severity=sev
                )
                self.expected_action = action

            def inputs(self):
                return {
                    "interface": "wlP9s9",
                    "state": "up" if itype != "interface_down" else "down",
                    "rx_mbps": 6.0 if issue_detected else 550.0,
                    "tx_mbps": 258.0 if issue_detected else 560.0,
                    "signal": -45,
                    "recent_logs": "mt7925e log",
                    "previous_attempts": "None",
                }

        return FakeEx()

    def test_collect_keeps_only_exact_traces_and_formats_chatml(self):
        ex_fault = self._make_example(True, "wifi_rx_degraded", "critical", "wifi_reset")
        ex_healthy = self._make_example(False, "none", "none", "none")
        ex_bad = self._make_example(True, "firmware_hang", "critical", "driver_reload")

        fake_agent = MagicMock(
            side_effect=[
                (
                    DiagnosisResult(issue_detected=True, issue_type="wifi_rx_degraded", severity="critical"),
                    ActionDecision(action="wifi_reset", confidence=0.95),
                    "Tier 1 reset fixes MT7925 RX stall.",
                ),
                (
                    DiagnosisResult(issue_detected=False, issue_type="none", severity="none"),
                    ActionDecision(action="none", confidence=1.0),
                    "No issue",
                ),
                # Imperfect trace -> must be rejected
                (
                    DiagnosisResult(issue_detected=True, issue_type="firmware_hang", severity="critical"),
                    ActionDecision(action="wifi_reset", confidence=0.8),
                    "Wrong tier",
                ),
            ]
        )

        records, stats = collect_teacher_traces(
            agent=fake_agent,
            dataset=[ex_fault, ex_healthy, ex_bad],
            teacher_model="gemini/gemma-4-31b-it",
            request_delay=0.0,
            max_retries=0,
            include_metadata=True,
        )

        assert stats["passed_examples"] == 2
        assert stats["rejected_examples"] == 1
        # Fault produces 2 chat records (diagnoser + decider); healthy produces 1 (diagnoser)
        assert len(records) == 3
        assert records[0]["metadata"]["task"] == "diagnose_network"
        assert records[1]["metadata"]["task"] == "decide_action"
        assert records[2]["metadata"]["task"] == "diagnose_network"
        assert [m["role"] for m in records[0]["messages"]] == ["system", "user", "assistant"]

    def test_export_teacher_traces_writes_valid_jsonl(self, tmp_path):
        out_path = tmp_path / "traces.jsonl"
        ex_healthy = self._make_example(False, "none", "none", "none")
        fake_agent = MagicMock(
            return_value=(
                DiagnosisResult(issue_detected=False, issue_type="none", severity="none"),
                ActionDecision(action="none", confidence=1.0),
                "No issue",
            )
        )

        with patch("sysadmin.teacher_export.configure_lm"):
            with patch("sysadmin.teacher_export.build_splits", return_value=([ex_healthy], [])):
                with patch("sysadmin.teacher_export.SysAdminAgent", return_value=fake_agent):
                    res = export_teacher_traces(
                        model="gemini/gemma-4-31b-it",
                        output_path=str(out_path),
                        request_delay=0.0,
                        include_metadata=False,
                    )

        assert res["exported_records"] == 1
        lines = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
        assert len(lines) == 1
        assert list(lines[0].keys()) == ["messages"]
