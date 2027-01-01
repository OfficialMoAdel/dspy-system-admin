"""Tests for audit dataset extraction, DSPy optimization (Bootstrap/SIMBA/GEPA), teacher traces, and eval hygiene."""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from sysadmin import cli
from sysadmin.plugins.watchdog import ping as watchdog_ping
from sysadmin.plugins.watchdog import reset_wifi as watchdog_reset_wifi
from sysadmin.services import optimize as opt_mod
from sysadmin.services.audit_dataset import (
    audit_to_dspy_examples,
    export_audit_dataset,
    extract_verified_incidents,
)
from sysadmin.services.dataset import (
    build_splits,
    build_three_way_splits,
    generate_examples,
    generate_multidomain_eval_cases,
    split_multidomain_eval_cases,
)
from sysadmin.services.optimize import (
    agent_metric,
    diagnoser_metric,
    evaluate_module,
    gepa_agent_feedback_metric,
    gepa_diagnoser_feedback_metric,
    run_optimization,
)
from sysadmin.services.signatures import ActionDecision, DiagnosisResult
from sysadmin.services.teacher_export import collect_teacher_traces, export_teacher_traces
from sysadmin.storage.audit import AuditLogger


class TestAuditDatasetPipeline:
    def test_extracts_verified_recovered_and_healthy_incidents(self, tmp_path):
        audit_path = tmp_path / "audit.jsonl"
        audit = AuditLogger(str(audit_path))

        # 1. Recovered MT7925 incident
        audit.log_decision(
            diag={"issue_detected": True, "issue_type": "wifi_rx_degraded", "severity": "critical"},
            decision={"action": "wifi_reset", "confidence": 0.9},
            reason="RX stuck",
            metrics={"interface": "wlP9s9", "state": "up", "rx_mbps": 6.0, "tx_mbps": 258.0, "signal": -45},
            recent_logs="mt7925e RX stuck",
            previous_attempts="None",
        )
        audit.log_verification("wifi_reset", True, "up", 580.0, 576.0, -44, True, attempt=1)

        # 2. Failed attempt (filtered out when only_recovered=True)
        audit.log_decision(
            diag={"issue_detected": True, "issue_type": "firmware_hang", "severity": "critical"},
            decision={"action": "wifi_reset", "confidence": 0.8},
            reason="Wrong tier",
            metrics={"interface": "wlP9s9", "state": "down", "rx_mbps": 0.0, "tx_mbps": 0.0, "signal": -100},
            recent_logs="firmware crash",
        )
        audit.log_verification("wifi_reset", False, "down", 0.0, 0.0, -100, False, attempt=1)

        # 3. Healthy decision (no action needed)
        audit.log_decision(
            diag={"issue_detected": False, "issue_type": "none", "severity": "none"},
            decision={"action": "none", "confidence": 1.0},
            reason="Healthy",
            metrics={"interface": "wlP9s9", "state": "up", "rx_mbps": 500.0, "tx_mbps": 500.0, "signal": -46},
        )

        recovered_only = extract_verified_incidents(audit_path, only_recovered=True)
        assert len(recovered_only) == 2
        assert recovered_only[0]["expected_action"] == "wifi_reset"
        assert recovered_only[1]["expected_action"] == "none"

        all_incidents = extract_verified_incidents(audit_path, only_recovered=False)
        assert len(all_incidents) == 3

        dspy_examples = audit_to_dspy_examples(audit_path, target="agent", only_recovered=True)
        assert len(dspy_examples) == 2
        assert "recent_logs" in dspy_examples[0].inputs()
        assert "previous_attempts" in dspy_examples[0].inputs()

        out_jsonl = tmp_path / "exported.jsonl"
        count = export_audit_dataset(audit_path, out_jsonl)
        assert count == 2
        lines = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines()]
        assert len(lines) == 2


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

        with patch("sysadmin.services.optimize.configure_lm"):
            with patch("sysadmin.services.optimize.dspy.BootstrapFewShot", return_value=fake_opt):
                with patch("sysadmin.services.optimize.evaluate_module", side_effect=[0.85, 0.70]):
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

        with patch("sysadmin.services.optimize.configure_lm"):
            with patch("sysadmin.services.optimize.dspy.BootstrapFewShot", return_value=fake_opt):
                with patch("sysadmin.services.optimize.evaluate_module", side_effect=[0.85, 0.70]):
                    res = run_optimization(
                        model="openrouter/liquid/lfm-3-1.7b:free",
                        target="agent",
                        output_path=str(out_file),
                        force_save=True,
                    )
        assert res["saved"] is True
        fake_compiled.save.assert_called_once_with(str(out_file))


class TestEvaluateModuleRetries:
    def test_retries_transient_error_and_succeeds(self):

        class FakeEx:
            diagnosis = DiagnosisResult(issue_detected=False, issue_type="none", severity="none")
            expected_action = "none"

            def inputs(self):
                return {"x": 1}

        calls = {"n": 0}

        def flaky_module(x):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("503 high demand")
            return (
                DiagnosisResult(issue_detected=False, issue_type="none", severity="none"),
                ActionDecision(action="none", confidence=1.0),
                "No issue",
            )

        score = evaluate_module(
            flaky_module,
            [FakeEx()],
            agent_metric,
            max_retries=2,
            retry_backoff=0.0,
        )
        assert score == 1.0
        assert calls["n"] == 2

    def test_scores_zero_after_exhausting_retries(self):

        class FakeEx:
            diagnosis = DiagnosisResult(issue_detected=False, issue_type="none", severity="none")
            expected_action = "none"

            def inputs(self):
                return {"x": 1}

        calls = {"n": 0}

        def always_fails(x):
            calls["n"] += 1
            raise RuntimeError("503 high demand")

        score = evaluate_module(
            always_fails,
            [FakeEx()],
            agent_metric,
            max_retries=2,
            retry_backoff=0.0,
        )
        assert score == 0.0
        assert calls["n"] == 3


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

        with patch("sysadmin.services.optimize.configure_lm", return_value=MagicMock()):
            with patch("sysadmin.services.optimize.dspy.GEPA", return_value=fake_gepa) as mock_gepa_cls:
                with patch("sysadmin.services.optimize.evaluate_module", side_effect=[0.80, 0.95]):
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
        with patch("sysadmin.services.optimize.configure_lm", return_value=MagicMock()):
            with patch("sysadmin.services.optimize.dspy.GEPA", side_effect=ImportError("no gepa")):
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

        with patch("sysadmin.services.teacher_export.configure_lm"):
            with patch("sysadmin.services.teacher_export.build_splits", return_value=([ex_healthy], [])):
                with patch("sysadmin.services.teacher_export.SysAdminAgent", return_value=fake_agent):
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


class TestEvalHygieneAndWatchdog:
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
            patch("sysadmin.services.optimize.configure_lm", return_value=MagicMock()),
            patch("sysadmin.services.optimize.dspy.GEPA", return_value=fake_gepa),
            patch("sysadmin.services.optimize.evaluate_module", side_effect=spy_eval),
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
            "sysadmin.shared.net.subprocess.run",
            side_effect=subprocess.TimeoutExpired(cmd=["ping"], timeout=5),
        ):
            assert watchdog_ping("192.168.8.1", iface="wlP9s9", timeout=2) is False

        with patch(
            "sysadmin.plugins.watchdog.subprocess.run",
            side_effect=subprocess.TimeoutExpired(cmd=["sudo"], timeout=15),
        ):
            assert watchdog_reset_wifi("wlP9s9") is False

        from pathlib import Path

        repo_root = Path(__file__).resolve().parent.parent
        assert not (repo_root / "deploy" / "wifi-watchdog.service").exists()
        assert not (repo_root / "deploy" / "wifi-watchdog-fast.service").exists()


class TestOptimizationMarkdownReport:
    def test_report_md_includes_metadata_splits_per_domain_and_saved_verdict(self, tmp_path):
        out_file = tmp_path / "compiled_incident.json"
        report_file = tmp_path / "reports" / "opt_report.md"
        fixed_now = datetime(2026, 12, 23, 0, 30, 0, tzinfo=timezone.utc)

        # Baseline module: always predicts healthy/none (partial/zero accuracy on faults)
        baseline_mod = MagicMock(
            side_effect=lambda **_kw: DiagnosisResult(
                issue_detected=False, issue_type="none", severity="none"
            )
        )
        # Optimized module: always returns exact match by looking up testset expected diagnosis
        _, _, testset = build_three_way_splits(target="incident")
        expected_by_logs = {ex.recent_logs: ex.diagnosis for ex in testset}

        optimized_mod = MagicMock(
            side_effect=lambda **kw: expected_by_logs[kw["recent_logs"]]
        )
        fake_opt = MagicMock()
        fake_opt.compile.return_value = optimized_mod

        with (
            patch("sysadmin.services.optimize.configure_lm", return_value=SimpleNamespace(model="ollama_chat/qwen3:1.7b")),
            patch("sysadmin.services.optimize.IncidentDiagnoser", return_value=baseline_mod),
            patch("sysadmin.services.optimize.dspy.BootstrapFewShot", return_value=fake_opt),
        ):
            res = run_optimization(
                model="ollama_chat/qwen3:1.7b",
                target="incident",
                optimizer_name="bootstrap",
                output_path=str(out_file),
                report_md_path=str(report_file),
                now=fixed_now,
            )

        assert res["saved"] is True
        assert res["verdict"] == "SAVED"
        assert res["report_md_path"] == str(report_file)
        assert set(res["per_domain"].keys()) == {"disk", "systemd", "wifi"}
        assert all(info["optimized_score"] == 1.0 for info in res["per_domain"].values())

        md = report_file.read_text(encoding="utf-8")
        assert "# DSPy Optimization Evaluation Report" in md
        assert "`2026-12-23T00:30:00+00:00`" in md
        assert "`incident`" in md
        assert "`bootstrap`" in md
        assert "`ollama_chat/qwen3:1.7b`" in md
        assert f"`{res['train_size']} / {res['val_size']} / {res['test_size']}` (audit added: `0`)" in md
        assert "**SAVED**" in md
        assert "| `disk` |" in md
        assert "| `systemd` |" in md
        assert "| `wifi` |" in md
        assert "100.00%" in md

    def test_report_md_records_gepa_reflection_model_and_skipped_regression_verdict(self, tmp_path):
        out_file = tmp_path / "compiled_gepa.json"
        report_file = tmp_path / "gepa_regressed.md"
        fake_gepa = MagicMock()
        fake_gepa.compile.return_value = MagicMock()

        with (
            patch("sysadmin.services.optimize.configure_lm", return_value=MagicMock()),
            patch("sysadmin.services.optimize.build_lm", return_value=(MagicMock(), "gemini/gemini-2.5-pro")),
            patch("sysadmin.services.optimize.dspy.GEPA", return_value=fake_gepa),
            patch("sysadmin.services.optimize.evaluate_module", side_effect=[0.90, 0.75]),
        ):
            res = run_optimization(
                model="gemini/gemini-2.5-flash",
                reflection_model="gemini/gemini-2.5-pro",
                target="incident",
                optimizer_name="gepa",
                gepa_max_metric_calls=15,
                output_path=str(out_file),
                report_md_path=str(report_file),
            )

        assert res["saved"] is False
        assert res["verdict"] == "SKIPPED (below baseline)"
        assert not out_file.exists()

        md = report_file.read_text(encoding="utf-8")
        assert "| **Reflection Model** | `gemini/gemini-2.5-pro` |" in md
        assert "**SKIPPED (below baseline)**" in md
        assert "90.00%" in md
        assert "75.00%" in md
        assert "-15.00%" in md

    def test_cli_optimize_report_md_flag_and_unchanged_default_stdout(self, tmp_path, capsys):
        out_file = tmp_path / "compiled.json"
        report_file = tmp_path / "eval_report.md"
        fake_opt = MagicMock()
        fake_opt.compile.return_value = MagicMock()

        # 1. Without --report-md: default stdout has no Markdown report line
        with (
            patch("sysadmin.services.optimize.configure_lm", return_value=MagicMock()),
            patch("sysadmin.services.optimize.dspy.BootstrapFewShot", return_value=fake_opt),
            patch("sysadmin.services.optimize.evaluate_module", side_effect=[0.80, 0.90]),
            patch.object(
                sys,
                "argv",
                [
                    "sysadmin",
                    "optimize",
                    "--model",
                    "ollama_chat/qwen3:1.7b",
                    "--target",
                    "incident",
                    "--output",
                    str(out_file),
                ],
            ),
        ):
            cli.main()
        default_out = capsys.readouterr().out
        assert "Optimization complete:" in default_out
        assert "Markdown report:" not in default_out

        # 2. With --report-md: writes Markdown file and reports path
        with (
            patch("sysadmin.services.optimize.configure_lm", return_value=MagicMock()),
            patch("sysadmin.services.optimize.dspy.BootstrapFewShot", return_value=fake_opt),
            patch("sysadmin.services.optimize.evaluate_module", side_effect=[0.80, 0.90]),
            patch.object(
                sys,
                "argv",
                [
                    "sysadmin",
                    "optimize",
                    "--model",
                    "ollama_chat/qwen3:1.7b",
                    "--target",
                    "incident",
                    "--output",
                    str(out_file),
                    "--report-md",
                    str(report_file),
                ],
            ),
        ):
            cli.main()
        with_md_out = capsys.readouterr().out
        assert f"Markdown report:     {report_file}" in with_md_out
        assert report_file.is_file()
        assert "# DSPy Optimization Evaluation Report" in report_file.read_text(encoding="utf-8")


class TestPhase2DatasetAndOptimizeValidation:
    def test_build_splits_rejects_unknown_target_and_optimize_fails_fast_before_lm(self):
        with pytest.raises(ValueError, match="Unsupported target"):
            build_splits(target="agnet")
        with pytest.raises(ValueError, match="Unsupported target"):
            build_three_way_splits(target="agnet")

        with (
            patch("sysadmin.services.optimize.configure_lm") as mock_lm,
            pytest.raises(ValueError, match="Unsupported target"),
        ):
            run_optimization(target="agnet", skip_eval=True)
        mock_lm.assert_not_called()

    def test_run_optimization_treats_naive_now_as_utc(self, tmp_path):
        out_file = tmp_path / "compiled.json"
        fake_opt = MagicMock()
        fake_opt.compile.return_value = MagicMock()

        with (
            patch("sysadmin.services.optimize.configure_lm", return_value=SimpleNamespace(model="ollama_chat/qwen3:1.7b")),
            patch("sysadmin.services.optimize.dspy.BootstrapFewShot", return_value=fake_opt),
        ):
            res = run_optimization(
                model="ollama_chat/qwen3:1.7b",
                target="incident",
                optimizer_name="bootstrap",
                output_path=str(out_file),
                skip_eval=True,
                now=datetime(2026, 6, 1, 10, 0, 0),
            )
        assert res["evaluated_at"] == "2026-06-01T10:00:00+00:00"

    def test_split_multidomain_eval_cases_scales_proportionally_for_new_domains(self):
        from sysadmin.services.dataset import split_multidomain_eval_cases

        fake_cases = [{"case_id": f"net-{i}", "domain": "network"} for i in range(8)]
        with patch("sysadmin.services.dataset.generate_multidomain_eval_cases", return_value=fake_cases):
            train, val, test = split_multidomain_eval_cases(seed=42)
        assert len(train) == 4 and len(val) == 2 and len(test) == 2
        assert len({c["case_id"] for c in train + val + test}) == 8

    def test_three_way_splits_vary_wifi_log_templates_and_warn_on_ignored_incident_sizes(self, caplog):
        import logging

        train, val, test = build_three_way_splits(target="agent", train_n=1, val_n=1, test_n=1)
        # All 6 scenarios use distinct per-split log phrasing families across train / val / test
        for idx in range(6):
            logs = {train[idx].recent_logs, val[idx].recent_logs, test[idx].recent_logs}
            assert len(logs) == 3

        # Scenario 4 (interface_down, idx=3) must never reuse healthy connectivity/lease phrasing
        for split_ex in (train[3], val[3], test[3]):
            assert "connectivity state is FULL" not in split_ex.recent_logs
            assert "lease valid" not in split_ex.recent_logs

        for bad_variant in (3, -1, True):
            with pytest.raises(ValueError, match="variant must be an integer"):
                generate_examples(n=1, seed=42, variant=bad_variant)

        with caplog.at_level(logging.WARNING, logger="sysadmin.services.dataset"):
            t_inc, v_inc, te_inc = build_three_way_splits(target="incident", train_n=5, val_n=2, test_n=2)
        assert (len(t_inc), len(v_inc), len(te_inc)) == (30, 15, 15)
        assert any("ignoring train_n=5" in m for m in caplog.messages)

    def test_wifi_log_family_length_validation_and_generalized_variant_error(self, monkeypatch):
        from sysadmin.services import dataset as dataset_mod

        assert dataset_mod._validate_wifi_log_families(dataset_mod._WIFI_LOG_FAMILIES) == 3

        with pytest.raises(ValueError, match="non-empty and equal-length"):
            dataset_mod._validate_wifi_log_families(
                {"a": ("x", "y"), "b": ("x",)},
            )

        with pytest.raises(ValueError, match="non-empty and equal-length"):
            dataset_mod._validate_wifi_log_families(
                {"a": (), "b": ()},
            )

        for bad_families in (
            {"a": ("",), "b": ("ok",)},
            {"a": ("   ",), "b": ("ok",)},
            {"a": (123,), "b": ("ok",)},  # type: ignore[dict-item]
        ):
            with pytest.raises(ValueError, match="empty or non-string template"):
                dataset_mod._validate_wifi_log_families(bad_families)  # type: ignore[arg-type]

        monkeypatch.setattr(dataset_mod, "_NUM_WIFI_LOG_VARIANTS", 4)
        with pytest.raises(ValueError, match=r"^variant must be an integer in 0\.\.3; got 4$"):
            generate_examples(n=1, seed=42, variant=4)


class TestP15CompiledArtifactIncidentDefaults:
    def test_run_optimization_default_target_round_trips_into_incident_diagnoser(self, tmp_path, caplog):
        import logging

        from sysadmin.services.agent import IncidentDiagnoser

        out_file = tmp_path / "compiled_incident_diagnoser.json"
        real_mod = IncidentDiagnoser()
        fake_opt = MagicMock()
        fake_opt.compile.return_value = real_mod

        with (
            patch("sysadmin.services.optimize.configure_lm", return_value=SimpleNamespace(model="ollama_chat/qwen3:1.7b")),
            patch("sysadmin.services.optimize.dspy.BootstrapFewShot", return_value=fake_opt),
        ):
            res = run_optimization(
                model="ollama_chat/qwen3:1.7b",
                output_path=str(out_file),
                skip_eval=True,
            )

        assert res["target"] == "incident"
        assert res["saved"] is True
        assert out_file.is_file()

        loaded = IncidentDiagnoser(compiled_path=str(out_file))
        assert loaded.compiled_loaded is True

        # Default splits also target "incident" (30/15/15 from expanded 60-case bank)
        tr2, va2 = build_splits()
        tr3, va3, te3 = build_three_way_splits()
        assert (len(tr2), len(va2)) == (30, 15)
        assert (len(tr3), len(va3), len(te3)) == (30, 15, 15)

        # Incompatible legacy artifact warning points to `--target incident`
        legacy_file = tmp_path / "legacy_agent.json"
        legacy_file.write_text('{"diagnoser.predict": {}}', encoding="utf-8")
        with caplog.at_level(logging.WARNING, logger="sysadmin.services.agent"):
            legacy_diag = IncidentDiagnoser(compiled_path=str(legacy_file))
        assert legacy_diag.compiled_loaded is False
        assert any("--target incident" in m for m in caplog.messages)


class TestP25ExpandedFixturesAndRealAuditStratification:
    def test_expanded_eval_fixtures_bank_has_60_balanced_disjoint_cases(self):
        cases = generate_multidomain_eval_cases()
        assert len(cases) == 60
        assert len({c["case_id"] for c in cases}) == 60
        by_dom: dict[str, int] = {}
        for c in cases:
            by_dom[c["domain"]] = by_dom.get(c["domain"], 0) + 1
        assert by_dom == {"wifi": 20, "systemd": 20, "disk": 20}

        train, val, test = split_multidomain_eval_cases(seed=42)
        assert (len(train), len(val), len(test)) == (30, 15, 15)
        test_by_dom: dict[str, int] = {}
        for c in test:
            test_by_dom[c["domain"]] = test_by_dom.get(c["domain"], 0) + 1
        assert test_by_dom == {"wifi": 5, "systemd": 5, "disk": 5}

    def test_stratify_three_way_examples_and_optimize_spreads_audit_data_across_splits(self, tmp_path):
        from sysadmin.services.dataset import stratify_three_way_examples

        # Edge bucket sizes: 1 (wifi), 2 (disk), 4 (systemd)
        fake_examples = (
            [SimpleNamespace(domain="wifi", idx=0)]
            + [SimpleNamespace(domain="disk", idx=i) for i in range(2)]
            + [SimpleNamespace(domain="systemd", idx=i) for i in range(4)]
        )
        r_tr, r_va, r_te = stratify_three_way_examples(fake_examples, seed=42)
        assert len(r_tr) == 4  # 1 wifi + 1 disk + 2 systemd
        assert len(r_va) == 1  # 1 systemd
        assert len(r_te) == 2  # 1 disk + 1 systemd
        all_ids = {(e.domain, e.idx) for e in r_tr + r_va + r_te}
        assert len(all_ids) == 7

        # End-to-end run_optimization stratifies real audit.jsonl incidents into train, val, AND test
        audit_path = tmp_path / "real_audit.jsonl"
        audit = AuditLogger(str(audit_path), mode="enforce", simulated=False)
        for i in range(4):
            inc_id = f"inc-real-{i}"
            audit.log_decision(
                diag={"issue_detected": True, "issue_type": "service_crash", "severity": "critical"},
                decision={"action": "service_restart", "confidence": 0.9},
                reason="crashed",
                metrics={"unit": "nginx.service", "active_state": "failed"},
                recent_logs="segfault",
                domain="systemd",
                target="nginx.service",
                incident_id=inc_id,
            )
            audit.log_plugin_verification(
                domain="systemd",
                target="nginx.service",
                action="service_restart",
                recovered=True,
                details={},
                incident_id=inc_id,
            )

        fake_opt = MagicMock()
        fake_opt.compile.return_value = MagicMock()
        with (
            patch("sysadmin.services.optimize.configure_lm", return_value=SimpleNamespace(model="ollama_chat/qwen3:1.7b")),
            patch("sysadmin.services.optimize.dspy.BootstrapFewShot", return_value=fake_opt),
        ):
            res = run_optimization(
                model="ollama_chat/qwen3:1.7b",
                target="incident",
                audit_path=str(audit_path),
                output_path=str(tmp_path / "out.json"),
                skip_eval=True,
            )

        assert res["audit_examples_added"] == 4
        # 4 systemd real examples split 2 train / 1 val / 1 test on top of 30 / 15 / 15 fixtures
        assert (res["train_size"], res["val_size"], res["test_size"]) == (32, 16, 16)

    def test_optimize_stratified_caps_large_audit_corpus_and_allows_unlimited_override(self, tmp_path):
        audit_path = tmp_path / "large_audit.jsonl"
        audit = AuditLogger(str(audit_path), mode="enforce", simulated=False)
        domains_specs = [
            ("systemd", "nginx.service", {"unit": "nginx.service", "active_state": "failed"}, "service_crash", "service_restart"),
            ("disk", "/", {"mount": "/", "space_pct": 92.0, "inode_pct": 20.0}, "disk_journal_bloat", "journal_vacuum"),
            ("wifi", "wlP9s9", {"interface": "wlP9s9", "state": "down", "rx_mbps": 0.0, "tx_mbps": 0.0, "signal": -80}, "interface_down", "wifi_up"),
        ]
        # 12 examples per domain = 36 total verified incidents
        for dom, tgt, metrics, itype, act in domains_specs:
            for i in range(12):
                inc_id = f"inc-{dom}-{i}"
                audit.log_decision(
                    diag={"issue_detected": True, "issue_type": itype, "severity": "critical"},
                    decision={"action": act, "confidence": 0.9},
                    reason="test",
                    metrics=metrics,
                    recent_logs="logs",
                    domain=dom,
                    target=tgt,
                    incident_id=inc_id,
                )
                audit.log_plugin_verification(
                    domain=dom,
                    target=tgt,
                    action=act,
                    recovered=True,
                    details={},
                    incident_id=inc_id,
                )

        fake_opt = MagicMock()
        fake_opt.compile.return_value = MagicMock()
        with (
            patch("sysadmin.services.optimize.configure_lm", return_value=SimpleNamespace(model="ollama_chat/qwen3:1.7b")),
            patch("sysadmin.services.optimize.dspy.BootstrapFewShot", return_value=fake_opt),
        ):
            res_capped = run_optimization(
                model="ollama_chat/qwen3:1.7b",
                target="incident",
                audit_path=str(audit_path),
                max_audit_examples=12,
                output_path=str(tmp_path / "capped.json"),
                skip_eval=True,
            )
            res_unlimited = run_optimization(
                model="ollama_chat/qwen3:1.7b",
                target="incident",
                audit_path=str(audit_path),
                max_audit_examples=0,
                output_path=str(tmp_path / "unlimited.json"),
                skip_eval=True,
            )

        assert res_capped["audit_examples_added"] == 12
        # 12 capped examples (4 per domain -> 2/1/1 each) = 6/3/3 on top of 30/15/15
        assert (res_capped["train_size"], res_capped["val_size"], res_capped["test_size"]) == (36, 18, 18)
        assert res_unlimited["audit_examples_added"] == 36
        assert (res_unlimited["train_size"], res_unlimited["val_size"], res_unlimited["test_size"]) == (48, 24, 24)
