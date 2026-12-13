"""Tests for extracting real DSPy training examples from closed-loop audit.jsonl."""
import json

from sysadmin.audit import AuditLogger
from sysadmin.audit_dataset import (
    audit_to_dspy_examples,
    export_audit_dataset,
    extract_verified_incidents,
)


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
