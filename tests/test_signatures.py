"""Tests for strict Pydantic signature models (v1.0 tiered actions)."""
import pytest
from pydantic import ValidationError

from sysadmin.signatures import ActionDecision, DiagnosisResult


class TestActionDecision:
    def test_confidence_clamped_and_sanitized(self):
        assert ActionDecision(action="wifi_reset", confidence=1.5).confidence == 1.0
        assert ActionDecision(action="wifi_reset", confidence=-0.5).confidence == 0.0
        assert ActionDecision(action="wifi_reset", confidence=None).confidence == 0.0
        assert ActionDecision(action="wifi_reset", confidence="high").confidence == 0.0
        assert ActionDecision(action="nmcli_reconnect", confidence="0.85").confidence == 0.85

    def test_tiered_actions_and_escalate_allowed(self):
        for act in ("wifi_reset", "nmcli_reconnect", "driver_reload", "escalate", "none"):
            assert ActionDecision(action=act, confidence=0.9).action == act

    def test_invalid_action_rejected(self):
        with pytest.raises(ValidationError):
            ActionDecision(action="reboot_server", confidence=0.9)


class TestDiagnosisResult:
    def test_valid_new_issue_types(self):
        for itype in ("wifi_rx_degraded", "interface_down", "auth_or_dhcp_error", "firmware_hang", "none"):
            d = DiagnosisResult(issue_detected=(itype != "none"), issue_type=itype, severity="critical")
            assert d.issue_type == itype

    def test_text_in_issue_detected_rejected(self):
        with pytest.raises(ValidationError):
            DiagnosisResult(issue_detected="RX rate drops", issue_type="wifi_rx_degraded", severity="critical")
