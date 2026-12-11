"""Tests for Linux system log collector and Windows simulator."""
from unittest.mock import MagicMock, patch

from sysadmin.log_collector import LogCollector, SimulatedLogCollector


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
