"""Tests for network monitor anomaly detection, iw parsing, and consecutive failure gating."""
from unittest.mock import MagicMock, patch

import pytest

from sysadmin.monitor import Metrics, NetworkMonitor, SimulatedNetworkMonitor


@pytest.fixture
def monitor():
    return NetworkMonitor("wlP9s9", rx_threshold=10.0, ratio_threshold=10.0, max_failures=3)


class TestAnomalyDetection:
    def test_healthy_no_anomaly(self, monitor):
        assert monitor.detect_anomaly(Metrics("wlP9s9", "up", 500.0, 500.0, -45)) is False

    def test_interface_down_is_anomaly(self, monitor):
        assert monitor.detect_anomaly(Metrics("wlP9s9", "down", 0.0, 0.0, -100)) is True

    def test_mt7925_bug_detected(self, monitor):
        assert monitor.detect_anomaly(Metrics("wlP9s9", "up", 6.0, 258.0, -45)) is True

    def test_low_rx_low_tx_no_anomaly(self, monitor):
        assert monitor.detect_anomaly(Metrics("wlP9s9", "up", 5.0, 5.0, -80)) is False


class TestLinkInfoAndFailures:
    @patch("subprocess.run")
    def test_parses_connected_and_not_connected_iw(self, mock_run, monitor):
        iw_ok = "signal: -47 dBm\nrx bitrate: 540.4 MBit/s\ntx bitrate: 576.4 MBit/s\n"
        mock_run.return_value = MagicMock(stdout=iw_ok, returncode=0)
        assert monitor._get_link_info() == (540.4, 576.4, -47)

        mock_run.return_value = MagicMock(stdout="Not connected.\n", returncode=0)
        assert monitor._get_link_info() == (0.0, 0.0, -100)

    def test_transient_glitch_resets_counter(self, monitor):
        bad = Metrics("wlP9s9", "up", 6.0, 258.0, -45)
        good = Metrics("wlP9s9", "up", 500.0, 500.0, -45)
        assert monitor.check_sample(bad) is False
        assert monitor.check_sample(bad) is False
        assert monitor.check_sample(good) is False
        assert monitor.check_sample(bad) is False

    def test_simulator_stops_at_max_cycles(self):
        sim = SimulatedNetworkMonitor("wlP9s9", interval=0.0, max_failures=3)
        hits = []
        sim.run_loop(lambda m: hits.append(m), max_cycles=8)
        assert len(hits) == 2
