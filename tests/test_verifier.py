"""Tests for closed-loop post-remediation verification."""
from unittest.mock import MagicMock, patch

from sysadmin.monitor import Metrics, NetworkMonitor
from sysadmin.verifier import (
    NetworkVerifier,
    SimulatedNetworkVerifier,
    VerificationResult,
)


class TestNetworkVerifier:
    @patch("subprocess.run")
    def test_verify_recovers_when_metrics_and_ping_succeed(self, mock_run):
        mon = NetworkMonitor("wlP9s9")
        mon.collect = MagicMock(return_value=Metrics("wlP9s9", "up", 550.0, 576.0, -45))
        mock_run.return_value = MagicMock(returncode=0)

        ver = NetworkVerifier(mon, gateway="192.168.8.1").verify()
        assert ver.recovered is True
        assert ver.ping_ok is True

    @patch("subprocess.run")
    def test_verify_fails_when_metrics_ok_but_ping_fails(self, mock_run):
        mon = NetworkMonitor("wlP9s9")
        mon.collect = MagicMock(return_value=Metrics("wlP9s9", "up", 550.0, 576.0, -45))
        mock_run.side_effect = RuntimeError("ping failed")

        ver = NetworkVerifier(mon, gateway="192.168.8.1").verify()
        assert ver.recovered is False
        assert ver.ping_ok is False

    def test_verify_skips_ping_when_metrics_still_anomalous(self):
        mon = NetworkMonitor("wlP9s9")
        mon.collect = MagicMock(return_value=Metrics("wlP9s9", "up", 6.0, 258.0, -45))
        verifier = NetworkVerifier(mon, gateway="192.168.8.1")
        verifier.ping_gateway = MagicMock(return_value=True)

        ver = verifier.verify()
        assert ver.recovered is False
        verifier.ping_gateway.assert_not_called()

    def test_simulated_verifier_cycles_outcomes(self):
        mon = NetworkMonitor("wlP9s9")
        sim = SimulatedNetworkVerifier(
            mon,
            outcomes=[
                VerificationResult(False, Metrics("wlP9s9", "up", 6.0, 258.0, -45), False),
                VerificationResult(True, Metrics("wlP9s9", "up", 600.0, 576.0, -44), True),
            ],
        )
        assert sim.verify().recovered is False
        assert sim.verify().recovered is True
