"""Tests for tiered remediation tracker and escalation alerts."""
from sysadmin.escalation import RemediationTracker, send_escalation_alert


class TestRemediationTracker:
    def test_promotes_tier_on_repeated_failed_action(self):
        tracker = RemediationTracker(window_seconds=1800, max_attempts=3)
        t = 100.0
        assert tracker.resolve_action("wifi_reset", now=t) == "wifi_reset"
        tracker.record("wifi_reset", executed=True, recovered=False, now=t)

        # Second attempt with same proposed action promotes to Tier 2
        assert tracker.resolve_action("wifi_reset", now=t + 10) == "nmcli_reconnect"
        tracker.record("nmcli_reconnect", executed=True, recovered=False, now=t + 10)

        # Third attempt promotes to Tier 3
        assert tracker.resolve_action("nmcli_reconnect", now=t + 20) == "driver_reload"
        tracker.record("driver_reload", executed=True, recovered=False, now=t + 20)

        # Exhausted max_attempts -> escalate
        assert tracker.should_escalate(now=t + 25) is True
        assert tracker.resolve_action("driver_reload", now=t + 25) == "escalate"

    def test_recovery_clears_attempt_history(self):
        tracker = RemediationTracker(window_seconds=1800, max_attempts=3)
        tracker.record("wifi_reset", executed=True, recovered=False, now=100.0)
        assert len(tracker.failed_attempts(now=105.0)) == 1
        tracker.record("nmcli_reconnect", executed=True, recovered=True, now=110.0)
        assert len(tracker.failed_attempts(now=115.0)) == 0
        assert "first attempt" in tracker.summary(now=115.0)

    def test_escalation_cooldown_expires(self):
        tracker = RemediationTracker(escalation_cooldown=60)
        tracker.mark_escalated(now=100.0)
        assert tracker.is_escalated(now=130.0) is True
        assert tracker.escalation_remaining(now=130.0) == 30
        assert tracker.is_escalated(now=161.0) is False

    def test_dry_run_alert_succeeds(self):
        assert send_escalation_alert("wlP9s9", "3 failures", dry_run=True) is True
