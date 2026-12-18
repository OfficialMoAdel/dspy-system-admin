"""Tiered remediation tracker and escalation notifier."""
from __future__ import annotations

import json
import logging
import subprocess
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass

from .constants import (
    DEFAULT_ESCALATION_COOLDOWN,
    DEFAULT_ESCALATION_WEBHOOK,
    DEFAULT_ESCALATION_WINDOW,
    DEFAULT_MAX_ESCALATION_ATTEMPTS,
    REMEDIATION_TIERS,
)

log = logging.getLogger(__name__)


@dataclass
class AttemptRecord:
    ts: float
    action: str
    executed: bool
    recovered: bool
    permission_error: bool = False


@dataclass
class AlertResult:
    notified: bool
    webhook_notified: bool
    desktop_notified: bool


class RemediationTracker:
    """Tracks recent remediation attempts within a rolling window and enforces escalation."""

    def __init__(
        self,
        window_seconds: float = DEFAULT_ESCALATION_WINDOW,
        max_attempts: int = DEFAULT_MAX_ESCALATION_ATTEMPTS,
        escalation_cooldown: float = DEFAULT_ESCALATION_COOLDOWN,
        tiers: list[str] | None = None,
    ):
        self.window_seconds = max(1.0, float(window_seconds))
        self.max_attempts = max(1, int(max_attempts))
        self.escalation_cooldown = max(1.0, float(escalation_cooldown))
        self.tiers = list(tiers) if tiers is not None else list(REMEDIATION_TIERS)
        self._attempts: list[AttemptRecord] = []
        self._escalated_until: float = 0.0

    def _prune(self, now: float):
        cutoff = now - self.window_seconds
        self._attempts = [a for a in self._attempts if a.ts >= cutoff]

    def record(
        self,
        action: str,
        executed: bool,
        recovered: bool,
        now: float | None = None,
        *,
        permission_error: bool = False,
    ):
        ts = time.monotonic() if now is None else now
        self._prune(ts)
        if recovered:
            self._attempts.clear()
            self._escalated_until = 0.0
            return
        self._attempts.append(
            AttemptRecord(
                ts=ts,
                action=action,
                executed=executed,
                recovered=False,
                permission_error=permission_error,
            )
        )

    def failed_attempts(self, now: float | None = None) -> list[AttemptRecord]:
        ts = time.monotonic() if now is None else now
        self._prune(ts)
        return [a for a in self._attempts if not a.recovered]

    def is_escalated(self, now: float | None = None) -> bool:
        ts = time.monotonic() if now is None else now
        return self._escalated_until > ts

    def escalation_remaining(self, now: float | None = None) -> int:
        ts = time.monotonic() if now is None else now
        return max(0, int(self._escalated_until - ts))

    def mark_escalated(self, now: float | None = None):
        ts = time.monotonic() if now is None else now
        self._escalated_until = ts + self.escalation_cooldown

    def should_escalate(self, now: float | None = None) -> bool:
        return len(self.failed_attempts(now)) >= self.max_attempts

    def resolve_action(self, proposed_action: str, now: float | None = None) -> str:
        """Promote repeated failed actions to the next tier or escalate when attempts are exhausted."""
        failed = self.failed_attempts(now)
        if any(a.permission_error for a in failed):
            log.warning("Prior sudoers/permission error detected; escalating instead of promoting tiers")
            return "escalate"

        if len(failed) >= self.max_attempts:
            return "escalate"

        if proposed_action in ("none", "escalate"):
            return proposed_action

        tried = {a.action for a in failed if a.executed}
        if proposed_action in tried and proposed_action in self.tiers:
            idx = self.tiers.index(proposed_action)
            for candidate in self.tiers[idx + 1 :]:
                if candidate not in tried:
                    log.info(
                        "Escalating action from '%s' to '%s' after prior unrecovered attempt",
                        proposed_action,
                        candidate,
                    )
                    return candidate
            return "escalate"

        return proposed_action

    def summary(self, now: float | None = None) -> str:
        """Human-readable history passed to DecideAction."""
        failed = self.failed_attempts(now)
        if not failed:
            return "None (first attempt in current window)."
        parts = [
            f"#{i + 1}: {a.action} (executed={a.executed}, recovered={a.recovered})"
            for i, a in enumerate(failed)
        ]
        return "; ".join(parts)

    def to_audit_list(self, now: float | None = None) -> list[dict]:
        return [
            {
                "action": a.action,
                "executed": a.executed,
                "recovered": a.recovered,
            }
            for a in self.failed_attempts(now)
        ]


def validate_webhook_url(url: str) -> bool:
    """Return True only for well-formed http:// or https:// webhook URLs."""
    if not url or not url.strip():
        return False
    parsed = urllib.parse.urlparse(url.strip())
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def send_escalation_alert_detailed(
    iface: str,
    reason: str,
    webhook_url: str = DEFAULT_ESCALATION_WEBHOOK,
    dry_run: bool = False,
    domain: str = "wifi",
) -> AlertResult:
    """Notify administrator via optional http(s) webhook or local desktop notify-send."""
    title = f"SysAdmin Agent Escalation ({domain}: {iface})"
    message = f"Automated {domain} recovery halted for {iface}: {reason}"

    if dry_run:
        log.warning("DRY RUN ESCALATION ALERT: %s - %s", title, message)
        return AlertResult(notified=True, webhook_notified=bool(webhook_url), desktop_notified=True)

    webhook_notified = False
    if webhook_url:
        if not validate_webhook_url(webhook_url):
            log.warning("Ignoring invalid escalation webhook URL scheme: %s", webhook_url)
        else:
            try:
                payload = json.dumps(
                    {
                        "title": title,
                        "domain": domain,
                        "target": iface,
                        "interface": iface,
                        "message": message,
                    }
                ).encode("utf-8")
                req = urllib.request.Request(
                    webhook_url.strip(),
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    webhook_notified = 200 <= resp.status < 300
            except Exception as e:
                log.warning("Escalation webhook failed: %s", e)

    desktop_notified = False
    try:
        proc = subprocess.run(
            ["notify-send", "-u", "critical", title, message],
            capture_output=True,
            timeout=5,
            check=False,
        )
        desktop_notified = proc.returncode == 0
        if not desktop_notified:
            log.debug("notify-send exited with rc=%d", proc.returncode)
    except FileNotFoundError:
        pass
    except Exception as e:
        log.debug("notify-send failed: %s", e)

    return AlertResult(
        notified=webhook_notified or desktop_notified,
        webhook_notified=webhook_notified,
        desktop_notified=desktop_notified,
    )


def send_escalation_alert(
    iface: str,
    reason: str,
    webhook_url: str = DEFAULT_ESCALATION_WEBHOOK,
    dry_run: bool = False,
    domain: str = "wifi",
) -> bool:
    """Notify administrator via optional webhook or local desktop notify-send."""
    return send_escalation_alert_detailed(
        iface=iface,
        reason=reason,
        webhook_url=webhook_url,
        dry_run=dry_run,
        domain=domain,
    ).notified
