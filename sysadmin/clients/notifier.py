"""Outbound escalation notifier (HTTP webhook + local desktop notify-send)."""
from __future__ import annotations

import logging
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..config.constants import DEFAULT_ESCALATION_WEBHOOK
from ..shared import http

log = logging.getLogger(__name__)


@dataclass
class AlertResult:
    notified: bool
    webhook_notified: bool
    desktop_notified: bool


class EscalationNotifier:
    """Outbound escalation alert client supporting HTTP(S) webhooks and ``notify-send``."""

    def __init__(
        self,
        *,
        webhook_url: str = DEFAULT_ESCALATION_WEBHOOK,
        dry_run: bool = False,
        http_post: Callable[..., int] | None = None,
        run_cmd: Callable[..., Any] | None = None,
    ) -> None:
        self.webhook_url = webhook_url
        self.dry_run = bool(dry_run)
        self._http_post = http_post
        self._run_cmd = run_cmd

    def send_detailed(
        self,
        iface: str,
        reason: str,
        *,
        webhook_url: str | None = None,
        dry_run: bool | None = None,
        domain: str = "wifi",
    ) -> AlertResult:
        """Notify administrator via optional http(s) webhook or local desktop notify-send."""
        effective_webhook = self.webhook_url if webhook_url is None else webhook_url
        effective_dry_run = self.dry_run if dry_run is None else bool(dry_run)

        title = f"SysAdmin Agent Escalation ({domain}: {iface})"
        message = f"Automated {domain} recovery halted for {iface}: {reason}"

        if effective_dry_run:
            webhook_valid = bool(effective_webhook) and http.validate_http_url(effective_webhook)
            if effective_webhook and not webhook_valid:
                log.warning("Ignoring invalid escalation webhook URL scheme: %s", http.redact_url(effective_webhook))
            log.warning("DRY RUN ESCALATION ALERT: %s - %s", title, message)
            return AlertResult(
                notified=True,
                webhook_notified=webhook_valid,
                desktop_notified=True,
            )

        webhook_notified = False
        if effective_webhook:
            if not http.validate_http_url(effective_webhook):
                log.warning("Ignoring invalid escalation webhook URL scheme: %s", http.redact_url(effective_webhook))
            else:
                post_fn = self._http_post or http.http_post_status
                try:
                    status = post_fn(
                        effective_webhook.strip(),
                        {
                            "title": title,
                            "domain": domain,
                            "target": iface,
                            "interface": iface,
                            "message": message,
                        },
                        timeout=5.0,
                    )
                    webhook_notified = 200 <= status < 300
                except Exception as e:
                    log.warning("Escalation webhook failed: %s", http.redact_exception(e, effective_webhook))

        desktop_notified = False
        runner = self._run_cmd or subprocess.run
        try:
            proc = runner(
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

    def send(
        self,
        iface: str,
        reason: str,
        *,
        webhook_url: str | None = None,
        dry_run: bool | None = None,
        domain: str = "wifi",
    ) -> bool:
        """Notify administrator and return True if any delivery channel succeeded."""
        return self.send_detailed(
            iface=iface,
            reason=reason,
            webhook_url=webhook_url,
            dry_run=dry_run,
            domain=domain,
        ).notified
