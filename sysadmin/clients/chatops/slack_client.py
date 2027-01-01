"""Outbound Slack Block Kit client, HMAC verifier, and interaction parser (zero services/ imports)."""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
import socket
import time
from collections.abc import Callable
from typing import Any

from ...shared.http import http_json_post, redact_exception, validate_http_url
from .models import (
    SLACK_SIGNATURE_TOLERANCE_SEC,
    ChatOpsTicket,
    OperatorAction,
    is_approvable_action,
    is_valid_token,
)

log = logging.getLogger(__name__)


def verify_slack_signature(
    signing_secret: str,
    timestamp: str,
    raw_body: str | bytes,
    signature: str,
    *,
    now: float | None = None,
    tolerance_sec: float = SLACK_SIGNATURE_TOLERANCE_SEC,
) -> bool:
    """Verify Slack request HMAC-SHA256 signature (`v0=...`) with replay-window protection."""
    if not signing_secret or not timestamp or not signature:
        return False
    try:
        ts_val = float(timestamp)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(ts_val):
        return False
    cur = time.time() if now is None else float(now)
    if abs(cur - ts_val) > max(1.0, float(tolerance_sec)):
        return False

    body_bytes = raw_body if isinstance(raw_body, bytes) else str(raw_body).encode("utf-8")
    basestring = f"v0:{timestamp}:".encode() + body_bytes
    expected = "v0=" + hmac.new(signing_secret.encode("utf-8"), basestring, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature.strip())


def parse_slack_interaction(payload: dict[str, Any] | str) -> OperatorAction | None:
    """Parse a Slack Block Kit `block_actions` interaction payload into an `OperatorAction`."""
    data: dict[str, Any]
    if isinstance(payload, str):
        try:
            loaded = json.loads(payload)
        except json.JSONDecodeError:
            return None
        if not isinstance(loaded, dict):
            return None
        data = loaded
    elif isinstance(payload, dict):
        data = payload
    else:
        return None

    raw_user = data.get("user")
    user_info: dict[str, Any] = raw_user if isinstance(raw_user, dict) else {}
    user_id = str(user_info.get("id") or user_info.get("username") or "unknown")
    actor = f"slack:{user_id}"

    actions = data.get("actions")
    if not isinstance(actions, list) or not actions:
        return None
    first = actions[0]
    if not isinstance(first, dict):
        return None

    action_id = str(first.get("action_id") or "").strip()
    token = str(first.get("value") or "").strip()
    if not is_valid_token(token):
        return None

    verb_map = {
        "sysadmin_approve": "approve",
        "sysadmin_snooze": "snooze",
        "sysadmin_resolve": "resolve",
    }
    verb = verb_map.get(action_id)
    if verb is None:
        return None

    # Optional structured reason/labels supplied by a Slack modal or companion state values
    reason = str(data.get("resolution_reason") or "").strip()
    itype = str(data.get("verified_issue_type") or "").strip() or None
    sev = str(data.get("verified_severity") or "").strip() or None
    act = str(data.get("verified_action") or "").strip() or None
    return OperatorAction(
        verb=verb,
        token=token,
        actor=actor,
        reason=reason,
        verified_issue_type=itype,
        verified_severity=sev,
        verified_action=act,
    )


def build_slack_alert_payload(
    ticket: ChatOpsTicket,
    *,
    channel: str | None = None,
    host: str | None = None,
    include_actions: bool = False,
) -> dict[str, Any]:
    """Build Slack Block Kit escalation message (one-way by default; opt-in ``include_actions=True`` adds buttons)."""
    hostname = host or socket.gethostname()
    diag = ticket.diagnosis or {}
    itype = diag.get("issue_type", "unknown")
    sev = diag.get("severity", "unknown")

    blocks: list[dict[str, Any]] = [
        {
            "type": "header",
            "text": {
                "type": "plain_text",
                "text": f"SysAdmin Escalation: {ticket.domain}:{ticket.target}",
            },
        },
        {
            "type": "section",
            "fields": [
                {"type": "mrkdwn", "text": f"*Host:*\n`{hostname}`"},
                {"type": "mrkdwn", "text": f"*Ticket:*\n`{ticket.token}`"},
                {"type": "mrkdwn", "text": f"*Diagnosis:*\n`{itype}` (`{sev}`)"},
                {"type": "mrkdwn", "text": f"*Incident ID:*\n`{ticket.incident_id}`"},
            ],
        },
        {
            "type": "section",
            "text": {"type": "mrkdwn", "text": f"*Reason:*\n{ticket.reason[:400]}"},
        },
    ]
    if ticket.forensic_excerpt:
        blocks.append(
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": f"*Forensic Snapshot Excerpt:*\n```{ticket.forensic_excerpt[:700]}```",
                },
            }
        )

    if include_actions:
        buttons: list[dict[str, Any]] = []
        if is_approvable_action(ticket.domain, ticket.proposed_action):
            buttons.append(
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": f"Approve & Execute ({ticket.proposed_action})"},
                    "style": "primary",
                    "action_id": "sysadmin_approve",
                    "value": ticket.token,
                }
            )
        buttons.append(
            {
                "type": "button",
                "text": {"type": "plain_text", "text": "Snooze 1h"},
                "action_id": "sysadmin_snooze",
                "value": ticket.token,
            }
        )
        buttons.append(
            {
                "type": "button",
                "text": {"type": "plain_text", "text": "Resolved Manually"},
                "style": "danger",
                "action_id": "sysadmin_resolve",
                "value": ticket.token,
            }
        )
        blocks.append({"type": "actions", "elements": buttons})
    else:
        blocks.append(
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": (
                        "*Resolve Manually (CLI):*\n"
                        f'`sysadmin resolve {ticket.token} --reason "<root cause>"`'
                    ),
                },
            }
        )

    payload: dict[str, Any] = {
        "text": f"SysAdmin Escalation ({ticket.domain}:{ticket.target}): {itype}/{sev} — {ticket.reason[:200]}",
        "blocks": blocks,
    }
    if channel:
        payload["channel"] = channel
    return payload


class SlackClient:
    """Outbound-only Slack Block Kit client (Web API ``chat.postMessage`` or Incoming Webhook)."""

    def __init__(
        self,
        *,
        webhook_url: str = "",
        bot_token: str = "",
        channel: str = "",
        signing_secret: str = "",
        include_actions: bool = False,
        http_post: Callable[..., tuple[int, dict[str, Any]]] | None = None,
    ) -> None:
        self.webhook_url = (webhook_url or "").strip()
        self.bot_token = (bot_token or "").strip()
        self.channel = (channel or "").strip()
        self.signing_secret = (signing_secret or "").strip()
        self.include_actions = bool(include_actions)
        self._http_post = http_post or http_json_post

    @property
    def enabled(self) -> bool:
        return bool(validate_http_url(self.webhook_url) or (self.bot_token and self.channel))

    def send_alert(self, ticket: ChatOpsTicket) -> bool:
        """Send a Block Kit alert for ``ticket`` (one-way by default) and record its Slack ``ts`` on Web API."""
        if not self.enabled:
            return False
        target_url = ""
        try:
            if self.bot_token and self.channel:
                target_url = "https://slack.com/api/chat.postMessage"
                slack_payload = build_slack_alert_payload(
                    ticket,
                    channel=self.channel,
                    include_actions=self.include_actions,
                )
                status, body = self._http_post(
                    target_url,
                    slack_payload,
                    {"Authorization": f"Bearer {self.bot_token}"},
                    5.0,
                )
                slack_ok = 200 <= status < 300 and bool(body.get("ok", False))
                if slack_ok and body.get("ts"):
                    ticket.record_slack_ts(str(body["ts"]))
                return slack_ok
            if validate_http_url(self.webhook_url):
                target_url = self.webhook_url
                slack_payload = build_slack_alert_payload(
                    ticket,
                    include_actions=self.include_actions,
                )
                status, _body = self._http_post(target_url, slack_payload, None, 5.0)
                return 200 <= status < 300
        except Exception as e:
            secrets = (self.bot_token,) if self.bot_token else ()
            log.warning(
                "Slack ChatOps alert failed for %s:%s: %s",
                ticket.domain,
                ticket.target,
                redact_exception(e, target_url, secrets=secrets),
            )
        return False

    def send_text(self, text: str) -> bool:
        """Send a plain one-way notification/reminder message to Slack."""
        if not self.enabled:
            return False
        target_url = ""
        try:
            if self.bot_token and self.channel:
                target_url = "https://slack.com/api/chat.postMessage"
                status, body = self._http_post(
                    target_url,
                    {"channel": self.channel, "text": text[:3900]},
                    {"Authorization": f"Bearer {self.bot_token}"},
                    5.0,
                )
                return 200 <= status < 300 and bool(body.get("ok", False))
            if validate_http_url(self.webhook_url):
                target_url = self.webhook_url
                status, _body = self._http_post(target_url, {"text": text[:3900]}, None, 5.0)
                return 200 <= status < 300
        except Exception as e:
            secrets = (self.bot_token,) if self.bot_token else ()
            log.warning(
                "Slack ChatOps message failed: %s",
                redact_exception(e, target_url, secrets=secrets),
            )
        return False
