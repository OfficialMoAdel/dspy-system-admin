"""Outbound ChatOps channel clients and DTOs (zero services/ or dspy imports)."""
from __future__ import annotations

from .models import (
    DEFAULT_FORENSIC_EXCERPT_CHARS,
    MAX_STORED_TICKETS,
    SLACK_SIGNATURE_TOLERANCE_SEC,
    TOKEN_RE,
    ChatOpsNotifyResult,
    ChatOpsOutcome,
    ChatOpsTicket,
    OperatorAction,
    format_forensic_excerpt,
    is_approvable_action,
    is_valid_token,
)
from .slack_client import (
    SlackClient,
    build_slack_alert_payload,
    parse_slack_interaction,
    verify_slack_signature,
)
from .telegram_client import (
    TelegramClient,
    build_telegram_alert_payload,
    parse_resolve_command,
)

__all__ = [
    "DEFAULT_FORENSIC_EXCERPT_CHARS",
    "MAX_STORED_TICKETS",
    "SLACK_SIGNATURE_TOLERANCE_SEC",
    "TOKEN_RE",
    "ChatOpsNotifyResult",
    "ChatOpsOutcome",
    "ChatOpsTicket",
    "OperatorAction",
    "SlackClient",
    "TelegramClient",
    "build_slack_alert_payload",
    "build_telegram_alert_payload",
    "format_forensic_excerpt",
    "is_approvable_action",
    "is_valid_token",
    "parse_resolve_command",
    "parse_slack_interaction",
    "verify_slack_signature",
]
