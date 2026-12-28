"""Compatibility facade re-exporting ChatOps models, clients, and service (removed in R4-2)."""
from __future__ import annotations

from .clients.chatops import (
    DEFAULT_FORENSIC_EXCERPT_CHARS as DEFAULT_FORENSIC_EXCERPT_CHARS,
)
from .clients.chatops import (
    MAX_STORED_TICKETS as MAX_STORED_TICKETS,
)
from .clients.chatops import (
    SLACK_SIGNATURE_TOLERANCE_SEC as SLACK_SIGNATURE_TOLERANCE_SEC,
)
from .clients.chatops import (
    ChatOpsNotifyResult as ChatOpsNotifyResult,
)
from .clients.chatops import (
    ChatOpsOutcome as ChatOpsOutcome,
)
from .clients.chatops import (
    ChatOpsTicket as ChatOpsTicket,
)
from .clients.chatops import (
    OperatorAction as OperatorAction,
)
from .clients.chatops import (
    SlackClient as SlackClient,
)
from .clients.chatops import (
    TelegramClient as TelegramClient,
)
from .clients.chatops import (
    build_slack_alert_payload as build_slack_alert_payload,
)
from .clients.chatops import (
    build_telegram_alert_payload as build_telegram_alert_payload,
)
from .clients.chatops import (
    format_forensic_excerpt as format_forensic_excerpt,
)
from .clients.chatops import (
    parse_resolve_command as parse_resolve_command,
)
from .clients.chatops import (
    parse_slack_interaction as parse_slack_interaction,
)
from .clients.chatops import (
    verify_slack_signature as verify_slack_signature,
)
from .services.chatops_service import (
    VALID_ACTION_NAMES as VALID_ACTION_NAMES,
)
from .services.chatops_service import (
    VALID_ISSUE_TYPES as VALID_ISSUE_TYPES,
)
from .services.chatops_service import (
    VALID_SEVERITIES as VALID_SEVERITIES,
)
from .services.chatops_service import (
    ChatOpsManager as ChatOpsManager,
)
from .services.chatops_service import (
    ChatOpsService as ChatOpsService,
)
from .services.chatops_service import (
    validate_human_labels as validate_human_labels,
)

__all__ = [
    "DEFAULT_FORENSIC_EXCERPT_CHARS",
    "MAX_STORED_TICKETS",
    "SLACK_SIGNATURE_TOLERANCE_SEC",
    "VALID_ACTION_NAMES",
    "VALID_ISSUE_TYPES",
    "VALID_SEVERITIES",
    "ChatOpsManager",
    "ChatOpsNotifyResult",
    "ChatOpsOutcome",
    "ChatOpsService",
    "ChatOpsTicket",
    "OperatorAction",
    "SlackClient",
    "TelegramClient",
    "build_slack_alert_payload",
    "build_telegram_alert_payload",
    "format_forensic_excerpt",
    "parse_resolve_command",
    "parse_slack_interaction",
    "validate_human_labels",
    "verify_slack_signature",
]
