"""Human-in-the-Loop ChatOps Escalation (P3-3): two-way Telegram & Slack interactive alerts (zero ports, zero extra deps)."""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import re
import socket
import time
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, get_args

from .constants import DEFAULT_CHATOPS_SNOOZE_SEC, DEFAULT_CHATOPS_TICKET_TTL, get_action_spec
from .log_collector import sanitize_untrusted_logs
from .shared.http import http_json_post, validate_http_url
from .signatures import AllowedActionName, IssueType, SeverityLevel

log = logging.getLogger(__name__)

MAX_STORED_TICKETS = 100
DEFAULT_FORENSIC_EXCERPT_CHARS = 800
SLACK_SIGNATURE_TOLERANCE_SEC = 300.0

VALID_ISSUE_TYPES: frozenset[str] = frozenset(get_args(IssueType))
VALID_SEVERITIES: frozenset[str] = frozenset(get_args(SeverityLevel))
VALID_ACTION_NAMES: frozenset[str] = frozenset(get_args(AllowedActionName))

_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{4,32}$")
_KV_TAG_RE = re.compile(r"\b(issue_type|severity|action)=([A-Za-z0-9_]+)\b")
_CALLBACK_RE = re.compile(r"^(approve|snooze|resolve):([A-Za-z0-9_-]{4,32})$")


@dataclass
class ChatOpsTicket:
    """Persisted interactive escalation ticket linking an incident_id to operator button actions."""

    token: str
    incident_id: str
    domain: str
    target: str
    diagnosis: dict[str, Any]
    proposed_action: str | None
    reason: str
    forensic_excerpt: str = ""
    status: str = "pending"  # pending | approved | snoozed | resolved | expired
    created_at: float = 0.0
    expires_at: float = 0.0
    correlation_id: str | None = None
    resolved_at: float | None = None
    resolved_by: str | None = None
    resolution_reason: str | None = None
    verified_issue_type: str | None = None
    verified_severity: str | None = None
    verified_action: str | None = None
    recovered: bool | None = None
    telegram_message_id: int | None = None
    slack_ts: str | None = None

    def set_token(self, token: str) -> None:
        """Assign ticket token when hydrating legacy dict entries without an inline token."""
        self.token = str(token)

    def record_telegram_message(self, message_id: int) -> None:
        """Record the outbound Telegram message identifier for this ticket."""
        self.telegram_message_id = int(message_id)

    def record_slack_ts(self, slack_ts: str) -> None:
        """Record the outbound Slack message timestamp for this ticket."""
        self.slack_ts = str(slack_ts)

    def mark_expired(self) -> None:
        """Transition ticket to ``expired``."""
        self.status = "expired"

    def mark_approved(
        self,
        *,
        resolved_by: str,
        resolution_reason: str,
        resolved_at: float,
        verified_action: str | None = None,
        recovered: bool | None = None,
    ) -> None:
        """Transition ticket to ``approved`` after shadow or live operator approval."""
        self.status = "approved"
        self.resolved_at = resolved_at
        self.resolved_by = resolved_by
        self.resolution_reason = resolution_reason
        if verified_action is not None:
            self.verified_action = verified_action
        if recovered is not None:
            self.recovered = bool(recovered)

    def mark_snoozed(
        self,
        *,
        resolved_by: str,
        resolution_reason: str,
        resolved_at: float,
    ) -> None:
        """Transition ticket to ``snoozed``."""
        self.status = "snoozed"
        self.resolved_at = resolved_at
        self.resolved_by = resolved_by
        self.resolution_reason = resolution_reason

    def mark_resolved(
        self,
        *,
        resolved_by: str,
        resolution_reason: str,
        resolved_at: float | None = None,
        verified_issue_type: str | None = None,
        verified_severity: str | None = None,
        verified_action: str | None = None,
    ) -> None:
        """Transition ticket to ``resolved`` while preserving optional timestamp/label parity."""
        self.status = "resolved"
        if resolved_at is not None:
            self.resolved_at = resolved_at
        self.resolved_by = resolved_by
        self.resolution_reason = resolution_reason
        if verified_issue_type is not None:
            self.verified_issue_type = verified_issue_type
        if verified_severity is not None:
            self.verified_severity = verified_severity
        if verified_action is not None:
            self.verified_action = verified_action
        self.recovered = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "token": self.token,
            "incident_id": self.incident_id,
            "domain": self.domain,
            "target": self.target,
            "diagnosis": dict(self.diagnosis),
            "proposed_action": self.proposed_action,
            "reason": self.reason,
            "forensic_excerpt": self.forensic_excerpt,
            "status": self.status,
            "created_at": float(self.created_at),
            "expires_at": float(self.expires_at),
            "correlation_id": self.correlation_id,
            "resolved_at": float(self.resolved_at) if self.resolved_at is not None else None,
            "resolved_by": self.resolved_by,
            "resolution_reason": self.resolution_reason,
            "verified_issue_type": self.verified_issue_type,
            "verified_severity": self.verified_severity,
            "verified_action": self.verified_action,
            "recovered": self.recovered,
            "telegram_message_id": self.telegram_message_id,
            "slack_ts": self.slack_ts,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChatOpsTicket:
        return cls(
            token=str(data.get("token", "")),
            incident_id=str(data.get("incident_id", "")),
            domain=str(data.get("domain", "")),
            target=str(data.get("target", "")),
            diagnosis=dict(data.get("diagnosis") or {}),
            proposed_action=str(data["proposed_action"]) if data.get("proposed_action") else None,
            reason=str(data.get("reason", "")),
            forensic_excerpt=str(data.get("forensic_excerpt", "")),
            status=str(data.get("status", "pending")),
            created_at=float(data.get("created_at", 0.0) or 0.0),
            expires_at=float(data.get("expires_at", 0.0) or 0.0),
            correlation_id=str(data["correlation_id"]) if data.get("correlation_id") else None,
            resolved_at=float(data["resolved_at"]) if data.get("resolved_at") is not None else None,
            resolved_by=str(data["resolved_by"]) if data.get("resolved_by") else None,
            resolution_reason=str(data["resolution_reason"]) if data.get("resolution_reason") else None,
            verified_issue_type=str(data["verified_issue_type"]) if data.get("verified_issue_type") else None,
            verified_severity=str(data["verified_severity"]) if data.get("verified_severity") else None,
            verified_action=str(data["verified_action"]) if data.get("verified_action") else None,
            recovered=bool(data["recovered"]) if data.get("recovered") is not None else None,
            telegram_message_id=(
                int(data["telegram_message_id"]) if data.get("telegram_message_id") is not None else None
            ),
            slack_ts=str(data["slack_ts"]) if data.get("slack_ts") else None,
        )


@dataclass(frozen=True)
class OperatorAction:
    """Normalized operator interaction from Telegram, Slack, or CLI."""

    verb: str  # approve | snooze | resolve
    token: str
    actor: str
    reason: str = ""
    verified_issue_type: str | None = None
    verified_severity: str | None = None
    verified_action: str | None = None
    callback_query_id: str | None = None
    chat_id: str | None = None
    message_id: int | None = None


@dataclass(frozen=True)
class ChatOpsNotifyResult:
    """Delivery outcome for an interactive escalation alert."""

    notified: bool
    telegram_notified: bool
    slack_notified: bool
    token: str


@dataclass(frozen=True)
class ChatOpsOutcome:
    """Outcome of applying an operator's approve / snooze / resolve decision."""

    ok: bool
    verb: str
    token: str
    incident_id: str | None
    domain: str | None
    target: str | None
    message: str
    executed: bool = False
    recovered: bool | None = None


def validate_human_labels(
    *,
    issue_type: str | None = None,
    severity: str | None = None,
    action: str | None = None,
) -> tuple[str | None, str | None, str | None]:
    """Validate optional human ground-truth labels against strict DSPy Pydantic literals."""
    norm_itype: str | None = None
    if issue_type is not None and str(issue_type).strip():
        cand = str(issue_type).strip()
        if cand not in VALID_ISSUE_TYPES:
            raise ValueError(
                f"Invalid issue_type {issue_type!r}; allowed: {', '.join(sorted(VALID_ISSUE_TYPES))}"
            )
        norm_itype = cand

    norm_sev: str | None = None
    if severity is not None and str(severity).strip():
        cand = str(severity).strip().lower()
        if cand not in VALID_SEVERITIES:
            raise ValueError(
                f"Invalid severity {severity!r}; allowed: {', '.join(sorted(VALID_SEVERITIES))}"
            )
        norm_sev = cand

    norm_act: str | None = None
    if action is not None and str(action).strip():
        cand = str(action).strip()
        if cand not in VALID_ACTION_NAMES:
            raise ValueError(
                f"Invalid action {action!r}; allowed: {', '.join(sorted(VALID_ACTION_NAMES))}"
            )
        norm_act = cand

    return norm_itype, norm_sev, norm_act


def format_forensic_excerpt(
    snapshot: Path | str | dict[str, Any] | None,
    *,
    fallback_logs: str = "",
    max_chars: int = DEFAULT_FORENSIC_EXCERPT_CHARS,
) -> str:
    """Build a concise, sanitized, bounded excerpt from a forensic snapshot or recent logs."""
    data: dict[str, Any] | None = None
    if isinstance(snapshot, dict):
        data = snapshot
    elif isinstance(snapshot, (str, Path)) and str(snapshot).strip():
        p = Path(snapshot).expanduser()
        if p.is_file():
            try:
                loaded = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    data = loaded
            except (OSError, json.JSONDecodeError):
                data = None

    parts: list[str] = []
    if data:
        probes = data.get("probes")
        if isinstance(probes, dict):
            for key in sorted(probes):
                val = str(probes[key] or "").strip()
                if val:
                    parts.append(f"[{key}] {val[:260]}")
        logs_text = str(data.get("recent_logs") or "").strip()
        if logs_text:
            parts.append(f"[logs] {logs_text[:300]}")

    if not parts and fallback_logs:
        parts.append(str(fallback_logs).strip())

    raw = "\n".join(parts).strip()
    if not raw:
        return "No forensic excerpt available."
    return sanitize_untrusted_logs(raw, max_chars=max_chars)


def parse_resolve_command(text: str) -> tuple[str, str, dict[str, str]] | None:
    """Parse `/resolve <token> <reason> [issue_type=...] [severity=...] [action=...]`."""
    cleaned = (text or "").strip()
    if not cleaned:
        return None
    parts = cleaned.split(None, 2)
    cmd = parts[0].split("@", 1)[0].lower()
    if cmd != "/resolve" or len(parts) < 2:
        return None
    token = parts[1].strip()
    if not _TOKEN_RE.match(token):
        return None
    rest = parts[2].strip() if len(parts) >= 3 else ""

    tags: dict[str, str] = {}
    for m in _KV_TAG_RE.finditer(rest):
        tags[m.group(1)] = m.group(2)
    reason = _KV_TAG_RE.sub("", rest)
    reason = " ".join(reason.split()).strip()
    return token, reason, tags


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
    cur = time.time() if now is None else float(now)
    if abs(cur - ts_val) > max(1.0, float(tolerance_sec)):
        return False

    body_text = raw_body.decode("utf-8", errors="replace") if isinstance(raw_body, bytes) else str(raw_body)
    basestring = f"v0:{timestamp}:{body_text}".encode()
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

    user_info = data.get("user") if isinstance(data.get("user"), dict) else {}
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
    if not _TOKEN_RE.match(token):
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


def _is_approvable_action(domain: str, action: str | None) -> bool:
    if not action or action in ("none", "escalate"):
        return False
    spec = get_action_spec(action)
    if spec is None:
        return False
    return spec.domain == domain and spec.auto_remediate


def build_telegram_alert_payload(
    ticket: ChatOpsTicket,
    chat_id: str,
    *,
    host: str | None = None,
) -> dict[str, Any]:
    """Build Telegram `sendMessage` payload with diagnosis, forensic excerpt, and inline action buttons."""
    hostname = host or socket.gethostname()
    diag = ticket.diagnosis or {}
    itype = diag.get("issue_type", "unknown")
    sev = diag.get("severity", "unknown")

    lines = [
        f"[SysAdmin Escalation] {ticket.domain}:{ticket.target} on {hostname}",
        f"Ticket: {ticket.token} | Incident: {ticket.incident_id[:8]}",
        f"Diagnosis: {itype} (severity={sev})",
        f"Reason: {ticket.reason[:350]}",
    ]
    if ticket.forensic_excerpt:
        lines.append(f"\nForensic Excerpt:\n{ticket.forensic_excerpt[:650]}")
    lines.append(
        f"\nManual resolution with ground-truth label:\n/resolve {ticket.token} <reason> [issue_type=<type>]"
    )

    row1: list[dict[str, str]] = []
    if _is_approvable_action(ticket.domain, ticket.proposed_action):
        row1.append(
            {
                "text": f"Approve & Execute ({ticket.proposed_action})",
                "callback_data": f"approve:{ticket.token}",
            }
        )
    row1.append({"text": "Snooze 1h", "callback_data": f"snooze:{ticket.token}"})
    row2 = [{"text": "Resolved Manually", "callback_data": f"resolve:{ticket.token}"}]

    return {
        "chat_id": str(chat_id),
        "text": "\n".join(lines)[:4000],
        "reply_markup": {"inline_keyboard": [row1, row2]},
    }


def build_slack_alert_payload(
    ticket: ChatOpsTicket,
    *,
    channel: str | None = None,
    host: str | None = None,
) -> dict[str, Any]:
    """Build Slack Block Kit interactive escalation message with diagnosis, forensic excerpt, and buttons."""
    hostname = host or socket.gethostname()
    diag = ticket.diagnosis or {}
    itype = diag.get("issue_type", "unknown")
    sev = diag.get("severity", "unknown")

    buttons: list[dict[str, Any]] = []
    if _is_approvable_action(ticket.domain, ticket.proposed_action):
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
    blocks.append({"type": "actions", "elements": buttons})

    payload: dict[str, Any] = {
        "text": f"SysAdmin Escalation ({ticket.domain}:{ticket.target}): {itype}/{sev} — {ticket.reason[:200]}",
        "blocks": blocks,
    }
    if channel:
        payload["channel"] = channel
    return payload


class ChatOpsManager:
    """Zero-port, outbound-only two-way ChatOps coordinator for Telegram & Slack HITL escalations."""

    def __init__(
        self,
        *,
        telegram_bot_token: str = "",
        telegram_chat_id: str = "",
        telegram_allowed_users: Iterable[str] | None = None,
        slack_webhook_url: str = "",
        slack_bot_token: str = "",
        slack_channel: str = "",
        slack_signing_secret: str = "",
        snooze_seconds: float = DEFAULT_CHATOPS_SNOOZE_SEC,
        ticket_ttl: float = DEFAULT_CHATOPS_TICKET_TTL,
        dry_run: bool = False,
        shadow: bool = False,
        clock: Callable[[], float] | None = None,
        http_post: Callable[..., tuple[int, dict[str, Any]]] | None = None,
    ):
        self.telegram_bot_token = (telegram_bot_token or "").strip()
        self.telegram_chat_id = str(telegram_chat_id or "").strip()
        self.telegram_allowed_users: frozenset[str] = frozenset(
            str(u).strip() for u in (telegram_allowed_users or ()) if str(u).strip()
        )
        self.slack_webhook_url = (slack_webhook_url or "").strip()
        self.slack_bot_token = (slack_bot_token or "").strip()
        self.slack_channel = (slack_channel or "").strip()
        self.slack_signing_secret = (slack_signing_secret or "").strip()
        self.snooze_seconds = max(60.0, float(snooze_seconds))
        self.ticket_ttl = max(60.0, float(ticket_ttl))
        self.dry_run = bool(dry_run)
        self.shadow = bool(shadow)
        self._clock = clock or time.time
        self._http_post = http_post or http_json_post

        self._tickets: dict[str, ChatOpsTicket] = {}
        self._telegram_offset: int = 0

    @property
    def telegram_enabled(self) -> bool:
        return bool(self.telegram_bot_token and self.telegram_chat_id)

    @property
    def slack_enabled(self) -> bool:
        return bool(
            validate_http_url(self.slack_webhook_url)
            or (self.slack_bot_token and self.slack_channel)
        )

    @property
    def enabled(self) -> bool:
        return self.telegram_enabled or self.slack_enabled

    def _now(self) -> float:
        return float(self._clock())

    def _tg_url(self, method: str) -> str:
        return f"https://api.telegram.org/bot{self.telegram_bot_token}/{method}"

    def _prune_tickets(self) -> None:
        if len(self._tickets) <= MAX_STORED_TICKETS:
            return
        ordered = sorted(self._tickets.values(), key=lambda t: t.created_at)
        for old in ordered[: len(self._tickets) - MAX_STORED_TICKETS]:
            self._tickets.pop(old.token, None)

    def get_ticket(self, token_or_incident_id: str) -> ChatOpsTicket | None:
        key = str(token_or_incident_id or "").strip()
        if not key:
            return None
        if key in self._tickets:
            return self._tickets[key]
        # Allow lookup by full incident_id (latest matching ticket)
        matches = [t for t in self._tickets.values() if t.incident_id == key]
        if not matches:
            return None
        matches.sort(key=lambda t: t.created_at, reverse=True)
        return matches[0]

    def list_tickets(self, *, status: str | None = None) -> list[ChatOpsTicket]:
        items = list(self._tickets.values())
        if status:
            items = [t for t in items if t.status == status]
        items.sort(key=lambda t: t.created_at, reverse=True)
        return items

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "telegram_offset": int(self._telegram_offset),
            "tickets": {tok: t.to_dict() for tok, t in self._tickets.items()},
        }

    def load_state_dict(self, data: dict[str, Any] | None) -> None:
        if not isinstance(data, dict):
            return
        try:
            self._telegram_offset = int(data.get("telegram_offset", 0) or 0)
        except (TypeError, ValueError):
            self._telegram_offset = 0
        raw_tickets = data.get("tickets")
        if isinstance(raw_tickets, dict):
            for tok, entry in raw_tickets.items():
                if isinstance(entry, dict):
                    ticket = ChatOpsTicket.from_dict(entry)
                    if ticket.token:
                        self._tickets[ticket.token] = ticket
                    elif tok:
                        ticket.set_token(str(tok))
                        self._tickets[ticket.token] = ticket
        self._prune_tickets()

    def create_ticket(
        self,
        *,
        incident_id: str,
        domain: str,
        target: str,
        diagnosis: dict[str, Any] | None,
        proposed_action: str | None,
        reason: str,
        forensic_excerpt: str = "",
        correlation_id: str | None = None,
    ) -> ChatOpsTicket:
        now = self._now()
        token = uuid.uuid4().hex[:10]
        safe_action = proposed_action if _is_approvable_action(domain, proposed_action) else None
        ticket = ChatOpsTicket(
            token=token,
            incident_id=incident_id,
            domain=domain,
            target=target,
            diagnosis=dict(diagnosis or {}),
            proposed_action=safe_action,
            reason=reason,
            forensic_excerpt=forensic_excerpt,
            status="pending",
            created_at=now,
            expires_at=now + self.ticket_ttl,
            correlation_id=correlation_id,
        )
        self._tickets[token] = ticket
        self._prune_tickets()
        return ticket

    def notify_escalation(
        self,
        *,
        incident_id: str,
        domain: str,
        target: str,
        diagnosis: dict[str, Any] | None,
        proposed_action: str | None,
        reason: str,
        forensic_snapshot: Path | str | dict[str, Any] | None = None,
        recent_logs: str = "",
        correlation_id: str | None = None,
    ) -> ChatOpsNotifyResult:
        """Create a persistent escalation ticket and dispatch interactive Telegram/Slack alerts."""
        excerpt = format_forensic_excerpt(forensic_snapshot, fallback_logs=recent_logs)
        ticket = self.create_ticket(
            incident_id=incident_id,
            domain=domain,
            target=target,
            diagnosis=diagnosis,
            proposed_action=proposed_action,
            reason=reason,
            forensic_excerpt=excerpt,
            correlation_id=correlation_id,
        )

        if self.dry_run or self.shadow:
            log.info(
                "[%s] ChatOps escalation ticket %s created for %s:%s (telegram=%s, slack=%s)",
                "SHADOW" if self.shadow else "DRY-RUN",
                ticket.token,
                domain,
                target,
                self.telegram_enabled,
                self.slack_enabled,
            )
            return ChatOpsNotifyResult(
                notified=self.enabled,
                telegram_notified=self.telegram_enabled,
                slack_notified=self.slack_enabled,
                token=ticket.token,
            )

        tg_ok = False
        if self.telegram_enabled:
            try:
                tg_payload = build_telegram_alert_payload(ticket, self.telegram_chat_id)
                status, body = self._http_post(self._tg_url("sendMessage"), tg_payload, None, 5.0)
                tg_ok = 200 <= status < 300 and bool(body.get("ok", True))
                res = body.get("result")
                if tg_ok and isinstance(res, dict) and res.get("message_id") is not None:
                    ticket.record_telegram_message(int(res["message_id"]))
            except Exception as e:
                log.warning("Telegram ChatOps alert failed for %s:%s: %s", domain, target, e)

        slack_ok = False
        if self.slack_enabled:
            try:
                if self.slack_bot_token and self.slack_channel:
                    slack_payload = build_slack_alert_payload(ticket, channel=self.slack_channel)
                    status, body = self._http_post(
                        "https://slack.com/api/chat.postMessage",
                        slack_payload,
                        {"Authorization": f"Bearer {self.slack_bot_token}"},
                        5.0,
                    )
                    slack_ok = 200 <= status < 300 and bool(body.get("ok", False))
                    if slack_ok and body.get("ts"):
                        ticket.record_slack_ts(str(body["ts"]))
                elif validate_http_url(self.slack_webhook_url):
                    slack_payload = build_slack_alert_payload(ticket)
                    status, _body = self._http_post(self.slack_webhook_url, slack_payload, None, 5.0)
                    slack_ok = 200 <= status < 300
            except Exception as e:
                log.warning("Slack ChatOps alert failed for %s:%s: %s", domain, target, e)

        return ChatOpsNotifyResult(
            notified=tg_ok or slack_ok,
            telegram_notified=tg_ok,
            slack_notified=slack_ok,
            token=ticket.token,
        )

    def _is_authorized_telegram(self, chat_id: str | None, user_id: str | None) -> bool:
        if not self.telegram_chat_id:
            return False
        if str(chat_id or "").strip() != self.telegram_chat_id:
            return False
        return not (
            self.telegram_allowed_users and str(user_id or "").strip() not in self.telegram_allowed_users
        )

    def _answer_telegram_callback(self, callback_query_id: str | None, text: str) -> None:
        if not callback_query_id or not self.telegram_enabled or self.dry_run or self.shadow:
            return
        try:
            self._http_post(
                self._tg_url("answerCallbackQuery"),
                {"callback_query_id": callback_query_id, "text": text[:190]},
                None,
                5.0,
            )
        except Exception as e:
            log.debug("Telegram answerCallbackQuery failed: %s", e)

    def _send_telegram_reply(self, text: str) -> None:
        if not self.telegram_enabled or self.dry_run or self.shadow:
            return
        try:
            self._http_post(
                self._tg_url("sendMessage"),
                {"chat_id": self.telegram_chat_id, "text": text[:3900]},
                None,
                5.0,
            )
        except Exception as e:
            log.debug("Telegram confirmation message failed: %s", e)

    def poll_telegram(self) -> list[OperatorAction]:
        """Non-blocking outbound Telegram `getUpdates` poll for button clicks and `/resolve` commands."""
        if not self.telegram_enabled or self.dry_run:
            return []

        payload: dict[str, Any] = {
            "offset": self._telegram_offset,
            "timeout": 0,
            "allowed_updates": ["callback_query", "message"],
        }
        try:
            status, body = self._http_post(self._tg_url("getUpdates"), payload, None, 5.0)
        except Exception as e:
            log.debug("Telegram getUpdates poll failed: %s", e)
            return []

        if not (200 <= status < 300) or not body.get("ok"):
            return []

        updates = body.get("result")
        if not isinstance(updates, list):
            return []

        actions: list[OperatorAction] = []
        for upd in updates:
            if not isinstance(upd, dict):
                continue
            upd_id = upd.get("update_id")
            if isinstance(upd_id, int) and upd_id >= self._telegram_offset:
                self._telegram_offset = upd_id + 1

            cb = upd.get("callback_query")
            if isinstance(cb, dict):
                cb_id = str(cb.get("id") or "")
                from_user = cb.get("from") if isinstance(cb.get("from"), dict) else {}
                user_id = str(from_user.get("id") or "")
                msg = cb.get("message") if isinstance(cb.get("message"), dict) else {}
                chat = msg.get("chat") if isinstance(msg.get("chat"), dict) else {}
                chat_id = str(chat.get("id") or "")
                msg_id = msg.get("message_id") if isinstance(msg.get("message_id"), int) else None

                if not self._is_authorized_telegram(chat_id, user_id):
                    log.warning("Rejected unauthorized Telegram callback from chat=%s user=%s", chat_id, user_id)
                    self._answer_telegram_callback(cb_id, "Unauthorized operator")
                    continue

                m = _CALLBACK_RE.match(str(cb.get("data") or "").strip())
                if not m:
                    self._answer_telegram_callback(cb_id, "Unknown action")
                    continue
                actions.append(
                    OperatorAction(
                        verb=m.group(1),
                        token=m.group(2),
                        actor=f"telegram:{user_id or chat_id}",
                        callback_query_id=cb_id,
                        chat_id=chat_id,
                        message_id=msg_id,
                    )
                )
                continue

            msg = upd.get("message")
            if isinstance(msg, dict):
                from_user = msg.get("from") if isinstance(msg.get("from"), dict) else {}
                user_id = str(from_user.get("id") or "")
                chat = msg.get("chat") if isinstance(msg.get("chat"), dict) else {}
                chat_id = str(chat.get("id") or "")
                if not self._is_authorized_telegram(chat_id, user_id):
                    continue
                parsed = parse_resolve_command(str(msg.get("text") or ""))
                if parsed is None:
                    continue
                token, reason, tags = parsed
                try:
                    v_itype, v_sev, v_act = validate_human_labels(
                        issue_type=tags.get("issue_type"),
                        severity=tags.get("severity"),
                        action=tags.get("action"),
                    )
                except ValueError as e:
                    self._send_telegram_reply(f"Invalid label in /resolve: {e}")
                    continue
                actions.append(
                    OperatorAction(
                        verb="resolve",
                        token=token,
                        actor=f"telegram:{user_id or chat_id}",
                        reason=reason,
                        verified_issue_type=v_itype,
                        verified_severity=v_sev,
                        verified_action=v_act,
                        chat_id=chat_id,
                    )
                )

        return actions

    def apply_operator_action(
        self,
        op: OperatorAction,
        *,
        on_approve: Callable[[ChatOpsTicket], tuple[bool, bool]],
        on_snooze: Callable[[ChatOpsTicket, float], None],
        on_resolve: Callable[[ChatOpsTicket, str], None],
        audit: Any | None = None,
    ) -> ChatOpsOutcome:
        """Apply a verified Approve / Snooze / Resolve operator action safely and idempotently."""
        now = self._now()
        ticket = self.get_ticket(op.token)
        if ticket is None:
            msg = f"Unknown escalation ticket '{op.token}'."
            self._answer_telegram_callback(op.callback_query_id, msg)
            return ChatOpsOutcome(False, op.verb, op.token, None, None, None, msg)

        # Allow enriching a button-resolved ticket with an explicit `/resolve <token> <reason>` note
        is_resolve_enrichment = (
            op.verb == "resolve"
            and ticket.status == "resolved"
            and bool(op.reason or op.verified_issue_type or op.verified_severity or op.verified_action)
        )

        if not is_resolve_enrichment:
            if ticket.status != "pending":
                msg = f"Ticket '{ticket.token}' is already {ticket.status}."
                self._answer_telegram_callback(op.callback_query_id, msg)
                return ChatOpsOutcome(
                    False, op.verb, ticket.token, ticket.incident_id, ticket.domain, ticket.target, msg
                )
            if ticket.expires_at > 0.0 and now > ticket.expires_at:
                ticket.mark_expired()
                msg = f"Ticket '{ticket.token}' expired before operator response."
                self._answer_telegram_callback(op.callback_query_id, msg)
                return ChatOpsOutcome(
                    False, op.verb, ticket.token, ticket.incident_id, ticket.domain, ticket.target, msg
                )

        if op.verb == "approve":
            if not _is_approvable_action(ticket.domain, ticket.proposed_action):
                msg = f"Ticket '{ticket.token}' has no whitelisted approvable action."
                self._answer_telegram_callback(op.callback_query_id, msg)
                return ChatOpsOutcome(
                    False, op.verb, ticket.token, ticket.incident_id, ticket.domain, ticket.target, msg
                )
            if self.shadow:
                msg = f"[SHADOW] Approval noted for '{ticket.proposed_action}' on {ticket.domain}:{ticket.target} (zero sudo)."
                ticket.mark_approved(
                    resolved_by=op.actor,
                    resolution_reason=op.reason or "Approved in shadow mode",
                    resolved_at=now,
                )
                if audit is not None:
                    audit.log_shadow_action(
                        domain=ticket.domain,
                        target=ticket.target,
                        action=str(ticket.proposed_action),
                        reason=f"[ChatOps Approved by {op.actor}] {ticket.resolution_reason}",
                        incident_id=ticket.incident_id,
                        correlation_id=ticket.correlation_id,
                    )
                self._answer_telegram_callback(op.callback_query_id, msg)
                return ChatOpsOutcome(
                    True, op.verb, ticket.token, ticket.incident_id, ticket.domain, ticket.target, msg, executed=False
                )

            executed, recovered = on_approve(ticket)
            ticket.mark_approved(
                resolved_by=op.actor,
                resolution_reason=op.reason or f"Approved '{ticket.proposed_action}' via {op.actor}",
                resolved_at=now,
                verified_action=ticket.proposed_action,
                recovered=bool(recovered),
            )

            if audit is not None:
                audit.log_human_resolution(
                    domain=ticket.domain,
                    target=ticket.target,
                    resolution="approved_and_executed",
                    reason=ticket.resolution_reason,
                    actor=op.actor,
                    verified_action=ticket.proposed_action,
                    recovered=bool(recovered),
                    ticket_token=ticket.token,
                    incident_id=ticket.incident_id,
                    correlation_id=ticket.correlation_id,
                )
            msg = (
                f"Executed '{ticket.proposed_action}' on {ticket.domain}:{ticket.target} "
                f"(executed={executed}, recovered={recovered})."
            )
            self._answer_telegram_callback(op.callback_query_id, msg)
            self._send_telegram_reply(f"[{ticket.token}] {msg}")
            return ChatOpsOutcome(
                True,
                op.verb,
                ticket.token,
                ticket.incident_id,
                ticket.domain,
                ticket.target,
                msg,
                executed=bool(executed),
                recovered=bool(recovered),
            )

        if op.verb == "snooze":
            on_snooze(ticket, self.snooze_seconds)
            ticket.mark_snoozed(
                resolved_by=op.actor,
                resolution_reason=op.reason or f"Snoozed for {round(self.snooze_seconds / 60)}m via {op.actor}",
                resolved_at=now,
            )
            if audit is not None:
                audit.log_human_resolution(
                    domain=ticket.domain,
                    target=ticket.target,
                    resolution="snoozed",
                    reason=ticket.resolution_reason,
                    actor=op.actor,
                    recovered=False,
                    ticket_token=ticket.token,
                    incident_id=ticket.incident_id,
                    correlation_id=ticket.correlation_id,
                )
            msg = f"Snoozed {ticket.domain}:{ticket.target} for {round(self.snooze_seconds / 60)}m."
            self._answer_telegram_callback(op.callback_query_id, msg)
            self._send_telegram_reply(f"[{ticket.token}] {msg}")
            return ChatOpsOutcome(
                True, op.verb, ticket.token, ticket.incident_id, ticket.domain, ticket.target, msg
            )

        if op.verb == "resolve":
            v_itype, v_sev, v_act = validate_human_labels(
                issue_type=op.verified_issue_type,
                severity=op.verified_severity,
                action=op.verified_action,
            )
            reason = op.reason or "Resolved manually by operator"
            if not is_resolve_enrichment:
                on_resolve(ticket, reason)
            ticket.mark_resolved(
                resolved_by=op.actor,
                resolution_reason=reason,
                resolved_at=now,
                verified_issue_type=v_itype,
                verified_severity=v_sev,
                verified_action=v_act,
            )

            if audit is not None:
                audit.log_human_resolution(
                    domain=ticket.domain,
                    target=ticket.target,
                    resolution="resolved_manually",
                    reason=reason,
                    actor=op.actor,
                    verified_issue_type=ticket.verified_issue_type,
                    verified_severity=ticket.verified_severity,
                    verified_action=ticket.verified_action or "escalate",
                    recovered=True,
                    ticket_token=ticket.token,
                    incident_id=ticket.incident_id,
                    correlation_id=ticket.correlation_id,
                )

            if op.callback_query_id and not op.reason:
                msg = (
                    f"Marked {ticket.domain}:{ticket.target} resolved. "
                    f"Optional: /resolve {ticket.token} <reason> [issue_type=<type>]"
                )
            else:
                msg = f"Marked {ticket.domain}:{ticket.target} resolved manually: {reason}"
            self._answer_telegram_callback(op.callback_query_id, msg)
            self._send_telegram_reply(f"[{ticket.token}] {msg}")
            return ChatOpsOutcome(
                True,
                op.verb,
                ticket.token,
                ticket.incident_id,
                ticket.domain,
                ticket.target,
                msg,
                recovered=True,
            )

        msg = f"Unsupported operator action '{op.verb}'."
        return ChatOpsOutcome(False, op.verb, ticket.token, ticket.incident_id, ticket.domain, ticket.target, msg)
