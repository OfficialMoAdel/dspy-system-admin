"""Human-in-the-Loop ChatOps ticket coordinator and ground-truth label validation service."""
from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any, get_args

from ..clients.chatops.models import (
    MAX_STORED_TICKETS,
    ChatOpsNotifyResult,
    ChatOpsOutcome,
    ChatOpsTicket,
    OperatorAction,
    format_forensic_excerpt,
    is_approvable_action,
)
from ..clients.chatops.slack_client import SlackClient
from ..clients.chatops.telegram_client import TelegramClient
from ..config.constants import DEFAULT_CHATOPS_SNOOZE_SEC, DEFAULT_CHATOPS_TICKET_TTL
from ..shared.audit_io import parse_non_negative_int
from .signatures import AllowedActionName, IssueType, SeverityLevel

if TYPE_CHECKING:
    from ..storage.audit import AuditLogger

log = logging.getLogger(__name__)

VALID_ISSUE_TYPES: frozenset[str] = frozenset(get_args(IssueType))
VALID_SEVERITIES: frozenset[str] = frozenset(get_args(SeverityLevel))
VALID_ACTION_NAMES: frozenset[str] = frozenset(get_args(AllowedActionName))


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


class ChatOpsService:
    """Zero-port, outbound-only two-way ChatOps coordinator for Telegram & Slack HITL escalations."""

    def __init__(
        self,
        *,
        telegram_bot_token: str = "",
        telegram_chat_id: str = "",
        telegram_allowed_users: Iterable[str] | None = None,
        telegram_poll: bool = True,
        slack_webhook_url: str = "",
        slack_bot_token: str = "",
        slack_channel: str = "",
        slack_include_actions: bool = False,
        slack_signing_secret: str = "",
        snooze_seconds: float = DEFAULT_CHATOPS_SNOOZE_SEC,
        ticket_ttl: float = DEFAULT_CHATOPS_TICKET_TTL,
        dry_run: bool = False,
        shadow: bool = False,
        clock: Callable[[], float] | None = None,
        http_post: Callable[..., tuple[int, dict[str, Any]]] | None = None,
        telegram_client: TelegramClient | None = None,
        slack_client: SlackClient | None = None,
    ) -> None:
        self.snooze_seconds = max(60.0, float(snooze_seconds))
        self.ticket_ttl = max(60.0, float(ticket_ttl))
        self.dry_run = bool(dry_run)
        self.shadow = bool(shadow)
        self._clock = clock or time.time

        self.telegram_client = telegram_client or TelegramClient(
            bot_token=telegram_bot_token,
            chat_id=telegram_chat_id,
            allowed_users=telegram_allowed_users,
            poll=telegram_poll,
            dry_run=self.dry_run,
            shadow=self.shadow,
            http_post=http_post,
        )
        self.slack_client = slack_client or SlackClient(
            webhook_url=slack_webhook_url,
            bot_token=slack_bot_token,
            channel=slack_channel,
            include_actions=slack_include_actions,
            signing_secret=slack_signing_secret,
            http_post=http_post,
        )

        # Compatibility attributes exposed on the coordinator
        self.telegram_bot_token = self.telegram_client.bot_token
        self.telegram_chat_id = self.telegram_client.chat_id
        self.telegram_allowed_users = self.telegram_client.allowed_users
        self.telegram_poll = self.telegram_client.poll
        self.slack_webhook_url = self.slack_client.webhook_url
        self.slack_bot_token = self.slack_client.bot_token
        self.slack_channel = self.slack_client.channel
        self.slack_include_actions = self.slack_client.include_actions
        self.slack_signing_secret = self.slack_client.signing_secret

        self._tickets: dict[str, ChatOpsTicket] = {}

    @property
    def telegram_enabled(self) -> bool:
        return self.telegram_client.enabled

    @property
    def slack_enabled(self) -> bool:
        return self.slack_client.enabled

    @property
    def enabled(self) -> bool:
        return self.telegram_enabled or self.slack_enabled

    def _now(self) -> float:
        return float(self._clock())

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
            "telegram_offset": int(self.telegram_client.offset),
            "tickets": {tok: t.to_dict() for tok, t in self._tickets.items()},
        }

    @staticmethod
    def _merge_ticket_pair(mem_ticket: ChatOpsTicket, disk_ticket: ChatOpsTicket) -> ChatOpsTicket:
        """Merge an in-memory ticket with a concurrently persisted disk copy using 3-tier precedence.

        1. ``resolved`` always supersedes non-``resolved``.
        2. When both sides are ``resolved``, higher ``(revision, updated_at)`` wins
           (tie-breaking toward ``disk_ticket`` when it carries richer reason/labels).
        3. Otherwise higher ``(revision, updated_at)`` wins (tie-breaking toward non-``pending``).
        Always preserves transport IDs and null ``resolved_at`` / ``verified_*`` backfill.
        """
        mem_ver = (int(mem_ticket.revision), float(mem_ticket.updated_at))
        disk_ver = (int(disk_ticket.revision), float(disk_ticket.updated_at))

        if disk_ticket.status == "resolved" and mem_ticket.status != "resolved":
            winner, other = disk_ticket, mem_ticket
        elif mem_ticket.status == "resolved" and disk_ticket.status != "resolved":
            winner, other = mem_ticket, disk_ticket
        elif mem_ticket.status == "resolved" and disk_ticket.status == "resolved":
            if disk_ver > mem_ver:
                winner, other = disk_ticket, mem_ticket
            elif mem_ver > disk_ver:
                winner, other = mem_ticket, disk_ticket
            else:
                disk_richness = sum(
                    bool(v)
                    for v in (
                        disk_ticket.verified_issue_type,
                        disk_ticket.verified_severity,
                        disk_ticket.verified_action,
                        disk_ticket.resolution_reason,
                    )
                )
                mem_richness = sum(
                    bool(v)
                    for v in (
                        mem_ticket.verified_issue_type,
                        mem_ticket.verified_severity,
                        mem_ticket.verified_action,
                        mem_ticket.resolution_reason,
                    )
                )
                if disk_richness > mem_richness:
                    winner, other = disk_ticket, mem_ticket
                else:
                    winner, other = mem_ticket, disk_ticket
        elif mem_ticket.status == "pending" and disk_ticket.status != "pending":
            winner, other = disk_ticket, mem_ticket
        elif disk_ticket.status == "pending" and mem_ticket.status != "pending":
            winner, other = mem_ticket, disk_ticket
        elif disk_ver > mem_ver:
            winner, other = disk_ticket, mem_ticket
        else:
            winner, other = mem_ticket, disk_ticket

        winner.revision = max(int(winner.revision), int(other.revision))
        winner.updated_at = max(float(winner.updated_at), float(other.updated_at))

        if winner.telegram_message_id is None and other.telegram_message_id is not None:
            winner.telegram_message_id = other.telegram_message_id
        if winner.slack_ts is None and other.slack_ts is not None:
            winner.slack_ts = other.slack_ts
        if winner.mode is None and other.mode is not None:
            winner.mode = other.mode
        if winner.simulated is None and other.simulated is not None:
            winner.simulated = other.simulated
        if winner.status == "resolved" and other.status in ("resolved", "approved"):
            if winner.resolved_at is None and other.resolved_at is not None:
                winner.resolved_at = other.resolved_at
            if winner.verified_issue_type is None and other.verified_issue_type is not None:
                winner.verified_issue_type = other.verified_issue_type
            if winner.verified_severity is None and other.verified_severity is not None:
                winner.verified_severity = other.verified_severity
            if winner.verified_action is None and other.verified_action is not None:
                winner.verified_action = other.verified_action
        return winner

    def merge_from_disk(self, data: dict[str, Any] | None) -> dict[str, Any]:
        """Bidirectionally merge persisted ``chatops`` state into memory and return the merged state dict.

        Preserves monotonic ``telegram_offset``, externally created tickets, and concurrent
        ``sysadmin resolve`` transitions so daemon ``persist()`` never reverts CLI updates.
        """
        if isinstance(data, dict):
            disk_offset = parse_non_negative_int(data.get("telegram_offset"), 0)
            if disk_offset > self.telegram_client.offset:
                self.telegram_client.offset = disk_offset

            raw_tickets = data.get("tickets")
            if isinstance(raw_tickets, dict):
                for tok, entry in raw_tickets.items():
                    if not isinstance(entry, dict):
                        continue
                    disk_ticket = ChatOpsTicket.from_dict(entry)
                    if not disk_ticket.token and tok:
                        disk_ticket.set_token(str(tok))
                    key = disk_ticket.token
                    if not key:
                        continue
                    mem_ticket = self._tickets.get(key)
                    if mem_ticket is None:
                        self._tickets[key] = disk_ticket
                    else:
                        self._tickets[key] = self._merge_ticket_pair(mem_ticket, disk_ticket)
            self._prune_tickets()
        return self.to_state_dict()

    def load_state_dict(self, data: dict[str, Any] | None) -> None:
        if not isinstance(data, dict):
            return
        self.telegram_client.offset = parse_non_negative_int(data.get("telegram_offset"), 0)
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
        mode: str | None = None,
        simulated: bool | None = None,
    ) -> ChatOpsTicket:
        now = self._now()
        token = uuid.uuid4().hex[:10]
        safe_action = proposed_action if is_approvable_action(domain, proposed_action) else None
        resolved_mode = mode
        if resolved_mode is None:
            if self.shadow:
                resolved_mode = "shadow"
            elif self.dry_run:
                resolved_mode = "dry_run"
            else:
                resolved_mode = "enforce"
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
            revision=0,
            updated_at=now,
            mode=resolved_mode,
            simulated=simulated,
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
        mode: str | None = None,
        simulated: bool | None = None,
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
            mode=mode,
            simulated=simulated,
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

        tg_ok = self.telegram_client.send_alert(ticket)
        slack_ok = self.slack_client.send_alert(ticket)
        return ChatOpsNotifyResult(
            notified=tg_ok or slack_ok,
            telegram_notified=tg_ok,
            slack_notified=slack_ok,
            token=ticket.token,
        )

    def send_reminder(self, domain: str, target: str, reason: str) -> bool:
        """Dispatch an exponential-backoff halt reminder via configured Telegram/Slack without creating new tickets."""
        if not self.enabled:
            return False
        if self.dry_run or self.shadow:
            log.info(
                "[%s] ChatOps reminder for %s:%s: %s",
                "SHADOW" if self.shadow else "DRY-RUN",
                domain,
                target,
                reason,
            )
            return True
        notified = False
        if self.telegram_enabled and self.telegram_client.send_reply(reason):
            notified = True
        if self.slack_enabled and self.slack_client.send_text(reason):
            notified = True
        return notified

    def poll_telegram(self) -> list[OperatorAction]:
        """Non-blocking outbound Telegram `getUpdates` poll for button clicks and `/resolve` commands."""
        return self.telegram_client.poll_updates(validate_labels_fn=validate_human_labels)

    def _apply_approve(
        self,
        op: OperatorAction,
        ticket: ChatOpsTicket,
        now: float,
        on_approve: Callable[[ChatOpsTicket], tuple[bool, bool]],
        audit: AuditLogger | None,
    ) -> ChatOpsOutcome:
        if not is_approvable_action(ticket.domain, ticket.proposed_action):
            msg = f"Ticket '{ticket.token}' has no whitelisted approvable action."
            self.telegram_client.answer_callback(op.callback_query_id, msg)
            return ChatOpsOutcome(False, op.verb, ticket.token, ticket.incident_id, ticket.domain, ticket.target, msg)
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
            self.telegram_client.answer_callback(op.callback_query_id, msg)
            return ChatOpsOutcome(
                True, op.verb, ticket.token, ticket.incident_id, ticket.domain, ticket.target, msg, executed=False
            )

        executed, recovered = on_approve(ticket)
        resolution = "approved_and_executed" if executed else "approved_execution_failed"
        approval_reason = op.reason or f"Approved '{ticket.proposed_action}' via {op.actor}"
        ticket.mark_approved(
            resolved_by=op.actor,
            resolution_reason=approval_reason,
            resolved_at=now,
            verified_action=ticket.proposed_action,
            recovered=bool(recovered),
        )
        if audit is not None:
            audit.log_human_resolution(
                domain=ticket.domain,
                target=ticket.target,
                resolution=resolution,
                reason=approval_reason,
                actor=op.actor,
                verified_action=ticket.proposed_action,
                recovered=bool(recovered),
                ticket_token=ticket.token,
                incident_id=ticket.incident_id,
                correlation_id=ticket.correlation_id,
            )
        if executed:
            msg = (
                f"Executed '{ticket.proposed_action}' on {ticket.domain}:{ticket.target} "
                f"(executed=True, recovered={recovered})."
            )
        else:
            msg = (
                f"Failed to execute '{ticket.proposed_action}' on {ticket.domain}:{ticket.target} "
                f"(executed=False, recovered={recovered})."
            )
        self.telegram_client.answer_callback(op.callback_query_id, msg)
        self.telegram_client.send_reply(f"[{ticket.token}] {msg}")
        return ChatOpsOutcome(
            bool(executed),
            op.verb,
            ticket.token,
            ticket.incident_id,
            ticket.domain,
            ticket.target,
            msg,
            executed=bool(executed),
            recovered=bool(recovered),
        )

    def _apply_snooze(
        self,
        op: OperatorAction,
        ticket: ChatOpsTicket,
        now: float,
        on_snooze: Callable[[ChatOpsTicket, float], None],
        audit: AuditLogger | None,
    ) -> ChatOpsOutcome:
        on_snooze(ticket, self.snooze_seconds)
        snooze_reason = op.reason or f"Snoozed for {round(self.snooze_seconds / 60)}m via {op.actor}"
        ticket.mark_snoozed(
            resolved_by=op.actor,
            resolution_reason=snooze_reason,
            resolved_at=now,
        )
        if audit is not None:
            audit.log_human_resolution(
                domain=ticket.domain,
                target=ticket.target,
                resolution="snoozed",
                reason=snooze_reason,
                actor=op.actor,
                recovered=False,
                ticket_token=ticket.token,
                incident_id=ticket.incident_id,
                correlation_id=ticket.correlation_id,
            )
        msg = f"Snoozed {ticket.domain}:{ticket.target} for {round(self.snooze_seconds / 60)}m."
        self.telegram_client.answer_callback(op.callback_query_id, msg)
        self.telegram_client.send_reply(f"[{ticket.token}] {msg}")
        return ChatOpsOutcome(True, op.verb, ticket.token, ticket.incident_id, ticket.domain, ticket.target, msg)

    def _apply_resolve(
        self,
        op: OperatorAction,
        ticket: ChatOpsTicket,
        now: float,
        is_resolve_enrichment: bool,
        on_resolve: Callable[[ChatOpsTicket, str], None],
        audit: AuditLogger | None,
    ) -> ChatOpsOutcome:
        try:
            v_itype, v_sev, v_act = validate_human_labels(
                issue_type=op.verified_issue_type,
                severity=op.verified_severity,
                action=op.verified_action,
            )
        except ValueError as e:
            msg = f"Invalid label in resolution: {e}"
            self.telegram_client.answer_callback(op.callback_query_id, msg)
            return ChatOpsOutcome(
                False, op.verb, ticket.token, ticket.incident_id, ticket.domain, ticket.target, msg
            )

        if is_resolve_enrichment:
            reason = op.reason or ticket.resolution_reason or "Resolved manually by operator"
            resolved_by = ticket.resolved_by or op.actor
            resolved_at: float | None = None
        else:
            reason = op.reason or "Resolved manually by operator"
            resolved_by = op.actor
            resolved_at = now
            on_resolve(ticket, reason)
        ticket.mark_resolved(
            resolved_by=resolved_by,
            resolution_reason=reason,
            resolved_at=resolved_at,
            verified_issue_type=v_itype,
            verified_severity=v_sev,
            verified_action=v_act,
            updated_at=now,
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
                verified_action=ticket.verified_action,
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
        self.telegram_client.answer_callback(op.callback_query_id, msg)
        self.telegram_client.send_reply(f"[{ticket.token}] {msg}")
        return ChatOpsOutcome(
            True, op.verb, ticket.token, ticket.incident_id, ticket.domain, ticket.target, msg, recovered=True
        )

    def apply_operator_action(
        self,
        op: OperatorAction,
        *,
        on_approve: Callable[[ChatOpsTicket], tuple[bool, bool]],
        on_snooze: Callable[[ChatOpsTicket, float], None],
        on_resolve: Callable[[ChatOpsTicket, str], None],
        audit: AuditLogger | None = None,
    ) -> ChatOpsOutcome:
        """Apply a verified Approve / Snooze / Resolve operator action safely and idempotently."""
        now = self._now()
        ticket = self.get_ticket(op.token)
        if ticket is None:
            msg = f"Unknown escalation ticket '{op.token}'."
            self.telegram_client.answer_callback(op.callback_query_id, msg)
            return ChatOpsOutcome(False, op.verb, op.token, None, None, None, msg)

        is_resolve_enrichment = (
            op.verb == "resolve"
            and ticket.status == "resolved"
            and bool(op.reason or op.verified_issue_type or op.verified_severity or op.verified_action)
        )
        if not is_resolve_enrichment:
            allowed_transition = False
            if op.verb == "approve":
                allowed_transition = ticket.status in ("pending", "snoozed")
            elif op.verb == "snooze":
                allowed_transition = ticket.status in ("pending", "snoozed", "expired")
            elif op.verb == "resolve":
                allowed_transition = ticket.status in ("pending", "snoozed", "expired") or (
                    ticket.status == "approved" and ticket.recovered is not True
                )

            if not allowed_transition:
                msg = f"Ticket '{ticket.token}' is already {ticket.status}."
                self.telegram_client.answer_callback(op.callback_query_id, msg)
                return ChatOpsOutcome(
                    False, op.verb, ticket.token, ticket.incident_id, ticket.domain, ticket.target, msg
                )

            # Enforce expires_at TTL strictly on `approve` (never block `resolve` or `snooze` on halted incidents)
            if op.verb == "approve" and ticket.expires_at > 0.0 and now > ticket.expires_at:
                ticket.mark_expired(updated_at=now)
                msg = f"Ticket '{ticket.token}' expired before operator response."
                self.telegram_client.answer_callback(op.callback_query_id, msg)
                return ChatOpsOutcome(
                    False, op.verb, ticket.token, ticket.incident_id, ticket.domain, ticket.target, msg
                )

        if op.verb == "approve":
            return self._apply_approve(op, ticket, now, on_approve, audit)
        if op.verb == "snooze":
            return self._apply_snooze(op, ticket, now, on_snooze, audit)
        if op.verb == "resolve":
            return self._apply_resolve(op, ticket, now, is_resolve_enrichment, on_resolve, audit)

        msg = f"Unsupported operator action '{op.verb}'."
        return ChatOpsOutcome(False, op.verb, ticket.token, ticket.incident_id, ticket.domain, ticket.target, msg)


ChatOpsManager = ChatOpsService
