"""Outbound Telegram Bot API client and payload/command helpers (zero services/ imports)."""
from __future__ import annotations

import logging
import re
import socket
import time
from collections.abc import Callable, Iterable
from typing import Any

from ...shared.http import http_json_post, redact_exception
from .models import ChatOpsTicket, OperatorAction, is_approvable_action, is_valid_token

log = logging.getLogger(__name__)

_KV_TAG_RE = re.compile(r"\b(issue_type|severity|action)=([A-Za-z0-9_]+)\b")
_CALLBACK_RE = re.compile(r"^(approve|snooze|resolve):([A-Za-z0-9_-]{4,32})\Z")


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
    if not is_valid_token(token):
        return None
    rest = parts[2].strip() if len(parts) >= 3 else ""

    tags: dict[str, str] = {}
    for m in _KV_TAG_RE.finditer(rest):
        tags[m.group(1)] = m.group(2)
    reason = _KV_TAG_RE.sub("", rest)
    reason = " ".join(reason.split()).strip()
    return token, reason, tags


def build_telegram_alert_payload(
    ticket: ChatOpsTicket,
    chat_id: str,
    *,
    host: str | None = None,
    include_actions: bool = True,
) -> dict[str, Any]:
    """Build Telegram `sendMessage` payload with diagnosis, forensic excerpt, and optional inline buttons."""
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
    if include_actions:
        lines.append(
            f"\nManual resolution with ground-truth label:\n/resolve {ticket.token} <reason> [issue_type=<type>]"
        )
    else:
        lines.append(
            f'\nResolve manually on host:\nsysadmin resolve {ticket.token} --reason "<root cause>"'
        )

    payload: dict[str, Any] = {
        "chat_id": str(chat_id),
        "text": "\n".join(lines)[:4000],
    }
    if not include_actions:
        return payload

    row1: list[dict[str, str]] = []
    if is_approvable_action(ticket.domain, ticket.proposed_action):
        row1.append(
            {
                "text": f"Approve & Execute ({ticket.proposed_action})",
                "callback_data": f"approve:{ticket.token}",
            }
        )
    row1.append({"text": "Snooze 1h", "callback_data": f"snooze:{ticket.token}"})
    row2 = [{"text": "Resolved Manually", "callback_data": f"resolve:{ticket.token}"}]
    payload["reply_markup"] = {"inline_keyboard": [row1, row2]}
    return payload


class TelegramClient:
    """Outbound-only Telegram Bot API client (sendMessage, getUpdates, answerCallbackQuery)."""

    _GROUP_AUTH_WARN_COOLDOWN_SEC: float = 300.0
    _POLL_WARN_COOLDOWN_SEC: float = 300.0

    def __init__(
        self,
        *,
        bot_token: str = "",
        chat_id: str = "",
        allowed_users: Iterable[str] | None = None,
        poll: bool = True,
        dry_run: bool = False,
        shadow: bool = False,
        http_post: Callable[..., tuple[int, dict[str, Any]]] | None = None,
    ) -> None:
        self.bot_token = (bot_token or "").strip()
        self.chat_id = str(chat_id or "").strip()
        self.allowed_users: frozenset[str] = frozenset(
            str(u).strip() for u in (allowed_users or ()) if str(u).strip()
        )
        self.poll = bool(poll)
        self.dry_run = bool(dry_run)
        self.shadow = bool(shadow)
        self._http_post = http_post or http_json_post
        self.offset: int = 0
        self._last_group_auth_warn_ts: float = 0.0
        self._last_poll_warn_ts: float = 0.0

    def _warn_poll_failure(self, detail: str) -> None:
        now_mono = time.monotonic()
        if (
            self._last_poll_warn_ts <= 0.0
            or (now_mono - self._last_poll_warn_ts) >= self._POLL_WARN_COOLDOWN_SEC
        ):
            self._last_poll_warn_ts = now_mono
            log.warning("Telegram getUpdates poll failed: %s", detail)
        else:
            log.debug("Telegram getUpdates poll failed: %s", detail)

    @property
    def enabled(self) -> bool:
        return bool(self.bot_token and self.chat_id)

    def _url(self, method: str) -> str:
        return f"https://api.telegram.org/bot{self.bot_token}/{method}"

    def is_authorized(self, chat_id: str | None, user_id: str | None) -> bool:
        if not self.chat_id:
            return False
        if str(chat_id or "").strip() != self.chat_id:
            return False
        # Fail closed on Telegram groups/supergroups (negative chat_id) when no allowed_users whitelist is set
        if self.chat_id.startswith("-") and not self.allowed_users:
            now_mono = time.monotonic()
            if (
                self._last_group_auth_warn_ts <= 0.0
                or (now_mono - self._last_group_auth_warn_ts) >= self._GROUP_AUTH_WARN_COOLDOWN_SEC
            ):
                self._last_group_auth_warn_ts = now_mono
                log.warning(
                    "Rejecting Telegram action in group chat %s: SYSADMIN_TELEGRAM_ALLOWED_USERS is empty",
                    self.chat_id,
                )
            return False
        return not (self.allowed_users and str(user_id or "").strip() not in self.allowed_users)

    def send_alert(self, ticket: ChatOpsTicket) -> bool:
        """Send an escalation alert for ``ticket`` (interactive when polling, one-way when poll=False)."""
        if not self.enabled:
            return False
        url = self._url("sendMessage")
        try:
            tg_payload = build_telegram_alert_payload(
                ticket,
                self.chat_id,
                include_actions=self.poll,
            )
            status, body = self._http_post(url, tg_payload, None, 5.0)
            is_dict = isinstance(body, dict)
            tg_ok = 200 <= status < 300 and is_dict and bool(body.get("ok", True))
            res = body.get("result") if is_dict else None
            if tg_ok and isinstance(res, dict) and res.get("message_id") is not None:
                ticket.record_telegram_message(int(res["message_id"]))
            return tg_ok
        except Exception as e:
            log.warning(
                "Telegram ChatOps alert failed for %s:%s: %s",
                ticket.domain,
                ticket.target,
                redact_exception(e, url, secrets=(self.bot_token,)),
            )
            return False

    def answer_callback(self, callback_query_id: str | None, text: str) -> None:
        if not callback_query_id or not self.enabled or self.dry_run or self.shadow:
            return
        url = self._url("answerCallbackQuery")
        try:
            self._http_post(
                url,
                {"callback_query_id": callback_query_id, "text": text[:190]},
                None,
                5.0,
            )
        except Exception as e:
            log.debug(
                "Telegram answerCallbackQuery failed: %s",
                redact_exception(e, url, secrets=(self.bot_token,)),
            )

    def send_reply(self, text: str) -> bool:
        if not self.enabled or self.dry_run or self.shadow:
            return False
        url = self._url("sendMessage")
        try:
            status, body = self._http_post(
                url,
                {"chat_id": self.chat_id, "text": text[:3900]},
                None,
                5.0,
            )
            return 200 <= status < 300 and isinstance(body, dict) and bool(body.get("ok", True))
        except Exception as e:
            log.debug(
                "Telegram confirmation message failed: %s",
                redact_exception(e, url, secrets=(self.bot_token,)),
            )
            return False

    def poll_updates(
        self,
        *,
        validate_labels_fn: Callable[..., tuple[str | None, str | None, str | None]] | None = None,
    ) -> list[OperatorAction]:
        """Non-blocking outbound Telegram `getUpdates` poll for button clicks and `/resolve` commands."""
        if not self.enabled or not self.poll or self.dry_run or self.shadow:
            return []

        payload: dict[str, Any] = {
            "offset": self.offset,
            "timeout": 0,
            "allowed_updates": ["callback_query", "message"],
        }
        url = self._url("getUpdates")
        try:
            status, body = self._http_post(url, payload, None, 5.0)
        except Exception as e:
            self._warn_poll_failure(redact_exception(e, url, secrets=(self.bot_token,)))
            return []

        body_dict = body if isinstance(body, dict) else {}
        if not (200 <= status < 300) or not body_dict.get("ok"):
            err_code = body_dict.get("error_code")
            desc = str(body_dict.get("description") or "")[:160]
            self._warn_poll_failure(
                f"HTTP {status} (ok={body_dict.get('ok', False)}, "
                f"error_code={err_code}, description={desc!r})"
            )
            return []

        updates = body_dict.get("result")
        if not isinstance(updates, list):
            return []

        actions: list[OperatorAction] = []
        for upd in updates:
            if not isinstance(upd, dict):
                continue
            upd_id = upd.get("update_id")
            if isinstance(upd_id, int) and upd_id >= self.offset:
                self.offset = upd_id + 1

            cb = upd.get("callback_query")
            if isinstance(cb, dict):
                action = self._parse_callback_query(cb)
                if action is not None:
                    actions.append(action)
                continue

            msg = upd.get("message")
            if isinstance(msg, dict):
                action = self._parse_resolve_message(msg, validate_labels_fn=validate_labels_fn)
                if action is not None:
                    actions.append(action)

        return actions

    def _parse_callback_query(self, cb: dict[str, Any]) -> OperatorAction | None:
        cb_id = str(cb.get("id") or "")
        raw_from = cb.get("from")
        from_user: dict[str, Any] = raw_from if isinstance(raw_from, dict) else {}
        user_id = str(from_user.get("id") or "")
        raw_msg = cb.get("message")
        msg: dict[str, Any] = raw_msg if isinstance(raw_msg, dict) else {}
        raw_chat = msg.get("chat")
        chat: dict[str, Any] = raw_chat if isinstance(raw_chat, dict) else {}
        chat_id = str(chat.get("id") or "")
        raw_msg_id = msg.get("message_id")
        msg_id = raw_msg_id if isinstance(raw_msg_id, int) else None

        if not self.is_authorized(chat_id, user_id):
            log.warning("Rejected unauthorized Telegram callback from chat=%s user=%s", chat_id, user_id)
            self.answer_callback(cb_id, "Unauthorized operator")
            return None

        m = _CALLBACK_RE.match(str(cb.get("data") or "").strip())
        if not m:
            self.answer_callback(cb_id, "Unknown action")
            return None
        return OperatorAction(
            verb=m.group(1),
            token=m.group(2),
            actor=f"telegram:{user_id or chat_id}",
            callback_query_id=cb_id,
            chat_id=chat_id,
            message_id=msg_id,
        )

    def _parse_resolve_message(
        self,
        msg: dict[str, Any],
        *,
        validate_labels_fn: Callable[..., tuple[str | None, str | None, str | None]] | None,
    ) -> OperatorAction | None:
        raw_from = msg.get("from")
        from_user: dict[str, Any] = raw_from if isinstance(raw_from, dict) else {}
        user_id = str(from_user.get("id") or "")
        raw_chat = msg.get("chat")
        chat: dict[str, Any] = raw_chat if isinstance(raw_chat, dict) else {}
        chat_id = str(chat.get("id") or "")
        if not self.is_authorized(chat_id, user_id):
            return None
        parsed = parse_resolve_command(str(msg.get("text") or ""))
        if parsed is None:
            return None
        token, reason, tags = parsed
        v_itype = tags.get("issue_type")
        v_sev = tags.get("severity")
        v_act = tags.get("action")
        if validate_labels_fn is not None:
            try:
                v_itype, v_sev, v_act = validate_labels_fn(
                    issue_type=v_itype,
                    severity=v_sev,
                    action=v_act,
                )
            except ValueError as e:
                self.send_reply(f"Invalid label in /resolve: {e}")
                return None
        return OperatorAction(
            verb="resolve",
            token=token,
            actor=f"telegram:{user_id or chat_id}",
            reason=reason,
            verified_issue_type=v_itype,
            verified_severity=v_sev,
            verified_action=v_act,
            chat_id=chat_id,
        )
