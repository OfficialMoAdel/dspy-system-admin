"""ChatOps DTOs, ticket state transitions, and forensic excerpt formatting (zero dspy/services imports)."""
from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ...config.constants import get_action_spec
from ...shared.log_collector import sanitize_untrusted_logs

MAX_STORED_TICKETS = 100
DEFAULT_FORENSIC_EXCERPT_CHARS = 800
SLACK_SIGNATURE_TOLERANCE_SEC = 300.0

TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{4,32}\Z")
_TOKEN_RE = TOKEN_RE  # Backward-compatible alias


def is_valid_token(token: str) -> bool:
    """Return True if ``token`` matches the strict ChatOps ticket token allowlist."""
    return isinstance(token, str) and bool(TOKEN_RE.match(token))


def _safe_float(raw: Any, default: float = 0.0) -> float:
    if raw is None or isinstance(raw, bool):
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError, OverflowError):
        return default
    return val if math.isfinite(val) else default


def _safe_opt_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    return val if math.isfinite(val) else None


def _safe_opt_int(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        return int(raw)
    except (TypeError, ValueError, OverflowError):
        return None


def is_approvable_action(domain: str, action: str | None) -> bool:
    """Return True if ``action`` is a whitelisted auto-remediable action for ``domain``."""
    if not action or action in ("none", "escalate"):
        return False
    spec = get_action_spec(action)
    if spec is None:
        return False
    return spec.domain == domain and spec.auto_remediate


_is_approvable_action = is_approvable_action  # Backward-compatible alias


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
    revision: int = 0
    updated_at: float = 0.0
    mode: str | None = None
    simulated: bool | None = None

    def _bump_revision(self, ts: float | None = None) -> None:
        self.revision = max(0, int(self.revision)) + 1
        eff_ts = float(ts) if ts is not None else time.time()
        self.updated_at = max(float(self.updated_at), eff_ts)

    def set_token(self, token: str) -> None:
        """Assign ticket token when hydrating legacy dict entries without an inline token."""
        self.token = str(token)

    def record_telegram_message(self, message_id: int) -> None:
        """Record the outbound Telegram message identifier for this ticket."""
        self.telegram_message_id = int(message_id)

    def record_slack_ts(self, slack_ts: str) -> None:
        """Record the outbound Slack message timestamp for this ticket."""
        self.slack_ts = str(slack_ts)

    def mark_expired(self, *, updated_at: float | None = None) -> None:
        """Transition ticket to ``expired``."""
        self.status = "expired"
        self._bump_revision(updated_at)

    def mark_approved(
        self,
        *,
        resolved_by: str,
        resolution_reason: str,
        resolved_at: float,
        verified_action: str | None = None,
        recovered: bool | None = None,
        updated_at: float | None = None,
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
        self._bump_revision(updated_at if updated_at is not None else resolved_at)

    def mark_snoozed(
        self,
        *,
        resolved_by: str,
        resolution_reason: str,
        resolved_at: float,
        updated_at: float | None = None,
    ) -> None:
        """Transition ticket to ``snoozed``."""
        self.status = "snoozed"
        self.resolved_at = resolved_at
        self.resolved_by = resolved_by
        self.resolution_reason = resolution_reason
        self._bump_revision(updated_at if updated_at is not None else resolved_at)

    def mark_resolved(
        self,
        *,
        resolved_by: str,
        resolution_reason: str,
        resolved_at: float | None = None,
        verified_issue_type: str | None = None,
        verified_severity: str | None = None,
        verified_action: str | None = None,
        updated_at: float | None = None,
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
        self._bump_revision(updated_at if updated_at is not None else resolved_at)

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
            "revision": int(self.revision),
            "updated_at": float(self.updated_at),
            "mode": self.mode,
            "simulated": self.simulated,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChatOpsTicket:
        raw_diag = data.get("diagnosis")
        created_at = _safe_float(data.get("created_at"), 0.0)
        raw_rev = _safe_opt_int(data.get("revision"))
        raw_updated = _safe_opt_float(data.get("updated_at"))
        return cls(
            token=str(data.get("token") or ""),
            incident_id=str(data.get("incident_id") or ""),
            domain=str(data.get("domain") or ""),
            target=str(data.get("target") or ""),
            diagnosis=dict(raw_diag) if isinstance(raw_diag, dict) else {},
            proposed_action=str(data["proposed_action"]) if data.get("proposed_action") else None,
            reason=str(data.get("reason") or ""),
            forensic_excerpt=str(data.get("forensic_excerpt") or ""),
            status=str(data.get("status") or "pending"),
            created_at=created_at,
            expires_at=_safe_float(data.get("expires_at"), 0.0),
            correlation_id=str(data["correlation_id"]) if data.get("correlation_id") else None,
            resolved_at=_safe_opt_float(data.get("resolved_at")),
            resolved_by=str(data["resolved_by"]) if data.get("resolved_by") else None,
            resolution_reason=str(data["resolution_reason"]) if data.get("resolution_reason") else None,
            verified_issue_type=str(data["verified_issue_type"]) if data.get("verified_issue_type") else None,
            verified_severity=str(data["verified_severity"]) if data.get("verified_severity") else None,
            verified_action=str(data["verified_action"]) if data.get("verified_action") else None,
            recovered=bool(data["recovered"]) if data.get("recovered") is not None else None,
            telegram_message_id=_safe_opt_int(data.get("telegram_message_id")),
            slack_ts=str(data["slack_ts"]) if data.get("slack_ts") else None,
            revision=max(0, raw_rev) if raw_rev is not None else 0,
            updated_at=raw_updated if raw_updated is not None else created_at,
            mode=str(data["mode"]) if data.get("mode") else None,
            simulated=bool(data["simulated"]) if data.get("simulated") is not None else None,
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
    cleaned = sanitize_untrusted_logs(raw, max_chars=0)
    if max_chars > 0 and len(cleaned) > max_chars:
        return cleaned[:max_chars]
    return cleaned
