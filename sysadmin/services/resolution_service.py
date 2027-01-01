"""Manual incident resolution workflow service for CLI ground-truth labeling & halt clearing."""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..clients.chatops.models import ChatOpsTicket
from ..config.wiring import resolve_artifact_paths
from ..shared.audit_io import parse_non_negative_float, parse_non_negative_int
from ..storage.audit import AuditLogger
from ..storage.state import StateStore, make_target_key
from .chatops_service import ChatOpsManager, validate_human_labels
from .incidents import query_incidents


class ResolutionNotFoundError(LookupError):
    """Raised when no matching ChatOps ticket or audit incident exists for a reference."""


@dataclass(frozen=True)
class ManualResolutionResult:
    """Outcome of a manual incident resolution and halt acknowledgement."""

    canonical_target: str
    incident_id: str
    domain: str
    target: str
    halt_cleared: bool
    reason: str
    ticket_token: str | None = None


def resolve_incident_manually(
    *,
    ref: str,
    reason: str,
    actor: str,
    audit_path: str | Path | None = None,
    state_path: str | Path | None = None,
    issue_type: str | None = None,
    severity: str | None = None,
    action: str | None = None,
) -> ManualResolutionResult:
    """Record a verified human manual resolution label and clear any active escalation halt.

    Raises:
        ValueError / TypeError: Invalid human ground-truth labels or invalid incident_id format.
        ResolutionNotFoundError: No matching ChatOps ticket or audit incident found for ``ref``.
    """
    v_itype, v_sev, v_act = validate_human_labels(
        issue_type=issue_type,
        severity=severity,
        action=action,
    )

    paths = resolve_artifact_paths(audit_path=audit_path, state_path=state_path)
    resolved_audit_path = paths.audit_path
    resolved_state_path = paths.state_path
    store = StateStore(resolved_state_path)
    state = store.load()

    # 1. Try matching a persisted ChatOps ticket by token or incident_id
    chatops = ChatOpsManager()
    chatops.load_state_dict(state.get("chatops"))
    ticket = chatops.get_ticket(ref)

    incident_id: str | None = None
    domain: str | None = None
    target: str | None = None
    ticket_token: str | None = None
    correlation_id: str | None = None
    orig_mode: str | None = None
    orig_simulated: bool | None = None

    if ticket is not None:
        incident_id = ticket.incident_id
        domain = ticket.domain
        target = ticket.target
        ticket_token = ticket.token
        correlation_id = ticket.correlation_id
        orig_mode = ticket.mode
        orig_simulated = ticket.simulated

    # Look up incident in audit.jsonl when no ticket matched OR legacy ticket lacks mode/simulated metadata
    lookup_ref = incident_id if ticket is not None else ref
    if ticket is None or orig_mode is None or orig_simulated is None:
        q = query_incidents(
            audit_path=resolved_audit_path,
            days=0,
            limit=1,
            incident_id=lookup_ref,
            include_simulated=True,
        )
        if q["incidents"]:
            inc = q["incidents"][0]
            if ticket is None:
                incident_id = inc["incident_id"]
                domain = inc["domain"]
                target = inc["target"]
                correlation_id = inc.get("correlation_id")
            if orig_mode is None and inc.get("mode"):
                orig_mode = str(inc["mode"])
            if orig_simulated is None and inc.get("simulated") is not None:
                orig_simulated = bool(inc["simulated"])

    if not incident_id or not domain or not target:
        raise ResolutionNotFoundError(f"No matching ticket or incident found for '{ref}'.")

    resolved_mode = orig_mode or str(state.get("mode") or "enforce")
    resolved_simulated = bool(orig_simulated) if orig_simulated is not None else False
    actor_label = f"cli:{actor}"
    now_ts = time.time()
    audit = AuditLogger(resolved_audit_path, mode=resolved_mode, simulated=resolved_simulated)
    audit.log_human_resolution(
        domain=domain,
        target=target,
        resolution="resolved_manually",
        reason=reason,
        actor=actor_label,
        verified_issue_type=v_itype,
        verified_severity=v_sev,
        verified_action=v_act,
        recovered=True,
        ticket_token=ticket_token,
        incident_id=incident_id,
        correlation_id=correlation_id,
    )

    canonical = make_target_key(domain, target)

    def _apply_resolution_to_state(fresh_state: dict[str, Any]) -> tuple[bool, bool]:
        modified = False
        if ticket is not None:
            chatops_state = fresh_state.get("chatops")
            if not isinstance(chatops_state, dict):
                chatops_state = {"telegram_offset": 0, "tickets": {}}
                fresh_state["chatops"] = chatops_state
            tickets_map = chatops_state.get("tickets")
            if not isinstance(tickets_map, dict):
                tickets_map = {}
                chatops_state["tickets"] = tickets_map
            fresh_raw = tickets_map.get(ticket.token)
            if isinstance(fresh_raw, dict):
                target_ticket = ChatOpsTicket.from_dict(fresh_raw)
                if not target_ticket.token:
                    target_ticket.set_token(ticket.token)
            else:
                target_ticket = ticket
            target_ticket.mark_resolved(
                resolved_by=actor_label,
                resolution_reason=reason,
                resolved_at=target_ticket.resolved_at if target_ticket.resolved_at is not None else now_ts,
                verified_issue_type=v_itype,
                verified_severity=v_sev,
                verified_action=v_act,
                updated_at=now_ts,
            )
            tickets_map[ticket.token] = target_ticket.to_dict()
            modified = True

        ack_ok, _ack_msg, ack_modified = StateStore.clear_halt_in_state(fresh_state, canonical)
        if ack_modified:
            modified = True
        else:
            targets_map = fresh_state.get("targets")
            if isinstance(targets_map, dict):
                existing_entry = targets_map.get(canonical)
                if isinstance(existing_entry, dict):
                    last_ts = parse_non_negative_float(existing_entry.get("last_action_ts")) or 0.0
                    if last_ts > 0.0:
                        existing_entry["last_action_ts"] = 0.0
                        existing_entry["ack_seq"] = parse_non_negative_int(existing_entry.get("ack_seq"), 0) + 1
                        modified = True
        return modified, ack_ok

    saved, (_modified, ack_ok) = store.update(
        _apply_resolution_to_state,
        save_if=lambda res: res[0],
    )
    return ManualResolutionResult(
        canonical_target=canonical,
        incident_id=incident_id,
        domain=domain,
        target=target,
        halt_cleared=bool(saved and ack_ok),
        reason=reason,
        ticket_token=ticket_token,
    )
