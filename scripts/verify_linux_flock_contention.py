#!/usr/bin/env python3
"""Verify cross-process POSIX flock state.json ack/resolve contention under Linux CI."""
from __future__ import annotations

import multiprocessing as mp
import tempfile
from pathlib import Path

from sysadmin.services.chatops_service import ChatOpsManager
from sysadmin.services.resolution_service import resolve_incident_manually
from sysadmin.storage.audit import AuditLogger
from sysadmin.storage.state import StateStore

WORKER_JOIN_TIMEOUT_SEC = 15.0
WORKER_TERMINATE_TIMEOUT_SEC = 5.0


def _ack_worker(state_path_str: str, target_key: str) -> None:
    store = StateStore(state_path_str)
    ok, _ = store.ack(target_key)
    assert ok is True


def _resolve_worker(audit_path_str: str, state_path_str: str, token: str) -> None:
    resolve_incident_manually(
        ref=token,
        reason="concurrent linux process resolution",
        actor="ci-worker",
        audit_path=audit_path_str,
        state_path=state_path_str,
        issue_type="service_config_error",
        severity="critical",
    )


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        state_path = tmp / "state.json"
        audit_path = tmp / "audit.jsonl"
        audit = AuditLogger(str(audit_path), mode="enforce")
        audit.log_decision(
            diag={"issue_detected": True, "issue_type": "service_crash", "severity": "critical"},
            decision={"action": "escalate", "confidence": 0.9},
            reason="crashed",
            domain="systemd",
            target="svc-res.service",
            incident_id="inc-mp-1",
        )
        chatops = ChatOpsManager(telegram_bot_token="tok", telegram_chat_id="55501")
        ticket = chatops.create_ticket(
            incident_id="inc-mp-1",
            domain="systemd",
            target="svc-res.service",
            diagnosis={"issue_detected": True, "issue_type": "service_crash", "severity": "critical"},
            proposed_action="service_restart",
            reason="crashed",
            mode="enforce",
            simulated=False,
        )
        store = StateStore(state_path)
        targets = {
            f"systemd:svc-{i}.service": {
                "domain": "systemd",
                "target": f"svc-{i}.service",
                "halted": True,
                "halt_reason": "exhausted",
                "halted_at": 100.0,
                "escalated_until": 5000.0,
                "last_action_ts": 100.0,
                "ack_seq": 0,
            }
            for i in range(6)
        }
        targets["systemd:svc-res.service"] = {
            "domain": "systemd",
            "target": "svc-res.service",
            "halted": True,
            "halt_reason": "exhausted",
            "halted_at": 100.0,
            "escalated_until": 5000.0,
            "last_action_ts": 100.0,
            "ack_seq": 0,
        }
        store.save({"version": 1, "mode": "enforce", "targets": targets, "chatops": chatops.to_state_dict()})

        procs = [
            mp.Process(target=_ack_worker, args=(str(state_path), f"systemd:svc-{i}.service"))
            for i in range(6)
        ]
        procs.append(mp.Process(target=_resolve_worker, args=(str(audit_path), str(state_path), ticket.token)))

        timed_out: list[str] = []
        try:
            for p in procs:
                p.start()
            for p in procs:
                p.join(timeout=WORKER_JOIN_TIMEOUT_SEC)
                if p.is_alive():
                    timed_out.append(p.name)
        finally:
            for p in procs:
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=WORKER_TERMINATE_TIMEOUT_SEC)
                if p.is_alive():
                    p.kill()
                    p.join(timeout=WORKER_TERMINATE_TIMEOUT_SEC)

        assert not timed_out, f"Worker(s) timed out and had to be terminated: {timed_out}"
        for p in procs:
            assert p.exitcode == 0, f"Worker {p.name} failed with exitcode={p.exitcode}"

        final = store.load()
        for i in range(6):
            entry = final["targets"][f"systemd:svc-{i}.service"]
            assert entry["halted"] is False and entry["ack_seq"] == 1 and entry["last_action_ts"] == 0.0
        res_entry = final["targets"]["systemd:svc-res.service"]
        assert res_entry["halted"] is False and res_entry["ack_seq"] == 1
        t_final = final["chatops"]["tickets"][ticket.token]
        assert t_final["status"] == "resolved"
        assert t_final["verified_issue_type"] == "service_config_error"
        print("Verified multi-process POSIX flock state.json ack/resolve contention")


if __name__ == "__main__":
    main()
