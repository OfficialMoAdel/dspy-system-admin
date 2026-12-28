"""Tests for P3-3: Human-in-the-Loop ChatOps Escalation (Telegram, Slack, CLI resolve & DSPy feedback)."""
from __future__ import annotations

import hashlib
import hmac
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from sysadmin import cli
from sysadmin.clients.chatops import (
    build_slack_alert_payload,
    build_telegram_alert_payload,
    parse_resolve_command,
    parse_slack_interaction,
    verify_slack_signature,
)
from sysadmin.clients.executor import SecureExecutor
from sysadmin.config import AppConfig
from sysadmin.plugins.base import DomainPlugin, IncidentEvent, PluginVerification
from sysadmin.services.audit_dataset import audit_to_dspy_examples, extract_verified_incidents
from sysadmin.services.chatops_service import ChatOpsManager
from sysadmin.services.incidents import query_incidents
from sysadmin.services.orchestrator import MultiDomainOrchestrator
from sysadmin.services.report import format_report, generate_report
from sysadmin.services.signatures import DiagnosisResult
from sysadmin.storage.audit import AuditLogger
from sysadmin.storage.forensics import ForensicCollector
from sysadmin.storage.state import StateStore


class _StubServicePlugin(DomainPlugin):
    name = "systemd"
    known_issues = "service_crash, service_config_error"
    remediation_tiers = ("service_restart",)
    allowed_action_names = ("service_restart",)

    def __init__(self, target: str = "nginx.service", auto_allowed: bool = True, verify_recovered: bool = True):
        self.target = target
        self.auto_allowed = auto_allowed
        self.verify_recovered = verify_recovered
        self.emitted = False

    def poll(self) -> list[IncidentEvent]:
        if self.emitted:
            return []
        self.emitted = True
        return [
            IncidentEvent(
                domain="systemd",
                target=self.target,
                metrics={"unit": self.target, "active_state": "failed"},
                recent_logs="nginx[512]: unknown directive 'bad_opt' in /etc/nginx/nginx.conf:14",
                auto_remediate_allowed=self.auto_allowed,
            )
        ]

    def verify(self, target: str) -> PluginVerification:
        return PluginVerification(recovered=self.verify_recovered, details={"unit": target, "active_state": "active"})

    def reset_target(self, target: str) -> None:
        pass


def _read_audit(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class TestPayloadsParsersAndSlackSignature:
    def test_telegram_and_slack_payloads_include_diagnosis_forensics_and_buttons(self):
        mgr = ChatOpsManager(telegram_bot_token="tok", telegram_chat_id="1001")
        ticket_ok = mgr.create_ticket(
            incident_id="inc-abc-1234",
            domain="systemd",
            target="nginx.service",
            diagnosis={"issue_detected": True, "issue_type": "service_config_error", "severity": "critical"},
            proposed_action="service_restart",
            reason="Config-Drift Gate blocked auto-restart",
            forensic_excerpt="[journal_tail] nginx: bad directive on line 14",
        )

        tg = build_telegram_alert_payload(ticket_ok, "1001", host="prod-web-01")
        assert tg["chat_id"] == "1001"
        assert "service_config_error" in tg["text"]
        assert "bad directive on line 14" in tg["text"]
        buttons = [btn["callback_data"] for row in tg["reply_markup"]["inline_keyboard"] for btn in row]
        assert buttons == [f"approve:{ticket_ok.token}", f"snooze:{ticket_ok.token}", f"resolve:{ticket_ok.token}"]

        slack = build_slack_alert_payload(ticket_ok, channel="#ops", host="prod-web-01")
        assert slack["channel"] == "#ops"
        action_block = next(b for b in slack["blocks"] if b["type"] == "actions")
        action_ids = [el["action_id"] for el in action_block["elements"]]
        assert action_ids == ["sysadmin_approve", "sysadmin_snooze", "sysadmin_resolve"]

        # Disallowed/cross-domain action (e.g. disk_data_growth -> None) omits Approve button
        ticket_no_approve = mgr.create_ticket(
            incident_id="inc-disk-999",
            domain="disk",
            target="/",
            diagnosis={"issue_detected": True, "issue_type": "disk_data_growth", "severity": "critical"},
            proposed_action="service_restart",  # cross-domain -> rejected!
            reason="Database growth requires human cleanup",
        )
        assert ticket_no_approve.proposed_action is None
        tg2 = build_telegram_alert_payload(ticket_no_approve, "1001")
        buttons2 = [btn["callback_data"] for row in tg2["reply_markup"]["inline_keyboard"] for btn in row]
        assert buttons2 == [f"snooze:{ticket_no_approve.token}", f"resolve:{ticket_no_approve.token}"]

    def test_slack_signature_verification_and_interaction_parser(self):
        secret = "test-signing-secret"
        now = 1_700_000_500.0
        ts = str(int(now - 30))
        body = json.dumps(
            {
                "type": "block_actions",
                "user": {"id": "U999"},
                "actions": [{"action_id": "sysadmin_approve", "value": "abcd1234ef"}],
            }
        )
        sig = "v0=" + hmac.new(secret.encode(), f"v0:{ts}:{body}".encode(), hashlib.sha256).hexdigest()

        assert verify_slack_signature(secret, ts, body, sig, now=now) is True
        assert verify_slack_signature(secret, ts, body + "x", sig, now=now) is False
        assert verify_slack_signature(secret, str(int(now - 600)), body, sig, now=now) is False

        op = parse_slack_interaction(body)
        assert op is not None
        assert op.verb == "approve"
        assert op.token == "abcd1234ef"
        assert op.actor == "slack:U999"

    def test_parse_resolve_command_extracts_reason_and_ground_truth_tags(self):
        parsed = parse_resolve_command(
            "/resolve abcd1234ef Fixed nginx upstream config issue_type=service_config_error severity=critical action=escalate"
        )
        assert parsed is not None
        token, reason, tags = parsed
        assert token == "abcd1234ef"
        assert reason == "Fixed nginx upstream config"
        assert tags == {
            "issue_type": "service_config_error",
            "severity": "critical",
            "action": "escalate",
        }
        assert parse_resolve_command("hello world") is None
        assert parse_resolve_command("/resolve ../bad reason") is None


class TestTwoWayTelegramAndOrchestratorHITL:
    def test_escalation_sends_interactive_telegram_and_approve_executes_verifies_and_clears_halt(self, tmp_path):
        audit_path = tmp_path / "audit.jsonl"
        state_path = tmp_path / "state.json"
        forensics_dir = tmp_path / "forensics"

        sent_calls: list[tuple[str, dict]] = []
        queued_updates: list[dict] = []

        def fake_http_post(url: str, payload: dict, _headers=None, _timeout=5.0):
            sent_calls.append((url, payload))
            if url.endswith("/sendMessage"):
                return 200, {"ok": True, "result": {"message_id": 77}}
            if url.endswith("/getUpdates"):
                batch = list(queued_updates)
                queued_updates.clear()
                return 200, {"ok": True, "result": batch}
            return 200, {"ok": True}

        clock = [1_700_000_000.0]
        audit = AuditLogger(str(audit_path), mode="enforce")
        exe = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"], automated=True)
        chatops = ChatOpsManager(
            telegram_bot_token="bot-secret",
            telegram_chat_id="55501",
            telegram_allowed_users=["9001"],
            clock=lambda: clock[0],
            http_post=fake_http_post,
        )
        plugin = _StubServicePlugin("nginx.service", auto_allowed=True, verify_recovered=True)
        orch = MultiDomainOrchestrator(
            plugins=[plugin],
            executor=exe,
            audit=audit,
            diagnoser=MagicMock(
                return_value=DiagnosisResult(
                    issue_detected=True, issue_type="service_config_error", severity="critical"
                )
            ),
            state_store=StateStore(state_path),
            forensics=ForensicCollector(forensics_dir, simulate=True),
            chatops=chatops,
            cooldown=0.0,
            post_reset_sleep=0.0,
            dry_run=False,
            clock=lambda: clock[0],
        )

        # 1. Escalation creates ticket, captures forensic excerpt, and dispatches Telegram buttons
        with patch("sysadmin.clients.notifier.EscalationNotifier.send_detailed") as mock_alert:
            mock_alert.return_value = SimpleNamespace(notified=False, webhook_notified=False, desktop_notified=False)
            orch.run_once()

        tickets = chatops.list_tickets(status="pending")
        assert len(tickets) == 1
        ticket = tickets[0]
        assert ticket.proposed_action == "service_restart"
        assert "Simulated forensic snapshot" in ticket.forensic_excerpt
        assert any(url.endswith("/sendMessage") for url, _ in sent_calls)

        # Verify unauthorized user clicking Approve is REJECTED
        clock[0] += 10.0
        queued_updates.append(
            {
                "update_id": 100,
                "callback_query": {
                    "id": "cb-unauth",
                    "from": {"id": 999999},
                    "message": {"message_id": 77, "chat": {"id": 55501}},
                    "data": f"approve:{ticket.token}",
                },
            }
        )
        outcomes_unauth = orch.poll_chatops()
        assert outcomes_unauth == []
        assert ticket.status == "pending"

        # 2. Authorized operator clicks Approve & Execute -> runs whitelisted restart, verifies, clears halt!
        clock[0] += 10.0
        queued_updates.append(
            {
                "update_id": 101,
                "callback_query": {
                    "id": "cb-auth-1",
                    "from": {"id": 9001},
                    "message": {"message_id": 77, "chat": {"id": 55501}},
                    "data": f"approve:{ticket.token}",
                },
            }
        )
        outcomes = orch.poll_chatops()
        assert len(outcomes) == 1
        assert outcomes[0].ok is True
        assert outcomes[0].executed is True
        assert outcomes[0].recovered is True
        assert ticket.status == "approved"
        assert orch._get_tracker("systemd", "nginx.service").halted is False

        # 3. Replay / double-click on same ticket is idempotently rejected (zero second execution!)
        queued_updates.append(
            {
                "update_id": 102,
                "callback_query": {
                    "id": "cb-replay",
                    "from": {"id": 9001},
                    "message": {"message_id": 77, "chat": {"id": 55501}},
                    "data": f"approve:{ticket.token}",
                },
            }
        )
        outcomes_replay = orch.poll_chatops()
        assert len(outcomes_replay) == 1
        assert outcomes_replay[0].ok is False
        assert "already approved" in outcomes_replay[0].message

        records = _read_audit(audit_path)
        assert len([r for r in records if r["event"] == "action"]) == 1
        hr = [r for r in records if r["event"] == "human_resolution"]
        assert len(hr) == 1
        assert hr[0]["resolution"] == "approved_and_executed"
        assert hr[0]["verified_action"] == "service_restart"
        assert hr[0]["recovered"] is True

    def test_snooze_1h_suppresses_reminders_and_is_excluded_from_dspy_training_dataset(self, tmp_path):
        audit_path = tmp_path / "audit.jsonl"
        state_path = tmp_path / "state.json"
        clock = [1_700_000_000.0]

        audit = AuditLogger(str(audit_path), mode="enforce")
        exe = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"], automated=True)
        chatops = ChatOpsManager(
            slack_webhook_url="https://hooks.slack.com/services/T/B/X",
            snooze_seconds=3600.0,
            clock=lambda: clock[0],
            http_post=lambda *_a, **_kw: (200, {"ok": True}),
        )
        plugin = _StubServicePlugin("nginx.service", auto_allowed=True)
        orch = MultiDomainOrchestrator(
            plugins=[plugin],
            executor=exe,
            audit=audit,
            diagnoser=MagicMock(
                return_value=DiagnosisResult(
                    issue_detected=True, issue_type="service_config_error", severity="critical"
                )
            ),
            state_store=StateStore(state_path),
            chatops=chatops,
            cooldown=0.0,
            escalation_cooldown=1800.0,
            post_reset_sleep=0.0,
            dry_run=False,
            clock=lambda: clock[0],
        )

        with patch("sysadmin.clients.notifier.EscalationNotifier.send_detailed") as mock_alert:
            mock_alert.return_value = SimpleNamespace(notified=True, webhook_notified=True, desktop_notified=False)
            orch.run_once()

        ticket = chatops.list_tickets(status="pending")[0]
        # Operator clicks Snooze 1h on Slack
        clock[0] += 60.0
        slack_op = parse_slack_interaction(
            {
                "user": {"id": "U_OPS"},
                "actions": [{"action_id": "sysadmin_snooze", "value": ticket.token}],
            }
        )
        assert slack_op is not None
        outcome = orch.process_chatops_action(slack_op)
        assert outcome.ok is True
        assert ticket.status == "snoozed"

        # 40 minutes later (past normal 30m reminder, still inside 1h snooze) -> no reminder due
        tracker = orch._get_tracker("systemd", "nginx.service")
        assert tracker.should_remind(clock[0] + 2400.0) is False
        assert tracker.should_remind(clock[0] + 3601.0) is True

        # Snooze is NOT treated as verified ground truth by audit_dataset.py
        assert extract_verified_incidents(audit_path, only_recovered=True) == []

    def test_manual_resolution_feeds_verified_human_labels_into_audit_dataset_and_dspy(self, tmp_path):
        audit_path = tmp_path / "audit.jsonl"
        state_path = tmp_path / "state.json"
        clock = [1_700_000_000.0]

        queued_updates: list[dict] = []

        def fake_http_post(url: str, _payload: dict, _headers=None, _timeout=5.0):
            if url.endswith("/getUpdates"):
                batch = list(queued_updates)
                queued_updates.clear()
                return 200, {"ok": True, "result": batch}
            return 200, {"ok": True, "result": {"message_id": 88}}

        audit = AuditLogger(str(audit_path), mode="enforce", simulated=False)
        exe = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"], automated=True)
        chatops = ChatOpsManager(
            telegram_bot_token="tok",
            telegram_chat_id="55501",
            clock=lambda: clock[0],
            http_post=fake_http_post,
        )
        # LLM originally misclassified an unlisted service crash as service_crash instead of service_config_error
        plugin = _StubServicePlugin("sshd.service", auto_allowed=False)
        orch = MultiDomainOrchestrator(
            plugins=[plugin],
            executor=exe,
            audit=audit,
            diagnoser=MagicMock(
                return_value=DiagnosisResult(issue_detected=True, issue_type="service_crash", severity="warning")
            ),
            state_store=StateStore(state_path),
            chatops=chatops,
            cooldown=0.0,
            post_reset_sleep=0.0,
            dry_run=False,
            clock=lambda: clock[0],
        )

        with patch("sysadmin.clients.notifier.EscalationNotifier.send_detailed") as mock_alert:
            mock_alert.return_value = SimpleNamespace(notified=False, webhook_notified=False, desktop_notified=False)
            orch.run_once()

        ticket = chatops.list_tickets(status="pending")[0]
        assert ticket.proposed_action is None  # Unlisted service cannot be approved for sudo

        # Operator resolves manually via Telegram `/resolve <token> <reason> issue_type=... severity=...`
        clock[0] += 120.0
        queued_updates.append(
            {
                "update_id": 200,
                "message": {
                    "from": {"id": 9001},
                    "chat": {"id": 55501},
                    "text": (
                        f"/resolve {ticket.token} Fixed typo in /etc/ssh/sshd_config "
                        "issue_type=service_config_error severity=critical action=escalate"
                    ),
                },
            }
        )
        outcomes = orch.poll_chatops()
        assert len(outcomes) == 1
        assert outcomes[0].ok is True
        assert orch._get_tracker("systemd", "sshd.service").halted is False

        # Verify audit_dataset.py extracts clean human-corrected ground truth for DSPy optimization
        extracted = extract_verified_incidents(audit_path, only_recovered=True)
        assert len(extracted) == 1
        inc = extracted[0]
        assert inc["human_verified"] is True
        assert inc["diagnosis"]["issue_type"] == "service_config_error"
        assert inc["diagnosis"]["severity"] == "critical"
        assert inc["expected_action"] == "escalate"
        assert "sshd_config" in inc["resolution_reason"]

        dspy_examples = audit_to_dspy_examples(audit_path, target="incident", only_recovered=True)
        assert len(dspy_examples) == 1
        assert dspy_examples[0].diagnosis.issue_type == "service_config_error"
        assert dspy_examples[0].expected_action == "escalate"

        # Verify report.py & incidents.py reflect human_resolution cleanly
        rep = generate_report(audit_path, days=0)
        assert rep["human_resolutions"] == 1
        assert "Human resolutions: 1" in format_report(rep)

        inc_q = query_incidents(audit_path, days=0, event="human_resolution")
        assert inc_q["returned"] == 1
        assert inc_q["incidents"][0]["timeline"][-1]["verified_issue_type"] == "service_config_error"

    def test_shadow_mode_approval_never_runs_sudo(self, tmp_path):
        audit_path = tmp_path / "shadow.jsonl"
        audit = AuditLogger(str(audit_path), mode="shadow")
        exe = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"], automated=True)
        chatops = ChatOpsManager(telegram_bot_token="tok", telegram_chat_id="55501", shadow=True)
        ticket = chatops.create_ticket(
            incident_id="inc-shadow-1",
            domain="systemd",
            target="nginx.service",
            diagnosis={"issue_detected": True, "issue_type": "service_crash", "severity": "critical"},
            proposed_action="service_restart",
            reason="shadow escalation",
        )
        orch = MultiDomainOrchestrator(
            plugins=[_StubServicePlugin("nginx.service")],
            executor=exe,
            audit=audit,
            diagnoser=MagicMock(),
            shadow=True,
            chatops=chatops,
        )
        op = parse_slack_interaction(
            {"user": {"id": "U1"}, "actions": [{"action_id": "sysadmin_approve", "value": ticket.token}]}
        )
        assert op is not None
        with patch.object(exe, "execute_detailed") as mock_exec:
            outcome = orch.process_chatops_action(op)
        mock_exec.assert_not_called()
        assert outcome.ok is True
        assert outcome.executed is False
        records = _read_audit(audit_path)
        assert any(r["event"] == "shadow_action" and r["would_execute"] == "service_restart" for r in records)


class TestCliResolveAndConfigChatOps:
    def test_cli_resolve_by_incident_id_records_ground_truth_and_clears_halt(self, tmp_path, capsys):
        audit_path = tmp_path / "audit.jsonl"
        state_path = tmp_path / "state.json"

        audit = AuditLogger(str(audit_path), mode="enforce", simulated=False)
        audit.log_decision(
            diag={"issue_detected": True, "issue_type": "disk_journal_bloat", "severity": "warning"},
            decision={"action": "escalate", "confidence": 0.9},
            reason="Disk full",
            metrics={"mount": "/", "space_pct": 94.0, "inode_pct": 12.0},
            recent_logs="du: /var/lib/postgresql 40G",
            domain="disk",
            target="/",
            incident_id="inc-disk-cli-1",
        )
        store = StateStore(state_path)
        store.save(
            {
                "active_plugins": ["disk"],
                "mode": "enforce",
                "targets": {
                    "disk:/": {
                        "domain": "disk",
                        "target": "/",
                        "halted": True,
                        "halt_reason": "Disk full",
                        "halted_at": 100.0,
                        "escalated_until": 2000.0,
                        "reminder_count": 0,
                        "attempts": [],
                    }
                },
            }
        )

        with patch.object(
            sys,
            "argv",
            [
                "sysadmin",
                "resolve",
                "inc-disk-cli-1",
                "--reason",
                "Archived old PostgreSQL WAL segments manually",
                "--issue-type",
                "disk_data_growth",
                "--severity",
                "critical",
                "--action",
                "escalate",
                "--audit-path",
                str(audit_path),
                "--state-path",
                str(state_path),
            ],
        ):
            cli.main()

        out = capsys.readouterr().out
        assert "halt_cleared=True" in out
        assert store.load()["targets"]["disk:/"]["halted"] is False

        extracted = extract_verified_incidents(audit_path, only_recovered=True)
        assert len(extracted) == 1
        assert extracted[0]["diagnosis"]["issue_type"] == "disk_data_growth"
        assert extracted[0]["diagnosis"]["severity"] == "critical"
        assert extracted[0]["human_verified"] is True

        # Invalid issue_type exits cleanly with code 2
        with (
            patch.object(
                sys,
                "argv",
                [
                    "sysadmin",
                    "resolve",
                    "inc-disk-cli-1",
                    "--reason",
                    "bad label",
                    "--issue-type",
                    "not_a_real_issue",
                    "--audit-path",
                    str(audit_path),
                    "--state-path",
                    str(state_path),
                ],
            ),
            pytest.raises(SystemExit) as exc,
        ):
            cli.main()
        assert exc.value.code == 2

    def test_app_config_loads_chatops_env_and_cli_overrides(self, tmp_path):
        env_file = tmp_path / "chatops.env"
        env_file.write_text(
            "SYSADMIN_TELEGRAM_BOT_TOKEN=env-tok\n"
            "SYSADMIN_TELEGRAM_CHAT_ID=-10012345\n"
            "SYSADMIN_TELEGRAM_ALLOWED_USERS=111,222\n"
            "SYSADMIN_SLACK_WEBHOOK_URL=https://hooks.slack.com/services/A/B/C\n"
            "SYSADMIN_CHATOPS_SNOOZE_SECONDS=1800\n",
            encoding="utf-8",
        )
        cfg = AppConfig.load(env_path=env_file, environ={})
        assert cfg.telegram_bot_token == "env-tok"
        assert cfg.telegram_chat_id == "-10012345"
        assert cfg.telegram_allowed_users == ["111", "222"]
        assert cfg.slack_webhook_url == "https://hooks.slack.com/services/A/B/C"
        assert cfg.chatops_snooze_seconds == 1800.0
