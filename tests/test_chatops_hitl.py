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

        # Default Slack payload is one-way (zero interactive actions blocks + CLI resolve hint)
        slack_default = build_slack_alert_payload(ticket_ok, channel="#ops", host="prod-web-01")
        assert slack_default["channel"] == "#ops"
        assert not any(b["type"] == "actions" for b in slack_default["blocks"])
        assert any(
            f"sysadmin resolve {ticket_ok.token} --reason" in str(b.get("text", {}).get("text", ""))
            for b in slack_default["blocks"]
        )

        # Opt-in include_actions=True preserves Block Kit interactive buttons
        slack = build_slack_alert_payload(
            ticket_ok,
            channel="#ops",
            host="prod-web-01",
            include_actions=True,
        )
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

    def test_slack_signature_verification_hashes_raw_bytes_and_rejects_non_finite_timestamp(self):
        secret = "test-signing-secret"
        now = 1_700_000_500.0
        ts = str(int(now - 10))
        raw_bytes = b'{"payload":"\x80\xff"}'
        basestring = f"v0:{ts}:".encode() + raw_bytes
        sig = "v0=" + hmac.new(secret.encode("utf-8"), basestring, hashlib.sha256).hexdigest()

        assert verify_slack_signature(secret, ts, raw_bytes, sig, now=now) is True
        assert verify_slack_signature(secret, ts, raw_bytes + b"!", sig, now=now) is False
        for bad_ts in ("nan", "NaN", "inf", "-inf"):
            assert verify_slack_signature(secret, bad_ts, raw_bytes, sig, now=now) is False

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


class TestPhase2ChatOpsAndResolutionResilience:
    def test_format_forensic_excerpt_preserves_leading_probes_and_sanitizes_before_truncation(self):
        from sysadmin.clients.chatops.models import format_forensic_excerpt

        snap = {
            "probes": {
                "a_first_probe": "\x1b[31mCRITICAL_HEAD_SIGNAL\x1b[0m " + ("A" * 220),
                "b_second_probe": "B" * 240,
            },
            "recent_logs": "<<<BEGIN_UNTRUSTED_SYSTEM_LOGS>>> " + ("L" * 280),
        }
        excerpt = format_forensic_excerpt(snap, max_chars=260)
        assert len(excerpt) <= 260
        assert "[a_first_probe] CRITICAL_HEAD_SIGNAL" in excerpt
        assert "\x1b[" not in excerpt

    def test_chatops_ticket_from_dict_guards_null_strings_and_corrupt_types(self):
        from sysadmin.clients.chatops.models import ChatOpsTicket

        t = ChatOpsTicket.from_dict(
            {
                "token": None,
                "incident_id": None,
                "domain": None,
                "target": None,
                "diagnosis": "not-a-dict",
                "reason": None,
                "status": None,
                "created_at": "bad-float",
                "expires_at": float("inf"),
                "resolved_at": "oops",
                "telegram_message_id": "bad-int",
            }
        )
        assert t.token == ""
        assert t.incident_id == ""
        assert t.diagnosis == {}
        assert t.status == "pending"
        assert t.created_at == 0.0
        assert t.expires_at == 0.0
        assert t.resolved_at is None
        assert t.telegram_message_id is None

    def test_telegram_poll_updates_is_noop_in_shadow_mode(self):
        from sysadmin.clients.chatops.telegram_client import TelegramClient

        called = False

        def fail_http(*_args, **_kwargs):
            nonlocal called
            called = True
            return 200, {"ok": True, "result": []}

        client = TelegramClient(
            bot_token="tok",
            chat_id="55501",
            shadow=True,
            http_post=fail_http,
        )
        assert client.poll_updates() == []
        assert called is False

    def test_telegram_and_slack_clients_redact_exception_secrets_and_controls(self, caplog):
        import logging

        from sysadmin.clients.chatops.models import ChatOpsTicket
        from sysadmin.clients.chatops.slack_client import SlackClient
        from sysadmin.clients.chatops.telegram_client import TelegramClient

        tg_token = "123456789:TG_SUPER_SECRET_TOKEN"
        slack_token = "xoxb-SLACK_SUPER_SECRET_TOKEN"
        slack_hook = "https://hooks.slack.com/services/T99/B88/HOOK_SECRET_VALUE"

        def raising_tg_post(url, _payload, _headers=None, _timeout=5.0):
            raise RuntimeError(f"boom calling {url} token={tg_token}\x1b[31m")

        def raising_slack_api_post(url, _payload, _headers=None, _timeout=5.0):
            raise RuntimeError(f"boom calling {url} bearer={slack_token}\x1b[31m")

        def raising_slack_hook_post(url, _payload, _headers=None, _timeout=5.0):
            raise RuntimeError(f"boom calling {url}?retry=1\x1b[31m")

        ticket = ChatOpsTicket(
            token="tok_redact_1",
            incident_id="inc-redact-1",
            domain="systemd",
            target="nginx.service",
            diagnosis={"issue_detected": True, "issue_type": "service_crash", "severity": "critical"},
            proposed_action="service_restart",
            reason="crashed",
        )

        tg = TelegramClient(bot_token=tg_token, chat_id="55501", http_post=raising_tg_post)
        slack_api = SlackClient(bot_token=slack_token, channel="C123", http_post=raising_slack_api_post)
        slack_webhook = SlackClient(webhook_url=slack_hook, http_post=raising_slack_hook_post)

        with caplog.at_level(logging.DEBUG):
            assert tg.send_alert(ticket) is False
            tg.answer_callback("cb-1", "ok")
            tg.send_reply("hello")
            assert tg.poll_updates() == []
            assert slack_api.send_alert(ticket) is False
            assert slack_webhook.send_alert(ticket) is False

        joined = "\n".join(caplog.messages)
        for secret in (tg_token, slack_token, "HOOK_SECRET_VALUE", "retry=1"):
            assert secret not in joined
        assert "https://api.telegram.org/<redacted>" in joined
        assert "https://slack.com/<redacted>" in joined
        assert "https://hooks.slack.com/<redacted>" in joined
        assert "RuntimeError" in joined
        assert all(not any(ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F for ch in m) for m in caplog.messages)

    def test_approve_execution_failure_logs_failed_resolution_and_returns_ok_false(self, tmp_path):
        from sysadmin.clients.chatops.models import OperatorAction

        audit_path = tmp_path / "audit.jsonl"
        audit = AuditLogger(str(audit_path), mode="enforce")
        mgr = ChatOpsManager(telegram_bot_token="tok", telegram_chat_id="55501", dry_run=True)
        ticket = mgr.create_ticket(
            incident_id="inc-exec-fail",
            domain="systemd",
            target="nginx.service",
            diagnosis={"issue_detected": True, "issue_type": "service_crash", "severity": "critical"},
            proposed_action="service_restart",
            reason="crashed",
        )
        op = OperatorAction(verb="approve", token=ticket.token, actor="telegram:1")
        outcome = mgr.apply_operator_action(
            op,
            on_approve=lambda _t: (False, False),
            on_snooze=lambda _t, _s: None,
            on_resolve=lambda _t, _r: None,
            audit=audit,
        )
        assert outcome.ok is False
        assert outcome.executed is False
        assert outcome.recovered is False
        assert "Failed to execute" in outcome.message
        recs = _read_audit(audit_path)
        hr = [r for r in recs if r["event"] == "human_resolution"]
        assert len(hr) == 1
        assert hr[0]["resolution"] == "approved_execution_failed"

    def test_resolve_catches_invalid_labels_and_enrichment_preserves_original_reason_and_actor(self, tmp_path):
        from sysadmin.clients.chatops.models import OperatorAction

        audit_path = tmp_path / "audit.jsonl"
        audit = AuditLogger(str(audit_path), mode="enforce")
        clock = [1_700_000_000.0]
        mgr = ChatOpsManager(
            telegram_bot_token="tok",
            telegram_chat_id="55501",
            dry_run=True,
            clock=lambda: clock[0],
        )
        ticket = mgr.create_ticket(
            incident_id="inc-enrich-1",
            domain="systemd",
            target="nginx.service",
            diagnosis={"issue_detected": True, "issue_type": "service_crash", "severity": "critical"},
            proposed_action="service_restart",
            reason="crashed",
        )

        # Invalid Slack label returns ChatOpsOutcome(ok=False) instead of raising ValueError
        bad_op = OperatorAction(
            verb="resolve",
            token=ticket.token,
            actor="slack:U1",
            reason="fixed",
            verified_issue_type="totally_bogus_issue",
        )
        bad_out = mgr.apply_operator_action(
            bad_op,
            on_approve=lambda _t: (False, False),
            on_snooze=lambda _t, _s: None,
            on_resolve=lambda _t, _r: None,
            audit=audit,
        )
        assert bad_out.ok is False
        assert "Invalid label in resolution" in bad_out.message
        assert ticket.status == "pending"

        # Initial resolve with explicit reason & actor
        ok_out = mgr.apply_operator_action(
            OperatorAction(verb="resolve", token=ticket.token, actor="slack:U_ORIG", reason="Rebuilt nginx.conf"),
            on_approve=lambda _t: (False, False),
            on_snooze=lambda _t, _s: None,
            on_resolve=lambda _t, _r: None,
            audit=audit,
        )
        assert ok_out.ok is True
        orig_ts = ticket.resolved_at
        assert ticket.resolution_reason == "Rebuilt nginx.conf"
        assert ticket.resolved_by == "slack:U_ORIG"

        # Enrichment without reason preserves original reason, resolved_by, and resolved_at
        clock[0] += 300.0
        enrich_out = mgr.apply_operator_action(
            OperatorAction(
                verb="resolve",
                token=ticket.token,
                actor="telegram:U_SECOND",
                reason="",
                verified_issue_type="service_config_error",
            ),
            on_approve=lambda _t: (False, False),
            on_snooze=lambda _t, _s: None,
            on_resolve=lambda _t, _r: None,
            audit=audit,
        )
        assert enrich_out.ok is True
        assert ticket.resolution_reason == "Rebuilt nginx.conf"
        assert ticket.resolved_by == "slack:U_ORIG"
        assert ticket.resolved_at == orig_ts
        assert ticket.verified_issue_type == "service_config_error"

    def test_manual_resolution_preserves_concurrent_state_updates_and_raises_dedicated_not_found(self, tmp_path):
        from sysadmin.services.resolution_service import (
            ResolutionNotFoundError,
            resolve_incident_manually,
        )

        audit_path = tmp_path / "audit.jsonl"
        state_path = tmp_path / "state.json"
        store = StateStore(state_path)
        mgr = ChatOpsManager(telegram_bot_token="tok", telegram_chat_id="55501")
        ticket = mgr.create_ticket(
            incident_id="inc-conc-1",
            domain="systemd",
            target="nginx.service",
            diagnosis={"issue_detected": True, "issue_type": "service_crash", "severity": "critical"},
            proposed_action="service_restart",
            reason="crashed",
        )
        store.save(
            {
                "active_plugins": ["systemd"],
                "mode": "enforce",
                "targets": {
                    "systemd:nginx.service": {"halted": True, "halt_reason": "exhausted", "attempts": []},
                },
                "chatops": mgr.to_state_dict(),
            }
        )

        # Simulate concurrent daemon writing a new target and advancing telegram_offset during audit write
        orig_log_hr = AuditLogger.log_human_resolution

        def racing_log_hr(self, *args, **kwargs):
            orig_log_hr(self, *args, **kwargs)
            s = store.load()
            s["targets"]["disk:/"] = {"halted": True, "halt_reason": "full", "attempts": []}
            s["chatops"]["telegram_offset"] = 999
            s["chatops"]["tickets"]["other12345"] = {"token": "other12345", "incident_id": "inc-other"}
            store.save(s)

        with patch.object(AuditLogger, "log_human_resolution", racing_log_hr):
            res = resolve_incident_manually(
                ref=ticket.token,
                reason="Fixed manually",
                actor="ops",
                audit_path=audit_path,
                state_path=state_path,
            )

        assert res.halt_cleared is True
        final_state = store.load()
        assert final_state["targets"]["systemd:nginx.service"]["halted"] is False
        assert final_state["targets"]["disk:/"]["halted"] is True
        assert final_state["chatops"]["telegram_offset"] == 999
        assert "other12345" in final_state["chatops"]["tickets"]
        assert final_state["chatops"]["tickets"][ticket.token]["status"] == "resolved"

        with pytest.raises(ResolutionNotFoundError):
            resolve_incident_manually(
                ref="nonexistent-inc-id",
                reason="n/a",
                actor="ops",
                audit_path=audit_path,
                state_path=state_path,
            )


class TestPhase3And4ChatOpsPollAndPublicHelpers:
    def test_poll_isolates_per_action_failures_and_persists_once_including_offset_updates(self, tmp_path):
        audit_path = tmp_path / "audit.jsonl"
        state_path = tmp_path / "state.json"
        audit = AuditLogger(str(audit_path), mode="enforce")
        exe = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"], automated=True)

        queued_updates: list[dict] = []

        def fake_http_post(url: str, _payload: dict, _headers=None, _timeout=5.0):
            if url.endswith("/getUpdates"):
                batch = list(queued_updates)
                queued_updates.clear()
                return 200, {"ok": True, "result": batch}
            return 200, {"ok": True, "result": {"message_id": 1}}

        chatops = ChatOpsManager(
            telegram_bot_token="tok",
            telegram_chat_id="55501",
            http_post=fake_http_post,
        )
        t1 = chatops.create_ticket(
            incident_id="inc-poll-1",
            domain="systemd",
            target="nginx.service",
            diagnosis={"issue_detected": True, "issue_type": "service_crash", "severity": "critical"},
            proposed_action="service_restart",
            reason="crashed 1",
        )
        t2 = chatops.create_ticket(
            incident_id="inc-poll-2",
            domain="systemd",
            target="nginx.service",
            diagnosis={"issue_detected": True, "issue_type": "service_crash", "severity": "critical"},
            proposed_action="service_restart",
            reason="crashed 2",
        )
        orch = MultiDomainOrchestrator(
            plugins=[_StubServicePlugin("nginx.service", auto_allowed=True)],
            executor=exe,
            audit=audit,
            diagnoser=MagicMock(),
            state_store=StateStore(state_path),
            chatops=chatops,
            cooldown=0.0,
            post_reset_sleep=0.0,
            dry_run=False,
        )

        queued_updates.extend(
            [
                {
                    "update_id": 501,
                    "callback_query": {
                        "id": "cb-1",
                        "from": {"id": 9001},
                        "message": {"message_id": 10, "chat": {"id": 55501}},
                        "data": f"snooze:{t1.token}",
                    },
                },
                {
                    "update_id": 502,
                    "callback_query": {
                        "id": "cb-2",
                        "from": {"id": 9001},
                        "message": {"message_id": 11, "chat": {"id": 55501}},
                        "data": f"snooze:{t2.token}",
                    },
                },
            ]
        )

        orig_apply = chatops.apply_operator_action

        def flaky_apply(op, **kwargs):
            if op.token == t1.token:
                raise RuntimeError("transient handler crash")
            return orig_apply(op, **kwargs)

        with (
            patch.object(chatops, "apply_operator_action", side_effect=flaky_apply),
            patch.object(orch._state_coordinator, "persist", wraps=orch._state_coordinator.persist) as mock_persist,
        ):
            outcomes = orch.poll_chatops()

        assert len(outcomes) == 1
        assert outcomes[0].token == t2.token
        assert outcomes[0].ok is True
        assert mock_persist.call_count == 1
        assert StateStore(state_path).load()["chatops"]["telegram_offset"] == 503

        # Non-action update that advances Telegram offset still persists once
        queued_updates.append({"update_id": 505, "message": {"from": {"id": 9001}, "chat": {"id": 55501}, "text": "hi"}})
        with patch.object(orch._state_coordinator, "persist", wraps=orch._state_coordinator.persist) as mock_persist2:
            assert orch.poll_chatops() == []
        assert mock_persist2.call_count == 1
        assert StateStore(state_path).load()["chatops"]["telegram_offset"] == 506

    def test_public_chatops_token_and_action_validators(self):
        from sysadmin.clients.chatops import is_approvable_action, is_valid_token

        assert is_valid_token("abcd1234") is True
        assert is_valid_token("abcd1234\n") is False
        assert is_valid_token("ab") is False
        assert is_approvable_action("systemd", "service_restart") is True
        assert is_approvable_action("systemd", "service_reload") is False
        assert is_approvable_action("disk", "service_restart") is False
        assert is_approvable_action("systemd", "escalate") is False

    def test_daemon_persist_and_poll_preserve_external_cli_resolution_and_monotonic_offset(self, tmp_path):
        from sysadmin.services.resolution_service import resolve_incident_manually

        audit_path = tmp_path / "audit.jsonl"
        state_path = tmp_path / "state.json"
        store = StateStore(state_path)
        audit = AuditLogger(str(audit_path), mode="enforce")
        exe = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"], automated=True)

        queued_updates: list[dict] = []

        def fake_http_post(url: str, _payload: dict, _headers=None, _timeout=5.0):
            if url.endswith("/getUpdates"):
                batch = list(queued_updates)
                queued_updates.clear()
                return 200, {"ok": True, "result": batch}
            return 200, {"ok": True, "result": {"message_id": 77}}

        chatops = ChatOpsManager(
            telegram_bot_token="tok",
            telegram_chat_id="55501",
            http_post=fake_http_post,
        )
        ticket = chatops.create_ticket(
            incident_id="inc-sync-1",
            domain="systemd",
            target="nginx.service",
            diagnosis={"issue_detected": True, "issue_type": "service_crash", "severity": "critical"},
            proposed_action="service_restart",
            reason="crashed",
        )
        ticket.record_telegram_message(77)

        orch = MultiDomainOrchestrator(
            plugins=[_StubServicePlugin("nginx.service", auto_allowed=True)],
            executor=exe,
            audit=audit,
            diagnoser=MagicMock(),
            state_store=store,
            chatops=chatops,
            cooldown=0.0,
            post_reset_sleep=0.0,
            dry_run=False,
        )
        # Seed a halted target in state so CLI resolution clears it too
        orch._state_coordinator.get_tracker("systemd", "nginx.service").mark_escalated(100.0, reason="halted")
        orch._state_coordinator.persist(100.0)

        # External CLI resolves the ticket and advances offset on disk
        res = resolve_incident_manually(
            ref=ticket.token,
            reason="Fixed nginx upstream",
            actor="ops",
            audit_path=audit_path,
            state_path=state_path,
            issue_type="service_config_error",
        )
        assert res.halt_cleared is True
        disk_state = store.load()
        disk_state["chatops"]["telegram_offset"] = 900
        store.save(disk_state)

        # Daemon persists unrelated state: must NOT revert CLI resolution or regress telegram_offset
        orch._state_coordinator.persist(200.0)
        after_persist = store.load()
        assert after_persist["chatops"]["telegram_offset"] == 900
        assert after_persist["chatops"]["tickets"][ticket.token]["status"] == "resolved"
        assert after_persist["chatops"]["tickets"][ticket.token]["verified_issue_type"] == "service_config_error"
        assert after_persist["chatops"]["tickets"][ticket.token]["telegram_message_id"] == 77
        assert chatops.get_ticket(ticket.token).status == "resolved"

        # A stale Telegram Approve click must now be rejected as already resolved
        queued_updates.append(
            {
                "update_id": 901,
                "callback_query": {
                    "id": "cb-stale",
                    "from": {"id": 9001},
                    "message": {"message_id": 77, "chat": {"id": 55501}},
                    "data": f"approve:{ticket.token}",
                },
            }
        )
        outcomes = orch.poll_chatops()
        assert len(outcomes) == 1
        assert outcomes[0].ok is False
        assert "already resolved" in outcomes[0].message

        # Even BEFORE any daemon persist(), poll_chatops() must sync external CLI resolution first
        t2 = chatops.create_ticket(
            incident_id="inc-sync-2",
            domain="systemd",
            target="nginx.service",
            diagnosis={"issue_detected": True, "issue_type": "service_crash", "severity": "critical"},
            proposed_action="service_restart",
            reason="crashed again",
        )
        orch._state_coordinator.persist(300.0)
        resolve_incident_manually(
            ref=t2.token,
            reason="Resolved before next poll",
            actor="ops",
            audit_path=audit_path,
            state_path=state_path,
        )
        assert chatops.get_ticket(t2.token).status == "pending"  # Daemon has not persisted yet
        queued_updates.append(
            {
                "update_id": 902,
                "callback_query": {
                    "id": "cb-stale-before-persist",
                    "from": {"id": 9001},
                    "message": {"message_id": 78, "chat": {"id": 55501}},
                    "data": f"approve:{t2.token}",
                },
            }
        )
        outcomes2 = orch.poll_chatops()
        assert len(outcomes2) == 1
        assert outcomes2[0].ok is False
        assert "already resolved" in outcomes2[0].message
        assert chatops.get_ticket(t2.token).status == "resolved"

    def test_resolve_incident_manually_preserves_concurrent_ticket_metadata_updates(self, tmp_path):
        from sysadmin.services.resolution_service import resolve_incident_manually

        audit_path = tmp_path / "audit.jsonl"
        state_path = tmp_path / "state.json"
        store = StateStore(state_path)
        mgr = ChatOpsManager(telegram_bot_token="tok", telegram_chat_id="55501")
        ticket = mgr.create_ticket(
            incident_id="inc-meta-race",
            domain="systemd",
            target="nginx.service",
            diagnosis={"issue_detected": True, "issue_type": "service_crash", "severity": "critical"},
            proposed_action="service_restart",
            reason="crashed",
        )
        store.save(
            {
                "active_plugins": ["systemd"],
                "mode": "enforce",
                "targets": {"systemd:nginx.service": {"halted": True, "halt_reason": "exhausted", "attempts": []}},
                "chatops": mgr.to_state_dict(),
            }
        )

        orig_log_hr = AuditLogger.log_human_resolution

        def racing_update_same_ticket(self, *args, **kwargs):
            orig_log_hr(self, *args, **kwargs)
            s = store.load()
            t_dict = s["chatops"]["tickets"][ticket.token]
            t_dict["telegram_message_id"] = 4242
            t_dict["slack_ts"] = "1700000000.000100"
            t_dict["verified_severity"] = "critical"
            store.save(s)

        with patch.object(AuditLogger, "log_human_resolution", racing_update_same_ticket):
            res = resolve_incident_manually(
                ref=ticket.token,
                reason="Repaired nginx config",
                actor="ops",
                audit_path=audit_path,
                state_path=state_path,
                issue_type="service_config_error",
            )

        assert res.halt_cleared is True
        saved_ticket = store.load()["chatops"]["tickets"][ticket.token]
        assert saved_ticket["status"] == "resolved"
        assert saved_ticket["verified_issue_type"] == "service_config_error"
        assert saved_ticket["verified_severity"] == "critical"
        assert saved_ticket["telegram_message_id"] == 4242
        assert saved_ticket["slack_ts"] == "1700000000.000100"

    def test_chatops_offset_parsing_handles_non_finite_bool_negative_and_fractional_values(self, tmp_path):
        mgr = ChatOpsManager(telegram_bot_token="tok", telegram_chat_id="55501")
        mgr.telegram_client.offset = 100

        for bad in (float("inf"), float("-inf"), float("nan"), True, False, -5, 10.9, "9" * 5000, None, "bad"):
            mgr.merge_from_disk({"telegram_offset": bad, "tickets": {}})
            assert mgr.telegram_client.offset == 100

        mgr.merge_from_disk({"telegram_offset": 120.0, "tickets": {}})
        assert mgr.telegram_client.offset == 120
        mgr.merge_from_disk({"telegram_offset": "150", "tickets": {}})
        assert mgr.telegram_client.offset == 150
        mgr.merge_from_disk({"telegram_offset": 50, "tickets": {}})
        assert mgr.telegram_client.offset == 150

        for bad in (float("inf"), float("-inf"), float("nan"), True, False, -5, 10.9, "9" * 5000, None, "bad"):
            mgr.load_state_dict({"telegram_offset": bad, "tickets": {}})
            assert mgr.telegram_client.offset == 0

        mgr.load_state_dict({"telegram_offset": "42", "tickets": {}})
        assert mgr.telegram_client.offset == 42
        mgr.load_state_dict({"telegram_offset": 12.0, "tickets": {}})
        assert mgr.telegram_client.offset == 12

        # End-to-end raw JSON containing Infinity literal via StateStore.load()
        state_path = tmp_path / "state.json"
        state_path.write_text('{"chatops": {"telegram_offset": Infinity, "tickets": {}}}', encoding="utf-8")
        loaded = StateStore(state_path).load()
        mgr.merge_from_disk(loaded.get("chatops"))
        assert mgr.telegram_client.offset == 12
        mgr.load_state_dict(loaded.get("chatops"))
        assert mgr.telegram_client.offset == 0

    def test_merge_ticket_pair_lets_external_resolved_supersede_approved_with_metadata_backfill(self):
        from sysadmin.clients.chatops.models import ChatOpsTicket

        mem_approved = ChatOpsTicket(
            token="tok_appr_1",
            incident_id="inc-appr-1",
            domain="systemd",
            target="nginx.service",
            diagnosis={"issue_detected": True, "issue_type": "service_crash", "severity": "critical"},
            proposed_action="service_restart",
            reason="crashed",
            status="approved",
            created_at=10.0,
            expires_at=500.0,
            resolved_at=100.0,
            resolved_by="telegram:9001",
            resolution_reason="Approved restart",
            verified_action="service_restart",
            recovered=False,
            telegram_message_id=77,
            slack_ts="1700000000.100",
        )
        disk_resolved_no_action = ChatOpsTicket(
            token="tok_appr_1",
            incident_id="inc-appr-1",
            domain="systemd",
            target="nginx.service",
            diagnosis={"issue_detected": True, "issue_type": "service_crash", "severity": "critical"},
            proposed_action="service_restart",
            reason="crashed",
            status="resolved",
            created_at=10.0,
            expires_at=500.0,
            resolved_at=None,
            resolved_by="cli:ops",
            resolution_reason="Fixed upstream config",
            verified_issue_type="service_config_error",
            verified_severity="high",
            verified_action=None,
            recovered=True,
        )

        merged = ChatOpsManager._merge_ticket_pair(mem_approved, disk_resolved_no_action)
        assert merged.status == "resolved"
        assert merged.resolved_by == "cli:ops"
        assert merged.verified_issue_type == "service_config_error"
        assert merged.verified_severity == "high"
        assert merged.verified_action == "service_restart"
        assert merged.resolved_at == 100.0
        assert merged.telegram_message_id == 77
        assert merged.slack_ts == "1700000000.100"

        # Explicit CLI verified_action must win over in-memory approved action
        mem_approved_2 = ChatOpsTicket.from_dict(mem_approved.to_dict())
        disk_resolved_with_action = ChatOpsTicket.from_dict(disk_resolved_no_action.to_dict())
        disk_resolved_with_action.verified_action = "escalate"
        merged_2 = ChatOpsManager._merge_ticket_pair(mem_approved_2, disk_resolved_with_action)
        assert merged_2.status == "resolved"
        assert merged_2.verified_action == "escalate"

    def test_process_chatops_action_syncs_external_cli_resolution_before_slack_approve(self, tmp_path):
        from sysadmin.services.resolution_service import resolve_incident_manually

        audit_path = tmp_path / "audit.jsonl"
        state_path = tmp_path / "state.json"
        store = StateStore(state_path)
        audit = AuditLogger(str(audit_path), mode="enforce")
        exe = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"], automated=True)

        queued_updates: list[dict] = []

        def fake_http_post(url: str, _payload: dict, _headers=None, _timeout=5.0):
            if url.endswith("/getUpdates"):
                batch = list(queued_updates)
                queued_updates.clear()
                return 200, {"ok": True, "result": batch}
            return 200, {"ok": True, "result": {"message_id": 88}}

        chatops = ChatOpsManager(
            telegram_bot_token="tok",
            telegram_chat_id="55501",
            http_post=fake_http_post,
        )
        t_slack = chatops.create_ticket(
            incident_id="inc-slack-sync",
            domain="systemd",
            target="nginx.service",
            diagnosis={"issue_detected": True, "issue_type": "service_crash", "severity": "critical"},
            proposed_action="service_restart",
            reason="crashed",
        )
        orch = MultiDomainOrchestrator(
            plugins=[_StubServicePlugin("nginx.service", auto_allowed=True)],
            executor=exe,
            audit=audit,
            diagnoser=MagicMock(),
            state_store=store,
            chatops=chatops,
            cooldown=0.0,
            post_reset_sleep=0.0,
            dry_run=False,
        )
        orch._state_coordinator.persist(100.0)

        # Resolve externally via CLI while daemon memory still shows "pending"
        resolve_incident_manually(
            ref=t_slack.token,
            reason="Resolved externally before Slack click",
            actor="ops",
            audit_path=audit_path,
            state_path=state_path,
        )
        assert chatops.get_ticket(t_slack.token).status == "pending"

        slack_op = parse_slack_interaction(
            {
                "user": {"id": "U999"},
                "actions": [{"action_id": "sysadmin_approve", "value": t_slack.token}],
            }
        )
        assert slack_op is not None
        with patch.object(exe, "execute_detailed", wraps=exe.execute_detailed) as spy_exec:
            outcome = orch.process_chatops_action(slack_op)
        assert outcome.ok is False
        assert "already resolved" in outcome.message
        assert spy_exec.call_count == 0
        assert chatops.get_ticket(t_slack.token).status == "resolved"

        # Intra-batch poll(): if action #1's execution coincides with external CLI resolution of ticket #2,
        # action #2 must re-sync disk state inside process_action() even when _persist=False.
        t_batch_1 = chatops.create_ticket(
            incident_id="inc-batch-1",
            domain="systemd",
            target="nginx.service",
            diagnosis={"issue_detected": True, "issue_type": "service_crash", "severity": "critical"},
            proposed_action="service_restart",
            reason="crashed 1",
        )
        t_batch_2 = chatops.create_ticket(
            incident_id="inc-batch-2",
            domain="systemd",
            target="nginx.service",
            diagnosis={"issue_detected": True, "issue_type": "service_crash", "severity": "critical"},
            proposed_action="service_restart",
            reason="crashed 2",
        )
        orch._state_coordinator.persist(200.0)

        orig_exec = exe.execute_detailed
        exec_calls: list[str] = []

        def exec_then_resolve_second(action_name, target, reason, *, incident_id=None):
            exec_calls.append(str(incident_id))
            res = orig_exec(action_name, target, reason, incident_id=incident_id)
            if incident_id == t_batch_1.incident_id:
                resolve_incident_manually(
                    ref=t_batch_2.token,
                    reason="Resolved mid-batch",
                    actor="ops",
                    audit_path=audit_path,
                    state_path=state_path,
                )
            return res

        queued_updates.extend(
            [
                {
                    "update_id": 1001,
                    "callback_query": {
                        "id": "cb-b1",
                        "from": {"id": 9001},
                        "message": {"message_id": 89, "chat": {"id": 55501}},
                        "data": f"approve:{t_batch_1.token}",
                    },
                },
                {
                    "update_id": 1002,
                    "callback_query": {
                        "id": "cb-b2",
                        "from": {"id": 9001},
                        "message": {"message_id": 90, "chat": {"id": 55501}},
                        "data": f"approve:{t_batch_2.token}",
                    },
                },
            ]
        )
        with (
            patch.object(exe, "execute_detailed", side_effect=exec_then_resolve_second),
            patch.object(
                orch._state_coordinator,
                "sync_external_chatops",
                wraps=orch._state_coordinator.sync_external_chatops,
            ) as spy_sync,
        ):
            outcomes = orch.poll_chatops()

        assert len(outcomes) == 2
        assert spy_sync.call_count == 2
        assert outcomes[0].ok is True
        assert outcomes[1].ok is False
        assert "already resolved" in outcomes[1].message
        assert exec_calls == [t_batch_1.incident_id]
        assert chatops.get_ticket(t_batch_2.token).status == "resolved"


class TestP04TicketRevisionMergeAndCooldownResolution:
    def test_telegram_quick_resolve_then_cli_enrichment_survives_daemon_persist(self, tmp_path):
        from sysadmin.clients.chatops.models import OperatorAction
        from sysadmin.services.resolution_service import resolve_incident_manually

        audit_path = tmp_path / "audit.jsonl"
        state_path = tmp_path / "state.json"
        store = StateStore(state_path)
        audit = AuditLogger(str(audit_path), mode="enforce")
        exe = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"], automated=True)

        clock = [1_700_000_000.0]
        chatops = ChatOpsManager(
            telegram_bot_token="tok",
            telegram_chat_id="55501",
            clock=lambda: clock[0],
            http_post=lambda *_a, **_kw: (200, {"ok": True, "result": {"message_id": 42}}),
        )
        ticket = chatops.create_ticket(
            incident_id="inc-enrich-p04",
            domain="systemd",
            target="nginx.service",
            diagnosis={"issue_detected": True, "issue_type": "service_crash", "severity": "critical"},
            proposed_action="service_restart",
            reason="crashed",
        )
        ticket.record_telegram_message(42)

        orch = MultiDomainOrchestrator(
            plugins=[_StubServicePlugin("nginx.service", auto_allowed=True)],
            executor=exe,
            audit=audit,
            diagnoser=MagicMock(),
            state_store=store,
            chatops=chatops,
            cooldown=300.0,
            post_reset_sleep=0.0,
            dry_run=False,
            clock=lambda: clock[0],
        )
        orch._state_coordinator.persist(clock[0])

        # 1. Operator clicks quick "Resolved Manually" button in Telegram (revision 0 -> 1)
        clock[0] += 30.0
        tg_op = OperatorAction(
            verb="resolve",
            token=ticket.token,
            actor="telegram:9001",
            callback_query_id="cb-quick-1",
        )
        outcome = orch.process_chatops_action(tg_op)
        assert outcome.ok is True
        assert chatops.get_ticket(ticket.token).revision == 1

        # 2. Operator enriches via CLI `sysadmin resolve` (revision 1 -> 2)
        resolve_incident_manually(
            ref=ticket.token,
            reason="root cause: broken nginx upstream",
            actor="ops",
            audit_path=audit_path,
            state_path=state_path,
            issue_type="service_config_error",
            severity="critical",
        )

        # 3. Daemon persists stale in-memory state -> CLI enrichment MUST win and survive on disk
        clock[0] += 15.0
        orch._state_coordinator.persist(clock[0])

        persisted = store.load()["chatops"]["tickets"][ticket.token]
        assert persisted["status"] == "resolved"
        assert persisted["resolution_reason"] == "root cause: broken nginx upstream"
        assert persisted["verified_issue_type"] == "service_config_error"
        assert persisted["verified_severity"] == "critical"
        assert persisted["revision"] >= 2
        assert persisted["telegram_message_id"] == 42
        assert persisted["resolved_at"] is not None

    def test_merge_ticket_pair_resolved_always_beats_approved_even_with_higher_timestamp(self):
        from sysadmin.clients.chatops.models import ChatOpsTicket

        mem_approved = ChatOpsTicket(
            token="tok_tier1",
            incident_id="inc-tier1",
            domain="systemd",
            target="nginx.service",
            diagnosis={},
            proposed_action="service_restart",
            reason="crashed",
            status="approved",
            created_at=10.0,
            expires_at=500.0,
            resolved_at=200.0,
            revision=2,
            updated_at=200.0,
            telegram_message_id=99,
        )
        disk_resolved = ChatOpsTicket(
            token="tok_tier1",
            incident_id="inc-tier1",
            domain="systemd",
            target="nginx.service",
            diagnosis={},
            proposed_action="service_restart",
            reason="crashed",
            status="resolved",
            created_at=10.0,
            expires_at=500.0,
            resolved_by="cli:ops",
            resolution_reason="fixed manually",
            revision=1,
            updated_at=150.0,
        )
        merged = ChatOpsManager._merge_ticket_pair(mem_approved, disk_resolved)
        assert merged.status == "resolved"
        assert merged.resolution_reason == "fixed manually"
        assert merged.telegram_message_id == 99
        assert merged.resolved_at == 200.0
        assert merged.revision == 2

    def test_cli_resolve_clears_action_cooldown_even_when_target_not_halted(self, tmp_path):
        from sysadmin.services.resolution_service import resolve_incident_manually

        audit_path = tmp_path / "audit.jsonl"
        state_path = tmp_path / "state.json"
        store = StateStore(state_path)
        audit = AuditLogger(str(audit_path), mode="enforce")
        exe = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"], automated=True)

        clock = [5000.0]
        chatops = ChatOpsManager(telegram_bot_token="tok", telegram_chat_id="55501", clock=lambda: clock[0])
        ticket = chatops.create_ticket(
            incident_id="inc-cooldown-only",
            domain="systemd",
            target="nginx.service",
            diagnosis={"issue_detected": True, "issue_type": "service_crash", "severity": "critical"},
            proposed_action="service_restart",
            reason="crashed",
        )
        orch = MultiDomainOrchestrator(
            plugins=[_StubServicePlugin("nginx.service", auto_allowed=True)],
            executor=exe,
            audit=audit,
            diagnoser=MagicMock(),
            state_store=store,
            chatops=chatops,
            cooldown=300.0,
            post_reset_sleep=0.0,
            dry_run=True,
            clock=lambda: clock[0],
        )
        # Put target in cooldown ONLY (halted=False)
        orch._state_coordinator.record_action("systemd", "nginx.service", clock[0])
        orch._state_coordinator.persist(clock[0])
        assert orch._is_throttled("systemd", "nginx.service", clock[0] + 10.0) is True

        res = resolve_incident_manually(
            ref=ticket.token,
            reason="manual fix during cooldown",
            actor="ops",
            audit_path=audit_path,
            state_path=state_path,
        )
        assert res.halt_cleared is False
        disk_entry = store.load()["targets"]["systemd:nginx.service"]
        assert disk_entry["last_action_ts"] == 0.0
        assert disk_entry["ack_seq"] == 1

        # Daemon sync clears cooldown immediately
        assert orch._is_throttled("systemd", "nginx.service", clock[0] + 10.0) is False


class TestP05TelegramGroupFailClosedAndFleetPoll:
    def test_group_chat_empty_allowed_users_rejects_all_verbs_with_warning(self, caplog):
        import logging

        from sysadmin.clients.chatops.telegram_client import TelegramClient

        group_updates = [
            {
                "update_id": 10,
                "callback_query": {
                    "id": "cb-app",
                    "from": {"id": 9001},
                    "message": {"message_id": 1, "chat": {"id": -100123456}},
                    "data": "approve:tok12345",
                },
            },
            {
                "update_id": 11,
                "callback_query": {
                    "id": "cb-snz",
                    "from": {"id": 9001},
                    "message": {"message_id": 1, "chat": {"id": -100123456}},
                    "data": "snooze:tok12345",
                },
            },
            {
                "update_id": 12,
                "callback_query": {
                    "id": "cb-res",
                    "from": {"id": 9001},
                    "message": {"message_id": 1, "chat": {"id": -100123456}},
                    "data": "resolve:tok12345",
                },
            },
            {
                "update_id": 13,
                "message": {
                    "from": {"id": 9001},
                    "chat": {"id": -100123456},
                    "text": "/resolve tok12345 fixed manually",
                },
            },
        ]

        def fake_http(url: str, _payload: dict, _headers=None, _timeout=5.0):
            if url.endswith("/getUpdates"):
                return 200, {"ok": True, "result": group_updates}
            return 200, {"ok": True}

        # Group chat with empty allowed_users -> fail closed for ALL verbs + WARNING log
        client_closed = TelegramClient(
            bot_token="tok",
            chat_id="-100123456",
            allowed_users=[],
            http_post=fake_http,
        )
        with caplog.at_level(logging.WARNING, logger="sysadmin.clients.chatops.telegram_client"):
            actions = client_closed.poll_updates()
        assert actions == []
        assert any("SYSADMIN_TELEGRAM_ALLOWED_USERS is empty" in m for m in caplog.messages)

        # Group chat with explicit allowed_users -> authorized user succeeds across all verbs
        client_allowed = TelegramClient(
            bot_token="tok",
            chat_id="-100123456",
            allowed_users=["9001"],
            http_post=fake_http,
        )
        actions_ok = client_allowed.poll_updates()
        assert [a.verb for a in actions_ok] == ["approve", "snooze", "resolve", "resolve"]
        assert client_allowed.is_authorized("-100123456", "9999") is False

        # Private 1:1 chat (positive chat_id) with empty allowed_users -> continues to work
        client_private = TelegramClient(
            bot_token="tok",
            chat_id="55501",
            allowed_users=[],
        )
        assert client_private.is_authorized("55501", "55501") is True
        assert client_private.is_authorized("99999", "99999") is False

    def test_telegram_poll_false_skips_get_updates_and_sends_one_way_alert(self, tmp_path):
        env_file = tmp_path / "fleet.env"
        env_file.write_text(
            "SYSADMIN_TELEGRAM_BOT_TOKEN=fleet-tok\n"
            "SYSADMIN_TELEGRAM_CHAT_ID=-100999\n"
            "SYSADMIN_TELEGRAM_POLL=false\n",
            encoding="utf-8",
        )
        cfg = AppConfig.load(env_path=env_file, environ={})
        assert cfg.telegram_poll is False

        calls: list[tuple[str, dict]] = []

        def fake_http(url: str, payload: dict, _headers=None, _timeout=5.0):
            calls.append((url, payload))
            return 200, {"ok": True, "result": {"message_id": 77}}

        mgr = ChatOpsManager(
            telegram_bot_token=cfg.telegram_bot_token,
            telegram_chat_id=cfg.telegram_chat_id,
            telegram_poll=cfg.telegram_poll,
            http_post=fake_http,
        )
        assert mgr.poll_telegram() == []
        assert calls == []

        res = mgr.notify_escalation(
            incident_id="inc-fleet-1",
            domain="systemd",
            target="nginx.service",
            diagnosis={"issue_detected": True, "issue_type": "service_crash", "severity": "critical"},
            proposed_action="service_restart",
            reason="crashed",
        )
        assert res.telegram_notified is True
        assert len(calls) == 1
        sent_url, sent_payload = calls[0]
        assert sent_url.endswith("/sendMessage")
        assert "reply_markup" not in sent_payload
        assert f"sysadmin resolve {res.token} --reason" in sent_payload["text"]

    def test_doctor_warns_on_telegram_group_chat_with_empty_allowed_users(self):
        from sysadmin.services.doctor import run_doctor

        cfg_warn = AppConfig(
            domains=["disk"],
            telegram_bot_token="tok",
            telegram_chat_id="-100123456",
            telegram_allowed_users=[],
        )
        res_warn = {
            r.name: r
            for r in run_doctor(
                cfg_warn,
                http_get=lambda _u, _t: (200, json.dumps({"models": [{"name": "qwen3:1.7b"}]})),
                platform_name="Windows",
            )
        }
        assert res_warn["telegram_auth"].status == "WARN"
        assert "SYSADMIN_TELEGRAM_ALLOWED_USERS" in res_warn["telegram_auth"].fix

        cfg_ok = AppConfig(
            domains=["disk"],
            telegram_bot_token="tok",
            telegram_chat_id="-100123456",
            telegram_allowed_users=["9001"],
        )
        res_ok = {
            r.name: r
            for r in run_doctor(
                cfg_ok,
                http_get=lambda _u, _t: (200, json.dumps({"models": [{"name": "qwen3:1.7b"}]})),
                platform_name="Windows",
            )
        }
        assert res_ok["telegram_auth"].status == "OK"


class TestP11FalsePositiveLabelsAndShadowExport:
    def test_false_positive_manual_resolution_exports_expected_action_none_and_stamps_resolved_at(
        self, tmp_path
    ):
        from sysadmin.services.resolution_service import resolve_incident_manually

        audit_path = tmp_path / "audit.jsonl"
        state_path = tmp_path / "state.json"
        store = StateStore(state_path)
        audit = AuditLogger(str(audit_path), mode="enforce", simulated=False)
        audit.log_decision(
            diag={"issue_detected": True, "issue_type": "service_crash", "severity": "critical"},
            decision={"action": "escalate", "confidence": 0.9},
            reason="transient spike",
            metrics={"unit": "nginx.service", "active_state": "failed"},
            recent_logs="brief reload",
            domain="systemd",
            target="nginx.service",
            incident_id="inc-fp-1",
        )
        chatops = ChatOpsManager(telegram_bot_token="tok", telegram_chat_id="55501")
        ticket = chatops.create_ticket(
            incident_id="inc-fp-1",
            domain="systemd",
            target="nginx.service",
            diagnosis={"issue_detected": True, "issue_type": "service_crash", "severity": "critical"},
            proposed_action="service_restart",
            reason="escalated",
            mode="enforce",
            simulated=False,
        )
        store.save({"version": 1, "mode": "enforce", "targets": {}, "chatops": chatops.to_state_dict()})

        resolve_incident_manually(
            ref=ticket.token,
            reason="False positive during planned deploy",
            actor="ops",
            audit_path=audit_path,
            state_path=state_path,
            issue_type="none",
            severity="none",
        )

        # Ticket must carry non-null resolved_at
        saved_ticket = store.load()["chatops"]["tickets"][ticket.token]
        assert saved_ticket["resolved_at"] is not None

        # Exported incident must have issue_detected=False AND expected_action="none" (NOT "escalate")
        extracted = extract_verified_incidents(audit_path, only_recovered=True)
        assert len(extracted) == 1
        assert extracted[0]["diagnosis"]["issue_detected"] is False
        assert extracted[0]["diagnosis"]["issue_type"] == "none"
        assert extracted[0]["diagnosis"]["severity"] == "none"
        assert extracted[0]["expected_action"] == "none"

    def test_shadow_resolution_preserves_shadow_mode_and_exports_only_with_include_shadow(self, tmp_path):
        from sysadmin.services.audit_dataset import export_audit_dataset
        from sysadmin.services.resolution_service import resolve_incident_manually

        audit_path = tmp_path / "audit.jsonl"
        state_path = tmp_path / "state.json"
        out_path = tmp_path / "dataset.jsonl"
        store = StateStore(state_path)
        audit = AuditLogger(str(audit_path), mode="shadow", simulated=False)

        # Incident 1: ChatOps ticket with stamped mode="shadow"
        audit.log_decision(
            diag={"issue_detected": True, "issue_type": "service_crash", "severity": "critical"},
            decision={"action": "service_restart", "confidence": 0.9},
            reason="shadow crash",
            metrics={"unit": "nginx.service", "active_state": "failed"},
            recent_logs="segfault",
            domain="systemd",
            target="nginx.service",
            incident_id="inc-shadow-tok",
        )
        # Incident 2: Legacy ChatOps ticket WITHOUT mode/simulated -> falls back to audit.jsonl lookup
        audit.log_decision(
            diag={"issue_detected": True, "issue_type": "disk_data_growth", "severity": "critical"},
            decision={"action": "escalate", "confidence": 0.9},
            reason="shadow disk",
            metrics={"mount": "/", "space_pct": 94.0},
            recent_logs="42G /var/lib/postgresql",
            domain="disk",
            target="/",
            incident_id="inc-shadow-legacy",
        )
        # Incident 3: Direct incident_id lookup (no ticket)
        audit.log_decision(
            diag={"issue_detected": True, "issue_type": "service_config_error", "severity": "critical"},
            decision={"action": "escalate", "confidence": 0.9},
            reason="shadow cfg",
            metrics={"unit": "postgresql.service", "active_state": "failed"},
            recent_logs="bad conf",
            domain="systemd",
            target="postgresql.service",
            incident_id="inc-shadow-direct",
        )

        chatops = ChatOpsManager(telegram_bot_token="tok", telegram_chat_id="55501", shadow=True)
        t_stamped = chatops.create_ticket(
            incident_id="inc-shadow-tok",
            domain="systemd",
            target="nginx.service",
            diagnosis={"issue_detected": True, "issue_type": "service_crash", "severity": "critical"},
            proposed_action="service_restart",
            reason="shadow",
            mode="shadow",
            simulated=False,
        )
        t_legacy = chatops.create_ticket(
            incident_id="inc-shadow-legacy",
            domain="disk",
            target="/",
            diagnosis={"issue_detected": True, "issue_type": "disk_data_growth", "severity": "critical"},
            proposed_action=None,
            reason="shadow legacy",
        )
        t_legacy.mode = None
        t_legacy.simulated = None
        store.save({"version": 1, "mode": "enforce", "targets": {}, "chatops": chatops.to_state_dict()})

        resolve_incident_manually(
            ref=t_stamped.token,
            reason="confirmed false positive in shadow",
            actor="ops",
            audit_path=audit_path,
            state_path=state_path,
            issue_type="none",
            severity="none",
        )
        resolve_incident_manually(
            ref=t_legacy.token,
            reason="confirmed db growth in shadow",
            actor="ops",
            audit_path=audit_path,
            state_path=state_path,
            issue_type="disk_data_growth",
            severity="critical",
        )
        resolve_incident_manually(
            ref="inc-shadow-direct",
            reason="confirmed bad pg config in shadow",
            actor="ops",
            audit_path=audit_path,
            state_path=state_path,
        )

        hr_recs = [r for r in _read_audit(audit_path) if r["event"] == "human_resolution"]
        assert len(hr_recs) == 3
        assert all(r["mode"] == "shadow" for r in hr_recs)
        assert all(r["simulated"] is False for r in hr_recs)

        # Excluded by default (include_shadow=False)
        assert extract_verified_incidents(audit_path) == []
        assert audit_to_dspy_examples(audit_path, target="incident") == []

        # Included when include_shadow=True
        shadow_inc = extract_verified_incidents(audit_path, include_shadow=True)
        assert len(shadow_inc) == 3
        by_id = {inc["incident_id"]: inc for inc in shadow_inc}
        assert by_id["inc-shadow-tok"]["expected_action"] == "none"
        assert by_id["inc-shadow-legacy"]["expected_action"] == "escalate"
        assert by_id["inc-shadow-direct"]["expected_action"] == "escalate"

        assert len(audit_to_dspy_examples(audit_path, target="incident", include_shadow=True)) == 3
        assert export_audit_dataset(audit_path, out_path, include_shadow=True) == 3

        # CLI `sysadmin export-dataset --include-shadow`
        cli_out = tmp_path / "cli_dataset.jsonl"
        with patch.object(
            sys,
            "argv",
            [
                "sysadmin",
                "export-dataset",
                "--audit-path",
                str(audit_path),
                "--output",
                str(cli_out),
                "--include-shadow",
            ],
        ):
            cli.main()
        assert len(cli_out.read_text(encoding="utf-8").splitlines()) == 3


class TestP16AndP17ChatOpsStateMachineRemindersAndSlackOneWay:
    def test_ticket_transitions_snooze_failed_approve_and_expired_resolve_vs_approve(self, tmp_path):
        from sysadmin.clients.chatops.models import OperatorAction

        clock = [1000.0]
        audit = AuditLogger(str(tmp_path / "audit.jsonl"), mode="enforce")
        mgr = ChatOpsManager(
            telegram_bot_token="tok",
            telegram_chat_id="55501",
            ticket_ttl=3600.0,
            dry_run=True,
            clock=lambda: clock[0],
        )

        # 1. snooze -> approve (within TTL) succeeds
        t1 = mgr.create_ticket(
            incident_id="inc-s-app",
            domain="systemd",
            target="nginx.service",
            diagnosis={"issue_detected": True, "issue_type": "service_crash", "severity": "critical"},
            proposed_action="service_restart",
            reason="crashed",
        )
        assert mgr.apply_operator_action(
            OperatorAction(verb="snooze", token=t1.token, actor="telegram:1"),
            on_approve=lambda _t: (True, True),
            on_snooze=lambda _t, _s: None,
            on_resolve=lambda _t, _r: None,
            audit=audit,
        ).ok is True
        assert t1.status == "snoozed"
        clock[0] += 120.0
        out_s_app = mgr.apply_operator_action(
            OperatorAction(verb="approve", token=t1.token, actor="telegram:1"),
            on_approve=lambda _t: (True, True),
            on_snooze=lambda _t, _s: None,
            on_resolve=lambda _t, _r: None,
            audit=audit,
        )
        assert out_s_app.ok is True
        assert t1.status == "approved"
        assert t1.recovered is True

        # 2. snooze -> resolve succeeds
        t2 = mgr.create_ticket(
            incident_id="inc-s-res",
            domain="systemd",
            target="nginx.service",
            diagnosis={"issue_detected": True, "issue_type": "service_crash", "severity": "critical"},
            proposed_action="service_restart",
            reason="crashed",
        )
        assert mgr.apply_operator_action(
            OperatorAction(verb="snooze", token=t2.token, actor="telegram:1"),
            on_approve=lambda _t: (True, True),
            on_snooze=lambda _t, _s: None,
            on_resolve=lambda _t, _r: None,
            audit=audit,
        ).ok is True
        assert mgr.apply_operator_action(
            OperatorAction(verb="resolve", token=t2.token, actor="telegram:1", reason="fixed after snooze"),
            on_approve=lambda _t: (True, True),
            on_snooze=lambda _t, _s: None,
            on_resolve=lambda _t, _r: None,
            audit=audit,
        ).ok is True
        assert t2.status == "resolved"

        # 3. failed/unrecovered approve -> resolve succeeds
        t3 = mgr.create_ticket(
            incident_id="inc-fa-res",
            domain="systemd",
            target="nginx.service",
            diagnosis={"issue_detected": True, "issue_type": "service_crash", "severity": "critical"},
            proposed_action="service_restart",
            reason="crashed",
        )
        out_fa = mgr.apply_operator_action(
            OperatorAction(verb="approve", token=t3.token, actor="telegram:1"),
            on_approve=lambda _t: (False, False),
            on_snooze=lambda _t, _s: None,
            on_resolve=lambda _t, _r: None,
            audit=audit,
        )
        assert out_fa.ok is False
        assert t3.status == "approved" and t3.recovered is False
        out_fa_res = mgr.apply_operator_action(
            OperatorAction(verb="resolve", token=t3.token, actor="telegram:1", reason="manual recovery"),
            on_approve=lambda _t: (False, False),
            on_snooze=lambda _t, _s: None,
            on_resolve=lambda _t, _r: None,
            audit=audit,
        )
        assert out_fa_res.ok is True
        assert t3.status == "resolved"

        # 4. expired -> approve is REJECTED, while expired -> resolve is ALLOWED
        t4 = mgr.create_ticket(
            incident_id="inc-exp",
            domain="systemd",
            target="nginx.service",
            diagnosis={"issue_detected": True, "issue_type": "service_crash", "severity": "critical"},
            proposed_action="service_restart",
            reason="crashed",
        )
        clock[0] = t4.expires_at + 600.0
        out_exp_app = mgr.apply_operator_action(
            OperatorAction(verb="approve", token=t4.token, actor="telegram:1"),
            on_approve=lambda _t: (True, True),
            on_snooze=lambda _t, _s: None,
            on_resolve=lambda _t, _r: None,
            audit=audit,
        )
        assert out_exp_app.ok is False
        assert "expired" in out_exp_app.message.lower()
        assert t4.status == "expired"

        out_exp_res = mgr.apply_operator_action(
            OperatorAction(verb="resolve", token=t4.token, actor="telegram:1", reason="resolved 2h later"),
            on_approve=lambda _t: (True, True),
            on_snooze=lambda _t, _s: None,
            on_resolve=lambda _t, _r: None,
            audit=audit,
        )
        assert out_exp_res.ok is True
        assert t4.status == "resolved"

    def test_throttled_reminders_route_to_chatops_and_telegram_poll_logs_warnings(self, tmp_path, caplog):
        import logging
        import urllib.error

        from sysadmin.clients.chatops.telegram_client import TelegramClient

        sent_texts: list[str] = []

        def fake_tg_http(url: str, payload: dict, _headers=None, _timeout=5.0):
            if url.endswith("/sendMessage"):
                sent_texts.append(str(payload.get("text", "")))
                return 200, {"ok": True, "result": {"message_id": 10}}
            return 200, {"ok": True, "result": []}

        clock = [1000.0]
        audit = AuditLogger(str(tmp_path / "audit.jsonl"), mode="enforce")
        exe = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"], automated=True)
        chatops = ChatOpsManager(
            telegram_bot_token="tok",
            telegram_chat_id="55501",
            clock=lambda: clock[0],
            http_post=fake_tg_http,
        )
        orch = MultiDomainOrchestrator(
            plugins=[_StubServicePlugin("nginx.service", auto_allowed=True)],
            executor=exe,
            audit=audit,
            diagnoser=MagicMock(),
            chatops=chatops,
            escalation_cooldown=1800.0,
            cooldown=0.0,
            post_reset_sleep=0.0,
            dry_run=False,
            clock=lambda: clock[0],
        )
        tr = orch._get_tracker("systemd", "nginx.service")
        tr.mark_escalated(clock[0], reason="still broken")
        clock[0] += 1900.0
        with patch("sysadmin.clients.notifier.EscalationNotifier.send_detailed") as mock_alert:
            mock_alert.return_value = SimpleNamespace(notified=False, webhook_notified=False, desktop_notified=False)
            assert orch._is_throttled("systemd", "nginx.service", clock[0]) is True

        assert len(sent_texts) == 1
        assert "[Reminder #1]" in sent_texts[0]

        # Telegram getUpdates HTTP 401/409/ok:false emit WARNING logs (with token redacted)
        def fail_401(_u, _p, _h=None, _t=5.0):
            raise urllib.error.HTTPError("https://api.telegram.org/bot12345:SECRET_TOK/getUpdates", 401, "Unauthorized", {}, None)

        tg_401 = TelegramClient(bot_token="12345:SECRET_TOK", chat_id="55501", http_post=fail_401)
        with caplog.at_level(logging.WARNING, logger="sysadmin.clients.chatops.telegram_client"):
            assert tg_401.poll_updates() == []
        assert any("HTTP 401" in m and "SECRET_TOK" not in m for m in caplog.messages)

        caplog.clear()
        tg_409 = TelegramClient(
            bot_token="12345:SECRET_TOK",
            chat_id="55501",
            http_post=lambda *_a, **_kw: (409, {"ok": False, "error_code": 409, "description": "Conflict"}),
        )
        with caplog.at_level(logging.WARNING, logger="sysadmin.clients.chatops.telegram_client"):
            assert tg_409.poll_updates() == []
        assert any("409" in m and "Conflict" in m for m in caplog.messages)

    def test_suggest_hitl_action_uses_domain_issue_map_and_permission_error_history(self, tmp_path):
        from sysadmin.plugins.base import IncidentEvent
        from sysadmin.plugins.disk_plugin import DiskPlugin
        from sysadmin.plugins.wifi_plugin import WiFiPlugin

        audit = AuditLogger(str(tmp_path / "audit.jsonl"), mode="enforce")
        exe = SecureExecutor(audit, dry_run=True, automated=True)
        orch = MultiDomainOrchestrator(
            plugins=[WiFiPlugin(simulate=True), DiskPlugin(simulate=True), _StubServicePlugin("nginx.service")],
            executor=exe,
            audit=audit,
            diagnoser=MagicMock(),
            dry_run=True,
        )
        bridge = orch._chatops_bridge

        # firmware_hang -> Tier 3 driver_reload (NOT tiers[0] wifi_reset)
        ev_wifi = IncidentEvent(domain="wifi", target="wlP9s9", metrics={}, recent_logs="fw crash", auto_remediate_allowed=True)
        assert bridge.suggest_hitl_action(
            ev_wifi, DiagnosisResult(issue_detected=True, issue_type="firmware_hang", severity="critical")
        ) == "driver_reload"

        # disk_cache_bloat -> Tier 2 pkg_cache_clean (NOT tiers[0] journal_vacuum)
        ev_disk = IncidentEvent(domain="disk", target="/", metrics={}, recent_logs="apt cache", auto_remediate_allowed=True)
        assert bridge.suggest_hitl_action(
            ev_disk, DiagnosisResult(issue_detected=True, issue_type="disk_cache_bloat", severity="warning")
        ) == "pkg_cache_clean"

        # disk_data_growth -> None
        assert bridge.suggest_hitl_action(
            ev_disk, DiagnosisResult(issue_detected=True, issue_type="disk_data_growth", severity="critical")
        ) is None

        # Non-whitelisted target -> None
        ev_unlisted = IncidentEvent(domain="systemd", target="sshd.service", metrics={}, recent_logs="crash", auto_remediate_allowed=False)
        assert bridge.suggest_hitl_action(
            ev_unlisted, DiagnosisResult(issue_detected=True, issue_type="service_crash", severity="critical")
        ) is None

        # Prior permission_error history -> None
        ev_svc = IncidentEvent(domain="systemd", target="nginx.service", metrics={}, recent_logs="crash", auto_remediate_allowed=True)
        orch._get_tracker("systemd", "nginx.service").record(
            "service_restart", executed=False, recovered=False, permission_error=True
        )
        assert bridge.suggest_hitl_action(
            ev_svc, DiagnosisResult(issue_detected=True, issue_type="service_crash", severity="critical")
        ) is None

    def test_slack_client_default_send_alert_is_one_way_with_cli_hint(self):
        from sysadmin.clients.chatops.slack_client import SlackClient

        sent: list[dict] = []

        def fake_post(_url, payload, _headers=None, _timeout=5.0):
            sent.append(payload)
            return 200, {"ok": True, "ts": "1700000000.1"}

        mgr = ChatOpsManager(slack_webhook_url="https://hooks.slack.com/services/T/B/X")
        ticket = mgr.create_ticket(
            incident_id="inc-slack-oneway",
            domain="systemd",
            target="nginx.service",
            diagnosis={"issue_detected": True, "issue_type": "service_crash", "severity": "critical"},
            proposed_action="service_restart",
            reason="crashed",
        )
        client = SlackClient(
            webhook_url="https://hooks.slack.com/services/T/B/X",
            http_post=fake_post,
        )
        assert client.send_alert(ticket) is True
        assert len(sent) == 1
        assert not any(b["type"] == "actions" for b in sent[0]["blocks"])
        assert any(
            f"sysadmin resolve {ticket.token} --reason" in str(b.get("text", {}).get("text", ""))
            for b in sent[0]["blocks"]
        )

    def test_medium_fixes_slack_interactive_opt_in_and_telegram_reminder_delivery_status(self):
        from sysadmin.config.wiring import DaemonOptions, build_daemon_orchestrator

        # 1. F47: SYSADMIN_SLACK_INTERACTIVE opt-in wires SlackClient.include_actions end-to-end
        cfg_default = AppConfig.load(
            environ={"SYSADMIN_SLACK_WEBHOOK_URL": "https://hooks.slack.com/services/T/B/X"}
        )
        assert cfg_default.slack_interactive is False
        orch_default = build_daemon_orchestrator(cfg_default, DaemonOptions(simulate=True, no_state=True, no_forensics=True))
        assert orch_default.chatops is not None
        assert orch_default.chatops.slack_client.include_actions is False

        cfg_optin = AppConfig.load(
            environ={
                "SYSADMIN_SLACK_WEBHOOK_URL": "https://hooks.slack.com/services/T/B/X",
                "SYSADMIN_SLACK_INTERACTIVE": "true",
            }
        )
        assert cfg_optin.slack_interactive is True
        orch_optin = build_daemon_orchestrator(cfg_optin, DaemonOptions(simulate=True, no_state=True, no_forensics=True))
        assert orch_optin.chatops is not None
        assert orch_optin.chatops.slack_client.include_actions is True

        sent_interactive: list[dict] = []
        mgr_interactive = ChatOpsManager(
            slack_webhook_url="https://hooks.slack.com/services/T/B/X",
            slack_include_actions=True,
            http_post=lambda _u, payload, _h=None, _t=5.0: (sent_interactive.append(payload), (200, {"ok": True}))[1],
        )
        mgr_interactive.notify_escalation(
            incident_id="inc-slack-btn",
            domain="systemd",
            target="nginx.service",
            diagnosis={"issue_detected": True, "issue_type": "service_crash", "severity": "critical"},
            proposed_action="service_restart",
            reason="crashed",
        )
        assert len(sent_interactive) == 1
        assert any(b["type"] == "actions" for b in sent_interactive[0]["blocks"])

        # 2. F53: TelegramClient.send_reply returns bool and ChatOpsService.send_reminder gates notified on it
        mgr_tg_err = ChatOpsManager(
            telegram_bot_token="123:tok",
            telegram_chat_id="55501",
            http_post=lambda _u, _p, _h=None, _t=5.0: (500, {"ok": False}),
        )
        assert mgr_tg_err.telegram_client.send_reply("hi") is False
        assert mgr_tg_err.send_reminder("systemd", "nginx.service", "still halted") is False

        mgr_tg_exc = ChatOpsManager(
            telegram_bot_token="123:tok",
            telegram_chat_id="55501",
            http_post=MagicMock(side_effect=RuntimeError("network down")),
        )
        assert mgr_tg_exc.send_reminder("systemd", "nginx.service", "still halted") is False

        mgr_tg_ok = ChatOpsManager(
            telegram_bot_token="123:tok",
            telegram_chat_id="55501",
            http_post=lambda _u, _p, _h=None, _t=5.0: (200, {"ok": True}),
        )
        assert mgr_tg_ok.telegram_client.send_reply("hi") is True
        assert mgr_tg_ok.send_reminder("systemd", "nginx.service", "still halted") is True

