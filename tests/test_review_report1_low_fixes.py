"""Regression tests covering verified Low-priority hardening fixes from review-report1.log."""
from __future__ import annotations

import json
import logging
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from sysadmin import cli
from sysadmin.clients.chatops.models import ChatOpsTicket
from sysadmin.clients.chatops.telegram_client import TelegramClient
from sysadmin.clients.executor import SecureExecutor
from sysadmin.config.constants import ACTION_SPECS
from sysadmin.config.settings import AppConfig
from sysadmin.plugins.disk_plugin import DiskPlugin, _parse_du_mb_lines, parse_df_percent
from sysadmin.services.audit_dataset import load_audit_records
from sysadmin.services.chatops_service import ChatOpsManager
from sysadmin.services.config_drift import check_config_drift_readability
from sysadmin.services.correlation import EventCorrelator
from sysadmin.services.dataset import extract_example_domain, stratify_three_way_examples
from sysadmin.services.doctor import run_doctor
from sysadmin.services.escalation import RemediationTracker
from sysadmin.services.metrics import render_prometheus_metrics
from sysadmin.services.optimize import run_optimization
from sysadmin.shared.audit_io import list_audit_files
from sysadmin.shared.disk_io import extract_unreadable_du_paths
from sysadmin.shared.http import _SameHostNoDowngradeRedirectHandler
from sysadmin.shared.validation import SAFE_SERVICE_RE
from sysadmin.storage.audit import AuditLogger
from sysadmin.storage.forensics import ForensicCollector

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestPackagingCIAndConfigLowFixes:
    def test_deb_postinst_prerm_and_ci_pin_and_doctor_stdout_guard(self):
        # F01: deb postinst guards /run/systemd/system, uses --no-block, and surfaces restart warning
        postinst = (REPO_ROOT / "deploy" / "packaging" / "deb" / "postinst").read_text(encoding="utf-8")
        assert "[ -d /run/systemd/system ]" in postinst
        assert "systemctl try-restart --no-block sysadmin.service" in postinst
        assert "Warning: failed to restart sysadmin.service" in postinst

        # F06: deb prerm stops on remove|deconfigure and disables only on remove
        prerm = (REPO_ROOT / "deploy" / "packaging" / "deb" / "prerm").read_text(encoding="utf-8")
        assert "deconfigure)" in prerm
        assert "remove)" in prerm
        deconf_section = prerm.split("deconfigure)", 1)[1].split(";;", 1)[0]
        assert "systemctl stop sysadmin.service" in deconf_section
        assert "systemctl disable" not in deconf_section

        # F07 & F08: CI pins ansible-core and asserts non-empty doctor stdout before json.loads
        ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        assert 'pip install "ansible-core>=2.18,<2.20"' in ci_text
        assert "assert proc.stdout.strip()" in ci_text

    def test_pydantic_validation_error_for_bool_float_and_accurate_cli_field_names(self):
        # F02: Bool/float rejection inside @field_validator raises ValidationError (not raw TypeError)
        with pytest.raises(ValidationError):
            AppConfig(llm_timeout=True)  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            AppConfig(llm_max_retries=True)  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            AppConfig(llm_max_retries=1.5)  # type: ignore[arg-type]

        # F17: AppConfig.load reports CLI flag name vs env var name accurately
        with pytest.raises(ValueError, match="--llm-timeout"):
            AppConfig.load(cli_overrides={"llm_timeout": -5}, environ={})
        with pytest.raises(ValueError, match="SYSADMIN_LLM_TIMEOUT"):
            AppConfig.load(environ={"SYSADMIN_LLM_TIMEOUT": "-5"})
        with pytest.raises(ValueError, match="--llm-max-retries"):
            AppConfig.load(cli_overrides={"llm_max_retries": -1}, environ={})
        with pytest.raises(ValueError, match="SYSADMIN_LLM_MAX_RETRIES"):
            AppConfig.load(environ={"SYSADMIN_LLM_MAX_RETRIES": "-1"})

    def test_safe_service_re_bounds_length_and_wifi_action_timeouts_and_float_executor_timeout(self, tmp_path):
        # F05: SAFE_SERVICE_RE rejects unit names exceeding 255 characters
        assert SAFE_SERVICE_RE.match("a" * 247 + ".service") is not None
        assert SAFE_SERVICE_RE.match("a" * 248 + ".service") is None

        # F16: WiFi nmcli_reconnect (90s) and driver_reload (60s) have explicit longer timeouts
        assert ACTION_SPECS["nmcli_reconnect"].timeout_sec == 90
        assert ACTION_SPECS["driver_reload"].timeout_sec == 60

        # F04: SecureExecutor passes float timeout without truncating fractional seconds
        audit = AuditLogger(str(tmp_path / "audit.jsonl"))
        exe = SecureExecutor(audit, dry_run=False, allowed_interfaces=["wlP9s9"], automated=True)
        seen_timeouts: list[object] = []

        def fake_run_single(cmd, *, timeout=30.0, heartbeat_cb=None, heartbeat_interval=5.0):
            seen_timeouts.append(timeout)
            return True, 0, ""

        fake_spec = SimpleNamespace(
            name="wifi_up",
            domain="wifi",
            tier=1,
            param_key="iface",
            auto_remediate=True,
            paired=False,
            timeout_sec=0.5,
            commands=ACTION_SPECS["wifi_up"].commands,
            allowed_targets=("wlP9s9",),
        )
        with (
            patch("sysadmin.clients.executor.get_action_spec", return_value=fake_spec),
            patch.object(exe, "_run_single_cmd", side_effect=fake_run_single),
        ):
            assert exe.execute_for_target("wifi_up", "wlP9s9", "test") is True
        assert seen_timeouts == [0.5]


class TestDiskForensicsHttpAndAuditLowFixes:
    def test_du_extractor_blocks_spoofing_handles_colons_and_forensics_bounds_stderr(self, tmp_path):
        # F12 & F25: Spoofed directory names on stdout are ignored; colon-containing paths & /usr/bin/du work
        spoofed = (
            "12\t/tmp/'/etc/shadow' permission denied\n"
            "/usr/bin/du: cannot read directory '/var/lib/postgresql': Permission denied\n"
            "du: /var/lib/docker/volumes/x:/data: Permission denied\n"
            "gdu: cannot access '/var/lib/private': Permission denied\n"
        )
        paths = extract_unreadable_du_paths(spoofed)
        assert paths == [
            "/var/lib/postgresql",
            "/var/lib/docker/volumes/x:/data",
            "/var/lib/private",
        ]

        # F10, F11, F26, F28: Forensics summarizes du pure-stderr and preserves bounded stderr even at min 200 chars
        collector = ForensicCollector(output_dir=tmp_path / "forensics", max_section_chars=200)
        with patch(
            "sysadmin.storage.forensics.subprocess.run",
            return_value=subprocess.CompletedProcess(
                ["du"],
                1,
                stdout="",
                stderr="du: cannot read directory '/var/lib/pg': Permission denied\n" * 20,
            ),
        ):
            res_err_only = collector._run_probe(["du", "-x", "-m", "--max-depth=1", "/var/lib"])
        assert res_err_only.startswith("[unreadable-dirs (likely root/service data)]")
        assert "/var/lib/pg" in res_err_only
        assert len(res_err_only) <= 200

        with patch(
            "sysadmin.storage.forensics.subprocess.run",
            return_value=subprocess.CompletedProcess(
                ["systemctl"],
                0,
                stdout="A" * 500,
                stderr="warning line " + ("B" * 400),
            ),
        ):
            res_both = collector._run_probe(["systemctl", "status", "nginx.service"])
        assert len(res_both) <= 200
        assert "[stderr]" in res_both
        assert "AAA" in res_both

    def test_disk_plugin_dedups_mounts_preserves_top_dirs_and_rejects_unicode_digits(self):
        # F24: Duplicate mounts are deduplicated and set-compared so poll_ok=False when all fail
        plugin = DiskPlugin(mounts=["/", "/", " / "], max_log_chars=200, simulate=False)
        assert plugin.mounts == ["/"]
        with patch.object(
            plugin,
            "collect_mount_metrics",
            return_value={"mount": "/", "space_pct": None, "inode_pct": None, "error": "df_failed"},
        ):
            res = plugin.check_health_detailed()
        assert res.poll_ok is False
        assert res.failed_targets == {"/"}

        # F27: Long unreadable-dirs block does NOT crowd out [top-dirs] under small max_log_chars=200
        long_du_err = "\n".join(
            f"du: cannot read directory '/var/lib/very/deep/unreadable/dir_{i}': Permission denied"
            for i in range(12)
        )

        def fake_run(cmd, **kw):
            if cmd[0] == "journalctl":
                return subprocess.CompletedProcess(cmd, 0, stdout="100M\n", stderr="")
            if cmd[:2] == ["du", "-sh"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="100M\t/var/log/journal\n", stderr="")
            if "--max-depth=1" in cmd:
                return subprocess.CompletedProcess(
                    cmd, 1, stdout="42000\t/var/lib/postgresql\n", stderr=long_du_err
                )
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with patch("sysadmin.plugins.disk_plugin.subprocess.run", side_effect=fake_run):
            ctx = plugin.collect_disk_context("/")
        assert len(ctx) <= 200
        assert "[top-dirs]" in ctx
        assert "42000M\t/var/lib/postgresql" in ctx

        # Bonus isascii guards: Unicode superscript/Arabic digits never raise ValueError in int()
        assert parse_df_percent("Filesystem Use% Mounted\n/dev/sda1 ²% /\n") is None
        assert parse_df_percent("Filesystem Use% Mounted\n/dev/sda1 ٣٠% /\n") is None
        assert _parse_du_mb_lines("²\t/var/log\n50\t/tmp\n") == ["50M\t/tmp"]

    def test_http_redirect_allows_standard_https_upgrade_only_and_audit_io_rotated_diagnostics(self, tmp_path, caplog):
        # F30: Same-host http:80 -> https:443 upgrade is allowed; port pivoting and https->http are rejected
        handler = _SameHostNoDowngradeRedirectHandler()
        req_http = urllib.request.Request("http://ollama.local/api/tags", method="GET")
        upgraded = handler.redirect_request(
            req_http, None, 301, "Moved", {"Location": "https://ollama.local/api/tags"}, "https://ollama.local/api/tags"
        )
        assert upgraded is not None
        assert upgraded.full_url == "https://ollama.local/api/tags"

        # Arbitrary port pivot on scheme change is still rejected
        with pytest.raises(urllib.error.HTTPError):
            handler.redirect_request(
                req_http, None, 301, "Moved", {"Location": "https://ollama.local:9999/api/tags"}, "https://ollama.local:9999/api/tags"
            )

        # F35 & F19: Non-ASCII backup suffix (audit.jsonl.²) is ignored without crashing,
        # and malformed lines in rotated audit.jsonl.1 log the rotated filename!
        audit_path = tmp_path / "audit.jsonl"
        rotated_1 = tmp_path / "audit.jsonl.1"
        stray_unicode = tmp_path / "audit.jsonl.²"
        audit_path.write_text('{"event":"ok"}\n', encoding="utf-8")
        rotated_1.write_text("NOT_JSON\n", encoding="utf-8")
        stray_unicode.write_text('{"event":"stray"}\n', encoding="utf-8")

        files = list_audit_files(audit_path, include_rotated=True)
        assert files == [rotated_1, audit_path]

        with caplog.at_level(logging.WARNING, logger="sysadmin.services.audit_dataset"):
            recs = load_audit_records(audit_path, include_rotated=True)
        assert len(recs) == 1
        assert any("audit.jsonl.1" in msg for msg in caplog.messages)


class TestServicesDoctorAndCliLowFixes:
    def test_chatops_telegram_non_dict_body_ticket_mode_and_clock_safe_bump(self):
        # F14: Non-dict HTTP bodies in poll_updates and send_alert degrade cleanly without AttributeError
        tg = TelegramClient(
            bot_token="123:tok",
            chat_id="55501",
            http_post=lambda _u, _p, _h=None, _t=5.0: (200, ["unexpected-list"]),  # type: ignore[arg-type,return-value]
        )
        assert tg.poll_updates() == []
        t = ChatOpsTicket(
            token="tok1234",
            incident_id="inc-1",
            domain="systemd",
            target="nginx.service",
            diagnosis={},
            proposed_action="service_restart",
            reason="crashed",
            created_at=100.0,
            updated_at=100.0,
        )
        assert tg.send_alert(t) is False

        # F15: _bump_revision(None) does NOT inject wall-clock time.time() into simulated clock tickets
        t.mark_expired()
        assert t.revision == 1
        assert t.updated_at == 100.0

        # F31: ChatOpsService.create_ticket defaults mode to "enforce" (not None)
        mgr = ChatOpsManager(telegram_bot_token="123:tok", telegram_chat_id="55501")
        created = mgr.create_ticket(
            incident_id="inc-2",
            domain="systemd",
            target="nginx.service",
            diagnosis={},
            proposed_action="service_restart",
            reason="crashed",
        )
        assert created.mode == "enforce"

    def test_metrics_help_escalation_setter_correlation_alias_drift_probe_and_gepa_env_timeout(
        self, tmp_path, monkeypatch
    ):
        # F18: sysadmin_active_cooldowns HELP reflects both escalation and action cooldowns
        prom = render_prometheus_metrics({}, {"targets": {}})
        assert "active escalation or action cooldown" in prom

        # F20: RemediationTracker.ack_seq setter rejects malformed input safely while preserving current value
        tr = RemediationTracker()
        tr.ack_seq = 5
        tr.ack_seq = "not-an-int"  # type: ignore[assignment]
        assert tr.ack_seq == 5
        tr.ack_seq = -3
        assert tr.ack_seq == 5
        tr.ack_seq = 7
        assert tr.ack_seq == 7

        # F21: EventCorrelator.evaluate_downstream accepts both polled_ok_domains and legacy polled_healthy_domains
        corr = EventCorrelator(window_sec=10.0, enabled_domains={"disk", "systemd"})
        from sysadmin.plugins.base import HealthCandidate

        cand = HealthCandidate(domain="systemd", target="nginx.service", metrics={})
        corr.evaluate_downstream([cand], now=100.0)
        assert corr.pending_count == 1
        corr.evaluate_downstream([], now=105.0, polled_ok_domains={"systemd"})
        assert corr.pending_count == 0

        # F22: check_config_drift_readability uses 1-byte read probe without SHA-256 hashing
        cfg_dir = tmp_path / "etc_nginx"
        cfg_dir.mkdir()
        (cfg_dir / "nginx.conf").write_text("worker_processes 1;", encoding="utf-8")
        cfg = AppConfig(
            domains=["systemd"],
            allowed_services=["nginx.service"],
            config_drift_paths=[f"nginx.service={cfg_dir}"],
            config_drift_window=900.0,
        )
        with patch("sysadmin.services.config_drift._hash_file_sha256") as mock_hash:
            unreadable = check_config_drift_readability(cfg)
        assert unreadable == []
        mock_hash.assert_not_called()

        # F32: run_optimization(optimizer_name="gepa", config=None) respects SYSADMIN_LLM_TIMEOUT > 120s
        monkeypatch.setenv("SYSADMIN_LLM_TIMEOUT", "600")
        captured_timeout: list[object] = []

        def spy_configure_lm(**kwargs):
            captured_timeout.append(kwargs.get("timeout"))
            return SimpleNamespace(model="ollama_chat/qwen3:1.7b")

        fake_gepa = MagicMock()
        fake_gepa.compile.return_value = MagicMock()
        with (
            patch("sysadmin.services.optimize.configure_lm", side_effect=spy_configure_lm),
            patch("sysadmin.services.optimize.dspy.GEPA", return_value=fake_gepa),
        ):
            run_optimization(
                model="ollama_chat/qwen3:1.7b",
                target="incident",
                optimizer_name="gepa",
                output_path=str(tmp_path / "gepa.json"),
                skip_eval=True,
            )
        assert captured_timeout == [600.0]

        # F33: extract_example_domain and stratify_three_way_examples inspect ex.inputs()["domain"]
        ex_from_inputs = SimpleNamespace(inputs=lambda: {"domain": "disk"})
        assert extract_example_domain(ex_from_inputs) == "disk"
        tr_s, va_s, te_s = stratify_three_way_examples([ex_from_inputs], seed=42)
        assert len(tr_s) == 1 and va_s == [] and te_s == []

    def test_doctor_telegram_send_only_ok_and_watchdog_interval_clamp(self, tmp_path):
        # F37: Group chat with empty allowed_users and telegram_poll=False (send-only) is OK (not WARN)
        cfg_send_only = AppConfig(
            domains=["disk"],
            telegram_bot_token="tok",
            telegram_chat_id="-100123456",
            telegram_allowed_users=[],
            telegram_poll=False,
        )
        res = {
            r.name: r
            for r in run_doctor(
                cfg_send_only,
                http_get=lambda _u, _t: (200, json.dumps({"models": [{"name": "qwen3:1.7b"}]})),
                platform_name="Windows",
            )
        }
        assert res["telegram_auth"].status == "OK"

        # F38: Watchdog clamps fractional SYSADMIN_POLL_INTERVAL=0.5 / --interval 0 to >= 1
        env_file = tmp_path / "wd_frac.env"
        env_file.write_text("SYSADMIN_POLL_INTERVAL=0.5\nSYSADMIN_MAX_FAILURES=0\n", encoding="utf-8")
        captured: dict = {}
        with (
            patch("sysadmin.plugins.watchdog.run", side_effect=lambda **kw: captured.update(kw)),
            patch.object(sys, "argv", ["sysadmin", "watchdog", "--env-file", str(env_file), "--max-cycles", "1"]),
        ):
            cli.main()
        assert captured["interval"] == 1
        assert captured["max_failures"] == 1
