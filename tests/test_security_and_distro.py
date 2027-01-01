"""Tests for SecureExecutor whitelists, paired recovery, multi-distro detection, and sudoers hardening."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from sysadmin import cli
from sysadmin.clients.executor import SecureExecutor
from sysadmin.config.constants import get_automated_actions
from sysadmin.plugins.base import DomainPlugin, IncidentEvent, PluginVerification
from sysadmin.plugins.disk_plugin import DiskPlugin
from sysadmin.plugins.wifi_plugin import WiFiPlugin
from sysadmin.services.escalation import RemediationTracker
from sysadmin.services.orchestrator import MultiDomainOrchestrator
from sysadmin.services.signatures import ActionDecision, DiagnosisResult
from sysadmin.shared.distro import (
    detect_package_manager,
    generate_sudoers,
    get_pkg_clean_command,
    parse_os_release,
    resolve_binary,
)
from sysadmin.storage.audit import AuditLogger


@pytest.fixture
def audit_file(tmp_path):
    return tmp_path / "audit.jsonl"


@pytest.fixture
def executor(audit_file):
    return SecureExecutor(AuditLogger(str(audit_file)), dry_run=True, step_delay=0.0)


def _read_audit(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class TestTieredWhitelist:
    def test_tier1_wifi_reset_commands(self, executor):
        cmds = executor._build_cmds("wifi_reset", "wlP9s9")
        assert cmds == [
            ["/usr/bin/sudo", "-n", "/usr/sbin/ip", "link", "set", "wlP9s9", "down"],
            ["/usr/bin/sudo", "-n", "/usr/sbin/ip", "link", "set", "wlP9s9", "up"],
        ]

    def test_tier2_nmcli_reconnect_commands(self, executor):
        cmds = executor._build_cmds("nmcli_reconnect", "wlP9s9")
        assert cmds == [
            ["/usr/bin/sudo", "-n", "/usr/bin/nmcli", "device", "disconnect", "wlP9s9"],
            ["/usr/bin/sudo", "-n", "/usr/bin/nmcli", "device", "connect", "wlP9s9"],
        ]

    def test_tier3_driver_reload_commands(self, executor):
        cmds = executor._build_cmds("driver_reload", "wlP9s9")
        assert cmds == [
            ["/usr/bin/sudo", "-n", "/usr/sbin/modprobe", "-r", "mt7925e"],
            ["/usr/bin/sudo", "-n", "/usr/sbin/modprobe", "mt7925e"],
        ]

    def test_injection_and_disallowed_blocked(self, executor):
        assert executor._build_cmds("rm_rf_root", "wlP9s9") is None
        assert executor._build_cmds("driver_reload", "eth0") is None
        assert executor._build_cmds("wifi_reset; rm -rf /", "wlP9s9") is None
        assert executor._build_cmds("wifi_reset", "wlP9s9; id") is None


class TestExecute:
    @patch("sysadmin.clients.executor.time.sleep")
    @patch("subprocess.run")
    def test_real_exec_with_step_delay_and_stderr_on_failure(self, mock_run, mock_sleep, audit_file):
        mock_run.return_value = MagicMock(returncode=1, stderr="modprobe: Module in use")
        ex = SecureExecutor(AuditLogger(str(audit_file)), dry_run=False, step_delay=1.0)
        assert ex.execute("driver_reload", "wlP9s9", "fw hang") is False
        entries = _read_audit(audit_file)
        assert entries[0]["event"] == "intent" and len(entries[0]["cmds"]) == 2
        assert entries[1]["event"] == "action" and "Module in use" in entries[1]["stderr"]

    @patch("subprocess.run")
    def test_timeout_logged(self, mock_run, audit_file):
        mock_run.side_effect = subprocess.TimeoutExpired(cmd=["sudo"], timeout=30)
        ex = SecureExecutor(AuditLogger(str(audit_file)), dry_run=False, step_delay=0.0)
        assert ex.execute("wifi_reset", "wlP9s9", "bug") is False
        entries = _read_audit(audit_file)
        assert "timed out" in entries[-1]["stderr"]


class TestMultiDomainExecutor:
    def test_systemd_whitelist_and_injection_blocked(self, tmp_path):
        audit = AuditLogger(str(tmp_path / "audit.jsonl"))
        ex = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"])

        assert ex.execute_for_target("service_restart", "nginx.service", "crash") is True
        assert ex.execute_for_target("service_restart", "sshd.service", "not whitelisted") is False
        assert ex.execute_for_target("service_restart", "nginx.service; rm -rf /", "injection") is False

    def test_disk_actions_only_allowed_on_root(self, tmp_path):
        audit = AuditLogger(str(tmp_path / "audit.jsonl"))
        ex = SecureExecutor(audit, dry_run=True)

        assert ex.execute_for_target("journal_vacuum", "/", "bloat") is True
        assert ex.execute_for_target("apt_clean", "/", "cache") is True
        assert ex.execute_for_target("journal_vacuum", "/data", "non-root") is False


class _StubPlugin(DomainPlugin):
    name = "systemd"
    known_issues = "stub"
    remediation_tiers = ("service_restart",)
    allowed_action_names = ("service_restart",)

    def __init__(self, domain_name: str = "systemd", tiers: tuple[str, ...] = ("service_restart",)):
        self.name = domain_name
        self.remediation_tiers = tiers
        self.allowed_action_names = tiers
        self.reset_calls: list[str] = []
        self.verify_result = PluginVerification(recovered=True, details={"ok": True})

    def poll(self) -> list[IncidentEvent]:
        return []

    def verify(self, target: str) -> PluginVerification:
        return self.verify_result

    def reset_target(self, target: str) -> None:
        self.reset_calls.append(target)


class TestAutomatedActionSpace:
    @pytest.mark.parametrize("domain", ["wifi", "systemd", "disk", None])
    def test_wifi_down_and_apt_clean_never_offered_to_llm(self, domain):
        auto_map = get_automated_actions(domain)
        assert "wifi_down" not in auto_map
        assert "apt_clean" not in auto_map
        assert "service_reload" not in auto_map

    def test_wifi_plugin_excludes_wifi_down(self):
        assert "wifi_down" not in WiFiPlugin.allowed_action_names

    def test_action_decision_schema_rejects_wifi_down_and_apt_clean(self):
        with pytest.raises(ValidationError):
            ActionDecision(action="wifi_down", confidence=0.9)  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            ActionDecision(action="apt_clean", confidence=0.9)  # type: ignore[arg-type]

    def test_automated_executor_blocks_manual_only_actions_but_manual_allows(self, tmp_path):
        audit = AuditLogger(str(tmp_path / "audit.jsonl"))
        auto_exe = SecureExecutor(audit, dry_run=True, automated=True)
        assert auto_exe.execute_for_target("wifi_down", "wlP9s9", "llm") is False
        assert auto_exe.execute_for_target("apt_clean", "/", "llm") is False

        manual_exe = SecureExecutor(audit, dry_run=True, automated=False)
        assert manual_exe.execute_for_target("wifi_down", "wlP9s9", "manual") is True
        assert manual_exe.execute_for_target("apt_clean", "/", "manual") is True


class TestPairedRecoveryAndSudoPermissionSeparation:
    def test_paired_action_retries_step1_and_recovers(self, tmp_path):
        audit = AuditLogger(str(tmp_path / "audit.jsonl"))
        exe = SecureExecutor(audit, dry_run=False, step_delay=0.0, recovery_retries=2)

        results = [
            subprocess.CompletedProcess(["down"], 0, stdout="", stderr=""),
            subprocess.CompletedProcess(["up"], 1, stdout="", stderr="RTNETLINK answers: Resource temporarily unavailable"),
            subprocess.CompletedProcess(["up"], 0, stdout="", stderr=""),
        ]

        with patch("sysadmin.clients.executor.subprocess.run", side_effect=results) as mock_run:
            ok = exe.execute_for_target("wifi_reset", "wlP9s9", "stuck rx")

        assert ok is True
        assert mock_run.call_count == 3
        assert exe.last_result is not None
        assert exe.last_result.recovered_step1 is True
        records = [json.loads(line) for line in (tmp_path / "audit.jsonl").read_text().splitlines()]
        action_rec = [r for r in records if r["event"] == "action"][-1]
        assert action_rec["success"] is True
        assert action_rec["domain"] == "wifi"
        assert action_rec["target"] == "wlP9s9"

    def test_step0_sudo_permission_denied_records_metadata_and_blocks_tier_promotion(self, tmp_path):
        audit = AuditLogger(str(tmp_path / "audit.jsonl"))
        exe = SecureExecutor(audit, dry_run=False, step_delay=0.0)
        denied = subprocess.CompletedProcess(
            ["/usr/bin/sudo", "-n", "/usr/sbin/ip", "link", "set", "wlP9s9", "down"],
            1,
            stdout="",
            stderr="sudo: a password is required",
        )
        with patch("sysadmin.clients.executor.subprocess.run", return_value=denied):
            ok = exe.execute_for_target("wifi_reset", "wlP9s9", "stuck rx")

        assert ok is False
        assert exe.last_result is not None
        assert exe.last_result.permission_denied is True
        assert exe.last_result.failed_step == 0

        records = [json.loads(line) for line in (tmp_path / "audit.jsonl").read_text().splitlines()]
        action_rec = [r for r in records if r["event"] == "action"][-1]
        assert action_rec["domain"] == "wifi"
        assert action_rec["target"] == "wlP9s9"
        assert action_rec["failed_step"] == 0

        # Tracker must NOT promote to tier 2/3 when permission_error=True
        tracker = RemediationTracker(tiers=["wifi_reset", "nmcli_reconnect", "driver_reload"])
        tracker.record("wifi_reset", executed=False, recovered=False, now=10.0, permission_error=True)
        assert tracker.resolve_action("wifi_reset", now=20.0) == "escalate"

        # End-to-end through orchestrator: escalates immediately on sudo permission error
        plugin = _StubPlugin(domain_name="wifi", tiers=("wifi_reset", "nmcli_reconnect", "driver_reload"))

        def fake_wifi_agent(*_args, **_kw):
            return (
                DiagnosisResult(issue_detected=True, issue_type="wifi_rx_degraded", severity="critical"),
                ActionDecision(action="wifi_reset", confidence=0.95),
                "RX stuck",
            )

        orch = MultiDomainOrchestrator(
            plugins=[plugin],
            executor=exe,
            audit=audit,
            wifi_agent=fake_wifi_agent,  # type: ignore[arg-type]
            post_reset_sleep=0.0,
            dry_run=False,
        )
        def fake_subprocess_run(cmd, **_kw):
            if cmd and cmd[0] == "notify-send":
                raise FileNotFoundError("notify-send not installed")
            return denied

        with patch("subprocess.run", side_effect=fake_subprocess_run):
            orch.handle_event(
                IncidentEvent(
                    domain="wifi",
                    target="wlP9s9",
                    metrics={"interface": "wlP9s9", "state": "up", "rx_mbps": 1.0, "tx_mbps": 400.0, "signal": -55},
                    recent_logs="mt7925e",
                    auto_remediate_allowed=True,
                )
            )

        all_recs = [json.loads(line) for line in (tmp_path / "audit.jsonl").read_text().splitlines()]
        esc = [r for r in all_recs if r["event"] == "escalation"]
        assert len(esc) == 1
        assert "Sudoers Permission Error" in esc[0]["reason"]


class TestGenerateSudoersHardening:
    @pytest.mark.parametrize(
        "bad_user",
        ["", "   ", "root ALL=(ALL) NOPASSWD:ALL", "sysadmin;id", "user\nroot", "BadUpper"],
    )
    def test_invalid_user_raises_value_error(self, bad_user):
        with pytest.raises(ValueError, match="Invalid sudoers user"):
            generate_sudoers(user=bad_user, domains=["disk"])

    @pytest.mark.parametrize(
        "bad_iface",
        ["", "wl0, eth0", "wl0; rm -rf /", "wl0\neth0", "a" * 16, "wl*0"],
    )
    def test_invalid_iface_raises_value_error(self, bad_iface):
        with pytest.raises(ValueError, match="Invalid WiFi interface"):
            generate_sudoers(user="sysadmin-agent", iface=bad_iface, domains=["wifi"])

    @pytest.mark.parametrize(
        "bad_driver",
        ["", "mt7925e; id", "mt7925e, foo", "bad driver"],
    )
    def test_invalid_driver_raises_value_error(self, bad_driver):
        with pytest.raises(ValueError, match="Invalid WiFi kernel driver"):
            generate_sudoers(user="sysadmin-agent", wifi_driver=bad_driver, domains=["wifi"])

    @pytest.mark.parametrize(
        "bad_service",
        ["*.service", "nginx*.service", "nginx.service, sshd.service", "nginx;id", "nginx.service\nroot"],
    )
    def test_invalid_service_raises_value_error(self, bad_service):
        with pytest.raises(ValueError, match="Invalid systemd service"):
            generate_sudoers(
                user="sysadmin-agent",
                allowed_services=[bad_service],
                domains=["systemd"],
            )

    def test_cli_generate_sudoers_exits_2_on_empty_services_or_bad_user(self):
        with (
            patch.object(
                sys,
                "argv",
                ["sysadmin", "generate-sudoers", "--domains", "systemd", "--allowed-services", ""],
            ),
            pytest.raises(SystemExit) as exc,
        ):
            cli.main()
        assert exc.value.code == 2

        with (
            patch.object(
                sys,
                "argv",
                ["sysadmin", "generate-sudoers", "--user", "bad;user", "--domains", "disk"],
            ),
            pytest.raises(SystemExit) as exc2,
        ):
            cli.main()
        assert exc2.value.code == 2


class TestDistroDetection:
    def test_parse_os_release_strips_quotes_and_comments(self):
        sample = (
            "# comment\n"
            'NAME="Rocky Linux"\n'
            'ID="rocky"\n'
            'ID_LIKE="rhel centos fedora"\n'
        )
        parsed = parse_os_release(sample)
        assert parsed["ID"] == "rocky"
        assert parsed["ID_LIKE"] == "rhel centos fedora"

    @pytest.mark.parametrize(
        "pm_key,expected_bin,expected_cmd,expected_cache",
        [
            ("apt", "apt-get", "/usr/bin/apt-get clean", "/var/cache/apt/archives"),
            ("dnf", "dnf", "/usr/bin/dnf clean all", "/var/cache/dnf"),
            ("yum", "yum", "/usr/bin/yum clean all", "/var/cache/yum"),
            ("zypper", "zypper", "/usr/bin/zypper clean --all", "/var/cache/zypp"),
            ("pacman", "paccache", "/usr/bin/paccache -rk2", "/var/cache/pacman/pkg"),
        ],
    )
    def test_detect_by_override_and_clean_command(
        self, pm_key, expected_bin, expected_cmd, expected_cache
    ):
        profile = detect_package_manager(override=pm_key)
        assert profile.name == pm_key
        assert profile.binary_name == expected_bin
        assert profile.cache_dir == expected_cache
        assert get_pkg_clean_command(profile=profile, which_fn=lambda _: None) == expected_cmd

    def test_detect_invalid_override_raises(self):
        with pytest.raises(ValueError, match="Unsupported package manager"):
            detect_package_manager(override="apk")

    def test_detect_by_installed_binary_prefers_present_tool(self):
        def fake_which(name: str) -> str | None:
            return "/usr/bin/dnf" if name == "dnf" else None

        profile = detect_package_manager(which_fn=fake_which)
        assert profile.name == "dnf"
        assert get_pkg_clean_command(which_fn=fake_which) == "/usr/bin/dnf clean all"

    def test_detect_from_os_release_when_which_returns_none(self, tmp_path):
        os_rel = tmp_path / "os-release"
        os_rel.write_text('ID=almalinux\nID_LIKE="rhel centos fedora"\n', encoding="utf-8")
        profile = detect_package_manager(os_release_path=os_rel, which_fn=lambda _: None)
        assert profile.name == "dnf"

    def test_resolve_binary_uses_posix_path_when_available(self):
        assert resolve_binary("ip", "/usr/sbin/ip", which_fn=lambda _: "/usr/bin/ip") == "/usr/bin/ip"
        assert resolve_binary("ip", "/usr/sbin/ip", which_fn=lambda _: None) == "/usr/sbin/ip"


class TestSudoersGeneration:
    def test_generate_sudoers_for_rhel_dnf(self):
        fake_paths = {
            "ip": "/usr/sbin/ip",
            "nmcli": "/usr/bin/nmcli",
            "modprobe": "/usr/sbin/modprobe",
            "systemctl": "/usr/bin/systemctl",
            "journalctl": "/usr/bin/journalctl",
            "dnf": "/usr/bin/dnf",
        }
        content = generate_sudoers(
            user="sysadmin-agent",
            iface="wlP9s9",
            allowed_services=["httpd", "postgresql.service"],
            domains=["systemd", "disk"],
            pkg_manager="dnf",
            which_fn=fake_paths.get,
        )
        assert "RHEL / Rocky / Alma / Fedora (dnf)" in content
        assert "/usr/bin/systemctl restart httpd.service" in content
        assert "/usr/bin/systemctl restart postgresql.service" in content
        assert "/usr/bin/systemctl reload" not in content
        assert "/usr/bin/dnf clean all" in content
        assert "SYSADMIN_WIFI_L1" not in content
        assert "sysadmin-agent ALL=(root) NOPASSWD: SYSADMIN_SYSTEMD, SYSADMIN_DISK" in content

    def test_generate_sudoers_for_arch_pacman(self):
        fake_paths = {
            "journalctl": "/usr/bin/journalctl",
            "paccache": "/usr/bin/paccache",
        }
        content = generate_sudoers(
            user="sysadmin-agent",
            domains=["disk"],
            pkg_manager="pacman",
            which_fn=fake_paths.get,
        )
        assert "/usr/bin/paccache -rk2" in content
        assert "sysadmin-agent ALL=(root) NOPASSWD: SYSADMIN_DISK" in content


class TestMultiDistroExecutorAndDiskPlugin:
    def test_executor_pkg_cache_clean_uses_distro_override(self, tmp_path):
        audit = AuditLogger(str(tmp_path / "audit.jsonl"))
        executor = SecureExecutor(audit, dry_run=True, pkg_manager="dnf")
        built = executor._build_cmds_for_target("pkg_cache_clean", "/")
        assert built is not None
        param_key, cmds = built
        assert param_key == "mount"
        assert cmds == [["/usr/bin/sudo", "-n", "/usr/bin/dnf", "clean", "all"]]
        assert executor._build_cmds_for_target("pkg_cache_clean", "/data") is None

    def test_disk_plugin_uses_distro_cache_dir(self):
        plugin = DiskPlugin(pkg_manager="dnf")
        assert plugin.pkg_manager.cache_dir == "/var/cache/dnf"


class TestPhase1SecurityHardening:
    def test_http_helpers_reject_non_http_schemes_and_strip_whitespace(self):
        from sysadmin.shared import http

        with patch("sysadmin.shared.http._open_http") as mock_open:
            status, detail = http.http_get_text("file:///etc/passwd")
            assert status == 0
            assert "invalid url" in detail

            status2, _ = http.http_get_text("ftp://example.test/resource")
            assert status2 == 0

            with pytest.raises(ValueError, match="Invalid or unsupported HTTP"):
                http.http_post_status("file:///etc/passwd", {"a": 1})

            with pytest.raises(ValueError, match="Invalid or unsupported HTTP"):
                http.http_json_post("file:///etc/passwd", {"a": 1})

            mock_open.assert_not_called()

        class _FakeResp:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return False

            def read(self, _n=-1):
                return b'{"ok": true}'

        captured_urls: list[str] = []

        def fake_urlopen(req, timeout=None, allow_safe_redirects=False):
            captured_urls.append(req.full_url)
            return _FakeResp()

        with patch("sysadmin.shared.http._open_http", side_effect=fake_urlopen):
            assert http.http_get_text("  https://example.test/api/tags  ") == (200, '{"ok": true}')
            assert http.http_post_status("  https://example.test/hook  ", {"k": "v"}) == 200
            assert http.http_json_post("  https://example.test/json  ", {"k": "v"}) == (200, {"ok": True})

        assert captured_urls == [
            "https://example.test/api/tags",
            "https://example.test/hook",
            "https://example.test/json",
        ]

    def test_security_regexes_reject_trailing_newlines(self):
        from sysadmin.clients.chatops.models import _TOKEN_RE
        from sysadmin.clients.chatops.telegram_client import _CALLBACK_RE
        from sysadmin.services.incidents import _INCIDENT_ID_RE, _TARGET_RE
        from sysadmin.shared.validation import (
            SAFE_DRIVER_RE,
            SAFE_IFACE_RE,
            SAFE_SERVICE_RE,
            SAFE_USER_RE,
        )

        assert SAFE_USER_RE.match("sysadmin-agent") is not None
        assert SAFE_USER_RE.match("sysadmin-agent\n") is None
        assert SAFE_IFACE_RE.match("wlP9s9") is not None
        assert SAFE_IFACE_RE.match("wlP9s9\n") is None
        assert SAFE_DRIVER_RE.match("mt7925e") is not None
        assert SAFE_DRIVER_RE.match("mt7925e\n") is None
        assert SAFE_SERVICE_RE.match("nginx.service") is not None
        assert SAFE_SERVICE_RE.match("nginx.service\n") is None
        assert _TOKEN_RE.match("abcd1234") is not None
        assert _TOKEN_RE.match("abcd1234\n") is None
        assert _CALLBACK_RE.match("approve:abcd1234") is not None
        assert _CALLBACK_RE.match("approve:abcd1234\n") is None
        assert _INCIDENT_ID_RE.match("inc-001") is not None
        assert _INCIDENT_ID_RE.match("inc-001\n") is None
        assert _TARGET_RE.match("nginx.service") is not None
        assert _TARGET_RE.match("nginx.service\n") is None

    def test_write_text_atomic_cleans_up_tmp_on_non_oserror_failures(self, tmp_path):
        from sysadmin.shared.atomic_io import write_text_atomic

        target = tmp_path / "state.json"
        target.write_text("original", encoding="utf-8")

        with pytest.raises(UnicodeEncodeError):
            write_text_atomic(target, "\ud800", mode=0o600, fsync=False)
        assert target.read_text(encoding="utf-8") == "original"
        assert list(tmp_path.glob("*.tmp")) == []

        with pytest.raises(ValueError):
            write_text_atomic(target, "hello", mode=0o600, fsync=False, newline="INVALID")
        assert target.read_text(encoding="utf-8") == "original"
        assert list(tmp_path.glob("*.tmp")) == []

    def test_write_text_atomic_posix_restrictive_create_enforces_fchmod_and_closes_fd(self, tmp_path, monkeypatch):
        import os

        from sysadmin.shared import atomic_io

        target = tmp_path / "secret.json"
        events: list[tuple[str, int]] = []
        real_close = os.close

        def fake_fchmod(fd: int, mode: int) -> None:
            events.append(("fchmod", mode))

        def tracking_close(fd: int) -> None:
            events.append(("close", fd))
            real_close(fd)

        monkeypatch.setattr(atomic_io, "is_posix", lambda: True)
        monkeypatch.setattr(atomic_io.os, "fchmod", fake_fchmod, raising=False)
        monkeypatch.setattr(atomic_io.os, "close", tracking_close)

        # Case 1: fdopen raises ValueError -> raw fd must be closed and temp file unlinked
        def failing_fdopen(_fd: int, *_args, **_kwargs):
            raise ValueError("invalid newline")

        monkeypatch.setattr(atomic_io.os, "fdopen", failing_fdopen)
        with pytest.raises(ValueError, match="invalid newline"):
            atomic_io.write_text_atomic(target, "secret", mode=0o600, fsync=False, restrictive_create=True)

        assert ("fchmod", 0o600) in events
        assert any(kind == "close" for kind, _ in events)
        assert not target.exists()
        assert list(tmp_path.glob("*.tmp")) == []


class TestPhase2CorrectnessAndResilience:
    def test_generate_sudoers_and_doctor_reject_non_service_units_without_double_suffix(self):
        from sysadmin.config import AppConfig
        from sysadmin.services.doctor import _expected_sudoers_markers

        with pytest.raises(ValueError, match=r"Invalid systemd service.*\.service"):
            generate_sudoers(
                user="sysadmin-agent",
                allowed_services=["backup.timer"],
                domains=["systemd"],
            )

        cfg = AppConfig(domains=["systemd"], allowed_services=["nginx", "backup.timer"])
        markers = _expected_sudoers_markers(cfg, which_fn=lambda name: f"/usr/bin/{name}")
        assert "/usr/bin/systemctl restart nginx.service" in markers
        assert "/usr/bin/systemctl restart backup.timer" in markers
        assert "/usr/bin/systemctl restart backup.timer.service" not in markers

    def test_partition_service_units_parity_with_generate_sudoers_and_doctor(self):
        from sysadmin.config import AppConfig
        from sysadmin.services.doctor import _expected_sudoers_markers, _invalid_allowed_services
        from sysadmin.shared.units import partition_service_units

        valid, invalid = partition_service_units(
            ["nginx", "", "   ", "backup.timer", "nginx service", "foo;bar.service", "caddy.service"]
        )
        assert valid == ["nginx.service", "caddy.service"]
        assert invalid == [
            ("backup.timer", "backup.timer"),
            ("nginx service", "nginx service.service"),
            ("foo;bar.service", "foo;bar.service"),
        ]

        # Blank entries are skipped identically across generate_sudoers, _invalid_allowed_services, and markers
        sudoers_text = generate_sudoers(
            user="sysadmin-agent",
            allowed_services=["nginx", "", "   "],
            domains=["systemd"],
        )
        assert "/usr/bin/systemctl restart nginx.service" in sudoers_text
        blank_cfg = AppConfig(domains=["systemd"], allowed_services=["nginx", "", "   "])
        assert _invalid_allowed_services(blank_cfg) == []
        assert _expected_sudoers_markers(blank_cfg, which_fn=lambda name: f"/usr/bin/{name}") == [
            "/usr/bin/systemctl restart nginx.service"
        ]

        # Bare string is normalized as a single unit rather than iterated character-by-character
        assert partition_service_units("nginx") == (["nginx.service"], [])

        # Non-string entries are surfaced as invalid rather than silently dropped or coerced to valid units
        valid_mixed, invalid_mixed = partition_service_units([123, False, None, "nginx"])  # type: ignore[list-item]
        assert valid_mixed == ["nginx.service"]
        assert invalid_mixed == [("123", "123"), ("False", "False"), ("None", "None")]
        with pytest.raises(ValueError, match="Invalid systemd service '123'"):
            generate_sudoers(
                user="sysadmin-agent",
                allowed_services=[123],  # type: ignore[list-item]
                domains=["systemd"],
            )

    def test_ping_host_darwin_uses_ms_timeout_and_b_interface_flag(self):
        from sysadmin.shared.net import ping_host

        with (
            patch("sysadmin.shared.net.platform.system", return_value="Darwin"),
            patch("sysadmin.shared.net.subprocess.run") as mock_run,
        ):
            mock_run.return_value = subprocess.CompletedProcess(["ping"], 0)
            assert ping_host("192.168.1.1", iface="en0", timeout=3) is True
            cmd = mock_run.call_args[0][0]
            assert cmd == ["ping", "-b", "en0", "-c", "1", "-W", "3000", "192.168.1.1"]

    def test_notifier_dry_run_validates_webhook_url_scheme(self):
        from sysadmin.clients.notifier import EscalationNotifier

        notifier = EscalationNotifier(webhook_url="ftp://invalid.example.test/hook", dry_run=True)
        res_bad = notifier.send_detailed("nginx.service", "crash", domain="systemd")
        assert res_bad.notified is True
        assert res_bad.webhook_notified is False

        res_ok = notifier.send_detailed(
            "nginx.service",
            "crash",
            webhook_url="https://hooks.example.test/alert",
            domain="systemd",
        )
        assert res_ok.webhook_notified is True

    def test_ping_host_surfaces_programming_errors_while_catching_subprocess_and_os_errors(self):
        from sysadmin.shared.net import ping_host

        for exc in (
            subprocess.CalledProcessError(1, ["ping"]),
            subprocess.TimeoutExpired(["ping"], 2),
            FileNotFoundError("ping missing"),
        ):
            with patch("sysadmin.shared.net.subprocess.run", side_effect=exc):
                assert ping_host("127.0.0.1") is False

        with pytest.raises(TypeError):
            ping_host("127.0.0.1", timeout="bad")  # type: ignore[arg-type]

    def test_validate_http_url_and_redact_url_handle_malformed_hosts_ports_and_tokens(self):
        from sysadmin.shared import http

        bad_urls = [
            "http://[::1",
            "http://@",
            "http://:8080",
            "http://example.com:99999",
            "http://example.com:notaport",
            "https://example.com/a\nb",
            "https://example.com/has space",
            "https://example.com/c1\x9b31m",
            "https://example.com/bidi\u202etest",
            "https://example.com/line\u2028break",
            "",
            "   ",
        ]
        for bad in bad_urls:
            assert http.validate_http_url(bad) is False

        assert http.validate_http_url("http://[::1]:8080/api") is True
        assert http.validate_http_url("  https://hooks.example.test/path  ") is True

        status, detail = http.http_get_text("http://[::1")
        assert status == 0
        assert "invalid url" in detail

        assert http.redact_url("htps://hooks.slack.com/services/T00/B00/SECRET_TOKEN") == (
            "htps://hooks.slack.com/<redacted>"
        )
        assert "SECRET_TOKEN" not in http.redact_url("https://user:pass@example.com/hook/SECRET_TOKEN?key=1")
        assert "pass" not in http.redact_url("https://user:pass@example.com/hook/SECRET_TOKEN?key=1")
        assert http.redact_url("http://[::1/SECRET_TOKEN") == "http://<redacted>"
        assert http.redact_url("not-a-url") == "<unparseable>"

        # C0, DEL, C1, Unicode line breaks, and bidi controls must never survive into redacted output
        for bad_ctrl_url in (
            "https://evil\x1b[31mhost.test/hook?tok=SECRET",
            "https://evil\x00host.test/hook?tok=SECRET",
            "https://evil\x7fhost.test/hook?tok=SECRET",
            "https://evil\x9b31mhost.test/hook?tok=SECRET",
            "https://evil\u2028host.test/hook?tok=SECRET",
            "https://evil\u2029host.test/hook?tok=SECRET",
            "https://evil\u202ehost.test/hook?tok=SECRET",
            "https://evil\u2066host.test/hook?tok=SECRET",
        ):
            redacted = http.redact_url(bad_ctrl_url)
            assert "SECRET" not in redacted
            assert not any(ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F for ch in redacted)
            assert not any(ch in "\u2028\u2029\u202e\u2066" for ch in redacted)
        # Non-ASCII scheme on unparseable URL must not pass raw_scheme fallback
        assert http.redact_url("h\u00e9ttp://[::1/SECRET") == "<unparseable>"

    def test_redact_exception_and_http_get_text_hide_secrets_and_control_chars(self):
        import urllib.error

        from sysadmin.shared import http

        secret_url = "https://hooks.slack.com/services/T00/B00/SUPER_SECRET_TOKEN"
        raw_exc = RuntimeError(f"failed calling {secret_url}?retry=1\x1b[31m\nwith extra info")
        summary = http.redact_exception(raw_exc, secret_url)
        assert "RuntimeError" in summary
        assert "SUPER_SECRET_TOKEN" not in summary
        assert "retry=1" not in summary
        assert "https://hooks.slack.com/<redacted>" in summary
        assert not any(ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F for ch in summary)

        # Bare Telegram/Slack paths and explicit secrets are redacted while preserving HTTP code
        tg_err = urllib.error.HTTPError(
            "https://api.telegram.org/bot999999:REAL_BOT_TOKEN/sendMessage",
            401,
            "Unauthorized (/bot999999:REAL_BOT_TOKEN/sendMessage)",
            hdrs=None,  # type: ignore[arg-type]
            fp=None,
        )
        tg_summary = http.redact_exception(
            tg_err,
            "https://api.telegram.org/bot999999:REAL_BOT_TOKEN/sendMessage",
            secrets=("999999:REAL_BOT_TOKEN",),
        )
        assert "HTTPError" in tg_summary
        assert "HTTP 401" in tg_summary
        assert "REAL_BOT_TOKEN" not in tg_summary
        assert "https://api.telegram.org/<redacted>" in tg_summary

        # http_get_text redacts exception details containing secrets or query strings
        get_url = "https://ollama.example.test/api/tags?api_key=TOP_SECRET_KEY"
        with patch(
            "sysadmin.shared.http._open_http",
            side_effect=RuntimeError(f"connection reset for {get_url}\x1b[32m"),
        ):
            status, detail = http.http_get_text(get_url)
        assert status == 0
        assert "RuntimeError" in detail
        assert "TOP_SECRET_KEY" not in detail
        assert "https://ollama.example.test/<redacted>" in detail
        assert not any(ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F for ch in detail)

        # Pathless URLs must not double-redact into <redacted>/<redacted> or <redacted><redacted>
        for bare_url in ("https://hooks.slack.com", "https://hooks.slack.com/"):
            bare_summary = http.redact_exception(RuntimeError(f"failed calling {bare_url}"), bare_url)
            assert "<redacted>/<redacted>" not in bare_summary
            assert "<redacted><redacted>" not in bare_summary
            assert "https://hooks.slack.com/<redacted>" in bare_summary

        # Non-ASCII scheme URL still redacts via literal fallback without leaking secret path
        non_ascii_url = "h\u00e9ttp://[::1/SECRET_TOKEN"
        non_ascii_summary = http.redact_exception(RuntimeError(f"bad {non_ascii_url}"), non_ascii_url)
        assert "SECRET_TOKEN" not in non_ascii_summary
        assert "<unparseable>" in non_ascii_summary

        # Bare str passed to secrets= redacts full token; short (<8) secrets do not corrupt HTTP codes
        bare_secret_summary = http.redact_exception(
            RuntimeError("HTTP 401 token=999999:REAL_BOT_TOKEN\u2028forged\u202eline"),
            secrets="999999:REAL_BOT_TOKEN",
        )
        assert "REAL_BOT_TOKEN" not in bare_secret_summary
        assert "\u2028" not in bare_secret_summary
        assert "\u202e" not in bare_secret_summary
        short_secret_summary = http.redact_exception(RuntimeError("HTTP 401 Unauthorized"), secrets=("401",))
        assert "HTTP 401 Unauthorized" in short_secret_summary

    def test_write_text_atomic_falls_back_to_chmod_when_fchmod_raises_oserror(self, tmp_path, monkeypatch):
        from sysadmin.shared import atomic_io

        target = tmp_path / "metrics.prom"
        chmod_calls: list[tuple[str, int]] = []

        def failing_fchmod(_fd: int, _mode: int) -> None:
            raise OSError("fchmod unsupported on filesystem")

        def tracking_chmod(path, mode: int) -> None:
            chmod_calls.append((str(path), mode))

        monkeypatch.setattr(atomic_io, "is_posix", lambda: True)
        monkeypatch.setattr(atomic_io.os, "fchmod", failing_fchmod, raising=False)
        monkeypatch.setattr(atomic_io.os, "chmod", tracking_chmod)

        atomic_io.write_text_atomic(target, "metric 1\n", mode=0o644, fsync=False, restrictive_create=True)
        assert target.read_text(encoding="utf-8") == "metric 1\n"
        assert len(chmod_calls) == 1
        assert chmod_calls[0][1] == 0o644

    def test_sanitize_utf8_with_bytes_and_exclusive_file_lock_behavior(self, tmp_path):
        import threading
        from types import SimpleNamespace

        from sysadmin.shared import atomic_io

        clean, raw_bytes = atomic_io.sanitize_utf8_with_bytes("ok-\u00e9-bad-\udc80-\ud800")
        assert clean == "ok-\u00e9-bad-?-?"
        assert raw_bytes == clean.encode("utf-8")
        assert atomic_io.sanitize_utf8("bad-\udc80") == "bad-?"

        calls: list[tuple[str, int]] = []
        fake_fcntl = SimpleNamespace(
            LOCK_EX=2,
            LOCK_UN=8,
            flock=lambda fd, op: calls.append(("flock", op)),
        )
        lock = threading.Lock()
        target = tmp_path / "sub" / "state.json"
        # create_parent=False with missing parent skips flock and does not create directory
        with atomic_io.exclusive_file_lock(
            target,
            thread_lock=lock,
            create_parent=False,
            fcntl_module=fake_fcntl,
        ):
            assert not target.parent.exists()
        assert calls == []

        # create_parent=True acquires LOCK_EX and releases LOCK_UN
        with atomic_io.exclusive_file_lock(
            target,
            thread_lock=lock,
            create_parent=True,
            fcntl_module=fake_fcntl,
        ):
            assert calls == [("flock", 2)]
        assert calls == [("flock", 2), ("flock", 8)]
        assert (target.parent / ".state.json.lock").exists()

        # OSError from flock invokes callback and degrades gracefully
        seen_errors: list[OSError] = []
        failing_fcntl = SimpleNamespace(
            LOCK_EX=2,
            LOCK_UN=8,
            flock=MagicMock(side_effect=OSError("lockd down")),
        )
        with atomic_io.exclusive_file_lock(
            target,
            thread_lock=lock,
            create_parent=True,
            on_lock_unavailable=seen_errors.append,
            fcntl_module=failing_fcntl,
        ):
            entered = True
        assert entered is True
        assert len(seen_errors) == 1
        assert "lockd down" in str(seen_errors[0])

        # String path input works identically to Path input
        calls.clear()
        with atomic_io.exclusive_file_lock(
            str(target),
            thread_lock=lock,
            create_parent=True,
            fcntl_module=fake_fcntl,
        ):
            assert calls == [("flock", 2)]
        assert calls == [("flock", 2), ("flock", 8)]

        # lock_fd is closed BEFORE on_lock_unavailable runs, preventing fd leaks if callback raises
        events: list[str] = []
        orig_close = atomic_io.os.close

        def tracking_close(fd: int) -> None:
            events.append("close")
            orig_close(fd)

        def raising_callback(_exc: OSError) -> None:
            events.append("callback")
            raise RuntimeError("logging handler failed")

        with (
            patch.object(atomic_io.os, "close", side_effect=tracking_close),
            pytest.raises(RuntimeError, match="logging handler failed"),
            atomic_io.exclusive_file_lock(
                target,
                thread_lock=lock,
                create_parent=True,
                on_lock_unavailable=raising_callback,
                fcntl_module=failing_fcntl,
            ),
        ):
            pass
        assert events == ["close", "callback"]


class TestP06AtomicSudoersAndNoPredictableTmpPaths:
    def test_no_predictable_tmp_sysadmin_sudoers_paths_in_deploy_or_sysadmin(self):
        repo_root = Path(__file__).resolve().parent.parent
        ansible_tasks = (
            repo_root / "deploy" / "ansible" / "roles" / "sysadmin_agent" / "tasks" / "main.yml"
        ).read_text(encoding="utf-8")
        assert "/tmp/sysadmin-agent.sudoers" not in ansible_tasks
        assert 'content: "{{ _sudoers_out.stdout }}"' in ansible_tasks
        assert 'validate: "/usr/sbin/visudo -cf %s"' in ansible_tasks

        doctor_src = (repo_root / "sysadmin" / "services" / "doctor.py").read_text(encoding="utf-8")
        assert "/tmp/sysadmin.sudoers" not in doctor_src
        assert "mktemp" in doctor_src
        assert "trap" in doctor_src

        # No predictable /tmp/sysadmin* file paths anywhere under sysadmin/ or deploy/ansible/
        for base_dir in (repo_root / "sysadmin", repo_root / "deploy" / "ansible"):
            for path in base_dir.rglob("*"):
                if path.is_file() and path.suffix in (".py", ".yml", ".yaml", ".j2", ".sh"):
                    text = path.read_text(encoding="utf-8")
                    assert "/tmp/sysadmin.sudoers" not in text, f"Predictable /tmp path found in {path}"
                    assert "/tmp/sysadmin-agent.sudoers" not in text, f"Predictable /tmp path found in {path}"

    def test_cli_generate_sudoers_output_uses_atomic_0600_write_on_mktemp_file(self, tmp_path):
        import tempfile

        from sysadmin.shared import atomic_io

        fd, mktemp_path_str = tempfile.mkstemp(prefix="sudoers_test_", dir=str(tmp_path))
        os.close(fd)
        mktemp_path = Path(mktemp_path_str)

        with (
            patch.object(atomic_io, "write_text_atomic", wraps=atomic_io.write_text_atomic) as spy_write,
            patch.object(
                sys,
                "argv",
                [
                    "sysadmin",
                    "generate-sudoers",
                    "--user",
                    "sysadmin-agent",
                    "--domains",
                    "disk",
                    "--output",
                    str(mktemp_path),
                ],
            ),
        ):
            cli.main()

        spy_write.assert_called_once()
        _args, kwargs = spy_write.call_args
        assert kwargs["mode"] == 0o600
        assert kwargs["restrictive_create"] is True
        assert kwargs["newline"] == "\n"
        written = mktemp_path.read_text(encoding="utf-8")
        assert "SYSADMIN_DISK" in written
        assert "sysadmin-agent" in written

        # Symlink target must NOT be followed (os.replace replaces the symlink itself)
        victim = tmp_path / "victim.txt"
        victim.write_text("UNTOUCHED", encoding="utf-8")
        link_out = tmp_path / "sudoers_link"
        try:
            os.symlink(victim, link_out)
        except OSError:
            return
        with patch.object(
            sys,
            "argv",
            [
                "sysadmin",
                "generate-sudoers",
                "--user",
                "sysadmin-agent",
                "--domains",
                "disk",
                "--output",
                str(link_out),
            ],
        ):
            cli.main()
        assert victim.read_text(encoding="utf-8") == "UNTOUCHED"
        assert not link_out.is_symlink()
        assert "SYSADMIN_DISK" in link_out.read_text(encoding="utf-8")


class TestP110AndP111HttpHardeningAndTargetRegexes:
    def test_http_json_post_enforces_max_bytes_without_partial_json_parsing(self):
        from sysadmin.shared import http

        class _OversizedResp:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def read(self, n=-1):
                data = b'{"ok": true, "blob": "' + (b"x" * 200) + b'"}'
                return data if n < 0 else data[:n]

        with (
            patch("sysadmin.shared.http._open_http", return_value=_OversizedResp()),
            pytest.raises(ValueError, match="Response exceeded max_bytes"),
        ):
            http.http_json_post("https://example.test/api", {"a": 1}, max_bytes=64)

        # Exactly max_bytes succeeds cleanly
        exact_payload = b'{"ok":true}'

        class _ExactResp:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def read(self, n=-1):
                return exact_payload if n < 0 else exact_payload[:n]

        with patch("sysadmin.shared.http._open_http", return_value=_ExactResp()):
            status, body = http.http_json_post(
                "https://example.test/api", {"a": 1}, max_bytes=len(exact_payload)
            )
        assert status == 200
        assert body == {"ok": True}

    @pytest.mark.parametrize("status_code", [301, 302, 303, 307, 308])
    def test_http_post_rejects_redirects_without_leaking_headers_or_bot_token(self, status_code):
        import io
        import urllib.error
        import urllib.request

        from sysadmin.shared import http

        handler = http._NoRedirectHandler()
        req = urllib.request.Request(
            "https://api.telegram.org/bot12345:SECRET_BOT_TOKEN/sendMessage",
            data=b'{"chat_id":"1"}',
            headers={"Authorization": "Bearer SUPER_SECRET_TOKEN"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            handler.redirect_request(
                req,
                io.BytesIO(b""),
                status_code,
                "Redirect",
                {"Location": "https://evil.example.test/steal"},
                "https://evil.example.test/steal",
            )
        assert exc.value.code == status_code
        redacted = http.redact_exception(
            exc.value,
            req.full_url,
            secrets=("12345:SECRET_BOT_TOKEN", "SUPER_SECRET_TOKEN"),
        )
        assert "SECRET_BOT_TOKEN" not in redacted
        assert "SUPER_SECRET_TOKEN" not in redacted
        assert f"HTTP {status_code}" in redacted

    def test_http_get_redirect_handler_blocks_cross_host_and_https_downgrade_but_allows_same_host(self):
        import io
        import urllib.error
        import urllib.request

        from sysadmin.shared import http

        handler = http._SameHostNoDowngradeRedirectHandler()
        https_req = urllib.request.Request("https://ollama.local/api/tags", method="GET")

        # Cross-host redirect -> rejected
        with pytest.raises(urllib.error.HTTPError) as exc_cross:
            handler.redirect_request(
                https_req,
                io.BytesIO(b""),
                302,
                "Found",
                {"Location": "https://evil.test/api/tags"},
                "https://evil.test/api/tags",
            )
        assert exc_cross.value.code == 302

        # HTTPS -> HTTP downgrade on same host -> rejected
        with pytest.raises(urllib.error.HTTPError) as exc_down:
            handler.redirect_request(
                https_req,
                io.BytesIO(b""),
                301,
                "Moved",
                {"Location": "http://ollama.local/api/tags"},
                "http://ollama.local/api/tags",
            )
        assert exc_down.value.code == 301

        # Same-host HTTPS redirect -> allowed
        new_req = handler.redirect_request(
            https_req,
            io.BytesIO(b""),
            302,
            "Found",
            {"Location": "/v2/api/tags"},
            "/v2/api/tags",
        )
        assert new_req is not None
        assert new_req.full_url == "https://ollama.local/v2/api/tags"

    def test_target_validation_regexes_reject_leading_hyphens_and_traversal_and_accept_valid_targets(self):
        from sysadmin.plugins.monitor import NetworkMonitor
        from sysadmin.shared.validation import SAFE_DRIVER_RE, SAFE_IFACE_RE, SAFE_SERVICE_RE

        # Rejected leading hyphens and path traversal
        for bad_iface in ("-foo", "--help", "..", "../etc", "eth0..1", ".eth0", ":0"):
            assert SAFE_IFACE_RE.match(bad_iface) is None, f"Should reject iface {bad_iface!r}"
            with pytest.raises(ValueError, match="Invalid WiFi interface"):
                NetworkMonitor(bad_iface)

        for bad_driver in ("-foo", "--remove", "_drv", ".."):
            assert SAFE_DRIVER_RE.match(bad_driver) is None, f"Should reject driver {bad_driver!r}"

        for bad_service in ("-foo.service", "--help.service", "..service", "a..b.service", "../etc.service"):
            assert SAFE_SERVICE_RE.match(bad_service) is None, f"Should reject service {bad_service!r}"

        # Accepted valid VLANs, aliases, drivers, and instanced units
        for good_iface in ("wlP9s9", "eth0.100", "eth0:0", "br-lan0"):
            assert SAFE_IFACE_RE.match(good_iface) is not None, f"Should accept iface {good_iface!r}"
        for good_driver in ("mt7925e", "iwlwifi", "ath11k_pci", "rtw89-core"):
            assert SAFE_DRIVER_RE.match(good_driver) is not None, f"Should accept driver {good_driver!r}"
        for good_service in ("nginx.service", "nginx@site.service", "nginx@site.com.service", "pg-16.service"):
            assert SAFE_SERVICE_RE.match(good_service) is not None, f"Should accept service {good_service!r}"


