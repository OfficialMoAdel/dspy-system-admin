"""Tests for P3-4: Prometheus textfile collector metrics, Ansible role, and .deb/.rpm packaging."""
from __future__ import annotations

import errno
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib  # type: ignore[no-redef]

from sysadmin import cli
from sysadmin.clients.executor import SecureExecutor
from sysadmin.config import AppConfig
from sysadmin.plugins.base import DomainPlugin, IncidentEvent, PluginVerification
from sysadmin.services.metrics import (
    PrometheusTextfileExporter,
    render_prometheus_metrics,
    write_textfile_atomic,
)
from sysadmin.services.orchestrator import MultiDomainOrchestrator
from sysadmin.services.report import generate_report
from sysadmin.services.signatures import DiagnosisResult
from sysadmin.storage.audit import AuditLogger
from sysadmin.storage.state import StateStore

REPO_ROOT = Path(__file__).resolve().parent.parent


class _StubServicePlugin(DomainPlugin):
    name = "systemd"
    known_issues = "service_crash"
    remediation_tiers = ("service_restart",)
    allowed_action_names = ("service_restart",)

    def __init__(self, target: str = "nginx.service"):
        self.target = target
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
                recent_logs="nginx worker exited with status 1",
                auto_remediate_allowed=True,
            )
        ]

    def verify(self, target: str) -> PluginVerification:
        return PluginVerification(recovered=True, details={"unit": target, "active_state": "active"})

    def reset_target(self, target: str) -> None:
        pass


class TestPrometheusMetricsRenderingAndExport:
    def test_renders_all_counters_gauges_mttr_latency_and_live_state(self, tmp_path):
        now_dt = datetime(2026, 12, 23, 0, 0, 0, tzinfo=timezone.utc)
        t0 = now_dt - timedelta(minutes=10)
        audit_path = tmp_path / "audit.jsonl"

        records = [
            {
                "ts": t0.isoformat(),
                "incident_id": "inc-1",
                "mode": "enforce",
                "domain": "systemd",
                "target": "nginx.service",
                "event": "decision",
                "llm_latency_ms": 180.5,
                "diag": {"issue_detected": True, "issue_type": "service_crash", "severity": "critical"},
                "decision": {"action": "service_restart", "confidence": 0.95},
            },
            {
                "ts": (t0 + timedelta(seconds=1)).isoformat(),
                "incident_id": "inc-1",
                "mode": "enforce",
                "domain": "systemd",
                "target": "nginx.service",
                "event": "forensic_snapshot",
                "snapshot_path": "/tmp/inc-1.json",
            },
            {
                "ts": (t0 + timedelta(seconds=4)).isoformat(),
                "incident_id": "inc-1",
                "mode": "enforce",
                "domain": "systemd",
                "target": "nginx.service",
                "event": "action",
                "action": "service_restart",
                "success": True,
            },
            {
                "ts": (t0 + timedelta(seconds=12)).isoformat(),
                "incident_id": "inc-1",
                "mode": "enforce",
                "domain": "systemd",
                "target": "nginx.service",
                "event": "verification",
                "action": "service_restart",
                "recovered": True,
            },
            {
                "ts": (t0 + timedelta(seconds=20)).isoformat(),
                "incident_id": "inc-2",
                "mode": "enforce",
                "domain": "systemd",
                "target": "postgresql.service",
                "event": "config_drift",
                "window_sec": 900.0,
                "changed_files": [],
            },
            {
                "ts": (t0 + timedelta(seconds=21)).isoformat(),
                "incident_id": "inc-2",
                "mode": "enforce",
                "domain": "systemd",
                "target": "postgresql.service",
                "event": "correlated_hold",
                "held_by": ["disk:/"],
                "reason": "holding",
            },
            {
                "ts": (t0 + timedelta(seconds=22)).isoformat(),
                "incident_id": "inc-2",
                "mode": "enforce",
                "domain": "systemd",
                "target": "postgresql.service",
                "event": "human_resolution",
                "resolution": "resolved_manually",
                "reason": "fixed config",
                "recovered": True,
            },
        ]
        audit_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

        summary = generate_report(audit_path, days=0, now=now_dt)
        state = {
            "mode": "enforce",
            "targets": {
                "systemd:nginx.service": {"domain": "systemd", "target": "nginx.service", "halted": False, "escalated_until": 0.0},
                "disk:/": {"domain": "disk", "target": "/", "halted": True, "escalated_until": now_dt.timestamp() + 1800},
                "wifi:wlP9s9": {"domain": "wifi", "target": "wlP9s9", "halted": False, "escalated_until": now_dt.timestamp() + 300},
            },
            "chatops": {
                "tickets": {
                    "tok1": {"status": "pending"},
                    "tok2": {"status": "resolved"},
                }
            },
        }

        prom = render_prometheus_metrics(
            summary,
            state,
            now=now_dt.timestamp(),
            host='prod-"web"\\01',
        )

        # Label escaping according to Prometheus text exposition format
        assert 'host="prod-\\"web\\"\\\\01"' in prom
        assert 'sysadmin_decisions_total{outcome="issue_detected"} 1' in prom
        assert 'sysadmin_issues_by_type_total{issue_type="service_crash"} 1' in prom
        assert 'sysadmin_actions_executed_total{action="service_restart"} 1' in prom
        assert 'sysadmin_verifications_total{outcome="recovered"} 1' in prom
        assert "sysadmin_forensic_snapshots_total 1" in prom
        assert "sysadmin_config_drifts_total 1" in prom
        assert "sysadmin_correlated_holds_total 1" in prom
        assert "sysadmin_human_resolutions_total 1" in prom
        assert 'sysadmin_mttr_seconds{stat="p95"} 12' in prom
        assert 'sysadmin_llm_latency_ms{stat="p95"} 180.5' in prom
        assert "sysadmin_action_success_rate 1" in prom
        assert "sysadmin_recovery_rate 1" in prom
        assert "sysadmin_active_halts 1" in prom
        assert "sysadmin_active_cooldowns 1" in prom
        assert 'sysadmin_target_halted{domain="disk",target="/"} 1' in prom
        assert 'sysadmin_target_halted{domain="systemd",target="nginx.service"} 0' in prom
        assert 'sysadmin_chatops_tickets{status="pending"} 1' in prom
        assert 'sysadmin_chatops_tickets{status="resolved"} 1' in prom

    def test_atomic_write_enospc_safety_and_orchestrator_export(self, tmp_path):
        prom_path = tmp_path / "textfile" / "sysadmin.prom"
        assert write_textfile_atomic(prom_path, "# ok\nsysadmin_active_halts 0\n") is True
        assert prom_path.is_file()
        assert list(prom_path.parent.glob("*.tmp")) == []

        # ENOSPC / OSError never raises
        with patch("pathlib.Path.open", side_effect=OSError(errno.ENOSPC, "No space left on device")):
            assert write_textfile_atomic(prom_path, "test\n") is False

        # Orchestrator exports updated metrics automatically after run_once()
        audit_path = tmp_path / "audit.jsonl"
        state_path = tmp_path / "state.json"
        audit = AuditLogger(str(audit_path), mode="dry_run", simulated=True)
        store = StateStore(state_path)
        exe = SecureExecutor(audit, dry_run=True, allowed_services=["nginx.service"], automated=True)
        exporter = PrometheusTextfileExporter(
            output_path=prom_path,
            audit_path=audit_path,
            state_store=store,
            include_simulated=True,
        )
        orch = MultiDomainOrchestrator(
            plugins=[_StubServicePlugin("nginx.service")],
            executor=exe,
            audit=audit,
            diagnoser=MagicMock(
                return_value=DiagnosisResult(issue_detected=True, issue_type="service_crash", severity="critical")
            ),
            state_store=store,
            metrics_exporter=exporter,
            cooldown=0.0,
            post_reset_sleep=0.0,
            dry_run=True,
        )
        orch.run_once()
        written = prom_path.read_text(encoding="utf-8")
        assert 'sysadmin_actions_executed_total{action="service_restart"} 1' in written
        assert 'sysadmin_verifications_total{outcome="recovered"} 1' in written

    def test_cli_metrics_stdout_and_file_export_and_app_config(self, tmp_path, capsys):
        env_file = tmp_path / "metrics.env"
        prom_out = tmp_path / "node_exporter" / "sysadmin.prom"
        env_file.write_text(f"SYSADMIN_METRICS_PATH={prom_out}\n", encoding="utf-8")
        assert AppConfig.load(env_path=env_file, environ={}).metrics_path == str(prom_out)

        audit_path = tmp_path / "audit.jsonl"
        state_path = tmp_path / "state.json"

        # 1. Print to stdout
        with patch.object(
            sys,
            "argv",
            ["sysadmin", "metrics", "--audit-path", str(audit_path), "--state-path", str(state_path)],
        ):
            cli.main()
        stdout_text = capsys.readouterr().out
        assert "sysadmin_agent_info{" in stdout_text
        assert "sysadmin_active_halts 0" in stdout_text

        # 2. Write atomically to --output path
        with patch.object(
            sys,
            "argv",
            [
                "sysadmin",
                "metrics",
                "--audit-path",
                str(audit_path),
                "--state-path",
                str(state_path),
                "--output",
                str(prom_out),
            ],
        ):
            cli.main()
        assert prom_out.is_file()
        assert "sysadmin_agent_info{" in prom_out.read_text(encoding="utf-8")


class TestAnsibleRoleAndLinuxPackagingManifests:
    def test_ansible_role_layout_and_security_invariants(self):
        ansible_dir = REPO_ROOT / "deploy" / "ansible"
        role_dir = ansible_dir / "roles" / "sysadmin_agent"
        expected_files = [
            ansible_dir / "playbook.yml",
            role_dir / "defaults" / "main.yml",
            role_dir / "handlers" / "main.yml",
            role_dir / "tasks" / "main.yml",
            role_dir / "templates" / "env.j2",
            role_dir / "templates" / "sysadmin.service.j2",
            role_dir / "README.md",
        ]
        for f in expected_files:
            assert f.is_file(), f"Missing Ansible file: {f}"

        tasks_yml = (role_dir / "tasks" / "main.yml").read_text(encoding="utf-8")
        assert "systemd-journal" in tasks_yml
        assert 'mode: "0600"' in tasks_yml
        assert "no_log: true" in tasks_yml
        assert "/usr/sbin/visudo -cf %s" in tasks_yml
        assert 'mode: "0440"' in tasks_yml
        assert "semanage fcontext -a -t bin_t" in tasks_yml
        assert "restorecon -Rv" in tasks_yml
        assert "sysadmin doctor" in tasks_yml

        defaults_yml = (role_dir / "defaults" / "main.yml").read_text(encoding="utf-8")
        assert "sysadmin_agent_shadow_mode: true" in defaults_yml
        assert "sysadmin_agent_prometheus_enabled: false" in defaults_yml

        service_j2 = (role_dir / "templates" / "sysadmin.service.j2").read_text(encoding="utf-8")
        assert "--metrics-path" in service_j2
        assert "WantedBy=multi-user.target" in service_j2

    def test_deb_and_rpm_packaging_manifests_match_pyproject_version_and_security_rules(self):
        pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        version = pyproject["project"]["version"]

        pkg_dir = REPO_ROOT / "deploy" / "packaging"
        deb_control = (pkg_dir / "deb" / "control").read_text(encoding="utf-8")
        deb_postinst = (pkg_dir / "deb" / "postinst").read_text(encoding="utf-8")
        rpm_spec = (pkg_dir / "rpm" / "dspy-system-admin.spec").read_text(encoding="utf-8")
        build_sh = (pkg_dir / "build-packages.sh").read_text(encoding="utf-8")

        assert f"Version: {version}" in deb_control
        assert f"Version:        {version}" in rpm_spec

        for script in (deb_postinst, rpm_spec):
            assert "systemd-journal" in script
            assert "chmod 0600" in script
            assert "visudo -cf" in script
            assert "install -m 0440" in script
            assert "/etc/sudoers.d/sysadmin" in script

        # RPM spec applies SELinux bin_t labeling on RHEL-family enforcing hosts
        assert "semanage fcontext -a -t bin_t" in rpm_spec
        assert "restorecon -Rv" in rpm_spec

        # Builder script supports deb, rpm, and all
        assert "dpkg-deb --build" in build_sh
        assert "rpmbuild" in build_sh


class TestP07DeploymentAndPackagingHardening:
    def test_deb_prerm_guards_disable_on_remove_and_postinst_try_restarts(self):
        pkg_dir = REPO_ROOT / "deploy" / "packaging" / "deb"
        prerm = (pkg_dir / "prerm").read_text(encoding="utf-8")
        postinst = (pkg_dir / "postinst").read_text(encoding="utf-8")

        assert 'case "${1:-}" in' in prerm
        assert "remove)" in prerm
        assert "deconfigure)" in prerm
        assert "systemctl disable sysadmin.service" in prerm
        assert "[ -d /run/systemd/system ]" in postinst
        assert "systemctl try-restart --no-block sysadmin.service" in postinst

    def test_build_packages_sh_reads_repo_root_pyproject_not_cwd(self, tmp_path):
        import re
        import subprocess

        build_sh = (REPO_ROOT / "deploy" / "packaging" / "build-packages.sh").read_text(encoding="utf-8")
        assert 'sys.argv[1]' in build_sh
        assert '"${REPO_ROOT}/pyproject.toml"' in build_sh
        assert 'Path("pyproject.toml")' not in build_sh

        # Verify executing the exact Python snippet from a directory with a different pyproject.toml
        m = re.search(r"python3 -c '([^']+)'", build_sh)
        assert m is not None
        snippet = m.group(1)
        (tmp_path / "pyproject.toml").write_text('[project]\nversion = "9.9.9"\n', encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, "-c", snippet, str(REPO_ROOT / "pyproject.toml")],
            cwd=str(tmp_path),
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc.stdout.strip() == "2.0.0"

    def test_ansible_and_rpm_el9_python311_git_wifi_and_shadow_defaults(self):
        role_dir = REPO_ROOT / "deploy" / "ansible" / "roles" / "sysadmin_agent"
        tasks = (role_dir / "tasks" / "main.yml").read_text(encoding="utf-8")
        defaults = (role_dir / "defaults" / "main.yml").read_text(encoding="utf-8")
        env_j2 = (role_dir / "templates" / "env.j2").read_text(encoding="utf-8")
        service_j2 = (role_dir / "templates" / "sysadmin.service.j2").read_text(encoding="utf-8")
        unit_file = (REPO_ROOT / "deploy" / "sysadmin.service").read_text(encoding="utf-8")
        rpm_spec = (REPO_ROOT / "deploy" / "packaging" / "rpm" / "dspy-system-admin.spec").read_text(
            encoding="utf-8"
        )
        env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")

        # EL9 Python 3.11 + python3.11-pip gating without breaking Fedora/EL10+
        assert "python3.11" in tasks and "python3.11-pip" in tasks
        assert 'ansible_distribution != "Fedora"' in tasks
        assert "git" in tasks and "_sysadmin_needs_git" in tasks
        assert "sysadmin_agent_metrics_dir_manage_owner: false" in defaults
        assert "else omit" in tasks

        # WiFi Ansible variables + allowed_interfaces parity
        assert "sysadmin_agent_wifi_interface:" in defaults
        assert "sysadmin_agent_allowed_interfaces:" in defaults
        assert "sysadmin_agent_wifi_driver:" in defaults
        assert "SYSADMIN_WIFI_INTERFACE=" in env_j2
        assert "SYSADMIN_ALLOWED_INTERFACES=" in env_j2
        assert "SYSADMIN_WIFI_DRIVER=" in env_j2
        assert "--interface {{ sysadmin_agent_wifi_interface }}" in tasks
        assert "--wifi-driver {{ sysadmin_agent_wifi_driver }}" in tasks

        # RPM spec EL9 branching + trap cleanup
        assert "%if 0%{?rhel} == 9" in rpm_spec
        assert "Requires:       python3.11" in rpm_spec
        assert "Requires:       python3.11-pip" in rpm_spec
        assert "Requires:       python3 >= 3.10" in rpm_spec
        assert 'PYTHON_BIN="python3.11"' in rpm_spec
        assert "trap 'rm -f \"${TMP_SUDOERS}\"' EXIT" in rpm_spec

        # Shadow-first systemd unit without hardcoded --domains + aligned .env.example
        assert "--shadow" in unit_file
        assert "--domains" not in unit_file
        assert "--domains" not in service_j2
        assert "LLM_MODEL=ollama_chat/qwen3:1.7b" in env_example
        assert "SYSADMIN_DOMAINS=systemd,disk" in env_example


class TestP14PrometheusCacheCooldownsAndCliSiblingPaths:
    def test_idle_daemon_ticks_zero_audit_reparses_and_external_ack_rewrites_immediately(self, tmp_path):
        from sysadmin.services import metrics as metrics_mod

        audit_path = tmp_path / "audit.jsonl"
        state_path = tmp_path / "state.json"
        prom_path = tmp_path / "sysadmin.prom"

        audit = AuditLogger(str(audit_path), mode="enforce")
        audit.log_decision(
            diag={"issue_detected": True, "issue_type": "service_crash", "severity": "critical"},
            decision={"action": "service_restart", "confidence": 0.9},
            reason="crashed",
            domain="systemd",
            target="nginx.service",
            incident_id="inc-cache-1",
        )
        store = StateStore(state_path)
        store.save(
            {
                "version": 1,
                "mode": "enforce",
                "targets": {
                    "systemd:nginx.service": {
                        "domain": "systemd",
                        "target": "nginx.service",
                        "halted": True,
                        "escalated_until": 9999.0,
                        "last_action_ts": 1000.0,
                    }
                },
            }
        )

        clock = [1000.0]
        exporter = PrometheusTextfileExporter(
            output_path=prom_path,
            audit_path=audit_path,
            state_store=store,
            cooldown=300.0,
            clock=lambda: clock[0],
        )

        with (
            patch.object(metrics_mod, "generate_report", wraps=metrics_mod.generate_report) as spy_report,
            patch.object(metrics_mod, "write_textfile_atomic", wraps=metrics_mod.write_textfile_atomic) as spy_write,
        ):
            # Initial export parses audit once and writes .prom
            assert exporter.export() is True
            assert spy_report.call_count == 1
            assert spy_write.call_count == 1
            assert "sysadmin_active_halts 1" in prom_path.read_text(encoding="utf-8")

            # 10 idle daemon ticks (5s apart = 50s < 60s) -> 0 audit reparses AND 0 .prom rewrites
            for _ in range(10):
                clock[0] += 5.0
                assert exporter.export() is True
            assert spy_report.call_count == 1
            assert spy_write.call_count == 1

            # External CLI `sysadmin ack` modifies state.json ONLY -> immediate .prom rewrite, STILL 0 audit reparses!
            ok, _msg = store.ack("systemd:nginx.service")
            assert ok is True
            clock[0] += 1.0
            assert exporter.export() is True
            assert spy_report.call_count == 1
            assert spy_write.call_count == 2
            assert "sysadmin_active_halts 0" in prom_path.read_text(encoding="utf-8")

            # After >= 60s idle, timestamp refreshes with STILL 0 audit reparses
            clock[0] += 65.0
            assert exporter.export() is True
            assert spy_report.call_count == 1
            assert spy_write.call_count == 3

    def test_window_days_emits_gauge_type_and_ages_out_after_cache_ttl(self, tmp_path):
        audit_path = tmp_path / "audit.jsonl"
        prom_path = tmp_path / "window.prom"

        t0 = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
        audit_path.write_text(
            json.dumps(
                {
                    "ts": t0.isoformat(),
                    "event": "error",
                    "domain": "systemd",
                    "target": "nginx.service",
                    "stage": "poll:systemd",
                    "error": "boom",
                }
            )
            + "\n",
            encoding="utf-8",
        )

        # Within 1-day window -> error counted and typed as gauge
        clock = [t0.timestamp() + 3600.0]
        exporter = PrometheusTextfileExporter(
            output_path=prom_path,
            audit_path=audit_path,
            window_days=1.0,
            clock=lambda: clock[0],
        )
        prom1 = exporter.render()
        assert "# TYPE sysadmin_metrics_window_days gauge" in prom1
        assert "sysadmin_metrics_window_days 1" in prom1
        assert "# TYPE sysadmin_window_errors gauge" in prom1
        assert "sysadmin_window_errors 1" in prom1
        # OpenMetrics compliance: _total suffix is NEVER emitted with gauge type
        assert "_total gauge" not in prom1

        # Advance 2 days past window -> TTL expired -> rolling gauge ages out to 0 even though audit file did not change
        clock[0] = t0.timestamp() + (2 * 86400.0) + 120.0
        prom2 = exporter.render()
        assert "# TYPE sysadmin_window_errors gauge" in prom2
        assert "sysadmin_window_errors 0" in prom2
        assert "_total gauge" not in prom2

        # All-time exporter (window_days=0) preserves counter families with _total suffix
        all_time_exporter = PrometheusTextfileExporter(
            output_path=tmp_path / "all_time.prom",
            audit_path=audit_path,
            window_days=0.0,
            clock=lambda: clock[0],
        )
        prom_all = all_time_exporter.render()
        assert "# TYPE sysadmin_errors_total counter" in prom_all
        assert "sysadmin_errors_total 1" in prom_all
        assert "sysadmin_window_errors" not in prom_all

    def test_active_cooldowns_supports_last_action_ts_and_corrupt_state_safely(self):
        now_ts = 5000.0
        state = {
            "mode": "enforce",
            "targets": {
                # Non-halted target in action cooldown under halt_until_ack=True
                "systemd:nginx.service": {
                    "domain": "systemd",
                    "target": "nginx.service",
                    "halted": False,
                    "escalated_until": 0.0,
                    "last_action_ts": now_ts - 60.0,
                },
                # Non-halted target in escalation cooldown
                "wifi:wlP9s9": {
                    "domain": "wifi",
                    "target": "wlP9s9",
                    "halted": False,
                    "escalated_until": now_ts + 200.0,
                    "last_action_ts": 0.0,
                },
                # Corrupt values must NOT crash with ValueError
                "disk:/": {
                    "domain": "disk",
                    "target": "/",
                    "halted": False,
                    "escalated_until": "corrupt-float",
                    "last_action_ts": "NaN",
                },
            },
        }
        prom = render_prometheus_metrics({}, state, now=now_ts, cooldown=300.0)
        assert "sysadmin_active_cooldowns 2" in prom
        assert "sysadmin_active_halts 0" in prom

    def test_cli_sibling_artifact_paths_and_list_actions_env_flags(self, tmp_path, capsys):
        work_dir = tmp_path / "run_artifacts"
        work_dir.mkdir()
        audit_path = work_dir / "test_audit.jsonl"
        sibling_state = work_dir / "state.json"
        sibling_forensics = work_dir / "forensics"
        sibling_forensics.mkdir()

        audit = AuditLogger(str(audit_path), mode="enforce")
        audit.log_decision(
            diag={"issue_detected": True, "issue_type": "service_crash", "severity": "critical"},
            decision={"action": "service_restart", "confidence": 0.9},
            reason="crashed",
            domain="systemd",
            target="nginx.service",
            incident_id="inc-sib-1",
        )
        (sibling_forensics / "inc-sib-1.json").write_text(
            json.dumps({"incident_id": "inc-sib-1", "probes": {"uptime": "up 10 days"}}),
            encoding="utf-8",
        )
        store = StateStore(sibling_state)
        store.save(
            {
                "version": 1,
                "mode": "enforce",
                "targets": {
                    "systemd:nginx.service": {
                        "domain": "systemd",
                        "target": "nginx.service",
                        "halted": True,
                        "halt_reason": "exhausted",
                        "halted_at": 100.0,
                        "escalated_until": 5000.0,
                        "last_action_ts": 100.0,
                    }
                },
            }
        )

        # 1. `sysadmin status --audit-path X` reads sibling state.json
        with patch.object(sys, "argv", ["sysadmin", "status", "--audit-path", str(audit_path), "--json"]):
            cli.main()
        status_out = json.loads(capsys.readouterr().out)
        assert Path(status_out["state_path"]) == sibling_state
        assert len(status_out["active_halts"]) == 1

        # 2. `sysadmin incidents --audit-path X --with-forensics` reads sibling forensics/
        with patch.object(
            sys,
            "argv",
            ["sysadmin", "incidents", "--audit-path", str(audit_path), "--days", "0", "--with-forensics", "--json"],
        ):
            cli.main()
        inc_out = json.loads(capsys.readouterr().out)
        assert inc_out["incidents"][0]["forensics"]["available"] is True
        assert "up 10 days" in inc_out["incidents"][0]["forensics"]["probes_excerpt"]["uptime"]

        # 3. `sysadmin metrics --audit-path X` reads sibling state.json
        with patch.object(sys, "argv", ["sysadmin", "metrics", "--audit-path", str(audit_path)]):
            cli.main()
        metrics_out = capsys.readouterr().out
        assert "sysadmin_active_halts 1" in metrics_out

        # 4. `sysadmin ack systemd:nginx.service --audit-path X` clears halt in sibling state.json
        with (
            patch.object(
                sys,
                "argv",
                ["sysadmin", "ack", "systemd:nginx.service", "--audit-path", str(audit_path)],
            ),
            pytest.raises(SystemExit) as exc,
        ):
            cli.main()
        assert exc.value.code == 0
        capsys.readouterr()
        assert store.load()["targets"]["systemd:nginx.service"]["halted"] is False

        # 5. `sysadmin list-actions --env-file ... --pkg-manager dnf` respects AppConfig & pkg_manager
        env_file = tmp_path / "list.env"
        env_file.write_text("SYSADMIN_ALLOWED_SERVICES=caddy.service\n", encoding="utf-8")
        with patch.object(
            sys,
            "argv",
            ["sysadmin", "list-actions", "--env-file", str(env_file), "--pkg-manager", "dnf"],
        ):
            cli.main()
        list_out = capsys.readouterr().out
        assert "/var/cache/dnf" in list_out
        assert "caddy.service" in list_out


class TestP25LinuxCIHardeningAndStateContention:
    def test_ci_workflow_validates_doctor_json_ansible_packaging_and_multiprocess_state(self):
        ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")

        # doctor --json must NOT swallow crashes with `|| true`
        assert "doctor --json || true" not in ci_text
        for key in (
            "service_user_journal_group",
            "journalctl_kernel_access",
            "env_file_permissions",
            "sudoers_rules",
            "llm_endpoint",
            "package_manager",
            "selinux_context",
        ):
            assert key in ci_text, f"CI doctor assertion missing check key: {key}"

        # Workflow-level least-privilege permissions and per-job timeout-minutes
        assert "permissions:\n  contents: read" in ci_text
        assert ci_text.count("timeout-minutes:") >= 3

        # Ansible syntax check & native packaging / EL9-EL10-Fedora macro verification (SIGPIPE-safe)
        assert "ansible-playbook --syntax-check" in ci_text
        assert "build-packages.sh" in ci_text
        assert "dpkg-deb --info" in ci_text
        assert "dpkg-deb --contents \"${DEB_FILE}\" | grep -q" not in ci_text
        assert "rpmspec -P --define 'rhel 9' \"${SPEC}\" | grep -q" not in ci_text
        assert "rpmspec -P --define 'rhel 9'" in ci_text
        assert "rpmspec -P --define 'rhel 10'" in ci_text
        assert "rpmspec -P --define 'fedora 41'" in ci_text

        # Multi-process state.json contention test extracted to checked-in, deadlock-safe script
        assert "scripts/verify_linux_flock_contention.py" in ci_text
        script_path = REPO_ROOT / "scripts" / "verify_linux_flock_contention.py"
        assert script_path.is_file()
        script_text = script_path.read_text(encoding="utf-8")
        assert "resolve_incident_manually" in script_text
        assert "multiprocessing" in script_text
        assert "p.terminate()" in script_text
        assert "p.kill()" in script_text

        # Ansible env.j2 coerces all boolean vars explicitly with `| bool`
        env_j2 = (
            REPO_ROOT / "deploy" / "ansible" / "roles" / "sysadmin_agent" / "templates" / "env.j2"
        ).read_text(encoding="utf-8")
        assert "(sysadmin_agent_deterministic_fallback | bool)" in env_j2
        assert "(sysadmin_agent_telegram_poll | bool)" in env_j2
        assert "(sysadmin_agent_slack_interactive | bool)" in env_j2

    def test_concurrent_state_json_ack_and_resolve_contention_preserves_all_updates(self, tmp_path):
        import concurrent.futures

        from sysadmin.services.chatops_service import ChatOpsManager
        from sysadmin.services.resolution_service import resolve_incident_manually

        state_path = tmp_path / "state.json"
        audit_path = tmp_path / "audit.jsonl"
        audit = AuditLogger(str(audit_path), mode="enforce")
        audit.log_decision(
            diag={"issue_detected": True, "issue_type": "service_crash", "severity": "critical"},
            decision={"action": "escalate", "confidence": 0.9},
            reason="crashed",
            domain="systemd",
            target="svc-res.service",
            incident_id="inc-conc-1",
        )
        chatops = ChatOpsManager(telegram_bot_token="tok", telegram_chat_id="55501")
        ticket = chatops.create_ticket(
            incident_id="inc-conc-1",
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

        def _ack(idx: int) -> bool:
            ok, _ = StateStore(state_path).ack(f"systemd:svc-{idx}.service")
            return ok

        def _resolve() -> bool:
            res = resolve_incident_manually(
                ref=ticket.token,
                reason="concurrent thread resolution",
                actor="ops",
                audit_path=audit_path,
                state_path=state_path,
                issue_type="service_config_error",
                severity="critical",
            )
            return res.halt_cleared

        with concurrent.futures.ThreadPoolExecutor(max_workers=7) as pool:
            futs = [pool.submit(_ack, i) for i in range(6)]
            futs.append(pool.submit(_resolve))
            assert all(f.result(timeout=10) is True for f in futs)

        final = store.load()
        for i in range(6):
            entry = final["targets"][f"systemd:svc-{i}.service"]
            assert entry["halted"] is False
            assert entry["ack_seq"] == 1
            assert entry["last_action_ts"] == 0.0
        res_entry = final["targets"]["systemd:svc-res.service"]
        assert res_entry["halted"] is False
        assert res_entry["ack_seq"] == 1
        assert final["chatops"]["tickets"][ticket.token]["status"] == "resolved"
        assert final["chatops"]["tickets"][ticket.token]["verified_issue_type"] == "service_config_error"
