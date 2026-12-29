"""Tests for P3-4: Prometheus textfile collector metrics, Ansible role, and .deb/.rpm packaging."""
from __future__ import annotations

import errno
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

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
