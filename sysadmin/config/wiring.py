"""Composition Root for wiring daemon plugins, collaborators, and MultiDomainOrchestrator."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..shared.units import normalize_unit_name
from .constants import VALID_DOMAINS
from .settings import AppConfig

if TYPE_CHECKING:
    from ..services.orchestrator import MultiDomainOrchestrator


@dataclass(frozen=True)
class DaemonOptions:
    """CLI-only runtime switches complementing ``AppConfig`` for ``sysadmin daemon``."""

    shadow: bool = False
    dry_run: bool = False
    simulate: bool = False
    no_state: bool = False
    no_forensics: bool = False
    no_config_drift: bool = False
    no_correlation: bool = False
    explicit_correlation_window: float | None = None
    no_chatops: bool = False
    skip_verify: bool = False


def resolve_mode_name(dry_run: bool, shadow: bool) -> str:
    """Return canonical audit mode string for daemon execution flags."""
    if shadow:
        return "shadow"
    if dry_run:
        return "dry_run"
    return "enforce"


def validate_daemon_config(cfg: AppConfig) -> None:
    """Validate daemon domains and WiFi interface whitelist, raising ``ValueError`` on error."""
    domains = cfg.domains
    if not domains:
        raise ValueError(f"At least one domain must be specified. Valid: {VALID_DOMAINS}")
    invalid = [d for d in domains if d not in VALID_DOMAINS]
    if invalid:
        raise ValueError(f"Unsupported domain(s): {invalid}. Valid: {VALID_DOMAINS}")
    if "wifi" in domains and cfg.wifi_interface not in cfg.allowed_interfaces:
        raise ValueError(
            f"Interface '{cfg.wifi_interface}' is not in allowed_interfaces whitelist "
            f"({sorted(cfg.allowed_interfaces)})"
        )


def build_daemon_orchestrator(
    cfg: AppConfig,
    options: DaemonOptions,
) -> MultiDomainOrchestrator:
    """Assemble plugins, storage, safety gates, and ``MultiDomainOrchestrator``."""
    from sysadmin.services import agent, orchestrator

    from ..clients.executor import SecureExecutor
    from ..plugins import DiskPlugin, SystemdPlugin, WiFiPlugin
    from ..services.chatops_service import ChatOpsManager
    from ..services.config_drift import ConfigDriftGate
    from ..services.metrics import PrometheusTextfileExporter
    from ..services.policy import PolicyEngine
    from ..storage.audit import AuditLogger
    from ..storage.forensics import DEFAULT_FORENSICS_DIR, ForensicCollector
    from ..storage.state import DEFAULT_STATE_PATH, StateStore

    domains = cfg.domains
    allowed_services = [normalize_unit_name(s) for s in cfg.allowed_services]
    ignored_services = [normalize_unit_name(s) for s in cfg.ignored_services]

    audit_mode = resolve_mode_name(dry_run=options.dry_run, shadow=options.shadow)
    audit = (
        AuditLogger(cfg.audit_path, mode=audit_mode, simulated=options.simulate)
        if cfg.audit_path
        else AuditLogger(mode=audit_mode, simulated=options.simulate)
    )
    executor = SecureExecutor(
        audit,
        dry_run=options.dry_run or options.shadow,
        allowed_services=allowed_services,
        allowed_interfaces=cfg.allowed_interfaces,
        wifi_driver=cfg.wifi_driver,
        pkg_manager=cfg.pkg_manager,
        automated=True,
    )

    plugins: list[Any] = []
    if "wifi" in domains:
        plugins.append(
            WiFiPlugin(
                iface=cfg.wifi_interface,
                gateway=cfg.gateway,
                max_failures=cfg.max_failures,
                simulate=options.simulate,
            )
        )
    if "systemd" in domains:
        plugins.append(
            SystemdPlugin(
                allowed_services=allowed_services,
                ignored_units=ignored_services,
                max_failures=cfg.max_failures,
                simulate=options.simulate,
            )
        )
    if "disk" in domains:
        plugins.append(
            DiskPlugin(
                mounts=cfg.disk_mounts,
                space_threshold=cfg.disk_space_threshold,
                inode_threshold=cfg.disk_inode_threshold,
                max_failures=cfg.max_failures,
                simulate=options.simulate,
                pkg_manager=cfg.pkg_manager,
            )
        )

    state_store = None
    if not options.no_state:
        resolved_state_path = cfg.state_path
        if not resolved_state_path and cfg.audit_path:
            resolved_state_path = str(Path(cfg.audit_path).expanduser().parent / "state.json")
        state_store = StateStore(resolved_state_path or DEFAULT_STATE_PATH)

    forensics = None
    if not options.no_forensics and not options.shadow:
        resolved_forensics_dir = cfg.forensics_dir
        if not resolved_forensics_dir and cfg.audit_path:
            resolved_forensics_dir = str(Path(cfg.audit_path).expanduser().parent / "forensics")
        forensics = ForensicCollector(
            output_dir=resolved_forensics_dir or DEFAULT_FORENSICS_DIR,
            simulate=options.simulate,
        )

    config_drift_gate = None
    if (
        "systemd" in domains
        and not options.no_config_drift
        and cfg.config_drift_window > 0
        and (not options.simulate or bool(cfg.config_drift_paths))
    ):
        config_drift_gate = ConfigDriftGate(
            service_paths=cfg.config_drift_paths or None,
            window_sec=cfg.config_drift_window,
            include_defaults=not options.simulate,
        )

    if options.no_correlation:
        effective_correlation_window = 0.0
    elif options.simulate and options.explicit_correlation_window is None:
        # In fast --simulate CLI smoke runs, keep causal ordering + root-cause holding active without multi-tick sleep
        effective_correlation_window = 0.0
    else:
        effective_correlation_window = cfg.correlation_window

    chatops = None
    if not options.no_chatops:
        candidate_chatops = ChatOpsManager(
            telegram_bot_token=cfg.telegram_bot_token,
            telegram_chat_id=cfg.telegram_chat_id,
            telegram_allowed_users=cfg.telegram_allowed_users,
            slack_webhook_url=cfg.slack_webhook_url,
            slack_bot_token=cfg.slack_bot_token,
            slack_channel=cfg.slack_channel,
            slack_signing_secret=cfg.slack_signing_secret,
            snooze_seconds=cfg.chatops_snooze_seconds,
            ticket_ttl=cfg.chatops_ticket_ttl,
            dry_run=options.dry_run,
            shadow=options.shadow,
        )
        if candidate_chatops.enabled:
            chatops = candidate_chatops

    metrics_exporter = None
    if cfg.metrics_path:
        metrics_exporter = PrometheusTextfileExporter(
            output_path=cfg.metrics_path,
            audit_path=audit.path,
            state_store=state_store,
            include_simulated=options.simulate,
        )

    diagnoser = agent.IncidentDiagnoser(compiled_path=cfg.compiled_agent_path or None)
    return orchestrator.MultiDomainOrchestrator(
        plugins=plugins,
        executor=executor,
        audit=audit,
        diagnoser=diagnoser,
        policy_engine=PolicyEngine(),
        interval=cfg.poll_interval,
        cooldown=cfg.cooldown,
        post_reset_sleep=cfg.post_reset_sleep,
        escalation_window=cfg.escalation_window,
        max_escalation_attempts=cfg.max_escalation_attempts,
        escalation_cooldown=cfg.escalation_cooldown,
        webhook_url=cfg.escalation_webhook_url,
        skip_verify=options.skip_verify,
        dry_run=options.dry_run,
        shadow=options.shadow,
        state_store=state_store,
        halt_until_ack=True,
        forensics=forensics,
        llm_failure_threshold=cfg.llm_failure_threshold,
        llm_alert_cooldown=cfg.llm_alert_cooldown,
        deterministic_fallback=cfg.deterministic_fallback,
        config_drift_gate=config_drift_gate,
        correlation_window=effective_correlation_window,
        enable_correlation=not options.no_correlation,
        chatops=chatops,
        metrics_exporter=metrics_exporter,
    )
