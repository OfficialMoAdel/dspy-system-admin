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


@dataclass(frozen=True)
class ArtifactPaths:
    """Resolved artifact storage paths sharing sibling derivation from ``--audit-path``."""

    audit_path: str
    state_path: str
    forensics_dir: str


def resolve_artifact_paths(
    cfg: AppConfig | None = None,
    *,
    audit_path: str | Path | None = None,
    state_path: str | Path | None = None,
    forensics_dir: str | Path | None = None,
) -> ArtifactPaths:
    """Resolve ``audit_path``, sibling ``state_path``, and sibling ``forensics_dir`` consistently.

    When ``audit_path`` is explicitly specified (via CLI or ``AppConfig``) and ``state_path``
    or ``forensics_dir`` is omitted, derive sibling ``state.json`` and ``forensics/`` next to
    ``audit_path`` — matching ``sysadmin daemon --audit-path <path>`` across all CLI commands.
    """
    from ..storage.audit import DEFAULT_PATH as DEFAULT_AUDIT_PATH
    from ..storage.forensics import DEFAULT_FORENSICS_DIR
    from ..storage.state import DEFAULT_STATE_PATH

    raw_audit = audit_path if audit_path is not None else (cfg.audit_path if cfg is not None else None)
    raw_state = state_path if state_path is not None else (cfg.state_path if cfg is not None else None)
    raw_forensics = (
        forensics_dir if forensics_dir is not None else (cfg.forensics_dir if cfg is not None else None)
    )

    audit_parent = Path(raw_audit).expanduser().parent if raw_audit else None
    resolved_audit = str(raw_audit or DEFAULT_AUDIT_PATH)
    resolved_state = (
        str(raw_state)
        if raw_state
        else (str(audit_parent / "state.json") if audit_parent is not None else DEFAULT_STATE_PATH)
    )
    resolved_forensics = (
        str(raw_forensics)
        if raw_forensics
        else (str(audit_parent / "forensics") if audit_parent is not None else DEFAULT_FORENSICS_DIR)
    )
    return ArtifactPaths(
        audit_path=resolved_audit,
        state_path=resolved_state,
        forensics_dir=resolved_forensics,
    )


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
    from ..clients.executor import SecureExecutor
    from ..plugins import DiskPlugin, SystemdPlugin, WiFiPlugin
    from ..services import agent, orchestrator
    from ..services.chatops_service import ChatOpsManager
    from ..services.config_drift import ConfigDriftGate
    from ..services.metrics import PrometheusTextfileExporter
    from ..services.policy import PolicyEngine
    from ..services.target_state import OrchestratorRuntimeConfig
    from ..storage.audit import AuditLogger
    from ..storage.forensics import ForensicCollector
    from ..storage.state import StateStore

    domains = cfg.domains
    allowed_services = [normalize_unit_name(s) for s in cfg.allowed_services]
    ignored_services = [normalize_unit_name(s) for s in cfg.ignored_services]
    artifact_paths = resolve_artifact_paths(cfg)

    audit_mode = resolve_mode_name(dry_run=options.dry_run, shadow=options.shadow)
    audit = AuditLogger(artifact_paths.audit_path, mode=audit_mode, simulated=options.simulate)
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
        state_store = StateStore(artifact_paths.state_path)

    forensics = None
    if not options.no_forensics and not options.shadow:
        forensics = ForensicCollector(
            output_dir=artifact_paths.forensics_dir,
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
            telegram_poll=cfg.telegram_poll,
            slack_webhook_url=cfg.slack_webhook_url,
            slack_bot_token=cfg.slack_bot_token,
            slack_channel=cfg.slack_channel,
            slack_include_actions=cfg.slack_interactive,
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
            cooldown=cfg.cooldown,
        )

    diagnoser = agent.IncidentDiagnoser(compiled_path=cfg.compiled_agent_path or None)
    runtime_config = OrchestratorRuntimeConfig(
        interval=max(0.0, float(cfg.poll_interval)),
        cooldown=max(0.0, float(cfg.cooldown)),
        post_reset_sleep=max(0.0, float(cfg.post_reset_sleep)),
        escalation_window=cfg.escalation_window,
        max_escalation_attempts=cfg.max_escalation_attempts,
        escalation_cooldown=cfg.escalation_cooldown,
        webhook_url=cfg.escalation_webhook_url,
        skip_verify=options.skip_verify,
        dry_run=bool(options.dry_run),
        shadow=bool(options.shadow),
        halt_until_ack=True,
        llm_failure_threshold=max(1, int(cfg.llm_failure_threshold)),
        llm_alert_cooldown=max(0.0, float(cfg.llm_alert_cooldown)),
        deterministic_fallback=bool(cfg.deterministic_fallback),
        correlation_window=effective_correlation_window,
        enable_correlation=not options.no_correlation,
    )
    return orchestrator.MultiDomainOrchestrator(
        plugins=plugins,
        executor=executor,
        audit=audit,
        diagnoser=diagnoser,
        policy_engine=PolicyEngine(),
        state_store=state_store,
        forensics=forensics,
        config_drift_gate=config_drift_gate,
        chatops=chatops,
        metrics_exporter=metrics_exporter,
        runtime_config=runtime_config,
    )
