"""CLI for DSPy self-healing sysadmin agent (v2.0.0)."""
from __future__ import annotations

import argparse
import contextlib
import json
import logging
import signal
import sys
import threading
from collections.abc import Callable
from pathlib import Path

from .config import AppConfig
from .config.constants import (
    ACTION_SPECS,
    VALID_DOMAINS,
    get_action_description,
)
from .shared.distro import PACKAGE_MANAGERS

log = logging.getLogger(__name__)


def _install_signal_handlers(stop_fn: Callable[[], None]) -> dict[int, object]:
    """Install graceful SIGINT/SIGTERM handlers when on the main thread; return previous handlers."""
    if threading.current_thread() is not threading.main_thread():
        return {}

    previous: dict[int, object] = {}

    def _handle(signum, _frame):
        try:
            sig_name = signal.Signals(signum).name
        except ValueError:
            sig_name = str(signum)
        log.info("Received %s; shutting down gracefully after current step...", sig_name)
        stop_fn()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            previous[int(sig)] = signal.getsignal(sig)
            signal.signal(sig, _handle)
        except (ValueError, OSError):
            pass
    return previous


def _restore_signal_handlers(previous: dict[int, object]) -> None:
    for signum, handler in previous.items():
        with contextlib.suppress(ValueError, OSError):
            signal.signal(signum, handler)  # type: ignore[arg-type]


def _load_app_config(args) -> AppConfig:
    cli_overrides = {
        "domains": getattr(args, "domains", None),
        "allowed_services": getattr(args, "allowed_services", None),
        "ignored_services": getattr(args, "ignored_services", None),
        "disk_mounts": getattr(args, "disk_mounts", None),
        "disk_threshold": getattr(args, "disk_threshold", None),
        "inode_threshold": getattr(args, "inode_threshold", None),
        "pkg_manager": getattr(args, "pkg_manager", None),
        "interface": getattr(args, "interface", None),
        "allowed_interfaces": getattr(args, "allowed_interfaces", None),
        "wifi_driver": getattr(args, "wifi_driver", None),
        "gateway": getattr(args, "gateway", None),
        "interval": getattr(args, "interval", None),
        "model": getattr(args, "model", None),
        "audit_path": getattr(args, "audit_path", None),
        "state_path": getattr(args, "state_path", None),
        "forensics_dir": getattr(args, "forensics_dir", None),
        "metrics_path": getattr(args, "metrics_path", None),
        "compiled_model": getattr(args, "compiled_model", None),
        "cooldown": getattr(args, "cooldown", None),
        "max_failures": getattr(args, "max_failures", None),
        "post_reset_sleep": getattr(args, "post_reset_sleep", None),
        "escalation_window": getattr(args, "escalation_window", None),
        "max_escalation_attempts": getattr(args, "max_escalation_attempts", None),
        "escalation_cooldown": getattr(args, "escalation_cooldown", None),
        "webhook_url": getattr(args, "webhook_url", None),
        "llm_failure_threshold": getattr(args, "llm_failure_threshold", None),
        "llm_alert_cooldown": getattr(args, "llm_alert_cooldown", None),
        "llm_timeout": getattr(args, "llm_timeout", None),
        "llm_max_retries": getattr(args, "llm_max_retries", None),
        "deterministic_fallback": getattr(args, "deterministic_fallback", None),
        "config_drift_window": getattr(args, "config_drift_window", None),
        "config_drift_paths": getattr(args, "config_drift_paths", None),
        "correlation_window": getattr(args, "correlation_window", None),
        "telegram_bot_token": getattr(args, "telegram_bot_token", None),
        "telegram_chat_id": getattr(args, "telegram_chat_id", None),
        "telegram_allowed_users": getattr(args, "telegram_allowed_users", None),
        "telegram_poll": False if getattr(args, "no_telegram_poll", False) else None,
        "slack_webhook_url": getattr(args, "slack_webhook_url", None),
        "slack_bot_token": getattr(args, "slack_bot_token", None),
        "slack_channel": getattr(args, "slack_channel", None),
        "slack_signing_secret": getattr(args, "slack_signing_secret", None),
        "slack_interactive": getattr(args, "slack_interactive", None),
        "chatops_snooze_seconds": getattr(args, "chatops_snooze_seconds", None),
        "chatops_ticket_ttl": getattr(args, "chatops_ticket_ttl", None),
    }
    try:
        return AppConfig.load(env_path=getattr(args, "env_file", None), cli_overrides=cli_overrides)
    except (FileNotFoundError, ValueError, TypeError) as e:
        log.error("%s", e)
        sys.exit(2)


def cmd_daemon(args):
    """Unified daemon entrypoint routing ALL domain combinations through MultiDomainOrchestrator."""
    from .config.wiring import (
        DaemonOptions,
        build_daemon_orchestrator,
        validate_daemon_config,
    )
    from .services import agent

    cfg = _load_app_config(args)
    try:
        validate_daemon_config(cfg)
    except ValueError as e:
        log.error("%s", e)
        sys.exit(2)

    try:
        agent.configure_lm(
            model=cfg.llm_model,
            temp=cfg.llm_temperature,
            max_tokens=cfg.llm_max_tokens,
            env_path=getattr(args, "env_file", None),
            config=cfg,
            cache=False,
            timeout=cfg.llm_timeout,
            num_retries=cfg.llm_max_retries,
        )
    except Exception as e:
        log.error("Failed to configure LLM: %s", e)
        sys.exit(1)

    options = DaemonOptions(
        shadow=bool(getattr(args, "shadow", False)),
        dry_run=bool(getattr(args, "dry_run", False)),
        simulate=bool(getattr(args, "simulate", False)),
        no_state=bool(getattr(args, "no_state", False)),
        no_forensics=bool(getattr(args, "no_forensics", False)),
        no_config_drift=bool(getattr(args, "no_config_drift", False)),
        no_correlation=bool(getattr(args, "no_correlation", False)),
        explicit_correlation_window=getattr(args, "correlation_window", None),
        no_chatops=bool(getattr(args, "no_chatops", False)),
        skip_verify=bool(getattr(args, "skip_verify", False)),
    )
    orch = build_daemon_orchestrator(cfg, options)
    prev_handlers = _install_signal_handlers(orch.stop)
    try:
        orch.run_loop(max_cycles=args.max_cycles)
    except KeyboardInterrupt:
        log.info("Shutting down multi-domain monitor...")
        orch.stop()
    finally:
        _restore_signal_handlers(prev_handlers)


def cmd_status(args):
    """Display active plugins, cooldowns, active escalation halts, and recent incidents."""
    from .config.wiring import resolve_artifact_paths
    from .services.status_service import collect_status_summary, format_status_summary

    cfg = _load_app_config(args)
    paths = resolve_artifact_paths(cfg)
    summary = collect_status_summary(
        state_path=paths.state_path,
        audit_path=paths.audit_path,
        cooldown=cfg.cooldown,
        default_domains=cfg.domains,
        limit=getattr(args, "limit", 5),
    )
    if getattr(args, "json", False):
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return
    print(format_status_summary(summary))


def cmd_ack(args):
    """Acknowledge and clear an active escalation halt (`<domain>:<target>` or `all`)."""
    from .config.wiring import resolve_artifact_paths
    from .storage.state import StateStore

    cfg = _load_app_config(args)
    paths = resolve_artifact_paths(cfg)
    store = StateStore(paths.state_path)
    try:
        ok, message = store.ack(args.target)
    except ValueError as e:
        log.error("%s", e)
        sys.exit(2)

    print(message)
    sys.exit(0 if ok else 1)


def cmd_resolve(args):
    """Record a verified human manual resolution label (for DSPy training) and clear any active halt."""
    from .config.wiring import resolve_artifact_paths
    from .services.resolution_service import ResolutionNotFoundError, resolve_incident_manually

    cfg = _load_app_config(args)
    paths = resolve_artifact_paths(cfg, audit_path=args.audit_path, state_path=args.state_path)
    try:
        res = resolve_incident_manually(
            ref=args.ref,
            reason=args.reason,
            actor=args.actor,
            audit_path=paths.audit_path,
            state_path=paths.state_path,
            issue_type=args.issue_type,
            severity=args.severity,
            action=args.action,
        )
    except (ValueError, TypeError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(2)
    except ResolutionNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print(
        f"Recorded verified human resolution for {res.canonical_target} (incident={res.incident_id}, "
        f"halt_cleared={res.halt_cleared}): {res.reason}"
    )


def cmd_report(args):
    """Summarize decisions, shadow would-have-executed actions, and escalations from audit.jsonl."""
    from .config.wiring import resolve_artifact_paths
    from .services.report import format_report, generate_report

    cfg = _load_app_config(args)
    paths = resolve_artifact_paths(cfg, audit_path=args.audit_path)
    summary = generate_report(
        audit_path=paths.audit_path,
        days=args.days,
        mode=args.mode,
        domain=args.domain,
        include_simulated=not args.exclude_simulated,
    )
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(format_report(summary))


def cmd_metrics(args):
    """Export Prometheus textfile collector metrics (`.prom` for `node_exporter`)."""
    from .config.wiring import resolve_artifact_paths
    from .services.metrics import PrometheusTextfileExporter
    from .storage.state import StateStore

    cfg = _load_app_config(args)
    paths = resolve_artifact_paths(cfg, audit_path=args.audit_path, state_path=args.state_path)
    store = StateStore(paths.state_path)
    out_path = args.output or cfg.metrics_path

    exporter = PrometheusTextfileExporter(
        output_path=out_path or "sysadmin.prom",
        audit_path=paths.audit_path,
        state_store=store,
        window_days=args.days,
        include_simulated=args.include_simulated,
        cooldown=cfg.cooldown,
    )
    if out_path:
        ok = exporter.export()
        if not ok:
            print(f"Error: Failed to write Prometheus metrics to {out_path}", file=sys.stderr)
            sys.exit(1)
        print(f"Exported Prometheus metrics to {out_path}")
    else:
        print(exporter.render(), end="")


def cmd_incidents(args):
    """Query correlated audit.jsonl incidents and optional forensic snapshots (read-only)."""
    from .config.wiring import resolve_artifact_paths
    from .services.incidents import format_incidents, query_incidents

    cfg = _load_app_config(args)
    paths = resolve_artifact_paths(cfg, audit_path=args.audit_path, forensics_dir=args.forensics_dir)
    try:
        result = query_incidents(
            audit_path=paths.audit_path,
            days=args.days,
            limit=args.limit,
            domain=args.domain,
            target=args.target,
            incident_id=args.incident_id,
            event=args.event,
            mode=args.mode,
            include_simulated=not args.exclude_simulated,
            with_forensics=args.with_forensics,
            forensics_dir=paths.forensics_dir,
        )
    except (ValueError, TypeError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(2)

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(format_incidents(result))


def cmd_doctor(args):
    """Run read-only preflight checks and exit non-zero on any [FAIL]."""
    from .services.doctor import format_doctor_report, has_failures, run_doctor

    cfg = _load_app_config(args)
    results = run_doctor(cfg, service_user=args.user)
    if args.json:
        print(json.dumps([r.to_dict() for r in results], ensure_ascii=False, indent=2))
    else:
        print(format_doctor_report(results))
    sys.exit(1 if has_failures(results) else 0)


def cmd_action(args):
    from .clients.executor import SecureExecutor
    from .shared.units import normalize_unit_name
    from .storage.audit import AuditLogger

    cfg = _load_app_config(args)
    spec = ACTION_SPECS[args.name]
    param_key = spec.param_key
    target = getattr(args, "target", None)
    if not target:
        if param_key == "iface":
            target = cfg.wifi_interface
        elif param_key == "mount":
            target = "/"
        else:
            log.error("--target is required for action '%s' (e.g. --target nginx.service)", args.name)
            sys.exit(2)
    if param_key == "service":
        target = normalize_unit_name(target)
    allowed_services = [normalize_unit_name(s) for s in cfg.allowed_services]
    from .config.wiring import resolve_artifact_paths

    paths = resolve_artifact_paths(cfg, audit_path=getattr(args, "audit_path", None))
    audit_mode = "dry_run" if args.dry_run else "enforce"
    audit = AuditLogger(paths.audit_path, mode=audit_mode)
    executor = SecureExecutor(
        audit,
        dry_run=args.dry_run,
        allowed_services=allowed_services,
        allowed_interfaces=cfg.allowed_interfaces,
        wifi_driver=cfg.wifi_driver,
        pkg_manager=cfg.pkg_manager,
        automated=False,
    )
    ok = executor.execute_for_target(args.name, target, "manual")
    sys.exit(0 if ok else 1)


def cmd_list_actions(args):
    from .shared.units import normalize_unit_name

    cfg = _load_app_config(args)
    print("Allowed actions:")
    for name, spec in ACTION_SPECS.items():
        if spec.param_key == "service":
            targets = [normalize_unit_name(s) for s in cfg.allowed_services]
        elif spec.param_key == "iface":
            targets = list(cfg.allowed_interfaces)
        else:
            targets = list(spec.allowed_targets)
        scope = "auto" if spec.auto_remediate else "manual-only"
        desc = get_action_description(spec, pkg_manager=cfg.pkg_manager)
        print(f"  [{spec.domain}/{scope}] {name} (Tier {spec.tier}): {desc}")
        print(f"    targets: {targets}")


def cmd_generate_sudoers(args):
    from .shared.distro import generate_sudoers
    from .shared.units import normalize_unit_name

    cfg = _load_app_config(args)
    domains = cfg.domains
    if not domains:
        log.error("At least one domain must be specified. Valid: %s", VALID_DOMAINS)
        sys.exit(2)
    invalid = [d for d in domains if d not in VALID_DOMAINS]
    if invalid:
        log.error("Unsupported domain(s): %s. Valid: %s", invalid, VALID_DOMAINS)
        sys.exit(2)

    allowed_services = [normalize_unit_name(s) for s in cfg.allowed_services]
    try:
        content = generate_sudoers(
            user=args.user,
            iface=cfg.wifi_interface,
            allowed_services=allowed_services,
            domains=domains,
            pkg_manager=cfg.pkg_manager,
            wifi_driver=cfg.wifi_driver,
            include_reload=bool(getattr(args, "include_reload", False)),
        )
    except ValueError as e:
        log.error("Invalid sudoers configuration: %s", e)
        sys.exit(2)

    if args.output:
        from .shared.atomic_io import write_text_atomic

        out_path = Path(args.output)
        write_text_atomic(out_path, content, mode=0o600, restrictive_create=True, newline="\n")
        print(f"Generated sudoers written to {out_path}")
        print(f"Validate on Linux: sudo visudo -cf {out_path}")
    else:
        print(content, end="")


def cmd_watchdog(args):
    import threading

    from .plugins.watchdog import DEFAULT_COOLDOWN as WATCHDOG_DEFAULT_COOLDOWN
    from .plugins.watchdog import run as run_watchdog
    from .storage.audit import AuditLogger

    cfg = _load_app_config(args)
    gateway = args.gateway if args.gateway is not None else cfg.gateway
    iface = args.interface if args.interface is not None else cfg.wifi_interface
    interval = max(1, int(args.interval if args.interval is not None else cfg.poll_interval))
    failures = max(1, int(args.failures if args.failures is not None else cfg.max_failures))
    # Intentionally uses the faster watchdog default cooldown (60s) rather than daemon's 300s
    # AppConfig.cooldown unless explicitly overridden via --cooldown.
    cooldown = max(0, int(args.cooldown if args.cooldown is not None else WATCHDOG_DEFAULT_COOLDOWN))
    post_reset_sleep = max(
        0,
        int(args.post_reset_sleep if args.post_reset_sleep is not None else cfg.post_reset_sleep),
    )
    from .config.wiring import resolve_artifact_paths

    paths = resolve_artifact_paths(cfg, audit_path=getattr(args, "audit_path", None))
    audit = AuditLogger(paths.audit_path, mode="enforce")

    stop_event = threading.Event()
    prev_handlers = _install_signal_handlers(stop_event.set)
    try:
        run_watchdog(
            gateway=gateway,
            iface=iface,
            interval=interval,
            max_failures=failures,
            cooldown=cooldown,
            post_reset_sleep=post_reset_sleep,
            max_cycles=getattr(args, "max_cycles", 0),
            stop_event=stop_event,
            audit=audit,
        )
    except ValueError as e:
        log.error("%s", e)
        sys.exit(2)
    except KeyboardInterrupt:
        log.info("Shutting down WiFi watchdog...")
        stop_event.set()
    finally:
        _restore_signal_handlers(prev_handlers)


def cmd_optimize(args):
    from .services.optimize import run_optimization

    cfg = _load_app_config(args)
    res = run_optimization(
        model=cfg.llm_model,
        target=args.target,
        optimizer_name=args.optimizer,
        train_n=args.train_n,
        val_n=args.val_n,
        test_n=args.test_n,
        max_demos=args.max_demos,
        max_rounds=args.max_rounds,
        output_path=args.output,
        env_path=args.env_file,
        config=cfg,
        use_cache=not getattr(args, "no_cache", False),
        audit_path=args.audit_dataset,
        max_audit_examples=getattr(args, "max_audit_examples", None),
        skip_eval=args.skip_eval,
        force_save=args.force_save,
        request_delay=args.request_delay,
        eval_retries=args.eval_retries,
        reflection_model=args.reflection_model,
        gepa_budget=args.gepa_budget,
        gepa_max_metric_calls=args.gepa_max_calls,
        num_threads=args.num_threads,
        report_md_path=args.report_md,
    )
    print("\nOptimization complete:")
    print(f"  Target:              {res['target']}")
    print(f"  Optimizer:           {res['optimizer']}")
    print(
        f"  Train / Val / Test:  {res['train_size']} / {res['val_size']} / {res['test_size']} "
        f"(audit added: {res['audit_examples_added']})"
    )
    if res["baseline_score"] is not None:
        print(f"  Baseline test score: {res['baseline_score'] * 100:.1f}%")
    if res["optimized_score"] is not None:
        print(f"  Optimized test score:{res['optimized_score'] * 100:.1f}%")
    print(f"  Saved artifact:      {res['output_path'] if res['saved'] else 'SKIPPED (below baseline)'}")
    if res.get("report_md_path"):
        print(f"  Markdown report:     {res['report_md_path']}")


def cmd_export_dataset(args):
    from .services.audit_dataset import export_audit_dataset

    count = export_audit_dataset(
        audit_path=args.audit_path,
        output_path=args.output,
        only_recovered=not args.include_failed,
        include_simulated=args.include_simulated,
        include_dry_run=args.include_dry_run,
        include_shadow=getattr(args, "include_shadow", False),
    )
    print(f"Exported {count} incidents from {args.audit_path} -> {args.output}")


def cmd_export_traces(args):
    from .services.teacher_export import export_teacher_traces

    cfg = _load_app_config(args)
    res = export_teacher_traces(
        model=cfg.llm_model,
        output_path=args.output,
        train_n=args.train_n,
        audit_path=args.audit_dataset,
        compiled_model=cfg.compiled_agent_path or None,
        env_path=args.env_file,
        config=cfg,
        request_delay=args.request_delay,
        max_retries=args.retries,
        include_metadata=not args.strip_metadata,
    )
    print("\nTeacher traces export complete (experimental):")
    print(f"  Teacher model:    {res['teacher_model']}")
    print(f"  Passed examples:  {res['passed_examples']} / {res['total_examples']}")
    print(f"  Rejected / Failed:{res['rejected_examples']} / {res['failed_calls']}")
    print(f"  Exported records: {res['exported_records']}")
    print(f"  Output JSONL:     {res['output_path']}")


def main():
    ap = argparse.ArgumentParser(prog="sysadmin")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    # daemon (defaults are None for env-backed fields so AppConfig resolves CLI > OS env > --env-file > defaults)
    p = sub.add_parser("daemon", help="Run DSPy self-healing monitor daemon (default: systemd,disk; opt-in: wifi)")
    p.add_argument("--domains", default=None, help="Comma-separated plugins to enable: systemd,disk,wifi")
    p.add_argument("--allowed-services", default=None, help="Comma-separated systemd services allowed for auto-remediation")
    p.add_argument("--ignored-services", default=None, help="Comma-separated systemd units to ignore")
    p.add_argument("--disk-mounts", default=None, help="Comma-separated disk mounts to monitor")
    p.add_argument("--disk-threshold", type=float, default=None)
    p.add_argument("--inode-threshold", type=float, default=None)
    p.add_argument(
        "--pkg-manager",
        choices=list(PACKAGE_MANAGERS.keys()),
        default=None,
        help="Override distro package manager (auto-detected by default)",
    )
    p.add_argument("--interface", default=None)
    p.add_argument("--allowed-interfaces", default=None, help="Comma-separated allowed WiFi interfaces")
    p.add_argument("--wifi-driver", default=None, help="Kernel driver name for Tier 3 reload (default: mt7925e)")
    p.add_argument("--gateway", default=None)
    p.add_argument("--interval", type=float, default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--env-file", default=None)
    p.add_argument("--audit-path", default=None)
    p.add_argument("--state-path", default=None, help="Path to persistent state.json")
    p.add_argument("--no-state", action="store_true", help="Disable state.json persistence")
    p.add_argument("--forensics-dir", default=None, help="Directory for pre-action forensic snapshots")
    p.add_argument("--no-forensics", action="store_true", help="Disable pre-action forensic snapshots")
    p.add_argument(
        "--metrics-path",
        default=None,
        help="Optional Prometheus node_exporter textfile collector .prom output path",
    )
    p.add_argument("--compiled-model", default=None)
    p.add_argument("--cooldown", type=float, default=None)
    p.add_argument("--max-failures", type=int, default=None)
    p.add_argument("--post-reset-sleep", type=float, default=None)
    p.add_argument("--escalation-window", type=float, default=None)
    p.add_argument("--max-escalation-attempts", type=int, default=None)
    p.add_argument("--escalation-cooldown", type=float, default=None)
    p.add_argument("--webhook-url", default=None)
    p.add_argument("--llm-failure-threshold", type=int, default=None)
    p.add_argument("--llm-alert-cooldown", type=float, default=None)
    p.add_argument("--llm-timeout", type=float, default=None, help="Per-attempt LLM request timeout in seconds (default: 30)")
    p.add_argument("--llm-max-retries", type=int, default=None, help="LLM retry count after initial attempt (default: 1)")
    p.add_argument(
        "--deterministic-fallback",
        action="store_true",
        default=None,
        help="Opt-in: allow safe deterministic fallback remediation when LLM is unreachable",
    )
    p.add_argument(
        "--config-drift-window",
        type=float,
        default=None,
        help="Seconds window for Config-Drift Gate (default: 900s / 15m; 0 disables)",
    )
    p.add_argument(
        "--config-drift-paths",
        default=None,
        help="Comma-separated service=/path mappings (e.g. nginx.service=/etc/nginx,postgresql.service=/etc/postgresql)",
    )
    p.add_argument(
        "--no-config-drift",
        action="store_true",
        help="Disable Config-Drift Gate for systemd services",
    )
    p.add_argument(
        "--correlation-window",
        type=float,
        default=None,
        help="Seconds aggregation window for cross-domain event correlation (default: 12s; 0 = same-tick only)",
    )
    p.add_argument(
        "--no-correlation",
        action="store_true",
        help="Disable cross-domain causal priority & root-cause holding",
    )
    p.add_argument("--telegram-bot-token", default=None, help="Telegram Bot API token for two-way ChatOps alerts")
    p.add_argument("--telegram-chat-id", default=None, help="Authorized Telegram chat ID for ChatOps alerts")
    p.add_argument(
        "--telegram-allowed-users",
        default=None,
        help="Optional comma-separated Telegram user IDs allowed to click action buttons",
    )
    p.add_argument(
        "--no-telegram-poll",
        action="store_true",
        help="Send-only Telegram alerts (skip getUpdates polling and omit interactive buttons)",
    )
    p.add_argument("--slack-webhook-url", default=None, help="Slack Incoming Webhook URL for Block Kit alerts")
    p.add_argument("--slack-bot-token", default=None, help="Slack Bot token for chat.postMessage interactive alerts")
    p.add_argument("--slack-channel", default=None, help="Slack channel ID/name (used with --slack-bot-token)")
    p.add_argument("--slack-signing-secret", default=None, help="Slack signing secret for interaction verification")
    p.add_argument(
        "--slack-interactive",
        action="store_true",
        default=None,
        help="Opt-in: include Slack Block Kit Approve/Snooze/Resolve buttons (requires external interaction handler)",
    )
    p.add_argument("--chatops-snooze-seconds", type=float, default=None, help="Snooze duration in seconds (default: 3600)")
    p.add_argument("--chatops-ticket-ttl", type=float, default=None, help="Approval ticket TTL in seconds (default: 3600)")
    p.add_argument("--no-chatops", action="store_true", help="Disable Telegram/Slack ChatOps integration")
    p.add_argument("--skip-verify", action="store_true")
    p.add_argument("--shadow", action="store_true", help="Shadow mode: collect & diagnose real telemetry without running sudo")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--simulate", action="store_true")
    p.add_argument("--max-cycles", type=int, default=0)
    p.set_defaults(func=cmd_daemon)

    # status
    p = sub.add_parser("status", help="Show active plugins, cooldowns, active halts, and recent incidents")
    p.add_argument("--env-file", default=None)
    p.add_argument("--state-path", default=None)
    p.add_argument("--audit-path", default=None)
    p.add_argument("--limit", type=int, default=5, help="Recent incidents to display")
    p.add_argument("--json", action="store_true", help="Emit JSON output")
    p.set_defaults(func=cmd_status)

    # ack
    p = sub.add_parser("ack", help="Acknowledge and clear an active escalation halt (<domain>:<target> or all)")
    p.add_argument("target", help="Target key '<domain>:<target>' (e.g. systemd:nginx.service, disk:/, wifi:wlP9s9) or 'all'")
    p.add_argument("--env-file", default=None)
    p.add_argument("--state-path", default=None)
    p.add_argument("--audit-path", default=None)
    p.set_defaults(func=cmd_ack)

    # resolve
    p = sub.add_parser(
        "resolve",
        help="Record a verified human manual resolution label (feeds DSPy audit_dataset) and clear halt",
    )
    p.add_argument("ref", help="ChatOps ticket token or exact incident_id from audit.jsonl")
    p.add_argument("--reason", required=True, help="Human root-cause / resolution explanation")
    p.add_argument("--issue-type", default=None, help="Optional verified IssueType label override")
    p.add_argument("--severity", choices=["critical", "warning", "none"], default=None)
    p.add_argument(
        "--action",
        default=None,
        help="Optional verified expected action label (inferred when omitted: 'none' for issue_type=none, otherwise 'escalate')",
    )
    p.add_argument("--actor", default="operator", help="Operator identifier recorded in audit.jsonl")
    p.add_argument("--audit-path", default=None)
    p.add_argument("--state-path", default=None)
    p.add_argument("--env-file", default=None)
    p.set_defaults(func=cmd_resolve)

    # report
    p = sub.add_parser("report", help="Summarize diagnoses, shadow would-have-run actions, and escalations from audit.jsonl")
    p.add_argument("--audit-path", default=None)
    p.add_argument("--env-file", default=None)
    p.add_argument("--days", type=float, default=7.0, help="Rolling lookback window in days (0 = all time)")
    p.add_argument("--mode", choices=["shadow", "enforce", "dry_run"], default=None)
    p.add_argument("--domain", choices=["systemd", "disk", "wifi"], default=None)
    p.add_argument("--exclude-simulated", action="store_true")
    p.add_argument("--json", action="store_true", help="Emit JSON output")
    p.set_defaults(func=cmd_report)

    # metrics
    p = sub.add_parser(
        "metrics",
        help="Render or atomically write Prometheus textfile collector metrics (.prom for node_exporter)",
    )
    p.add_argument("--audit-path", default=None)
    p.add_argument("--state-path", default=None)
    p.add_argument("--env-file", default=None)
    p.add_argument("--days", type=float, default=0.0, help="Lookback window in days (0 = all time, default for counters)")
    p.add_argument("--include-simulated", action="store_true")
    p.add_argument("--output", default=None, help="Write .prom atomically to path instead of stdout")
    p.set_defaults(func=cmd_metrics)

    # incidents
    p = sub.add_parser(
        "incidents",
        help="Query correlated audit.jsonl incident timelines and optional forensic snapshots (read-only)",
    )
    p.add_argument("--audit-path", default=None)
    p.add_argument("--forensics-dir", default=None)
    p.add_argument("--env-file", default=None)
    p.add_argument("--domain", default=None, help="Filter by domain (systemd, disk, wifi)")
    p.add_argument("--target", default=None, help="Filter by target (e.g. nginx.service, /, wlP9s9)")
    p.add_argument("--incident-id", default=None, help="Filter by exact incident_id")
    p.add_argument("--event", default=None, help="Require at least one event of this type")
    p.add_argument("--mode", default=None, help="Filter by mode (shadow, enforce, dry_run)")
    p.add_argument("--days", type=float, default=7.0, help="Rolling lookback window in days (0 = all time)")
    p.add_argument("--limit", type=int, default=20, help="Maximum incidents to return (1..200)")
    p.add_argument("--exclude-simulated", action="store_true")
    p.add_argument("--with-forensics", action="store_true", help="Attach linked forensic snapshot excerpts")
    p.add_argument("--json", action="store_true", help="Emit JSON output")
    p.set_defaults(func=cmd_incidents)

    # doctor
    p = sub.add_parser("doctor", help="Run read-only preflight host diagnostics with exact fix commands")
    p.add_argument("--env-file", default=None)
    p.add_argument("--domains", default=None)
    p.add_argument("--allowed-services", default=None)
    p.add_argument("--interface", default=None, help="WiFi interface to validate when wifi domain is enabled")
    p.add_argument("--wifi-driver", default=None, help="WiFi kernel driver name to validate in sudoers")
    p.add_argument("--pkg-manager", choices=list(PACKAGE_MANAGERS.keys()), default=None)
    p.add_argument("--user", default=None, help="Linux service user to check (defaults to current user)")
    p.add_argument("--json", action="store_true", help="Emit JSON output")
    p.set_defaults(func=cmd_doctor)

    # action
    p = sub.add_parser("action", help="Run specific whitelisted action")
    p.add_argument("name", choices=list(ACTION_SPECS.keys()))
    p.add_argument("--interface", default=None)
    p.add_argument("--allowed-interfaces", default=None)
    p.add_argument("--wifi-driver", default=None)
    p.add_argument("--target", default=None, help="Target service/mount/interface for the action")
    p.add_argument("--allowed-services", default=None)
    p.add_argument(
        "--pkg-manager",
        choices=list(PACKAGE_MANAGERS.keys()),
        default=None,
    )
    p.add_argument("--env-file", default=None)
    p.add_argument("--audit-path", default=None)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_action)

    # list-actions
    p = sub.add_parser("list-actions", help="List allowed tiered actions")
    p.add_argument("--env-file", default=None)
    p.add_argument(
        "--pkg-manager",
        choices=list(PACKAGE_MANAGERS.keys()),
        default=None,
        help="Override distro package manager for pkg_cache_clean description",
    )
    p.set_defaults(func=cmd_list_actions)

    # generate-sudoers
    p = sub.add_parser(
        "generate-sudoers",
        help="Generate distro-aware least-privilege sudoers file with absolute binary paths",
    )
    p.add_argument("--user", default="sysadmin-agent", help="Linux service user (default: sysadmin-agent)")
    p.add_argument("--interface", default=None, help="Allowed WiFi interface")
    p.add_argument("--wifi-driver", default=None, help="WiFi kernel driver name (default: mt7925e)")
    p.add_argument("--allowed-services", default=None, help="Comma-separated systemd services whitelist")
    p.add_argument(
        "--domains",
        default=None,
        help="Comma-separated domains to include (default: SYSADMIN_DOMAINS or systemd,disk)",
    )
    p.add_argument(
        "--pkg-manager",
        choices=list(PACKAGE_MANAGERS.keys()),
        default=None,
        help="Override distro package manager (auto-detected by default)",
    )
    p.add_argument("--env-file", default=None)
    p.add_argument("--output", default=None, help="Write sudoers to file instead of stdout")
    p.add_argument(
        "--include-reload",
        action="store_true",
        help="Opt-in: also include `systemctl reload <unit>` rules for manual `sysadmin action service_reload`",
    )
    p.set_defaults(func=cmd_generate_sudoers)

    # watchdog
    p = sub.add_parser("watchdog", help="Run fallback ping-based WiFi watchdog")
    p.add_argument("--env-file", default=None)
    p.add_argument("--audit-path", default=None, help="Optional audit.jsonl path for watchdog reset logging")
    p.add_argument("--gateway", default=None)
    p.add_argument("--interface", default=None)
    p.add_argument("--interval", type=int, default=None)
    p.add_argument("--failures", type=int, default=None)
    p.add_argument("--cooldown", type=int, default=None)
    p.add_argument("--post-reset-sleep", type=int, default=None)
    p.add_argument("--max-cycles", type=int, default=0)
    p.set_defaults(func=cmd_watchdog)

    # optimize
    p = sub.add_parser("optimize", help="Optimize DSPy diagnoser/agent (bootstrap/simba/gepa) and save compiled JSON")
    p.add_argument("--model", default=None)
    p.add_argument("--env-file", default=None)
    p.add_argument("--llm-timeout", type=float, default=None, help="Per-attempt LLM request timeout in seconds")
    p.add_argument("--llm-max-retries", type=int, default=None, help="LLM retry count after initial attempt")
    p.add_argument("--no-cache", action="store_true", help="Disable DSPy disk cache during optimization")
    p.add_argument("--target", choices=["agent", "diagnoser", "incident"], default="incident")
    p.add_argument("--optimizer", choices=["bootstrap", "simba", "gepa"], default="bootstrap")
    p.add_argument(
        "--train-n",
        type=int,
        default=1,
        help="Synthetic train repetitions for 'agent'/'diagnoser' targets (ignored for fixed 'incident' fixtures)",
    )
    p.add_argument(
        "--val-n",
        type=int,
        default=1,
        help="Synthetic val repetitions for 'agent'/'diagnoser' targets (ignored for fixed 'incident' fixtures)",
    )
    p.add_argument(
        "--test-n",
        type=int,
        default=1,
        help="Synthetic test repetitions for 'agent'/'diagnoser' targets (ignored for fixed 'incident' fixtures)",
    )
    p.add_argument("--max-demos", type=int, default=4)
    p.add_argument("--max-rounds", type=int, default=1)
    p.add_argument("--reflection-model", default=None, help="Optional stronger LM for GEPA reflection")
    p.add_argument("--gepa-budget", choices=["light", "medium", "heavy"], default="light")
    p.add_argument("--gepa-max-calls", type=int, default=None, help="Explicit GEPA max_metric_calls cap")
    p.add_argument("--num-threads", type=int, default=1)
    p.add_argument("--audit-dataset", default=None)
    p.add_argument(
        "--max-audit-examples",
        type=int,
        default=120,
        help="Cap stratified audit examples added to optimize splits (0 = unlimited, default: 120)",
    )
    p.add_argument("--output", default=None)
    p.add_argument("--report-md", default=None, help="Optional path to write a dated Markdown evaluation report")
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--force-save", action="store_true")
    p.add_argument("--request-delay", type=float, default=1.0)
    p.add_argument("--eval-retries", type=int, default=2)
    p.set_defaults(func=cmd_optimize)

    # export-traces
    p = sub.add_parser(
        "export-traces",
        help="[Experimental] Export strictly verified Teacher Traces to ChatML JSONL",
    )
    p.add_argument("--model", default=None, help="Teacher LM name (reads LLM_MODEL from .env)")
    p.add_argument("--env-file", default=None)
    p.add_argument("--llm-timeout", type=float, default=None, help="Per-attempt LLM request timeout in seconds")
    p.add_argument("--llm-max-retries", type=int, default=None, help="LLM retry count after initial attempt")
    p.add_argument("--train-n", type=int, default=2, help="Rounds of 6 synthetic scenarios")
    p.add_argument("--audit-dataset", default=None, help="Optional audit.jsonl path to include real verified incidents")
    p.add_argument("--compiled-model", default=None, help="Optional compiled DSPy artifact for teacher")
    p.add_argument("--output", default="artifacts/teacher_traces.jsonl")
    p.add_argument("--request-delay", type=float, default=1.0)
    p.add_argument("--retries", type=int, default=2)
    p.add_argument("--strip-metadata", action="store_true", help="Emit strict {messages: [...]} only (for OpenAI SFT)")
    p.set_defaults(func=cmd_export_traces)

    # export-dataset
    p = sub.add_parser("export-dataset", help="Export verified incidents from audit.jsonl to training JSONL")
    p.add_argument("--audit-path", required=True)
    p.add_argument("--output", default="artifacts/audit_dataset.jsonl")
    p.add_argument("--include-failed", action="store_true")
    p.add_argument("--include-simulated", action="store_true")
    p.add_argument("--include-dry-run", action="store_true")
    p.add_argument("--include-shadow", action="store_true", help="Include human-verified shadow-mode incidents")
    p.set_defaults(func=cmd_export_dataset)

    args = ap.parse_args()
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s: %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()
