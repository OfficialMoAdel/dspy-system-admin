"""CLI for DSPy self-healing sysadmin agent (v2.0.0)."""
from __future__ import annotations

import argparse
import contextlib
import json
import logging
import signal
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

from .config import AppConfig
from .constants import (
    ALLOWED_ACTIONS,
    DEFAULT_GATEWAY,
    DEFAULT_INTERFACE,
)

log = logging.getLogger(__name__)


VALID_DOMAINS = ("systemd", "disk", "wifi")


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
        "deterministic_fallback": getattr(args, "deterministic_fallback", None),
        "config_drift_window": getattr(args, "config_drift_window", None),
        "config_drift_paths": getattr(args, "config_drift_paths", None),
        "correlation_window": getattr(args, "correlation_window", None),
        "telegram_bot_token": getattr(args, "telegram_bot_token", None),
        "telegram_chat_id": getattr(args, "telegram_chat_id", None),
        "telegram_allowed_users": getattr(args, "telegram_allowed_users", None),
        "slack_webhook_url": getattr(args, "slack_webhook_url", None),
        "slack_bot_token": getattr(args, "slack_bot_token", None),
        "slack_channel": getattr(args, "slack_channel", None),
        "slack_signing_secret": getattr(args, "slack_signing_secret", None),
        "chatops_snooze_seconds": getattr(args, "chatops_snooze_seconds", None),
        "chatops_ticket_ttl": getattr(args, "chatops_ticket_ttl", None),
    }
    try:
        return AppConfig.load(env_path=getattr(args, "env_file", None), cli_overrides=cli_overrides)
    except FileNotFoundError as e:
        log.error("%s", e)
        sys.exit(2)


def cmd_daemon(args):
    """Unified daemon entrypoint routing ALL domain combinations through MultiDomainOrchestrator."""
    from .agent import IncidentDiagnoser, configure_lm
    from .audit import AuditLogger
    from .chatops import ChatOpsManager
    from .config_drift import ConfigDriftGate
    from .executor import SecureExecutor
    from .forensics import DEFAULT_FORENSICS_DIR, ForensicCollector
    from .metrics import PrometheusTextfileExporter
    from .orchestrator import MultiDomainOrchestrator
    from .plugins import DiskPlugin, SystemdPlugin, WiFiPlugin, normalize_unit_name
    from .policy import PolicyEngine
    from .state import DEFAULT_STATE_PATH, StateStore

    cfg = _load_app_config(args)
    domains = cfg.domains
    if not domains:
        log.error("At least one domain must be specified. Valid: %s", VALID_DOMAINS)
        sys.exit(2)
    invalid = [d for d in domains if d not in VALID_DOMAINS]
    if invalid:
        log.error("Unsupported domain(s): %s. Valid: %s", invalid, VALID_DOMAINS)
        sys.exit(2)

    if "wifi" in domains and cfg.wifi_interface not in cfg.allowed_interfaces:
        log.error(
            "Interface '%s' is not in allowed_interfaces whitelist (%s)",
            cfg.wifi_interface,
            sorted(cfg.allowed_interfaces),
        )
        sys.exit(2)

    try:
        configure_lm(
            model=cfg.llm_model,
            temp=cfg.llm_temperature,
            max_tokens=cfg.llm_max_tokens,
            env_path=getattr(args, "env_file", None),
            config=cfg,
        )
    except Exception as e:
        log.error("Failed to configure LLM: %s", e)
        sys.exit(1)

    allowed_services = [normalize_unit_name(s) for s in cfg.allowed_services]
    ignored_services = [normalize_unit_name(s) for s in cfg.ignored_services]

    is_shadow = bool(getattr(args, "shadow", False))
    is_dry_run = bool(getattr(args, "dry_run", False))
    is_simulate = bool(getattr(args, "simulate", False))

    if is_shadow:
        audit_mode = "shadow"
    elif is_dry_run:
        audit_mode = "dry_run"
    else:
        audit_mode = "enforce"

    audit = (
        AuditLogger(cfg.audit_path, mode=audit_mode, simulated=is_simulate)
        if cfg.audit_path
        else AuditLogger(mode=audit_mode, simulated=is_simulate)
    )
    executor = SecureExecutor(
        audit,
        dry_run=is_dry_run or is_shadow,
        allowed_services=allowed_services,
        allowed_interfaces=cfg.allowed_interfaces,
        wifi_driver=cfg.wifi_driver,
        pkg_manager=cfg.pkg_manager,
        automated=True,
    )

    plugins = []
    if "wifi" in domains:
        plugins.append(
            WiFiPlugin(
                iface=cfg.wifi_interface,
                gateway=cfg.gateway,
                max_failures=cfg.max_failures,
                simulate=is_simulate,
            )
        )
    if "systemd" in domains:
        plugins.append(
            SystemdPlugin(
                allowed_services=allowed_services,
                ignored_units=ignored_services,
                max_failures=cfg.max_failures,
                simulate=is_simulate,
            )
        )
    if "disk" in domains:
        plugins.append(
            DiskPlugin(
                mounts=cfg.disk_mounts,
                space_threshold=cfg.disk_space_threshold,
                inode_threshold=cfg.disk_inode_threshold,
                max_failures=cfg.max_failures,
                simulate=is_simulate,
                pkg_manager=cfg.pkg_manager,
            )
        )

    state_store = None
    if not getattr(args, "no_state", False):
        resolved_state_path = cfg.state_path
        if not resolved_state_path and cfg.audit_path:
            resolved_state_path = str(Path(cfg.audit_path).expanduser().parent / "state.json")
        state_store = StateStore(resolved_state_path or DEFAULT_STATE_PATH)

    forensics = None
    if not getattr(args, "no_forensics", False) and not is_shadow:
        resolved_forensics_dir = cfg.forensics_dir
        if not resolved_forensics_dir and cfg.audit_path:
            resolved_forensics_dir = str(Path(cfg.audit_path).expanduser().parent / "forensics")
        forensics = ForensicCollector(
            output_dir=resolved_forensics_dir or DEFAULT_FORENSICS_DIR,
            simulate=is_simulate,
        )

    config_drift_gate = None
    no_config_drift = bool(getattr(args, "no_config_drift", False))
    if (
        "systemd" in domains
        and not no_config_drift
        and cfg.config_drift_window > 0
        and (not is_simulate or bool(cfg.config_drift_paths))
    ):
        config_drift_gate = ConfigDriftGate(
            service_paths=cfg.config_drift_paths or None,
            window_sec=cfg.config_drift_window,
            include_defaults=not is_simulate,
        )

    no_correlation = bool(getattr(args, "no_correlation", False))
    explicit_corr_window = getattr(args, "correlation_window", None)
    if no_correlation:
        effective_correlation_window = 0.0
    elif is_simulate and explicit_corr_window is None:
        # In fast --simulate CLI smoke runs, keep causal ordering + root-cause holding active without multi-tick sleep
        effective_correlation_window = 0.0
    else:
        effective_correlation_window = cfg.correlation_window

    chatops = None
    if not getattr(args, "no_chatops", False):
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
            dry_run=is_dry_run,
            shadow=is_shadow,
        )
        if candidate_chatops.enabled:
            chatops = candidate_chatops

    metrics_exporter = None
    if cfg.metrics_path:
        metrics_exporter = PrometheusTextfileExporter(
            output_path=cfg.metrics_path,
            audit_path=audit.path,
            state_store=state_store,
            include_simulated=is_simulate,
        )

    diagnoser = IncidentDiagnoser(compiled_path=cfg.compiled_agent_path or None)
    orch = MultiDomainOrchestrator(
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
        skip_verify=bool(getattr(args, "skip_verify", False)),
        dry_run=is_dry_run,
        shadow=is_shadow,
        state_store=state_store,
        halt_until_ack=True,
        forensics=forensics,
        llm_failure_threshold=cfg.llm_failure_threshold,
        llm_alert_cooldown=cfg.llm_alert_cooldown,
        deterministic_fallback=cfg.deterministic_fallback,
        config_drift_gate=config_drift_gate,
        correlation_window=effective_correlation_window,
        enable_correlation=not no_correlation,
        chatops=chatops,
        metrics_exporter=metrics_exporter,
    )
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
    from .audit import DEFAULT_PATH as DEFAULT_AUDIT_PATH
    from .state import DEFAULT_STATE_PATH, StateStore

    cfg = _load_app_config(args)
    state_path = cfg.state_path or DEFAULT_STATE_PATH
    audit_path = Path(cfg.audit_path or DEFAULT_AUDIT_PATH).expanduser()
    store = StateStore(state_path)
    state = store.load()
    now = time.time()

    targets = state.get("targets") or {}
    active_halts: list[dict] = []
    active_cooldowns: list[dict] = []

    for key, entry in sorted(targets.items()):
        if not isinstance(entry, dict):
            continue
        if entry.get("halted"):
            halted_at = float(entry.get("halted_at") or 0.0)
            elapsed = max(0, int(now - halted_at)) if halted_at > 0 else 0
            active_halts.append(
                {
                    "target": key,
                    "reason": entry.get("halt_reason", ""),
                    "elapsed_sec": elapsed,
                    "attempts": len(entry.get("attempts") or []),
                    "reminders": int(entry.get("reminder_count") or 0),
                }
            )
        last_ts = float(entry.get("last_action_ts") or 0.0)
        if last_ts > 0.0 and (now - last_ts) < cfg.cooldown:
            active_cooldowns.append(
                {
                    "target": key,
                    "remaining_sec": int(cfg.cooldown - (now - last_ts)),
                }
            )

    recent_incidents: list[dict] = []
    limit = max(1, int(getattr(args, "limit", 5)))
    if audit_path.is_file():
        lines = [ln.strip() for ln in audit_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for raw in reversed(lines):
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if rec.get("event") in ("decision", "escalation", "shadow_action", "llm_unavailable"):
                recent_incidents.append(rec)
                if len(recent_incidents) >= limit:
                    break
        recent_incidents.reverse()

    summary = {
        "state_path": str(store.path),
        "audit_path": str(audit_path),
        "updated_at": state.get("updated_at"),
        "mode": state.get("mode", "enforce"),
        "active_plugins": state.get("active_plugins") or cfg.domains,
        "active_halts": active_halts,
        "active_cooldowns": active_cooldowns,
        "recent_incidents": recent_incidents,
    }

    if getattr(args, "json", False):
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    print("SysAdmin Agent Status:")
    print(f"  State file:      {summary['state_path']}")
    print(f"  Last updated:    {summary['updated_at'] or 'never'}")
    print(f"  Mode:            {summary['mode']}")
    print(f"  Active plugins:  {', '.join(summary['active_plugins']) or 'none'}")

    print(f"\nActive Escalation Halts ({len(active_halts)}):")
    if not active_halts:
        print("  None")
    else:
        for h in active_halts:
            print(
                f"  - {h['target']} (halted {h['elapsed_sec']}s ago, attempts={h['attempts']}, "
                f"reminders={h['reminders']}): {h['reason']}"
            )
            print(f"    Clear with: sysadmin ack {h['target']}")

    print(f"\nActive Cooldowns ({len(active_cooldowns)}):")
    if not active_cooldowns:
        print("  None")
    else:
        for c in active_cooldowns:
            print(f"  - {c['target']}: {c['remaining_sec']}s remaining")

    print(f"\nRecent Incidents (last {len(recent_incidents)}):")
    if not recent_incidents:
        print("  None")
    else:
        for rec in recent_incidents:
            ev = rec.get("event")
            dom = rec.get("domain", "?")
            tgt = rec.get("target") or rec.get("interface") or "?"
            ts = rec.get("ts", "")
            detail = rec.get("would_execute") or rec.get("reason") or (rec.get("decision") or {}).get("action", "")
            print(f"  - [{ts}] {ev} {dom}:{tgt} -> {detail}")


def cmd_ack(args):
    """Acknowledge and clear an active escalation halt (`<domain>:<target>` or `all`)."""
    from .state import DEFAULT_STATE_PATH, StateStore

    cfg = _load_app_config(args)
    store = StateStore(cfg.state_path or DEFAULT_STATE_PATH)
    try:
        ok, message = store.ack(args.target)
    except ValueError as e:
        log.error("%s", e)
        sys.exit(2)

    print(message)
    sys.exit(0 if ok else 1)


def cmd_resolve(args):
    """Record a verified human manual resolution label (for DSPy training) and clear any active halt."""
    from .audit import DEFAULT_PATH as DEFAULT_AUDIT_PATH
    from .audit import AuditLogger
    from .chatops import ChatOpsManager, validate_human_labels
    from .incidents import query_incidents
    from .state import DEFAULT_STATE_PATH, StateStore, make_target_key

    cfg = _load_app_config(args)
    try:
        v_itype, v_sev, v_act = validate_human_labels(
            issue_type=args.issue_type,
            severity=args.severity,
            action=args.action,
        )
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(2)

    audit_path = args.audit_path or cfg.audit_path or DEFAULT_AUDIT_PATH
    state_path = args.state_path or cfg.state_path or DEFAULT_STATE_PATH
    store = StateStore(state_path)
    state = store.load()

    # 1. Try matching a persisted ChatOps ticket by token or incident_id
    chatops = ChatOpsManager()
    chatops.load_state_dict(state.get("chatops"))
    ticket = chatops.get_ticket(args.ref)

    incident_id: str | None = None
    domain: str | None = None
    target: str | None = None
    ticket_token: str | None = None
    correlation_id: str | None = None

    if ticket is not None:
        incident_id = ticket.incident_id
        domain = ticket.domain
        target = ticket.target
        ticket_token = ticket.token
        correlation_id = ticket.correlation_id
    else:
        # 2. Fallback: look up incident directly in audit.jsonl by exact incident_id
        try:
            q = query_incidents(audit_path=audit_path, days=0, limit=1, incident_id=args.ref)
        except (ValueError, TypeError) as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(2)
        if q["incidents"]:
            inc = q["incidents"][0]
            incident_id = inc["incident_id"]
            domain = inc["domain"]
            target = inc["target"]
            correlation_id = inc.get("correlation_id")

    if not incident_id or not domain or not target:
        print(f"Error: No matching ticket or incident found for '{args.ref}'.", file=sys.stderr)
        sys.exit(1)

    audit = AuditLogger(audit_path, mode="enforce", simulated=False)
    audit.log_human_resolution(
        domain=domain,
        target=target,
        resolution="resolved_manually",
        reason=args.reason,
        actor=f"cli:{args.actor}",
        verified_issue_type=v_itype,
        verified_severity=v_sev,
        verified_action=v_act or "escalate",
        recovered=True,
        ticket_token=ticket_token,
        incident_id=incident_id,
        correlation_id=correlation_id,
    )

    if ticket is not None:
        ticket.status = "resolved"
        ticket.resolved_by = f"cli:{args.actor}"
        ticket.resolution_reason = args.reason
        if v_itype is not None:
            ticket.verified_issue_type = v_itype
        if v_sev is not None:
            ticket.verified_severity = v_sev
        if v_act is not None:
            ticket.verified_action = v_act
        ticket.recovered = True
        state["chatops"] = chatops.to_state_dict()
        store.save(state)

    canonical = make_target_key(domain, target)
    ack_ok, _ack_msg = store.ack(canonical)
    print(
        f"Recorded verified human resolution for {canonical} (incident={incident_id}, "
        f"halt_cleared={ack_ok}): {args.reason}"
    )


def cmd_report(args):
    """Summarize decisions, shadow would-have-executed actions, and escalations from audit.jsonl."""
    from .audit import DEFAULT_PATH as DEFAULT_AUDIT_PATH
    from .report import format_report, generate_report

    cfg = _load_app_config(args)
    audit_path = args.audit_path or cfg.audit_path or DEFAULT_AUDIT_PATH
    summary = generate_report(
        audit_path=audit_path,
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
    from .audit import DEFAULT_PATH as DEFAULT_AUDIT_PATH
    from .metrics import PrometheusTextfileExporter
    from .state import DEFAULT_STATE_PATH, StateStore

    cfg = _load_app_config(args)
    audit_path = args.audit_path or cfg.audit_path or DEFAULT_AUDIT_PATH
    state_path = args.state_path or cfg.state_path or DEFAULT_STATE_PATH
    store = StateStore(state_path)
    out_path = args.output or cfg.metrics_path

    exporter = PrometheusTextfileExporter(
        output_path=out_path or "sysadmin.prom",
        audit_path=audit_path,
        state_store=store,
        window_days=args.days,
        include_simulated=args.include_simulated,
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
    from .audit import DEFAULT_PATH as DEFAULT_AUDIT_PATH
    from .forensics import DEFAULT_FORENSICS_DIR
    from .incidents import format_incidents, query_incidents

    cfg = _load_app_config(args)
    audit_path = args.audit_path or cfg.audit_path or DEFAULT_AUDIT_PATH
    forensics_dir = args.forensics_dir or cfg.forensics_dir or DEFAULT_FORENSICS_DIR
    try:
        result = query_incidents(
            audit_path=audit_path,
            days=args.days,
            limit=args.limit,
            domain=args.domain,
            target=args.target,
            incident_id=args.incident_id,
            event=args.event,
            mode=args.mode,
            include_simulated=not args.exclude_simulated,
            with_forensics=args.with_forensics,
            forensics_dir=forensics_dir,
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
    from .doctor import format_doctor_report, has_failures, run_doctor

    cfg = _load_app_config(args)
    results = run_doctor(cfg, service_user=args.user)
    if args.json:
        print(json.dumps([r.to_dict() for r in results], ensure_ascii=False, indent=2))
    else:
        print(format_doctor_report(results))
    sys.exit(1 if has_failures(results) else 0)


def cmd_action(args):
    from .audit import AuditLogger
    from .executor import SecureExecutor
    from .plugins import normalize_unit_name

    cfg = _load_app_config(args)
    spec = ALLOWED_ACTIONS[args.name]
    param_key = spec.get("param_key", "iface")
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
    audit_mode = "dry_run" if args.dry_run else "enforce"
    audit = (
        AuditLogger(cfg.audit_path, mode=audit_mode)
        if cfg.audit_path
        else AuditLogger(mode=audit_mode)
    )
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
    print("Allowed actions:")
    for name, spec in ALLOWED_ACTIONS.items():
        domain = spec.get("domain", "wifi")
        targets = spec.get("ifaces") or spec.get("allowed_targets") or []
        scope = "auto" if spec.get("auto_remediate", True) else "manual-only"
        print(f"  [{domain}/{scope}] {name} (Tier {spec.get('tier', 1)}): {spec['desc']}")
        print(f"    targets: {targets}")


def cmd_generate_sudoers(args):
    from .distro import generate_sudoers
    from .plugins import normalize_unit_name

    cfg = _load_app_config(args)
    domains = cfg.domains if getattr(args, "domains", None) is not None else ["systemd", "disk"]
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
        )
    except ValueError as e:
        log.error("Invalid sudoers configuration: %s", e)
        sys.exit(2)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(content, encoding="utf-8", newline="\n")
        print(f"Generated sudoers written to {out_path}")
        print(f"Validate on Linux: sudo visudo -cf {out_path}")
    else:
        print(content, end="")


def cmd_watchdog(args):
    from .watchdog import run as run_watchdog

    run_watchdog(
        gateway=args.gateway,
        iface=args.interface,
        interval=args.interval,
        max_failures=args.failures,
        cooldown=args.cooldown,
        post_reset_sleep=args.post_reset_sleep,
    )


def cmd_optimize(args):
    from .optimize import run_optimization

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
        audit_path=args.audit_dataset,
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
    from .audit_dataset import export_audit_dataset

    count = export_audit_dataset(
        audit_path=args.audit_path,
        output_path=args.output,
        only_recovered=not args.include_failed,
        include_simulated=args.include_simulated,
        include_dry_run=args.include_dry_run,
    )
    print(f"Exported {count} incidents from {args.audit_path} -> {args.output}")


def cmd_export_traces(args):
    from .teacher_export import export_teacher_traces

    cfg = _load_app_config(args)
    res = export_teacher_traces(
        model=cfg.llm_model,
        output_path=args.output,
        train_n=args.train_n,
        audit_path=args.audit_dataset,
        compiled_model=cfg.compiled_agent_path or None,
        env_path=args.env_file,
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
        choices=["apt", "dnf", "yum", "zypper", "pacman"],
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
    p.add_argument("--slack-webhook-url", default=None, help="Slack Incoming Webhook URL for Block Kit alerts")
    p.add_argument("--slack-bot-token", default=None, help="Slack Bot token for chat.postMessage interactive alerts")
    p.add_argument("--slack-channel", default=None, help="Slack channel ID/name (used with --slack-bot-token)")
    p.add_argument("--slack-signing-secret", default=None, help="Slack signing secret for interaction verification")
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
    p.add_argument("--action", default=None, help="Optional verified expected action label (default: escalate)")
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
    p.add_argument("--pkg-manager", choices=["apt", "dnf", "yum", "zypper", "pacman"], default=None)
    p.add_argument("--user", default=None, help="Linux service user to check (defaults to current user)")
    p.add_argument("--json", action="store_true", help="Emit JSON output")
    p.set_defaults(func=cmd_doctor)

    # action
    p = sub.add_parser("action", help="Run specific whitelisted action")
    p.add_argument("name", choices=list(ALLOWED_ACTIONS.keys()))
    p.add_argument("--interface", default=None)
    p.add_argument("--allowed-interfaces", default=None)
    p.add_argument("--wifi-driver", default=None)
    p.add_argument("--target", default=None, help="Target service/mount/interface for the action")
    p.add_argument("--allowed-services", default=None)
    p.add_argument(
        "--pkg-manager",
        choices=["apt", "dnf", "yum", "zypper", "pacman"],
        default=None,
    )
    p.add_argument("--env-file", default=None)
    p.add_argument("--audit-path", default=None)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_action)

    # list-actions
    p = sub.add_parser("list-actions", help="List allowed tiered actions")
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
    p.add_argument("--domains", default="systemd,disk", help="Comma-separated domains to include (default: systemd,disk)")
    p.add_argument(
        "--pkg-manager",
        choices=["apt", "dnf", "yum", "zypper", "pacman"],
        default=None,
        help="Override distro package manager (auto-detected by default)",
    )
    p.add_argument("--env-file", default=None)
    p.add_argument("--output", default=None, help="Write sudoers to file instead of stdout")
    p.set_defaults(func=cmd_generate_sudoers)

    # watchdog
    p = sub.add_parser("watchdog", help="Run fallback ping-based WiFi watchdog")
    p.add_argument("--gateway", default=DEFAULT_GATEWAY)
    p.add_argument("--interface", default=DEFAULT_INTERFACE)
    p.add_argument("--interval", type=int, default=10)
    p.add_argument("--failures", type=int, default=3)
    p.add_argument("--cooldown", type=int, default=60)
    p.add_argument("--post-reset-sleep", type=int, default=10)
    p.set_defaults(func=cmd_watchdog)

    # optimize
    p = sub.add_parser("optimize", help="Optimize DSPy diagnoser/agent (bootstrap/simba/gepa) and save compiled JSON")
    p.add_argument("--model", default=None)
    p.add_argument("--env-file", default=None)
    p.add_argument("--target", choices=["agent", "diagnoser", "incident"], default="incident")
    p.add_argument("--optimizer", choices=["bootstrap", "simba", "gepa"], default="bootstrap")
    p.add_argument("--train-n", type=int, default=1)
    p.add_argument("--val-n", type=int, default=1)
    p.add_argument("--test-n", type=int, default=1)
    p.add_argument("--max-demos", type=int, default=4)
    p.add_argument("--max-rounds", type=int, default=1)
    p.add_argument("--reflection-model", default=None, help="Optional stronger LM for GEPA reflection")
    p.add_argument("--gepa-budget", choices=["light", "medium", "heavy"], default="light")
    p.add_argument("--gepa-max-calls", type=int, default=None, help="Explicit GEPA max_metric_calls cap")
    p.add_argument("--num-threads", type=int, default=1)
    p.add_argument("--audit-dataset", default=None)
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
    p.set_defaults(func=cmd_export_dataset)

    args = ap.parse_args()
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s: %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()
