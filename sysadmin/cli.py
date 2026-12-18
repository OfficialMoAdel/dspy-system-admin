"""CLI for DSPy self-healing sysadmin agent (v1.2)."""
from __future__ import annotations

import argparse
import contextlib
import logging
import signal
import sys
import threading
import time
from collections.abc import Callable

from .config import AppConfig
from .constants import (
    ALLOWED_ACTIONS,
    CONFIDENCE_THRESHOLD,
    DEFAULT_GATEWAY,
    DEFAULT_INTERFACE,
)

log = logging.getLogger(__name__)


VALID_DOMAINS = ("wifi", "systemd", "disk")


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
        "compiled_model": getattr(args, "compiled_model", None),
        "cooldown": getattr(args, "cooldown", None),
        "max_failures": getattr(args, "max_failures", None),
        "post_reset_sleep": getattr(args, "post_reset_sleep", None),
        "escalation_window": getattr(args, "escalation_window", None),
        "max_escalation_attempts": getattr(args, "max_escalation_attempts", None),
        "escalation_cooldown": getattr(args, "escalation_cooldown", None),
        "webhook_url": getattr(args, "webhook_url", None),
    }
    try:
        return AppConfig.load(env_path=getattr(args, "env_file", None), cli_overrides=cli_overrides)
    except FileNotFoundError as e:
        log.error("%s", e)
        sys.exit(2)


def _run_multi_domain_daemon(args, cfg: AppConfig, domains: list[str]):
    from .agent import DomainSysAdminAgent, SysAdminAgent, configure_lm
    from .audit import AuditLogger
    from .executor import SecureExecutor
    from .orchestrator import MultiDomainOrchestrator
    from .plugins import DiskPlugin, SystemdPlugin, WiFiPlugin, normalize_unit_name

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

    audit = AuditLogger(cfg.audit_path) if cfg.audit_path else AuditLogger()
    executor = SecureExecutor(
        audit,
        dry_run=args.dry_run,
        allowed_services=allowed_services,
        allowed_interfaces=cfg.allowed_interfaces,
        wifi_driver=cfg.wifi_driver,
        pkg_manager=cfg.pkg_manager,
        automated=True,
    )

    plugins = []
    wifi_agent = None
    domain_agent = None
    if "wifi" in domains:
        plugins.append(
            WiFiPlugin(
                iface=cfg.wifi_interface,
                gateway=cfg.gateway,
                max_failures=cfg.max_failures,
                simulate=args.simulate,
            )
        )
        wifi_agent = SysAdminAgent(compiled_path=cfg.compiled_agent_path or None)
    if "systemd" in domains:
        plugins.append(
            SystemdPlugin(
                allowed_services=allowed_services,
                ignored_units=ignored_services,
                max_failures=cfg.max_failures,
                simulate=args.simulate,
            )
        )
        domain_agent = domain_agent or DomainSysAdminAgent()
    if "disk" in domains:
        plugins.append(
            DiskPlugin(
                mounts=cfg.disk_mounts,
                space_threshold=cfg.disk_space_threshold,
                inode_threshold=cfg.disk_inode_threshold,
                max_failures=cfg.max_failures,
                simulate=args.simulate,
                pkg_manager=cfg.pkg_manager,
            )
        )
        domain_agent = domain_agent or DomainSysAdminAgent()

    orch = MultiDomainOrchestrator(
        plugins=plugins,
        executor=executor,
        audit=audit,
        wifi_agent=wifi_agent,
        domain_agent=domain_agent,
        interval=cfg.poll_interval,
        cooldown=cfg.cooldown,
        post_reset_sleep=cfg.post_reset_sleep,
        escalation_window=cfg.escalation_window,
        max_escalation_attempts=cfg.max_escalation_attempts,
        escalation_cooldown=cfg.escalation_cooldown,
        webhook_url=cfg.escalation_webhook_url,
        skip_verify=args.skip_verify,
        dry_run=args.dry_run,
    )
    prev_handlers = _install_signal_handlers(orch.stop)
    try:
        orch.run_loop(max_cycles=args.max_cycles)
    except KeyboardInterrupt:
        log.info("Shutting down multi-domain monitor...")
        orch.stop()
    finally:
        _restore_signal_handlers(prev_handlers)


def cmd_daemon(args):
    cfg = _load_app_config(args)
    domains = cfg.domains
    if not domains:
        log.error("At least one domain must be specified. Valid: %s", VALID_DOMAINS)
        sys.exit(2)
    invalid = [d for d in domains if d not in VALID_DOMAINS]
    if invalid:
        log.error("Unsupported domain(s): %s. Valid: %s", invalid, VALID_DOMAINS)
        sys.exit(2)
    if domains != ["wifi"]:
        return _run_multi_domain_daemon(args, cfg, domains)

    from .agent import SysAdminAgent, configure_lm
    from .audit import AuditLogger
    from .escalation import RemediationTracker, send_escalation_alert_detailed
    from .executor import SecureExecutor
    from .log_collector import LogCollector, SimulatedLogCollector
    from .monitor import NetworkMonitor, SimulatedNetworkMonitor
    from .verifier import NetworkVerifier, SimulatedNetworkVerifier

    if cfg.wifi_interface not in cfg.allowed_interfaces:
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

    audit = AuditLogger(cfg.audit_path) if cfg.audit_path else AuditLogger()
    executor = SecureExecutor(
        audit,
        dry_run=args.dry_run,
        allowed_interfaces=cfg.allowed_interfaces,
        wifi_driver=cfg.wifi_driver,
        automated=True,
    )
    agent = SysAdminAgent(compiled_path=cfg.compiled_agent_path or None)
    tracker = RemediationTracker(
        window_seconds=cfg.escalation_window,
        max_attempts=cfg.max_escalation_attempts,
        escalation_cooldown=cfg.escalation_cooldown,
    )

    if args.simulate:
        mon: NetworkMonitor = SimulatedNetworkMonitor(
            iface=cfg.wifi_interface,
            interval=cfg.poll_interval,
            max_failures=cfg.max_failures,
        )
        log_collector: LogCollector = SimulatedLogCollector(iface=cfg.wifi_interface)
        verifier: NetworkVerifier = SimulatedNetworkVerifier(
            monitor=mon, gateway=cfg.gateway
        )
    else:
        mon = NetworkMonitor(
            iface=cfg.wifi_interface,
            interval=cfg.poll_interval,
            max_failures=cfg.max_failures,
        )
        log_collector = LogCollector(iface=cfg.wifi_interface)
        verifier = NetworkVerifier(monitor=mon, gateway=cfg.gateway)

    last_action_ts = 0.0

    def _escalate_wifi(esc_reason: str, ts: float):
        alert = send_escalation_alert_detailed(
            iface=cfg.wifi_interface,
            reason=esc_reason,
            webhook_url=cfg.escalation_webhook_url,
            dry_run=args.dry_run,
        )
        audit.log_escalation(
            iface=cfg.wifi_interface,
            reason=esc_reason,
            attempts=tracker.to_audit_list(ts),
            notified=alert.notified,
            webhook_notified=alert.webhook_notified,
            desktop_notified=alert.desktop_notified,
        )
        tracker.mark_escalated(ts)

    def on_anomaly(m):
        nonlocal last_action_ts
        now = time.monotonic()

        if tracker.is_escalated(now):
            log.warning(
                "Escalation halt active (%ds remaining); awaiting manual intervention",
                tracker.escalation_remaining(now),
            )
            return

        if last_action_ts > 0.0 and (now - last_action_ts) < cfg.cooldown:
            remaining = int(cfg.cooldown - (now - last_action_ts))
            log.info("Cooldown active (%ds remaining); skipping LLM diagnosis", remaining)
            return

        log.info("Anomaly threshold reached: %s", m)
        recent_logs = log_collector.collect()
        prev_summary = tracker.summary(now)

        try:
            diag, dec, reason = agent(
                m.interface,
                m.state,
                m.rx_mbps,
                m.tx_mbps,
                m.signal,
                recent_logs=recent_logs,
                previous_attempts=prev_summary,
            )
        except Exception as e:
            log.exception("Agent failed during diagnosis/decision")
            audit.log_error("agent", str(e))
            return

        post_llm_now = time.monotonic()
        audit.log_decision(
            diag.model_dump(),
            dec.model_dump(),
            reason,
            metrics=m.to_dict(),
            recent_logs=recent_logs,
            previous_attempts=prev_summary,
        )

        if not diag.issue_detected:
            log.info("Diagnosis healthy; no action needed")
            mon.reset_failures()
            return

        if dec.action == "none" or dec.confidence <= CONFIDENCE_THRESHOLD:
            log.warning(
                "No action executed despite issue_detected=True (action=%s, confidence=%.2f); applying cooldown",
                dec.action,
                dec.confidence,
            )
            tracker.record(dec.action, executed=False, recovered=False, now=post_llm_now)
            last_action_ts = post_llm_now
            mon.reset_failures()
            if tracker.should_escalate(post_llm_now):
                _escalate_wifi(
                    f"Repeated undecided/low-confidence diagnoses ({diag.issue_type})",
                    post_llm_now,
                )
            return

        resolved_action = tracker.resolve_action(dec.action, post_llm_now)

        if resolved_action == "escalate":
            log.error("Escalating %s after failed remediation attempts: %s", cfg.wifi_interface, reason)
            _escalate_wifi(reason, post_llm_now)
            mon.reset_failures()
            return

        log.info(
            "Executing tiered action '%s' (proposed='%s', confidence=%.2f, reason=%s)",
            resolved_action,
            dec.action,
            dec.confidence,
            reason,
        )
        executed = executor.execute(resolved_action, cfg.wifi_interface, reason)
        exec_result = executor.last_result
        post_exec_now = time.monotonic()
        last_action_ts = post_exec_now
        mon.reset_failures()

        if not executed and exec_result is not None and exec_result.permission_denied:
            tracker.record(
                resolved_action,
                executed=False,
                recovered=False,
                now=post_exec_now,
                permission_error=True,
            )
            _escalate_wifi(
                f"[Sudoers Permission Error] '{resolved_action}' denied: {exec_result.stderr}",
                post_exec_now,
            )
            return

        if executed and cfg.post_reset_sleep > 0:
            log.info("Waiting %.1fs for interface stabilization...", cfg.post_reset_sleep)
            time.sleep(cfg.post_reset_sleep)

        if args.skip_verify:
            tracker.record(resolved_action, executed=executed, recovered=executed)
            return

        ver = verifier.verify() if executed else None
        recovered = bool(ver.recovered) if ver is not None else False
        attempt_num = len(tracker.failed_attempts()) + 1
        tracker.record(resolved_action, executed=executed, recovered=recovered)

        if ver is not None:
            audit.log_verification(
                action=resolved_action,
                recovered=ver.recovered,
                state=ver.metrics.state,
                rx_mbps=ver.metrics.rx_mbps,
                tx_mbps=ver.metrics.tx_mbps,
                signal=ver.metrics.signal,
                ping_ok=ver.ping_ok,
                attempt=attempt_num,
            )

        if tracker.should_escalate():
            esc_now = time.monotonic()
            esc_reason = f"Exhausted {cfg.max_escalation_attempts} unrecovered remediation attempts"
            _escalate_wifi(esc_reason, esc_now)

    prev_handlers = _install_signal_handlers(mon.stop)
    try:
        mon.run_loop(on_anomaly, max_cycles=args.max_cycles)
    except KeyboardInterrupt:
        log.info("Shutting down...")
        mon.stop()
    finally:
        _restore_signal_handlers(prev_handlers)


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
    audit = AuditLogger(cfg.audit_path) if cfg.audit_path else AuditLogger()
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
    from pathlib import Path

    from .distro import generate_sudoers
    from .plugins import normalize_unit_name

    cfg = _load_app_config(args)
    domains = cfg.domains if getattr(args, "domains", None) is not None else list(VALID_DOMAINS)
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
    )
    print("\nOptimization complete:")
    print(f"  Target:           {res['target']}")
    print(f"  Optimizer:        {res['optimizer']}")
    print(f"  Train / Val size: {res['train_size']} / {res['val_size']} (audit added: {res['audit_examples_added']})")
    if res["baseline_score"] is not None:
        print(f"  Baseline score:   {res['baseline_score'] * 100:.1f}%")
    if res["optimized_score"] is not None:
        print(f"  Optimized score:  {res['optimized_score'] * 100:.1f}%")
    print(f"  Saved artifact:   {res['output_path'] if res['saved'] else 'SKIPPED (below baseline)'}")


def cmd_export_dataset(args):
    from .audit_dataset import export_audit_dataset

    count = export_audit_dataset(
        audit_path=args.audit_path,
        output_path=args.output,
        only_recovered=not args.include_failed,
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
    print("\nTeacher traces export complete:")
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
    p = sub.add_parser("daemon", help="Run DSPy self-healing monitor daemon (wifi, systemd, disk)")
    p.add_argument("--domains", default=None, help="Comma-separated plugins to enable: wifi,systemd,disk")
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
    p.add_argument("--compiled-model", default=None)
    p.add_argument("--cooldown", type=float, default=None)
    p.add_argument("--max-failures", type=int, default=None)
    p.add_argument("--post-reset-sleep", type=float, default=None)
    p.add_argument("--escalation-window", type=float, default=None)
    p.add_argument("--max-escalation-attempts", type=int, default=None)
    p.add_argument("--escalation-cooldown", type=float, default=None)
    p.add_argument("--webhook-url", default=None)
    p.add_argument("--skip-verify", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--simulate", action="store_true")
    p.add_argument("--max-cycles", type=int, default=0)
    p.set_defaults(func=cmd_daemon)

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
    p.add_argument("--domains", default="wifi,systemd,disk", help="Comma-separated domains to include")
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
    p = sub.add_parser("optimize", help="Optimize DSPy agent/diagnoser (bootstrap/simba/gepa) and save compiled JSON")
    p.add_argument("--model", default=None)
    p.add_argument("--env-file", default=None)
    p.add_argument("--target", choices=["agent", "diagnoser"], default="agent")
    p.add_argument("--optimizer", choices=["bootstrap", "simba", "gepa"], default="bootstrap")
    p.add_argument("--train-n", type=int, default=1)
    p.add_argument("--val-n", type=int, default=1)
    p.add_argument("--max-demos", type=int, default=4)
    p.add_argument("--max-rounds", type=int, default=1)
    p.add_argument("--reflection-model", default=None, help="Optional stronger LM for GEPA reflection")
    p.add_argument("--gepa-budget", choices=["light", "medium", "heavy"], default="light")
    p.add_argument("--gepa-max-calls", type=int, default=None, help="Explicit GEPA max_metric_calls cap")
    p.add_argument("--num-threads", type=int, default=1)
    p.add_argument("--audit-dataset", default=None)
    p.add_argument("--output", default=None)
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--force-save", action="store_true")
    p.add_argument("--request-delay", type=float, default=1.0)
    p.add_argument("--eval-retries", type=int, default=2)
    p.set_defaults(func=cmd_optimize)

    # export-traces
    p = sub.add_parser("export-traces", help="Export strictly verified Teacher Traces to ChatML JSONL for Colab fine-tuning")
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
    p.set_defaults(func=cmd_export_dataset)

    args = ap.parse_args()
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s: %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()
