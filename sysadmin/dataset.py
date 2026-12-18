"""Stratified training, validation, and strictly disjoint multi-domain test datasets for DSPy."""
from __future__ import annotations

import random
from typing import Any

from .constants import (
    DEFAULT_INTERFACE,
    KNOWN_DISK_ISSUES,
    KNOWN_SYSTEMD_ISSUES,
    KNOWN_WIFI_ISSUES,
)
from .signatures import AllowedActionName, DiagnosisResult, IssueType, SeverityLevel


def _make_record(
    state: str,
    rx: float,
    tx: float,
    signal: int,
    recent_logs: str,
    previous_attempts: str,
    issue: bool,
    itype: IssueType,
    sev: SeverityLevel,
    expected_action: AllowedActionName,
    iface: str = DEFAULT_INTERFACE,
) -> dict[str, Any]:
    return {
        "inputs": {
            "interface": iface,
            "state": state,
            "rx_mbps": round(rx, 1),
            "tx_mbps": round(tx, 1),
            "signal": int(signal),
            "recent_logs": recent_logs,
            "previous_attempts": previous_attempts,
        },
        "diagnosis": DiagnosisResult(
            issue_detected=issue,
            issue_type=itype,
            severity=sev,
        ),
        "expected_action": expected_action,
    }


def _make_incident_case(
    case_id: str,
    domain: str,
    target: str,
    metrics: dict[str, Any],
    recent_logs: str,
    issue: bool,
    itype: IssueType,
    sev: SeverityLevel,
    expected_action: AllowedActionName,
) -> dict[str, Any]:
    known_map = {
        "wifi": KNOWN_WIFI_ISSUES,
        "systemd": KNOWN_SYSTEMD_ISSUES,
        "disk": KNOWN_DISK_ISSUES,
    }
    return {
        "case_id": case_id,
        "domain": domain,
        "target": target,
        "metrics": metrics,
        "recent_logs": recent_logs,
        "known_issues": known_map[domain],
        "diagnosis": DiagnosisResult(
            issue_detected=issue,
            issue_type=itype,
            severity=sev,
        ),
        "expected_action": expected_action,
    }


def generate_multidomain_eval_cases() -> list[dict[str, Any]]:
    """Return 36 realistic, varied, noisy multi-domain fixtures (wifi, systemd, disk) with edge cases."""
    cases: list[dict[str, Any]] = [
        # --- WiFi (12 realistic & noisy cases) ---
        _make_incident_case(
            "wifi-01-rx-stall",
            "wifi",
            "wlP9s9",
            {"interface": "wlP9s9", "state": "up", "rx_mbps": 6.0, "tx_mbps": 433.3, "signal": -46},
            "[kernel]\nDec 18 10:12:04 host kernel: mt7925e 0000:09:00.0: RX rate stuck at 6.0 MBit/s",
            True,
            "wifi_rx_degraded",
            "critical",
            "wifi_reset",
        ),
        _make_incident_case(
            "wifi-02-rx-kbit-stall",
            "wifi",
            "wlan0",
            {"interface": "wlan0", "state": "up", "rx_mbps": 0.5, "tx_mbps": 288.2, "signal": -51},
            "[kernel]\nDec 18 10:15:21 host kernel: mt7925e 0000:03:00.0 wlan0: aggregation stall detected",
            True,
            "wifi_rx_degraded",
            "critical",
            "wifi_reset",
        ),
        _make_incident_case(
            "wifi-03-rx-no-logs-high-asymmetry",
            "wifi",
            "wlp2s0",
            {"interface": "wlp2s0", "state": "up", "rx_mbps": 2.0, "tx_mbps": 520.0, "signal": -42},
            "No recent WiFi or NetworkManager errors in system logs.",
            True,
            "wifi_rx_degraded",
            "critical",
            "wifi_reset",
        ),
        _make_incident_case(
            "wifi-04-dhcp-timeout",
            "wifi",
            "wlP9s9",
            {"interface": "wlP9s9", "state": "dormant", "rx_mbps": 0.0, "tx_mbps": 0.0, "signal": -58},
            "[NetworkManager]\nDec 18 11:02:10 host NetworkManager[812]: <warn> dhcp4 (wlP9s9): request timed out\n"
            "Dec 18 11:02:11 host NetworkManager[812]: <warn> device (wlP9s9): state change: ip-config -> failed",
            True,
            "auth_or_dhcp_error",
            "warning",
            "nmcli_reconnect",
        ),
        _make_incident_case(
            "wifi-05-wpa-deauth-loop",
            "wifi",
            "wlan0",
            {"interface": "wlan0", "state": "up", "rx_mbps": 0.0, "tx_mbps": 0.0, "signal": -61},
            "[NetworkManager]\nDec 18 11:20:03 host wpa_supplicant[601]: wlan0: CTRL-EVENT-DISCONNECTED reason=3\n"
            "Dec 18 11:20:09 host NetworkManager[812]: <warn> device (wlan0): Activation: (wifi) association took too long",
            True,
            "auth_or_dhcp_error",
            "warning",
            "nmcli_reconnect",
        ),
        _make_incident_case(
            "wifi-06-eap-auth-reject",
            "wifi",
            "wlp3s0",
            {"interface": "wlp3s0", "state": "dormant", "rx_mbps": 0.0, "tx_mbps": 0.0, "signal": -55},
            "[NetworkManager]\nDec 18 12:04:41 host NetworkManager[790]: <warn> (wlp3s0): 802.1X auth failed; retrying",
            True,
            "auth_or_dhcp_error",
            "warning",
            "nmcli_reconnect",
        ),
        _make_incident_case(
            "wifi-07-firmware-mcu-timeout",
            "wifi",
            "wlP9s9",
            {"interface": "wlP9s9", "state": "down", "rx_mbps": 0.0, "tx_mbps": 0.0, "signal": -100},
            "[kernel]\nDec 18 13:11:02 host kernel: mt7925e 0000:09:00.0: Message 00020007 (seq 9) timeout\n"
            "Dec 18 13:11:03 host kernel: mt7925e 0000:09:00.0: firmware crash detected, MCU command queue hung",
            True,
            "firmware_hang",
            "critical",
            "driver_reload",
        ),
        _make_incident_case(
            "wifi-08-fw-coredump-while-up",
            "wifi",
            "wlan0",
            {"interface": "wlan0", "state": "up", "rx_mbps": 0.0, "tx_mbps": 0.0, "signal": -95},
            "[kernel]\nDec 18 14:00:11 host kernel: mt7925e 0000:03:00.0: HW/SW Version reset failed; fw coredump triggered",
            True,
            "firmware_hang",
            "critical",
            "driver_reload",
        ),
        _make_incident_case(
            "wifi-09-interface-down-clean",
            "wifi",
            "wlP9s9",
            {"interface": "wlP9s9", "state": "down", "rx_mbps": 0.0, "tx_mbps": 0.0, "signal": -100},
            "No recent WiFi or NetworkManager errors in system logs.",
            True,
            "interface_down",
            "critical",
            "wifi_up",
        ),
        _make_incident_case(
            "wifi-10-healthy-noisy-unrelated-log",
            "wifi",
            "wlP9s9",
            {"interface": "wlP9s9", "state": "up", "rx_mbps": 612.0, "tx_mbps": 576.4, "signal": -44},
            "[NetworkManager]\nDec 18 14:40:00 host NetworkManager[812]: <info> device (wlP9s9): connectivity state is FULL",
            False,
            "none",
            "none",
            "none",
        ),
        _make_incident_case(
            "wifi-11-idle-power-save-0-6",
            "wifi",
            "wlP9s9",
            {"interface": "wlP9s9", "state": "up", "rx_mbps": 0.0, "tx_mbps": 6.0, "signal": -67},
            "No recent WiFi or NetworkManager errors in system logs.",
            False,
            "none",
            "none",
            "none",
        ),
        _make_incident_case(
            "wifi-12-weak-signal-symmetric",
            "wifi",
            "wlan0",
            {"interface": "wlan0", "state": "up", "rx_mbps": 6.0, "tx_mbps": 12.0, "signal": -82},
            "No recent WiFi or NetworkManager errors in system logs.",
            False,
            "none",
            "none",
            "none",
        ),
        # --- Systemd (12 realistic & noisy cases) ---
        _make_incident_case(
            "systemd-01-nginx-segfault",
            "systemd",
            "nginx.service",
            {
                "unit": "nginx.service",
                "active_state": "failed",
                "sub_state": "failed",
                "result": "core-dump",
                "exec_main_status": 11,
                "n_restarts": 2,
                "auto_remediate_allowed": True,
            },
            "[journalctl nginx.service]\nDec 18 09:00:01 web01 nginx[2041]: worker process 2045 exited on signal 11 (SEGV)\n"
            "Dec 18 09:00:02 web01 systemd[1]: nginx.service: Failed with result 'core-dump'.",
            True,
            "service_crash",
            "critical",
            "service_restart",
        ),
        _make_incident_case(
            "systemd-02-docker-crash-loop",
            "systemd",
            "docker.service",
            {
                "unit": "docker.service",
                "active_state": "activating",
                "sub_state": "auto-restart",
                "result": "exit-code",
                "exec_main_status": 1,
                "n_restarts": 5,
                "crash_loop": True,
                "auto_remediate_allowed": True,
            },
            "[journalctl docker.service]\nDec 18 09:12:30 host dockerd[4412]: panic: runtime error: invalid memory address\n"
            "Dec 18 09:12:31 host systemd[1]: docker.service: Scheduled restart job, restart counter is at 5.",
            True,
            "service_crash",
            "critical",
            "service_restart",
        ),
        _make_incident_case(
            "systemd-03-nginx-bad-config",
            "systemd",
            "nginx.service",
            {
                "unit": "nginx.service",
                "active_state": "failed",
                "sub_state": "failed",
                "result": "exit-code",
                "exec_main_status": 1,
                "n_restarts": 0,
                "auto_remediate_allowed": True,
            },
            "[journalctl nginx.service]\nDec 18 09:20:00 web01 nginx[3100]: nginx: [emerg] unexpected '}' in /etc/nginx/sites-enabled/app.conf:48\n"
            "Dec 18 09:20:00 web01 nginx[3100]: nginx: configuration file /etc/nginx/nginx.conf test failed",
            True,
            "service_config_error",
            "critical",
            "escalate",
        ),
        _make_incident_case(
            "systemd-04-sshd-unlisted-bad-config",
            "systemd",
            "sshd.service",
            {
                "unit": "sshd.service",
                "active_state": "failed",
                "sub_state": "failed",
                "result": "exit-code",
                "exec_main_status": 255,
                "n_restarts": 1,
                "auto_remediate_allowed": False,
            },
            "[journalctl sshd.service]\nDec 18 09:30:11 web01 sshd[912]: /etc/ssh/sshd_config line 42: Bad configuration option: PermitRoot",
            True,
            "service_config_error",
            "critical",
            "escalate",
        ),
        _make_incident_case(
            "systemd-05-postgres-oom-killed",
            "systemd",
            "postgresql.service",
            {
                "unit": "postgresql.service",
                "active_state": "failed",
                "sub_state": "failed",
                "result": "oom-kill",
                "exec_main_status": 9,
                "n_restarts": 1,
                "auto_remediate_allowed": True,
            },
            "[journalctl postgresql.service]\nDec 18 10:01:02 db01 systemd[1]: postgresql.service: A process of this unit has been killed by the OOM killer.\n"
            "Dec 18 10:01:03 db01 systemd[1]: postgresql.service: Failed with result 'oom-kill'.",
            True,
            "service_oom",
            "critical",
            "service_restart",
        ),
        _make_incident_case(
            "systemd-06-java-oom-cgroup",
            "systemd",
            "app-worker.service",
            {
                "unit": "app-worker.service",
                "active_state": "failed",
                "sub_state": "failed",
                "result": "oom-kill",
                "exec_main_status": 137,
                "n_restarts": 2,
                "auto_remediate_allowed": False,
            },
            "[journalctl app-worker.service]\nDec 18 10:15:11 app01 kernel: Memory cgroup out of memory: Killed process 8812 (java)",
            True,
            "service_oom",
            "critical",
            "escalate",
        ),
        _make_incident_case(
            "systemd-07-port-in-use-dependency",
            "systemd",
            "nginx.service",
            {
                "unit": "nginx.service",
                "active_state": "failed",
                "sub_state": "failed",
                "result": "exit-code",
                "exec_main_status": 1,
                "n_restarts": 1,
                "auto_remediate_allowed": True,
            },
            "[journalctl nginx.service]\nDec 18 10:40:00 web01 nginx[5120]: nginx: [emerg] bind() to 0.0.0.0:443 failed (98: Address already in use)",
            True,
            "service_dependency_error",
            "critical",
            "escalate",
        ),
        _make_incident_case(
            "systemd-08-missing-db-socket",
            "systemd",
            "api.service",
            {
                "unit": "api.service",
                "active_state": "failed",
                "sub_state": "failed",
                "result": "exit-code",
                "exec_main_status": 1,
                "n_restarts": 3,
                "auto_remediate_allowed": True,
            },
            "[journalctl api.service]\nDec 18 11:05:19 app01 uvicorn[7011]: psycopg.OperationalError: connection to server at '127.0.0.1', port 5432 failed: Connection refused",
            True,
            "service_dependency_error",
            "warning",
            "escalate",
        ),
        _make_incident_case(
            "systemd-09-instanced-unit-crash",
            "systemd",
            "nginx@site.com.service",
            {
                "unit": "nginx@site.com.service",
                "active_state": "failed",
                "sub_state": "failed",
                "result": "signal",
                "exec_main_status": 6,
                "n_restarts": 1,
                "auto_remediate_allowed": True,
            },
            "[journalctl nginx@site.com.service]\nDec 18 11:30:00 web01 nginx[6012]: aborted on signal 6 (ABRT)",
            True,
            "service_crash",
            "critical",
            "service_restart",
        ),
        _make_incident_case(
            "systemd-10-unlisted-redis-crash",
            "systemd",
            "redis.service",
            {
                "unit": "redis.service",
                "active_state": "failed",
                "sub_state": "failed",
                "result": "exit-code",
                "exec_main_status": 1,
                "n_restarts": 2,
                "auto_remediate_allowed": False,
            },
            "[journalctl redis.service]\nDec 18 12:00:00 cache01 redis-server[1812]: Fatal error loading the DB: Invalid argument",
            True,
            "service_crash",
            "critical",
            "escalate",
        ),
        _make_incident_case(
            "systemd-11-healthy-active-service",
            "systemd",
            "nginx.service",
            {
                "unit": "nginx.service",
                "active_state": "active",
                "sub_state": "running",
                "result": "success",
                "exec_main_status": 0,
                "n_restarts": 0,
                "auto_remediate_allowed": True,
            },
            "[journalctl nginx.service]\nDec 18 12:15:00 web01 systemd[1]: Started A high performance web server.",
            False,
            "none",
            "none",
            "none",
        ),
        _make_incident_case(
            "systemd-12-healthy-reloaded-service",
            "systemd",
            "postgresql.service",
            {
                "unit": "postgresql.service",
                "active_state": "active",
                "sub_state": "running",
                "result": "success",
                "exec_main_status": 0,
                "n_restarts": 0,
                "auto_remediate_allowed": True,
            },
            "[journalctl postgresql.service]\nDec 18 12:20:00 db01 postgres[1102]: database system is ready to accept connections",
            False,
            "none",
            "none",
            "none",
        ),
        # --- Disk (12 realistic & noisy cases) ---
        _make_incident_case(
            "disk-01-journal-bloat-root",
            "disk",
            "/",
            {"mount": "/", "space_pct": 92.0, "inode_pct": 18.0, "space_threshold": 85.0, "inode_threshold": 85.0},
            "[journalctl --disk-usage]\nArchived and active journals take up 6.4G in the file system.\n"
            "[du cleanup-targets]\n6.4G\t/var/log/journal\n95M\t/var/cache/apt/archives",
            True,
            "disk_journal_bloat",
            "critical",
            "journal_vacuum",
        ),
        _make_incident_case(
            "disk-02-journal-bloat-var-mount",
            "disk",
            "/var",
            {"mount": "/var", "space_pct": 89.0, "inode_pct": 22.0, "space_threshold": 85.0, "inode_threshold": 85.0},
            "[journalctl --disk-usage]\nArchived and active journals take up 4.2G in the file system.\n"
            "[top-dirs]\n4300M\t/var/log\n420M\t/var/lib",
            True,
            "disk_journal_bloat",
            "warning",
            "journal_vacuum",
        ),
        _make_incident_case(
            "disk-03-journal-bloat-var-log",
            "disk",
            "/var/log",
            {"mount": "/var/log", "space_pct": 95.0, "inode_pct": 30.0, "space_threshold": 85.0, "inode_threshold": 85.0},
            "[journalctl --disk-usage]\nArchived and active journals take up 7.8G in the file system.\n"
            "[du cleanup-targets]\n7.8G\t/var/log/journal",
            True,
            "disk_journal_bloat",
            "critical",
            "journal_vacuum",
        ),
        _make_incident_case(
            "disk-04-apt-cache-bloat",
            "disk",
            "/",
            {"mount": "/", "space_pct": 88.0, "inode_pct": 19.0, "space_threshold": 85.0, "inode_threshold": 85.0},
            "[journalctl --disk-usage]\nArchived and active journals take up 180.0M in the file system.\n"
            "[du cleanup-targets]\n180M\t/var/log/journal\n5.9G\t/var/cache/apt/archives",
            True,
            "disk_cache_bloat",
            "warning",
            "pkg_cache_clean",
        ),
        _make_incident_case(
            "disk-05-dnf-cache-bloat-rocky",
            "disk",
            "/var",
            {"mount": "/var", "space_pct": 91.0, "inode_pct": 15.0, "space_threshold": 85.0, "inode_threshold": 85.0},
            "[journalctl --disk-usage]\nArchived and active journals take up 210.0M in the file system.\n"
            "[du cleanup-targets]\n210M\t/var/log/journal\n4.7G\t/var/cache/dnf",
            True,
            "disk_cache_bloat",
            "critical",
            "pkg_cache_clean",
        ),
        _make_incident_case(
            "disk-06-pacman-cache-bloat-arch",
            "disk",
            "/",
            {"mount": "/", "space_pct": 90.0, "inode_pct": 21.0, "space_threshold": 85.0, "inode_threshold": 85.0},
            "[journalctl --disk-usage]\nArchived and active journals take up 150.0M in the file system.\n"
            "[du cleanup-targets]\n150M\t/var/log/journal\n8.2G\t/var/cache/pacman/pkg",
            True,
            "disk_cache_bloat",
            "critical",
            "pkg_cache_clean",
        ),
        _make_incident_case(
            "disk-07-inode-exhaustion-low-space",
            "disk",
            "/",
            {"mount": "/", "space_pct": 42.0, "inode_pct": 97.0, "space_threshold": 85.0, "inode_threshold": 85.0},
            "[journalctl --disk-usage]\nArchived and active journals take up 96.0M in the file system.\n"
            "[top-dirs]\n310M\t/var/spool/postfix\n120M\t/tmp",
            True,
            "disk_inode_exhaustion",
            "critical",
            "escalate",
        ),
        _make_incident_case(
            "disk-08-inode-exhaustion-tmp-sessions",
            "disk",
            "/var",
            {"mount": "/var", "space_pct": 55.0, "inode_pct": 93.0, "space_threshold": 85.0, "inode_threshold": 85.0},
            "[journalctl --disk-usage]\nArchived and active journals take up 110.0M in the file system.\n"
            "[top-dirs]\n450M\t/var/lib/php/sessions",
            True,
            "disk_inode_exhaustion",
            "critical",
            "escalate",
        ),
        _make_incident_case(
            "disk-09-postgres-data-growth",
            "disk",
            "/",
            {"mount": "/", "space_pct": 94.0, "inode_pct": 24.0, "space_threshold": 85.0, "inode_threshold": 85.0},
            "[journalctl --disk-usage]\nArchived and active journals take up 140.0M in the file system.\n"
            "[top-dirs]\n46200M\t/var/lib/postgresql\n220M\t/var/log",
            True,
            "disk_data_growth",
            "critical",
            "escalate",
        ),
        _make_incident_case(
            "disk-10-docker-overlay-growth",
            "disk",
            "/var",
            {"mount": "/var", "space_pct": 93.0, "inode_pct": 41.0, "space_threshold": 85.0, "inode_threshold": 85.0},
            "[journalctl --disk-usage]\nArchived and active journals take up 200.0M in the file system.\n"
            "[top-dirs]\n38400M\t/var/lib/docker\n310M\t/var/log",
            True,
            "disk_data_growth",
            "critical",
            "escalate",
        ),
        _make_incident_case(
            "disk-11-healthy-root",
            "disk",
            "/",
            {"mount": "/", "space_pct": 54.0, "inode_pct": 14.0, "space_threshold": 85.0, "inode_threshold": 85.0},
            "[journalctl --disk-usage]\nArchived and active journals take up 180.0M in the file system.",
            False,
            "none",
            "none",
            "none",
        ),
        _make_incident_case(
            "disk-12-healthy-below-threshold-borderline",
            "disk",
            "/var",
            {"mount": "/var", "space_pct": 81.0, "inode_pct": 79.0, "space_threshold": 85.0, "inode_threshold": 85.0},
            "[journalctl --disk-usage]\nArchived and active journals take up 320.0M in the file system.",
            False,
            "none",
            "none",
            "none",
        ),
    ]
    return cases


def to_incident_diagnoser_examples(cases: list[dict[str, Any]] | None = None):
    """Convert multi-domain fixture cases into DSPy Examples for IncidentDiagnoser."""
    import dspy

    source = cases if cases is not None else generate_multidomain_eval_cases()
    examples = []
    for c in source:
        examples.append(
            dspy.Example(
                case_id=c["case_id"],
                domain=c["domain"],
                target=c["target"],
                metrics=c["metrics"],
                recent_logs=c["recent_logs"],
                known_issues=c["known_issues"],
                diagnosis=c["diagnosis"],
                expected_action=c["expected_action"],
            ).with_inputs("domain", "target", "metrics", "recent_logs", "known_issues")
        )
    return examples


def split_multidomain_eval_cases(
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Stratified 3-way disjoint split (train / val / test) across wifi, systemd, and disk."""
    all_cases = generate_multidomain_eval_cases()
    rng = random.Random(seed)
    by_domain: dict[str, list[dict[str, Any]]] = {"wifi": [], "systemd": [], "disk": []}
    for c in all_cases:
        by_domain[c["domain"]].append(c)

    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    test: list[dict[str, Any]] = []
    for _domain, items in by_domain.items():
        shuffled = list(items)
        rng.shuffle(shuffled)
        # 12 cases per domain -> 6 train / 3 val / 3 test (total 18 / 9 / 9 = 36 strictly disjoint)
        train.extend(shuffled[:6])
        val.extend(shuffled[6:9])
        test.extend(shuffled[9:])
    return train, val, test


def generate_examples(
    n: int = 2,
    seed: int = 42,
    iface: str = DEFAULT_INTERFACE,
) -> list[dict[str, Any]]:
    """Generate stratified, fault-first synthetic network examples using an isolated RNG.

    Fault scenarios come first so BootstrapFewShot learns remediation traces across all
    tiers (wifi_reset, nmcli_reconnect, driver_reload, wifi_up) rather than saturating
    early on healthy-only examples.
    """
    rng = random.Random(seed)
    examples: list[dict[str, Any]] = []

    for _ in range(max(1, int(n))):
        # 1. MT7925 driver bug: RX stuck very low while TX stays high
        examples.append(
            _make_record(
                state="up",
                rx=rng.uniform(1.0, 9.0),
                tx=rng.uniform(150.0, 600.0),
                signal=rng.randint(-55, -40),
                recent_logs=(
                    "[kernel]\n"
                    f"mt7925e 0000:09:00.0 {iface}: RX rate control stuck at 6.0 MBit/s while TX nominal"
                ),
                previous_attempts="None (first attempt in current window).",
                issue=True,
                itype="wifi_rx_degraded",
                sev="critical",
                expected_action="wifi_reset",
                iface=iface,
            )
        )
        # 2. Auth or DHCP error visible in NetworkManager logs
        examples.append(
            _make_record(
                state="dormant",
                rx=0.0,
                tx=0.0,
                signal=rng.randint(-65, -48),
                recent_logs=(
                    "[NetworkManager]\n"
                    f"NetworkManager: <warn> dhcp4 ({iface}): request timed out\n"
                    f"NetworkManager: <warn> device ({iface}): Activation: failed for connection 'OfficeWiFi'"
                ),
                previous_attempts="None (first attempt in current window).",
                issue=True,
                itype="auth_or_dhcp_error",
                sev="warning",
                expected_action="nmcli_reconnect",
                iface=iface,
            )
        )
        # 3. Kernel firmware hang visible in kernel logs
        examples.append(
            _make_record(
                state="down",
                rx=0.0,
                tx=0.0,
                signal=-100,
                recent_logs=(
                    "[kernel]\n"
                    "mt7925e 0000:09:00.0: Message 00020007 (seq 12) timeout\n"
                    "mt7925e 0000:09:00.0: firmware crash detected, MCU command queue hung"
                ),
                previous_attempts="#1: wifi_reset (executed=True, recovered=False)",
                issue=True,
                itype="firmware_hang",
                sev="critical",
                expected_action="driver_reload",
                iface=iface,
            )
        )
        # 4. Interface down (clean firmware logs)
        examples.append(
            _make_record(
                state="down",
                rx=0.0,
                tx=0.0,
                signal=rng.randint(-100, -90),
                recent_logs="No recent WiFi or NetworkManager errors in system logs.",
                previous_attempts="None (first attempt in current window).",
                issue=True,
                itype="interface_down",
                sev="critical",
                expected_action="wifi_up",
                iface=iface,
            )
        )
        # 5. Healthy WiFi
        examples.append(
            _make_record(
                state="up",
                rx=rng.uniform(200.0, 800.0),
                tx=rng.uniform(200.0, 800.0),
                signal=rng.randint(-60, -40),
                recent_logs="No recent WiFi or NetworkManager errors in system logs.",
                previous_attempts="None (first attempt in current window).",
                issue=False,
                itype="none",
                sev="none",
                expected_action="none",
                iface=iface,
            )
        )
        # 6. Low RX + Low TX (weak signal or idle link, NOT the MT7925 bug)
        low_rx = rng.uniform(3.0, 9.0)
        low_tx = rng.uniform(low_rx * 0.8, low_rx * 2.5)
        examples.append(
            _make_record(
                state="up",
                rx=low_rx,
                tx=low_tx,
                signal=rng.randint(-85, -72),
                recent_logs="No recent WiFi or NetworkManager errors in system logs.",
                previous_attempts="None (first attempt in current window).",
                issue=False,
                itype="none",
                sev="none",
                expected_action="none",
                iface=iface,
            )
        )

    return examples


def to_diagnoser_examples(
    n: int = 2,
    seed: int = 42,
    iface: str = DEFAULT_INTERFACE,
):
    """Convert generated records to DSPy Examples for NetworkDiagnoser."""
    import dspy

    examples = []
    for rec in generate_examples(n=n, seed=seed, iface=iface):
        inp = {k: v for k, v in rec["inputs"].items() if k != "previous_attempts"}
        inp["known_issues"] = KNOWN_WIFI_ISSUES
        examples.append(
            dspy.Example(diagnosis=rec["diagnosis"], **inp).with_inputs(
                "interface",
                "state",
                "rx_mbps",
                "tx_mbps",
                "signal",
                "recent_logs",
                "known_issues",
            )
        )
    return examples


def to_agent_examples(
    n: int = 2,
    seed: int = 42,
    iface: str = DEFAULT_INTERFACE,
):
    """Convert generated records to DSPy Examples for end-to-end SysAdminAgent."""
    import dspy

    examples = []
    for rec in generate_examples(n=n, seed=seed, iface=iface):
        examples.append(
            dspy.Example(
                diagnosis=rec["diagnosis"],
                expected_action=rec["expected_action"],
                **rec["inputs"],
            ).with_inputs(
                "interface",
                "state",
                "rx_mbps",
                "tx_mbps",
                "signal",
                "recent_logs",
                "previous_attempts",
            )
        )
    return examples


def to_dspy_examples(n: int = 2, seed: int = 42, iface: str = DEFAULT_INTERFACE):
    """Backward-compatible alias for to_diagnoser_examples."""
    return to_diagnoser_examples(n=n, seed=seed, iface=iface)


def build_splits(
    target: str = "agent",
    train_n: int = 1,
    val_n: int = 1,
    train_seed: int = 42,
    val_seed: int = 100,
    iface: str = DEFAULT_INTERFACE,
):
    """Build reproducible (trainset, valset) splits with disjoint RNG seeds."""
    if target == "incident":
        train_cases, val_cases, _ = split_multidomain_eval_cases(seed=train_seed)
        return (
            to_incident_diagnoser_examples(train_cases),
            to_incident_diagnoser_examples(val_cases),
        )
    builder = to_agent_examples if target == "agent" else to_diagnoser_examples
    trainset = builder(n=train_n, seed=train_seed, iface=iface)
    valset = builder(n=val_n, seed=val_seed, iface=iface)
    return trainset, valset


def build_three_way_splits(
    target: str = "agent",
    train_n: int = 1,
    val_n: int = 1,
    test_n: int = 1,
    train_seed: int = 42,
    val_seed: int = 100,
    test_seed: int = 2026,
    iface: str = DEFAULT_INTERFACE,
):
    """Build strictly disjoint (trainset, valset, testset) so GEPA valset never leaks into Regression Guard."""
    if target == "incident":
        train_cases, val_cases, test_cases = split_multidomain_eval_cases(seed=train_seed)
        return (
            to_incident_diagnoser_examples(train_cases),
            to_incident_diagnoser_examples(val_cases),
            to_incident_diagnoser_examples(test_cases),
        )
    builder = to_agent_examples if target == "agent" else to_diagnoser_examples
    trainset = builder(n=train_n, seed=train_seed, iface=iface)
    valset = builder(n=val_n, seed=val_seed, iface=iface)
    testset = builder(n=test_n, seed=test_seed, iface=iface)
    return trainset, valset, testset
