"""Stratified training, validation, and strictly disjoint multi-domain test datasets for DSPy."""
from __future__ import annotations

import random
from typing import Any

from .config.constants import DEFAULT_INTERFACE, KNOWN_WIFI_ISSUES
from .services.eval_fixtures import (
    generate_multidomain_eval_cases as generate_multidomain_eval_cases,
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
