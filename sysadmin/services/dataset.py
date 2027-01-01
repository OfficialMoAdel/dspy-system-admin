"""Stratified training, validation, and strictly disjoint multi-domain test datasets for DSPy."""
from __future__ import annotations

import logging
import random
from collections.abc import Sequence
from typing import Any

from ..config.constants import DEFAULT_INTERFACE, KNOWN_WIFI_ISSUES
from .eval_fixtures import (
    generate_multidomain_eval_cases as generate_multidomain_eval_cases,
)
from .signatures import AllowedActionName, DiagnosisResult, IssueType, SeverityLevel

log = logging.getLogger(__name__)

# Distinct per-split WiFi log templates so train / val / test splits for
# 'agent' and 'diagnoser' do not reuse identical verbatim log strings.
_WIFI_RX_DEGRADED_LOGS: tuple[str, ...] = (
    "[kernel]\nmt7925e 0000:09:00.0 {iface}: RX rate control stuck at 6.0 MBit/s while TX nominal",
    "[kernel]\nmt7925e 0000:03:00.0 {iface}: AMPDU RX aggregation stalled; bitrate pinned below 10 MBit/s",
    "[kernel]\nmt7925e 0000:0b:00.0 {iface}: severe RX throughput asymmetry detected (link up, RX collapsed)",
)
_WIFI_AUTH_DHCP_LOGS: tuple[str, ...] = (
    "[NetworkManager]\nNetworkManager: <warn> dhcp4 ({iface}): request timed out\n"
    "NetworkManager: <warn> device ({iface}): Activation: failed for connection 'OfficeWiFi'",
    "[NetworkManager]\nwpa_supplicant: {iface}: CTRL-EVENT-DISCONNECTED reason=3 locally_generated=1\n"
    "NetworkManager: <warn> device ({iface}): state change: ip-config -> failed (reason 'ip-config-unavailable')",
    "[NetworkManager]\nNetworkManager: <warn> ({iface}): 802.1X EAP handshake timed out\n"
    "NetworkManager: <warn> dhcp4 ({iface}): lease renewal failed; deauthenticating",
)
_WIFI_FW_HANG_LOGS: tuple[str, ...] = (
    "[kernel]\nmt7925e 0000:09:00.0: Message 00020007 (seq 12) timeout\n"
    "mt7925e 0000:09:00.0: firmware crash detected, MCU command queue hung",
    "[kernel]\nmt7925e 0000:03:00.0: HW/SW version reset failed; fw coredump triggered\n"
    "mt7925e 0000:03:00.0: WFSYS reset timed out waiting for MCU ready",
    "[kernel]\nmt7925e 0000:0b:00.0: MCU command 00040002 timed out after 3000ms\n"
    "mt7925e 0000:0b:00.0: driver ring stalled, kernel module reload required",
)
_WIFI_INTERFACE_DOWN_CLEAN_LOGS: tuple[str, ...] = (
    "No recent WiFi or NetworkManager errors in system logs.",
    "[kernel]\n{iface}: link is not ready (carrier lost; no driver or firmware errors)",
    "[NetworkManager]\nNetworkManager: <info> device ({iface}): state change: disconnected -> unavailable (carrier-changed)",
)
_WIFI_HEALTHY_LOGS: tuple[str, ...] = (
    "No recent WiFi or NetworkManager errors in system logs.",
    "[NetworkManager]\nNetworkManager: <info> device ({iface}): connectivity state is FULL",
    "[NetworkManager]\nNetworkManager: <info> dhcp4 ({iface}): state changed bound, lease valid",
)
_WIFI_LOG_FAMILIES: dict[str, tuple[str, ...]] = {
    "_WIFI_RX_DEGRADED_LOGS": _WIFI_RX_DEGRADED_LOGS,
    "_WIFI_AUTH_DHCP_LOGS": _WIFI_AUTH_DHCP_LOGS,
    "_WIFI_FW_HANG_LOGS": _WIFI_FW_HANG_LOGS,
    "_WIFI_INTERFACE_DOWN_CLEAN_LOGS": _WIFI_INTERFACE_DOWN_CLEAN_LOGS,
    "_WIFI_HEALTHY_LOGS": _WIFI_HEALTHY_LOGS,
}


def _validate_wifi_log_families(families: dict[str, tuple[str, ...]]) -> int:
    """Validate that all WiFi log template families are equal-length and contain only non-empty strings."""
    lengths = {name: len(entries) for name, entries in families.items()}
    unique_lengths = set(lengths.values())
    if len(unique_lengths) != 1 or 0 in unique_lengths:
        raise ValueError(f"WiFi log template families must be non-empty and equal-length; got {lengths}")
    for name, entries in families.items():
        if any(not isinstance(e, str) or not e.strip() for e in entries):
            raise ValueError(f"WiFi log template family {name} contains an empty or non-string template")
    return next(iter(unique_lengths))


_NUM_WIFI_LOG_VARIANTS = _validate_wifi_log_families(_WIFI_LOG_FAMILIES)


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



def to_incident_diagnoser_examples(cases: list[dict[str, Any]] | None = None) -> list[Any]:
    """Convert multi-domain fixture cases into DSPy Examples for IncidentDiagnoser."""
    import dspy

    source = cases if cases is not None else generate_multidomain_eval_cases()
    examples: list[Any] = []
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
    """Stratified 3-way disjoint split (~50% train / 25% val / 25% test) per domain."""
    all_cases = generate_multidomain_eval_cases()
    rng = random.Random(seed)
    by_domain: dict[str, list[dict[str, Any]]] = {}
    for c in all_cases:
        by_domain.setdefault(c["domain"], []).append(c)

    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    test: list[dict[str, Any]] = []
    for _domain, items in by_domain.items():
        shuffled = list(items)
        rng.shuffle(shuffled)
        # 20 cases per domain -> 10 train / 5 val / 5 test (total 30 / 15 / 15 = 60 strictly disjoint)
        n_train = len(shuffled) // 2
        n_val = (len(shuffled) - n_train) // 2
        train.extend(shuffled[:n_train])
        val.extend(shuffled[n_train : n_train + n_val])
        test.extend(shuffled[n_train + n_val :])
    return train, val, test


def extract_example_domain(ex: Any) -> str:
    """Resolve the domain label for a DSPy Example from its top-level attribute or ``inputs()``."""
    dom = getattr(ex, "domain", None)
    if dom:
        return str(dom)
    inputs_fn = getattr(ex, "inputs", None)
    if callable(inputs_fn):
        try:
            inp = inputs_fn()
            if isinstance(inp, dict) and inp.get("domain"):
                return str(inp["domain"])
        except Exception:
            pass
    return "wifi"


def stratify_three_way_examples(
    examples: Sequence[Any],
    *,
    seed: int = 42,
) -> tuple[list[Any], list[Any], list[Any]]:
    """Stratify real-world DSPy Examples across ``(train, val, test)`` by domain without leakage.

    For per-domain bucket size ``n``:
      - ``1`` example -> ``train``
      - ``2`` examples -> ``1 train / 1 test``
      - ``3`` examples -> ``1 train / 1 val / 1 test``
      - ``>= 4`` examples -> ``n_train = n // 2``, ``n_val = (n - n_train) // 2``,
        remainder (``n - n_train - n_val``) to ``test`` (~50% train / 25% val / 25% test,
        with odd remainders favoring the held-out regression test split).
    """
    by_domain: dict[str, list[Any]] = {}
    for ex in examples:
        dom = extract_example_domain(ex)
        by_domain.setdefault(dom, []).append(ex)

    rng = random.Random(seed)
    train: list[Any] = []
    val: list[Any] = []
    test: list[Any] = []
    for dom in sorted(by_domain):
        bucket = list(by_domain[dom])
        rng.shuffle(bucket)
        n = len(bucket)
        if n == 1:
            train.extend(bucket)
        elif n == 2:
            train.append(bucket[0])
            test.append(bucket[1])
        elif n == 3:
            train.append(bucket[0])
            val.append(bucket[1])
            test.append(bucket[2])
        else:
            n_train = n // 2
            n_val = (n - n_train) // 2
            train.extend(bucket[:n_train])
            val.extend(bucket[n_train : n_train + n_val])
            test.extend(bucket[n_train + n_val :])
    return train, val, test


def generate_examples(
    n: int = 2,
    seed: int = 42,
    iface: str = DEFAULT_INTERFACE,
    *,
    variant: int = 0,
) -> list[dict[str, Any]]:
    """Generate stratified, fault-first synthetic network examples using an isolated RNG.

    Fault scenarios come first so BootstrapFewShot learns remediation traces across all
    tiers (wifi_reset, nmcli_reconnect, driver_reload, wifi_up) rather than saturating
    early on healthy-only examples. ``variant`` selects distinct log phrasing families
    (0 = train, 1 = val, 2 = test) so held-out splits test generalization beyond
    verbatim log string memorization.
    """
    num_variants = _NUM_WIFI_LOG_VARIANTS
    if isinstance(variant, bool) or not isinstance(variant, int) or not (0 <= variant < num_variants):
        split_hint = " (0=train, 1=val, 2=test)" if num_variants == 3 else ""
        raise ValueError(
            f"variant must be an integer in 0..{num_variants - 1}{split_hint}; got {variant!r}"
        )
    rng = random.Random(seed)
    examples: list[dict[str, Any]] = []
    rx_log = _WIFI_RX_DEGRADED_LOGS[variant].format(iface=iface)
    auth_log = _WIFI_AUTH_DHCP_LOGS[variant].format(iface=iface)
    fw_log = _WIFI_FW_HANG_LOGS[variant].format(iface=iface)
    down_log = _WIFI_INTERFACE_DOWN_CLEAN_LOGS[variant].format(iface=iface)
    healthy_log = _WIFI_HEALTHY_LOGS[variant].format(iface=iface)

    for _ in range(max(1, int(n))):
        # 1. MT7925 driver bug: RX stuck very low while TX stays high
        examples.append(
            _make_record(
                state="up",
                rx=rng.uniform(1.0, 9.0),
                tx=rng.uniform(150.0, 600.0),
                signal=rng.randint(-55, -40),
                recent_logs=rx_log,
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
                recent_logs=auth_log,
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
                recent_logs=fw_log,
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
                recent_logs=down_log,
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
                recent_logs=healthy_log,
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
                recent_logs=healthy_log,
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
    *,
    variant: int = 0,
) -> list[Any]:
    """Convert generated records to DSPy Examples for NetworkDiagnoser."""
    import dspy

    examples: list[Any] = []
    for rec in generate_examples(n=n, seed=seed, iface=iface, variant=variant):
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
    *,
    variant: int = 0,
) -> list[Any]:
    """Convert generated records to DSPy Examples for end-to-end SysAdminAgent."""
    import dspy

    examples: list[Any] = []
    for rec in generate_examples(n=n, seed=seed, iface=iface, variant=variant):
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


def to_dspy_examples(n: int = 2, seed: int = 42, iface: str = DEFAULT_INTERFACE) -> list[Any]:
    """Backward-compatible alias for to_diagnoser_examples."""
    return to_diagnoser_examples(n=n, seed=seed, iface=iface)


def build_splits(
    target: str = "incident",
    train_n: int = 1,
    val_n: int = 1,
    train_seed: int = 42,
    val_seed: int = 100,
    iface: str = DEFAULT_INTERFACE,
) -> tuple[list[Any], list[Any]]:
    """Build reproducible (trainset, valset) splits with disjoint seeds and log variants.

    For ``target="incident"``, uses the fixed stratified multi-domain fixture bank
    (30 train / 15 val from ``split_multidomain_eval_cases``); ``train_n``, ``val_n``,
    ``val_seed``, and ``iface`` do not resize the fixture set.
    """
    if target == "incident":
        if train_n != 1 or val_n != 1:
            log.warning(
                "target='incident' uses fixed stratified fixture splits; ignoring train_n=%d, val_n=%d",
                train_n,
                val_n,
            )
        train_cases, val_cases, _ = split_multidomain_eval_cases(seed=train_seed)
        return (
            to_incident_diagnoser_examples(train_cases),
            to_incident_diagnoser_examples(val_cases),
        )
    if target not in ("agent", "diagnoser"):
        raise ValueError(f"Unsupported target: {target}. Choose 'agent', 'diagnoser', or 'incident'.")
    builder = to_agent_examples if target == "agent" else to_diagnoser_examples
    trainset = builder(n=train_n, seed=train_seed, iface=iface, variant=0)
    valset = builder(n=val_n, seed=val_seed, iface=iface, variant=1)
    return trainset, valset


def build_three_way_splits(
    target: str = "incident",
    train_n: int = 1,
    val_n: int = 1,
    test_n: int = 1,
    train_seed: int = 42,
    val_seed: int = 100,
    test_seed: int = 2026,
    iface: str = DEFAULT_INTERFACE,
) -> tuple[list[Any], list[Any], list[Any]]:
    """Build disjoint (trainset, valset, testset) so GEPA valset never leaks into Regression Guard.

    For ``target="incident"``, draws strictly disjoint multi-domain scenarios (30/15/15)
    from ``eval_fixtures.py``; ``train_n``, ``val_n``, ``test_n``, ``val_seed``,
    ``test_seed``, and ``iface`` are ignored for the fixed fixture bank. For
    ``target="agent"`` / ``"diagnoser"``, assigns distinct RNG seeds and distinct log
    phrasing variants (0/1/2) per split.
    """
    if target == "incident":
        if train_n != 1 or val_n != 1 or test_n != 1:
            log.warning(
                "target='incident' uses fixed stratified fixture splits; ignoring train_n=%d, val_n=%d, test_n=%d",
                train_n,
                val_n,
                test_n,
            )
        train_cases, val_cases, test_cases = split_multidomain_eval_cases(seed=train_seed)
        return (
            to_incident_diagnoser_examples(train_cases),
            to_incident_diagnoser_examples(val_cases),
            to_incident_diagnoser_examples(test_cases),
        )
    if target not in ("agent", "diagnoser"):
        raise ValueError(f"Unsupported target: {target}. Choose 'agent', 'diagnoser', or 'incident'.")
    builder = to_agent_examples if target == "agent" else to_diagnoser_examples
    trainset = builder(n=train_n, seed=train_seed, iface=iface, variant=0)
    valset = builder(n=val_n, seed=val_seed, iface=iface, variant=1)
    testset = builder(n=test_n, seed=test_seed, iface=iface, variant=2)
    return trainset, valset, testset
