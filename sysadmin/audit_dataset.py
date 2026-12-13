"""Extract real-world DSPy training examples from closed-loop audit.jsonl logs."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from .constants import KNOWN_WIFI_ISSUES
from .signatures import DiagnosisResult

log = logging.getLogger(__name__)


def load_audit_records(audit_path: str | Path) -> list[dict[str, Any]]:
    """Read valid JSONL entries from an audit log file."""
    path = Path(audit_path).expanduser()
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            log.warning("Skipping malformed JSONL line in %s", path)
    return records


def extract_verified_incidents(
    audit_path: str | Path,
    only_recovered: bool = True,
) -> list[dict[str, Any]]:
    """Correlate decision events with subsequent verification events from audit.jsonl.

    Returns normalized incident dicts suitable for converting to DSPy examples or exporting.
    """
    records = load_audit_records(audit_path)
    incidents: list[dict[str, Any]] = []
    pending_decision: dict[str, Any] | None = None

    for rec in records:
        event = rec.get("event")
        if event == "decision":
            diag = rec.get("diag") or {}
            metrics = rec.get("metrics")
            if not metrics:
                pending_decision = None
                continue
            if not diag.get("issue_detected", False):
                # Healthy decision needs no post-action verification
                incidents.append(
                    {
                        "inputs": {
                            "interface": metrics["interface"],
                            "state": metrics["state"],
                            "rx_mbps": float(metrics["rx_mbps"]),
                            "tx_mbps": float(metrics["tx_mbps"]),
                            "signal": int(metrics["signal"]),
                            "recent_logs": rec.get(
                                "recent_logs",
                                "No recent WiFi or NetworkManager errors in system logs.",
                            ),
                            "previous_attempts": rec.get(
                                "previous_attempts",
                                "None (first attempt in current window).",
                            ),
                        },
                        "diagnosis": diag,
                        "expected_action": "none",
                        "recovered": True,
                        "ts": rec.get("ts", ""),
                    }
                )
                pending_decision = None
            else:
                pending_decision = rec
        elif event == "verification" and pending_decision is not None:
            recovered = bool(rec.get("recovered", False))
            if only_recovered and not recovered:
                pending_decision = None
                continue
            metrics = pending_decision["metrics"]
            incidents.append(
                {
                    "inputs": {
                        "interface": metrics["interface"],
                        "state": metrics["state"],
                        "rx_mbps": float(metrics["rx_mbps"]),
                        "tx_mbps": float(metrics["tx_mbps"]),
                        "signal": int(metrics["signal"]),
                        "recent_logs": pending_decision.get(
                            "recent_logs",
                            "No recent WiFi or NetworkManager errors in system logs.",
                        ),
                        "previous_attempts": pending_decision.get(
                            "previous_attempts",
                            "None (first attempt in current window).",
                        ),
                    },
                    "diagnosis": pending_decision["diag"],
                    "expected_action": rec.get("action")
                    or (pending_decision.get("decision") or {}).get("action", "none"),
                    "recovered": recovered,
                    "ts": pending_decision.get("ts", ""),
                }
            )
            pending_decision = None

    return incidents


def audit_to_dspy_examples(
    audit_path: str | Path,
    target: str = "agent",
    only_recovered: bool = True,
):
    """Convert correlated audit.jsonl incidents into DSPy Examples."""
    import dspy

    incidents = extract_verified_incidents(audit_path, only_recovered=only_recovered)
    examples = []
    for inc in incidents:
        try:
            diag_obj = DiagnosisResult(**inc["diagnosis"])
        except Exception as e:
            log.warning("Skipping invalid audit diagnosis %s: %s", inc["diagnosis"], e)
            continue

        inp = dict(inc["inputs"])
        if target == "diagnoser":
            inp.pop("previous_attempts", None)
            inp["known_issues"] = KNOWN_WIFI_ISSUES
            examples.append(
                dspy.Example(diagnosis=diag_obj, **inp).with_inputs(
                    "interface",
                    "state",
                    "rx_mbps",
                    "tx_mbps",
                    "signal",
                    "recent_logs",
                    "known_issues",
                )
            )
        else:
            examples.append(
                dspy.Example(
                    diagnosis=diag_obj,
                    expected_action=inc["expected_action"],
                    **inp,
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


def export_audit_dataset(
    audit_path: str | Path,
    output_path: str | Path,
    only_recovered: bool = True,
) -> int:
    """Export correlated audit incidents to a clean JSONL dataset file for review or training."""
    incidents = extract_verified_incidents(audit_path, only_recovered=only_recovered)
    out = Path(output_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for inc in incidents:
            f.write(json.dumps(inc, ensure_ascii=False) + "\n")
    return len(incidents)
