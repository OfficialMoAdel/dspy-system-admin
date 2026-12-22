"""Extract real-world multi-domain DSPy training examples from closed-loop audit.jsonl logs."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from .constants import KNOWN_DISK_ISSUES, KNOWN_SYSTEMD_ISSUES, KNOWN_WIFI_ISSUES
from .signatures import DiagnosisResult

log = logging.getLogger(__name__)

KNOWN_ISSUES_BY_DOMAIN: dict[str, str] = {
    "wifi": KNOWN_WIFI_ISSUES,
    "systemd": KNOWN_SYSTEMD_ISSUES,
    "disk": KNOWN_DISK_ISSUES,
}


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


def _infer_domain(decision_rec: dict[str, Any], metrics: dict[str, Any]) -> str:
    explicit = decision_rec.get("domain")
    if explicit:
        return str(explicit)
    if "unit" in metrics or "active_state" in metrics:
        return "systemd"
    if "mount" in metrics or "space_pct" in metrics:
        return "disk"
    return "wifi"


def _infer_target(decision_rec: dict[str, Any], domain: str, metrics: dict[str, Any]) -> str:
    explicit = decision_rec.get("target")
    if explicit:
        return str(explicit)
    if domain == "systemd":
        return str(metrics.get("unit", "unknown.service"))
    if domain == "disk":
        return str(metrics.get("mount", "/"))
    return str(metrics.get("interface", "unknown"))


def _build_incident_record(
    decision_rec: dict[str, Any],
    *,
    expected_action: str,
    recovered: bool,
    diagnosis_override: dict[str, Any] | None = None,
    human_verified: bool = False,
    resolution_reason: str | None = None,
) -> dict[str, Any]:
    metrics = decision_rec.get("metrics") or {}
    domain = _infer_domain(decision_rec, metrics)
    target = _infer_target(decision_rec, domain, metrics)
    recent_logs = decision_rec.get("recent_logs") or (
        "No recent WiFi or NetworkManager errors in system logs."
        if domain == "wifi"
        else f"No recent logs recorded for {domain}:{target}."
    )
    previous_attempts = decision_rec.get(
        "previous_attempts",
        "None (first attempt in current window).",
    )

    if domain == "wifi" and {"interface", "state", "rx_mbps", "tx_mbps", "signal"} <= set(metrics):
        wifi_inputs: dict[str, Any] = {
            "interface": metrics["interface"],
            "state": metrics["state"],
            "rx_mbps": float(metrics["rx_mbps"]),
            "tx_mbps": float(metrics["tx_mbps"]),
            "signal": int(metrics["signal"]),
            "recent_logs": recent_logs,
            "previous_attempts": previous_attempts,
        }
    else:
        wifi_inputs = {
            "domain": domain,
            "target": target,
            "metrics": dict(metrics),
            "recent_logs": recent_logs,
            "known_issues": KNOWN_ISSUES_BY_DOMAIN.get(domain, ""),
            "previous_attempts": previous_attempts,
        }

    diag_payload = dict(decision_rec.get("diag") or {})
    if diagnosis_override:
        diag_payload.update(diagnosis_override)

    rec_out: dict[str, Any] = {
        "incident_id": decision_rec.get("incident_id"),
        "domain": domain,
        "target": target,
        "metrics": dict(metrics),
        "recent_logs": recent_logs,
        "known_issues": KNOWN_ISSUES_BY_DOMAIN.get(domain, ""),
        "inputs": wifi_inputs,
        "diagnosis": diag_payload,
        "expected_action": expected_action,
        "recovered": recovered,
        "human_verified": bool(human_verified),
        "mode": decision_rec.get("mode", "enforce"),
        "simulated": bool(decision_rec.get("simulated", False)),
        "ts": decision_rec.get("ts", ""),
    }
    if resolution_reason:
        rec_out["resolution_reason"] = resolution_reason
    return rec_out


def _should_skip_record(
    rec: dict[str, Any],
    *,
    include_simulated: bool,
    include_dry_run: bool,
    include_shadow: bool = False,
) -> bool:
    if not include_simulated and bool(rec.get("simulated", False)):
        return True
    if not include_dry_run and rec.get("mode") == "dry_run":
        return True
    return not include_shadow and rec.get("mode") == "shadow"


def extract_verified_incidents(
    audit_path: str | Path,
    only_recovered: bool = True,
    *,
    include_simulated: bool = False,
    include_dry_run: bool = False,
) -> list[dict[str, Any]]:
    """Correlate decision and verification events strictly by `incident_id` across all domains.

    Falls back to sequential correlation only for legacy records that lack `incident_id`.
    Excludes `simulated=True` and `mode="dry_run"` entries by default.
    """
    records = load_audit_records(audit_path)
    incidents: list[dict[str, Any]] = []
    pending_by_id: dict[str, dict[str, Any]] = {}
    decisions_by_id: dict[str, dict[str, Any]] = {}
    emitted_index_by_id: dict[str, int] = {}
    legacy_pending: dict[str, Any] | None = None

    for rec in records:
        if _should_skip_record(
            rec,
            include_simulated=include_simulated,
            include_dry_run=include_dry_run,
        ):
            continue

        event = rec.get("event")
        inc_id = rec.get("incident_id")

        if event == "decision":
            diag = rec.get("diag") or {}
            metrics = rec.get("metrics")
            if not metrics:
                if inc_id is None:
                    legacy_pending = None
                continue

            if inc_id is not None:
                decisions_by_id[str(inc_id)] = rec

            if not diag.get("issue_detected", False):
                built = _build_incident_record(rec, expected_action="none", recovered=True)
                if inc_id is not None:
                    emitted_index_by_id[str(inc_id)] = len(incidents)
                incidents.append(built)
                if inc_id is None:
                    legacy_pending = None
            else:
                if inc_id is not None:
                    pending_by_id[str(inc_id)] = rec
                else:
                    legacy_pending = rec

        elif event == "verification":
            matched_decision: dict[str, Any] | None = None
            if inc_id is not None:
                matched_decision = pending_by_id.pop(str(inc_id), None)
            elif legacy_pending is not None:
                matched_decision = legacy_pending
                legacy_pending = None

            if matched_decision is None:
                continue

            recovered = bool(rec.get("recovered", False))
            if only_recovered and not recovered:
                continue

            expected_action = rec.get("action") or (
                matched_decision.get("decision") or {}
            ).get("action", "none")
            built = _build_incident_record(
                matched_decision,
                expected_action=expected_action,
                recovered=recovered,
            )
            if inc_id is not None:
                emitted_index_by_id[str(inc_id)] = len(incidents)
            incidents.append(built)

        elif event == "human_resolution":
            # Feed verified human resolution labels back as clean ground truth for DSPy optimization
            resolution = str(rec.get("resolution", "")).strip().lower()
            if resolution == "snoozed" or inc_id is None:
                continue
            inc_key = str(inc_id)
            matched_decision = pending_by_id.pop(inc_key, None) or decisions_by_id.get(inc_key)
            if matched_decision is None:
                continue

            recovered = bool(rec.get("recovered", True))
            if only_recovered and not recovered:
                continue

            diag_override: dict[str, Any] = {}
            if rec.get("verified_issue_type"):
                v_itype = str(rec["verified_issue_type"])
                diag_override["issue_type"] = v_itype
                diag_override["issue_detected"] = v_itype != "none"
                if v_itype == "none" and not rec.get("verified_severity"):
                    diag_override["severity"] = "none"
            if rec.get("verified_severity"):
                diag_override["severity"] = str(rec["verified_severity"])

            if rec.get("verified_action"):
                expected_action = str(rec["verified_action"])
            elif diag_override.get("issue_detected") is False:
                expected_action = "none"
            elif resolution == "resolved_manually":
                expected_action = "escalate"
            else:
                expected_action = str(
                    (matched_decision.get("decision") or {}).get("action", "escalate")
                )

            built = _build_incident_record(
                matched_decision,
                expected_action=expected_action,
                recovered=recovered,
                diagnosis_override=diag_override or None,
                human_verified=True,
                resolution_reason=str(rec.get("reason") or "") or None,
            )
            # If the incident was previously emitted (e.g. button click followed by detailed /resolve),
            # replace it in-place with the latest human-verified ground truth.
            if inc_key in emitted_index_by_id:
                incidents[emitted_index_by_id[inc_key]] = built
            else:
                emitted_index_by_id[inc_key] = len(incidents)
                incidents.append(built)

    return incidents


def audit_to_dspy_examples(
    audit_path: str | Path,
    target: str = "agent",
    only_recovered: bool = True,
    *,
    include_simulated: bool = False,
    include_dry_run: bool = False,
):
    """Convert correlated multi-domain audit.jsonl incidents into DSPy Examples."""
    import dspy

    incidents = extract_verified_incidents(
        audit_path,
        only_recovered=only_recovered,
        include_simulated=include_simulated,
        include_dry_run=include_dry_run,
    )
    examples = []
    for inc in incidents:
        try:
            diag_obj = DiagnosisResult(**inc["diagnosis"])
        except Exception as e:
            log.warning("Skipping invalid audit diagnosis %s: %s", inc["diagnosis"], e)
            continue

        if target == "incident":
            examples.append(
                dspy.Example(
                    domain=inc["domain"],
                    target=inc["target"],
                    metrics=inc["metrics"],
                    recent_logs=inc["recent_logs"],
                    known_issues=inc["known_issues"],
                    diagnosis=diag_obj,
                    expected_action=inc["expected_action"],
                ).with_inputs("domain", "target", "metrics", "recent_logs", "known_issues")
            )
            continue

        # WiFi-shaped NetworkDiagnoser / SysAdminAgent targets skip non-WiFi records cleanly
        if inc["domain"] != "wifi":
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
    *,
    include_simulated: bool = False,
    include_dry_run: bool = False,
) -> int:
    """Export verified multi-domain incidents from audit.jsonl into a clean JSONL training file."""
    incidents = extract_verified_incidents(
        audit_path,
        only_recovered=only_recovered,
        include_simulated=include_simulated,
        include_dry_run=include_dry_run,
    )
    out = Path(output_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for inc in incidents:
            f.write(json.dumps(inc, ensure_ascii=False) + "\n")
    log.info("Exported %d audit incidents to %s", len(incidents), out)
    return len(incidents)
