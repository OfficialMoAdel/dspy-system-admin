"""[EXPERIMENTAL] Export strictly verified Teacher Traces to ChatML JSONL for offline SFT distillation.

Note: Production remediation routes diagnoses deterministically via `PolicyEngine` rather than a
second LLM call. The `decide_action` ChatML records below are optional legacy distillation outputs.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..config.constants import (
    ACTION_SPECS,
    DEFAULT_LLM_TIMEOUT,
    DEFAULT_MODEL,
    GEPA_MIN_LLM_TIMEOUT,
    KNOWN_WIFI_ISSUES,
    get_action_description,
)
from .agent import SysAdminAgent, configure_lm
from .audit_dataset import audit_to_dspy_examples
from .dataset import build_splits
from .optimize import agent_metric

if TYPE_CHECKING:
    from ..config import AppConfig

log = logging.getLogger(__name__)

EXPERIMENTAL_WARNING = (
    "teacher_export is experimental: production serving uses DSPy IncidentDiagnoser + deterministic PolicyEngine."
)

DIAGNOSER_SYSTEM_PROMPT = (
    "You are a Linux WiFi network diagnostics specialist for MediaTek MT7925 systems. "
    "Analyze the interface metrics and recent kernel/NetworkManager logs, then return ONLY "
    "a valid JSON object with keys: issue_detected (boolean), issue_type, and severity."
)

DECIDER_SYSTEM_PROMPT = (
    "You are a least-privilege Linux system administration agent. "
    "Choose the lowest effective tiered remediation action from allowed_actions based on "
    "the structured diagnosis and previous attempts. Return ONLY a valid JSON object with "
    "keys: decision (action, confidence) and reasoning."
)


def _automated_wifi_actions_payload() -> list[dict[str, Any]]:
    specs = [
        {
            "action": name,
            "tier": spec.tier,
            "desc": get_action_description(spec),
        }
        for name, spec in ACTION_SPECS.items()
        if spec.domain == "wifi" and spec.auto_remediate
    ]
    specs.extend(
        [
            {"action": "escalate", "tier": 4, "desc": "Halt automated remediation and alert human admin"},
            {"action": "none", "tier": 0, "desc": "No remediation action needed"},
        ]
    )
    return specs


def _format_diagnoser_sample(
    inputs: dict[str, Any],
    diag_dict: dict[str, Any],
    teacher_model: str,
    include_metadata: bool = True,
) -> dict[str, Any]:
    user_payload = {
        "interface": inputs["interface"],
        "state": inputs["state"],
        "rx_mbps": inputs["rx_mbps"],
        "tx_mbps": inputs["tx_mbps"],
        "signal": inputs["signal"],
        "recent_logs": inputs.get(
            "recent_logs", "No recent WiFi or NetworkManager errors in system logs."
        ),
        "known_issues": KNOWN_WIFI_ISSUES,
    }
    record: dict[str, Any] = {
        "messages": [
            {"role": "system", "content": DIAGNOSER_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            {"role": "assistant", "content": json.dumps(diag_dict, ensure_ascii=False)},
        ]
    }
    if include_metadata:
        record["metadata"] = {
            "task": "diagnose_network",
            "issue_type": diag_dict.get("issue_type"),
            "severity": diag_dict.get("severity"),
            "teacher_model": teacher_model,
            "experimental": True,
        }
    return record


def _format_decider_sample(
    inputs: dict[str, Any],
    diag_dict: dict[str, Any],
    dec_dict: dict[str, Any],
    reasoning: str,
    teacher_model: str,
    include_metadata: bool = True,
) -> dict[str, Any]:
    user_payload = {
        "diagnosis": diag_dict,
        "previous_attempts": inputs.get(
            "previous_attempts", "None (first attempt in current window)."
        ),
        "allowed_actions": _automated_wifi_actions_payload(),
    }
    assistant_payload = {
        "decision": dec_dict,
        "reasoning": reasoning,
    }
    record: dict[str, Any] = {
        "messages": [
            {"role": "system", "content": DECIDER_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            {"role": "assistant", "content": json.dumps(assistant_payload, ensure_ascii=False)},
        ]
    }
    if include_metadata:
        record["metadata"] = {
            "task": "decide_action",
            "action": dec_dict.get("action"),
            "issue_type": diag_dict.get("issue_type"),
            "teacher_model": teacher_model,
            "experimental": True,
        }
    return record


def collect_teacher_traces(
    agent: SysAdminAgent,
    dataset: list,
    teacher_model: str,
    request_delay: float = 1.0,
    max_retries: int = 2,
    retry_backoff: float = 5.0,
    include_metadata: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Run teacher agent over dataset and keep ONLY traces passing strict agent_metric."""
    records: list[dict[str, Any]] = []
    stats = {
        "total_examples": len(dataset),
        "passed_examples": 0,
        "rejected_examples": 0,
        "failed_calls": 0,
        "exported_records": 0,
    }
    attempts_allowed = max(1, int(max_retries) + 1)

    for idx, ex in enumerate(dataset):
        if idx > 0 and request_delay > 0:
            time.sleep(request_delay)

        pred = None
        last_err: Exception | None = None
        for attempt in range(attempts_allowed):
            try:
                pred = agent(**ex.inputs())
                last_err = None
                break
            except Exception as e:
                last_err = e
                if attempt < attempts_allowed - 1:
                    wait = retry_backoff * (2 ** attempt)
                    log.warning(
                        "Teacher trace sample %d failed (attempt %d/%d): %s — retrying in %.1fs",
                        idx + 1,
                        attempt + 1,
                        attempts_allowed,
                        e,
                        wait,
                    )
                    if wait > 0:
                        time.sleep(wait)

        if last_err is not None or pred is None:
            log.warning("Skipping sample %d after teacher call failure: %s", idx + 1, last_err)
            stats["failed_calls"] += 1
            continue

        is_exact = bool(agent_metric(ex, pred, trace=["strict"]))
        if not is_exact:
            log.info("Rejected imperfect teacher trace on sample %d", idx + 1)
            stats["rejected_examples"] += 1
            continue

        diag, dec, reason = pred
        diag_dict = diag.model_dump()
        dec_dict = dec.model_dump()
        inp = dict(ex.inputs())

        records.append(
            _format_diagnoser_sample(
                inputs=inp,
                diag_dict=diag_dict,
                teacher_model=teacher_model,
                include_metadata=include_metadata,
            )
        )
        if diag.issue_detected:
            records.append(
                _format_decider_sample(
                    inputs=inp,
                    diag_dict=diag_dict,
                    dec_dict=dec_dict,
                    reasoning=reason,
                    teacher_model=teacher_model,
                    include_metadata=include_metadata,
                )
            )
        stats["passed_examples"] += 1

    stats["exported_records"] = len(records)
    return records, stats


def export_teacher_traces(
    model: str | None = None,
    output_path: str = "artifacts/teacher_traces.jsonl",
    train_n: int = 2,
    audit_path: str | None = None,
    compiled_model: str | None = None,
    env_path: str | None = None,
    config: AppConfig | None = None,
    request_delay: float = 1.0,
    max_retries: int = 2,
    include_metadata: bool = True,
) -> dict[str, Any]:
    """[Experimental] Generate and save verified teacher traces in ChatML JSONL format."""
    log.warning(EXPERIMENTAL_WARNING)
    resolved_model = model or (config.llm_model if config is not None else DEFAULT_MODEL)
    export_timeout = max(
        config.llm_timeout if config is not None else DEFAULT_LLM_TIMEOUT,
        GEPA_MIN_LLM_TIMEOUT,
    )
    configure_lm(
        model=resolved_model,
        env_path=env_path,
        config=config,
        cache=False,
        timeout=export_timeout,
    )

    trainset, _ = build_splits(target="agent", train_n=train_n, val_n=1)
    audit_added = 0
    if audit_path:
        real_examples = audit_to_dspy_examples(audit_path, target="agent", only_recovered=True)
        audit_added = len(real_examples)
        if real_examples:
            trainset = real_examples + trainset
            log.info("Prepended %d real verified audit examples to teacher dataset", audit_added)

    agent = SysAdminAgent(compiled_path=compiled_model or None)
    records, stats = collect_teacher_traces(
        agent=agent,
        dataset=trainset,
        teacher_model=resolved_model,
        request_delay=request_delay,
        max_retries=max_retries,
        include_metadata=include_metadata,
    )

    out = Path(output_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    log.info(
        "Exported %d verified chat records (%d/%d examples passed) -> %s",
        stats["exported_records"],
        stats["passed_examples"],
        stats["total_examples"],
        out,
    )
    return {
        "output_path": str(out),
        "teacher_model": resolved_model,
        "audit_examples_added": audit_added,
        "experimental": True,
        **stats,
    }
