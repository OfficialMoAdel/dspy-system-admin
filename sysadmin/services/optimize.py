"""DSPy optimization (BootstrapFewShot, SIMBA, GEPA), retry-safe evaluation, and leak-free regression guard."""
from __future__ import annotations

import logging
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import dspy

from ..config.constants import DEFAULT_LLM_TIMEOUT, GEPA_MIN_LLM_TIMEOUT
from ..config.settings import parse_strict_positive_float
from ..shared.env_io import parse_env_file
from .agent import IncidentDiagnoser, NetworkDiagnoser, SysAdminAgent, build_lm, configure_lm
from .audit_dataset import audit_to_dspy_examples
from .dataset import build_three_way_splits, extract_example_domain, stratify_three_way_examples

if TYPE_CHECKING:
    from ..config import AppConfig

log = logging.getLogger(__name__)

DEFAULT_AGENT_ARTIFACT = "artifacts/compiled_agent.json"
DEFAULT_DIAGNOSER_ARTIFACT = "artifacts/compiled_diagnoser.json"
DEFAULT_INCIDENT_ARTIFACT = "artifacts/compiled_incident_diagnoser.json"
DEFAULT_MAX_AUDIT_EXAMPLES = 120


def _sample_stratified_examples(examples: list[Any], cap: int, *, seed: int = 42) -> list[Any]:
    """Deterministically cap ``examples`` to ``cap`` items via round-robin sampling across domains."""
    if cap <= 0 or len(examples) <= cap:
        return list(examples)
    rng = random.Random(seed)
    by_domain: dict[str, list[Any]] = {}
    for ex in examples:
        by_domain.setdefault(_example_domain(ex), []).append(ex)
    ordered_domains = sorted(by_domain)
    for dom in ordered_domains:
        rng.shuffle(by_domain[dom])

    sampled: list[Any] = []
    idx = 0
    while len(sampled) < cap:
        progressed = False
        for dom in ordered_domains:
            bucket = by_domain[dom]
            if idx < len(bucket):
                sampled.append(bucket[idx])
                progressed = True
                if len(sampled) >= cap:
                    break
        if not progressed:
            break
        idx += 1
    return sampled


def diagnoser_metric(example, pred, trace=None) -> float | bool:
    """Evaluate IncidentDiagnoser / NetworkDiagnoser output against expected DiagnosisResult."""
    diag = getattr(pred, "diagnosis", pred)
    if diag is None:
        return False if trace is not None else 0.0

    expected = example.diagnosis
    exact = (
        diag.issue_detected == expected.issue_detected
        and diag.issue_type == expected.issue_type
        and diag.severity == expected.severity
    )
    if trace is not None:
        return bool(exact)

    if diag.issue_detected != expected.issue_detected:
        return 0.0

    score = 0.5
    if diag.issue_type == expected.issue_type:
        score += 0.25
    if diag.severity == expected.severity:
        score += 0.25
    return round(score, 4)


def agent_metric(example, pred, trace=None) -> float | bool:
    """Evaluate end-to-end SysAdminAgent `(diag, dec, reason)` output."""
    if pred is None:
        return False if trace is not None else 0.0

    if isinstance(pred, tuple) and len(pred) >= 2:
        diag, dec = pred[0], pred[1]
    else:
        diag = getattr(pred, "diagnosis", None)
        dec = getattr(pred, "decision", None)

    if diag is None or dec is None:
        return False if trace is not None else 0.0

    expected_diag = example.diagnosis
    expected_action = example.expected_action

    diag_exact = (
        diag.issue_detected == expected_diag.issue_detected
        and diag.issue_type == expected_diag.issue_type
        and diag.severity == expected_diag.severity
    )
    action_exact = dec.action == expected_action

    if trace is not None:
        return bool(diag_exact and action_exact)

    score = 0.0
    if diag.issue_detected == expected_diag.issue_detected:
        score += 0.25
        if diag.issue_type == expected_diag.issue_type:
            score += 0.25
        if diag.severity == expected_diag.severity:
            score += 0.15
    if action_exact:
        score += 0.35
    return round(score, 4)


def gepa_diagnoser_feedback_metric(
    gold,
    pred,
    trace=None,
    pred_name: str | None = None,
    pred_trace=None,
):
    """Rich textual feedback metric for dspy.GEPA on IncidentDiagnoser / NetworkDiagnoser."""
    score = float(diagnoser_metric(gold, pred, trace=None))
    diag = getattr(pred, "diagnosis", pred)
    exp = gold.diagnosis

    if diag is None:
        return dspy.Prediction(
            score=0.0,
            feedback=(
                "Output diagnosis was None. Always return a valid DiagnosisResult with boolean "
                "issue_detected, exact issue_type, and exact severity."
            ),
        )

    errors: list[str] = []
    if diag.issue_detected != exp.issue_detected:
        errors.append(
            f"issue_detected was {diag.issue_detected} but expected {exp.issue_detected}. "
            "Do not flag healthy or idle links/services/disks as issues."
        )
    if diag.issue_type != exp.issue_type:
        errors.append(
            f"issue_type was '{diag.issue_type}' but expected '{exp.issue_type}'. "
            "Check recent_logs and metrics carefully to classify the exact domain issue_type."
        )
    if diag.severity != exp.severity:
        errors.append(
            f"severity was '{diag.severity}' but expected '{exp.severity}'."
        )

    feedback = (
        "Correct diagnosis across all fields."
        if not errors
        else "Diagnosis errors: " + " ".join(errors)
    )
    return dspy.Prediction(score=score, feedback=feedback)


def gepa_agent_feedback_metric(
    gold,
    pred,
    trace=None,
    pred_name: str | None = None,
    pred_trace=None,
):
    """Rich textual feedback metric for dspy.GEPA on end-to-end SysAdminAgent."""
    score = float(agent_metric(gold, pred, trace=None))
    if isinstance(pred, tuple) and len(pred) >= 2:
        diag, dec = pred[0], pred[1]
    else:
        diag = getattr(pred, "diagnosis", None)
        dec = getattr(pred, "decision", None)

    if diag is None or dec is None:
        return dspy.Prediction(
            score=0.0,
            feedback="Agent returned None for diagnosis or decision. Ensure valid Pydantic outputs.",
        )

    exp_diag = gold.diagnosis
    exp_action = gold.expected_action
    diag_errors: list[str] = []
    action_errors: list[str] = []

    if diag.issue_detected != exp_diag.issue_detected:
        diag_errors.append(
            f"issue_detected={diag.issue_detected} (expected {exp_diag.issue_detected})."
        )
    if diag.issue_type != exp_diag.issue_type:
        diag_errors.append(
            f"issue_type='{diag.issue_type}' (expected '{exp_diag.issue_type}'; inspect recent_logs and TX/RX ratio)."
        )
    if diag.severity != exp_diag.severity:
        diag_errors.append(
            f"severity='{diag.severity}' (expected '{exp_diag.severity}')."
        )
    if dec.action != exp_action:
        action_errors.append(
            f"Selected action '{dec.action}' instead of '{exp_action}'. "
            "Follow tiered rules strictly: wifi_rx_degraded -> Tier 1 'wifi_reset'; "
            "interface_down -> Tier 1 'wifi_up'; auth_or_dhcp_error -> Tier 2 'nmcli_reconnect'; "
            "firmware_hang -> Tier 3 'driver_reload'; healthy -> 'none'."
        )

    if pred_name and "diagnoser" in pred_name:
        fb = (
            "Diagnoser output matched expected diagnosis."
            if not diag_errors
            else "Diagnoser mismatch: " + " ".join(diag_errors)
        )
    else:
        all_errors = diag_errors + action_errors
        fb = (
            "Perfect end-to-end diagnosis and tiered action."
            if not all_errors
            else " ".join(all_errors)
        )

    return dspy.Prediction(score=score, feedback=fb)


metric = diagnoser_metric


def _example_domain(ex: Any) -> str:
    return extract_example_domain(ex)


def _fmt_pct(score: float | None) -> str:
    if score is None:
        return "N/A"
    return f"{score * 100:.2f}%"


def _fmt_delta_pct(delta: float | None) -> str:
    if delta is None:
        return "N/A"
    sign = "+" if delta >= 0 else ""
    return f"{sign}{delta * 100:.2f}%"


def format_optimization_report_md(result: dict[str, Any]) -> str:
    """Render a dated Markdown evaluation report for a `run_optimization()` result."""
    lines: list[str] = [
        "# DSPy Optimization Evaluation Report",
        "",
        "## Run Metadata",
        "",
        "| Field | Value |",
        "| :--- | :--- |",
        f"| **Timestamp (UTC)** | `{result.get('evaluated_at', 'unknown')}` |",
        f"| **Target Module** | `{result.get('target', 'unknown')}` |",
        f"| **Optimizer** | `{result.get('optimizer', 'unknown')}` |",
        f"| **LLM Model** | `{result.get('model', 'unknown')}` |",
    ]
    if result.get("reflection_model"):
        lines.append(f"| **Reflection Model** | `{result['reflection_model']}` |")
    lines.extend(
        [
            f"| **Splits (Train / Val / Test)** | `{result.get('train_size', 0)} / {result.get('val_size', 0)} / {result.get('test_size', 0)}` (audit added: `{result.get('audit_examples_added', 0)}`) |",
            f"| **Artifact Path** | `{result.get('output_path', '')}` |",
            f"| **Regression Guard / Status** | **{result.get('verdict', 'SAVED' if result.get('saved') else 'SKIPPED')}** |",
            "",
            "## Held-Out Test Summary",
            "",
        ]
    )

    base = result.get("baseline_score")
    opt = result.get("optimized_score")
    delta = round(opt - base, 4) if (base is not None and opt is not None) else None
    lines.extend(
        [
            "| Metric | Score |",
            "| :--- | :---: |",
            f"| **Baseline** | {_fmt_pct(base)} |",
            f"| **Optimized** | {_fmt_pct(opt)} |",
            f"| **Delta** | {_fmt_delta_pct(delta)} |",
            "",
            "## Per-Domain Test Breakdown",
            "",
        ]
    )

    per_domain = result.get("per_domain") or {}
    if per_domain:
        lines.extend(
            [
                "| Domain | Cases | Baseline | Optimized | Delta |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for dom in sorted(per_domain):
            info = per_domain[dom]
            lines.append(
                f"| `{dom}` | {info.get('count', 0)} | "
                f"{_fmt_pct(info.get('baseline_score'))} | "
                f"{_fmt_pct(info.get('optimized_score'))} | "
                f"{_fmt_delta_pct(info.get('delta'))} |"
            )
    else:
        lines.append("_Per-domain breakdown unavailable (evaluation skipped or mocked)._")

    lines.append("")
    return "\n".join(lines)


def evaluate_module(
    module: dspy.Module,
    dataset: list,
    metric_fn,
    request_delay: float = 0.0,
    max_retries: int = 2,
    retry_backoff: float = 5.0,
    *,
    details_out: dict[str, Any] | None = None,
) -> float:
    """Evaluate a module sequentially with retry + exponential backoff for transient API errors."""
    if not dataset:
        if details_out is not None:
            details_out["total"] = 0
            details_out["by_domain"] = {}
        return 0.0

    attempts_allowed = max(1, int(max_retries) + 1)
    scores: list[float] = []
    domain_scores: dict[str, list[float]] = {}

    for idx, ex in enumerate(dataset):
        if idx > 0 and request_delay > 0:
            time.sleep(request_delay)

        score = 0.0
        for attempt in range(attempts_allowed):
            try:
                pred = module(**ex.inputs())
                score = float(metric_fn(ex, pred, trace=None))
                break
            except Exception as e:
                if attempt < attempts_allowed - 1:
                    wait = retry_backoff * (2 ** attempt)
                    log.warning(
                        "Evaluation sample %d failed (attempt %d/%d): %s — retrying in %.1fs",
                        idx + 1,
                        attempt + 1,
                        attempts_allowed,
                        e,
                        wait,
                    )
                    if wait > 0:
                        time.sleep(wait)
                else:
                    log.warning(
                        "Evaluation sample %d failed after %d attempts: %s",
                        idx + 1,
                        attempts_allowed,
                        e,
                    )
                    score = 0.0
        scores.append(score)
        domain_scores.setdefault(_example_domain(ex), []).append(score)

    if details_out is not None:
        details_out["total"] = len(scores)
        details_out["by_domain"] = {
            dom: {
                "count": len(vals),
                "score": round(sum(vals) / len(vals), 4),
                "exact_matches": sum(1 for v in vals if v >= 1.0),
            }
            for dom, vals in sorted(domain_scores.items())
        }

    return round(sum(scores) / len(scores), 4)


def _resolve_target_spec(target: str) -> tuple[dspy.Module, Any, Any, str]:
    """Instantiate the target DSPy module and return ``(module, metric_fn, gepa_metric_fn, default_out)``."""
    if target == "agent":
        return SysAdminAgent(), agent_metric, gepa_agent_feedback_metric, DEFAULT_AGENT_ARTIFACT
    if target == "diagnoser":
        return NetworkDiagnoser(), diagnoser_metric, gepa_diagnoser_feedback_metric, DEFAULT_DIAGNOSER_ARTIFACT
    if target == "incident":
        return IncidentDiagnoser(), diagnoser_metric, gepa_diagnoser_feedback_metric, DEFAULT_INCIDENT_ARTIFACT
    raise ValueError(f"Unsupported target: {target}. Choose 'agent', 'diagnoser', or 'incident'.")


def _compile_with_optimizer(
    *,
    optimizer_name: str,
    target: str,
    module: dspy.Module,
    trainset: list,
    valset: list,
    testset: list,
    metric_fn: Any,
    gepa_metric_fn: Any,
    max_demos: int,
    max_rounds: int,
    base_lm: Any,
    resolved_model: str,
    reflection_model: str | None,
    env_path: str | None,
    config: AppConfig | None = None,
    use_cache: bool = True,
    gepa_timeout: float | None = None,
    gepa_budget: str,
    gepa_max_metric_calls: int | None,
    num_threads: int,
) -> tuple[dspy.Module, str | None]:
    """Dispatch DSPy optimization strategy and return ``(optimized_module, resolved_reflection_model)``."""
    if optimizer_name == "bootstrap":
        optimizer = dspy.BootstrapFewShot(
            metric=metric_fn,
            max_bootstrapped_demos=max_demos,
            max_labeled_demos=max_demos,
            max_rounds=max_rounds,
        )
        log.info("Compiling %s using bootstrap on %d training examples...", target, len(trainset))
        return optimizer.compile(module, trainset=trainset), None

    if optimizer_name == "simba":
        optimizer = dspy.SIMBA(
            metric=metric_fn,
            max_demos=max_demos,
            max_steps=max(2, max_rounds),
        )
        log.info("Compiling %s using simba on %d training examples...", target, len(trainset))
        return optimizer.compile(module, trainset=trainset), None

    if optimizer_name == "gepa":
        if reflection_model:
            refl_lm, refl_name = build_lm(
                model=reflection_model,
                temp=1.0,
                env_path=env_path,
                config=config,
                cache=use_cache,
                timeout=gepa_timeout,
            )
            resolved_reflection_model: str | None = refl_name
            log.info("Using dedicated GEPA reflection LM: %s", refl_name)
        else:
            refl_lm = base_lm
            resolved_reflection_model = str(resolved_model)
            log.info("Using primary LM as GEPA reflection LM")

        gepa_kwargs: dict[str, Any] = {
            "metric": gepa_metric_fn,
            "reflection_lm": refl_lm,
            "num_threads": max(1, int(num_threads)),
        }
        if gepa_max_metric_calls is not None and gepa_max_metric_calls > 0:
            gepa_kwargs["max_metric_calls"] = int(gepa_max_metric_calls)
        else:
            gepa_kwargs["auto"] = gepa_budget

        try:
            optimizer = dspy.GEPA(**gepa_kwargs)
        except ImportError as e:
            raise ImportError(
                "dspy.GEPA requires the 'gepa' package (supported on Python < 3.15). "
                "Install it with: pip install gepa"
            ) from e

        log.info(
            "Compiling %s using GEPA on %d train / %d val examples (held-out test=%d)...",
            target,
            len(trainset),
            len(valset),
            len(testset),
        )
        return optimizer.compile(module, trainset=trainset, valset=valset), resolved_reflection_model

    raise ValueError(f"Unsupported optimizer: {optimizer_name}. Choose 'bootstrap', 'simba', or 'gepa'.")


def _apply_regression_guard(
    *,
    optimized: dspy.Module,
    target: str,
    out: Path,
    baseline_score: float | None,
    optimized_score: float | None,
    skip_eval: bool,
    force_save: bool,
) -> tuple[bool, bool, str]:
    """Enforce regression guard and save compiled artifact if permitted; returns ``(saved, regressed, verdict)``."""
    regressed = (
        baseline_score is not None
        and optimized_score is not None
        and optimized_score < baseline_score
    )
    if regressed and not force_save and baseline_score is not None and optimized_score is not None:
        log.warning(
            "Skipping save: optimized test score (%.2f%%) is below baseline (%.2f%%). "
            "Pass --force-save to save anyway.",
            optimized_score * 100,
            baseline_score * 100,
        )
        return False, True, "SKIPPED (below baseline)"

    out.parent.mkdir(parents=True, exist_ok=True)
    optimized.save(str(out))
    log.info("Saved compiled %s to %s", target, out)
    if skip_eval:
        return True, regressed, "SAVED (eval skipped)"
    if regressed and force_save:
        return True, True, "SAVED (force-save override)"
    return True, regressed, "SAVED"


def _compute_per_domain_breakdown(
    baseline_details: dict[str, Any],
    optimized_details: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Combine baseline and optimized per-domain evaluation details with score deltas."""
    base_domains = baseline_details.get("by_domain") or {}
    opt_domains = optimized_details.get("by_domain") or {}
    per_domain: dict[str, dict[str, Any]] = {}
    for dom in sorted(set(base_domains) | set(opt_domains)):
        b_info = base_domains.get(dom)
        o_info = opt_domains.get(dom)
        b_score = b_info["score"] if b_info is not None else None
        o_score = o_info["score"] if o_info is not None else None
        cnt = (o_info or b_info or {}).get("count", 0)
        per_domain[dom] = {
            "count": cnt,
            "baseline_score": b_score,
            "optimized_score": o_score,
            "delta": round(o_score - b_score, 4) if (b_score is not None and o_score is not None) else None,
        }
    return per_domain


def run_optimization(
    model: str | None = None,
    target: str = "incident",
    optimizer_name: str = "bootstrap",
    train_n: int = 1,
    val_n: int = 1,
    test_n: int = 1,
    max_demos: int = 4,
    max_rounds: int = 1,
    output_path: str | None = None,
    env_path: str | None = None,
    config: AppConfig | None = None,
    use_cache: bool = True,
    audit_path: str | None = None,
    max_audit_examples: int | None = DEFAULT_MAX_AUDIT_EXAMPLES,
    skip_eval: bool = False,
    force_save: bool = False,
    request_delay: float = 0.0,
    eval_retries: int = 2,
    reflection_model: str | None = None,
    gepa_budget: str = "light",
    gepa_max_metric_calls: int | None = None,
    num_threads: int = 1,
    report_md_path: str | None = None,
    now: datetime | None = None,
) -> dict:
    """Configure LM, optimize on train/val, and evaluate regression guard on strictly disjoint testset."""
    module, metric_fn, gepa_metric_fn, default_out = _resolve_target_spec(target)
    gepa_timeout: float | None = None
    if optimizer_name == "gepa":
        if config is not None:
            base_timeout = config.llm_timeout
        else:
            raw_env_timeout = os.getenv("SYSADMIN_LLM_TIMEOUT")
            if (raw_env_timeout is None or raw_env_timeout.strip() == "") and env_path is not None:
                _, file_env = parse_env_file(env_path)
                raw_env_timeout = file_env.get("SYSADMIN_LLM_TIMEOUT")
            base_timeout = parse_strict_positive_float(
                raw_env_timeout,
                DEFAULT_LLM_TIMEOUT,
                field_name="SYSADMIN_LLM_TIMEOUT",
            )
        gepa_timeout = max(base_timeout, GEPA_MIN_LLM_TIMEOUT)
    base_lm = configure_lm(
        model=model,
        env_path=env_path,
        config=config,
        cache=use_cache,
        timeout=gepa_timeout,
    )
    resolved_model = str(model or getattr(base_lm, "model", None) or "configured-default")
    trainset, valset, testset = build_three_way_splits(target=target, train_n=train_n, val_n=val_n, test_n=test_n)

    audit_added = 0
    if audit_path:
        real_examples = audit_to_dspy_examples(audit_path, target=target, only_recovered=True)
        total_real = len(real_examples)
        if max_audit_examples is not None and max_audit_examples > 0 and total_real > max_audit_examples:
            real_examples = _sample_stratified_examples(real_examples, max_audit_examples, seed=42)
            log.info(
                "Stratified-capped %d verified audit examples down to %d (max_audit_examples=%d)",
                total_real,
                len(real_examples),
                max_audit_examples,
            )
        audit_added = len(real_examples)
        if real_examples:
            real_train, real_val, real_test = stratify_three_way_examples(real_examples, seed=42)
            trainset = real_train + trainset
            valset = real_val + valset
            testset = real_test + testset
            log.info(
                "Stratified %d real verified audit examples across train=%d / val=%d / test=%d",
                audit_added,
                len(real_train),
                len(real_val),
                len(real_test),
            )
        else:
            log.warning("No verified incidents found in %s; using synthetic split only", audit_path)

    baseline_score: float | None = None
    baseline_details: dict[str, Any] = {}
    if not skip_eval:
        log.info("Evaluating uncompiled %s on %d held-out test examples...", target, len(testset))
        baseline_score = evaluate_module(
            module, testset, metric_fn, request_delay=request_delay, max_retries=eval_retries, details_out=baseline_details
        )
        log.info("Baseline held-out test score: %.2f%%", baseline_score * 100)

    optimized, resolved_reflection_model = _compile_with_optimizer(
        optimizer_name=optimizer_name, target=target, module=module, trainset=trainset, valset=valset,
        testset=testset, metric_fn=metric_fn, gepa_metric_fn=gepa_metric_fn, max_demos=max_demos,
        max_rounds=max_rounds, base_lm=base_lm, resolved_model=resolved_model, reflection_model=reflection_model,
        env_path=env_path, config=config, use_cache=use_cache, gepa_timeout=gepa_timeout,
        gepa_budget=gepa_budget, gepa_max_metric_calls=gepa_max_metric_calls, num_threads=num_threads,
    )
    optimized_score: float | None = None
    optimized_details: dict[str, Any] = {}
    if not skip_eval:
        log.info("Evaluating compiled %s on %d held-out test examples...", target, len(testset))
        optimized_score = evaluate_module(
            optimized, testset, metric_fn, request_delay=request_delay, max_retries=eval_retries, details_out=optimized_details
        )
        log.info("Optimized held-out test score: %.2f%%", optimized_score * 100)

    out = Path(output_path or default_out).expanduser()
    saved, regressed, verdict = _apply_regression_guard(
        optimized=optimized, target=target, out=out, baseline_score=baseline_score,
        optimized_score=optimized_score, skip_eval=skip_eval, force_save=force_save,
    )
    base_now = now or datetime.now(timezone.utc)
    if base_now.tzinfo is None:
        base_now = base_now.replace(tzinfo=timezone.utc)
    result = {
        "evaluated_at": base_now.astimezone(timezone.utc).isoformat(),
        "target": target, "optimizer": optimizer_name, "model": resolved_model,
        "reflection_model": resolved_reflection_model, "output_path": str(out), "saved": saved,
        "regressed": regressed, "verdict": verdict, "audit_examples_added": audit_added,
        "train_size": len(trainset), "val_size": len(valset), "test_size": len(testset),
        "baseline_score": baseline_score, "optimized_score": optimized_score,
        "per_domain": _compute_per_domain_breakdown(baseline_details, optimized_details),
        "report_md_path": None, "module": optimized,
    }
    if report_md_path:
        md_path = Path(report_md_path).expanduser()
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(format_optimization_report_md(result), encoding="utf-8", newline="\n")
        result["report_md_path"] = str(md_path)
        log.info("Wrote optimization Markdown report to %s", md_path)
    return result


def optimize(model: str | None = None, n: int = 1, output_path: str = DEFAULT_DIAGNOSER_ARTIFACT):
    """Backward-compatible helper for BootstrapFewShot optimization on NetworkDiagnoser."""
    res = run_optimization(
        model=model,
        target="diagnoser",
        optimizer_name="bootstrap",
        train_n=n,
        val_n=1,
        output_path=output_path,
        force_save=True,
    )
    return res["module"]


def optimize_simba(model: str | None = None, n: int = 3, output_path: str = DEFAULT_DIAGNOSER_ARTIFACT):
    """Backward-compatible helper for SIMBA optimization on NetworkDiagnoser."""
    res = run_optimization(
        model=model,
        target="diagnoser",
        optimizer_name="simba",
        train_n=n,
        val_n=1,
        max_demos=4,
        max_rounds=4,
        output_path=output_path,
        force_save=True,
    )
    return res["module"]
