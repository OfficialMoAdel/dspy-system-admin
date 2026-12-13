"""DSPy optimization (BootstrapFewShot, SIMBA, GEPA), retry-safe evaluation, and regression guard."""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import dspy

from .agent import NetworkDiagnoser, SysAdminAgent, build_lm, configure_lm
from .audit_dataset import audit_to_dspy_examples
from .constants import DEFAULT_MODEL
from .dataset import build_splits

log = logging.getLogger(__name__)

DEFAULT_AGENT_ARTIFACT = "artifacts/compiled_agent.json"
DEFAULT_DIAGNOSER_ARTIFACT = "artifacts/compiled_diagnoser.json"


def diagnoser_metric(example, pred, trace=None) -> float | bool:
    """Evaluate NetworkDiagnoser output against expected DiagnosisResult."""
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
    """Rich textual feedback metric for dspy.GEPA on NetworkDiagnoser."""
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
            "Do not flag healthy or idle low-RX/low-TX links as issues when TX/RX ratio is normal and logs are clean."
        )
    if diag.issue_type != exp.issue_type:
        errors.append(
            f"issue_type was '{diag.issue_type}' but expected '{exp.issue_type}'. "
            "Check recent_logs carefully: dmesg firmware/MCU timeout => firmware_hang; "
            "NetworkManager dhcp4/auth failure => auth_or_dhcp_error; RX<=10 with TX>=150 => wifi_rx_degraded; "
            "state='down' with clean logs => interface_down."
        )
    if diag.severity != exp.severity:
        errors.append(
            f"severity was '{diag.severity}' but expected '{exp.severity}'. "
            "wifi_rx_degraded, interface_down, and firmware_hang are 'critical'; auth_or_dhcp_error is 'warning'; healthy is 'none'."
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
            feedback="Agent returned None for diagnosis or decision. Ensure valid Pydantic outputs for every predictor.",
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

    # Tailor predictor-level feedback when GEPA passes pred_name
    if pred_name and "diagnoser" in pred_name:
        fb = (
            "Diagnoser output matched expected diagnosis."
            if not diag_errors
            else "Diagnoser mismatch: " + " ".join(diag_errors)
        )
    elif pred_name and "decider" in pred_name:
        fb = (
            "ActionDecider chose the right tiered remediation action."
            if not action_errors
            else "ActionDecider mismatch: " + " ".join(action_errors)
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


def evaluate_module(
    module: dspy.Module,
    dataset: list,
    metric_fn,
    request_delay: float = 0.0,
    max_retries: int = 2,
    retry_backoff: float = 5.0,
) -> float:
    """Evaluate a module sequentially with retry + exponential backoff for transient API errors."""
    if not dataset:
        return 0.0

    attempts_allowed = max(1, int(max_retries) + 1)
    scores: list[float] = []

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

    return round(sum(scores) / len(scores), 4)


def run_optimization(
    model: str | None = None,
    target: str = "agent",
    optimizer_name: str = "bootstrap",
    train_n: int = 1,
    val_n: int = 1,
    max_demos: int = 4,
    max_rounds: int = 1,
    output_path: str | None = None,
    env_path: str | None = None,
    audit_path: str | None = None,
    skip_eval: bool = False,
    force_save: bool = False,
    request_delay: float = 0.0,
    eval_retries: int = 2,
    reflection_model: str | None = None,
    gepa_budget: str = "light",
    gepa_max_metric_calls: int | None = None,
    num_threads: int = 1,
) -> dict:
    """Configure LM, evaluate baseline, optimize (bootstrap/simba/gepa), guard regressions, and save."""
    base_lm = configure_lm(model=model, env_path=env_path)

    trainset, valset = build_splits(target=target, train_n=train_n, val_n=val_n)

    audit_added = 0
    if audit_path:
        real_examples = audit_to_dspy_examples(audit_path, target=target, only_recovered=True)
        audit_added = len(real_examples)
        if real_examples:
            trainset = real_examples + trainset
            log.info("Prepended %d real verified audit examples to trainset", audit_added)
        else:
            log.warning("No verified incidents found in %s; using synthetic split only", audit_path)

    if target == "agent":
        module: dspy.Module = SysAdminAgent()
        metric_fn = agent_metric
        gepa_metric_fn = gepa_agent_feedback_metric
        default_out = DEFAULT_AGENT_ARTIFACT
    elif target == "diagnoser":
        module = NetworkDiagnoser()
        metric_fn = diagnoser_metric
        gepa_metric_fn = gepa_diagnoser_feedback_metric
        default_out = DEFAULT_DIAGNOSER_ARTIFACT
    else:
        raise ValueError(f"Unsupported target: {target}. Choose 'agent' or 'diagnoser'.")

    baseline_score = None
    if not skip_eval:
        log.info("Evaluating uncompiled %s on %d validation examples...", target, len(valset))
        baseline_score = evaluate_module(
            module, valset, metric_fn, request_delay=request_delay, max_retries=eval_retries
        )
        log.info("Baseline validation score: %.2f%%", baseline_score * 100)

    if optimizer_name == "bootstrap":
        optimizer = dspy.BootstrapFewShot(
            metric=metric_fn,
            max_bootstrapped_demos=max_demos,
            max_labeled_demos=max_demos,
            max_rounds=max_rounds,
        )
        log.info("Compiling %s using bootstrap on %d training examples...", target, len(trainset))
        optimized = optimizer.compile(module, trainset=trainset)
    elif optimizer_name == "simba":
        optimizer = dspy.SIMBA(
            metric=metric_fn,
            max_demos=max_demos,
            max_steps=max(2, max_rounds),
        )
        log.info("Compiling %s using simba on %d training examples...", target, len(trainset))
        optimized = optimizer.compile(module, trainset=trainset)
    elif optimizer_name == "gepa":
        if reflection_model:
            refl_lm, refl_name = build_lm(
                model=reflection_model, temp=1.0, env_path=env_path
            )
            log.info("Using dedicated GEPA reflection LM: %s", refl_name)
        else:
            refl_lm = base_lm
            log.info("Using primary LM as GEPA reflection LM")

        gepa_kwargs: dict = {
            "metric": gepa_metric_fn,
            "reflection_lm": refl_lm,
            "num_threads": max(1, int(num_threads)),
        }
        # DSPy enforces setting ONLY one of max_metric_calls or auto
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
            "Compiling %s using GEPA on %d train / %d val examples...",
            target,
            len(trainset),
            len(valset),
        )
        optimized = optimizer.compile(module, trainset=trainset, valset=valset)
    else:
        raise ValueError(
            f"Unsupported optimizer: {optimizer_name}. Choose 'bootstrap', 'simba', or 'gepa'."
        )

    optimized_score = None
    if not skip_eval:
        log.info("Evaluating compiled %s on %d validation examples...", target, len(valset))
        optimized_score = evaluate_module(
            optimized, valset, metric_fn, request_delay=request_delay, max_retries=eval_retries
        )
        log.info("Optimized validation score: %.2f%%", optimized_score * 100)

    out = Path(output_path or default_out).expanduser()
    regressed = (
        baseline_score is not None
        and optimized_score is not None
        and optimized_score < baseline_score
    )

    saved = False
    if regressed and not force_save:
        log.warning(
            "Skipping save: optimized score (%.2f%%) is below baseline (%.2f%%). "
            "Pass --force-save to save anyway.",
            optimized_score * 100,
            baseline_score * 100,
        )
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        optimized.save(str(out))
        saved = True
        log.info("Saved compiled %s to %s", target, out)

    return {
        "target": target,
        "optimizer": optimizer_name,
        "output_path": str(out),
        "saved": saved,
        "audit_examples_added": audit_added,
        "train_size": len(trainset),
        "val_size": len(valset),
        "baseline_score": baseline_score,
        "optimized_score": optimized_score,
        "module": optimized,
    }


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


def main():
    ap = argparse.ArgumentParser(description="Optimize DSPy sysadmin modules and save artifacts")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--env-file", default=None)
    ap.add_argument("--target", choices=["agent", "diagnoser"], default="agent")
    ap.add_argument("--optimizer", choices=["bootstrap", "simba", "gepa"], default="bootstrap")
    ap.add_argument("--train-n", type=int, default=1)
    ap.add_argument("--val-n", type=int, default=1)
    ap.add_argument("--max-demos", type=int, default=4)
    ap.add_argument("--max-rounds", type=int, default=1)
    ap.add_argument("--reflection-model", default=None, help="Optional stronger LM for GEPA reflection")
    ap.add_argument("--gepa-budget", choices=["light", "medium", "heavy"], default="light")
    ap.add_argument("--gepa-max-calls", type=int, default=None, help="Explicit GEPA max_metric_calls cap (overrides --gepa-budget)")
    ap.add_argument("--num-threads", type=int, default=1)
    ap.add_argument("--audit-dataset", default=None)
    ap.add_argument("--output", default=None)
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--force-save", action="store_true")
    ap.add_argument("--request-delay", type=float, default=1.0)
    ap.add_argument("--eval-retries", type=int, default=2)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s: %(message)s")

    res = run_optimization(
        model=args.model,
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


if __name__ == "__main__":
    main()
