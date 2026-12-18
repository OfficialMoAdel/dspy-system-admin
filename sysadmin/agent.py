"""DSPy Modules and LM configuration for system admin agent."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING

import dspy

from .constants import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    DEFAULT_OLLAMA_HOST,
    DEFAULT_OPENROUTER_BASE,
    DEFAULT_TEMPERATURE,
    KNOWN_WIFI_ISSUES,
    get_automated_actions,
    parse_env_file,
)
from .signatures import (
    ActionDecision,
    DecideAction,
    DiagnoseIncident,
    DiagnoseNetwork,
    DiagnosisResult,
)

if TYPE_CHECKING:
    from .config import AppConfig

log = logging.getLogger(__name__)


class NetworkDiagnoser(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(DiagnoseNetwork)

    def forward(
        self,
        interface: str,
        state: str,
        rx_mbps: float,
        tx_mbps: float,
        signal: int,
        recent_logs: str = "No recent WiFi or NetworkManager errors in system logs.",
        known_issues: str = KNOWN_WIFI_ISSUES,
    ):
        r = self.predict(
            interface=interface,
            state=state,
            rx_mbps=rx_mbps,
            tx_mbps=tx_mbps,
            signal=signal,
            recent_logs=recent_logs,
            known_issues=known_issues,
        )
        if r.diagnosis is None:
            log.error("DSPy diagnoser returned None. Raw: %s", r)
        return r.diagnosis


class IncidentDiagnoser(dspy.Module):
    """Domain-agnostic DSPy diagnoser for systemd, disk, and other plugins."""

    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(DiagnoseIncident)

    def forward(
        self,
        domain: str,
        target: str,
        metrics: dict,
        recent_logs: str,
        known_issues: str,
    ):
        r = self.predict(
            domain=domain,
            target=target,
            metrics_json=json.dumps(metrics, ensure_ascii=False),
            recent_logs=recent_logs,
            known_issues=known_issues,
        )
        if r.diagnosis is None:
            log.error("DSPy incident diagnoser returned None. Raw: %s", r)
        return r.diagnosis


class ActionDecider(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(DecideAction)

    @staticmethod
    def _format_allowed_actions(
        domain: str | None = "wifi",
        auto_remediate_allowed: bool = True,
    ) -> str:
        specs: list[dict] = []
        if auto_remediate_allowed:
            action_map = get_automated_actions(domain)
            for name, spec in action_map.items():
                specs.append(
                    {
                        "action": name,
                        "tier": spec.get("tier", 1),
                        "desc": spec.get("desc", ""),
                    }
                )
        specs.extend(
            [
                {
                    "action": "escalate",
                    "tier": 4,
                    "desc": "Level 4: Halt automated remediation and alert human admin",
                },
                {
                    "action": "none",
                    "tier": 0,
                    "desc": "No remediation action needed",
                },
            ]
        )
        return json.dumps(specs, ensure_ascii=False)

    def forward(
        self,
        diagnosis: DiagnosisResult,
        previous_attempts: str = "None (first attempt in current window).",
        domain: str | None = "wifi",
        auto_remediate_allowed: bool = True,
    ):
        actions = self._format_allowed_actions(
            domain=domain,
            auto_remediate_allowed=auto_remediate_allowed,
        )
        r = self.predict(
            diagnosis_json=diagnosis.model_dump_json(),
            previous_attempts=previous_attempts,
            allowed_actions=actions,
        )
        if r.decision is None:
            log.error("DSPy decider returned None. Raw: %s", r)
        return r.decision, (r.reasoning or "")


class SysAdminAgent(dspy.Module):
    def __init__(self, compiled_path: str | None = None):
        super().__init__()
        self.diagnoser = NetworkDiagnoser()
        self.decider = ActionDecider()

        if compiled_path:
            path = Path(compiled_path).expanduser()
            if path.is_file():
                self.load(str(path))
                log.info("Loaded compiled DSPy agent from %s", path)
            else:
                log.warning("Compiled agent file not found: %s (using uncompiled module)", path)

    def forward(
        self,
        interface: str,
        state: str,
        rx_mbps: float,
        tx_mbps: float,
        signal: int,
        recent_logs: str = "No recent WiFi or NetworkManager errors in system logs.",
        previous_attempts: str = "None (first attempt in current window).",
    ):
        diag = self.diagnoser(
            interface=interface,
            state=state,
            rx_mbps=rx_mbps,
            tx_mbps=tx_mbps,
            signal=signal,
            recent_logs=recent_logs,
        )
        if diag is None:
            raise RuntimeError("LLM returned None diagnosis")
        if not diag.issue_detected:
            none_decision = ActionDecision(action="none", confidence=1.0)
            return diag, none_decision, "No issue"
        dec, reason = self.decider(diag, previous_attempts=previous_attempts)
        if dec is None:
            raise RuntimeError("LLM returned None decision")
        return diag, dec, reason


class DomainSysAdminAgent(dspy.Module):
    """Multi-domain DSPy agent for systemd, disk, and other plugins."""

    def __init__(self):
        super().__init__()
        self.diagnoser = IncidentDiagnoser()
        self.decider = ActionDecider()

    def forward(
        self,
        domain: str,
        target: str,
        metrics: dict,
        recent_logs: str,
        known_issues: str,
        previous_attempts: str = "None (first attempt in current window).",
        auto_remediate_allowed: bool = True,
    ):
        diag = self.diagnoser(
            domain=domain,
            target=target,
            metrics=metrics,
            recent_logs=recent_logs,
            known_issues=known_issues,
        )
        if diag is None:
            raise RuntimeError("LLM returned None diagnosis")
        if not diag.issue_detected:
            none_decision = ActionDecision(action="none", confidence=1.0)
            return diag, none_decision, "No issue"
        dec, reason = self.decider(
            diag,
            previous_attempts=previous_attempts,
            domain=domain,
            auto_remediate_allowed=auto_remediate_allowed,
        )
        if dec is None:
            raise RuntimeError("LLM returned None decision")
        return diag, dec, reason


def build_lm(
    model: str | None = None,
    temp: float | None = None,
    max_tokens: int | None = None,
    api_key: str | None = None,
    env_path: str | Path | None = None,
    config: AppConfig | None = None,
):
    """Build a dspy.LM instance without mutating global dspy.settings or os.environ.

    Precedence: explicit function arg > AppConfig (if provided) > OS env > explicit env_path > static defaults.
    """
    file_env: dict[str, str] = {}
    if env_path is not None:
        _, file_env = parse_env_file(env_path)

    def _env_get(key: str, default: str = "") -> str:
        val = os.getenv(key)
        if val is not None and val.strip() != "":
            return val.strip()
        fval = file_env.get(key)
        if fval is not None and fval.strip() != "":
            return fval.strip()
        return default

    if config is not None:
        resolved_model = (model or config.llm_model or DEFAULT_MODEL).strip()
        resolved_temp = config.llm_temperature if temp is None else temp
        resolved_max_tokens = config.llm_max_tokens if max_tokens is None else max_tokens
    else:
        resolved_model = (model or _env_get("LLM_MODEL") or DEFAULT_MODEL).strip()
        if temp is not None:
            resolved_temp = temp
        else:
            raw_temp = _env_get("LLM_TEMPERATURE")
            try:
                resolved_temp = float(raw_temp) if raw_temp else DEFAULT_TEMPERATURE
            except ValueError:
                resolved_temp = DEFAULT_TEMPERATURE

        if max_tokens is not None:
            resolved_max_tokens = max_tokens
        else:
            raw_mt = _env_get("LLM_MAX_TOKENS")
            try:
                resolved_max_tokens = int(raw_mt) if raw_mt else DEFAULT_MAX_TOKENS
            except ValueError:
                resolved_max_tokens = DEFAULT_MAX_TOKENS

    if "/" not in resolved_model:
        resolved_model = f"ollama_chat/{resolved_model}"

    kwargs: dict = {
        "temperature": resolved_temp,
        "max_tokens": resolved_max_tokens,
    }

    if resolved_model.startswith("openrouter/"):
        token = (
            api_key
            or (config.openrouter_api_key if config is not None else "")
            or (config.llm_api_key if config is not None else "")
            or _env_get("OPENROUTER_API_KEY")
            or _env_get("LLM_API_KEY")
            or ""
        ).strip()
        if not token or "REPLACE_WITH_YOUR" in token:
            raise ValueError(
                "OPENROUTER_API_KEY is missing or still set to placeholder. "
                "Set OPENROUTER_API_KEY in your .env file."
            )
        kwargs["api_key"] = token
        kwargs["api_base"] = (
            (config.openrouter_api_base if config is not None else "")
            or _env_get("OPENROUTER_API_BASE", DEFAULT_OPENROUTER_BASE)
        )
    elif resolved_model.startswith("gemini/"):
        token = (
            api_key
            or (config.gemini_api_key if config is not None else "")
            or (config.llm_api_key if config is not None else "")
            or _env_get("GEMINI_API_KEY")
            or _env_get("LLM_API_KEY")
            or ""
        ).strip()
        if not token:
            raise ValueError("GEMINI_API_KEY is missing. Set GEMINI_API_KEY in your .env file.")
        kwargs["api_key"] = token
    elif resolved_model.startswith(("ollama/", "ollama_chat/")):
        kwargs["api_base"] = (
            (config.ollama_host if config is not None else "")
            or _env_get("OLLAMA_HOST", DEFAULT_OLLAMA_HOST)
        )
    else:
        token = (
            api_key
            or (config.llm_api_key if config is not None else "")
            or _env_get("LLM_API_KEY")
            or ""
        ).strip()
        if token:
            kwargs["api_key"] = token

    return dspy.LM(resolved_model, **kwargs), resolved_model


def configure_lm(
    model: str | None = None,
    temp: float | None = None,
    max_tokens: int | None = None,
    api_key: str | None = None,
    env_path: str | Path | None = None,
    config: AppConfig | None = None,
):
    """Configure DSPy globally with OpenRouter, Gemini, Ollama, or any compatible provider."""
    lm, resolved_model = build_lm(
        model=model,
        temp=temp,
        max_tokens=max_tokens,
        api_key=api_key,
        env_path=env_path,
        config=config,
    )
    dspy.configure(lm=lm)
    log.info("Configured DSPy LM: %s", resolved_model)
    return lm


def configure_ollama(
    model: str = "qwen3:1.7b",
    temp: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
):
    """Backward-compatible wrapper for configuring local Ollama."""
    full_model = model if "/" in model else f"ollama_chat/{model}"
    return configure_lm(model=full_model, temp=temp, max_tokens=max_tokens)
