"""Unified DSPy IncidentDiagnoser and LM configuration (single LLM call per incident)."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import dspy

from ..config.constants import (
    DEFAULT_LLM_MAX_RETRIES,
    DEFAULT_LLM_TIMEOUT,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    DEFAULT_OLLAMA_HOST,
    DEFAULT_OPENROUTER_BASE,
    DEFAULT_TEMPERATURE,
    KNOWN_WIFI_ISSUES,
)
from ..config.settings import parse_strict_non_negative_int, parse_strict_positive_float
from ..shared.env_io import parse_env_file
from ..shared.log_collector import wrap_untrusted_logs
from .policy import PolicyEngine
from .signatures import DiagnoseIncident, DiagnosisResult

if TYPE_CHECKING:
    from ..config import AppConfig

log = logging.getLogger(__name__)


class IncidentDiagnoser(dspy.Module):
    """Unified multi-domain DSPy diagnoser for wifi, systemd, disk, and future plugins."""

    def __init__(self, compiled_path: str | None = None):
        super().__init__()
        self.predict = dspy.Predict(DiagnoseIncident)
        self.compiled_loaded = False

        if compiled_path:
            self._load_compiled(compiled_path)

    def _load_compiled(self, compiled_path: str) -> None:
        path = Path(compiled_path).expanduser()
        if not path.is_file():
            log.warning("Compiled diagnoser artifact not found: %s (using uncompiled module)", path)
            return

        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception as e:
            log.warning(
                "Compiled artifact %s is unreadable/invalid JSON (%s); using uncompiled IncidentDiagnoser",
                path,
                e,
            )
            return

        if not isinstance(raw, dict):
            log.warning(
                "Compiled artifact %s has unsupported top-level format (%s); using uncompiled IncidentDiagnoser",
                path,
                type(raw).__name__,
            )
            return

        # Detect incompatible legacy two-module artifacts (e.g. diagnoser.predict / decider.predict)
        if "predict" not in raw:
            keys = sorted(raw.keys())
            log.warning(
                "Compiled artifact %s is incompatible with IncidentDiagnoser (expected 'predict' key, found %s). "
                "Re-compile with `sysadmin optimize --target incident`; using uncompiled module.",
                path,
                keys,
            )
            return

        try:
            self.load(str(path))
            self.compiled_loaded = True
            log.info("Loaded compiled IncidentDiagnoser artifact from %s", path)
        except Exception as e:
            log.warning(
                "Failed to load compiled artifact %s into IncidentDiagnoser (%s); using uncompiled module",
                path,
                e,
            )

    def forward(
        self,
        domain: str,
        target: str,
        metrics: dict,
        recent_logs: str,
        known_issues: str,
    ) -> DiagnosisResult | None:
        r = self.predict(
            domain=domain,
            target=target,
            metrics_json=json.dumps(metrics, ensure_ascii=False),
            recent_logs=wrap_untrusted_logs(recent_logs),
            known_issues=known_issues,
        )
        if r.diagnosis is None:
            log.error("DSPy IncidentDiagnoser returned None. Raw: %s", r)
        return r.diagnosis


class NetworkDiagnoser(dspy.Module):
    """WiFi convenience adapter delegating to unified IncidentDiagnoser (single LLM call)."""

    def __init__(self, compiled_path: str | None = None):
        super().__init__()
        self.diagnoser = IncidentDiagnoser(compiled_path=compiled_path)

    def forward(
        self,
        interface: str,
        state: str,
        rx_mbps: float,
        tx_mbps: float,
        signal: int,
        recent_logs: str = "No recent WiFi or NetworkManager errors in system logs.",
        known_issues: str = KNOWN_WIFI_ISSUES,
    ) -> DiagnosisResult | None:
        return self.diagnoser(
            domain="wifi",
            target=interface,
            metrics={
                "interface": interface,
                "state": state,
                "rx_mbps": rx_mbps,
                "tx_mbps": tx_mbps,
                "signal": signal,
            },
            recent_logs=recent_logs,
            known_issues=known_issues,
        )


class SysAdminAgent(dspy.Module):
    """Single-LLM WiFi compatibility wrapper combining IncidentDiagnoser + deterministic PolicyEngine."""

    def __init__(self, compiled_path: str | None = None):
        super().__init__()
        self.diagnoser = IncidentDiagnoser(compiled_path=compiled_path)
        self.policy = PolicyEngine()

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
            domain="wifi",
            target=interface,
            metrics={
                "interface": interface,
                "state": state,
                "rx_mbps": rx_mbps,
                "tx_mbps": tx_mbps,
                "signal": signal,
            },
            recent_logs=recent_logs,
            known_issues=KNOWN_WIFI_ISSUES,
        )
        if diag is None:
            raise RuntimeError("LLM returned None diagnosis")
        plan = self.policy.decide(
            domain="wifi",
            target=interface,
            diagnosis=diag,
            auto_remediate_allowed=True,
        )
        return diag, plan.to_action_decision(), plan.reason


def build_lm(
    model: str | None = None,
    temp: float | None = None,
    max_tokens: int | None = None,
    api_key: str | None = None,
    env_path: str | Path | None = None,
    config: AppConfig | None = None,
    *,
    cache: bool = False,
    timeout: float | None = None,
    num_retries: int | None = None,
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
        resolved_timeout = parse_strict_positive_float(
            config.llm_timeout if timeout is None else timeout,
            DEFAULT_LLM_TIMEOUT,
            field_name="llm_timeout",
        )
        resolved_retries = parse_strict_non_negative_int(
            config.llm_max_retries if num_retries is None else num_retries,
            DEFAULT_LLM_MAX_RETRIES,
            field_name="llm_max_retries",
        )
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

        resolved_timeout = parse_strict_positive_float(
            timeout if timeout is not None else _env_get("SYSADMIN_LLM_TIMEOUT"),
            DEFAULT_LLM_TIMEOUT,
            field_name="llm_timeout",
        )
        resolved_retries = parse_strict_non_negative_int(
            num_retries if num_retries is not None else _env_get("SYSADMIN_LLM_MAX_RETRIES"),
            DEFAULT_LLM_MAX_RETRIES,
            field_name="llm_max_retries",
        )

    if "/" not in resolved_model:
        resolved_model = f"ollama_chat/{resolved_model}"

    kwargs: dict[str, Any] = {
        "temperature": resolved_temp,
        "max_tokens": resolved_max_tokens,
        "timeout": resolved_timeout,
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

    return dspy.LM(resolved_model, cache=bool(cache), num_retries=resolved_retries, **kwargs), resolved_model


def configure_lm(
    model: str | None = None,
    temp: float | None = None,
    max_tokens: int | None = None,
    api_key: str | None = None,
    env_path: str | Path | None = None,
    config: AppConfig | None = None,
    *,
    cache: bool = False,
    timeout: float | None = None,
    num_retries: int | None = None,
):
    """Configure DSPy globally with OpenRouter, Gemini, Ollama, or any compatible provider."""
    lm, resolved_model = build_lm(
        model=model,
        temp=temp,
        max_tokens=max_tokens,
        api_key=api_key,
        env_path=env_path,
        config=config,
        cache=cache,
        timeout=timeout,
        num_retries=num_retries,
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
