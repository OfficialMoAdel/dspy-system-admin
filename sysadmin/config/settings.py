"""Post-CLI application configuration with explicit precedence: CLI > OS env > --env-file > defaults."""
from __future__ import annotations

import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

from ..shared.env_io import parse_env_file as parse_env_file
from .constants import (
    DEFAULT_ALLOWED_SERVICES,
    DEFAULT_CHATOPS_SNOOZE_SEC,
    DEFAULT_CHATOPS_TICKET_TTL,
    DEFAULT_CONFIG_DRIFT_WINDOW,
    DEFAULT_COOLDOWN,
    DEFAULT_CORRELATION_WINDOW,
    DEFAULT_DISK_INODE_THRESHOLD,
    DEFAULT_DISK_MOUNTS,
    DEFAULT_DISK_SPACE_THRESHOLD,
    DEFAULT_DOMAINS,
    DEFAULT_ESCALATION_COOLDOWN,
    DEFAULT_ESCALATION_WINDOW,
    DEFAULT_GATEWAY,
    DEFAULT_IGNORED_SERVICES,
    DEFAULT_INTERFACE,
    DEFAULT_LLM_ALERT_COOLDOWN,
    DEFAULT_LLM_FAILURE_THRESHOLD,
    DEFAULT_LLM_MAX_RETRIES,
    DEFAULT_LLM_TIMEOUT,
    DEFAULT_MAX_ESCALATION_ATTEMPTS,
    DEFAULT_MAX_FAILURES,
    DEFAULT_MAX_TOKENS,
    DEFAULT_OLLAMA_HOST,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OPENROUTER_BASE,
    DEFAULT_POLL_INTERVAL,
    DEFAULT_POST_RESET_SLEEP,
    DEFAULT_TEMPERATURE,
    DEFAULT_WIFI_DRIVER,
)


def _parse_float(raw: str | float | None, default: float) -> float:
    if raw is None or (isinstance(raw, str) and raw.strip() == ""):
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


def _parse_int(raw: str | int | None, default: int) -> int:
    if raw is None or (isinstance(raw, str) and raw.strip() == ""):
        return default
    try:
        return int(raw)
    except (TypeError, ValueError):
        return default


def parse_strict_positive_float(raw: Any, default: float, *, field_name: str) -> float:
    if raw is None or (isinstance(raw, str) and raw.strip() == ""):
        return default
    if isinstance(raw, bool):
        # Pydantic v2 @field_validator wraps ValueError (not TypeError) into ValidationError
        raise ValueError(f"{field_name} must be a positive finite number, got {raw!r}")  # noqa: TRY004
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a positive finite number, got {raw!r}") from exc
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{field_name} must be a positive finite number, got {raw!r}")
    return val


def parse_strict_non_negative_int(raw: Any, default: int, *, field_name: str) -> int:
    if raw is None or (isinstance(raw, str) and raw.strip() == ""):
        return default
    if isinstance(raw, (bool, float)):
        # Pydantic v2 @field_validator wraps ValueError (not TypeError) into ValidationError
        raise ValueError(f"{field_name} must be a non-negative integer, got {raw!r}")  # noqa: TRY004
    try:
        text = raw.strip() if isinstance(raw, str) else raw
        val = int(text)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a non-negative integer, got {raw!r}") from exc
    if val < 0:
        raise ValueError(f"{field_name} must be a non-negative integer, got {raw!r}")
    return val


def _parse_csv_list(raw: str | list[str] | tuple[str, ...] | None, default: list[str]) -> list[str]:
    if raw is None:
        return list(default)
    if isinstance(raw, (list, tuple)):
        return [str(item).strip() for item in raw if str(item).strip()]
    if raw.strip() == "":
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def _parse_bool(raw: str | bool | None, default: bool = False) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    s = str(raw).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    return default


class AppConfig(BaseModel):
    """Runtime configuration resolved after CLI parsing with zero import-time side effects."""

    # LLM configuration
    llm_model: str = DEFAULT_OLLAMA_MODEL
    llm_temperature: float = DEFAULT_TEMPERATURE
    llm_max_tokens: int = DEFAULT_MAX_TOKENS
    llm_timeout: float = DEFAULT_LLM_TIMEOUT
    llm_max_retries: int = DEFAULT_LLM_MAX_RETRIES
    llm_api_key: str = ""
    openrouter_api_key: str = ""
    openrouter_api_base: str = DEFAULT_OPENROUTER_BASE
    gemini_api_key: str = ""
    ollama_host: str = DEFAULT_OLLAMA_HOST
    compiled_agent_path: str = ""

    # Domains & targets (v2.0.0 server-first default: systemd + disk; wifi is opt-in)
    domains: list[str] = Field(default_factory=lambda: list(DEFAULT_DOMAINS))
    wifi_interface: str = DEFAULT_INTERFACE
    allowed_interfaces: list[str] = Field(default_factory=lambda: [DEFAULT_INTERFACE])
    wifi_driver: str = DEFAULT_WIFI_DRIVER
    gateway: str = DEFAULT_GATEWAY
    allowed_services: list[str] = Field(default_factory=lambda: list(DEFAULT_ALLOWED_SERVICES))
    ignored_services: list[str] = Field(default_factory=lambda: list(DEFAULT_IGNORED_SERVICES))
    disk_mounts: list[str] = Field(default_factory=lambda: list(DEFAULT_DISK_MOUNTS))
    disk_space_threshold: float = DEFAULT_DISK_SPACE_THRESHOLD
    disk_inode_threshold: float = DEFAULT_DISK_INODE_THRESHOLD
    pkg_manager: str | None = None
    config_drift_window: float = DEFAULT_CONFIG_DRIFT_WINDOW
    config_drift_paths: list[str] = Field(default_factory=list)
    correlation_window: float = DEFAULT_CORRELATION_WINDOW
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    telegram_allowed_users: list[str] = Field(default_factory=list)
    telegram_poll: bool = True
    slack_webhook_url: str = ""
    slack_bot_token: str = ""
    slack_channel: str = ""
    slack_signing_secret: str = ""
    slack_interactive: bool = False
    chatops_snooze_seconds: float = DEFAULT_CHATOPS_SNOOZE_SEC
    chatops_ticket_ttl: float = DEFAULT_CHATOPS_TICKET_TTL

    # Runtime, verification & escalation
    poll_interval: float = DEFAULT_POLL_INTERVAL
    cooldown: float = DEFAULT_COOLDOWN
    max_failures: int = DEFAULT_MAX_FAILURES
    post_reset_sleep: float = DEFAULT_POST_RESET_SLEEP
    escalation_window: float = DEFAULT_ESCALATION_WINDOW
    max_escalation_attempts: int = DEFAULT_MAX_ESCALATION_ATTEMPTS
    escalation_cooldown: float = DEFAULT_ESCALATION_COOLDOWN
    escalation_webhook_url: str = ""
    audit_path: str | None = None
    state_path: str | None = None
    forensics_dir: str | None = None
    metrics_path: str | None = None
    llm_failure_threshold: int = DEFAULT_LLM_FAILURE_THRESHOLD
    llm_alert_cooldown: float = DEFAULT_LLM_ALERT_COOLDOWN
    deterministic_fallback: bool = False
    env_file_path: str | None = None

    @field_validator("llm_timeout", mode="before")
    @classmethod
    def _validate_llm_timeout(cls, value: Any) -> float:
        return parse_strict_positive_float(value, DEFAULT_LLM_TIMEOUT, field_name="llm_timeout")

    @field_validator("llm_max_retries", mode="before")
    @classmethod
    def _validate_llm_max_retries(cls, value: Any) -> int:
        return parse_strict_non_negative_int(value, DEFAULT_LLM_MAX_RETRIES, field_name="llm_max_retries")

    @classmethod
    def load(
        cls,
        env_path: str | Path | None = None,
        cli_overrides: Mapping[str, Any] | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> AppConfig:
        """Load AppConfig with precedence: CLI overrides > explicit OS env > --env-file > defaults.

        When `env_path` is provided explicitly, only that file is parsed (never CWD `.env`).
        """
        resolved_env_path, file_env = parse_env_file(env_path)
        os_env: Mapping[str, str] = os.environ if environ is None else environ
        cli = dict(cli_overrides or {})

        def get_env(key: str, default: str | None = None) -> str | None:
            if key in os_env and os_env[key] != "":
                return os_env[key]
            if key in file_env and file_env[key] != "":
                return file_env[key]
            return default

        def get_env_raw(key: str) -> str | None:
            if key in os_env:
                return os_env[key]
            if key in file_env:
                return file_env[key]
            return None

        def pick_str(cli_key: str, env_key: str, default: str) -> str:
            val = cli.get(cli_key)
            if val is not None:
                return str(val).strip()
            env_val = get_env(env_key)
            if env_val is not None:
                return env_val.strip()
            return default

        def pick_opt_str(cli_key: str, env_key: str) -> str | None:
            val = cli.get(cli_key)
            if val is not None:
                s = str(val).strip()
                return s or None
            env_val = get_env(env_key)
            if env_val is not None:
                s = env_val.strip()
                return s or None
            return None

        def pick_float(cli_key: str, env_key: str, default: float) -> float:
            val = cli.get(cli_key)
            if val is not None:
                return _parse_float(val, default)
            return _parse_float(get_env(env_key), default)

        def pick_int(cli_key: str, env_key: str, default: int) -> int:
            val = cli.get(cli_key)
            if val is not None:
                return _parse_int(val, default)
            return _parse_int(get_env(env_key), default)

        def pick_list(cli_key: str, env_key: str, default: list[str]) -> list[str]:
            val = cli.get(cli_key)
            if val is not None:
                return _parse_csv_list(val, default)
            raw_env = get_env_raw(env_key)
            if raw_env is not None:
                return _parse_csv_list(raw_env, default)
            return list(default)

        domains_raw = cli.get("domains")
        if domains_raw is not None:
            domains = _parse_csv_list(domains_raw, [])
        else:
            env_domains = get_env_raw("SYSADMIN_DOMAINS")
            domains = (
                _parse_csv_list(env_domains, list(DEFAULT_DOMAINS))
                if env_domains is not None
                else list(DEFAULT_DOMAINS)
            )

        wifi_interface = pick_str("interface", "SYSADMIN_WIFI_INTERFACE", DEFAULT_INTERFACE)
        allowed_interfaces_cli = cli.get("allowed_interfaces")
        allowed_interfaces_env = get_env_raw("SYSADMIN_ALLOWED_INTERFACES") or get_env_raw(
            "SYSADMIN_WIFI_INTERFACES"
        )
        if allowed_interfaces_cli is not None:
            allowed_interfaces = _parse_csv_list(allowed_interfaces_cli, [DEFAULT_INTERFACE])
        elif allowed_interfaces_env is not None:
            allowed_interfaces = _parse_csv_list(allowed_interfaces_env, [DEFAULT_INTERFACE])
        else:
            allowed_interfaces = [DEFAULT_INTERFACE]

        return cls(
            llm_model=pick_str("model", "LLM_MODEL", DEFAULT_OLLAMA_MODEL),
            llm_temperature=pick_float("temperature", "LLM_TEMPERATURE", DEFAULT_TEMPERATURE),
            llm_max_tokens=pick_int("max_tokens", "LLM_MAX_TOKENS", DEFAULT_MAX_TOKENS),
            llm_timeout=parse_strict_positive_float(
                cli.get("llm_timeout") if cli.get("llm_timeout") is not None else get_env("SYSADMIN_LLM_TIMEOUT"),
                DEFAULT_LLM_TIMEOUT,
                field_name="--llm-timeout" if cli.get("llm_timeout") is not None else "SYSADMIN_LLM_TIMEOUT",
            ),
            llm_max_retries=parse_strict_non_negative_int(
                cli.get("llm_max_retries")
                if cli.get("llm_max_retries") is not None
                else get_env("SYSADMIN_LLM_MAX_RETRIES"),
                DEFAULT_LLM_MAX_RETRIES,
                field_name=(
                    "--llm-max-retries" if cli.get("llm_max_retries") is not None else "SYSADMIN_LLM_MAX_RETRIES"
                ),
            ),
            llm_api_key=pick_str("api_key", "LLM_API_KEY", ""),
            openrouter_api_key=pick_str("openrouter_api_key", "OPENROUTER_API_KEY", ""),
            openrouter_api_base=pick_str(
                "openrouter_api_base", "OPENROUTER_API_BASE", DEFAULT_OPENROUTER_BASE
            ),
            gemini_api_key=pick_str("gemini_api_key", "GEMINI_API_KEY", ""),
            ollama_host=pick_str("ollama_host", "OLLAMA_HOST", DEFAULT_OLLAMA_HOST),
            compiled_agent_path=pick_str("compiled_model", "SYSADMIN_COMPILED_AGENT", ""),
            domains=domains,
            wifi_interface=wifi_interface,
            allowed_interfaces=allowed_interfaces,
            wifi_driver=pick_str("wifi_driver", "SYSADMIN_WIFI_DRIVER", DEFAULT_WIFI_DRIVER),
            gateway=pick_str("gateway", "DEFAULT_GATEWAY", DEFAULT_GATEWAY),
            allowed_services=pick_list(
                "allowed_services", "SYSADMIN_ALLOWED_SERVICES", list(DEFAULT_ALLOWED_SERVICES)
            ),
            ignored_services=pick_list(
                "ignored_services", "SYSADMIN_IGNORED_SERVICES", list(DEFAULT_IGNORED_SERVICES)
            ),
            disk_mounts=pick_list("disk_mounts", "SYSADMIN_DISK_MOUNTS", list(DEFAULT_DISK_MOUNTS)),
            disk_space_threshold=pick_float(
                "disk_threshold", "SYSADMIN_DISK_SPACE_THRESHOLD", DEFAULT_DISK_SPACE_THRESHOLD
            ),
            disk_inode_threshold=pick_float(
                "inode_threshold", "SYSADMIN_DISK_INODE_THRESHOLD", DEFAULT_DISK_INODE_THRESHOLD
            ),
            pkg_manager=pick_opt_str("pkg_manager", "SYSADMIN_PKG_MANAGER"),
            config_drift_window=pick_float(
                "config_drift_window",
                "SYSADMIN_CONFIG_DRIFT_WINDOW",
                DEFAULT_CONFIG_DRIFT_WINDOW,
            ),
            config_drift_paths=pick_list("config_drift_paths", "SYSADMIN_CONFIG_DRIFT_PATHS", []),
            correlation_window=pick_float(
                "correlation_window",
                "SYSADMIN_CORRELATION_WINDOW",
                DEFAULT_CORRELATION_WINDOW,
            ),
            telegram_bot_token=pick_str("telegram_bot_token", "SYSADMIN_TELEGRAM_BOT_TOKEN", ""),
            telegram_chat_id=pick_str("telegram_chat_id", "SYSADMIN_TELEGRAM_CHAT_ID", ""),
            telegram_allowed_users=pick_list("telegram_allowed_users", "SYSADMIN_TELEGRAM_ALLOWED_USERS", []),
            telegram_poll=_parse_bool(
                cli.get("telegram_poll")
                if cli.get("telegram_poll") is not None
                else get_env_raw("SYSADMIN_TELEGRAM_POLL"),
                True,
            ),
            slack_webhook_url=pick_str("slack_webhook_url", "SYSADMIN_SLACK_WEBHOOK_URL", ""),
            slack_bot_token=pick_str("slack_bot_token", "SYSADMIN_SLACK_BOT_TOKEN", ""),
            slack_channel=pick_str("slack_channel", "SYSADMIN_SLACK_CHANNEL", ""),
            slack_signing_secret=pick_str("slack_signing_secret", "SYSADMIN_SLACK_SIGNING_SECRET", ""),
            slack_interactive=_parse_bool(
                cli.get("slack_interactive")
                if cli.get("slack_interactive") is not None
                else get_env_raw("SYSADMIN_SLACK_INTERACTIVE"),
                False,
            ),
            chatops_snooze_seconds=pick_float(
                "chatops_snooze_seconds",
                "SYSADMIN_CHATOPS_SNOOZE_SECONDS",
                DEFAULT_CHATOPS_SNOOZE_SEC,
            ),
            chatops_ticket_ttl=pick_float(
                "chatops_ticket_ttl",
                "SYSADMIN_CHATOPS_TICKET_TTL",
                DEFAULT_CHATOPS_TICKET_TTL,
            ),
            poll_interval=pick_float("interval", "SYSADMIN_POLL_INTERVAL", DEFAULT_POLL_INTERVAL),
            cooldown=pick_float("cooldown", "SYSADMIN_COOLDOWN", DEFAULT_COOLDOWN),
            max_failures=pick_int("max_failures", "SYSADMIN_MAX_FAILURES", DEFAULT_MAX_FAILURES),
            post_reset_sleep=pick_float(
                "post_reset_sleep", "SYSADMIN_POST_RESET_SLEEP", DEFAULT_POST_RESET_SLEEP
            ),
            escalation_window=pick_float(
                "escalation_window", "SYSADMIN_ESCALATION_WINDOW", DEFAULT_ESCALATION_WINDOW
            ),
            max_escalation_attempts=pick_int(
                "max_escalation_attempts",
                "SYSADMIN_MAX_ESCALATION_ATTEMPTS",
                DEFAULT_MAX_ESCALATION_ATTEMPTS,
            ),
            escalation_cooldown=pick_float(
                "escalation_cooldown", "SYSADMIN_ESCALATION_COOLDOWN", DEFAULT_ESCALATION_COOLDOWN
            ),
            escalation_webhook_url=pick_str("webhook_url", "ESCALATION_WEBHOOK_URL", ""),
            audit_path=pick_opt_str("audit_path", "SYSADMIN_AUDIT_PATH"),
            state_path=pick_opt_str("state_path", "SYSADMIN_STATE_PATH"),
            forensics_dir=pick_opt_str("forensics_dir", "SYSADMIN_FORENSICS_DIR"),
            metrics_path=pick_opt_str("metrics_path", "SYSADMIN_METRICS_PATH"),
            llm_failure_threshold=pick_int(
                "llm_failure_threshold",
                "SYSADMIN_LLM_FAILURE_THRESHOLD",
                DEFAULT_LLM_FAILURE_THRESHOLD,
            ),
            llm_alert_cooldown=pick_float(
                "llm_alert_cooldown",
                "SYSADMIN_LLM_ALERT_COOLDOWN",
                DEFAULT_LLM_ALERT_COOLDOWN,
            ),
            deterministic_fallback=_parse_bool(
                cli.get("deterministic_fallback")
                if cli.get("deterministic_fallback") is not None
                else get_env_raw("SYSADMIN_DETERMINISTIC_FALLBACK"),
                False,
            ),
            env_file_path=str(resolved_env_path) if resolved_env_path is not None else None,
        )
