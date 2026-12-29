"""Dependency-free systemd unit-name normalization and validation helpers (stdlib only)."""
from __future__ import annotations

from collections.abc import Iterable

from .validation import SAFE_SERVICE_RE

KNOWN_UNIT_SUFFIXES: tuple[str, ...] = (
    ".service",
    ".socket",
    ".timer",
    ".target",
    ".mount",
    ".automount",
    ".swap",
    ".path",
    ".slice",
    ".scope",
    ".device",
)


def normalize_unit_name(name: str) -> str:
    """Normalize a systemd unit name to include ``.service`` unless it already has a known unit suffix."""
    clean = name.strip()
    if clean and not clean.endswith(KNOWN_UNIT_SUFFIXES):
        return f"{clean}.service"
    return clean


def partition_service_units(
    services: str | Iterable[str] | None,
) -> tuple[list[str], list[tuple[str, str]]]:
    """Normalize and partition systemd service entries into ``(valid_units, invalid_pairs)``.

    Accepts a single service string or an iterable of strings. Strips and skips
    blank/whitespace string entries (matching ``generate_sudoers``, ``doctor``, and
    ``SecureExecutor``). Non-string entries are surfaced in ``invalid_pairs`` rather
    than silently coerced or dropped. Each item in ``invalid_pairs`` is
    ``(raw_stripped, normalized)``.
    """
    valid: list[str] = []
    invalid: list[tuple[str, str]] = []
    items: Iterable[object] = (services,) if isinstance(services, str) else (services or ())
    for raw in items:
        if not isinstance(raw, str):
            raw_repr = repr(raw)
            invalid.append((raw_repr, raw_repr))
            continue
        clean = raw.strip()
        if not clean:
            continue
        unit = normalize_unit_name(clean)
        if SAFE_SERVICE_RE.match(unit):
            valid.append(unit)
        else:
            invalid.append((clean, unit))
    return valid, invalid
