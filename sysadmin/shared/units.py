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
    services: Iterable[str] | None,
) -> tuple[list[str], list[tuple[str, str]]]:
    """Normalize and partition systemd service entries into ``(valid_units, invalid_pairs)``.

    Strips and skips blank/whitespace entries (matching ``generate_sudoers``,
    ``doctor``, and ``SecureExecutor``). Each item in ``invalid_pairs`` is
    ``(raw_stripped, normalized)``.
    """
    valid: list[str] = []
    invalid: list[tuple[str, str]] = []
    for raw in services or ():
        clean = raw.strip() if isinstance(raw, str) else str(raw or "").strip()
        if not clean:
            continue
        unit = normalize_unit_name(clean)
        if SAFE_SERVICE_RE.match(unit):
            valid.append(unit)
        else:
            invalid.append((clean, unit))
    return valid, invalid
