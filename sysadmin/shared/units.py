"""Dependency-free systemd unit-name normalization helpers (stdlib only)."""
from __future__ import annotations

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
