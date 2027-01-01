"""Modular domain plugins for DSPy System Admin Agent."""
from ..shared.units import normalize_unit_name
from .base import DomainPlugin, HealthCandidate, HealthCheckResult, IncidentEvent, PluginVerification
from .disk_plugin import DiskPlugin
from .systemd_plugin import SystemdPlugin
from .wifi_plugin import WiFiPlugin

__all__ = [
    "DiskPlugin",
    "DomainPlugin",
    "HealthCandidate",
    "HealthCheckResult",
    "IncidentEvent",
    "PluginVerification",
    "SystemdPlugin",
    "WiFiPlugin",
    "normalize_unit_name",
]
