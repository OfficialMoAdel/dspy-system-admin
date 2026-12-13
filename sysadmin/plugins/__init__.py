"""Modular domain plugins for DSPy System Admin Agent."""
from .base import DomainPlugin, IncidentEvent, PluginVerification
from .disk_plugin import DiskPlugin
from .systemd_plugin import SystemdPlugin, normalize_unit_name
from .wifi_plugin import WiFiPlugin

__all__ = [
    "DiskPlugin",
    "DomainPlugin",
    "IncidentEvent",
    "PluginVerification",
    "SystemdPlugin",
    "WiFiPlugin",
    "normalize_unit_name",
]
