"""Dependency-free security allowlist regexes for system targets (stdlib only)."""
from __future__ import annotations

import re

SAFE_USER_RE = re.compile(r"^[a-z_][a-z0-9_-]{0,31}\Z")
SAFE_IFACE_RE = re.compile(r"^(?!.*\.\.)[A-Za-z0-9][A-Za-z0-9_.:-]{0,14}\Z")
SAFE_DRIVER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")
SAFE_SERVICE_RE = re.compile(r"^(?!.*\.\.)[A-Za-z0-9][A-Za-z0-9@_.:-]{0,246}\.service\Z")
