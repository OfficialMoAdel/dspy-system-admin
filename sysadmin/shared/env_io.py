"""Dependency-free .env file parsing and opt-in environment loading (stdlib only)."""
from __future__ import annotations

import os
from pathlib import Path

# Repository root when running from a source checkout: <repo>/sysadmin/shared/env_io.py -> <repo>
_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]
_PACKAGE_ROOT = _DEFAULT_REPO_ROOT  # Legacy alias preserved for test/monkeypatch compatibility


def parse_env_file(env_path: str | Path | None = None) -> tuple[Path | None, dict[str, str]]:
    """Parse a .env file into a dict without mutating os.environ.

    When ``env_path`` is explicitly provided, only that file is checked and
    ``FileNotFoundError`` is raised if it does not exist. When ``env_path`` is
    ``None``, falls back to ``./.env`` and, when running from a source checkout
    (containing ``pyproject.toml``) or an explicit test override, the repository
    root ``.env``.
    """
    if env_path is not None:
        target = Path(env_path).expanduser()
        if not target.is_file():
            raise FileNotFoundError(f"Env file not found: {target}")
    else:
        candidates = [Path.cwd() / ".env"]
        if _PACKAGE_ROOT != _DEFAULT_REPO_ROOT or (_PACKAGE_ROOT / "pyproject.toml").is_file():
            candidates.append(_PACKAGE_ROOT / ".env")
        found = next((p for p in candidates if p.is_file()), None)
        if found is None:
            return None, {}
        target = found

    values: dict[str, str] = {}
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key:
            values[key] = value
    return target, values


def load_env_file(env_path: str | Path | None = None, *, override: bool = False) -> Path | None:
    """Load environment variables from a .env file into os.environ (opt-in, never called at import time)."""
    target, values = parse_env_file(env_path)
    if target is None:
        return None
    for key, value in values.items():
        if override:
            os.environ[key] = value
        else:
            os.environ.setdefault(key, value)
    return target
