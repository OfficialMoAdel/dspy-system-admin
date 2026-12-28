"""Dependency-free outbound HTTP transport and URL validation helpers (stdlib only)."""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
from typing import Any


def validate_http_url(url: str) -> bool:
    """Return True only for well-formed ``http://`` or ``https://`` URLs."""
    if not isinstance(url, str) or not url.strip():
        return False
    parsed = urllib.parse.urlparse(url.strip())
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def http_post_status(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
    timeout: float = 5.0,
) -> int:
    """POST JSON ``payload`` and return the HTTP status code without reading the response body.

    Raises ``ValueError`` for non-HTTP(S) URLs and ``urllib.error.HTTPError`` /
    ``urllib.error.URLError`` on non-2xx or transport errors.
    """
    if not validate_http_url(url):
        raise ValueError(f"Invalid or unsupported HTTP(S) URL: {url!r}")
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url.strip(), data=encoded, headers=req_headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return int(resp.status)


def http_json_post(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
    timeout: float = 5.0,
) -> tuple[int, dict[str, Any]]:
    """POST JSON ``payload`` and return ``(status, parsed_json_dict)``.

    Raises ``ValueError`` for non-HTTP(S) URLs and ``urllib.error.HTTPError`` /
    ``urllib.error.URLError`` on non-2xx or transport errors.
    """
    if not validate_http_url(url):
        raise ValueError(f"Invalid or unsupported HTTP(S) URL: {url!r}")
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url.strip(), data=encoded, headers=req_headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw) if raw.strip() else {}
            if not isinstance(body, dict):
                body = {"raw": raw}
        except json.JSONDecodeError:
            body = {"raw": raw}
        return int(resp.status), body


def http_get_text(url: str, timeout: float = 3.0, max_bytes: int = 32768) -> tuple[int, str]:
    """GET ``url`` up to ``max_bytes`` and return ``(status, text)``, or ``(0, error)`` on failure."""
    if not validate_http_url(url):
        return 0, f"invalid url: {url!r}"
    try:
        req = urllib.request.Request(url.strip(), method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read(max_bytes).decode("utf-8", errors="replace")
            return int(resp.status), body
    except Exception as e:
        return 0, str(e)
