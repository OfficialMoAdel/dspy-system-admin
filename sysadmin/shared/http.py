"""Dependency-free outbound HTTP transport and URL validation helpers (stdlib only)."""
from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from collections.abc import Iterable
from typing import Any

_CTRL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_WS_CTRL_RE = re.compile(r"[\t\r\n]+")
_UNICODE_BREAK_RE = re.compile(r"[\u2028\u2029]+")
_BIDI_CTRL_RE = re.compile(r"[\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
_EMBEDDED_URL_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^\s'\"<>]+")
_TG_BOT_PATH_RE = re.compile(r"/bot[A-Za-z0-9:_-]+/")
_SLACK_HOOK_PATH_RE = re.compile(r"/services/[A-Za-z0-9/_-]+")
_MAX_REDACTED_EXC_LEN = 300


def _sanitize_log_text(text: str) -> str:
    """Normalize line/tab/Unicode breaks and replace C0, DEL, C1, and bidi format controls."""
    normalized = _WS_CTRL_RE.sub(" ", text)
    normalized = _UNICODE_BREAK_RE.sub(" ", normalized)
    normalized = _BIDI_CTRL_RE.sub("?", normalized)
    return _CTRL_RE.sub("?", normalized)


def validate_http_url(url: str) -> bool:
    """Return True only for well-formed ``http://`` or ``https://`` URLs."""
    if not isinstance(url, str):
        return False
    stripped = url.strip()
    if (
        not stripped
        or any(ch.isspace() or ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F for ch in stripped)
        or _BIDI_CTRL_RE.search(stripped) is not None
    ):
        return False
    try:
        parsed = urllib.parse.urlparse(stripped)
        _ = parsed.port
    except ValueError:
        return False
    return parsed.scheme in ("http", "https") and bool(parsed.hostname)


def redact_url(url: str) -> str:
    """Return a log-safe URL summary stripping credentials, path tokens, query strings, and fragments."""
    if not isinstance(url, str):
        return "<unparseable>"
    stripped = url.strip()
    if not stripped:
        return "<empty>"
    try:
        parsed = urllib.parse.urlparse(stripped)
        scheme = parsed.scheme
        host = parsed.hostname
    except ValueError:
        if "://" in stripped:
            raw_scheme = stripped.split("://", 1)[0].strip()
            if raw_scheme and all((c.isascii() and c.isalnum()) or c in "+-." for c in raw_scheme):
                return f"{raw_scheme.lower()}://<redacted>"
        return "<unparseable>"
    if scheme and host:
        return f"{_sanitize_log_text(scheme)}://{_sanitize_log_text(host)}/<redacted>"
    if scheme:
        return f"{_sanitize_log_text(scheme)}://<redacted>"
    return "<unparseable>"


def redact_exception(
    exc: BaseException,
    url: str = "",
    *,
    secrets: str | Iterable[str] = (),
) -> str:
    """Return a log-safe exception summary preserving class/HTTP status without leaking URLs or tokens.

    ``secrets`` accepts either a single secret string or an iterable of strings. Only non-empty
    secrets of at least 8 characters are substring-redacted to avoid corrupting ordinary error text.
    """
    url_stripped = url.strip() if isinstance(url, str) else ""
    safe_target = redact_url(url_stripped) if url_stripped else ""

    def _replace_embedded_url(match: re.Match[str]) -> str:
        raw = match.group(0)
        trimmed = raw.rstrip(".,;:)]}'\"")
        trailing = raw[len(trimmed) :]
        return f"{redact_url(trimmed)}{trailing}"

    msg = _EMBEDDED_URL_RE.sub(_replace_embedded_url, str(exc) or "")
    if url_stripped and not safe_target.startswith(url_stripped):
        msg = msg.replace(url_stripped, safe_target)
    msg = _TG_BOT_PATH_RE.sub("/bot<redacted>/", msg)
    msg = _SLACK_HOOK_PATH_RE.sub("/services/<redacted>", msg)
    secret_items: Iterable[str] = (secrets,) if isinstance(secrets, str) else secrets
    for sec in secret_items:
        if isinstance(sec, str):
            sec_clean = sec.strip()
            if len(sec_clean) >= 8:
                msg = msg.replace(sec_clean, "<redacted>")
    safe_msg = _sanitize_log_text(msg).strip()[:_MAX_REDACTED_EXC_LEN]

    header = type(exc).__name__
    code = getattr(exc, "code", None)
    if isinstance(code, int) and not isinstance(code, bool):
        header = f"{header} HTTP {code}"
    if safe_target:
        header = f"{header} ({safe_target})"
    return f"{header}: {safe_msg}" if safe_msg else header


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
        raise ValueError(f"Invalid or unsupported HTTP(S) URL: {redact_url(url)}")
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
        raise ValueError(f"Invalid or unsupported HTTP(S) URL: {redact_url(url)}")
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
        return 0, f"invalid url: {redact_url(url)}"
    try:
        req = urllib.request.Request(url.strip(), method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read(max_bytes).decode("utf-8", errors="replace")
            return int(resp.status), body
    except Exception as e:
        return 0, redact_exception(e, url)
