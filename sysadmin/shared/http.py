"""Dependency-free outbound HTTP transport and URL validation helpers (stdlib only)."""
from __future__ import annotations

import json
import re
import urllib.error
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


DEFAULT_JSON_MAX_BYTES = 262144  # 256 KiB cap for outbound JSON API responses


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject all HTTP redirects on outbound POST requests to prevent header/token leakage."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"HTTP redirect ({code}) rejected",
            headers,
            fp,
        )


class _SameHostNoDowngradeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Allow same-host/same-port GET redirects and standard http:80->https:443 upgrades only."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        if not validate_http_url(resolved):
            raise urllib.error.HTTPError(
                req.full_url,
                code,
                f"Unsafe HTTP redirect ({code}) to invalid URL rejected",
                headers,
                fp,
            )
        orig = urllib.parse.urlparse(req.full_url)
        dest = urllib.parse.urlparse(resolved)
        orig_scheme = orig.scheme.lower()
        dest_scheme = dest.scheme.lower()
        orig_host = (orig.hostname or "").lower()
        dest_host = (dest.hostname or "").lower()
        orig_port = orig.port or (443 if orig_scheme == "https" else 80)
        dest_port = dest.port or (443 if dest_scheme == "https" else 80)
        is_standard_https_upgrade = (
            orig_scheme == "http"
            and orig_port == 80
            and dest_scheme == "https"
            and dest_port == 443
        )
        if orig_host != dest_host or (orig_port != dest_port and not is_standard_https_upgrade):
            raise urllib.error.HTTPError(
                req.full_url,
                code,
                f"Cross-host HTTP redirect ({code}) rejected",
                headers,
                fp,
            )
        if orig_scheme == "https" and dest_scheme != "https":
            raise urllib.error.HTTPError(
                req.full_url,
                code,
                f"HTTPS-to-HTTP downgrade redirect ({code}) rejected",
                headers,
                fp,
            )
        return super().redirect_request(req, fp, code, msg, headers, resolved)


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler())
_SAFE_GET_OPENER = urllib.request.build_opener(_SameHostNoDowngradeRedirectHandler())


def _open_http(
    req: urllib.request.Request,
    *,
    timeout: float,
    allow_safe_redirects: bool = False,
) -> Any:
    """Open an outbound HTTP(S) request using a redirect-hardened urllib opener."""
    opener = _SAFE_GET_OPENER if allow_safe_redirects else _NO_REDIRECT_OPENER
    return opener.open(req, timeout=timeout)


def http_post_status(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
    timeout: float = 5.0,
) -> int:
    """POST JSON ``payload`` and return the HTTP status code without reading the response body.

    Rejects all HTTP redirects (301/302/303/307/308) to prevent credential/token leakage.
    Raises ``ValueError`` for non-HTTP(S) URLs and ``urllib.error.HTTPError`` /
    ``urllib.error.URLError`` on non-2xx, redirects, or transport errors.
    """
    if not validate_http_url(url):
        raise ValueError(f"Invalid or unsupported HTTP(S) URL: {redact_url(url)}")
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url.strip(), data=encoded, headers=req_headers, method="POST")
    with _open_http(req, timeout=timeout, allow_safe_redirects=False) as resp:
        return int(resp.status)


def http_json_post(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
    timeout: float = 5.0,
    max_bytes: int = DEFAULT_JSON_MAX_BYTES,
) -> tuple[int, dict[str, Any]]:
    """POST JSON ``payload`` and return ``(status, parsed_json_dict)`` with bounded response reads.

    Rejects all HTTP redirects (301/302/303/307/308) and raises ``ValueError`` if the response
    exceeds ``max_bytes`` (avoiding truncated JSON parsing or unbounded memory growth).
    """
    if not validate_http_url(url):
        raise ValueError(f"Invalid or unsupported HTTP(S) URL: {redact_url(url)}")
    limit = max(1, int(max_bytes))
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url.strip(), data=encoded, headers=req_headers, method="POST")
    with _open_http(req, timeout=timeout, allow_safe_redirects=False) as resp:
        raw_bytes = resp.read(limit + 1)
        if len(raw_bytes) > limit:
            raise ValueError(f"Response exceeded max_bytes ({limit})")
        raw = raw_bytes.decode("utf-8", errors="replace")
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
        with _open_http(req, timeout=timeout, allow_safe_redirects=True) as resp:
            body = resp.read(max_bytes).decode("utf-8", errors="replace")
            return int(resp.status), body
    except Exception as e:
        return 0, redact_exception(e, url)
