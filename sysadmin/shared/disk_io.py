"""Dependency-free disk diagnostic parsing helpers shared across plugins and storage (stdlib only)."""
from __future__ import annotations

import re

MAX_TOP_DU_LINES = 12

_DU_PREFIX_RE = re.compile(r"^(?:\S*/)?g?du:\s*", re.IGNORECASE)
_DU_DENIED_QUOTED_RE = re.compile(r"['\"`]([^'\"`]+)['\"`]")
_DU_DENIED_COLON_RE = re.compile(
    r"^(?:\S*/)?g?du:\s*(?:cannot\s+(?:read\s+directory|access)\s+)?(.+?):\s*permission denied",
    re.IGNORECASE,
)


def extract_unreadable_du_paths(*outputs: str, limit: int = MAX_TOP_DU_LINES) -> list[str]:
    """Extract deduplicated directory paths from GNU/BSD ``du`` Permission denied lines."""
    found: list[str] = []
    seen: set[str] = set()
    for text in outputs:
        if not text:
            continue
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or "permission denied" not in line.lower():
                continue
            if not _DU_PREFIX_RE.match(line):
                continue
            path_cand: str | None = None
            m_q = _DU_DENIED_QUOTED_RE.search(line)
            if m_q:
                path_cand = m_q.group(1).strip()
            else:
                m_c = _DU_DENIED_COLON_RE.search(line)
                if m_c:
                    cand = m_c.group(1).strip()
                    if cand.startswith("/"):
                        path_cand = cand
            if path_cand and path_cand not in seen:
                seen.add(path_cand)
                found.append(path_cand)
                if len(found) >= limit:
                    return found
    return found
