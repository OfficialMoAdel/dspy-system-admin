"""Cross-Domain Event Correlation (P3-2): causal priority ordering, short aggregation window, and root-cause holding."""
from __future__ import annotations

import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from ..plugins.base import HealthCandidate

DEFAULT_CORRELATION_WINDOW = 12.0  # seconds (10-15s aggregation window)
DEFAULT_HOLD_LOG_COOLDOWN = 60.0  # avoid spamming identical correlated_hold audit lines every tick

# Lower rank = higher causal priority (remediate infrastructure root causes before services)
DEFAULT_DOMAIN_PRIORITY: dict[str, int] = {
    "disk": 0,
    "wifi": 1,
    "systemd": 2,
}

# Downstream domain -> upstream root-cause domains that must be healthy/resolved first
DEFAULT_CAUSAL_DEPENDENCIES: dict[str, tuple[str, ...]] = {
    "systemd": ("disk",),
}


@dataclass(frozen=True)
class ActiveRootCause:
    """An active, unresolved anomaly in a root-cause domain (e.g. disk:/ full or halted)."""

    domain: str
    target: str
    since: float
    reason: str = ""
    correlation_id: str | None = None

    @property
    def target_key(self) -> str:
        return f"{self.domain}:{self.target}"


@dataclass
class PendingCandidate:
    """Downstream candidate buffered inside the short cross-domain aggregation window."""

    candidate: HealthCandidate
    first_seen: float
    last_seen: float
    correlation_id: str | None = None


@dataclass(frozen=True)
class ScheduledCandidate:
    """Candidate ready for immediate collection & handling, with optional correlation metadata."""

    candidate: HealthCandidate
    correlation_id: str | None = None
    correlated_root_causes: tuple[str, ...] = ()


@dataclass(frozen=True)
class HeldCandidate:
    """Downstream candidate held while one or more upstream root-cause domains remain active."""

    candidate: HealthCandidate
    held_by: tuple[str, ...]
    correlation_id: str
    reason: str
    should_audit: bool = True


class EventCorrelator:
    """Correlates simultaneous and near-simultaneous incidents across domains.

    Responsibilities:
    1. **Causal priority ordering:** Always processes upstream root-cause domains
       (`disk`) before downstream service domains (`systemd`), regardless of plugin
       registration order.
    2. **Short aggregation window (`window_sec`, default 12s):** When an upstream
       root-cause plugin is enabled alongside a downstream plugin, buffers newly
       arrived downstream candidates briefly so a staggered root-cause alert
       arriving within the window can preempt premature service restarts.
    3. **Root-cause holding:** While an upstream root-cause domain has any active
       unresolved anomaly (unrecovered, escalated, halted, shadow, or still unhealthy
       in cooldown), holds downstream restarts and emits rate-limited `correlated_hold`
       decisions without wasting `journalctl` / LLM calls or burning retry counters.
    4. **Shared `correlation_id`:** Links simultaneous or window-aggregated root-cause
       and downstream events for clear end-to-end audit trails.
    """

    def __init__(
        self,
        *,
        window_sec: float = DEFAULT_CORRELATION_WINDOW,
        enabled_domains: Iterable[str] | None = None,
        domain_priority: Mapping[str, int] | None = None,
        causal_dependencies: Mapping[str, Sequence[str]] | None = None,
        hold_log_cooldown: float = DEFAULT_HOLD_LOG_COOLDOWN,
        enabled: bool = True,
    ):
        self.window_sec = max(0.0, float(window_sec))
        self.enabled = bool(enabled)
        self.hold_log_cooldown = max(0.0, float(hold_log_cooldown))
        self.enabled_domains: frozenset[str] | None = (
            frozenset(str(d) for d in enabled_domains) if enabled_domains is not None else None
        )
        self._priority: dict[str, int] = dict(
            DEFAULT_DOMAIN_PRIORITY if domain_priority is None else domain_priority
        )
        raw_deps = DEFAULT_CAUSAL_DEPENDENCIES if causal_dependencies is None else causal_dependencies
        self._deps: dict[str, tuple[str, ...]] = {
            str(dom): tuple(str(u) for u in upstreams) for dom, upstreams in raw_deps.items()
        }

        self._active_roots: dict[tuple[str, str], ActiveRootCause] = {}
        self._pending: dict[tuple[str, str], PendingCandidate] = {}
        # domain -> (resolved_at, target_key, correlation_id)
        self._recent_resolved: dict[str, tuple[float, str, str]] = {}
        # (domain, target) -> (last_logged_at, held_by_tuple)
        self._hold_log_state: dict[tuple[str, str], tuple[float, tuple[str, ...]]] = {}

    def domain_rank(self, domain: str) -> int:
        return int(self._priority.get(domain, 99))

    def upstream_domains(self, domain: str) -> tuple[str, ...]:
        """Return enabled upstream root-cause domains for `domain`."""
        if not self.enabled:
            return ()
        deps = self._deps.get(domain, ())
        if self.enabled_domains is None:
            return deps
        return tuple(d for d in deps if d in self.enabled_domains)

    def is_downstream_domain(self, domain: str) -> bool:
        return bool(self.upstream_domains(domain))

    def is_root_cause_domain(self, domain: str) -> bool:
        if not self.enabled:
            return False
        for downstream, upstreams in self._deps.items():
            if domain not in upstreams:
                continue
            if self.enabled_domains is None or downstream in self.enabled_domains:
                return True
        return False

    def active_root_causes_for(self, domain: str) -> tuple[ActiveRootCause, ...]:
        upstreams = set(self.upstream_domains(domain))
        if not upstreams:
            return ()
        matches = [rc for rc in self._active_roots.values() if rc.domain in upstreams]
        matches.sort(key=lambda rc: (self.domain_rank(rc.domain), rc.target))
        return tuple(matches)

    @property
    def active_root_causes(self) -> tuple[ActiveRootCause, ...]:
        return tuple(
            sorted(
                self._active_roots.values(),
                key=lambda rc: (self.domain_rank(rc.domain), rc.target),
            )
        )

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    def mark_root_active(
        self,
        domain: str,
        target: str,
        now: float,
        *,
        reason: str = "",
        correlation_id: str | None = None,
    ) -> None:
        if not self.is_root_cause_domain(domain):
            return
        key = (domain, target)
        existing = self._active_roots.get(key)
        self._active_roots[key] = ActiveRootCause(
            domain=domain,
            target=target,
            since=existing.since if existing is not None else float(now),
            reason=reason or (existing.reason if existing is not None else "active root-cause anomaly"),
            correlation_id=correlation_id or (existing.correlation_id if existing is not None else None),
        )

    def mark_root_resolved(
        self,
        domain: str,
        target: str,
        now: float,
        *,
        correlation_id: str | None = None,
    ) -> None:
        key = (domain, target)
        prev = self._active_roots.pop(key, None)
        corr_id = correlation_id or (prev.correlation_id if prev is not None else None)
        if corr_id:
            self._recent_resolved[domain] = (float(now), f"{domain}:{target}", corr_id)

    def sync_root_health(
        self,
        domain: str,
        unhealthy_targets: set[str],
        halted_targets: set[str],
        now: float,
        *,
        poll_ok: bool = True,
        failed_targets: set[str] | None = None,
    ) -> None:
        """Synchronize root-cause domain state with latest health poll & persisted escalation halts."""
        if not self.is_root_cause_domain(domain):
            return

        # Any halted root-cause target (including loaded from state.json) keeps downstream held
        for target in sorted(halted_targets):
            if (domain, target) not in self._active_roots:
                self.mark_root_active(
                    domain,
                    target,
                    now,
                    reason="active escalation halt",
                )

        # Do not resolve active root causes if the domain collector failed
        if not poll_ok:
            return

        failed = failed_targets or set()
        # Any previously active root-cause target that is healthy (not anomalous, halted, or failed) is resolved
        for dom, tgt in list(self._active_roots):
            if dom != domain:
                continue
            if tgt not in unhealthy_targets and tgt not in halted_targets and tgt not in failed:
                self.mark_root_resolved(dom, tgt, now)

    def partition_and_prioritize(
        self,
        candidates: Sequence[HealthCandidate],
        now: float,
    ) -> tuple[list[ScheduledCandidate], list[HealthCandidate]]:
        """Split tick candidates into causal Phase A (root/independent) and Phase B (downstream).

        - Phase A candidates are sorted by `(domain_rank, target)` and marked active in
          `_active_roots` if they belong to a root-cause domain.
        - When both a root-cause candidate and at least one dependent downstream candidate
          (incoming or already pending) exist together, they receive a shared `correlation_id`.
        """
        if not self.enabled:
            return [ScheduledCandidate(candidate=c) for c in candidates], []

        phase_a_raw: list[HealthCandidate] = []
        phase_b_raw: list[HealthCandidate] = []
        for cand in candidates:
            if self.is_downstream_domain(cand.domain):
                phase_b_raw.append(cand)
            else:
                phase_a_raw.append(cand)

        phase_a_raw.sort(key=lambda c: (self.domain_rank(c.domain), c.target))

        # Check which downstream domains are currently represented (incoming or buffered)
        downstream_domains_present: set[str] = {c.domain for c in phase_b_raw}
        downstream_domains_present.update(dom for dom, _ in self._pending)

        # Assign a shared correlation_id per root-cause domain when correlated downstream events exist
        corr_by_root_domain: dict[str, str] = {}
        for cand in phase_a_raw:
            if not self.is_root_cause_domain(cand.domain):
                continue
            has_dependent_downstream = any(
                cand.domain in self.upstream_domains(d) for d in downstream_domains_present
            )
            existing = self._active_roots.get((cand.domain, cand.target))
            if existing is not None and existing.correlation_id:
                corr_id = existing.correlation_id
            elif has_dependent_downstream:
                corr_id = corr_by_root_domain.setdefault(cand.domain, f"corr-{uuid.uuid4().hex[:12]}")
            else:
                corr_id = None

            self.mark_root_active(
                cand.domain,
                cand.target,
                now,
                reason="root-cause incident in progress",
                correlation_id=corr_id,
            )

        scheduled_a: list[ScheduledCandidate] = []
        for cand in phase_a_raw:
            rc = self._active_roots.get((cand.domain, cand.target))
            scheduled_a.append(
                ScheduledCandidate(
                    candidate=cand,
                    correlation_id=rc.correlation_id if rc is not None else None,
                )
            )

        # Tag pending downstream candidates with the newly created correlation_id if matched
        for (dom, _tgt), pending in self._pending.items():
            if pending.correlation_id is None:
                for up in self.upstream_domains(dom):
                    if up in corr_by_root_domain:
                        pending.correlation_id = corr_by_root_domain[up]
                        break

        return scheduled_a, phase_b_raw

    def evaluate_downstream(
        self,
        downstream_candidates: Sequence[HealthCandidate],
        now: float,
        *,
        polled_ok_domains: set[str] | None = None,
        polled_healthy_domains: set[str] | None = None,
        anomalous_by_domain: dict[str, set[str]] | None = None,
        failed_targets_by_domain: dict[str, set[str]] | None = None,
    ) -> tuple[list[ScheduledCandidate], list[HeldCandidate], list[PendingCandidate]]:
        """Evaluate downstream candidates AFTER Phase A root-cause processing completes.

        Parameters:
        - `polled_ok_domains` (legacy alias `polled_healthy_domains`): domains whose health
          poll succeeded (`poll_ok=True`). Callers with below-threshold anomalies or per-target
          collector errors should also supply `anomalous_by_domain` and `failed_targets_by_domain`;
          when those maps are omitted, any pending target absent from `downstream_candidates`
          in a polled domain is treated as recovered and dropped.

        Returns `(ready, held, buffering)`:
        - `held`: upstream root-cause domain is currently active -> hold downstream restart.
        - `ready`: no active root cause AND either (a) a correlated root cause just resolved,
          or (b) `window_sec == 0`, or (c) `(now - first_seen) >= window_sec`.
        - `buffering`: no active root cause yet, waiting inside `window_sec` aggregation window.
        """
        if not self.enabled:
            return [ScheduledCandidate(candidate=c) for c in downstream_candidates], [], []

        now_f = float(now)
        incoming_keys: set[tuple[str, str]] = set()
        for cand in downstream_candidates:
            key = (cand.domain, cand.target)
            incoming_keys.add(key)
            existing = self._pending.get(key)
            if existing is None:
                self._pending[key] = PendingCandidate(
                    candidate=cand,
                    first_seen=now_f,
                    last_seen=now_f,
                )
            else:
                existing.candidate = cand
                existing.last_seen = now_f

        # Drop pending candidates that self-recovered on a clean poll of their domain
        eff_polled_ok: set[str] = set()
        if polled_ok_domains:
            eff_polled_ok.update(polled_ok_domains)
        if polled_healthy_domains:
            eff_polled_ok.update(polled_healthy_domains)
        if eff_polled_ok:
            anom_map = anomalous_by_domain or {}
            fail_map = failed_targets_by_domain or {}
            for key in list(self._pending):
                dom, tgt = key
                if (
                    dom in eff_polled_ok
                    and key not in incoming_keys
                    and tgt not in anom_map.get(dom, ())
                    and tgt not in fail_map.get(dom, ())
                ):
                    self._pending.pop(key, None)
                    self._hold_log_state.pop(key, None)

        ready: list[ScheduledCandidate] = []
        held: list[HeldCandidate] = []
        buffering: list[PendingCandidate] = []

        # Prune stale recently-resolved root markers outside the correlation window
        resolved_ttl = max(self.window_sec, 15.0)
        for dom in list(self._recent_resolved):
            resolved_at, _, _ = self._recent_resolved[dom]
            if (now_f - resolved_at) > resolved_ttl:
                self._recent_resolved.pop(dom, None)

        for key in sorted(
            list(self._pending.keys()),
            key=lambda k: (self.domain_rank(k[0]), k[1]),
        ):
            pending = self._pending[key]
            cand = pending.candidate
            active_roots = self.active_root_causes_for(cand.domain)

            if active_roots:
                held_by = tuple(rc.target_key for rc in active_roots)
                corr_id = (
                    next((rc.correlation_id for rc in active_roots if rc.correlation_id), None)
                    or pending.correlation_id
                    or f"corr-{uuid.uuid4().hex[:12]}"
                )
                pending.correlation_id = corr_id
                # Ensure active root records carry the shared correlation_id too
                for rc in active_roots:
                    if rc.correlation_id is None:
                        self.mark_root_active(
                            rc.domain,
                            rc.target,
                            now_f,
                            reason=rc.reason,
                            correlation_id=corr_id,
                        )
                reason = (
                    f"[Cross-Domain Correlation] Holding {cand.domain}:{cand.target} while "
                    f"root-cause domain target(s) active: {', '.join(held_by)}"
                )
                should_audit = self._should_log_hold(key, held_by, now_f)
                held.append(
                    HeldCandidate(
                        candidate=cand,
                        held_by=held_by,
                        correlation_id=corr_id,
                        reason=reason,
                        should_audit=should_audit,
                    )
                )
                continue

            # No active root cause: check if a correlated upstream root cause just resolved
            resolved_roots: list[str] = []
            resolved_corr_id: str | None = pending.correlation_id
            for up_dom in self.upstream_domains(cand.domain):
                info = self._recent_resolved.get(up_dom)
                if info is not None:
                    _resolved_at, root_key, r_corr_id = info
                    resolved_roots.append(root_key)
                    if resolved_corr_id is None:
                        resolved_corr_id = r_corr_id

            elapsed = max(0.0, now_f - pending.first_seen)
            if resolved_roots or self.window_sec <= 0.0 or elapsed >= self.window_sec:
                self._pending.pop(key, None)
                self._hold_log_state.pop(key, None)
                ready.append(
                    ScheduledCandidate(
                        candidate=cand,
                        correlation_id=resolved_corr_id,
                        correlated_root_causes=tuple(resolved_roots),
                    )
                )
            else:
                buffering.append(pending)

        return ready, held, buffering

    def _should_log_hold(
        self,
        key: tuple[str, str],
        held_by: tuple[str, ...],
        now: float,
    ) -> bool:
        prev = self._hold_log_state.get(key)
        if prev is None:
            self._hold_log_state[key] = (now, held_by)
            return True
        last_ts, last_held_by = prev
        if last_held_by != held_by or (now - last_ts) >= self.hold_log_cooldown:
            self._hold_log_state[key] = (now, held_by)
            return True
        return False
