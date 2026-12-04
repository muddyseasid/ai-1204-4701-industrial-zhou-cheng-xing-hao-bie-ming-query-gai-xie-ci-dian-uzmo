"""Service facade for cache invalidation interception and automated canary rollback."""

from __future__ import annotations

import time
from dataclasses import replace
from typing import Any

from bearing_query_hub.core.lexicon_db import LexiconDatabase
from bearing_query_hub.edition_gate.contracts import EditionRecord
from bearing_query_hub.edition_gate.service import EditionGateService
from bearing_query_hub.intent_scorer.contracts import ScoringResult

from .cache_sentinel import (
    build_rewrite_cache_key,
    posterior_breach_probability,
    should_trigger_rollback,
    summarize_telemetry,
    validate_cache_record,
)
from .contracts import CacheLookupResult, RollbackDecision, TelemetrySnapshot


def resolve_fallback_baseline(
    editions: list[EditionRecord],
    edition: EditionRecord,
) -> EditionRecord | None:
    """Pick the baseline that is effective at the rolled-back edition's own window start.

    Rolling back a canary must return traffic to the baseline that was actually in force
    when the canary ran - never to a future staged edition that merely starts later. If a
    baseline covers the canary's effective start it wins; otherwise the empty slot resolves
    to None and the caller treats it as "no healthy baseline".
    """
    moment = edition.window.start_dt
    active_in_scope = [
        candidate
        for candidate in editions
        if candidate.edition_id != edition.edition_id
        and candidate.status == "active"
        and candidate.window.contains(moment)
    ]
    if active_in_scope:
        active_in_scope.sort(key=lambda e: (e.window.start_dt, e.edition_id))
        return active_in_scope[-1]
    # Fall back to any baseline that ended exactly where the canary starts (contiguous slots)
    ended_at_scope = [
        candidate
        for candidate in editions
        if candidate.edition_id != edition.edition_id
        and candidate.status == "active"
        and candidate.window.end_dt == moment
    ]
    if ended_at_scope:
        ended_at_scope.sort(key=lambda e: (e.window.start_dt, e.edition_id))
        return ended_at_scope[-1]
    return None


class RollbackGuardService:
    """Protects rewrite quality via version+config cache validation and canary rollback."""

    def __init__(
        self,
        db: LexiconDatabase,
        edition_gate: EditionGateService,
        guard_policy: dict[str, Any] | None = None,
    ) -> None:
        self._db = db
        self._edition_gate = edition_gate
        policy = guard_policy or {}
        self.max_ood_rate = float(policy.get("max_ood_rate", 0.35))
        self.max_error_rate = float(policy.get("max_error_rate", 0.12))
        self.min_sample_window = int(policy.get("min_sample_window", 4))
        self.cache_ttl_seconds = int(policy.get("cache_ttl_seconds", 3600))
        self.breach_probability_threshold = policy.get("breach_probability_threshold")
        self.breach_probability_threshold = (
            None if self.breach_probability_threshold is None else float(self.breach_probability_threshold)
        )

    def lookup_cache(
        self,
        normalized_query: str,
        edition_id: str,
        edition_fingerprint: str,
        config_hash: str,
        now_epoch: int | None = None,
    ) -> CacheLookupResult:
        """Fetch rewrite cache entry and immediately evict it if version or config hash is stale."""
        cache_key = build_rewrite_cache_key(normalized_query, edition_id)
        record = self._db.get_cache_entry(cache_key)
        verdict = validate_cache_record(
            cache_key=cache_key,
            record=record,
            expected_fingerprint=edition_fingerprint,
            expected_config_hash=config_hash,
            now_epoch=now_epoch,
        )
        if not verdict.hit and record is not None:
            self._db.invalidate_mismatched_cache(
                edition_id=edition_id,
                active_fingerprint=edition_fingerprint,
                active_config_hash=config_hash,
            )
        return verdict

    def store_cache(
        self,
        normalized_query: str,
        edition_id: str,
        edition_fingerprint: str,
        config_hash: str,
        payload: dict[str, Any],
        now_epoch: int | None = None,
    ) -> str:
        """Persist a rewrite plan bound to exact edition_fingerprint and config_hash."""
        cache_key = build_rewrite_cache_key(normalized_query, edition_id)
        now_ts = int(time.time()) if now_epoch is None else int(now_epoch)
        self._db.put_cache_entry(
            cache_key=cache_key,
            normalized_query=normalized_query,
            edition_id=edition_id,
            edition_fingerprint=edition_fingerprint,
            config_hash=config_hash,
            payload=payload,
            expires_at=now_ts + self.cache_ttl_seconds,
        )
        return cache_key

    def record_scoring_outcome(
        self,
        edition_id: str,
        query_id: str,
        scoring: ScoringResult,
        has_error: bool = False,
        edition_fingerprint: str | None = None,
    ) -> None:
        """Append a live query scoring observation bound to the revision it was observed under."""
        conf = scoring.top_candidate.calibrated_prob if scoring.top_candidate else 0.0
        self._db.record_telemetry(
            edition_id=edition_id,
            edition_fingerprint=edition_fingerprint or scoring.edition_fingerprint,
            query_id=query_id,
            is_ood=scoring.is_ood,
            has_error=has_error,
            calibrated_confidence=conf,
        )

    def inspect_telemetry(
        self,
        edition_id: str,
        limit: int = 1000,
        edition_fingerprint: str | None = None,
    ) -> TelemetrySnapshot:
        """Aggregate only telemetry recorded under the edition's current fingerprint.

        When a canary draft is revised its fingerprint changes; observations from the old
        revision describe different alias rules, so they must not vote in the new revision's
        guardrail. Stale rows are counted and (optionally) purged, never aggregated.
        """
        edition = self._edition_gate.get_edition(edition_id)
        fingerprint = edition.fingerprint if edition is not None else (edition_fingerprint or "")
        if edition_fingerprint is not None:
            fingerprint = edition_fingerprint
        events = self._db.list_telemetry(
            edition_id=edition_id, limit=limit, edition_fingerprint=fingerprint
        )
        stale_count = 0
        if edition is not None:
            stale_count = self._db.count_stale_telemetry(edition_id, edition.fingerprint)
        snapshot = summarize_telemetry(
            edition_id,
            events,
            edition_fingerprint=fingerprint,
            stale_sample_count=stale_count,
        )
        return replace(
            snapshot,
            ood_breach_probability=posterior_breach_probability(
                snapshot.ood_count, snapshot.sample_count, self.max_ood_rate
            ),
            error_breach_probability=posterior_breach_probability(
                snapshot.error_count, snapshot.sample_count, self.max_error_rate
            ),
        )

    def invalidate_stale_telemetry(self, edition_id: str) -> int:
        """Purge telemetry tied to a superseded fingerprint revision (called on revision changes)."""
        edition = self._edition_gate.get_edition(edition_id)
        if edition is None:
            return 0
        return self._db.purge_stale_telemetry(edition_id, edition.fingerprint)

    def evaluate_canary_health(self, edition_id: str) -> RollbackDecision:
        """Check canary telemetry against guardrails and automatically roll back on breach."""
        edition = self._edition_gate.get_edition(edition_id)
        if edition is None:
            raise KeyError(f"Edition not found: {edition_id}")
        snapshot = self.inspect_telemetry(edition_id)
        if edition.status != "canary":
            return RollbackDecision(
                triggered=False,
                edition_id=edition_id,
                new_status=edition.status,
                fallback_edition_id=None,
                invalidated_cache_rows=0,
                reason=f"edition_not_canary_{edition.status}",
                telemetry=snapshot,
            )

        breached, reason = should_trigger_rollback(
            snapshot=snapshot,
            min_sample_window=self.min_sample_window,
            max_ood_rate=self.max_ood_rate,
            max_error_rate=self.max_error_rate,
            breach_probability_threshold=self.breach_probability_threshold,
        )
        if not breached:
            return RollbackDecision(
                triggered=False,
                edition_id=edition_id,
                new_status=edition.status,
                fallback_edition_id=None,
                invalidated_cache_rows=0,
                reason=reason,
                telemetry=snapshot,
            )

        return self.rollback_edition(
            edition_id=edition_id,
            expected_lock_version=edition.lock_version,
            reason=f"auto_rollback:{reason}",
            telemetry=snapshot,
        )

    def rollback_edition(
        self,
        edition_id: str,
        expected_lock_version: int,
        reason: str = "manual_rollback",
        telemetry: TelemetrySnapshot | None = None,
    ) -> RollbackDecision:
        """Roll back an edition under optimistic locking, evict its cache, and log fallback target.

        The fallback is resolved against the edition's own effective window, so traffic always
        lands on the baseline that was in force when this edition ran - never a future staged
        edition. Telemetry for the rolled-back revision is purged so it cannot leak into a
        later evaluation if the same edition_id is republished.
        """
        edition = self._edition_gate.get_edition(edition_id)
        if edition is None:
            raise KeyError(f"Edition not found: {edition_id}")
        updated = self._edition_gate.transition_status(
            edition_id=edition_id,
            new_status="rolled_back",
            expected_lock_version=expected_lock_version,
            canary_ratio=0.0,
            notes=reason,
        )
        fallback = resolve_fallback_baseline(self._edition_gate.list_editions(), edition)
        invalidated = self._db.invalidate_cache_for_edition(edition_id)
        stale_telemetry = self._db.purge_stale_telemetry(edition_id, updated.fingerprint)
        self._db.record_propagation_event(
            action="rollback_propagate",
            source_edition_id=edition_id,
            target_edition_id=fallback.edition_id if fallback else "none",
            invalidated_cache_rows=invalidated,
            reason=reason,
        )
        return RollbackDecision(
            triggered=True,
            edition_id=updated.edition_id,
            new_status=updated.status,
            fallback_edition_id=fallback.edition_id if fallback else None,
            fallback_lane=f"baseline_at_window_start:{fallback.edition_id}" if fallback else "none",
            invalidated_cache_rows=invalidated,
            reason=reason,
            telemetry=telemetry,
        )
