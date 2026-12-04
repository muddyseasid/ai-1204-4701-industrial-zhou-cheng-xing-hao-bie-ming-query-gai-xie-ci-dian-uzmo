"""Service facade for edition publishing, optimistic locking (TRAP-26), and traffic routing."""

from __future__ import annotations

from typing import Any

from bearing_query_hub.alias_lexicon.contracts import AliasRule
from bearing_query_hub.core.lexicon_db import LexiconDatabase, OptimisticLockError, utc_now_iso

from .contracts import EditionRecord, PromotionResult, RouteDecision
from .window_router import (
    assert_no_window_overlap,
    assert_single_live_edition_per_window,
    row_to_edition_record,
    validate_promotion_preconditions,
    select_edition_for_request,
    validate_edition_parameters,
)


class EditionGateService:
    """Manages lexicon edition lifecycle with half-open window checks and optimistic locks."""

    def __init__(self, db: LexiconDatabase) -> None:
        self._db = db

    def list_editions(self, statuses: tuple[str, ...] | None = None) -> list[EditionRecord]:
        """List persisted lexicon editions in chronological window order."""
        return [row_to_edition_record(row) for row in self._db.list_editions(statuses=statuses)]

    def get_edition(self, edition_id: str) -> EditionRecord | None:
        row = self._db.get_edition(edition_id)
        return row_to_edition_record(row) if row is not None else None

    def publish_edition(
        self,
        edition_id: str,
        status: str,
        effective_start: str,
        effective_end: str,
        canary_ratio: float,
        aliases: list[AliasRule | dict[str, Any]],
        notes: str = "",
        expected_lock_version: int | None = None,
    ) -> EditionRecord:
        """Create or update an edition after validating half-open windows and optimistic lock."""
        window = validate_edition_parameters(
            edition_id=edition_id,
            status=status,
            effective_start=effective_start,
            effective_end=effective_end,
            canary_ratio=canary_ratio,
        )
        existing = self.list_editions()
        assert_no_window_overlap(
            candidate_id=edition_id,
            candidate_status=status,
            candidate_window=window,
            existing_editions=existing,
        )
        serialized_aliases = [
            item.normalized().to_dict() if isinstance(item, AliasRule) else dict(item)
            for item in aliases
        ]
        saved = self._db.upsert_edition(
            edition_id=edition_id,
            status=status,
            effective_start=window.start_iso,
            effective_end=window.end_iso,
            canary_ratio=float(canary_ratio),
            aliases=serialized_aliases,
            notes=notes,
            expected_lock_version=expected_lock_version,
        )
        invalidated = self._db.invalidate_cache_for_edition(edition_id)
        self._db.record_propagation_event(
            action=f"publish_{status}",
            source_edition_id=edition_id,
            target_edition_id=edition_id,
            invalidated_cache_rows=invalidated,
            reason=notes or "edition_published",
        )
        return row_to_edition_record(saved)

    def transition_status(
        self,
        edition_id: str,
        new_status: str,
        expected_lock_version: int,
        canary_ratio: float | None = None,
        notes: str | None = None,
    ) -> EditionRecord:
        """Transition edition lifecycle state under optimistic locking and overlap checks."""
        current = self.get_edition(edition_id)
        if current is None:
            raise KeyError(f"Edition not found: {edition_id}")
        next_ratio = current.canary_ratio if canary_ratio is None else float(canary_ratio)
        window = validate_edition_parameters(
            edition_id=edition_id,
            status=new_status,
            effective_start=current.window.start_iso,
            effective_end=current.window.end_iso,
            canary_ratio=next_ratio,
        )
        assert_no_window_overlap(
            candidate_id=edition_id,
            candidate_status=new_status,
            candidate_window=window,
            existing_editions=self.list_editions(),
        )
        updated = self._db.update_edition_status(
            edition_id=edition_id,
            new_status=new_status,
            expected_lock_version=expected_lock_version,
            canary_ratio=next_ratio,
            notes=notes,
        )
        invalidated = self._db.invalidate_cache_for_edition(edition_id)
        self._db.record_propagation_event(
            action=f"transition_to_{new_status}",
            source_edition_id=edition_id,
            target_edition_id=edition_id,
            invalidated_cache_rows=invalidated,
            reason=notes or f"status_changed_to_{new_status}",
        )
        return row_to_edition_record(updated)

    def promote_canary(
        self,
        edition_id: str,
        expected_lock_version: int,
        canary_ratio: float = 1.0,
        notes: str | None = None,
        retired_reason: str = "superseded_by_promotion",
    ) -> PromotionResult:
        """Promote a healthy canary to baseline, retiring its overlapped baselines atomically.

        Promotion is a single SQLite transaction. The canary becomes the sole `active`
        edition for its window while the baselines it overlapped become `rolled_back`
        (which removes them from routing), so no instant exposes two active editions for
        the same window. If the canary's lock_version is stale, the whole handover is
        rejected and the old baseline keeps serving; there is no partially switched state
        in which the canary is active but the baseline still routes traffic.
        """
        current = self.get_edition(edition_id)
        if current is None:
            raise KeyError(f"Edition not found: {edition_id}")
        if current.lock_version != expected_lock_version:
            raise OptimisticLockError(
                f"Stale lock_version={expected_lock_version} for {edition_id}; current={current.lock_version}"
            )
        validate_promotion_preconditions(edition_id, current.status, float(canary_ratio))
        editions = self.list_editions()
        overlapped = [
            ed
            for ed in editions
            if ed.edition_id != edition_id
            and ed.status == "active"
            and current.window.overlaps(ed.window)
        ]
        retired_ids = tuple(sorted(ed.edition_id for ed in overlapped))
        adopt_start = current.window.start_iso
        adopt_end = current.window.end_iso
        if overlapped:
            # Take over the full effective span of the baselines being retired so routing has
            # no gap where the old baseline used to be and the narrowed canary would not be.
            adopt_start = min(current.window.start_iso, *(ed.window.start_iso for ed in overlapped))
            adopt_end = max(current.window.end_iso, *(ed.window.end_iso for ed in overlapped))
        saved = self._db.promote_edition_atomically(
            edition_id=edition_id,
            expected_lock_version=expected_lock_version,
            retire_overlapping_baseline_ids=retired_ids,
            canary_ratio=float(canary_ratio),
            notes=notes or "promoted_from_canary",
            adopt_window=(adopt_start, adopt_end),
        )
        # Post-condition: the committed state must expose at most one active edition per window.
        assert_single_live_edition_per_window(self.list_editions())
        invalidated = self._db.invalidate_cache_for_edition(edition_id)
        for retired_id in retired_ids:
            invalidated += self._db.invalidate_cache_for_edition(retired_id)
            self._db.record_propagation_event(
                action="retire_baseline_on_promotion",
                source_edition_id=retired_id,
                target_edition_id=edition_id,
                invalidated_cache_rows=0,
                reason=retired_reason,
            )
        self._db.record_propagation_event(
            action="promote_to_active",
            source_edition_id=edition_id,
            target_edition_id=edition_id,
            invalidated_cache_rows=invalidated,
            reason=notes or "promoted_from_canary",
        )
        return PromotionResult(
            promoted_edition=row_to_edition_record(saved),
            retired_baseline_ids=retired_ids,
            previous_baseline_ids=retired_ids,
            invalidated_cache_rows=invalidated,
            reason=notes or "promoted_from_canary",
        )

    def route_query(
        self,
        tenant_id: str,
        query_id: str,
        evaluated_at: str | None = None,
        force_edition_id: str | None = None,
    ) -> RouteDecision:
        """Route a bearing query to the applicable active or canary lexicon edition."""
        editions = self.list_editions(statuses=("active", "canary", "draft", "rolled_back"))
        ts = evaluated_at or utc_now_iso()
        return select_edition_for_request(
            editions=editions,
            tenant_id=tenant_id,
            query_id=query_id,
            evaluated_at_iso=ts,
            force_edition_id=force_edition_id,
        )
