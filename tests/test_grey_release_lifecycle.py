"""Grey-release lifecycle tests: auto rollback, baseline resolution, telemetry, promotion.

Covers the operational contract for the bearing dictionary canary:
* a tiny-sample rate overrun must not auto-rollback, while a confirmed breach must;
* a grey-version rollback lands on the baseline effective in its own window, never a
  future staged edition;
* telemetry recorded under a superseded fingerprint is rejected from the guardrail;
* canary-to-baseline promotion hands over without a dual-active window and leaves the
  old baseline serving if the switch fails.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from bearing_query_hub.core.lexicon_db import LexiconDatabase, OptimisticLockError
from bearing_query_hub.edition_gate.contracts import EditionValidationError
from bearing_query_hub.edition_gate.service import EditionGateService
from bearing_query_hub.query_ledger.service import QueryLedgerService
from bearing_query_hub.rollback_guard.cache_sentinel import (
    posterior_breach_probability,
    should_trigger_rollback,
    summarize_telemetry,
)
from bearing_query_hub.rollback_guard.contracts import TelemetrySnapshot
from bearing_query_hub.rollback_guard.service import RollbackGuardService, resolve_fallback_baseline


def _snapshot(ood: int, errors: int, total: int) -> TelemetrySnapshot:
    return TelemetrySnapshot(
        edition_id="ed-x",
        sample_count=total,
        ood_count=ood,
        error_count=errors,
        ood_rate=ood / total if total else 0.0,
        error_rate=errors / total if total else 0.0,
        avg_confidence=0.5,
    )


class TestCanaryRollbackCalibration(unittest.TestCase):
    def test_tiny_sample_overrun_does_not_rollback(self) -> None:
        """2/4 OOD is above the 0.35 budget but too weak to auto-rollback (posterior ~0.74)."""
        triggered, reason = should_trigger_rollback(
            _snapshot(2, 0, 4),
            min_sample_window=4,
            max_ood_rate=0.35,
            max_error_rate=0.12,
            breach_probability_threshold=0.80,
        )
        self.assertFalse(triggered)
        self.assertIn("below_p_threshold", reason)
        self.assertLess(posterior_breach_probability(2, 4, 0.35), 0.80)

    def test_confirmed_breach_rolls_back(self) -> None:
        """4/8 OOD over budget is confirmed (posterior ~0.82) and must trigger."""
        triggered, reason = should_trigger_rollback(
            _snapshot(4, 0, 8),
            min_sample_window=4,
            max_ood_rate=0.35,
            max_error_rate=0.12,
            breach_probability_threshold=0.80,
        )
        self.assertTrue(triggered)
        self.assertIn("ood_rate", reason)

    def test_sustained_breach_over_real_sample_triggers(self) -> None:
        triggered, _ = should_trigger_rollback(
            _snapshot(12, 0, 20),
            min_sample_window=4,
            max_ood_rate=0.35,
            max_error_rate=0.12,
            breach_probability_threshold=0.80,
        )
        self.assertTrue(triggered)

    def test_below_min_sample_window_never_triggers(self) -> None:
        triggered, reason = should_trigger_rollback(
            _snapshot(3, 0, 3),
            min_sample_window=4,
            max_ood_rate=0.35,
            max_error_rate=0.12,
            breach_probability_threshold=0.80,
        )
        self.assertFalse(triggered)
        self.assertIn("insufficient_samples", reason)


class TestBaselineResolution(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = LexiconDatabase(Path(self._tmp.name) / "life.sqlite3")
        self.gate = EditionGateService(self.db)
        self.aliases = [{"alias_code": "180205", "target_code": "6205-2RS", "brand": "GB_OLD", "weight": 0.96}]

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_rollback_targets_current_window_baseline_not_future_edition(self) -> None:
        """Grey rollback must return to the baseline in force at its window, not the later active one."""
        self.gate.publish_edition("ed-base-h1", "active", "2026-01-01T00:00:00Z", "2026-07-01T00:00:00Z", 1.0, self.aliases, expected_lock_version=0)
        self.gate.publish_edition("ed-base-h2", "active", "2026-07-01T00:00:00Z", "2027-01-01T00:00:00Z", 1.0, self.aliases, expected_lock_version=0)
        canary = self.gate.publish_edition(
            "ed-canary-h1", "canary", "2026-03-01T00:00:00Z", "2026-04-01T00:00:00Z", 0.4, self.aliases, expected_lock_version=0
        )
        guard = RollbackGuardService(self.db, self.gate, guard_policy={"min_sample_window": 4})
        decision = guard.rollback_edition(canary.edition_id, canary.lock_version, reason="manual")
        self.assertEqual(decision.fallback_edition_id, "ed-base-h1")
        self.assertEqual(decision.fallback_lane, "baseline_at_window_start:ed-base-h1")
        # Future baseline stays untouched and still routes at its own window.
        route = self.gate.route_query("t", "q", evaluated_at="2026-07-15T00:00:00Z")
        self.assertEqual(route.selected_edition.edition_id, "ed-base-h2")

    def test_fallback_helper_ignores_editions_outside_scope(self) -> None:
        self.gate.publish_edition("ed-base-h1", "active", "2026-01-01T00:00:00Z", "2026-07-01T00:00:00Z", 1.0, self.aliases, expected_lock_version=0)
        self.gate.publish_edition("ed-base-h2", "active", "2026-07-01T00:00:00Z", "2027-01-01T00:00:00Z", 1.0, self.aliases, expected_lock_version=0)
        editions = self.gate.list_editions()
        from datetime import datetime, timezone

        from bearing_query_hub.edition_gate.contracts import EffectiveWindow

        win = EffectiveWindow(
            start_iso="2026-03-01T00:00:00Z",
            end_iso="2026-04-01T00:00:00Z",
            start_dt=datetime(2026, 3, 1, tzinfo=timezone.utc),
            end_dt=datetime(2026, 4, 1, tzinfo=timezone.utc),
        )
        from bearing_query_hub.edition_gate.contracts import EditionRecord

        fake_canary = EditionRecord(
            edition_id="ed-canary-h1",
            status="canary",
            window=win,
            canary_ratio=0.4,
            lock_version=1,
            fingerprint="fp",
            notes="",
            alias_count=1,
        )
        fallback = resolve_fallback_baseline(editions, fake_canary)
        self.assertIsNotNone(fallback)
        self.assertEqual(fallback.edition_id, "ed-base-h1")


class TestTelemetryFingerprintBinding(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = LexiconDatabase(Path(self._tmp.name) / "tele.sqlite3")
        self.gate = EditionGateService(self.db)
        self.guard = RollbackGuardService(
            self.db,
            self.gate,
            guard_policy={"min_sample_window": 4, "breach_probability_threshold": 0.80},
        )
        self.canary = self.gate.publish_edition(
            "ed-can", "canary", "2026-03-01T00:00:00Z", "2026-04-01T00:00:00Z", 0.4,
            [{"alias_code": "180205", "target_code": "6205-2RS-C3", "brand": "GB_OLD", "weight": 0.97}],
            expected_lock_version=0,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_revised_fingerprint_rejects_old_telemetry(self) -> None:
        for idx in range(6):
            self.db.record_telemetry(
                self.canary.edition_id,
                f"old-{idx}",
                is_ood=True,
                has_error=True,
                calibrated_confidence=0.1,
                edition_fingerprint=self.canary.fingerprint,
            )
        # Revise the canary; the fingerprint changes because alias rules/notes changed.
        revised = self.gate.transition_status(
            self.canary.edition_id, "canary", self.canary.lock_version, canary_ratio=0.4, notes="revised"
        )
        self.assertNotEqual(revised.fingerprint, self.canary.fingerprint)
        snapshot = self.guard.inspect_telemetry(self.canary.edition_id)
        self.assertEqual(snapshot.sample_count, 0)
        self.assertEqual(snapshot.stale_sample_count, 6)

        # Even if a caller still holds the raw mixed list, summarize drops other revisions.
        mixed = self.db.list_telemetry(self.canary.edition_id, limit=100)
        agged = summarize_telemetry(self.canary.edition_id, mixed, edition_fingerprint=revised.fingerprint)
        self.assertEqual(agged.sample_count, 0)

    def test_revision_change_purges_stale_telemetry_via_service(self) -> None:
        svc = QueryLedgerService(Path(self._tmp.name) / "svc.sqlite3", policy_path=Path("configs/lexicon_policy.json"))
        ed = svc.publish_edition(
            "ed-svc", "canary", "2026-03-01T00:00:00Z", "2026-04-01T00:00:00Z", 0.4,
            [{"alias_code": "180205", "target_code": "6205-2RS-C3", "brand": "GB_OLD", "weight": 0.97}],
            expected_lock_version=0,
        )
        svc.db.record_telemetry(
            ed.edition_id, "old-1", is_ood=True, has_error=True, calibrated_confidence=0.1,
            edition_fingerprint=ed.fingerprint,
        )
        svc.publish_edition(
            "ed-svc", "canary", "2026-03-01T00:00:00Z", "2026-04-01T00:00:00Z", 0.4,
            [{"alias_code": "180205", "target_code": "6205-2RS", "brand": "GB_OLD", "weight": 0.97}],
            expected_lock_version=ed.lock_version,
        )
        # The stale observation is gone; the fresh revision starts with an empty window.
        self.assertEqual(svc.db.count_stale_telemetry("ed-svc", svc.edition_gate.get_edition("ed-svc").fingerprint), 0)
        self.assertEqual(svc.evaluate_canary("ed-svc").telemetry.sample_count, 0)


class TestPromotionHandover(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = LexiconDatabase(Path(self._tmp.name) / "promo.sqlite3")
        self.gate = EditionGateService(self.db)
        self.base = self.gate.publish_edition(
            "ed-base", "active", "2026-01-01T00:00:00Z", "2027-01-01T00:00:00Z", 1.0,
            [{"alias_code": "180205", "target_code": "6205-2RS", "brand": "GB_OLD", "weight": 0.96}],
            expected_lock_version=0,
        )
        self.canary = self.gate.publish_edition(
            "ed-can", "canary", "2026-03-01T00:00:00Z", "2026-04-01T00:00:00Z", 0.4,
            [{"alias_code": "180205", "target_code": "6205-2RS-C3", "brand": "GB_OLD", "weight": 0.97}],
            expected_lock_version=0,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_promotion_leaves_no_dual_active_window(self) -> None:
        result = self.gate.promote_canary(self.canary.edition_id, self.canary.lock_version)
        self.assertEqual(result.promoted_edition.status, "active")
        self.assertEqual(result.promoted_edition.canary_ratio, 1.0)
        self.assertEqual(result.retired_baseline_ids, ("ed-base",))
        actives = [e for e in self.gate.list_editions() if e.status == "active"]
        # Only the promoted canary remains active; no overlapping active windows exist.
        self.assertEqual([e.edition_id for e in actives], ["ed-can"])
        self.assertFalse(any(e.edition_id == "ed-base" and e.status == "active" for e in self.gate.list_editions()))

    def test_stale_promotion_keeps_baseline_serving(self) -> None:
        with self.assertRaises(OptimisticLockError):
            self.gate.promote_canary(self.canary.edition_id, expected_lock_version=99)
        # Nothing switched: canary still canary, baseline still active and routing.
        self.assertEqual(self.gate.get_edition("ed-can").status, "canary")
        self.assertEqual(self.gate.get_edition("ed-base").status, "active")
        route = self.gate.route_query("t-alpha", "q-1", evaluated_at="2026-03-15T00:00:00Z")
        self.assertIn(route.lane, {"active", "active_control", "canary"})
        route_base = self.gate.route_query("t-alpha", "q-2", evaluated_at="2026-03-15T00:00:00Z")
        self.assertIn(route_base.selected_edition.edition_id, {"ed-base", "ed-can"})

    def test_promotion_requires_canary_status(self) -> None:
        with self.assertRaises(EditionValidationError):
            self.gate.promote_canary("ed-base", self.base.lock_version)

    def test_promotion_adopts_retired_baseline_window(self) -> None:
        """Narrower canary taking over a broad baseline must cover its whole window, no gap."""
        result = self.gate.promote_canary(self.canary.edition_id, self.canary.lock_version)
        self.assertEqual(result.promoted_edition.window.start_iso, "2026-01-01T00:00:00Z")
        self.assertEqual(result.promoted_edition.window.end_iso, "2027-01-01T00:00:00Z")
        # Both outside-canary windows now route to the promoted edition instead of failing.
        self.assertEqual(
            self.gate.route_query("t", "q-jun", evaluated_at="2026-06-15T00:00:00Z").selected_edition.edition_id,
            "ed-can",
        )
        self.assertEqual(
            self.gate.route_query("t", "q-sep", evaluated_at="2026-09-15T00:00:00Z").selected_edition.edition_id,
            "ed-can",
        )

    def test_promoted_edition_serves_full_traffic_and_routes_accept(self) -> None:
        result = self.gate.promote_canary(self.canary.edition_id, self.canary.lock_version)
        after = self.gate.route_query("t-alpha", "q-post", evaluated_at="2026-03-15T00:00:00Z")
        self.assertEqual(after.selected_edition.edition_id, "ed-can")
        self.assertEqual(after.lane, "active")
        self.assertEqual(after.selected_edition.fingerprint, result.promoted_edition.fingerprint)


class TestPromotionAcceptanceThroughEntryPoints(unittest.TestCase):
    """Acceptance via the existing rewrite and version entry points (service + HTTP dispatch)."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(__file__).resolve().parents[1]
        self.svc = QueryLedgerService(
            db_path=Path(self._tmp.name) / "accept.sqlite3",
            policy_path=root / "configs" / "lexicon_policy.json",
        )
        self.svc.seed_editions(root / "sample_data" / "bearing_editions.json")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_canary_rewrite_then_promote_then_rewrite_accepts_without_dual_active(self) -> None:
        before = self.svc.execute_rewrite("180205 电机轴承", "t-alpha", "q-pre", timestamp="2026-03-15T09:00:00Z")
        self.assertEqual(before.edition_id, "ed-2026-01-base")

        canary = self.svc.publish_edition(
            "ed-promote", "canary", "2026-03-01T00:00:00Z", "2026-04-01T00:00:00Z", 1.0,
            [{"alias_code": "180205", "target_code": "6205-2RS-C3", "brand": "GB_OLD", "weight": 0.98}],
            expected_lock_version=0,
        )
        during = self.svc.execute_rewrite("180205 电机轴承", "t-alpha", "q-during", timestamp="2026-03-15T09:05:00Z")
        self.assertEqual(during.edition_id, "ed-promote")
        self.assertEqual(during.top_canonical, "6205-2RS-C3")

        promotion = self.svc.promote_canary(canary.edition_id, canary.lock_version)
        self.assertEqual(promotion.promoted_edition.status, "active")

        after = self.svc.execute_rewrite("180205 电机轴承", "t-alpha", "q-post", timestamp="2026-03-15T09:10:00Z")
        self.assertEqual(after.edition_id, "ed-promote")
        self.assertEqual(after.route_lane, "active")
        self.assertEqual(after.top_canonical, "6205-2RS-C3")
        self.assertTrue(self.svc.verify_ledger().ok)
        actives = [e for e in self.svc.edition_gate.list_editions() if e.status == "active"]
        self.assertEqual([e.edition_id for e in actives], ["ed-promote"])

    def test_live_canary_rewrites_auto_trigger_breaker(self) -> None:
        """Search rewrites must feed the fuse: a breach observed on live traffic rolls back automatically."""
        canary = self.svc.publish_edition(
            "ed-auto", "canary", "2026-03-01T00:00:00Z", "2026-04-01T00:00:00Z", 1.0,
            [{"alias_code": "180205", "target_code": "6205-2RS-C3", "brand": "GB_OLD", "weight": 0.98}],
            expected_lock_version=0,
        )
        # Steer all live traffic to the canary via the routing override, then inject breaches.
        for idx in range(4):
            self.svc.execute_rewrite(
                "180205 电机轴承", "t-live", f"q-auto-{idx}", timestamp="2026-03-15T09:00:00Z",
                force_edition_id=canary.edition_id,
            )
        for idx in range(6):
            self.svc.db.record_telemetry(
                canary.edition_id, f"anom-{idx}", is_ood=True, has_error=False,
                calibrated_confidence=0.1, edition_fingerprint=canary.fingerprint,
            )
        # The next live rewrite both serves and evaluates the fuse in one call.
        trigger = self.svc.execute_rewrite(
            "180205 备件", "t-live", "q-auto-trigger", timestamp="2026-03-15T09:01:00Z",
            force_edition_id=canary.edition_id,
        )
        self.assertEqual(trigger.edition_id, canary.edition_id)
        self.assertEqual(self.svc.edition_gate.get_edition(canary.edition_id).status, "rolled_back")
        # Future traffic falls back to the in-window baseline, not a future edition.
        restored = self.svc.execute_rewrite("180205 备件", "t-live", "q-auto-restored", timestamp="2026-03-15T09:02:00Z")
        self.assertEqual(restored.edition_id, "ed-2026-01-base")
        self.assertTrue(self.svc.verify_ledger().ok)

    def test_http_promote_endpoint_and_stale_switch_keeps_baseline(self) -> None:
        from bearing_query_hub.server import dispatch_request

        canary = self.svc.publish_edition(
            "ed-http-canary", "canary", "2026-03-01T00:00:00Z", "2026-04-01T00:00:00Z", 0.5,
            [{"alias_code": "180205", "target_code": "6205-2RS-C3", "brand": "GB_OLD", "weight": 0.98}],
            expected_lock_version=0,
        )
        # Stale handover: rejected, baseline still in force, canary still canary.
        status, body = dispatch_request(
            self.svc, "POST", "/api/editions/promote",
            body={"edition_id": "ed-http-canary", "expected_lock_version": 99},
        )
        self.assertEqual(status, 409)
        self.assertEqual(body["error"], "OptimisticLockError")
        self.assertEqual(self.svc.edition_gate.get_edition("ed-http-canary").status, "canary")
        self.assertEqual(self.svc.edition_gate.get_edition("ed-2026-01-base").status, "active")

        # Valid handover succeeds and is served by the same rewrite endpoint.
        status, body = dispatch_request(
            self.svc, "POST", "/api/editions/promote",
            body={"edition_id": "ed-http-canary", "expected_lock_version": canary.lock_version},
        )
        self.assertEqual(status, 200)
        self.assertEqual(body["promotion"]["promoted_edition"]["status"], "active")
        status, rewritten = dispatch_request(
            self.svc, "POST", "/api/rewrite",
            body={"raw_query": "180205 备件", "tenant_id": "t-http", "query_id": "q-http-post", "timestamp": "2026-03-15T09:00:00Z"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(rewritten["receipt"]["edition_id"], "ed-http-canary")


if __name__ == "__main__":
    unittest.main()
