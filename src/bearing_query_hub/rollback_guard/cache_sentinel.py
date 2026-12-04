"""Version+config hash cache sentinel (TRAP-54) and canary anomaly rollback logic."""

from __future__ import annotations

import hashlib
import math
import time
from typing import Any

from .contracts import CacheLookupResult, TelemetrySnapshot


def build_rewrite_cache_key(normalized_query: str, edition_id: str) -> str:
    """Build deterministic primary key for rewrite cache scoped to query and edition slot."""
    raw = f"{edition_id.strip()}::{normalized_query.strip()}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:32]


def validate_cache_record(
    cache_key: str,
    record: dict[str, Any] | None,
    expected_fingerprint: str,
    expected_config_hash: str,
    now_epoch: int | None = None,
) -> CacheLookupResult:
    """Validate cached rewrite entry against active edition fingerprint, config hash, and TTL (TRAP-54)."""
    if record is None:
        return CacheLookupResult(
            hit=False,
            status="MISS",
            cache_key=cache_key,
            expected_fingerprint=expected_fingerprint,
            expected_config_hash=expected_config_hash,
        )

    stored_fp = str(record.get("edition_fingerprint", ""))
    stored_cfg = str(record.get("config_hash", ""))
    expires_at = int(record.get("expires_at", 0))
    now_ts = int(time.time()) if now_epoch is None else int(now_epoch)

    if stored_fp != expected_fingerprint:
        return CacheLookupResult(
            hit=False,
            status="STALE_EDITION_FINGERPRINT",
            cache_key=cache_key,
            expected_fingerprint=expected_fingerprint,
            expected_config_hash=expected_config_hash,
            stored_fingerprint=stored_fp,
            stored_config_hash=stored_cfg,
        )

    if stored_cfg != expected_config_hash:
        return CacheLookupResult(
            hit=False,
            status="STALE_CONFIG_HASH",
            cache_key=cache_key,
            expected_fingerprint=expected_fingerprint,
            expected_config_hash=expected_config_hash,
            stored_fingerprint=stored_fp,
            stored_config_hash=stored_cfg,
        )

    if now_ts >= expires_at:
        return CacheLookupResult(
            hit=False,
            status="EXPIRED",
            cache_key=cache_key,
            expected_fingerprint=expected_fingerprint,
            expected_config_hash=expected_config_hash,
            stored_fingerprint=stored_fp,
            stored_config_hash=stored_cfg,
        )

    return CacheLookupResult(
        hit=True,
        status="HIT",
        cache_key=cache_key,
        expected_fingerprint=expected_fingerprint,
        expected_config_hash=expected_config_hash,
        stored_fingerprint=stored_fp,
        stored_config_hash=stored_cfg,
        payload=dict(record.get("payload", {})),
    )


def summarize_telemetry(
    edition_id: str,
    events: list[dict[str, Any]],
    edition_fingerprint: str = "",
    stale_sample_count: int = 0,
) -> TelemetrySnapshot:
    """Aggregate only same-revision telemetry so a re-fingerprinted draft cannot inherit old evidence."""
    # Defense in depth: even if a caller passes a mixed list, drop rows bound to another revision.
    usable = [
        e
        for e in events
        if edition_fingerprint == "" or str(e.get("edition_fingerprint", edition_fingerprint)) == edition_fingerprint
    ]
    total = len(usable)
    if total == 0:
        return TelemetrySnapshot(
            edition_id=edition_id,
            sample_count=0,
            ood_count=0,
            error_count=0,
            ood_rate=0.0,
            error_rate=0.0,
            avg_confidence=0.0,
            edition_fingerprint=edition_fingerprint,
            stale_sample_count=stale_sample_count,
        )
    ood_count = sum(1 for e in usable if bool(e.get("is_ood")))
    error_count = sum(1 for e in usable if bool(e.get("has_error")))
    avg_conf = sum(float(e.get("calibrated_confidence", 0.0)) for e in usable) / total
    return TelemetrySnapshot(
        edition_id=edition_id,
        sample_count=total,
        ood_count=ood_count,
        error_count=error_count,
        ood_rate=ood_count / total,
        error_rate=error_count / total,
        avg_confidence=avg_conf,
        edition_fingerprint=edition_fingerprint,
        stale_sample_count=stale_sample_count,
    )


def posterior_breach_probability(failures: int, total: int, threshold: float) -> float:
    """Return P(true rate > threshold) under a Jeffreys Beta(x+1/2, n-x+1/2) posterior.

    This turns a tiny canary sample into a probability instead of a raw point estimate:
    a 2-of-4 failure streak is not enough on its own to justify an automatic rollback,
    while a sustained breach over a real sample converges to ~1.0. Integration is done in
    log space on a fine grid so it stays finite and stable for large n.
    """
    if total <= 0:
        return 0.0
    x = max(0, min(int(failures), int(total)))
    n = int(total)
    a = x + 0.5
    b = n - x + 0.5
    limit = min(1.0, max(1e-9, float(threshold)))
    if limit >= 1.0:
        return 0.0
    # log-pdf of Beta(a, b) on a uniform grid, with normalisation folded out via a common shift.
    steps = 8192
    shift = None
    terms: list[tuple[float, float]] = []
    for idx in range(steps + 1):
        t = (idx + 0.5) / (steps + 1)
        log_density = (a - 1.0) * math.log(t) + (b - 1.0) * math.log1p(-t)
        if shift is None or log_density > shift:
            shift = log_density
        terms.append((t, log_density))
    if shift is None:
        return 0.0
    weight_total = 0.0
    weight_above = 0.0
    step = 1.0 / (steps + 1)
    for t, log_density in terms:
        weight = math.exp(log_density - shift) * step
        weight_total += weight
        if t > limit:
            weight_above += weight
    if weight_total <= 0.0:
        return 0.0
    probability = weight_above / weight_total
    return min(1.0, max(0.0, probability))


def should_trigger_rollback(
    snapshot: TelemetrySnapshot,
    min_sample_window: int,
    max_ood_rate: float,
    max_error_rate: float,
    breach_probability_threshold: float | None = None,
) -> tuple[bool, str]:
    """Decide whether a canary edition breached OOD or error budget thresholds.

    Two guards combine to avoid both premature and delayed rollbacks:
    * Below ``min_sample_window`` there is never enough evidence to auto-rollback.
    * At or above it, a raw rate must exceed the budget. When a probability threshold is
      supplied, the posterior probability that the true rate exceeds the budget must also
      reach it, so a marginal overrun on a handful of samples does not trigger a false
      rollback while a sustained breach across a real sample does.
    """
    if snapshot.sample_count < min_sample_window:
        return False, f"insufficient_samples_{snapshot.sample_count}_lt_{min_sample_window}"
    verdicts: dict[str, bool] = {}
    details: list[str] = []
    for label, failures, rate, budget in (
        ("ood", snapshot.ood_count, snapshot.ood_rate, max_ood_rate),
        ("error", snapshot.error_count, snapshot.error_rate, max_error_rate),
    ):
        if rate <= budget:
            verdicts[label] = False
            continue
        if breach_probability_threshold is None:
            verdicts[label] = True
            details.append(f"{label}_rate_{rate:.2f}_gt_{budget:.2f}")
            continue
        probability = posterior_breach_probability(failures, snapshot.sample_count, budget)
        confirmed = probability >= breach_probability_threshold
        verdicts[label] = confirmed
        suffix = "confirmed" if confirmed else f"below_p_threshold_{breach_probability_threshold:.2f}"
        details.append(f"{label}_rate_{rate:.2f}_gt_{budget:.2f}_p_{probability:.2f}_{suffix}")
    if verdicts.get("ood") or verdicts.get("error"):
        confirmed_details = [d for d in details if d.endswith("_confirmed")]
        return True, ";".join(confirmed_details or details)
    if details:
        return False, ";".join(details)
    return False, "healthy_within_guardrails"
