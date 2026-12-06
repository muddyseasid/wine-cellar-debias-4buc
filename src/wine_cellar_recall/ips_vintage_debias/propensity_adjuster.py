"""Clipped IPS and Self-Normalized IPS (SNIPS) position debiasing engine.

Defenses implemented here:

* TRAP-58 (sample-size shrinkage): the per-lot debias blend weight is shrunk
  toward the fused score when the lot's own impression count is low, so a couple
  of clicks on a tiny-sample lot cannot swing the final ranking. The raw IPS
  weights used for the Kish ESS monitor are never modified.
* TRAP-59 (cold-start floor): zero-exposure lots receive a neutral engagement
  prior instead of an extreme low initial value, and a hard post-sort floor
  guarantees they are never ranked behind an old lot whose observed feedback is
  poor.
* TRAP-60 (cellar diversification): when multiple cellar zones are shippable the
  final ranking interleaves zones so one cellar cannot monopolize the batch;
  every emitted offer carries its final rank and cellar zone for the M7 ledger.
"""

from __future__ import annotations

import math
from typing import Mapping

from wine_cellar_recall.ips_vintage_debias.contracts import (
    DebiasedWineOffer,
    ExposureLogRecord,
    IpsDebiasConfig,
    IpsDebiasReport,
)
from wine_cellar_recall.thermal_ship_guard.contracts import ThermalGuardReport


def examination_propensity(
    avg_display_rank: float,
    decay_eta: float,
    min_propensity: float,
) -> float:
    """Compute bounded position examination probability P(E=1 | rank) = max(p_min, k^-eta)."""
    if not math.isfinite(avg_display_rank) or avg_display_rank <= 0.0:
        return min_propensity
    clamped_rank = max(1.0, float(avg_display_rank))
    raw_prop = clamped_rank ** (-decay_eta)
    if not math.isfinite(raw_prop):
        return min_propensity
    return max(min_propensity, min(1.0, raw_prop))


def compute_clipped_weight(propensity: float, max_weight_cap: float) -> tuple[float, bool]:
    """Invert propensity with hard upper cap to control deep-rank variance."""
    safe_p = max(1e-9, min(1.0, propensity))
    raw_weight = 1.0 / safe_p
    if raw_weight > max_weight_cap:
        return max_weight_cap, True
    return raw_weight, False


def observed_sommelier_feedback(record: ExposureLogRecord | None) -> float:
    """Estimate smoothed engagement rate from impressions, clicks, and bottle orders."""
    if record is None or record.impressions <= 0:
        return 0.05
    weighted_hits = float(max(0, record.clicks)) + 1.5 * float(max(0, record.orders))
    # Empirical Bayes prior smoothing avoids zeroing out newly cellared vintages.
    rate = (weighted_hits + 0.5) / (float(record.impressions) + 10.0)
    return max(0.0, min(1.0, rate))


def is_cold_start_record(record: ExposureLogRecord | None) -> bool:
    """A lot is cold-start when it has no historical impressions at all."""
    return record is None or record.impressions <= 0


def sample_size_shrinkage(record: ExposureLogRecord | None, config: IpsDebiasConfig) -> float:
    """Linear shrinkage factor in [0, 1] for the debias blend weight (TRAP-58).

    Returns 1.0 once the lot reaches ``shrinkage_floor_impressions`` and a value
    in (0, 1) proportional to its own impression count below the floor. Lots with
    no impressions shrink to zero: their debias term carries no ranking signal.
    """
    if record is None or record.impressions <= 0:
        return 0.0
    floor_n = max(1, int(config.shrinkage_floor_impressions))
    return max(0.0, min(1.0, float(record.impressions) / float(floor_n)))


def kish_effective_sample_size(weights: list[float]) -> float:
    """Compute Kish ESS = (sum w)^2 / sum(w^2) to monitor IPS weight concentration."""
    if not weights:
        return 0.0
    sum_w = sum(weights)
    sum_w2 = sum(w * w for w in weights)
    if sum_w2 <= 1e-18:
        return 0.0
    return (sum_w * sum_w) / sum_w2


def _score_sort_key(item: DebiasedWineOffer) -> tuple[float, str]:
    return (-item.final_rank_score, item.lot_id)


def apply_cold_start_floor(
    offers: list[DebiasedWineOffer],
    poor_feedback_rate: float,
) -> tuple[list[DebiasedWineOffer], tuple[str, ...]]:
    """Guarantee cold-start lots never sit behind poorly-reviewed old lots (TRAP-59).

    The first poorly-reviewed old lot defines the floor boundary. Every cold-start
    lot at or behind that boundary is lifted into a protected block immediately
    ahead of it. Promotions are ordered by fused score (then lot id); the relative
    order of all remaining lots is untouched, so the floor is deterministic and
    cannot manufacture a swing among comparable lots.
    """
    poor_idx = [
        i
        for i, o in enumerate(offers)
        if (not o.is_cold_start) and o.observed_feedback_rate < poor_feedback_rate
    ]
    if not poor_idx or not any(o.is_cold_start for o in offers):
        return list(offers), ()

    floor_boundary = min(poor_idx)
    promoted = sorted(
        (o for o in offers[floor_boundary:] if o.is_cold_start),
        key=lambda o: (-o.fused_score, o.lot_id),
    )
    if not promoted:
        return list(offers), ()

    promoted_ids = {o.lot_id for o in promoted}
    prefix = list(offers[:floor_boundary])
    rest = [o for o in offers[floor_boundary:] if o.lot_id not in promoted_ids]
    rebuilt = prefix + promoted + rest

    floor_lot_ids = tuple(sorted(promoted_ids))
    adjusted = [
        DebiasedWineOffer(**{**offer.__dict__, "cold_start_floor_applied": True})
        if offer.lot_id in promoted_ids
        else offer
        for offer in rebuilt
    ]
    return adjusted, floor_lot_ids


def diversify_by_cellar(
    offers: list[DebiasedWineOffer],
    max_consecutive: int,
) -> tuple[list[DebiasedWineOffer], bool]:
    """Interleave cellar zones so one cellar cannot monopolize the batch (TRAP-60).

    Greedy stable reordering: scan the score-sorted list and defer a candidate to
    the next legal slot only when emitting it would extend a same-cellar run beyond
    ``max_consecutive`` and another cellar still has candidates left. Deferred
    candidates keep their relative score order and are appended once constraints
    relax, so score dominance is preserved everywhere the constraint allows.
    """
    if not offers or max_consecutive <= 0:
        return list(offers), False

    zone_total: dict[str, int] = {}
    for offer in offers:
        zone_total[offer.cellar_zone] = zone_total.get(offer.cellar_zone, 0) + 1
    if len(zone_total) <= 1:
        return list(offers), False

    remaining = list(offers)
    placed: list[DebiasedWineOffer] = []
    run_zone: str | None = None
    run_len = 0
    moved = False
    deferred_flags: set[str] = set()

    while remaining:
        chosen_idx = 0
        for idx, offer in enumerate(remaining):
            if offer.cellar_zone == run_zone and run_len >= max_consecutive:
                other_zones_left = any(
                    j != idx and remaining[j].cellar_zone != run_zone
                    for j in range(len(remaining))
                )
                if other_zones_left:
                    # Skip this candidate: keep scanning for another cellar zone.
                    continue
            chosen_idx = idx
            break

        if chosen_idx > 0:
            # A higher-score candidate was deferred for cellar diversity.
            moved = True
            deferred_flags.add(remaining[chosen_idx].lot_id)

        pick = remaining.pop(chosen_idx)
        if pick.cellar_zone == run_zone:
            run_len += 1
        else:
            run_zone = pick.cellar_zone
            run_len = 1
        placed.append(pick)

    diversified = [
        DebiasedWineOffer(
            **{**offer.__dict__, "cellar_diversified": offer.lot_id in deferred_flags}
        )
        for offer in placed
    ]
    return diversified, moved


def rerank_with_ips_debias(
    guard_report: ThermalGuardReport,
    exposure_by_lot: Mapping[str, ExposureLogRecord],
    config: IpsDebiasConfig,
    top_k: int = 8,
) -> IpsDebiasReport:
    """Re-rank thermally cleared wine lots using clipped IPS / SNIPS without resurrecting embargoes."""
    eligible = guard_report.eligible_candidates
    mode = "SNIPS_CLIPPED" if config.use_snips else "IPS_CLIPPED"
    if not eligible:
        return IpsDebiasReport(
            query_id=guard_report.query_id,
            freeze_version=guard_report.freeze_version,
            policy_hash=guard_report.policy_hash,
            ranked_offers=(),
            overflow_lot_ids=(),
            clipped_weight_count=0,
            effective_sample_size=0.0,
            mean_ips_weight=0.0,
            estimator_mode=mode,
        )

    staged: list[dict[str, object]] = []
    weights: list[float] = []
    clipped_count = 0
    cold_start_ids: list[str] = []
    shrunken_ids: list[str] = []

    for cand in eligible:
        rec = exposure_by_lot.get(cand.lot_id)
        cold = is_cold_start_record(rec)
        if cold:
            # TRAP-59: neutral prior instead of an extreme low initial value.
            obs_rate = config.cold_start_prior_rate
            cold_start_ids.append(cand.lot_id)
        else:
            obs_rate = observed_sommelier_feedback(rec)

        shrink = sample_size_shrinkage(rec, config)
        if 0.0 < shrink < 1.0:
            shrunken_ids.append(cand.lot_id)

        rank_pos = rec.avg_display_rank if rec is not None else 1.0
        prop = examination_propensity(
            avg_display_rank=rank_pos,
            decay_eta=config.decay_eta,
            min_propensity=config.min_propensity,
        )
        weight, was_clipped = compute_clipped_weight(prop, config.max_weight_cap)
        if was_clipped:
            clipped_count += 1
        weights.append(weight)
        staged.append(
            {
                "cand": cand,
                "obs_rate": obs_rate,
                "prop": prop,
                "weight": weight,
                "was_clipped": was_clipped,
                "cold": cold,
                "shrink": shrink,
            }
        )

    mean_weight = sum(weights) / len(weights)
    ess = kish_effective_sample_size(weights)

    offers: list[DebiasedWineOffer] = []
    for entry in staged:
        cand = entry["cand"]
        obs_rate = float(entry["obs_rate"])
        prop = float(entry["prop"])
        weight = float(entry["weight"])
        shrink = float(entry["shrink"])
        cold = bool(entry["cold"])

        if config.use_snips and mean_weight > 1e-12:
            raw_debiased = (weight * obs_rate) / mean_weight
        else:
            raw_debiased = weight * obs_rate
        # Smooth saturation into [0, 1) so debias adjustment stays commensurate with fused score.
        bounded_debiased = raw_debiased / (1.0 + raw_debiased)

        # TRAP-58: shrink the debias blend weight per lot; cold-start lots shrink
        # all the way to zero so the fused score alone decides their position.
        effective_alpha = config.blend_alpha * shrink
        final_score = (
            (1.0 - effective_alpha) * cand.fused_score
            + effective_alpha * bounded_debiased
        )
        offers.append(
            DebiasedWineOffer(
                lot_id=cand.lot_id,
                wine_name=cand.wine_name,
                appellation=cand.appellation,
                cellar_zone=cand.cellar_zone,
                dispatch_mode=cand.dispatch_mode,
                fused_score=cand.fused_score,
                observed_feedback_rate=obs_rate,
                propensity_score=prop,
                ips_weight=weight,
                weight_clipped=bool(entry["was_clipped"]),
                debiased_feedback=bounded_debiased,
                final_rank_score=final_score,
                final_rank=0,
                sample_shrinkage=shrink,
                effective_blend_alpha=effective_alpha,
                is_cold_start=cold,
            )
        )

    # Score-dominant base ordering.
    offers.sort(key=_score_sort_key)

    # TRAP-59: hard cold-start floor against poorly-reviewed old lots. The floor
    # returns its own protected ordering, which must survive into diversification.
    offers, floor_ids = apply_cold_start_floor(offers, config.poor_feedback_rate)

    # TRAP-60: cellar-zone diversification across the whole eligible pool.
    diversified_offers, diversified = diversify_by_cellar(
        offers, config.max_consecutive_same_cellar
    )

    # Stamp 1-based final ranks before the Top-K cut so the ledger shows full order.
    ranked: list[DebiasedWineOffer] = []
    for idx, offer in enumerate(diversified_offers, start=1):
        ranked.append(
            DebiasedWineOffer(**{**offer.__dict__, "final_rank": idx})
        )

    cutoff = max(1, int(top_k))
    kept = tuple(ranked[:cutoff])
    overflow = tuple(item.lot_id for item in ranked[cutoff:])

    zone_counts: dict[str, int] = {}
    for offer in ranked:
        zone_counts[offer.cellar_zone] = zone_counts.get(offer.cellar_zone, 0) + 1

    return IpsDebiasReport(
        query_id=guard_report.query_id,
        freeze_version=guard_report.freeze_version,
        policy_hash=guard_report.policy_hash,
        ranked_offers=kept,
        overflow_lot_ids=overflow,
        clipped_weight_count=clipped_count,
        effective_sample_size=ess,
        mean_ips_weight=mean_weight,
        estimator_mode=mode,
        cold_start_lot_ids=tuple(sorted(cold_start_ids)),
        floor_protected_lot_ids=floor_ids,
        shrunken_lot_ids=tuple(sorted(shrunken_ids)),
        cellar_zone_counts=dict(sorted(zone_counts.items())),
        distinct_cellar_zone_count=len(zone_counts),
        diversified=diversified,
        all_ranked_offers=tuple(ranked),
    )
