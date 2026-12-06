"""Clipped IPS and Self-Normalized IPS (SNIPS) position debiasing engine."""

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


def kish_effective_sample_size(weights: list[float]) -> float:
    """Compute Kish ESS = (sum w)^2 / sum(w^2) to monitor IPS weight concentration."""
    if not weights:
        return 0.0
    sum_w = sum(weights)
    sum_w2 = sum(w * w for w in weights)
    if sum_w2 <= 1e-18:
        return 0.0
    return (sum_w * sum_w) / sum_w2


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

    staged: list[tuple[object, float, float, float, bool]] = []
    weights: list[float] = []
    clipped_count = 0

    for cand in eligible:
        rec = exposure_by_lot.get(cand.lot_id)
        obs_rate = observed_sommelier_feedback(rec)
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
        staged.append((cand, obs_rate, prop, weight, was_clipped))

    mean_weight = sum(weights) / len(weights)
    ess = kish_effective_sample_size(weights)

    offers: list[DebiasedWineOffer] = []
    for cand, obs_rate, prop, weight, was_clipped in staged:
        if config.use_snips and mean_weight > 1e-12:
            raw_debiased = (weight * obs_rate) / mean_weight
        else:
            raw_debiased = weight * obs_rate
        # Smooth saturation into [0, 1) so debias adjustment stays commensurate with fused score.
        bounded_debiased = raw_debiased / (1.0 + raw_debiased)
        final_score = (1.0 - config.blend_alpha) * cand.fused_score + config.blend_alpha * bounded_debiased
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
                weight_clipped=was_clipped,
                debiased_feedback=bounded_debiased,
                final_rank_score=final_score,
            )
        )

    offers.sort(key=lambda item: (-item.final_rank_score, item.lot_id))
    cutoff = max(1, int(top_k))
    kept = tuple(offers[:cutoff])
    overflow = tuple(item.lot_id for item in offers[cutoff:])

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
    )
