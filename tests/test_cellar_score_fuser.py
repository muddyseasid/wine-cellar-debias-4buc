"""Unit tests for M3 cellar_score_fuser (TRAP-43 scale invariance, TRAP-50 fallback, TRAP-54 cache)."""

from __future__ import annotations

import unittest

from wine_cellar_recall.cellar_score_fuser import CellarScoreFuserService, FusionConfig
from wine_cellar_recall.stock_freeze_sync.contracts import FreezeStateToken
from wine_cellar_recall.terroir_vec_recall.contracts import TerroirScoredHit
from wine_cellar_recall.vintage_lex_recall.contracts import LexScoredHit


def _build_channel_hits(lex_scale: float = 1.0, lex_shift: float = 0.0) -> tuple[list[LexScoredHit], list[TerroirScoredHit]]:
    # LOT-1 leads lexical slightly, LOT-2 dominates terroir strongly.
    lex_hits = [
        LexScoredHit("LOT-1", "Wine One", 2016, "Pauillac", "BORDEAUX_VAULT_B", 10.0 * lex_scale + lex_shift, 0.5, 0.7, ("pauillac",), 0.90),
        LexScoredHit("LOT-2", "Wine Two", 2018, "Burgundy", "BURGUNDY_VAULT_A", 9.0 * lex_scale + lex_shift, 0.3, 0.65, ("burgundy",), 0.95),
        LexScoredHit("LOT-3", "Wine Three", 2012, "Champagne", "CHAMPAGNE_CHILL_C", 4.0 * lex_scale + lex_shift, 0.2, 0.4, ("champagne",), 0.85),
    ]
    vec_hits = [
        TerroirScoredHit("LOT-2", "Wine Two", "Burgundy", "BURGUNDY_VAULT_A", 0.98, 0.98, ("minerality",), 0.95),
        TerroirScoredHit("LOT-3", "Wine Three", "Champagne", "CHAMPAGNE_CHILL_C", 0.60, 0.60, ("citrus",), 0.85),
        TerroirScoredHit("LOT-1", "Wine One", "Pauillac", "BORDEAUX_VAULT_B", 0.10, 0.10, ("tannin",), 0.90),
    ]
    return lex_hits, vec_hits


class TestCellarScoreFuser(unittest.TestCase):
    def test_trap_43_heterogeneous_scale_invariance(self) -> None:
        """TRAP-43: Rescaling lexical channel by 1000x + 500 must yield identical fused ranking & scores."""
        fuser = CellarScoreFuserService(FusionConfig())
        token = FreezeStateToken("primary", 1, "hash-v1")

        lex_a, vec_a = _build_channel_hits(lex_scale=1.0, lex_shift=0.0)
        lex_b, vec_b = _build_channel_hits(lex_scale=1000.0, lex_shift=500.0)

        res_a = fuser.fuse("Q-SCALE-A", lex_a, vec_a, token, use_cache=False)
        res_b = fuser.fuse("Q-SCALE-B", lex_b, vec_b, token, use_cache=False)

        ids_a = [c.lot_id for c in res_a.candidates]
        ids_b = [c.lot_id for c in res_b.candidates]
        self.assertEqual(ids_a, ids_b)
        for ca, cb in zip(res_a.candidates, res_b.candidates):
            self.assertAlmostEqual(ca.fused_score, cb.fused_score, places=9)

    def test_trap_43_anti_naive_counterexample_linear_breaks_on_scale_shift(self) -> None:
        """Anti-naive check: naive linear combiner flips winner under channel rescaling while M3 does not."""
        fuser = CellarScoreFuserService(
            FusionConfig(lexical_weight=0.5, terroir_weight=0.5, provenance_weight=0.0)
        )
        token = FreezeStateToken("primary", 1, "hash-v1")

        # Baseline where lexical is compressed to [0, 0.2] vs terroir [0, 1.0]: naive picks LOT-2.
        lex_small, vec_base = _build_channel_hits(lex_scale=0.02, lex_shift=0.0)
        # Rescaled lexical [0, 200] vs terroir [0, 1.0]: naive flips to LOT-1 because lexical dominates!
        lex_huge, _ = _build_channel_hits(lex_scale=20.0, lex_shift=0.0)

        naive_small = fuser.compare_with_naive_linear(lex_small, vec_base)
        naive_huge = fuser.compare_with_naive_linear(lex_huge, vec_base)
        self.assertNotEqual(naive_small[0][0], naive_huge[0][0])

        robust_small = fuser.fuse("Q-S", lex_small, vec_base, token, use_cache=False)
        robust_huge = fuser.fuse("Q-H", lex_huge, vec_base, token, use_cache=False)
        self.assertEqual(
            [c.lot_id for c in robust_small.candidates],
            [c.lot_id for c in robust_huge.candidates],
        )

    def test_trap_50_empty_channel_fallback_protection(self) -> None:
        """TRAP-50: Both empty channels and single empty channel degrade cleanly without ZeroDivisionError."""
        fuser = CellarScoreFuserService()
        token = FreezeStateToken("primary", 1, "hash-v1")

        empty_res = fuser.fuse("Q-EMPTY", [], [], token, use_cache=False)
        self.assertEqual(empty_res.fallback_mode, "EMPTY_ALL_CHANNELS")
        self.assertEqual(empty_res.candidates, ())
        self.assertEqual(empty_res.active_channels, ())

        _, vec_hits = _build_channel_hits()
        partial_res = fuser.fuse("Q-PARTIAL", [], vec_hits, token, use_cache=False)
        self.assertEqual(partial_res.fallback_mode, "PARTIAL_CHANNEL_FALLBACK")
        self.assertEqual(len(partial_res.candidates), 3)
        self.assertNotIn("lexical", partial_res.active_channels)
        self.assertAlmostEqual(sum(partial_res.effective_weights.values()), 1.0, places=9)

    def test_trap_50_all_nonfinite_hits_dropped_cleanly(self) -> None:
        fuser = CellarScoreFuserService()
        token = FreezeStateToken("primary", 1, "hash-v1")
        bad_lex = [
            LexScoredHit("BAD-1", "Bad", 2015, "App", "Z1", float("nan"), 0.0, 0.0, (), 0.5),
            LexScoredHit("BAD-2", "Bad2", 2015, "App", "Z1", float("inf"), 0.0, 0.0, (), 0.5),
        ]
        res = fuser.fuse("Q-NAN-ALL", bad_lex, [], token, use_cache=False)
        self.assertEqual(res.fallback_mode, "EMPTY_ALL_CHANNELS")
        self.assertEqual(res.dropped_nonfinite_hits, 2)

    def test_trap_54_cache_hit_and_invalidation_on_freeze_token_drift(self) -> None:
        """TRAP-54: Cache serves hits under same token and evicts immediately when freeze version/hash changes."""
        fuser = CellarScoreFuserService()
        lex_hits, vec_hits = _build_channel_hits()
        tok_v1 = FreezeStateToken("primary", 1, "sha256-aaa")
        tok_v2 = FreezeStateToken("primary", 2, "sha256-bbb")

        r1 = fuser.fuse("Q-CACHE", lex_hits, vec_hits, tok_v1, use_cache=True)
        r2 = fuser.fuse("Q-CACHE", lex_hits, vec_hits, tok_v1, use_cache=True)
        self.assertFalse(r1.cache_hit)
        self.assertTrue(r2.cache_hit)

        r3 = fuser.fuse("Q-CACHE", lex_hits, vec_hits, tok_v2, use_cache=True)
        self.assertFalse(r3.cache_hit)
        self.assertEqual(r3.freeze_version, 2)
        self.assertEqual(r3.policy_hash, "sha256-bbb")
        stats = fuser.cache_stats()
        self.assertEqual(stats.hits, 1)
        self.assertEqual(stats.invalidations, 1)

    def test_tied_raw_scores_receive_identical_quantiles(self) -> None:
        fuser = CellarScoreFuserService()
        token = FreezeStateToken("primary", 1, "hash-v1")
        tied_lex = [
            LexScoredHit("T1", "Tie 1", 2016, "App", "Z1", 8.0, 0.5, 0.6, (), 0.8),
            LexScoredHit("T2", "Tie 2", 2016, "App", "Z1", 8.0, 0.5, 0.6, (), 0.8),
        ]
        res = fuser.fuse("Q-TIE", tied_lex, [], token, use_cache=False)
        self.assertAlmostEqual(res.candidates[0].lexical_quantile, res.candidates[1].lexical_quantile, places=9)
        self.assertAlmostEqual(res.candidates[0].fused_score, res.candidates[1].fused_score, places=9)

    def test_invalid_fusion_blend_config_raises(self) -> None:
        with self.assertRaises(ValueError):
            FusionConfig.from_dict({"rrf_blend": 0.0, "quantile_blend": 0.0})


if __name__ == "__main__":
    unittest.main()
