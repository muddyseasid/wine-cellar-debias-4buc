"""Unit tests for M2 terroir_vec_recall (Welford standardization and TRAP-32)."""

from __future__ import annotations

import math
import unittest

from wine_cellar_recall.terroir_vec_recall import (
    AromaVectorProfile,
    TerroirQuery,
    TerroirVecRecallService,
)
from wine_cellar_recall.terroir_vec_recall.aroma_index import (
    WelfordAxisAccumulator,
    safe_cosine_similarity,
)


def _sample_profiles() -> list[AromaVectorProfile]:
    return [
        AromaVectorProfile(
            lot_id="V-RED-BDX",
            wine_name="Pauillac Cabernet",
            appellation="Pauillac",
            cellar_zone="BORDEAUX_VAULT_B",
            features={"acidity": 0.7, "tannin": 0.95, "minerality": 0.7, "citrus": 0.5, "dark_fruit": 0.95},
        ),
        AromaVectorProfile(
            lot_id="V-WHITE-CHP",
            wine_name="Blanc de Blancs",
            appellation="Champagne",
            cellar_zone="CHAMPAGNE_CHILL_C",
            features={"acidity": 0.98, "tannin": 0.08, "minerality": 0.96, "citrus": 0.5, "dark_fruit": 0.05},
        ),
        AromaVectorProfile(
            lot_id="V-PINOT-BUR",
            wine_name="Gevrey Pinot",
            appellation="Burgundy",
            cellar_zone="BURGUNDY_VAULT_A",
            features={"acidity": 0.86, "tannin": 0.62, "minerality": 0.85, "citrus": 0.5, "dark_fruit": 0.42},
        ),
    ]


class TestTerroirVecRecall(unittest.TestCase):
    def test_trap_32_welford_zero_variance_guard(self) -> None:
        """TRAP-32: Constant feature column (zero variance) must standardize to 0.0 without NaN."""
        dims = ("acidity", "tannin", "minerality", "citrus", "dark_fruit")
        svc = TerroirVecRecallService(_sample_profiles(), dimensions=dims)
        res = svc.recall(
            TerroirQuery(
                query_id="Q-ZVAR",
                target_vector={"acidity": 0.96, "tannin": 0.10, "minerality": 0.95, "citrus": 0.5, "dark_fruit": 0.06},
                top_k=3,
            )
        )
        self.assertIn("citrus", res.zero_variance_axes)
        self.assertEqual(res.hits[0].lot_id, "V-WHITE-CHP")
        for hit in res.hits:
            self.assertTrue(math.isfinite(hit.cosine_similarity))
            self.assertGreaterEqual(hit.cosine_similarity, -1.0)
            self.assertLessEqual(hit.cosine_similarity, 1.0)

    def test_trap_32_welford_large_offset_precision(self) -> None:
        """TRAP-32: Welford avoids catastrophic cancellation on huge-mean tiny-spread features."""
        base = 1e9
        samples = [base + 1.0, base + 2.0, base + 3.0, base + 4.0]
        acc = WelfordAxisAccumulator("offset_axis")
        for val in samples:
            acc.update(val)
        stats = acc.finalize()
        self.assertAlmostEqual(stats.mean, base + 2.5, places=6)
        self.assertAlmostEqual(stats.variance, 1.25, places=6)
        self.assertFalse(stats.zero_variance_guarded)

    def test_zero_norm_cosine_returns_zero_without_error(self) -> None:
        self.assertEqual(safe_cosine_similarity([0.0, 0.0, 0.0], [1.0, 2.0, 3.0]), 0.0)
        self.assertEqual(safe_cosine_similarity([1.0, 2.0], [0.0, 0.0]), 0.0)
        self.assertEqual(safe_cosine_similarity([], []), 0.0)

    def test_all_constant_corpus_emits_zero_norm_query_gracefully(self) -> None:
        dims = ("acidity", "tannin")
        const_profiles = [
            AromaVectorProfile("C1", "Wine 1", "App", "Z1", {"acidity": 0.5, "tannin": 0.5}),
            AromaVectorProfile("C2", "Wine 2", "App", "Z1", {"acidity": 0.5, "tannin": 0.5}),
        ]
        svc = TerroirVecRecallService(const_profiles, dimensions=dims)
        res = svc.recall(TerroirQuery(query_id="Q-CONST", target_vector={"acidity": 0.5, "tannin": 0.5}))
        self.assertTrue(res.query_zero_norm)
        self.assertEqual(set(res.zero_variance_axes), {"acidity", "tannin"})
        self.assertEqual(len(res.hits), 2)
        self.assertTrue(all(h.cosine_similarity == 0.0 for h in res.hits))

    def test_nonfinite_feature_values_are_sanitized(self) -> None:
        dims = ("acidity", "tannin")
        dirty_profiles = [
            AromaVectorProfile("D1", "Dirty 1", "App", "Z1", {"acidity": float("nan"), "tannin": 0.9}),
            AromaVectorProfile("D2", "Dirty 2", "App", "Z1", {"acidity": 0.8, "tannin": float("inf")}),
            AromaVectorProfile("D3", "Clean 3", "App", "Z1", {"acidity": 0.2, "tannin": 0.1}),
        ]
        svc = TerroirVecRecallService(dirty_profiles, dimensions=dims)
        res = svc.recall(TerroirQuery(query_id="Q-NAN", target_vector={"acidity": 0.8, "tannin": 0.1}))
        self.assertEqual(res.sanitized_nonfinite_count, 2)
        self.assertTrue(all(math.isfinite(h.cosine_similarity) for h in res.hits))

    def test_text_hint_inference_when_vector_omitted(self) -> None:
        dims = ("acidity", "tannin", "minerality", "citrus", "dark_fruit")
        svc = TerroirVecRecallService(_sample_profiles(), dimensions=dims)
        res = svc.recall(
            TerroirQuery(
                query_id="Q-TEXT",
                target_vector={},
                query_text="高酸 柑橘 矿物 白中白",
                top_k=3,
            )
        )
        self.assertEqual(res.hits[0].lot_id, "V-WHITE-CHP")

    def test_axis_diagnostics_reports_all_dimensions(self) -> None:
        dims = ("acidity", "tannin", "citrus")
        svc = TerroirVecRecallService(_sample_profiles(), dimensions=dims)
        diag = svc.axis_diagnostics()
        self.assertEqual([d["axis_name"] for d in diag], ["acidity", "tannin", "citrus"])
        self.assertTrue(diag[2]["zero_variance_guarded"])


if __name__ == "__main__":
    unittest.main()
