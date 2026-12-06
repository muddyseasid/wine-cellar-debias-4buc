"""Unit tests for M1 vintage_lex_recall (BM25 scoring and TRAP-31 LSE stability)."""

from __future__ import annotations

import math
import unittest

from wine_cellar_recall.vintage_lex_recall import (
    BM25Params,
    LexRecallQuery,
    VintageLexRecallService,
    WineLexDocument,
)
from wine_cellar_recall.vintage_lex_recall.bm25_scorer import (
    bounded_log_calibrate,
    log_sum_exp,
    stable_softmax_scores,
    tokenize_wine_text,
)


def _sample_docs() -> list[WineLexDocument]:
    return [
        WineLexDocument(
            lot_id="LOT-A",
            wine_name="Château Pichon Lalande 2016",
            estate="Château Pichon Lalande",
            appellation="Pauillac AOC 波尔多左岸",
            region_group="Bordeaux Left Bank",
            vintage=2016,
            varietals=("Cabernet Sauvignon", "Merlot"),
            tasting_notes="黑醋栗 雪松 丝滑单宁 陈年潜力",
            cellar_zone="BORDEAUX_VAULT_B",
            provenance_score=0.95,
        ),
        WineLexDocument(
            lot_id="LOT-B",
            wine_name="Domaine Armand Rousseau Gevrey-Chambertin 2019",
            estate="Domaine Armand Rousseau",
            appellation="Côte de Nuits 勃艮第夜丘",
            region_group="Burgundy",
            vintage=2019,
            varietals=("Pinot Noir",),
            tasting_notes="红樱桃 玫瑰花香 石灰岩矿物 高酸",
            cellar_zone="BURGUNDY_VAULT_A",
            provenance_score=0.96,
        ),
        WineLexDocument(
            lot_id="LOT-C",
            wine_name="Krug Vintage Brut 2012",
            estate="Champagne Krug",
            appellation="Champagne AOC 年份香槟",
            region_group="Champagne",
            vintage=2012,
            varietals=("Chardonnay", "Pinot Noir"),
            tasting_notes="烤榛子 柑橘 白垩矿物 咸鲜高酸",
            cellar_zone="CHAMPAGNE_CHILL_C",
            provenance_score=0.97,
        ),
    ]


class TestVintageLexRecall(unittest.TestCase):
    def test_trap_31_extreme_score_lse_stability(self) -> None:
        """TRAP-31: Extreme positive/negative BM25 scores must never overflow exp or emit NaN."""
        extreme_scores = [1.5e4, 1.4998e4, 1.4990e4, -1.5e4]
        probs, log_z, guarded = stable_softmax_scores(extreme_scores, temperature=0.5)
        self.assertTrue(guarded)
        self.assertTrue(math.isfinite(log_z))
        self.assertAlmostEqual(sum(probs), 1.0, places=9)
        for p in probs:
            self.assertTrue(math.isfinite(p))
            self.assertGreaterEqual(p, 0.0)
            self.assertLessEqual(p, 1.0)
        self.assertGreater(probs[0], probs[1])
        self.assertGreater(probs[1], probs[2])

        lse_val = log_sum_exp([10000.0, 10000.0])
        self.assertAlmostEqual(lse_val, 10000.0 + math.log(2.0), places=9)

    def test_diacritics_and_bilingual_tokenization(self) -> None:
        tokens = tokenize_wine_text("Château Côte de Nuits 波尔多左岸 2016", expand_synonyms=True)
        self.assertIn("chateau", tokens)
        self.assertIn("cote", tokens)
        self.assertIn("2016", tokens)
        self.assertIn("波尔多", tokens)
        self.assertIn("bordeaux", tokens)
        self.assertIn("pauillac", tokens)

    def test_vintage_and_appellation_ranking_accuracy(self) -> None:
        svc = VintageLexRecallService(_sample_docs())
        res = svc.recall(
            LexRecallQuery(
                query_id="Q-BDX",
                query_text="Chateau Pauillac 波尔多左岸 2016 黑醋栗",
                target_vintage=2016,
                top_k=3,
            )
        )
        self.assertGreaterEqual(len(res.hits), 1)
        self.assertEqual(res.hits[0].lot_id, "LOT-A")
        self.assertIn("2016", res.hits[0].matched_terms)
        self.assertAlmostEqual(sum(h.softmax_prob for h in res.hits), 1.0, places=6)

    def test_extreme_external_boost_in_service_recall(self) -> None:
        docs = [
            WineLexDocument(
                lot_id="EXT-1",
                wine_name="Extreme Lot One",
                estate="Estate Alpha",
                appellation="Pauillac",
                region_group="Bordeaux",
                vintage=2016,
                varietals=("Cabernet Sauvignon",),
                tasting_notes="黑醋栗",
                cellar_zone="BORDEAUX_VAULT_B",
                external_boost=5000.0,
            ),
            WineLexDocument(
                lot_id="EXT-2",
                wine_name="Extreme Lot Two",
                estate="Estate Beta",
                appellation="Pauillac",
                region_group="Bordeaux",
                vintage=2016,
                varietals=("Cabernet Sauvignon",),
                tasting_notes="黑醋栗",
                cellar_zone="BORDEAUX_VAULT_B",
                external_boost=4999.0,
            ),
        ]
        svc = VintageLexRecallService(docs)
        res = svc.recall(LexRecallQuery(query_id="Q-EXT", query_text="Pauillac 黑醋栗", top_k=2))
        self.assertTrue(res.overflow_guarded)
        self.assertEqual(len(res.hits), 2)
        self.assertAlmostEqual(sum(h.softmax_prob for h in res.hits), 1.0, places=8)
        self.assertTrue(all(0.0 < h.calibrated_score < 1.0 for h in res.hits))

    def test_region_filter_restricts_corpus(self) -> None:
        svc = VintageLexRecallService(_sample_docs())
        res = svc.recall(
            LexRecallQuery(
                query_id="Q-REG",
                query_text="矿物 高酸",
                region_filter="Champagne",
                top_k=5,
            )
        )
        self.assertEqual([h.lot_id for h in res.hits], ["LOT-C"])

    def test_nonfinite_scores_sanitized_in_calibration(self) -> None:
        svc = VintageLexRecallService(_sample_docs())
        diag = svc.calibrate_external_scores([float("nan"), float("inf"), 2.0, 1.0])
        self.assertTrue(diag["overflow_guarded"])
        self.assertAlmostEqual(diag["probability_sum"], 1.0, places=8)
        self.assertEqual(bounded_log_calibrate(float("nan")), 0.0)
        self.assertEqual(bounded_log_calibrate(-5.0), 0.0)

    def test_invalid_bm25_params_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BM25Params.from_dict({"softmax_temperature": 0.0})
        with self.assertRaises(ValueError):
            BM25Params.from_dict({"b": 1.5})


if __name__ == "__main__":
    unittest.main()
