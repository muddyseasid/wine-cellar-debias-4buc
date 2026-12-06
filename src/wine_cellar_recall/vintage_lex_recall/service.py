"""Public service facade for M1 vintage and appellation BM25 lexical recall."""

from __future__ import annotations

from typing import Any, Sequence

from wine_cellar_recall.vintage_lex_recall.bm25_scorer import (
    VintageBM25Index,
    bounded_log_calibrate,
    extract_query_vintages,
    stable_softmax_scores,
    tokenize_wine_text,
)
from wine_cellar_recall.vintage_lex_recall.contracts import (
    BM25Params,
    LexRecallQuery,
    LexRecallSummary,
    LexScoredHit,
    WineLexDocument,
)


class VintageLexRecallService:
    """Manages lexical indexing and numerically stable BM25 retrieval for wine lots."""

    def __init__(
        self,
        documents: Sequence[WineLexDocument],
        params: BM25Params | None = None,
    ) -> None:
        self.params = params or BM25Params()
        self._index = VintageBM25Index(documents, self.params)

    @classmethod
    def from_catalog(
        cls,
        catalog_items: Sequence[dict[str, Any]],
        policy_section: dict[str, Any] | None = None,
    ) -> "VintageLexRecallService":
        docs = [WineLexDocument.from_catalog_item(item) for item in catalog_items]
        params = BM25Params.from_dict(policy_section)
        return cls(docs, params=params)

    @property
    def corpus_size(self) -> int:
        return self._index.corpus_size

    def recall(self, query: LexRecallQuery) -> LexRecallSummary:
        """Execute BM25 recall and stabilize raw scores via shifted LSE softmax."""
        tokens = tokenize_wine_text(query.query_text, expand_synonyms=True)
        target_vintages = extract_query_vintages(query.query_text)
        if query.target_vintage is not None:
            target_vintages.add(query.target_vintage)

        raw_candidates = self._index.score_documents(
            query_tokens=tokens,
            target_vintages=target_vintages,
            region_filter=query.region_filter,
            score_multiplier=query.score_multiplier,
        )
        limited = raw_candidates[: query.top_k]
        if not limited:
            return LexRecallSummary(
                query_id=query.query_id,
                query_tokens=tuple(dict.fromkeys(tokens)),
                hits=(),
                corpus_size=self._index.corpus_size,
                max_raw_score=0.0,
                min_raw_score=0.0,
                log_partition_z=0.0,
                overflow_guarded=False,
            )

        raw_scores = [item[1] for item in limited]
        softmax_probs, log_z, overflow_guarded = stable_softmax_scores(
            raw_scores,
            temperature=self.params.softmax_temperature,
        )

        hits: list[LexScoredHit] = []
        for (doc, raw_score, matched_terms), prob in zip(limited, softmax_probs):
            calibrated = bounded_log_calibrate(raw_score)
            hits.append(
                LexScoredHit(
                    lot_id=doc.lot_id,
                    wine_name=doc.wine_name,
                    vintage=doc.vintage,
                    appellation=doc.appellation,
                    cellar_zone=doc.cellar_zone,
                    raw_bm25_score=raw_score,
                    softmax_prob=prob,
                    calibrated_score=calibrated,
                    matched_terms=matched_terms,
                    provenance_score=doc.provenance_score,
                )
            )

        return LexRecallSummary(
            query_id=query.query_id,
            query_tokens=tuple(dict.fromkeys(tokens)),
            hits=tuple(hits),
            corpus_size=self._index.corpus_size,
            max_raw_score=max(raw_scores),
            min_raw_score=min(raw_scores),
            log_partition_z=log_z,
            overflow_guarded=overflow_guarded,
        )

    def calibrate_external_scores(
        self,
        raw_scores: Sequence[float],
        temperature: float | None = None,
    ) -> dict[str, Any]:
        """Expose TRAP-31 stabilized softmax calibration for diagnostic API/tests."""
        temp = self.params.softmax_temperature if temperature is None else temperature
        probs, log_z, guarded = stable_softmax_scores(raw_scores, temperature=temp)
        return {
            "probabilities": probs,
            "probability_sum": sum(probs),
            "log_partition_z": log_z,
            "overflow_guarded": guarded,
        }
