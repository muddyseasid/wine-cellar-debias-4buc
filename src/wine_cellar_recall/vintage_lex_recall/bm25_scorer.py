"""BM25Okapi scoring engine with bilingual tokenization and LSE stability (TRAP-31)."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from typing import Sequence

from wine_cellar_recall.vintage_lex_recall.contracts import BM25Params, WineLexDocument

LATIN_TOKEN_RE = re.compile(r"[a-z0-9]+")
CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
VINTAGE_RE = re.compile(r"\b(19[4-9]\d|20[0-3]\d)\b")

WINE_SYNONYM_MAP: dict[str, tuple[str, ...]] = {
    "波尔多": ("bordeaux", "左岸", "右岸"),
    "左岸": ("pauillac", "margaux", "saint", "medoc"),
    "右岸": ("pomerol", "emilion"),
    "勃艮第": ("burgundy", "bourgogne", "nuits", "beaune"),
    "特级园": ("grand", "cru"),
    "黑皮诺": ("pinot", "noir"),
    "赤霞珠": ("cabernet", "sauvignon"),
    "霞多丽": ("chardonnay",),
    "香槟": ("champagne",),
    "巴罗洛": ("barolo", "nebbiolo", "piedmont"),
    "雷司令": ("riesling", "mosel"),
    "纳帕": ("napa", "valley"),
}


def strip_diacritics(text: str) -> str:
    """Fold French/Italian wine accents (e.g. Château -> chateau, Côte -> cote)."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def tokenize_wine_text(text: str, expand_synonyms: bool = False) -> list[str]:
    """Extract normalized Latin words, 4-digit vintages, and CJK unigrams/bigrams."""
    if not text:
        return []
    folded = strip_diacritics(text).lower()
    tokens: list[str] = []
    tokens.extend(LATIN_TOKEN_RE.findall(folded))
    for run in CJK_RUN_RE.findall(text):
        for ch in run:
            tokens.append(ch)
        for idx in range(len(run) - 1):
            tokens.append(run[idx : idx + 2])
        if len(run) >= 3:
            for idx in range(len(run) - 2):
                tokens.append(run[idx : idx + 3])
        if expand_synonyms:
            for phrase, aliases in WINE_SYNONYM_MAP.items():
                if phrase in run:
                    tokens.extend(aliases)
    return tokens


def extract_query_vintages(text: str) -> set[int]:
    """Pull explicit four-digit wine vintage years from free-form query text."""
    return {int(match) for match in VINTAGE_RE.findall(text)}


def sanitize_finite_score(value: float, fallback: float = 0.0) -> float:
    """Replace NaN or infinite raw scores with a safe finite default."""
    if not math.isfinite(value):
        return fallback
    return float(value)


def log_sum_exp(values: Sequence[float]) -> float:
    """Compute log(sum(exp(x_i))) via max-shift to prevent overflow/underflow (TRAP-31)."""
    finite = [float(v) for v in values if math.isfinite(v)]
    if not finite:
        return 0.0
    max_val = max(finite)
    shifted_sum = sum(math.exp(v - max_val) for v in finite)
    return max_val + math.log(shifted_sum)


def stable_softmax_scores(
    raw_scores: Sequence[float],
    temperature: float = 1.0,
) -> tuple[list[float], float, bool]:
    """Compute numerically stable softmax probabilities for arbitrary score magnitudes.

    Implements TRAP-31 protection: shifts logits by max(logit) before exponentiation
    so extreme scores such as +1e4 or -1e4 never overflow IEEE-754 float64 or collapse
    to 0/0 NaN.
    """
    if not raw_scores:
        return [], 0.0, False
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError("temperature must be a positive finite float")

    scaled: list[float] = []
    overflow_guarded = False
    for raw in raw_scores:
        if not math.isfinite(raw):
            overflow_guarded = True
            scaled.append(-1e6)
        else:
            val = float(raw) / temperature
            if abs(val) > 500.0:
                overflow_guarded = True
            scaled.append(val)

    max_logit = max(scaled)
    exps = [math.exp(val - max_logit) for val in scaled]
    denom = sum(exps)
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / len(raw_scores)
        return [uniform for _ in raw_scores], 0.0, True

    log_z = max_logit + math.log(denom)
    probs = [val / denom for val in exps]
    return probs, log_z, overflow_guarded


def bounded_log_calibrate(score: float, scale: float = 8.0) -> float:
    """Map non-negative raw BM25 scores into [0, 1) smoothly without overflow."""
    safe = sanitize_finite_score(score, 0.0)
    if safe <= 0.0:
        return 0.0
    denom = max(scale, 1e-6)
    compressed = math.log1p(safe)
    return compressed / (compressed + math.log1p(denom))


class VintageBM25Index:
    """Inverted BM25 index tuned for fine wine appellations, estates, and vintages."""

    def __init__(self, documents: Sequence[WineLexDocument], params: BM25Params | None = None) -> None:
        self.params = params or BM25Params()
        self._docs: list[WineLexDocument] = list(documents)
        self._doc_term_freqs: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        self._doc_freq: Counter[str] = Counter()
        self._region_tokens: list[set[str]] = []
        self._estate_tokens: list[set[str]] = []
        self._avg_dl: float = 0.0
        self._build_index()

    @property
    def corpus_size(self) -> int:
        return len(self._docs)

    def _build_index(self) -> None:
        total_len = 0
        for doc in self._docs:
            region_toks = tokenize_wine_text(f"{doc.appellation} {doc.region_group}")
            estate_toks = tokenize_wine_text(f"{doc.estate} {doc.wine_name}")
            varietal_toks = tokenize_wine_text(" ".join(doc.varietals))
            note_toks = tokenize_wine_text(doc.tasting_notes)
            vintage_toks = [str(doc.vintage)] if doc.vintage > 0 else []

            combined = (
                region_toks
                + region_toks
                + estate_toks
                + varietal_toks
                + note_toks
                + vintage_toks
            )
            tf = Counter(combined)
            self._doc_term_freqs.append(tf)
            self._region_tokens.append(set(region_toks))
            self._estate_tokens.append(set(estate_toks))
            dl = sum(tf.values())
            self._doc_lengths.append(dl)
            total_len += dl
            for term in tf:
                self._doc_freq[term] += 1

        self._avg_dl = (total_len / len(self._docs)) if self._docs else 1.0

    def idf(self, term: str) -> float:
        """Compute Robertson-Sparck Jones smoothed IDF (>= 0)."""
        n_docs = len(self._docs)
        df = self._doc_freq.get(term, 0)
        if n_docs == 0 or df == 0:
            return 0.0
        return math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

    def score_documents(
        self,
        query_tokens: Sequence[str],
        target_vintages: set[int],
        region_filter: str | None = None,
        score_multiplier: float = 1.0,
    ) -> list[tuple[WineLexDocument, float, tuple[str, ...]]]:
        """Score every eligible document in the corpus against tokenized query."""
        if not self._docs:
            return []

        unique_q = list(dict.fromkeys(query_tokens))
        region_filter_norm = strip_diacritics(region_filter).lower() if region_filter else None
        effective_mult = sanitize_finite_score(score_multiplier, 1.0) * sanitize_finite_score(
            self.params.score_scale_override, 1.0
        )

        scored: list[tuple[WineLexDocument, float, tuple[str, ...]]] = []
        avg_dl = max(self._avg_dl, 1e-9)
        k1 = self.params.k1
        b = self.params.b

        for idx, doc in enumerate(self._docs):
            if region_filter_norm:
                haystack = strip_diacritics(f"{doc.appellation} {doc.region_group}").lower()
                if region_filter_norm not in haystack:
                    continue

            tf_map = self._doc_term_freqs[idx]
            dl = self._doc_lengths[idx]
            norm_len = 1.0 - b + b * (dl / avg_dl)
            bm25_sum = 0.0
            matched: list[str] = []

            for term in unique_q:
                tf = tf_map.get(term, 0)
                if tf <= 0:
                    continue
                matched.append(term)
                term_idf = self.idf(term)
                term_score = term_idf * ((tf * (k1 + 1.0)) / (tf + k1 * norm_len))
                if term in self._region_tokens[idx]:
                    term_score *= self.params.region_boost
                elif term in self._estate_tokens[idx]:
                    term_score *= self.params.estate_boost
                bm25_sum += term_score

            if target_vintages and doc.vintage in target_vintages:
                bm25_sum += self.params.vintage_exact_boost
                matched.append(str(doc.vintage))

            ext_boost = sanitize_finite_score(doc.external_boost, 0.0)
            if matched:
                total_raw = (bm25_sum + ext_boost) * effective_mult
                if math.isfinite(total_raw) and total_raw > 0.0:
                    scored.append((doc, total_raw, tuple(dict.fromkeys(matched))))

        scored.sort(key=lambda item: (-item[1], item[0].lot_id))
        return scored
