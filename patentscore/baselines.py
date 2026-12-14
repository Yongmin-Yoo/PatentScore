"""Baseline NLG evaluation metrics used for comparative benchmarking (Table 3).

Implements BLEU, ROUGE-L, TF-IDF Cosine Similarity, and BERTScore F1 along
with linear ``[0, 1] -> [1, 5]`` rescaling for direct MAE comparison against
5-point Likert expert annotations.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from patentscore.analysis import AlignmentResult, compute_alignment_metrics
from patentscore.config import SCORE_MAX, SCORE_MIN

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


def rescale_unit_to_likert(scores: Sequence[float]) -> np.ndarray:
    """Linearly rescale scores in ``[0, 1]`` to the ``[1, 5]`` Likert range."""
    arr = np.clip(np.asarray(scores, dtype=float), 0.0, 1.0)
    return SCORE_MIN + (SCORE_MAX - SCORE_MIN) * arr


def compute_bleu(candidates: Sequence[str], references: Sequence[str]) -> List[float]:
    """Compute sentence-level smoothed BLEU scores in ``[0, 1]``."""
    if len(candidates) != len(references):
        raise ValueError("candidates and references must have the same length.")
    try:
        from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
    except ImportError as exc:
        raise ImportError(
            "The 'nltk' package is required for BLEU computation. "
            "Install it with: pip install nltk"
        ) from exc

    smooth = SmoothingFunction().method1
    scores: List[float] = []
    for cand, ref in zip(candidates, references):
        cand_toks = _tokenize(cand)
        ref_toks = _tokenize(ref)
        if not cand_toks or not ref_toks:
            scores.append(0.0)
        else:
            scores.append(float(sentence_bleu([ref_toks], cand_toks, smoothing_function=smooth)))
    return scores


def compute_rouge_l(candidates: Sequence[str], references: Sequence[str]) -> List[float]:
    """Compute sentence-level ROUGE-L F1 scores in ``[0, 1]``."""
    if len(candidates) != len(references):
        raise ValueError("candidates and references must have the same length.")
    try:
        from rouge_score import rouge_scorer
    except ImportError as exc:
        raise ImportError(
            "The 'rouge-score' package is required for ROUGE-L computation. "
            "Install it with: pip install rouge-score"
        ) from exc

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return [
        float(scorer.score(ref, cand)["rougeL"].fmeasure)
        for cand, ref in zip(candidates, references)
    ]


def compute_cosine_similarity(
    candidates: Sequence[str],
    references: Sequence[str],
) -> List[float]:
    """Compute pairwise TF-IDF cosine similarity scores in ``[0, 1]``."""
    if len(candidates) != len(references):
        raise ValueError("candidates and references must have the same length.")
    if not candidates:
        return []
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
    except ImportError as exc:
        raise ImportError(
            "The 'scikit-learn' package is required for Cosine Similarity. "
            "Install it with: pip install scikit-learn"
        ) from exc

    vectorizer = TfidfVectorizer()
    corpus = list(candidates) + list(references)
    matrix = vectorizer.fit_transform(corpus)
    n = len(candidates)
    cand_mat = matrix[:n]
    ref_mat = matrix[n:]
    # Rows of TfidfVectorizer are L2-normalized by default.
    sims = np.asarray(cand_mat.multiply(ref_mat).sum(axis=1)).ravel()
    return [float(np.clip(val, 0.0, 1.0)) for val in sims]


def compute_bertscore_f1(
    candidates: Sequence[str],
    references: Sequence[str],
    model_type: str = "roberta-large",
    lang: str = "en",
    device: Optional[str] = None,
) -> List[float]:
    """Compute BERTScore F1 values in ``[0, 1]``."""
    if len(candidates) != len(references):
        raise ValueError("candidates and references must have the same length.")
    if not candidates:
        return []
    try:
        from bert_score import score as bert_score_fn
    except ImportError as exc:
        raise ImportError(
            "The 'bert-score' package is required for BERTScore computation. "
            "Install it with: pip install bert-score"
        ) from exc

    _, _, f1 = bert_score_fn(
        list(candidates),
        list(references),
        model_type=model_type,
        lang=lang,
        device=device,
        verbose=False,
    )
    return [float(x) for x in f1.tolist()]


def evaluate_baselines(
    candidates: Sequence[str],
    references: Sequence[str],
    expert_scores: Sequence[float],
    *,
    include_bertscore: bool = True,
    bertscore_model: str = "roberta-large",
    device: Optional[str] = None,
) -> pd.DataFrame:
    """Evaluate baseline NLG metrics against expert scores (Table 3 format).

    Each metric in ``[0, 1]`` is rescaled linearly to ``[1, 5]`` before
    computing MAE (correlations r, rho, tau are scale-invariant under positive
    linear transformations).
    """
    raw_metrics: Dict[str, List[float]] = {
        "BLEU": compute_bleu(candidates, references),
        "ROUGE-L": compute_rouge_l(candidates, references),
        "Cosine Sim": compute_cosine_similarity(candidates, references),
    }
    if include_bertscore:
        raw_metrics["BERTScore"] = compute_bertscore_f1(
            candidates,
            references,
            model_type=bertscore_model,
            device=device,
        )

    rows = []
    for name, raw_vals in raw_metrics.items():
        rescaled = rescale_unit_to_likert(raw_vals)
        stats: AlignmentResult = compute_alignment_metrics(rescaled, expert_scores)
        rows.append(
            {
                "Metric": name,
                "r": stats.pearson_r,
                "rho": stats.spearman_rho,
                "tau": stats.kendall_tau,
                "MAE": stats.mae,
            }
        )
    return pd.DataFrame(rows)
