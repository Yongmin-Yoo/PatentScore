"""Semantic similarity component (M_BS) via BERTScore rescaled to [1, 5]."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

from patentscore.config import SCORE_MAX, SCORE_MIN


def rescale_bertscore(f1: float) -> float:
    """Linearly rescale a BERTScore F1 value from ``[0, 1]`` to ``[1, 5]``.

    Follows Sections 3.1(c) and 3.2 of the EMNLP 2025 PatentScore paper:
        M_BS = 1 + 4 * clip(F1, 0, 1)
    """
    clipped = min(max(float(f1), 0.0), 1.0)
    return SCORE_MIN + (SCORE_MAX - SCORE_MIN) * clipped


@dataclass(frozen=True)
class SemanticScoreResult:
    """Raw BERTScore F1 and rescaled [1, 5] M_BS score for one claim pair."""

    raw_f1: float
    score: float
    model_type: str


class BERTScoreScorer:
    """Computes the semantic component ``M_BS`` using BERTScore F1.

    An optional ``similarity_fn(candidates, references) -> Sequence[float]``
    may be injected to support custom embedding models or offline unit tests.
    """

    def __init__(
        self,
        model_type: str = "roberta-large",
        lang: str = "en",
        device: Optional[str] = None,
        similarity_fn: Optional[Callable[[Sequence[str], Sequence[str]], Sequence[float]]] = None,
    ) -> None:
        self.model_type = model_type
        self.lang = lang
        self.device = device
        self._similarity_fn = similarity_fn
        self._scorer = None

    def _ensure_scorer(self) -> None:
        if self._similarity_fn is not None or self._scorer is not None:
            return
        try:
            from bert_score import BERTScorer
        except ImportError as exc:
            raise ImportError(
                "The 'bert-score' package is required to compute M_BS. "
                "Install it with: pip install bert-score"
            ) from exc

        self._scorer = BERTScorer(
            model_type=self.model_type,
            lang=self.lang,
            device=self.device,
            rescale_with_baseline=False,
        )

    def score_batch(
        self,
        candidates: Sequence[str],
        references: Sequence[str],
    ) -> List[SemanticScoreResult]:
        """Compute raw F1 and rescaled ``M_BS`` scores for claim pairs."""
        if len(candidates) != len(references):
            raise ValueError(
                f"Length mismatch: {len(candidates)} candidates vs {len(references)} references."
            )
        if not candidates:
            return []

        if self._similarity_fn is not None:
            raw_f1s = [float(x) for x in self._similarity_fn(candidates, references)]
            model_name = self.model_type
        else:
            self._ensure_scorer()
            _, _, f1_tensor = self._scorer.score(list(candidates), list(references))
            raw_f1s = [float(x) for x in f1_tensor.tolist()]
            model_name = self.model_type

        return [
            SemanticScoreResult(
                raw_f1=f1,
                score=rescale_bertscore(f1),
                model_type=model_name,
            )
            for f1 in raw_f1s
        ]

    def score_pair(self, candidate: str, reference: str) -> SemanticScoreResult:
        """Compute raw F1 and rescaled ``M_BS`` for a single claim pair."""
        return self.score_batch([candidate], [reference])[0]
