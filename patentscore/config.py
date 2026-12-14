"""Configuration, metric specifications, and empirical weights for PatentScore.

Implements the seven evaluation components across three dimensions (Structural,
Legal, and Semantic) and the empirically derived weights from Equation (4) of:
Yoo, Xu, and Cao (EMNLP 2025), "PatentScore: Multi-dimensional Evaluation of
LLM-Generated Patent Claims".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Mapping, Optional, Tuple


@dataclass(frozen=True)
class MetricSpec:
    """Metadata describing a single PatentScore evaluation component."""

    code: str
    slug: str
    name: str
    dimension: str
    paper_weight: float
    uses_llm: bool
    appendix_ref: str
    description: str


METRIC_SPECS: Dict[str, MetricSpec] = {
    "M_CS": MetricSpec(
        code="M_CS",
        slug="claim_structure",
        name="Claim Structure",
        dimension="Structural",
        paper_weight=0.166,
        uses_llm=True,
        appendix_ref="Appendix A.1.1",
        description=(
            "Canonical patent claim composition: preamble, transitional phrase, "
            "body elements, functional linkages, and logical coherence."
        ),
    ),
    "M_CP": MetricSpec(
        code="M_CP",
        slug="claim_punctuation",
        name="Claim Punctuation",
        dimension="Structural",
        paper_weight=0.171,
        uses_llm=True,
        appendix_ref="Appendix A.1.2",
        description=(
            "Proper placement of essential punctuation marks: colon after the "
            "transitional phrase, semicolons after elements, 'and' before the "
            "final element, and a terminal period."
        ),
    ),
    "M_AB": MetricSpec(
        code="M_AB",
        slug="antecedent_basis",
        name="Antecedent Basis",
        dimension="Structural",
        paper_weight=0.167,
        uses_llm=True,
        appendix_ref="Appendix A.1.4",
        description=(
            "Proper introduction of claim elements with indefinite articles "
            "('a'/'an') and subsequent referencing with definite references "
            "('the'/'said')."
        ),
    ),
    "M_ER": MetricSpec(
        code="M_ER",
        slug="element_referencing",
        name="Element Referencing",
        dimension="Legal",
        paper_weight=0.163,
        uses_llm=True,
        appendix_ref="Appendix A.1.3",
        description=(
            "Terminological consistency and unambiguous cross-referencing of "
            "claim components throughout the claim."
        ),
    ),
    "M_VU": MetricSpec(
        code="M_VU",
        slug="validity_uniqueness",
        name="Validity & Uniqueness",
        dimension="Legal",
        paper_weight=0.159,
        uses_llm=True,
        appendix_ref="Appendix A.1.5",
        description=(
            "Technical feature specificity, component differentiation, and "
            "absence of internal contradictions or unnecessary repetitions."
        ),
    ),
    "M_AS": MetricSpec(
        code="M_AS",
        slug="ambiguous_scope",
        name="Ambiguous Scope",
        dimension="Legal",
        paper_weight=0.173,
        uses_llm=True,
        appendix_ref="Appendix A.1.6",
        description=(
            "Clarity of protection boundaries and avoidance of vague, "
            "subjective, or overly broad phrasing."
        ),
    ),
    "M_BS": MetricSpec(
        code="M_BS",
        slug="semantic_similarity",
        name="Semantic Similarity (BERTScore)",
        dimension="Semantic",
        paper_weight=0.001,
        uses_llm=False,
        appendix_ref="Section 3.1(c)",
        description=(
            "Contextual semantic similarity between generated and reference "
            "claims via BERTScore F1 linearly rescaled from [0, 1] to [1, 5]."
        ),
    ),
}

LLM_METRICS: Tuple[str, ...] = ("M_CS", "M_CP", "M_AB", "M_ER", "M_VU", "M_AS")
SEMANTIC_METRICS: Tuple[str, ...] = ("M_BS",)
ALL_METRICS: Tuple[str, ...] = LLM_METRICS + SEMANTIC_METRICS

# Empirically derived weights from Equation (4) and Table 4 (sum = 1.000).
PAPER_WEIGHTS: Dict[str, float] = {
    code: spec.paper_weight for code, spec in METRIC_SPECS.items()
}

# Uniform baseline weights (w_i = 1/7) used in the ablation baseline (Table 4).
EQUAL_WEIGHTS: Dict[str, float] = {
    code: 1.0 / len(ALL_METRICS) for code in ALL_METRICS
}

SCORE_MIN: float = 1.0
SCORE_MAX: float = 5.0


def normalize_weights(
    weights: Optional[Mapping[str, float]],
    available_metrics: Iterable[str],
) -> Dict[str, float]:
    """Return normalized weights summing to 1.0 over ``available_metrics``.

    When ``M_BS`` is absent (e.g., reference-free evaluation without gold
    claims), the remaining six structural and legal weights are proportionally
    renormalized to sum to 1.0.
    """
    selected = list(available_metrics)
    if not selected:
        raise ValueError("At least one metric is required to normalize weights.")

    base = PAPER_WEIGHTS if weights is None else dict(weights)
    raw: Dict[str, float] = {}
    for code in selected:
        if code not in base:
            raise KeyError(f"Missing weight for metric '{code}'.")
        val = float(base[code])
        if val < 0:
            raise ValueError(f"Weight for metric '{code}' must be non-negative, got {val}.")
        raw[code] = val

    total = sum(raw.values())
    if total <= 0:
        raise ValueError("Sum of weights over available metrics must be positive.")

    return {code: val / total for code, val in raw.items()}


@dataclass
class EvaluationConfig:
    """Runtime configuration for :class:`patentscore.evaluator.PatentScoreEvaluator`.

    Defaults follow Section 3.2 of the EMNLP 2025 paper: 10 independent LLM
    evaluations averaged per structural/legal metric, with BERTScore rescaled
    to [1, 5] when a reference claim is provided.
    """

    n_runs: int = 10
    temperature: float = 0.7
    max_tokens: int = 1024
    weights: Dict[str, float] = field(default_factory=lambda: dict(PAPER_WEIGHTS))
    metrics: Tuple[str, ...] = LLM_METRICS
    include_semantic: bool = True
    bertscore_model: str = "roberta-large"
    bertscore_lang: str = "en"
    max_retries: int = 3
    retry_delay: float = 1.0
    max_workers: int = 4
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        if self.n_runs < 1:
            raise ValueError(f"n_runs must be >= 1, got {self.n_runs}.")
        if self.max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {self.max_retries}.")
        if self.max_workers < 1:
            raise ValueError(f"max_workers must be >= 1, got {self.max_workers}.")
        for code in self.metrics:
            if code not in LLM_METRICS:
                raise ValueError(
                    f"Invalid LLM metric '{code}'. Expected one of {LLM_METRICS}."
                )
