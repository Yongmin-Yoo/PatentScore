"""PatentScore: Multi-dimensional Evaluation of LLM-Generated Patent Claims.

Official reference implementation of Yoo, Xu, and Cao (EMNLP 2025).
"""

from patentscore.analysis import (
    AblationRow,
    AblationStudyResult,
    AlignmentResult,
    InterRaterResult,
    compute_alignment_metrics,
    compute_cronbach_alpha,
    compute_icc_3k,
    compute_inter_rater_reliability,
    compute_krippendorff_alpha_interval,
    run_ablation_study,
)
from patentscore.backends import (
    AnthropicBackend,
    CallableBackend,
    GeminiBackend,
    LLMBackend,
    LLMResponse,
    OpenAIBackend,
    create_backend,
)
from patentscore.config import (
    ALL_METRICS,
    EQUAL_WEIGHTS,
    EvaluationConfig,
    LLM_METRICS,
    METRIC_SPECS,
    MetricSpec,
    PAPER_WEIGHTS,
    SEMANTIC_METRICS,
    normalize_weights,
)
from patentscore.evaluator import (
    ClaimEvaluationResult,
    ComponentRunResult,
    ComponentScore,
    PatentScoreEvaluator,
    aggregate_average_score,
    aggregate_weighted_score,
    load_results_jsonl,
)
from patentscore.parser import ScoreParseError, parse_score
from patentscore.prompts import (
    CLAIM_GENERATION_PROMPT,
    METRIC_PROMPTS,
    SYSTEM_PROMPT_EVALUATOR,
    build_evaluation_prompt,
    build_generation_prompt,
)
from patentscore.semantic import BERTScoreScorer, SemanticScoreResult, rescale_bertscore

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "ALL_METRICS",
    "EQUAL_WEIGHTS",
    "LLM_METRICS",
    "METRIC_SPECS",
    "PAPER_WEIGHTS",
    "SEMANTIC_METRICS",
    "MetricSpec",
    "EvaluationConfig",
    "normalize_weights",
    "LLMBackend",
    "LLMResponse",
    "OpenAIBackend",
    "AnthropicBackend",
    "GeminiBackend",
    "CallableBackend",
    "create_backend",
    "BERTScoreScorer",
    "SemanticScoreResult",
    "rescale_bertscore",
    "CLAIM_GENERATION_PROMPT",
    "METRIC_PROMPTS",
    "SYSTEM_PROMPT_EVALUATOR",
    "build_evaluation_prompt",
    "build_generation_prompt",
    "ScoreParseError",
    "parse_score",
    "ComponentRunResult",
    "ComponentScore",
    "ClaimEvaluationResult",
    "PatentScoreEvaluator",
    "aggregate_average_score",
    "aggregate_weighted_score",
    "load_results_jsonl",
    "AlignmentResult",
    "InterRaterResult",
    "AblationRow",
    "AblationStudyResult",
    "compute_alignment_metrics",
    "compute_cronbach_alpha",
    "compute_icc_3k",
    "compute_inter_rater_reliability",
    "compute_krippendorff_alpha_interval",
    "run_ablation_study",
]
