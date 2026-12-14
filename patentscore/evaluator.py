"""Core PatentScore evaluation engine with multi-run averaging and JSONL logging."""

from __future__ import annotations

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from tqdm import tqdm

from patentscore.backends import LLMBackend
from patentscore.config import (
    ALL_METRICS,
    EvaluationConfig,
    PAPER_WEIGHTS,
    normalize_weights,
)
from patentscore.parser import ScoreParseError, parse_score
from patentscore.prompts import SYSTEM_PROMPT_EVALUATOR, build_evaluation_prompt
from patentscore.semantic import BERTScoreScorer


@dataclass
class ComponentRunResult:
    """Single LLM evaluation sample for one component."""

    run_index: int
    score: float
    raw_text: str
    model: str
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    finish_reason: Optional[str] = None


@dataclass
class ComponentScore:
    """Aggregated score for one component (mean over ``n_runs`` evaluations)."""

    metric: str
    score: float
    std: float
    n_runs: int
    runs: List[ComponentRunResult] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ClaimEvaluationResult:
    """Complete multi-dimensional PatentScore output for a single patent claim."""

    claim_id: str
    claim: str
    reference_claim: Optional[str]
    patent_score: float
    patent_score_avg: float
    component_scores: Dict[str, float]
    weights_used: Dict[str, float]
    components: Dict[str, ComponentScore] = field(default_factory=dict)

    def to_dict(self, include_raw_runs: bool = True) -> Dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        payload: Dict[str, Any] = {
            "claim_id": self.claim_id,
            "claim": self.claim,
            "reference_claim": self.reference_claim,
            "patent_score": self.patent_score,
            "patent_score_avg": self.patent_score_avg,
            "component_scores": dict(self.component_scores),
            "weights_used": dict(self.weights_used),
        }
        if include_raw_runs:
            payload["components"] = {
                code: {
                    "metric": comp.metric,
                    "score": comp.score,
                    "std": comp.std,
                    "n_runs": comp.n_runs,
                    "metadata": comp.metadata,
                    "runs": [asdict(run) for run in comp.runs],
                }
                for code, comp in self.components.items()
            }
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ClaimEvaluationResult":
        """Reconstruct a :class:`ClaimEvaluationResult` from JSONL/dict output."""
        components: Dict[str, ComponentScore] = {}
        for code, raw_comp in data.get("components", {}).items():
            runs = [ComponentRunResult(**r) for r in raw_comp.get("runs", [])]
            components[code] = ComponentScore(
                metric=raw_comp["metric"],
                score=float(raw_comp["score"]),
                std=float(raw_comp.get("std", 0.0)),
                n_runs=int(raw_comp.get("n_runs", len(runs))),
                runs=runs,
                metadata=dict(raw_comp.get("metadata", {})),
            )
        return cls(
            claim_id=str(data["claim_id"]),
            claim=str(data["claim"]),
            reference_claim=data.get("reference_claim"),
            patent_score=float(data["patent_score"]),
            patent_score_avg=float(data["patent_score_avg"]),
            component_scores={k: float(v) for k, v in data["component_scores"].items()},
            weights_used={k: float(v) for k, v in data["weights_used"].items()},
            components=components,
        )


def aggregate_weighted_score(
    component_scores: Mapping[str, float],
    weights: Optional[Mapping[str, float]] = None,
) -> Tuple[float, Dict[str, float]]:
    """Compute Equation (3)/(4) weighted PatentScore from component scores.

    Weights are automatically normalized over the keys present in
    ``component_scores``. Returns ``(weighted_score, normalized_weights)``.
    """
    available = [k for k in ALL_METRICS if k in component_scores]
    extra = [k for k in component_scores if k not in ALL_METRICS]
    ordered = available + extra
    norm_w = normalize_weights(weights or PAPER_WEIGHTS, ordered)
    score = sum(norm_w[k] * float(component_scores[k]) for k in ordered)
    return float(score), norm_w


def aggregate_average_score(component_scores: Mapping[str, float]) -> float:
    """Compute the equal-weight mean (``PatentScore Avg.``) over component scores."""
    if not component_scores:
        raise ValueError("component_scores must be non-empty.")
    return float(np.mean([float(v) for v in component_scores.values()]))


class PatentScoreEvaluator:
    """Multi-dimensional patent claim evaluator implementing Yoo et al. (EMNLP 2025)."""

    def __init__(
        self,
        backend: LLMBackend,
        config: Optional[EvaluationConfig] = None,
        semantic_scorer: Optional[BERTScoreScorer] = None,
    ) -> None:
        self.backend = backend
        self.config = config or EvaluationConfig()
        self.semantic_scorer = semantic_scorer

    def _get_semantic_scorer(self) -> BERTScoreScorer:
        if self.semantic_scorer is None:
            self.semantic_scorer = BERTScoreScorer(
                model_type=self.config.bertscore_model,
                lang=self.config.bertscore_lang,
            )
        return self.semantic_scorer

    def _run_single_llm_eval(
        self,
        metric_code: str,
        claim: str,
        run_index: int,
    ) -> ComponentRunResult:
        prompt = build_evaluation_prompt(metric_code, claim)
        run_seed = None if self.config.seed is None else self.config.seed + run_index
        last_error: Optional[Exception] = None

        for attempt in range(self.config.max_retries + 1):
            try:
                response = self.backend.generate(
                    prompt,
                    system_prompt=SYSTEM_PROMPT_EVALUATOR,
                    temperature=self.config.temperature,
                    max_tokens=self.config.max_tokens,
                    seed=run_seed,
                )
                parsed = parse_score(response.text)
                return ComponentRunResult(
                    run_index=run_index,
                    score=parsed,
                    raw_text=response.text,
                    model=response.model,
                    prompt_tokens=response.prompt_tokens,
                    completion_tokens=response.completion_tokens,
                    finish_reason=response.finish_reason,
                )
            except (ScoreParseError, Exception) as exc:
                last_error = exc
                if attempt < self.config.max_retries:
                    delay = self.config.retry_delay * (2**attempt)
                    if delay > 0:
                        time.sleep(delay)

        raise RuntimeError(
            f"Failed to evaluate metric '{metric_code}' on run {run_index} after "
            f"{self.config.max_retries + 1} attempts: {last_error}"
        ) from last_error

    def evaluate_component(self, metric_code: str, claim: str) -> ComponentScore:
        """Run ``n_runs`` independent LLM evaluations for one component and average."""
        n_runs = self.config.n_runs
        runs: List[ComponentRunResult] = []

        if self.config.max_workers <= 1 or n_runs == 1:
            for idx in range(n_runs):
                runs.append(self._run_single_llm_eval(metric_code, claim, idx))
        else:
            workers = min(self.config.max_workers, n_runs)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(self._run_single_llm_eval, metric_code, claim, idx)
                    for idx in range(n_runs)
                ]
                for future in as_completed(futures):
                    runs.append(future.result())
            runs.sort(key=lambda r: r.run_index)

        scores = [r.score for r in runs]
        mean_score = float(np.mean(scores))
        std_score = float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0
        return ComponentScore(
            metric=metric_code,
            score=mean_score,
            std=std_score,
            n_runs=len(runs),
            runs=runs,
        )

    def evaluate_claim(
        self,
        claim: str,
        reference_claim: Optional[str] = None,
        claim_id: Optional[str] = None,
    ) -> ClaimEvaluationResult:
        """Evaluate a single patent Claim 1 across all configured dimensions.

        If ``reference_claim`` is provided and ``config.include_semantic`` is
        ``True``, ``M_BS`` (rescaled BERTScore F1) is computed alongside the six
        LLM-evaluated structural and legal components. Otherwise, weights are
        renormalized over the six structural and legal components.
        """
        cid = claim_id or "claim_0"
        components: Dict[str, ComponentScore] = {}
        component_scores: Dict[str, float] = {}

        for metric_code in self.config.metrics:
            comp = self.evaluate_component(metric_code, claim)
            components[metric_code] = comp
            component_scores[metric_code] = comp.score

        if self.config.include_semantic and reference_claim is not None and reference_claim.strip():
            sem = self._get_semantic_scorer().score_pair(claim, reference_claim)
            components["M_BS"] = ComponentScore(
                metric="M_BS",
                score=sem.score,
                std=0.0,
                n_runs=1,
                runs=[],
                metadata={"raw_bertscore_f1": sem.raw_f1, "model_type": sem.model_type},
            )
            component_scores["M_BS"] = sem.score

        weighted, norm_weights = aggregate_weighted_score(
            component_scores,
            weights=self.config.weights,
        )
        avg = aggregate_average_score(component_scores)

        return ClaimEvaluationResult(
            claim_id=cid,
            claim=claim,
            reference_claim=reference_claim,
            patent_score=weighted,
            patent_score_avg=avg,
            component_scores=component_scores,
            weights_used=norm_weights,
            components=components,
        )

    def evaluate_dataset(
        self,
        claims: Sequence[str],
        references: Optional[Sequence[Optional[str]]] = None,
        claim_ids: Optional[Sequence[str]] = None,
        output_jsonl: Optional[Union[str, Path]] = None,
        resume: bool = True,
        include_raw_runs: bool = True,
        show_progress: bool = True,
    ) -> List[ClaimEvaluationResult]:
        """Evaluate a dataset of claims with optional JSONL checkpoint/resume.

        Each completed claim is flushed immediately to ``output_jsonl`` so
        interrupted runs resume cleanly without redundant API calls.
        """
        n = len(claims)
        if references is not None and len(references) != n:
            raise ValueError(
                f"Length mismatch: {n} claims vs {len(references)} references."
            )
        ids = list(claim_ids) if claim_ids is not None else [f"claim_{i:04d}" for i in range(n)]
        if len(ids) != n:
            raise ValueError(f"Length mismatch: {n} claims vs {len(ids)} claim_ids.")

        completed: Dict[str, ClaimEvaluationResult] = {}
        out_path = Path(output_jsonl) if output_jsonl is not None else None

        if out_path is not None and resume and out_path.exists():
            with out_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    record = ClaimEvaluationResult.from_dict(json.loads(line))
                    completed[record.claim_id] = record

        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            mode = "a" if (resume and out_path.exists()) else "w"
        else:
            mode = None

        iterator: Iterable[int] = range(n)
        if show_progress:
            iterator = tqdm(iterator, total=n, desc="Evaluating claims")

        results_by_id: Dict[str, ClaimEvaluationResult] = dict(completed)

        fh_out = out_path.open(mode, encoding="utf-8") if (out_path is not None and mode) else None
        try:
            for i in iterator:
                cid = ids[i]
                if cid in results_by_id:
                    continue
                ref = references[i] if references is not None else None
                res = self.evaluate_claim(claims[i], reference_claim=ref, claim_id=cid)
                results_by_id[cid] = res
                if fh_out is not None:
                    fh_out.write(json.dumps(res.to_dict(include_raw_runs=include_raw_runs), ensure_ascii=False) + "\n")
                    fh_out.flush()
        finally:
            if fh_out is not None:
                fh_out.close()

        ordered = [results_by_id[cid] for cid in ids]
        for r in ordered:
            if math.isnan(r.patent_score):
                raise ValueError(f"NaN PatentScore encountered for claim_id={r.claim_id}.")
        return ordered


def load_results_jsonl(path: Union[str, Path]) -> List[ClaimEvaluationResult]:
    """Load saved :class:`ClaimEvaluationResult` records from a JSONL file."""
    records: List[ClaimEvaluationResult] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            records.append(ClaimEvaluationResult.from_dict(json.loads(line)))
    return records
