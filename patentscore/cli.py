"""Command-line interface for the ``patentscore`` package."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

import pandas as pd

from patentscore.analysis import (
    compute_alignment_metrics,
    compute_inter_rater_reliability,
    run_ablation_study,
)
from patentscore.backends import create_backend
from patentscore.config import ALL_METRICS, EvaluationConfig
from patentscore.evaluator import PatentScoreEvaluator, load_results_jsonl
from patentscore.prompts import build_generation_prompt


def _cmd_evaluate(args: argparse.Namespace) -> int:
    backend = create_backend(
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
    )
    config = EvaluationConfig(
        n_runs=args.n_runs,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        include_semantic=not args.no_semantic,
        bertscore_model=args.bertscore_model,
        max_workers=args.max_workers,
        seed=args.seed,
    )
    evaluator = PatentScoreEvaluator(backend=backend, config=config)

    if args.claim:
        result = evaluator.evaluate_claim(
            claim=args.claim,
            reference_claim=args.reference,
            claim_id=args.claim_id or "claim_0",
        )
        print(json.dumps(result.to_dict(include_raw_runs=args.include_raw_runs), indent=2))
        return 0

    if not args.input:
        raise SystemExit("Provide either --claim or --input <csv_path>.")

    df = pd.read_csv(args.input)
    if args.limit is not None:
        df = df.iloc[: args.limit].copy()

    if args.claim_col not in df.columns:
        raise SystemExit(
            f"Column '{args.claim_col}' not found in {args.input}. "
            f"Available columns: {list(df.columns)}"
        )

    claims = df[args.claim_col].astype(str).tolist()
    references = (
        df[args.reference_col].astype(str).tolist()
        if args.reference_col and args.reference_col in df.columns
        else None
    )
    claim_ids = (
        df[args.id_col].astype(str).tolist()
        if args.id_col and args.id_col in df.columns
        else [f"claim_{i:04d}" for i in range(len(df))]
    )

    output_jsonl = Path(args.output) if args.output else None
    results = evaluator.evaluate_dataset(
        claims=claims,
        references=references,
        claim_ids=claim_ids,
        output_jsonl=output_jsonl,
        resume=not args.no_resume,
        include_raw_runs=args.include_raw_runs,
    )

    summary_rows = []
    for res in results:
        row = {
            "claim_id": res.claim_id,
            "patent_score": res.patent_score,
            "patent_score_avg": res.patent_score_avg,
        }
        row.update(res.component_scores)
        summary_rows.append(row)
    summary_df = pd.DataFrame(summary_rows)

    if args.summary_csv:
        summary_path = Path(args.summary_csv)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(summary_path, index=False)

    print(f"Evaluated {len(results)} claims.")
    print(summary_df.describe().round(4).to_string())

    if args.expert_col and args.expert_col in df.columns:
        expert_scores = df[args.expert_col].to_numpy(dtype=float)
        weighted_stats = compute_alignment_metrics(summary_df["patent_score"], expert_scores)
        avg_stats = compute_alignment_metrics(summary_df["patent_score_avg"], expert_scores)
        print("\nAlignment with expert scores:")
        print(
            f"  PatentScore      : r={weighted_stats.pearson_r:.4f} "
            f"(p={weighted_stats.pearson_p:.2e}), rho={weighted_stats.spearman_rho:.4f}, "
            f"tau={weighted_stats.kendall_tau:.4f}, MAE={weighted_stats.mae:.4f}"
        )
        print(
            f"  PatentScore Avg. : r={avg_stats.pearson_r:.4f} "
            f"(p={avg_stats.pearson_p:.2e}), rho={avg_stats.spearman_rho:.4f}, "
            f"tau={avg_stats.kendall_tau:.4f}, MAE={avg_stats.mae:.4f}"
        )
    return 0


def _cmd_ablate(args: argparse.Namespace) -> int:
    scores_path = Path(args.scores)
    if scores_path.suffix.lower() == ".jsonl":
        records = load_results_jsonl(scores_path)
        comp_df = pd.DataFrame(
            [{"claim_id": r.claim_id, **r.component_scores} for r in records]
        )
    else:
        comp_df = pd.read_csv(scores_path)

    if args.dataset:
        dataset_df = pd.read_csv(args.dataset)
        expert_scores = dataset_df[args.expert_col].iloc[: len(comp_df)].to_numpy(dtype=float)
    elif args.expert_col in comp_df.columns:
        expert_scores = comp_df[args.expert_col].to_numpy(dtype=float)
    else:
        raise SystemExit(
            f"Provide --dataset containing '{args.expert_col}' or include it in {scores_path}."
        )

    present = [c for c in ALL_METRICS if c in comp_df.columns]
    ablation = run_ablation_study(comp_df, expert_scores, components=present)
    table = ablation.to_dataframe()
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "baseline_r": ablation.baseline_r,
            "baseline_mae": ablation.baseline_mae,
            "weighted_r": ablation.weighted_r,
            "weighted_mae": ablation.weighted_mae,
            "derived_weights": ablation.derived_weights,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0


def _cmd_dataset_stats(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.dataset)
    rater_cols = list(args.rater_cols)
    missing = [c for c in rater_cols if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing rater columns {missing}. Available: {list(df.columns)}")

    ratings = df[rater_cols].to_numpy(dtype=float)
    irr = compute_inter_rater_reliability(
        ratings, rater_names=[f"E{i + 1}" for i in range(len(rater_cols))]
    )

    print(f"Dataset: {args.dataset}")
    print(f"Claims : {irr.n_items} | Raters: {irr.n_raters}")
    if args.expert_col in df.columns:
        mean_col = df[args.expert_col]
        print(
            f"Mean score: {mean_col.mean():.4f} (std={mean_col.std(ddof=1):.4f}, "
            f"min={mean_col.min():.4f}, max={mean_col.max():.4f})"
        )
    print("\nInter-rater reliability:")
    for pair, r_val in irr.pairwise_pearson.items():
        print(f"  Pearson {pair}: {r_val:.4f}")
    print(f"  Cronbach's alpha   : {irr.cronbach_alpha:.4f}")
    print(f"  ICC(3, k)          : {irr.icc_3k:.4f}")
    print(f"  Krippendorff alpha : {irr.krippendorff_alpha:.4f}")
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    backend = create_backend(
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
    )
    prompt = build_generation_prompt(
        title=args.title,
        abstract=args.abstract,
        description=args.description,
    )
    response = backend.generate(
        prompt,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )
    print(response.text.strip())
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="patentscore",
        description="PatentScore: Multi-dimensional Evaluation of LLM-Generated Patent Claims (EMNLP 2025).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # evaluate
    p_eval = sub.add_parser("evaluate", help="Evaluate a single claim or a CSV dataset.")
    p_eval.add_argument("--claim", type=str, help="Single patent Claim 1 text to evaluate.")
    p_eval.add_argument("--reference", type=str, default=None, help="Optional reference Claim 1 for M_BS.")
    p_eval.add_argument("--claim-id", type=str, default=None, help="Optional ID for single claim.")
    p_eval.add_argument("--input", type=str, help="Path to input CSV file (e.g., data/PatentScore.csv).")
    p_eval.add_argument("--claim-col", type=str, default="GPT-4 generated claims")
    p_eval.add_argument("--reference-col", type=str, default=None)
    p_eval.add_argument("--expert-col", type=str, default="Expert's mean score")
    p_eval.add_argument("--id-col", type=str, default=None)
    p_eval.add_argument("--limit", type=int, default=None, help="Evaluate only the first N rows.")
    p_eval.add_argument("--provider", type=str, default="openai", choices=["openai", "anthropic", "gemini"])
    p_eval.add_argument("--model", type=str, default=None, help="Model name (defaults to provider default).")
    p_eval.add_argument("--base-url", type=str, default=None, help="Custom OpenAI-compatible base URL.")
    p_eval.add_argument("--n-runs", type=int, default=10, help="Independent runs per LLM metric (paper default: 10).")
    p_eval.add_argument("--temperature", type=float, default=0.7)
    p_eval.add_argument("--max-tokens", type=int, default=1024)
    p_eval.add_argument("--max-workers", type=int, default=4)
    p_eval.add_argument("--seed", type=int, default=None)
    p_eval.add_argument("--no-semantic", action="store_true", help="Disable M_BS semantic scoring.")
    p_eval.add_argument("--bertscore-model", type=str, default="roberta-large")
    p_eval.add_argument("--output", type=str, default=None, help="Output JSONL checkpoint path.")
    p_eval.add_argument("--summary-csv", type=str, default=None, help="Optional summary CSV output path.")
    p_eval.add_argument("--no-resume", action="store_true", help="Overwrite existing JSONL instead of resuming.")
    p_eval.add_argument("--include-raw-runs", action="store_true", help="Store full LLM rationales in JSONL.")
    p_eval.set_defaults(func=_cmd_evaluate)

    # ablate
    p_abl = sub.add_parser("ablate", help="Run leave-one-component-out ablation and derive Eq. (2) weights.")
    p_abl.add_argument("--scores", type=str, required=True, help="JSONL or CSV containing component scores.")
    p_abl.add_argument("--dataset", type=str, default=None, help="Dataset CSV with expert scores.")
    p_abl.add_argument("--expert-col", type=str, default="Expert's mean score")
    p_abl.add_argument("--output-json", type=str, default=None, help="Optional path to save derived weights JSON.")
    p_abl.set_defaults(func=_cmd_ablate)

    # dataset-stats
    p_stats = sub.add_parser("dataset-stats", help="Inspect benchmark CSV and compute inter-rater reliability.")
    p_stats.add_argument("--dataset", type=str, default="data/PatentScore.csv")
    p_stats.add_argument(
        "--rater-cols",
        nargs="+",
        default=["Rating by Expert 1", "Rating by Expert 2", "Rating by Expert 3"],
    )
    p_stats.add_argument("--expert-col", type=str, default="Expert's mean score")
    p_stats.set_defaults(func=_cmd_dataset_stats)

    # generate
    p_gen = sub.add_parser("generate", help="Draft Claim 1 using the Appendix B prompt.")
    p_gen.add_argument("--title", type=str, required=True)
    p_gen.add_argument("--abstract", type=str, required=True)
    p_gen.add_argument("--description", type=str, required=True)
    p_gen.add_argument("--provider", type=str, default="openai", choices=["openai", "anthropic", "gemini"])
    p_gen.add_argument("--model", type=str, default="gpt-4o-mini")
    p_gen.add_argument("--base-url", type=str, default=None)
    p_gen.add_argument("--temperature", type=float, default=0.7)
    p_gen.add_argument("--max-tokens", type=int, default=1024)
    p_gen.set_defaults(func=_cmd_generate)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
