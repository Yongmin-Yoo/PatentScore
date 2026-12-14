#!/usr/bin/env python
"""Benchmark conventional NLG metrics (BLEU, ROUGE-L, Cosine Sim, BERTScore).

Requires a CSV containing generated claims, human-authored reference claims,
and expert scores.

Example:
    python scripts/evaluate_baselines.py \
        --input path/to/claim_pairs.csv \
        --claim-col "GPT-4 generated claims" \
        --reference-col "Gold-Claim" \
        --expert-col "Expert's mean score"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from patentscore.baselines import evaluate_baselines


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate conventional NLG baseline metrics against expert ratings (Table 3)."
    )
    parser.add_argument("--input", type=str, required=True, help="CSV with candidate, reference, and expert columns.")
    parser.add_argument("--claim-col", type=str, default="GPT-4 generated claims")
    parser.add_argument("--reference-col", type=str, default="Gold-Claim")
    parser.add_argument("--expert-col", type=str, default="Expert's mean score")
    parser.add_argument("--no-bertscore", action="store_true", help="Skip BERTScore (avoids downloading RoBERTa).")
    parser.add_argument("--bertscore-model", type=str, default="roberta-large")
    parser.add_argument("--device", type=str, default=None, help="Torch device for BERTScore (e.g., cuda, cpu).")
    parser.add_argument("--output-csv", type=str, default=None, help="Optional path to save results table CSV.")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    for col in (args.claim_col, args.reference_col, args.expert_col):
        if col not in df.columns:
            raise SystemExit(
                f"Required column '{col}' not found in {args.input}. Available: {list(df.columns)}"
            )

    table = evaluate_baselines(
        candidates=df[args.claim_col].astype(str).tolist(),
        references=df[args.reference_col].astype(str).tolist(),
        expert_scores=df[args.expert_col].to_numpy(dtype=float),
        include_bertscore=not args.no_bertscore,
        bertscore_model=args.bertscore_model,
        device=args.device,
    )
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    if args.output_csv:
        out_path = Path(args.output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out_path, index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
