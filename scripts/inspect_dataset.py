#!/usr/bin/env python
"""Inspect the PatentScore benchmark CSV and report inter-rater reliability.

Example:
    python scripts/inspect_dataset.py --dataset data/PatentScore.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from patentscore.analysis import compute_inter_rater_reliability


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect PatentScore benchmark statistics and inter-rater reliability."
    )
    parser.add_argument("--dataset", type=str, default="data/PatentScore.csv")
    parser.add_argument("--claim-col", type=str, default="GPT-4 generated claims")
    parser.add_argument(
        "--rater-cols",
        nargs="+",
        default=["Rating by Expert 1", "Rating by Expert 2", "Rating by Expert 3"],
    )
    parser.add_argument("--expert-col", type=str, default="Expert's mean score")
    args = parser.parse_args()

    df = pd.read_csv(args.dataset)
    missing = [c for c in [args.claim_col, *args.rater_cols, args.expert_col] if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing expected columns {missing}. Available: {list(df.columns)}")

    claims = df[args.claim_col].astype(str)
    word_counts = claims.str.split().str.len()
    char_counts = claims.str.len()

    print(f"Dataset path  : {args.dataset}")
    print(f"Total claims  : {len(df)} (unique: {claims.nunique()})")
    print(
        f"Claim length  : {word_counts.mean():.1f} words "
        f"(median={word_counts.median():.0f}, min={word_counts.min()}, max={word_counts.max()}); "
        f"{char_counts.mean():.1f} chars"
    )
    mean_scores = df[args.expert_col]
    print(
        f"Expert mean   : {mean_scores.mean():.4f} (std={mean_scores.std(ddof=1):.4f}, "
        f"min={mean_scores.min():.4f}, max={mean_scores.max():.4f})"
    )

    print("\nPer-expert rating distributions:")
    for idx, col in enumerate(args.rater_cols, start=1):
        counts = df[col].value_counts().sort_index().to_dict()
        print(f"  E{idx} ({col}): {counts}")

    ratings = df[args.rater_cols].to_numpy(dtype=float)
    irr = compute_inter_rater_reliability(
        ratings, rater_names=[f"E{i + 1}" for i in range(len(args.rater_cols))]
    )
    print("\nInter-rater reliability on released CSV:")
    for pair, val in irr.pairwise_pearson.items():
        print(f"  Pearson {pair}      : {val:.4f}")
    print(f"  Cronbach's alpha   : {irr.cronbach_alpha:.4f}")
    print(f"  ICC(3, k)          : {irr.icc_3k:.4f}")
    print(f"  Krippendorff alpha : {irr.krippendorff_alpha:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
