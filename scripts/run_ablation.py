#!/usr/bin/env python
"""Run leave-one-component-out ablation and derive Equation (2) weights (Table 4).

Example:
    python scripts/run_ablation.py \
        --scores outputs/patentscore_gpt4omini.jsonl \
        --dataset data/PatentScore.csv \
        --output-json outputs/ablation_weights.json
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from patentscore.cli import main


if __name__ == "__main__":
    sys.exit(main(["ablate", *sys.argv[1:]]))
