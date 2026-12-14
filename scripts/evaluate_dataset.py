#!/usr/bin/env python
"""Run PatentScore evaluation on a CSV dataset with JSONL checkpointing.

Example:
    python scripts/evaluate_dataset.py \
        --input data/PatentScore.csv \
        --provider openai \
        --model gpt-4o-mini \
        --n-runs 10 \
        --output outputs/patentscore_gpt4omini.jsonl \
        --summary-csv outputs/patentscore_gpt4omini.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly without installing the package.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from patentscore.cli import main


if __name__ == "__main__":
    sys.exit(main(["evaluate", *sys.argv[1:]]))
