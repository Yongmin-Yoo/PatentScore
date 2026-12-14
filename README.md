# PatentScore: Multi-dimensional Evaluation of LLM-Generated Patent Claims

[![EMNLP 2025](https://img.shields.io/badge/EMNLP%202025-Main%20Conference-1f4e79)](https://aclanthology.org/2025.emnlp-main.1564/)
[![arXiv](https://img.shields.io/badge/arXiv-2505.19345-b31b1b.svg)](https://arxiv.org/abs/2505.19345)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776ab.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official implementation and benchmark dataset for **"PatentScore: Multi-dimensional Evaluation of LLM-Generated Patent Claims"** by [Yongmin Yoo](https://yongmin-yoo.github.io/), Qiongkai Xu, and Longbing Cao (*Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing*, Main Conference, pp. 30727–30746).

## Overview

Patent claims act simultaneously as technical specifications and legally binding definitions of intellectual property boundaries. Conventional natural language generation (NLG) metrics such as BLEU, ROUGE-L, and BERTScore measure surface lexical overlap or contextual similarity, and consequently exhibit weak or negative correlation with domain expert judgments on patent claims.

**PatentScore** is a model-agnostic, multi-dimensional evaluation framework grounded in the WIPO Patent Drafting Manual and the USPTO Manual of Patent Examining Procedure (MPEP). It decomposes Claim 1 evaluation into seven component metrics spanning **structural**, **legal**, and **semantic** dimensions, averages ten independent Chain-of-Thought LLM assessments per structural and legal component to stabilize scoring, and aggregates all components using ablation-derived empirical weights.

## Evaluation Framework

### Dimensions and Component Metrics

| Dimension | Code | Component | Evaluation Focus | Prompt / Method | Weight ($w_i$) |
| :--- | :--- | :--- | :--- | :--- | ---: |
| Structural | $M_{CS}$ | Claim Structure | Preamble, transitional phrase, body elements, and functional linkages | Appendix A.1.1 | `0.166` |
| Structural | $M_{CP}$ | Claim Punctuation | Colon after transition, semicolons, conjunction placement, terminal period | Appendix A.1.2 | `0.171` |
| Structural | $M_{AB}$ | Antecedent Basis | Indefinite first mention (`a`/`an`) and definite subsequent reference (`the`/`said`) | Appendix A.1.4 | `0.167` |
| Legal | $M_{ER}$ | Element Referencing | Uniform terminology and unambiguous element cross-referencing | Appendix A.1.3 | `0.163` |
| Legal | $M_{VU}$ | Validity & Uniqueness | Technical feature specificity, differentiation, and non-contradiction | Appendix A.1.5 | `0.159` |
| Legal | $M_{AS}$ | Ambiguous Scope | Explicit protection boundaries without vague or overly broad wording | Appendix A.1.6 | `0.173` |
| Semantic | $M_{BS}$ | Semantic Similarity | BERTScore F1 between candidate and reference claim, rescaled to $[1, 5]$ | Section 3.1(c) | `0.001` |

### Score Rescaling and Aggregation

Each structural and legal component is scored on a $[1, 5]$ Likert scale using ten independent LLM runs averaged to reduce output variance. The semantic component $M_{BS}$ maps raw BERTScore F1 values from $[0, 1]$ to $[1, 5]$ via $M_{BS} = 1 + 4 \cdot \text{BERTScore}_{F1}$.

Component weights are derived via leave-one-component-out ablation relative to the equal-weight baseline (Section 3.4, Equations 1–2), where $\Delta r_i = r_{\text{full}} - r_i$ and $\Delta \text{MAE}_i = \text{MAE}_i - \text{MAE}_{\text{full}}$:

$$w_i = \frac{\Delta r_i + \Delta \text{MAE}_i}{\sum_{j=1}^{7} (\Delta r_j + \Delta \text{MAE}_j)}$$

Using the empirical weights from Equation (4), the composite PatentScore is computed as:

$$\text{PatentScore} = 0.166\,M_{CS} + 0.171\,M_{CP} + 0.167\,M_{AB} + 0.163\,M_{ER} + 0.159\,M_{VU} + 0.173\,M_{AS} + 0.001\,M_{BS}$$

> **Reference-free evaluation.** When human-authored reference claims are not supplied (such as when scoring `data/PatentScore.csv` directly), `PatentScoreEvaluator` automatically omits $M_{BS}$ and proportionally renormalizes the six structural and legal weights ($0.999 \to 1.000$).

## Benchmark Results (EMNLP 2025)

### Alignment with Expert Ratings (Table 3)

Evaluated on 400 Claim 1 items sampled from HUPD (2016–2017, IPC Sections A and G) and annotated independently by three domain experts (one patent law specialist and two electrical engineering / computer science researchers).

| Metric | Pearson $r$ | Spearman $\rho$ | Kendall $\tau$ | MAE |
| :--- | ---: | ---: | ---: | ---: |
| **PatentScore (Weighted)** | **0.819** | **0.813** | **0.665** | **0.568** |
| PatentScore Avg. (Equal Weights) | 0.818 | 0.793 | 0.551 | 0.568 |
| GPTScore | 0.013 | -0.004 | -0.003 | 1.408 |
| Cosine Similarity | -0.050 | 0.030 | 0.024 | 1.946 |
| BLEU | -0.117 | -0.089 | -0.065 | 1.744 |
| ROUGE-L | -0.159 | -0.112 | -0.080 | 2.499 |
| BERTScore | -0.161 | -0.163 | -0.130 | 1.975 |

Under identical evaluation conditions across alternative LLM backbones on the 400-claim benchmark, PatentScore achieves Pearson $r = 0.745$ with `Claude-3.5-Haiku` and $r = 0.731$ with `Gemini-1.5-Flash` (Section 5.1).

### Ablation Study (Table 4)

| Model | Pearson $r$ | MAE | Perf. Drop (%) | Derived Weight |
| :--- | ---: | ---: | :---: | ---: |
| Baseline (equal weights) | 0.818 | 0.568 | - | 1.000 |
| $- M_{CS}$ (Claim Structure) | 0.735 | 0.675 | 10.1 (18.8) | 0.166 |
| $- M_{CP}$ (Claim Punctuation) | 0.723 | 0.667 | 11.6 (17.4) | 0.171 |
| $- M_{AB}$ (Antecedent Basis) | 0.731 | 0.671 | 10.6 (18.1) | 0.167 |
| $- M_{ER}$ (Element Referencing) | 0.734 | 0.670 | 10.3 (18.0) | 0.163 |
| $- M_{VU}$ (Validity & Uniqueness) | 0.742 | 0.674 | 9.3 (18.7) | 0.159 |
| $- M_{AS}$ (Ambiguous Scope) | 0.729 | 0.677 | 10.9 (19.2) | 0.173 |
| $- M_{BS}$ (Semantic / BERTScore) | 0.817 | 0.569 | 0.1 (0.2) | 0.001 |

*Values in parentheses report the percentage increase in MAE when each component is removed.*

## Installation

```bash
git clone https://github.com/Yongmin-Yoo/PatentScore.git
cd PatentScore
pip install -e ".[openai]"
```

Optional extras can be installed according to your backend and benchmarking needs:

```bash
pip install -e ".[openai,semantic,baselines]"   # OpenAI + BERTScore + BLEU/ROUGE/Cosine
pip install -e ".[anthropic,gemini]"            # Additional LLM providers
pip install -e ".[all,dev]"                     # Full installation with pytest
```

Alternatively, install directly from `requirements.txt`:

```bash
pip install -r requirements.txt
```

Set the API key for your chosen evaluator backend:

```bash
export OPENAI_API_KEY="sk-..."        # OpenAI (default: gpt-4o-mini)
export ANTHROPIC_API_KEY="sk-ant-..." # Optional: Anthropic Claude
export GEMINI_API_KEY="..."           # Optional: Google Gemini
```

## Quick Start

### Python API

```python
from patentscore import EvaluationConfig, OpenAIBackend, PatentScoreEvaluator

backend = OpenAIBackend(model="gpt-4o-mini")
config = EvaluationConfig(
    n_runs=10,          # Paper protocol: 10 independent runs per LLM metric
    temperature=0.7,
    max_workers=4,
)
evaluator = PatentScoreEvaluator(backend=backend, config=config)

candidate_claim = (
    "1. A method for biometric processing, comprising: obtaining sensor data; "
    "processing features; and performing authentication."
)
reference_claim = (
    "1. A method for processing biometric data, comprising: receiving sensor data; "
    "extracting features; and authenticating a user."
)

# Full 7-component evaluation (includes rescaled BERTScore M_BS)
result = evaluator.evaluate_claim(
    claim=candidate_claim,
    reference_claim=reference_claim,
    claim_id="US20170123456",
)

print(f"PatentScore     : {result.patent_score:.3f}")
print(f"PatentScore Avg.: {result.patent_score_avg:.3f}")
print("Components      :", {k: round(v, 3) for k, v in result.component_scores.items()})
```

Any OpenAI-compatible local server (such as vLLM or Ollama) works by passing `base_url`:

```python
backend = OpenAIBackend(model="Qwen/Qwen2.5-7B-Instruct", base_url="http://localhost:8000/v1")
```

For custom HuggingFace pipelines or offline experiments, wrap any Python function with `CallableBackend`:

```python
from patentscore import CallableBackend
backend = CallableBackend(lambda prompt: my_model_generate(prompt), model="my-local-llm")
```

### Command-Line Interface & Scripts

Inspect the released benchmark dataset and expert score statistics:

```bash
python scripts/inspect_dataset.py --dataset data/PatentScore.csv
# or via installed CLI:
patentscore dataset-stats --dataset data/PatentScore.csv
```

Evaluate a single claim from the command line:

```bash
patentscore evaluate \
  --provider openai \
  --model gpt-4o-mini \
  --n-runs 10 \
  --claim "1. A device for processing data, comprising: a memory configured to store data; a processor coupled to the memory; and an interface connected to the processor."
```

Run dataset-scale evaluation with JSONL checkpoint/resume (safe to interrupt and restart without repeating finished claims):

```bash
python scripts/evaluate_dataset.py \
  --input data/PatentScore.csv \
  --provider openai \
  --model gpt-4o-mini \
  --n-runs 10 \
  --include-raw-runs \
  --output outputs/patentscore_gpt4omini.jsonl \
  --summary-csv outputs/patentscore_gpt4omini.csv
```

Reproduce the leave-one-component-out ablation table and Equation (2) weight derivation on any saved run:

```bash
python scripts/run_ablation.py \
  --scores outputs/patentscore_gpt4omini.jsonl \
  --dataset data/PatentScore.csv \
  --output-json outputs/ablation_weights.json
```

Benchmark conventional NLG baselines (BLEU, ROUGE-L, TF-IDF Cosine Similarity, BERTScore) when gold reference claims are present in your CSV:

```bash
python scripts/evaluate_baselines.py \
  --input path/to/claim_pairs.csv \
  --claim-col "GPT-4 generated claims" \
  --reference-col "Gold-Claim" \
  --expert-col "Expert's mean score"
```

Draft a Claim 1 from patent metadata using the Appendix B prompt:

```bash
patentscore generate \
  --provider openai \
  --model gpt-4o-mini \
  --title "Multiple component headgear system" \
  --abstract "..." \
  --description "..."
```

## Dataset

The released benchmark file [`data/PatentScore.csv`](data/PatentScore.csv) contains **400 LLM-generated Claim 1 texts** (sourced from HUPD patents filed in 2016–2017 across IPC Sections A and G) together with blind 5-point Likert ratings from three domain experts (`Rating by Expert 1`, `Rating by Expert 2`, `Rating by Expert 3`) and their mean (`Expert's mean score`).

See [`data/README.md`](data/README.md) for the complete dataset card, schema specification, and empirical summary statistics.

## Repository Structure

```text
PatentScore/
├── data/
│   ├── PatentScore.csv          # 400 LLM-generated Claim 1 texts with 3 expert ratings
│   └── README.md                # Dataset card, schema, and summary statistics
├── patentscore/
│   ├── __init__.py              # Public package exports
│   ├── config.py                # 7 metric definitions, Eq. (4) weights, EvaluationConfig
│   ├── prompts.py               # Verbatim Appendix A.1.1-A.1.6 and Appendix B prompts
│   ├── parser.py                # Robust [1, 5] score extraction from LLM outputs
│   ├── backends.py              # OpenAI, Anthropic, Gemini, and Callable LLM backends
│   ├── semantic.py              # BERTScore computation and [0, 1] -> [1, 5] rescaling
│   ├── evaluator.py             # Multi-run PatentScoreEvaluator with JSONL checkpoint/resume
│   ├── analysis.py              # Alignment (r, rho, tau, MAE), IRR, and Eq. (1-2) ablation
│   ├── baselines.py             # BLEU, ROUGE-L, Cosine Similarity, and BERTScore baselines
│   └── cli.py                   # `patentscore` CLI entrypoint
├── scripts/
│   ├── evaluate_dataset.py      # Batch dataset evaluation with checkpoint/resume
│   ├── run_ablation.py          # Leave-one-component-out ablation and weight derivation
│   ├── evaluate_baselines.py    # Comparative NLG baseline benchmarking
│   └── inspect_dataset.py       # Dataset integrity and inter-rater reliability audit
├── tests/
│   └── test_patentscore.py      # Offline unit and integration tests (no API key required)
├── pyproject.toml               # Package metadata and CLI entrypoint configuration
├── requirements.txt             # Python dependencies
├── LICENSE                      # MIT License
└── README.md
```

## Testing

All core logic (prompt construction, score parsing, Equation 4 aggregation, retry and JSONL resume mechanics, statistical alignment, inter-rater reliability, ablation weight derivation, offline baseline metrics, and dataset integrity) can be verified locally without API keys:

```bash
pytest -v
```

## Citation

If you use PatentScore or the expert-annotated benchmark dataset in your research, please cite the EMNLP 2025 paper:

```bibtex
@inproceedings{yoo-etal-2025-patentscore,
    title = "{P}atent{S}core: Multi-dimensional Evaluation of {LLM}-Generated Patent Claims",
    author = "Yoo, Yongmin  and
      Xu, Qiongkai  and
      Cao, Longbing",
    editor = "Christodoulopoulos, Christos  and
      Chakraborty, Tanmoy  and
      Rose, Carolyn  and
      Peng, Violet",
    booktitle = "Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing",
    month = nov,
    year = "2025",
    address = "Suzhou, China",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2025.emnlp-main.1564/",
    doi = "10.18653/v1/2025.emnlp-main.1564",
    pages = "30727--30746",
    ISBN = "979-8-89176-332-6"
}
```

## License and Acknowledgments

The codebase in this repository is released under the [MIT License](LICENSE). Source patent texts used to construct the benchmark originate from the Harvard USPTO Patent Dataset (HUPD, CC BY 4.0).

This work was supported by the Australian Research Council (ARC) under projects LP230201022, DP240102050, and LE240100131.
