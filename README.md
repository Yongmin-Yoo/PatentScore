<div align="center">

# PatentScore: Multi-dimensional Evaluation of LLM-Generated Patent Claims

**Accepted to EMNLP 2025 (Main Conference)**<br>
<sub>[Yongmin Yoo](https://yongmin-yoo.github.io/), Qiongkai Xu, Longbing Cao &nbsp;·&nbsp; Frontier AI Research Centre, Macquarie University</sub>

<br>

[![EMNLP 2025](https://img.shields.io/badge/EMNLP%202025-Main%20Conference-1F4E79?style=for-the-badge)](https://aclanthology.org/2025.emnlp-main.1564/)
[![PDF](https://img.shields.io/badge/Paper-PDF-2EA44F?style=for-the-badge&logo=adobeacrobatreader&logoColor=white)](https://aclanthology.org/2025.emnlp-main.1564.pdf)
[![arXiv](https://img.shields.io/badge/arXiv-2505.19345-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2505.19345)
[![DOI](https://img.shields.io/badge/DOI-10.18653%2Fv1%2F2025.emnlp--main.1564-6F42C1?style=for-the-badge)](https://doi.org/10.18653/v1/2025.emnlp-main.1564)
[![License](https://img.shields.io/badge/License-MIT-555555?style=for-the-badge)](LICENSE)

<br>

**PatentScore** is the official implementation and expert-annotated benchmark
for *"PatentScore: Multi-dimensional Evaluation of LLM-Generated Patent Claims"*,
published in the *Proceedings of the 2025 Conference on Empirical Methods in
Natural Language Processing (EMNLP 2025 Main)*, pp. 30727–30746.

It decomposes Claim 1 evaluation into **structural**, **legal**, and **semantic**
dimensions grounded in WIPO and USPTO MPEP drafting standards, aligning closely
with domain expert judgments where conventional NLG metrics fail.

<br>

[**ACL Anthology**](https://aclanthology.org/2025.emnlp-main.1564/)
&nbsp;&nbsp;•&nbsp;&nbsp;
[**Official PDF**](https://aclanthology.org/2025.emnlp-main.1564.pdf)
&nbsp;&nbsp;•&nbsp;&nbsp;
[**arXiv**](https://arxiv.org/abs/2505.19345)
&nbsp;&nbsp;•&nbsp;&nbsp;
[**Dataset Card**](data/README.md)
&nbsp;&nbsp;•&nbsp;&nbsp;
[**Quick Start**](#quick-start)
&nbsp;&nbsp;•&nbsp;&nbsp;
[**Citation**](#citation)

</div>

---

## Why PatentScore?

Patent claims function simultaneously as technical specifications and legally
binding boundaries of intellectual property rights. Standard NLG metrics such
as BLEU, ROUGE-L, and BERTScore exhibit negative correlation with human patent
experts because they miss antecedent errors, malformed claim structure, and
overbroad legal scope.

<table>
<tr>
<td width="25%" align="center">
<strong>Structural precision</strong><br>
<sub>Claim structure, punctuation, and antecedent basis per WIPO/USPTO rules</sub>
</td>
<td width="25%" align="center">
<strong>Legal soundness</strong><br>
<sub>Element referencing, technical uniqueness, and scope ambiguity checks</sub>
</td>
<td width="25%" align="center">
<strong>Multi-run stability</strong><br>
<sub>Ten independent CoT evaluations averaged per component metric</sub>
</td>
<td width="25%" align="center">
<strong>Model-agnostic</strong><br>
<sub>Validated across GPT-4o-mini, Claude-3.5-Haiku, and Gemini-1.5-Flash</sub>
</td>
</tr>
</table>

> [!IMPORTANT]
> The released benchmark [`data/PatentScore.csv`](data/PatentScore.csv) contains
> 400 LLM-generated Claim 1 texts with blind ratings from three domain experts
> (without the original HUPD reference claims). Evaluating it directly runs in
> reference-free mode across the six structural and legal metrics
> ($w_{\text{struct+legal}} = 0.999 \to 1.000$). Supply `--reference-col` with
> gold claims to include the semantic component $M_{BS}$ ($w = 0.001$) and
> reference-based NLG baselines.

---

## Evaluation framework

PatentScore operationalizes patent claim quality through seven independent
component metrics across three dimensions, combining dedicated 5-step
Chain-of-Thought prompts (Appendices A.1.1–A.1.6) with linearly rescaled
BERTScore ($M_{BS} = 1 + 4 \cdot \text{BERTScore}_{F1} \in [1, 5]$).

| Dimension | Code | Component | Evaluation focus | Reference | Weight ($w_i$) |
|:--|:--|:--|:--|:--|--:|
| **Structural** | $M_{CS}$ | Claim Structure | Preamble, transitional phrase, body elements, and functional linkages | Appendix A.1.1 | `0.166` |
| **Structural** | $M_{CP}$ | Claim Punctuation | Colon after transition, semicolons, conjunction placement, terminal period | Appendix A.1.2 | `0.171` |
| **Structural** | $M_{AB}$ | Antecedent Basis | Indefinite first mention (`a`/`an`) and definite subsequent reference (`the`/`said`) | Appendix A.1.4 | `0.167` |
| **Legal** | $M_{ER}$ | Element Referencing | Uniform component terminology and unambiguous cross-referencing | Appendix A.1.3 | `0.163` |
| **Legal** | $M_{VU}$ | Validity & Uniqueness | Technical feature differentiation without contradictions or repetition | Appendix A.1.5 | `0.159` |
| **Legal** | $M_{AS}$ | Ambiguous Scope | Explicit protection boundaries without vague or overbroad phrasing | Appendix A.1.6 | `0.173` |
| **Semantic** | $M_{BS}$ | Semantic Similarity | Contextual BERTScore F1 linearly rescaled from $[0, 1]$ to $[1, 5]$ | Section 3.1(c) | `0.001` |

### Ablation-derived weighting and score integration

Component weights reflect each metric's empirical contribution measured via
leave-one-component-out ablation relative to the equal-weight baseline
(Section 3.4, Equations 1–2), where $\Delta r_i = r_{\text{full}} - r_i$ and
$\Delta \text{MAE}_i = \text{MAE}_i - \text{MAE}_{\text{full}}$:

$$w_i = \frac{\Delta r_i + \Delta \text{MAE}_i}{\sum_{j=1}^{7}(\Delta r_j + \Delta \text{MAE}_j)}$$

Using the empirically derived weights from Equation (4), the composite score is:

$$\text{PatentScore} = 0.166\,M_{CS} + 0.171\,M_{CP} + 0.167\,M_{AB} + 0.163\,M_{ER} + 0.159\,M_{VU} + 0.173\,M_{AS} + 0.001\,M_{BS}$$

---

## Main results

All headline numbers below reproduce the published **EMNLP 2025** results on the
400-claim HUPD benchmark (IPC Sections A and G) annotated by one patent law
expert and two engineering / computer science researchers.

<table>
<tr>
<td width="25%" align="center">
<strong>Pearson correlation (<em>r</em>)</strong><br>
<code>0.819</code><br>
<sub>vs. -0.161 BERTScore</sub>
</td>
<td width="25%" align="center">
<strong>Rank correlation (&rho; / &tau;)</strong><br>
<code>0.813 / 0.665</code><br>
<sub>Spearman &rho; / Kendall &tau;</sub>
</td>
<td width="25%" align="center">
<strong>Mean absolute error</strong><br>
<code>0.568</code><br>
<sub>vs. 2.499 ROUGE-L</sub>
</td>
<td width="25%" align="center">
<strong>Cross-model <em>r</em></strong><br>
<code>0.745 / 0.731</code><br>
<sub>Claude-3.5-Haiku / Gemini-1.5-Flash</sub>
</td>
</tr>
</table>

### Alignment with expert annotations (Table 3)

| Metric | Pearson $r$ | Spearman $\rho$ | Kendall $\tau$ | MAE |
|:--|--:|--:|--:|--:|
| **PatentScore (Weighted)** | **0.819** | **0.813** | **0.665** | **0.568** |
| PatentScore Avg. (Equal Weights) | 0.818 | 0.793 | 0.551 | 0.568 |
| GPTScore | 0.013 | -0.004 | -0.003 | 1.408 |
| Cosine Similarity | -0.050 | 0.030 | 0.024 | 1.946 |
| BLEU | -0.117 | -0.089 | -0.065 | 1.744 |
| ROUGE-L | -0.159 | -0.112 | -0.080 | 2.499 |
| BERTScore | -0.161 | -0.163 | -0.130 | 1.975 |

### Leave-one-component-out ablation study (Table 4)

| Model | Pearson $r$ | MAE | Perf. Drop (%) | Derived Weight |
|:--|--:|--:|:--:|--:|
| Baseline (equal weights) | 0.818 | 0.568 | - | 1.000 |
| $- M_{CS}$ (Claim Structure) | 0.735 | 0.675 | 10.1 (18.8) | 0.166 |
| $- M_{CP}$ (Claim Punctuation) | 0.723 | 0.667 | 11.6 (17.4) | 0.171 |
| $- M_{AB}$ (Antecedent Basis) | 0.731 | 0.671 | 10.6 (18.1) | 0.167 |
| $- M_{ER}$ (Element Referencing) | 0.734 | 0.670 | 10.3 (18.0) | 0.163 |
| $- M_{VU}$ (Validity & Uniqueness) | 0.742 | 0.674 | 9.3 (18.7) | 0.159 |
| $- M_{AS}$ (Ambiguous Scope) | 0.729 | 0.677 | 10.9 (19.2) | 0.173 |
| $- M_{BS}$ (Semantic / BERTScore) | 0.817 | 0.569 | 0.1 (0.2) | 0.001 |

<sub>Values in parentheses report the percentage increase in MAE when the corresponding component is removed.</sub>

<details>
<summary><strong>Example benchmark entry (Table 2)</strong></summary>

<br>

| Field | Content |
|:--|:--|
| **Patent Number** | `US20170123456` |
| **Gold-Claim** | A method for processing biometric data, comprising: receiving sensor data; extracting features; and authenticating a user. |
| **LLM-Claim** | A method for biometric processing, comprising: obtaining sensor data; processing features; and performing authentication. |
| **Expert Scores** | `E1: 3.0`, `E2: 4.0`, `E3: 3.0` (**Mean: 3.33**) |

</details>

---

## Quick start

### Installation

```bash
git clone https://github.com/Yongmin-Yoo/PatentScore.git
cd PatentScore
pip install -e ".[openai]"
```

Install optional extras as needed:

```bash
pip install -e ".[openai,semantic,baselines]"   # OpenAI + BERTScore + BLEU / ROUGE / Cosine
pip install -e ".[anthropic,gemini]"            # Anthropic Claude and Google Gemini backends
pip install -e ".[all,dev]"                     # Full suite with pytest
```

Export the API key for your selected evaluator provider:

```bash
export OPENAI_API_KEY="sk-..."        # Primary evaluator (gpt-4o-mini)
export ANTHROPIC_API_KEY="sk-ant-..." # Optional: Anthropic Claude
export GEMINI_API_KEY="..."           # Optional: Google Gemini
```

### Python API

```python
from patentscore import EvaluationConfig, OpenAIBackend, PatentScoreEvaluator

backend = OpenAIBackend(model="gpt-4o-mini")
config = EvaluationConfig(n_runs=10, temperature=0.7, max_workers=4)
evaluator = PatentScoreEvaluator(backend=backend, config=config)

result = evaluator.evaluate_claim(
    claim=(
        "1. A method for biometric processing, comprising: obtaining sensor data; "
        "processing features; and performing authentication."
    ),
    reference_claim=(
        "1. A method for processing biometric data, comprising: receiving sensor data; "
        "extracting features; and authenticating a user."
    ),
    claim_id="US20170123456",
)

print(f"PatentScore     : {result.patent_score:.3f}")
print(f"PatentScore Avg.: {result.patent_score_avg:.3f}")
print("Components      :", {k: round(v, 3) for k, v in result.component_scores.items()})
```

OpenAI-compatible local servers (vLLM, Ollama, LiteLLM) and custom Python
callables are supported directly:

```python
from patentscore import CallableBackend, OpenAIBackend

# Local vLLM / Ollama server
local_backend = OpenAIBackend(
    model="Qwen/Qwen2.5-7B-Instruct",
    base_url="http://localhost:8000/v1",
)

# Custom Python function or HuggingFace pipeline
custom_backend = CallableBackend(lambda prompt: my_generate(prompt), model="custom-llm")
```

---

## Reproducing experiments

### Representative entry points

```bash
# 1. Inspect the 400-claim benchmark and compute expert statistics
python scripts/inspect_dataset.py --dataset data/PatentScore.csv

# 2. Evaluate all 400 claims with JSONL checkpointing and automatic resume
python scripts/evaluate_dataset.py \
  --input data/PatentScore.csv \
  --provider openai \
  --model gpt-4o-mini \
  --n-runs 10 \
  --include-raw-runs \
  --output outputs/patentscore_gpt4omini.jsonl \
  --summary-csv outputs/patentscore_gpt4omini.csv

# 3. Reproduce Table 4 leave-one-component-out ablation and Eq. (2) weights
python scripts/run_ablation.py \
  --scores outputs/patentscore_gpt4omini.jsonl \
  --dataset data/PatentScore.csv \
  --output-json outputs/ablation_weights.json

# 4. Benchmark NLG baselines (requires a CSV containing reference claims)
python scripts/evaluate_baselines.py \
  --input path/to/claim_pairs.csv \
  --claim-col "GPT-4 generated claims" \
  --reference-col "Gold-Claim" \
  --expert-col "Expert's mean score"
```

The installed `patentscore` CLI exposes the same workflows plus Claim 1 drafting
via the Appendix B prompt:

```bash
patentscore evaluate --claim "1. A device comprising: a memory; and a processor coupled to the memory."
patentscore generate --title "..." --abstract "..." --description "..."
patentscore dataset-stats --dataset data/PatentScore.csv
```

> [!NOTE]
> `evaluate_dataset.py` flushes each completed claim to `--output` (JSONL)
> immediately and skips completed `claim_id` entries when rerun. Passing
> `--include-raw-runs` preserves all ten raw CoT outputs, parsed run scores,
> token counts, and finish reasons for zero-cost offline reanalysis.

### Offline verification

Run the full unit and integration test suite locally without API keys:

```bash
pytest -v
```

---

## Benchmark dataset

| Property | Value |
|:--|:--|
| **File** | [`data/PatentScore.csv`](data/PatentScore.csv) |
| **Source** | Harvard USPTO Patent Dataset (HUPD; 2016–2017 filings) |
| **Domain coverage** | 400 Claim 1 items (200 IPC Section A + 200 IPC Section G) |
| **Annotations** | 3 blind domain experts (`1`–`5` Likert scale) + mean score |
| **Claim length** | Mean `151.7` words (median `128`, range `13`–`962`) |
| **Expert mean score** | Mean `3.225` (std `0.426`, range `2.333`–`4.000`) |

For the complete column schema, per-expert rating distributions, and dataset
notes, see [`data/README.md`](data/README.md).

---

## Repository structure

```text
.
├── data/
│   ├── PatentScore.csv          400 LLM-generated Claim 1 items with expert ratings
│   └── README.md                Dataset card, schema, and summary statistics
├── patentscore/
│   ├── __init__.py              Public package exports
│   ├── config.py                7 metric definitions, Eq. (4) weights, EvaluationConfig
│   ├── prompts.py               Verbatim Appendix A.1.1-A.1.6 and Appendix B prompts
│   ├── parser.py                Robust [1, 5] score parser for CoT and JSON outputs
│   ├── backends.py              OpenAI, Anthropic, Gemini, and Callable LLM backends
│   ├── semantic.py              BERTScore F1 scorer with [0, 1] -> [1, 5] rescaling
│   ├── evaluator.py             Multi-run evaluator with JSONL checkpoint and resume
│   ├── analysis.py              Alignment (r, rho, tau, MAE), IRR, and Eq. (1-2) ablation
│   ├── baselines.py             BLEU, ROUGE-L, Cosine Similarity, and BERTScore baselines
│   └── cli.py                   patentscore command-line interface
├── scripts/
│   ├── evaluate_dataset.py      End-to-end batch evaluation with checkpointing
│   ├── run_ablation.py          Table 4 leave-one-out ablation and weight derivation
│   ├── evaluate_baselines.py    Table 3 conventional NLG baseline benchmarking
│   └── inspect_dataset.py       Dataset audit and inter-rater reliability report
├── tests/
│   └── test_patentscore.py      Offline unit and integration test suite
├── pyproject.toml               Package metadata and CLI entrypoint
├── requirements.txt             Python dependencies
├── LICENSE                      MIT License
└── README.md                    Project overview
```

---

## Limitations

As discussed in the paper, PatentScore has several scope boundaries to keep in
mind when deploying or extending the framework:

- **Domain and time period**: The benchmark covers 400 USPTO applications from
  2016–2017 in IPC Sections A and G.
- **Intrinsic quality focus**: PatentScore evaluates structural, legal, and
  semantic quality of Claim 1 itself rather than extrinsic patentability against
  prior-art corpora.
- **LLM evaluator variance**: Scores from hosted API models can vary slightly
  across model snapshots; recording raw JSONL traces (`--include-raw-runs`) is
  recommended for exact reproducibility.

---

## Paper

This repository hosts the official implementation, Appendix A/B prompts, and
expert-annotated benchmark dataset for:

> **PatentScore: Multi-dimensional Evaluation of LLM-Generated Patent Claims**<br>
> [Yongmin Yoo](https://yongmin-yoo.github.io/), Qiongkai Xu, and Longbing Cao<br>
> *Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing (EMNLP 2025 Main Conference)*, Suzhou, China, November 4–9, 2025, pp. 30727–30746.

| Resource | Link |
|:--|:--|
| **ACL Anthology** | [aclanthology.org/2025.emnlp-main.1564](https://aclanthology.org/2025.emnlp-main.1564/) |
| **Official PDF** | [aclanthology.org/2025.emnlp-main.1564.pdf](https://aclanthology.org/2025.emnlp-main.1564.pdf) |
| **DOI** | [10.18653/v1/2025.emnlp-main.1564](https://doi.org/10.18653/v1/2025.emnlp-main.1564) |
| **arXiv Preprint** | [arxiv.org/abs/2505.19345](https://arxiv.org/abs/2505.19345) ([PDF](https://arxiv.org/pdf/2505.19345)) |
| **BibTeX File** | [aclanthology.org/2025.emnlp-main.1564.bib](https://aclanthology.org/2025.emnlp-main.1564.bib) |

---

## Citation

If you use PatentScore or the expert-annotated benchmark in your research,
please cite our EMNLP 2025 paper:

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

---

## License and acknowledgments

The source code in this repository is released under the [MIT License](LICENSE).
Underlying patent application texts used to construct the benchmark originate
from the Harvard USPTO Patent Dataset (HUPD, CC BY 4.0).

This work was supported by the Australian Research Council (ARC) under projects
LP230201022, DP240102050, and LE240100131.

---

<div align="center">

**PatentScore · Multi-dimensional evaluation for LLM-generated patent claims**

[ACL Anthology](https://aclanthology.org/2025.emnlp-main.1564/)
&nbsp;•&nbsp;
[PDF](https://aclanthology.org/2025.emnlp-main.1564.pdf)
&nbsp;•&nbsp;
[arXiv](https://arxiv.org/abs/2505.19345)
&nbsp;•&nbsp;
[Dataset Card](data/README.md)
&nbsp;•&nbsp;
[MIT License](LICENSE)

</div>
