# PatentScore Benchmark Dataset (`PatentScore.csv`)

This directory contains the expert-annotated benchmark released alongside **"PatentScore: Multi-dimensional Evaluation of LLM-Generated Patent Claims"** (Yoo, Xu, and Cao, EMNLP 2025 Main).

## Provenance and Construction

- **Source Corpus**: Harvard USPTO Patent Dataset (HUPD; Suzgun et al., 2022), patents filed in 2016 and 2017.
- **Technical Scope**: 400 patents balanced across International Patent Classification (IPC) Section A (*Human Necessities*, 200 patents) and Section G (*Physics*, 200 patents).
- **Generation Protocol**: Claim 1 for each patent was generated from its title, abstract, and detailed description using the Appendix B prompt (`patentscore.prompts.CLAIM_GENERATION_PROMPT`).
- **Expert Annotation Protocol**: Three domain experts (one patent law specialist and two technical experts with advanced degrees in electrical engineering and computer science) independently scored each claim under blind conditions on a 5-point Likert scale (`1 = poor` to `5 = excellent`), assessing structural compliance, legal clarity and precision, and technical completeness.

## Schema

`PatentScore.csv` is a UTF-8 CSV file with 400 rows and 5 columns (zero missing values):

| Column | Type | Description |
| :--- | :--- | :--- |
| `GPT-4 generated claims` | `string` | LLM-generated Claim 1 text (400 unique claims). |
| `Rating by Expert 1` | `int` | Independent 1–5 Likert rating by Expert 1. |
| `Rating by Expert 2` | `int` | Independent 1–5 Likert rating by Expert 2. |
| `Rating by Expert 3` | `int` | Independent 1–5 Likert rating by Expert 3. |
| `Expert's mean score` | `float` | Arithmetic mean of the three expert ratings (`(E1 + E2 + E3) / 3`). |

> **Note on reference claims.** The released CSV contains the 400 generated Claim 1 texts and expert annotations without the original HUPD human-authored reference claims. Consequently, running `patentscore evaluate` directly on `data/PatentScore.csv` operates in reference-free mode across the six structural and legal metrics ($M_{CS}, M_{CP}, M_{AB}, M_{ER}, M_{VU}, M_{AS}$), which account for `99.9%` of the paper's empirical weight (`0.999` renormalized to `1.000`). To include the semantic component $M_{BS}$ (weight `0.001`) or reference-based NLG baselines (BLEU, ROUGE-L, Cosine Similarity, BERTScore), supply a CSV containing a reference-claim column via `--reference-col`.

## Summary Statistics

Verified directly against `data/PatentScore.csv` via `python scripts/inspect_dataset.py`:

- **Rows**: 400 (400 unique claims, 0 nulls)
- **Claim Length**: mean `151.7` words (median `128`, min `13`, max `962`), mean `942.6` characters
- **Expert Mean Score**: mean `3.2250`, std `0.4260`, min `2.3333`, max `4.0000`

### Per-Expert Rating Counts

| Score | Expert 1 | Expert 2 | Expert 3 |
| :---: | ---: | ---: | ---: |
| 1 | 0 | 0 | 0 |
| 2 | 22 | 20 | 8 |
| 3 | 275 | 274 | 283 |
| 4 | 102 | 106 | 108 |
| 5 | 1 | 0 | 1 |

## License

Underlying patent application metadata derives from HUPD under CC BY 4.0. Please cite both the PatentScore EMNLP 2025 paper and HUPD (Suzgun et al., 2022) when using this benchmark.
