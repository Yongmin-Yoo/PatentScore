<div align="center">

# PatentScore Benchmark Dataset

[![EMNLP 2025](https://img.shields.io/badge/EMNLP%202025-Main%20Conference-1F4E79?style=for-the-badge)](https://aclanthology.org/2025.emnlp-main.1564/)
[![Claims](https://img.shields.io/badge/Claims-400%20Claim%201-2EA44F?style=for-the-badge)](PatentScore.csv)
[![Experts](https://img.shields.io/badge/Annotators-3%20Domain%20Experts-3776AB?style=for-the-badge)](PatentScore.csv)
[![Source](https://img.shields.io/badge/Source-HUPD%20%282016--2017%29-6F42C1?style=for-the-badge)](https://arxiv.org/abs/2207.04043)

<br>

Expert-annotated benchmark dataset released with
[**"PatentScore: Multi-dimensional Evaluation of LLM-Generated Patent Claims"**](https://aclanthology.org/2025.emnlp-main.1564/)
([PDF](https://aclanthology.org/2025.emnlp-main.1564.pdf) · [arXiv](https://arxiv.org/abs/2505.19345)),
published in *EMNLP 2025 Main Conference* (pp. 30727–30746).

</div>

---

## At a glance

<table>
<tr>
<td width="25%" align="center">
<strong>Claims</strong><br>
<code>400</code><br>
<sub>Unique LLM-generated Claim 1</sub>
</td>
<td width="25%" align="center">
<strong>IPC coverage</strong><br>
<code>A &amp; G</code><br>
<sub>200 Human Necessities / 200 Physics</sub>
</td>
<td width="25%" align="center">
<strong>Mean length</strong><br>
<code>151.7 words</code><br>
<sub>Median 128 (range 13–962)</sub>
</td>
<td width="25%" align="center">
<strong>Expert mean</strong><br>
<code>3.225 ± 0.426</code><br>
<sub>5-point Likert scale (2.33–4.00)</sub>
</td>
</tr>
</table>

---

## Provenance and annotation protocol

- **Source corpus**: Harvard USPTO Patent Dataset (HUPD; Suzgun et al., 2022),
  patents filed in 2016 and 2017.
- **Technical scope**: 400 patents balanced across IPC Section A (*Human
  Necessities*, 200 patents) and Section G (*Physics*, 200 patents).
- **Generation protocol**: Each Claim 1 was drafted from the patent's title,
  abstract, and detailed description using the Appendix B prompt
  (`patentscore.prompts.CLAIM_GENERATION_PROMPT`).
- **Expert evaluation**: Three domain experts (one patent law specialist and two
  researchers holding advanced degrees in electrical engineering and computer
  science) independently rated each claim under blind conditions on a 5-point
  Likert scale (`1 = poor` to `5 = excellent`), assessing structural compliance,
  legal clarity and precision, and technical completeness.

---

## Schema

[`PatentScore.csv`](PatentScore.csv) is a UTF-8 CSV file with 400 rows and 5
columns (zero missing values):

| Column | Type | Description |
|:--|:--|:--|
| `GPT-4 generated claims` | `string` | LLM-generated Claim 1 text (400 unique claims) |
| `Rating by Expert 1` | `int` | Independent 1–5 Likert rating by Expert 1 |
| `Rating by Expert 2` | `int` | Independent 1–5 Likert rating by Expert 2 |
| `Rating by Expert 3` | `int` | Independent 1–5 Likert rating by Expert 3 |
| `Expert's mean score` | `float` | Arithmetic mean `(E1 + E2 + E3) / 3` |

> [!NOTE]
> The released CSV includes the 400 generated Claim 1 texts and expert scores
> without the original HUPD human-authored reference claims. Evaluating
> `data/PatentScore.csv` directly therefore runs in reference-free mode across
> the six structural and legal metrics ($M_{CS}, M_{CP}, M_{AB}, M_{ER}, M_{VU}, M_{AS}$),
> which account for 99.9% of the paper's empirical weight (`0.999` renormalized
> to `1.000`). To include $M_{BS}$ (`0.001`) or reference-based NLG baselines,
> pass a CSV containing reference claims via `--reference-col`.

---

## Per-expert rating distribution

Verified directly against [`PatentScore.csv`](PatentScore.csv) via
`python scripts/inspect_dataset.py`:

| Likert score | Expert 1 | Expert 2 | Expert 3 |
|:--:|--:|--:|--:|
| 1 | 0 | 0 | 0 |
| 2 | 22 | 20 | 8 |
| 3 | 275 | 274 | 283 |
| 4 | 102 | 106 | 108 |
| 5 | 1 | 0 | 1 |

---

## License and attribution

Underlying patent metadata derives from the Harvard USPTO Patent Dataset (HUPD)
under CC BY 4.0. Please cite both the PatentScore EMNLP 2025 paper and HUPD
(Suzgun et al., 2022) when using this benchmark.
