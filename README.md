# PatentScore: Multi-Dimensional Evaluation of LLM-Generated Patent Claims

📄 Paper: https://arxiv.org/pdf/2505.19345

PatentScore is a domain-specific evaluation framework for **patent claims**, where legal and structural reliability are essential. Traditional NLG metrics (BLEU, ROUGE, BERTScore) fail to evaluate legal constraints and structural validity necessary in patent drafting.  

PatentScore evaluates LLM-generated claims across **structural, legal, and semantic** dimensions, grounded in **WIPO** and **USPTO** guidelines.

---

## ✨ Key Features

- Patent drafting standard-based evaluation
- 7 metric components with weighted integration
- Expert-aligned score correlation:
  - **Pearson’s r = 0.819**
- Strong robustness across different LLMs

---

## 📌 Evaluation Dimensions

| Category | Metric | Description |
|---------|--------|-------------|
| Structural | MCS | Claim Structure |
| | MCP | Punctuation |
| | MAB | Antecedent Basis |
| Legal | MER | Element Referencing |
| | MVU | Validity & Uniqueness |
| | MAS | Ambiguous Scope |
| Semantic | MBS | Semantic Similarity (BERTScore-based) |

**Final Weighted Score**
PatentScore = Σ (wᵢ × Mᵢ)


---

## 📊 Experimental Results

| Metric | Pearson r | MAE |
|--------|----------:|----:|
| **PatentScore** | **0.819** | **0.568** |
| BERTScore | -0.161 | 1.975 |
| ROUGE-L | -0.159 | 2.499 |
| BLEU | -0.117 | 1.744 |

> Existing NLG evaluation metrics show negative alignment with expert judgments in patent evaluation.

---

## 🧠 Why PatentScore?

| Requirement | Standard Metrics | PatentScore |
|------------|:----------------:|:-----------:|
| Structural correctness | ❌ | ✅ |
| Legal enforceability | ❌ | ✅ |
| Element referencing | ❌ | ✅ |
| Semantic preservation | ✅ | ✅ |

---

## 🗂️ Dataset

- 400 Claim 1 text pairs from HUPD dataset  
- IPC Section A & G (Human Necessities / Physics)
- Human-written reference + GPT-4o-mini output
- Annotated by 3 experts

---

## 📦 Repository Structure

```bash
.
├── 📁 data/                # Claim pairs + expert annotations
├── 📁 metrics/             # 7 evaluation components
├── 📁 scripts/             # Evaluation & ablation scripts
└── 📁 results/             # Benchmark outputs
```

## 🔬 Citation

```bibtex
@article{Yoo2025PatentScore,
  title={PatentScore: Multi-dimensional Evaluation of LLM-generated Patent Claims},
  author={Yoo, Yongmin and Xu, Qiongkai and Cao, Longbing},
  year={2025}
}
