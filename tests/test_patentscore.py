"""Offline unit and integration tests for the PatentScore package."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import pytest

from patentscore import (
    ALL_METRICS,
    CallableBackend,
    EvaluationConfig,
    LLM_METRICS,
    METRIC_PROMPTS,
    PAPER_WEIGHTS,
    PatentScoreEvaluator,
    ScoreParseError,
    aggregate_average_score,
    aggregate_weighted_score,
    build_evaluation_prompt,
    build_generation_prompt,
    compute_alignment_metrics,
    compute_cronbach_alpha,
    compute_icc_3k,
    compute_inter_rater_reliability,
    compute_krippendorff_alpha_interval,
    load_results_jsonl,
    normalize_weights,
    parse_score,
    rescale_bertscore,
    run_ablation_study,
)
from patentscore.baselines import (
    compute_bleu,
    compute_cosine_similarity,
    compute_rouge_l,
    evaluate_baselines,
)
from patentscore.cli import main as cli_main
from patentscore.semantic import BERTScoreScorer

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = REPO_ROOT / "data" / "PatentScore.csv"


def test_paper_weights_exact_eq4() -> None:
    expected = {
        "M_CS": 0.166,
        "M_CP": 0.171,
        "M_AB": 0.167,
        "M_ER": 0.163,
        "M_VU": 0.159,
        "M_AS": 0.173,
        "M_BS": 0.001,
    }
    assert PAPER_WEIGHTS == expected
    assert pytest.approx(sum(PAPER_WEIGHTS.values()), abs=1e-12) == 1.0


def test_normalize_weights_reference_free() -> None:
    norm = normalize_weights(PAPER_WEIGHTS, LLM_METRICS)
    assert set(norm.keys()) == set(LLM_METRICS)
    assert pytest.approx(sum(norm.values()), abs=1e-12) == 1.0
    assert pytest.approx(norm["M_AS"], rel=1e-6) == 0.173 / 0.999


def test_prompts_cover_all_six_llm_metrics() -> None:
    assert set(METRIC_PROMPTS.keys()) == set(LLM_METRICS)
    sample_claim = (
        "1. A device for processing data, comprising: a memory configured to store data; "
        "a processor coupled to the memory; and an interface connected to the processor."
    )
    for code in LLM_METRICS:
        prompt = build_evaluation_prompt(code, sample_claim)
        assert "Evaluation Procedure" in prompt
        assert "Final Scoring" in prompt
        assert sample_claim in prompt

    gen_prompt = build_generation_prompt(
        title="Biometric Processing Method",
        abstract="A method for processing biometric sensor data.",
        description="Sensor data is received, features are extracted, and a user is authenticated.",
    )
    assert "experienced patent attorney" in gen_prompt
    assert "Biometric Processing Method" in gen_prompt

    with pytest.raises(ValueError):
        build_evaluation_prompt("M_CS", "   ")


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Step 1... 1 point vs 5 points rubric discussion.\nFinal Score: 4", 4.0),
        ("Analysis complete.\n**Final Numerical Score: 5 points**", 5.0),
        ('{"analysis": "Good structure", "final_score": 3}', 3.0),
        ('Reasoning here.\n{"score": 4.5}', 4.5),
        ("Overall rating: 2/5", 2.0),
        ("The claim receives 3 out of 5.", 3.0),
        ("Step 1 done.\n4", 4.0),
    ],
)
def test_parse_score_valid_formats(text: str, expected: float) -> None:
    assert parse_score(text) == pytest.approx(expected)


@pytest.mark.parametrize("bad_text", ["", "   ", "Final Score: 0", "Final Score: 6", "No numeric rating."])
def test_parse_score_rejects_invalid(bad_text: str) -> None:
    with pytest.raises(ScoreParseError):
        parse_score(bad_text)


def test_rescale_bertscore_bounds() -> None:
    assert rescale_bertscore(0.0) == pytest.approx(1.0)
    assert rescale_bertscore(0.5) == pytest.approx(3.0)
    assert rescale_bertscore(1.0) == pytest.approx(5.0)
    assert rescale_bertscore(-0.2) == pytest.approx(1.0)
    assert rescale_bertscore(1.5) == pytest.approx(5.0)


def test_evaluator_seven_metrics_and_aggregation() -> None:
    score_by_heading: Dict[str, int] = {
        "Name: Patent Claim Structure": 4,
        "Name: Punctuation in Patent Claim": 5,
        "Name: Patent Claim Antecedent Basis": 3,
        "Name: Claim Inconsistent Element Referencing": 4,
        "Name: Claim Validity & Uniqueness": 2,
        "Name: Ambiguous Claim Scope": 5,
    }

    def fake_llm(prompt: str) -> str:
        for heading, val in score_by_heading.items():
            if heading in prompt:
                return f"Detailed 5-step analysis...\nFinal Score: {val}"
        raise AssertionError("Unexpected prompt")

    backend = CallableBackend(fake_llm, model="mock-gpt")
    semantic = BERTScoreScorer(similarity_fn=lambda cands, refs: [0.75 for _ in cands])
    config = EvaluationConfig(n_runs=3, max_workers=2, retry_delay=0.0)
    evaluator = PatentScoreEvaluator(backend=backend, config=config, semantic_scorer=semantic)

    res = evaluator.evaluate_claim(
        claim="1. A device comprising: a sensor; and a processor.",
        reference_claim="1. An apparatus comprising: a sensor; and a controller.",
        claim_id="US_TEST_001",
    )

    expected_components = {
        "M_CS": 4.0,
        "M_CP": 5.0,
        "M_AB": 3.0,
        "M_ER": 4.0,
        "M_VU": 2.0,
        "M_AS": 5.0,
        "M_BS": 4.0,  # 1 + 4 * 0.75
    }
    assert set(res.component_scores.keys()) == set(ALL_METRICS)
    for k, v in expected_components.items():
        assert res.component_scores[k] == pytest.approx(v)

    expected_weighted, _ = aggregate_weighted_score(expected_components, PAPER_WEIGHTS)
    expected_avg = aggregate_average_score(expected_components)
    assert res.patent_score == pytest.approx(expected_weighted, abs=1e-12)
    assert res.patent_score_avg == pytest.approx(expected_avg, abs=1e-12)
    assert res.components["M_CS"].n_runs == 3


def test_evaluator_retries_and_jsonl_resume(tmp_path: Path) -> None:
    calls = {"count": 0}

    def flaky_llm(prompt: str) -> str:
        calls["count"] += 1
        # Fail on the very first call to verify retry logic.
        if calls["count"] == 1:
            return "Malformed output with no rating"
        return "Final Score: 4"

    backend = CallableBackend(flaky_llm, model="flaky-mock")
    config = EvaluationConfig(n_runs=2, max_workers=1, max_retries=2, retry_delay=0.0)
    evaluator = PatentScoreEvaluator(backend=backend, config=config)

    jsonl_path = tmp_path / "run.jsonl"
    claims = [
        "1. A method comprising: receiving data; and outputting a signal.",
        "1. A system comprising: a memory; and a processor coupled to the memory.",
    ]

    first_pass = evaluator.evaluate_dataset(
        claims=claims,
        claim_ids=["c0", "c1"],
        output_jsonl=jsonl_path,
        resume=True,
        show_progress=False,
    )
    assert len(first_pass) == 2
    assert all("M_BS" not in r.component_scores for r in first_pass)
    assert all(pytest.approx(r.patent_score) == 4.0 for r in first_pass)
    calls_after_first = calls["count"]
    assert calls_after_first == 2 * 6 * 2 + 1  # 2 claims * 6 metrics * 2 runs + 1 retry

    # Second pass with resume=True must not issue any additional LLM calls.
    second_pass = evaluator.evaluate_dataset(
        claims=claims,
        claim_ids=["c0", "c1"],
        output_jsonl=jsonl_path,
        resume=True,
        show_progress=False,
    )
    assert calls["count"] == calls_after_first
    assert len(load_results_jsonl(jsonl_path)) == 2
    assert [r.claim_id for r in second_pass] == ["c0", "c1"]


def test_alignment_and_inter_rater_metrics() -> None:
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = np.array([1.2, 1.9, 3.1, 3.8, 5.0])
    align = compute_alignment_metrics(y_pred, y_true)
    assert align.pearson_r > 0.99
    assert align.spearman_rho == pytest.approx(1.0)
    assert align.kendall_tau == pytest.approx(1.0)
    assert align.mae == pytest.approx(0.12)

    # Perfect inter-rater agreement yields alpha = 1.0 and ICC = 1.0.
    perfect = np.array([[2, 2, 2], [3, 3, 3], [4, 4, 4], [5, 5, 5]], dtype=float)
    assert compute_cronbach_alpha(perfect) == pytest.approx(1.0)
    assert compute_icc_3k(perfect) == pytest.approx(1.0)
    assert compute_krippendorff_alpha_interval(perfect) == pytest.approx(1.0)


def test_ablation_study_recovers_signal_vs_noise_weights() -> None:
    rng = np.random.default_rng(42)
    n = 120
    expert = rng.uniform(1.5, 4.8, size=n)

    df = pd.DataFrame(
        {
            "M_CS": np.clip(expert + rng.normal(0, 0.25, n), 1, 5),
            "M_CP": np.clip(expert + rng.normal(0, 0.25, n), 1, 5),
            "M_AB": np.clip(expert + rng.normal(0, 0.30, n), 1, 5),
            "M_ER": np.clip(expert + rng.normal(0, 0.30, n), 1, 5),
            "M_VU": np.clip(expert + rng.normal(0, 0.35, n), 1, 5),
            "M_AS": np.clip(expert + rng.normal(0, 0.20, n), 1, 5),
            # Pure noise component should have near-zero or zero weight.
            "M_BS": rng.uniform(1.0, 5.0, size=n),
        }
    )

    ablation = run_ablation_study(df, expert)
    assert pytest.approx(sum(ablation.derived_weights.values()), abs=1e-12) == 1.0
    assert ablation.derived_weights["M_BS"] < ablation.derived_weights["M_AS"]
    assert ablation.weighted_r >= ablation.baseline_r
    table = ablation.to_dataframe()
    assert len(table) == len(ALL_METRICS) + 2


def test_baselines_offline_metrics() -> None:
    cands = [
        "1. A method for processing biometric data comprising receiving sensor data and authenticating a user.",
        "1. A device having a processor and a memory.",
        "1. An apparatus comprising a battery connected to a display.",
    ]
    refs = [
        "1. A method for processing biometric data, comprising: receiving sensor data; extracting features; and authenticating a user.",
        "1. A device comprising: a processor; and a memory coupled to the processor.",
        "1. A wireless sensor node comprising: a radio transceiver; and an antenna.",
    ]
    expert = [4.0, 3.0, 2.0]

    bleu = compute_bleu(cands, refs)
    rouge = compute_rouge_l(cands, refs)
    cos = compute_cosine_similarity(cands, refs)
    assert all(0.0 <= s <= 1.0 for s in bleu + rouge + cos)
    assert cos[0] > cos[2]

    table = evaluate_baselines(cands, refs, expert, include_bertscore=False)
    assert list(table["Metric"]) == ["BLEU", "ROUGE-L", "Cosine Sim"]


def test_released_dataset_integrity_and_cli(tmp_path: Path) -> None:
    assert DATASET_PATH.exists(), f"Missing benchmark dataset at {DATASET_PATH}"
    df = pd.read_csv(DATASET_PATH)
    assert len(df) == 400
    expected_cols = [
        "GPT-4 generated claims",
        "Rating by Expert 1",
        "Rating by Expert 2",
        "Rating by Expert 3",
        "Expert's mean score",
    ]
    assert list(df.columns) == expected_cols
    assert df.isna().sum().sum() == 0

    ratings = df[expected_cols[1:4]].to_numpy(dtype=float)
    assert np.allclose(df["Expert's mean score"].to_numpy(dtype=float), ratings.mean(axis=1), atol=1e-6)

    irr = compute_inter_rater_reliability(ratings)
    assert irr.n_items == 400
    assert irr.n_raters == 3
    assert 0.0 < irr.cronbach_alpha < 1.0
    assert 0.0 < irr.icc_3k < 1.0
    assert 0.0 < irr.krippendorff_alpha < 1.0

    # Smoke-test CLI dataset-stats and ablate subcommands.
    assert cli_main(["dataset-stats", "--dataset", str(DATASET_PATH)]) == 0

    synth_scores = tmp_path / "scores.csv"
    rng = np.random.default_rng(7)
    synth_df = pd.DataFrame(
        {m: np.clip(df["Expert's mean score"] + rng.normal(0, 0.2, 400), 1, 5) for m in ALL_METRICS}
    )
    synth_df.to_csv(synth_scores, index=False)
    out_json = tmp_path / "weights.json"
    assert (
        cli_main(
            [
                "ablate",
                "--scores",
                str(synth_scores),
                "--dataset",
                str(DATASET_PATH),
                "--output-json",
                str(out_json),
            ]
        )
        == 0
    )
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert pytest.approx(sum(payload["derived_weights"].values()), abs=1e-9) == 1.0
