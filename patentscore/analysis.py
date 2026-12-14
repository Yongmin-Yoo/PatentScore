"""Statistical verification, inter-rater reliability, and ablation weighting.

Implements:
- Section 4.3 / Table 3: Pearson's r, Spearman's rho, Kendall's tau, and MAE
- Section 5.2: Pairwise Pearson r, Cronbach's alpha, ICC(3, k), Krippendorff's alpha
- Section 3.4 / Table 4 (Eqs. 1-4): Leave-one-component-out ablation and weight derivation
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr, spearmanr

from patentscore.config import ALL_METRICS


@dataclass(frozen=True)
class AlignmentResult:
    """Human-alignment verification metrics (Section 4.3, Table 3)."""

    n: int
    pearson_r: float
    pearson_p: float
    spearman_rho: float
    spearman_p: float
    kendall_tau: float
    kendall_p: float
    mae: float
    rmse: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "n": self.n,
            "pearson_r": self.pearson_r,
            "pearson_p": self.pearson_p,
            "spearman_rho": self.spearman_rho,
            "spearman_p": self.spearman_p,
            "kendall_tau": self.kendall_tau,
            "kendall_p": self.kendall_p,
            "mae": self.mae,
            "rmse": self.rmse,
        }


@dataclass(frozen=True)
class InterRaterResult:
    """Inter-rater reliability summary across human experts (Section 5.2)."""

    n_items: int
    n_raters: int
    pairwise_pearson: Dict[str, float]
    pairwise_min: float
    pairwise_max: float
    cronbach_alpha: float
    icc_3k: float
    krippendorff_alpha: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "n_items": self.n_items,
            "n_raters": self.n_raters,
            "pairwise_pearson": dict(self.pairwise_pearson),
            "pairwise_min": self.pairwise_min,
            "pairwise_max": self.pairwise_max,
            "cronbach_alpha": self.cronbach_alpha,
            "icc_3k": self.icc_3k,
            "krippendorff_alpha": self.krippendorff_alpha,
        }


@dataclass(frozen=True)
class AblationRow:
    """Single leave-one-component-out ablation entry (Table 4)."""

    removed_component: str
    pearson_r: float
    mae: float
    delta_r: float
    delta_mae: float
    r_drop_pct: float
    mae_increase_pct: float
    derived_weight: float


@dataclass(frozen=True)
class AblationStudyResult:
    """Complete leave-one-component-out ablation study and derived weights."""

    baseline_r: float
    baseline_mae: float
    weighted_r: float
    weighted_mae: float
    derived_weights: Dict[str, float]
    rows: List[AblationRow]

    def to_dataframe(self) -> pd.DataFrame:
        records = [
            {
                "Model": "Baseline (equal weights)",
                "Corr. (r)": self.baseline_r,
                "MAE": self.baseline_mae,
                "Delta r": 0.0,
                "Delta MAE": 0.0,
                "r Drop (%)": 0.0,
                "MAE Inc. (%)": 0.0,
                "Weight": 1.0,
            }
        ]
        for row in self.rows:
            records.append(
                {
                    "Model": f"- {row.removed_component}",
                    "Corr. (r)": row.pearson_r,
                    "MAE": row.mae,
                    "Delta r": row.delta_r,
                    "Delta MAE": row.delta_mae,
                    "r Drop (%)": row.r_drop_pct,
                    "MAE Inc. (%)": row.mae_increase_pct,
                    "Weight": row.derived_weight,
                }
            )
        records.append(
            {
                "Model": "PatentScore (weighted)",
                "Corr. (r)": self.weighted_r,
                "MAE": self.weighted_mae,
                "Delta r": self.weighted_r - self.baseline_r,
                "Delta MAE": self.weighted_mae - self.baseline_mae,
                "r Drop (%)": 0.0,
                "MAE Inc. (%)": 0.0,
                "Weight": float(sum(self.derived_weights.values())),
            }
        )
        return pd.DataFrame(records)


def compute_alignment_metrics(
    predicted: Sequence[float],
    ground_truth: Sequence[float],
) -> AlignmentResult:
    """Compute Pearson r, Spearman rho, Kendall tau, MAE, and RMSE."""
    y_pred = np.asarray(predicted, dtype=float)
    y_true = np.asarray(ground_truth, dtype=float)
    if y_pred.shape != y_true.shape:
        raise ValueError(f"Shape mismatch: {y_pred.shape} vs {y_true.shape}.")
    if y_pred.size < 2:
        raise ValueError("At least 2 samples are required to compute correlations.")

    r, r_p = pearsonr(y_pred, y_true)
    rho, rho_p = spearmanr(y_pred, y_true)
    tau, tau_p = kendalltau(y_pred, y_true)
    diff = y_pred - y_true
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff**2)))

    return AlignmentResult(
        n=int(y_pred.size),
        pearson_r=float(r),
        pearson_p=float(r_p),
        spearman_rho=float(rho),
        spearman_p=float(rho_p),
        kendall_tau=float(tau),
        kendall_p=float(tau_p),
        mae=mae,
        rmse=rmse,
    )


def compute_cronbach_alpha(ratings: np.ndarray) -> float:
    """Compute Cronbach's alpha for an ``(n_items, n_raters)`` score matrix."""
    x = np.asarray(ratings, dtype=float)
    if x.ndim != 2 or x.shape[1] < 2:
        raise ValueError("ratings must be a 2D array with at least 2 raters.")
    k = x.shape[1]
    item_vars = x.var(axis=0, ddof=1)
    total_var = x.sum(axis=1).var(ddof=1)
    if total_var == 0:
        return float("nan")
    return float((k / (k - 1.0)) * (1.0 - item_vars.sum() / total_var))


def compute_icc_3k(ratings: np.ndarray) -> float:
    """Compute two-way mixed consistency average-measures ICC(3, k)."""
    x = np.asarray(ratings, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 2:
        raise ValueError("ratings must have shape (n_items >= 2, n_raters >= 2).")
    n, k = x.shape
    grand_mean = x.mean()
    row_means = x.mean(axis=1, keepdims=True)
    col_means = x.mean(axis=0, keepdims=True)

    ss_rows = k * float(np.sum((row_means - grand_mean) ** 2))
    ss_cols = n * float(np.sum((col_means - grand_mean) ** 2))
    ss_total = float(np.sum((x - grand_mean) ** 2))
    ss_err = ss_total - ss_rows - ss_cols

    ms_rows = ss_rows / (n - 1)
    ms_err = ss_err / ((n - 1) * (k - 1))
    if ms_rows == 0:
        return float("nan")
    return float((ms_rows - ms_err) / ms_rows)


def compute_krippendorff_alpha_interval(ratings: np.ndarray) -> float:
    """Compute Krippendorff's alpha (interval metric) on a complete rating matrix."""
    x = np.asarray(ratings, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 2:
        raise ValueError("ratings must have shape (n_items >= 2, n_raters >= 2).")
    n_items, k_raters = x.shape

    # Observed within-item squared disagreement.
    # For each row of length k: sum_{a,b} (x_a - x_b)^2 = 2 * k * sum(x_a^2) - 2 * (sum x_a)^2
    row_sq_sums = np.sum(x**2, axis=1)
    row_sums = np.sum(x, axis=1)
    within_sq = float(np.sum(2.0 * k_raters * row_sq_sums - 2.0 * (row_sums**2)))
    d_o = within_sq / (n_items * k_raters * (k_raters - 1))

    # Expected total squared disagreement across all N = n_items * k_raters values.
    vals = x.ravel()
    total_n = vals.size
    total_sq = float(2.0 * total_n * np.sum(vals**2) - 2.0 * (np.sum(vals) ** 2))
    d_e = total_sq / (total_n * (total_n - 1))

    if d_e == 0:
        return float("nan")
    return float(1.0 - d_o / d_e)


def compute_inter_rater_reliability(
    ratings: np.ndarray,
    rater_names: Optional[Sequence[str]] = None,
) -> InterRaterResult:
    """Compute all Section 5.2 inter-rater reliability statistics."""
    x = np.asarray(ratings, dtype=float)
    if x.ndim != 2 or x.shape[1] < 2:
        raise ValueError("ratings must be a 2D matrix of shape (n_items, n_raters >= 2).")
    n_items, n_raters = x.shape
    names = list(rater_names) if rater_names is not None else [f"E{i + 1}" for i in range(n_raters)]
    if len(names) != n_raters:
        raise ValueError("Length of rater_names must match number of columns in ratings.")

    pairwise: Dict[str, float] = {}
    for i in range(n_raters):
        for j in range(i + 1, n_raters):
            r_ij, _ = pearsonr(x[:, i], x[:, j])
            pairwise[f"{names[i]}-{names[j]}"] = float(r_ij)

    pair_vals = list(pairwise.values())
    return InterRaterResult(
        n_items=n_items,
        n_raters=n_raters,
        pairwise_pearson=pairwise,
        pairwise_min=float(min(pair_vals)),
        pairwise_max=float(max(pair_vals)),
        cronbach_alpha=compute_cronbach_alpha(x),
        icc_3k=compute_icc_3k(x),
        krippendorff_alpha=compute_krippendorff_alpha_interval(x),
    )


def run_ablation_study(
    component_df: pd.DataFrame,
    expert_scores: Sequence[float],
    components: Optional[Sequence[str]] = None,
    clamp_negative: bool = True,
) -> AblationStudyResult:
    """Run Section 3.4 leave-one-component-out ablation and derive Eq. (2) weights.

    Args:
        component_df: DataFrame whose columns include the component scores in ``[1, 5]``.
        expert_scores: Ground-truth expert mean scores aligned with ``component_df``.
        components: Ordered component column names to ablate. Defaults to those
            columns of ``ALL_METRICS`` present in ``component_df``.
        clamp_negative: If ``True``, clamp negative ``(delta_r + delta_mae)``
            contributions to ``0.0`` before normalization so derived weights
            remain non-negative.
    """
    selected: Tuple[str, ...] = (
        tuple(components)
        if components is not None
        else tuple(c for c in ALL_METRICS if c in component_df.columns)
    )
    if len(selected) < 2:
        raise ValueError(
            f"At least 2 component columns are required for ablation; found {selected}."
        )

    y_true = np.asarray(expert_scores, dtype=float)
    if len(component_df) != len(y_true):
        raise ValueError(
            f"Length mismatch: component_df has {len(component_df)} rows vs {len(y_true)} expert_scores."
        )

    full_matrix = component_df.loc[:, list(selected)].to_numpy(dtype=float)
    baseline_pred = full_matrix.mean(axis=1)
    baseline_stats = compute_alignment_metrics(baseline_pred, y_true)
    r_full = baseline_stats.pearson_r
    mae_full = baseline_stats.mae

    raw_impacts: List[Tuple[str, float, float, float, float]] = []
    for idx, comp in enumerate(selected):
        kept = np.delete(full_matrix, idx, axis=1)
        ablated_pred = kept.mean(axis=1)
        stats_i = compute_alignment_metrics(ablated_pred, y_true)
        delta_r = r_full - stats_i.pearson_r
        delta_mae = stats_i.mae - mae_full
        raw_impacts.append((comp, stats_i.pearson_r, stats_i.mae, delta_r, delta_mae))

    numerators = []
    for _, _, _, delta_r, delta_mae in raw_impacts:
        val = delta_r + delta_mae
        if clamp_negative:
            val = max(val, 0.0)
        numerators.append(val)

    denom = float(sum(numerators))
    if denom <= 0.0:
        weights_list = [1.0 / len(selected)] * len(selected)
    else:
        weights_list = [num / denom for num in numerators]

    derived_weights: Dict[str, float] = {}
    rows: List[AblationRow] = []
    for (comp, r_i, mae_i, delta_r, delta_mae), w_i in zip(raw_impacts, weights_list):
        derived_weights[comp] = float(w_i)
        r_drop_pct = (delta_r / r_full * 100.0) if r_full != 0 else 0.0
        mae_inc_pct = (delta_mae / mae_full * 100.0) if mae_full != 0 else 0.0
        rows.append(
            AblationRow(
                removed_component=comp,
                pearson_r=r_i,
                mae=mae_i,
                delta_r=delta_r,
                delta_mae=delta_mae,
                r_drop_pct=r_drop_pct,
                mae_increase_pct=mae_inc_pct,
                derived_weight=float(w_i),
            )
        )

    weight_vec = np.asarray([derived_weights[c] for c in selected], dtype=float)
    weighted_pred = full_matrix @ weight_vec
    weighted_stats = compute_alignment_metrics(weighted_pred, y_true)

    return AblationStudyResult(
        baseline_r=r_full,
        baseline_mae=mae_full,
        weighted_r=weighted_stats.pearson_r,
        weighted_mae=weighted_stats.mae,
        derived_weights=derived_weights,
        rows=rows,
    )
