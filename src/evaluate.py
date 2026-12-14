"""Evaluation module for uplift models.

Implements:
1. Qini AUC and uplift@30% metrics.
2. Qini curves visualization for model comparison.
3. Decile breakdown table and visualization (reporting actual treated-minus-control conversion).
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless environments
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklift.metrics import qini_auc_score, qini_curve, uplift_at_k


def evaluate_predictions(
    y_true: pd.Series,
    uplift_preds: np.ndarray,
    t_true: pd.Series,
    k: float = 0.3,
) -> Dict[str, float]:
    """Compute primary uplift metrics: Qini AUC and uplift@k.

    Args:
        y_true: Binary ground truth outcomes.
        uplift_preds: Model predicted uplift scores.
        t_true: Binary treatment indicator.
        k: Targeting cutoff fraction (default 0.3 for 30%).

    Returns:
        Dict[str, float]: {'qini_auc': ..., 'uplift_at_30': ...}
    """
    qini = float(qini_auc_score(y_true=y_true, uplift=uplift_preds, treatment=t_true))
    u_k = float(uplift_at_k(y_true=y_true, uplift=uplift_preds, treatment=t_true, strategy="overall", k=k))

    return {
        "qini_auc": qini,
        "uplift_at_30": u_k,
    }


def compute_decile_table(
    y_true: pd.Series,
    uplift_preds: np.ndarray,
    t_true: pd.Series,
    model_name: str = "Model",
) -> pd.DataFrame:
    """Sort test customers by predicted uplift and split into 10 groups (deciles).

    Reports actual treated vs control conversion rates and true uplift per decile.

    Args:
        y_true: Ground truth binary outcomes.
        uplift_preds: Predicted uplift scores.
        t_true: Ground truth binary treatment.
        model_name: Name of the model.

    Returns:
        pd.DataFrame: Decile table with actual treated-minus-control conversion.
    """
    df = pd.DataFrame({
        "y": np.asarray(y_true),
        "t": np.asarray(t_true),
        "pred_uplift": np.asarray(uplift_preds),
    })

    # Sort descending by predicted uplift (best targets first)
    df = df.sort_values(by="pred_uplift", ascending=False).reset_index(drop=True)

    # Rank-based 10 equal decile groups (Decile 1 = Top 10%, Decile 10 = Bottom 10%)
    n = len(df)
    df["decile"] = (df.index * 10 // n) + 1

    records = []
    for d in range(1, 11):
        sub = df[df["decile"] == d]
        sub_t = sub[sub["t"] == 1]
        sub_c = sub[sub["t"] == 0]

        n_t = len(sub_t)
        n_c = len(sub_c)

        rate_t = float(sub_t["y"].mean()) if n_t > 0 else 0.0
        rate_c = float(sub_c["y"].mean()) if n_c > 0 else 0.0
        actual_uplift = rate_t - rate_c

        records.append({
            "model": model_name,
            "decile": d,
            "total_count": len(sub),
            "treated_count": n_t,
            "control_count": n_c,
            "treated_conv_rate": rate_t,
            "control_conv_rate": rate_c,
            "actual_uplift": actual_uplift,
            "mean_pred_uplift": float(sub["pred_uplift"].mean()),
        })

    decile_df = pd.DataFrame(records)
    return decile_df


def plot_qini_curves(
    predictions_dict: Dict[str, np.ndarray],
    y_true: pd.Series,
    t_true: pd.Series,
    output_path: Path,
) -> None:
    """Plot Qini curves for all models on one chart and save to file.

    Args:
        predictions_dict: Mapping of model_name -> predicted uplift array.
        y_true: True outcomes.
        t_true: True treatment assignments.
        output_path: File path to save PNG plot.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 6))

    for model_name, preds in predictions_dict.items():
        x_pts, y_pts = qini_curve(y_true=y_true, uplift=preds, treatment=t_true)
        # Normalize x-axis to fraction of population
        x_frac = np.asarray(x_pts) / float(len(y_true))
        q_auc = qini_auc_score(y_true=y_true, uplift=preds, treatment=t_true)
        plt.plot(x_frac, y_pts, label=f"{model_name} (Qini AUC: {q_auc:+.4f})", linewidth=2)

    # Reference random baseline (diagonal connecting origin to total net treatment effect)
    total_treated = (t_true == 1).sum()
    total_control = (t_true == 0).sum()
    if total_control > 0 and total_treated > 0:
        total_gains = (y_true[t_true == 1].sum()) - (y_true[t_true == 0].sum() * (total_treated / total_control))
        plt.plot([0, 1], [0, total_gains], "k--", label="Random Target Baseline", alpha=0.7)

    plt.title("Qini Curves Comparison on Test Set", fontsize=14, fontweight="bold")
    plt.xlabel("Fraction of Customers Targeted", fontsize=12)
    plt.ylabel("Cumulative Incremental Conversions", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(loc="lower right", fontsize=10)
    plt.tight_layout()

    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_decile_uplift(
    decile_df: pd.DataFrame,
    output_path: Path,
    model_name: str = "Uplift Model",
) -> None:
    """Plot actual treated-minus-control conversion rate by decile.

    Args:
        decile_df: Table returned by compute_decile_table.
        output_path: File path to save PNG plot.
        model_name: Name of model for chart title.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 5))
    x = decile_df["decile"]
    y_actual = decile_df["actual_uplift"] * 100.0  # Percentage points

    colors = ["#2ca02c" if val >= 0 else "#d62728" for val in y_actual]
    bars = plt.bar(x, y_actual, color=colors, width=0.6, edgecolor="black", alpha=0.85)

    plt.axhline(0, color="black", linewidth=0.8, linestyle="--")
    plt.title(f"Actual Uplift by Predicted Decile ({model_name})", fontsize=14, fontweight="bold")
    plt.xlabel("Decile (1 = Top 10% Predicted Uplift, 10 = Bottom 10%)", fontsize=12)
    plt.ylabel("Actual Uplift (Treated - Control Conv %)", fontsize=12)
    plt.xticks(x, [f"D{d}" for d in x])
    plt.grid(axis="y", linestyle="--", alpha=0.5)

    # Annotate bar values
    for bar in bars:
        h = bar.get_height()
        va = "bottom" if h >= 0 else "top"
        plt.annotate(
            f"{h:+.2f}%",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3 if h >= 0 else -10),
            textcoords="offset points",
            ha="center",
            va=va,
            fontsize=9,
            fontweight="bold",
        )

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def _compute_unnormalized_qini_auc(
    y: np.ndarray, t: np.ndarray, p: np.ndarray, n: int
) -> Tuple[float, float]:
    """Compute unnormalized Qini AUC and baseline curve endpoint."""
    order = np.argsort(p)[::-1]
    y_s = y[order]
    t_s = t[order]
    p_s = p[order]
    th = np.r_[np.where(np.diff(p_s))[0], n - 1]
    num_t = np.cumsum(t_s)[th]
    num_all = th + 1
    num_c = num_all - num_t
    y_t = np.cumsum(np.where(t_s == 1, y_s, 0))[th]
    y_c = np.cumsum(np.where(t_s == 0, y_s, 0))[th]
    cv = y_t - y_c * np.divide(num_t, num_c, out=np.zeros_like(num_t, dtype=float), where=num_c != 0)
    x_cv = np.r_[0, num_all]
    y_cv = np.r_[0, cv]
    base_end = y_cv[-1]
    auc_base = 0.5 * n * base_end
    auc_act = np.trapezoid(y_cv, x_cv) - auc_base
    return auc_act, base_end


def _compute_analytic_perfect_qini_auc(
    y: np.ndarray, t: np.ndarray, n: int, base_end: float
) -> float:
    """Compute analytic perfect Qini AUC without sorting."""
    n_11 = np.sum((y == 1) & (t == 1))
    n_0 = np.sum(y == 0)
    x_p = np.array([0, n_11, n_11 + n_0, n])
    y_p = np.array([0.0, float(n_11), float(n_11), float(base_end)])
    auc_base = 0.5 * n * base_end
    return np.trapezoid(y_p, x_p) - auc_base


def compute_paired_bootstrap_comparison(
    y_true: np.ndarray,
    t_true: np.ndarray,
    uplift_preds_dict: Dict[str, np.ndarray],
    response_preds: np.ndarray,
    n_bootstraps: int = 1000,
    confidence_level: float = 0.95,
    random_state: int = 42,
    n_jobs: int = -1,
) -> Dict[str, Dict[str, Any]]:
    """Compute paired bootstrap 95% Confidence Interval for Delta Qini (Uplift - Response).

    Resamples the test set with replacement 1000 times. On each resample, evaluates both
    the candidate Uplift model and the Response Model on the identical bootstrap sample:
        Delta Qini^(b) = Qini_Uplift^(b) - Qini_Response^(b)
    Computes the empirical 95% confidence interval [2.5%, 97.5%].
    Assigns rigorous statistical verdict:
        - 'beats' if CI_lower > 0 (CI strictly excludes 0 on positive side)
        - 'worse' if CI_upper < 0 (CI strictly excludes 0 on negative side)
        - 'statistically tied' if CI_lower <= 0 <= CI_upper (CI contains 0).

    Args:
        y_true: Test set binary ground truth outcomes.
        t_true: Test set binary treatments.
        uplift_preds_dict: Mapping of model_name -> predicted uplift score array.
        response_preds: Predicted targeting scores of the Response Model.
        n_bootstraps: Number of bootstrap iterations (default: 1000).
        confidence_level: Confidence level (default: 0.95).
        random_state: Random seed for bootstrap generation.
        n_jobs: Number of parallel worker processes (-1 for all CPUs).

    Returns:
        Dict mapping model_name -> {
            'mean_diff': float,
            'std_diff': float,
            'ci_lower': float,
            'ci_upper': float,
            'verdict': str
        }
    """
    y_arr = np.asarray(y_true, dtype=np.int8)
    t_arr = np.asarray(t_true, dtype=np.int8)
    resp_arr = np.asarray(response_preds, dtype=np.float32)
    n = len(y_arr)

    model_names = list(uplift_preds_dict.keys())
    model_preds = {m: np.asarray(uplift_preds_dict[m], dtype=np.float32) for m in model_names}

    alpha = 1.0 - confidence_level
    lower_pct = 100.0 * (alpha / 2.0)
    upper_pct = 100.0 * (1.0 - alpha / 2.0)

    def _resample_iteration(seed: int) -> Dict[str, float]:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n, size=n)
        y_b = y_arr[idx]
        t_b = t_arr[idx]

        auc_resp, base_end = _compute_unnormalized_qini_auc(y_b, t_b, resp_arr[idx], n)
        auc_perf = _compute_analytic_perfect_qini_auc(y_b, t_b, n, base_end)

        diffs = {}
        for m in model_names:
            auc_m, _ = _compute_unnormalized_qini_auc(y_b, t_b, model_preds[m][idx], n)
            diffs[m] = (auc_m - auc_resp) / auc_perf
        return diffs

    # Run paired bootstrap iterations in parallel
    results_list = Parallel(n_jobs=n_jobs, batch_size=20)(
        delayed(_resample_iteration)(random_state + i) for i in range(n_bootstraps)
    )

    # Aggregate distribution per model
    comparison_results: Dict[str, Dict[str, Any]] = {}
    for m in model_names:
        diff_dist = np.array([res[m] for res in results_list], dtype=np.float64)
        mean_d = float(np.mean(diff_dist))
        std_d = float(np.std(diff_dist))
        ci_low = float(np.percentile(diff_dist, lower_pct))
        ci_high = float(np.percentile(diff_dist, upper_pct))

        if ci_low > 0.0:
            verdict = "beats"
        elif ci_high < 0.0:
            verdict = "worse"
        else:
            verdict = "statistically tied"

        comparison_results[m] = {
            "mean_diff": mean_d,
            "std_diff": std_d,
            "ci_lower": ci_low,
            "ci_upper": ci_high,
            "verdict": verdict,
            "diff_distribution": diff_dist,
        }

    return comparison_results


def compute_ipw_weights(
    t_true: np.ndarray,
    propensities: np.ndarray,
    clip_min: float = 0.05,
    clip_max: float = 0.95,
) -> np.ndarray:
    """Compute clipped inverse propensity weights: 1/e for treated, 1/(1-e) for control."""
    p_clipped = np.clip(np.asarray(propensities, dtype=np.float64), clip_min, clip_max)
    t_arr = np.asarray(t_true, dtype=np.int8)
    return np.where(t_arr == 1, 1.0 / p_clipped, 1.0 / (1.0 - p_clipped))


def compute_ipw_pooled_ate(
    y_true: np.ndarray,
    t_true: np.ndarray,
    propensities: np.ndarray,
    clip_min: float = 0.05,
    clip_max: float = 0.95,
) -> Dict[str, float]:
    """Compute raw pooled ATE and Hajek IPW pooled ATE."""
    y_arr = np.asarray(y_true, dtype=np.float64)
    t_arr = np.asarray(t_true, dtype=np.int8)
    w = compute_ipw_weights(t_arr, propensities, clip_min=clip_min, clip_max=clip_max)

    t_mask = t_arr == 1
    c_mask = t_arr == 0

    raw_t = float(y_arr[t_mask].mean()) if np.any(t_mask) else 0.0
    raw_c = float(y_arr[c_mask].mean()) if np.any(c_mask) else 0.0

    w_t = w[t_mask]
    w_c = w[c_mask]
    ipw_t = float(np.sum(w_t * y_arr[t_mask]) / np.sum(w_t)) if np.sum(w_t) > 0 else 0.0
    ipw_c = float(np.sum(w_c * y_arr[c_mask]) / np.sum(w_c)) if np.sum(w_c) > 0 else 0.0

    return {
        "raw_treated_conv": raw_t,
        "raw_control_conv": raw_c,
        "raw_pooled_ate": raw_t - raw_c,
        "ipw_treated_conv": ipw_t,
        "ipw_control_conv": ipw_c,
        "ipw_pooled_ate": ipw_t - ipw_c,
    }


def _compute_ipw_unnormalized_qini_auc(
    y: np.ndarray,
    t: np.ndarray,
    w: np.ndarray,
    preds: np.ndarray,
    n: int,
) -> Tuple[float, float]:
    """Compute unnormalized IPW-weighted Qini AUC and baseline curve endpoint."""
    order = np.argsort(preds, kind="mergesort")[::-1]
    y_s = y[order]
    t_s = t[order]
    w_s = w[order]
    p_s = preds[order]

    th = np.r_[np.where(np.diff(p_s))[0], n - 1]
    t_mask = t_s == 1
    c_mask = ~t_mask

    w_trmnt = np.cumsum(np.where(t_mask, w_s, 0.0))[th]
    w_ctrl = np.cumsum(np.where(c_mask, w_s, 0.0))[th]
    y_trmnt_w = np.cumsum(np.where(t_mask, w_s * y_s, 0.0))[th]
    y_ctrl_w = np.cumsum(np.where(c_mask, w_s * y_s, 0.0))[th]

    num_all = th + 1
    cv = y_trmnt_w - y_ctrl_w * np.divide(
        w_trmnt, w_ctrl, out=np.zeros_like(w_trmnt, dtype=float), where=w_ctrl != 0
    )
    x_cv = np.r_[0, num_all]
    y_cv = np.r_[0.0, cv]
    base_end = float(y_cv[-1])
    auc_base = 0.5 * n * base_end
    auc_act = float(np.trapezoid(y_cv, x_cv) - auc_base)
    return auc_act, base_end


def _compute_analytic_perfect_ipw_qini_auc(
    y: np.ndarray,
    t: np.ndarray,
    w: np.ndarray,
    n: int,
    base_end: float,
) -> float:
    """Compute analytic perfect IPW-weighted Qini AUC (matching negative_effect=True)."""
    m1 = (y == 1) & (t == 1)
    m2 = y == 0
    m3 = (y == 1) & (t == 0)

    n1 = int(np.sum(m1))
    n2 = int(np.sum(m2))
    n3 = int(np.sum(m3))
    wt1 = float(np.sum(w[m1]))

    x_pts = [0]
    y_pts = [0.0]
    if n1 > 0:
        x_pts.append(n1)
        y_pts.append(wt1)
    if n2 > 0:
        x_pts.append(n1 + n2)
        y_pts.append(wt1)
    if n3 > 0:
        x_pts.append(n)
        y_pts.append(float(base_end))

    auc_base = 0.5 * n * base_end
    return float(np.trapezoid(np.array(y_pts, dtype=float), np.array(x_pts, dtype=float)) - auc_base)


def ipw_qini_curve(
    y_true: pd.Series,
    uplift_preds: np.ndarray,
    t_true: pd.Series,
    propensities: np.ndarray,
    clip_min: float = 0.05,
    clip_max: float = 0.95,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute IPW-weighted Qini curve."""
    y_arr = np.asarray(y_true, dtype=np.float64)
    t_arr = np.asarray(t_true, dtype=np.int8)
    preds_arr = np.asarray(uplift_preds, dtype=np.float64)
    w_arr = compute_ipw_weights(t_arr, propensities, clip_min=clip_min, clip_max=clip_max)
    n = len(y_arr)

    order = np.argsort(preds_arr, kind="mergesort")[::-1]
    y_s = y_arr[order]
    t_s = t_arr[order]
    w_s = w_arr[order]
    p_s = preds_arr[order]

    th = np.r_[np.where(np.diff(p_s))[0], n - 1]
    t_mask = t_s == 1
    c_mask = ~t_mask

    w_trmnt = np.cumsum(np.where(t_mask, w_s, 0.0))[th]
    w_ctrl = np.cumsum(np.where(c_mask, w_s, 0.0))[th]
    y_trmnt_w = np.cumsum(np.where(t_mask, w_s * y_s, 0.0))[th]
    y_ctrl_w = np.cumsum(np.where(c_mask, w_s * y_s, 0.0))[th]

    num_all = th + 1
    cv = y_trmnt_w - y_ctrl_w * np.divide(
        w_trmnt, w_ctrl, out=np.zeros_like(w_trmnt, dtype=float), where=w_ctrl != 0
    )
    if num_all.size == 0 or cv[0] != 0 or num_all[0] != 0:
        num_all = np.r_[0, num_all]
        cv = np.r_[0.0, cv]
    return num_all, cv


def ipw_qini_auc_score(
    y_true: pd.Series,
    uplift_preds: np.ndarray,
    t_true: pd.Series,
    propensities: np.ndarray,
    clip_min: float = 0.05,
    clip_max: float = 0.95,
) -> float:
    """Compute normalized IPW-weighted Qini AUC score."""
    y_arr = np.asarray(y_true, dtype=np.float64)
    t_arr = np.asarray(t_true, dtype=np.int8)
    preds_arr = np.asarray(uplift_preds, dtype=np.float64)
    w_arr = compute_ipw_weights(t_arr, propensities, clip_min=clip_min, clip_max=clip_max)
    n = len(y_arr)

    auc_act, base_end = _compute_ipw_unnormalized_qini_auc(y_arr, t_arr, w_arr, preds_arr, n)
    auc_perf = _compute_analytic_perfect_ipw_qini_auc(y_arr, t_arr, w_arr, n, base_end)
    return float(auc_act / auc_perf) if auc_perf != 0 else 0.0


def ipw_uplift_at_k(
    y_true: pd.Series,
    uplift_preds: np.ndarray,
    t_true: pd.Series,
    propensities: np.ndarray,
    k: float = 0.3,
    clip_min: float = 0.05,
    clip_max: float = 0.95,
) -> float:
    """Compute Hajek IPW-weighted Uplift@k (overall strategy)."""
    y_arr = np.asarray(y_true, dtype=np.float64)
    t_arr = np.asarray(t_true, dtype=np.int8)
    preds_arr = np.asarray(uplift_preds, dtype=np.float64)
    w_arr = compute_ipw_weights(t_arr, propensities, clip_min=clip_min, clip_max=clip_max)

    n = len(y_arr)
    n_size = int(n * k) if isinstance(k, float) else int(k)
    order = np.argsort(preds_arr, kind="mergesort")[::-1][:n_size]

    y_top = y_arr[order]
    t_top = t_arr[order]
    w_top = w_arr[order]

    t_mask = t_top == 1
    c_mask = ~t_mask
    w_t = w_top[t_mask]
    w_c = w_top[c_mask]

    rate_t = float(np.sum(w_t * y_top[t_mask]) / np.sum(w_t)) if np.sum(w_t) > 0 else 0.0
    rate_c = float(np.sum(w_c * y_top[c_mask]) / np.sum(w_c)) if np.sum(w_c) > 0 else 0.0
    return rate_t - rate_c


def evaluate_predictions_ipw(
    y_true: pd.Series,
    uplift_preds: np.ndarray,
    t_true: pd.Series,
    propensities: np.ndarray,
    k: float = 0.3,
    clip_min: float = 0.05,
    clip_max: float = 0.95,
) -> Dict[str, float]:
    """Compute IPW-weighted Qini AUC and IPW-weighted uplift@k."""
    return {
        "ipw_qini_auc": ipw_qini_auc_score(
            y_true, uplift_preds, t_true, propensities, clip_min=clip_min, clip_max=clip_max
        ),
        "ipw_uplift_at_30": ipw_uplift_at_k(
            y_true, uplift_preds, t_true, propensities, k=k, clip_min=clip_min, clip_max=clip_max
        ),
    }


def compute_ipw_decile_table(
    y_true: pd.Series,
    uplift_preds: np.ndarray,
    t_true: pd.Series,
    propensities: np.ndarray,
    model_name: str = "Model",
    clip_min: float = 0.05,
    clip_max: float = 0.95,
) -> pd.DataFrame:
    """Compute 10-decile breakdown with both raw and Hajek IPW conversion rates and uplift."""
    w_arr = compute_ipw_weights(t_true, propensities, clip_min=clip_min, clip_max=clip_max)
    df = pd.DataFrame({
        "y": np.asarray(y_true, dtype=np.float64),
        "t": np.asarray(t_true, dtype=np.int8),
        "w": w_arr,
        "pred_uplift": np.asarray(uplift_preds, dtype=np.float64),
    })
    df = df.sort_values(by="pred_uplift", ascending=False).reset_index(drop=True)
    n = len(df)
    df["decile"] = (df.index * 10 // n) + 1

    records = []
    for d in range(1, 11):
        sub = df[df["decile"] == d]
        sub_t = sub[sub["t"] == 1]
        sub_c = sub[sub["t"] == 0]
        rate_t = float(sub_t["y"].mean()) if len(sub_t) > 0 else 0.0
        rate_c = float(sub_c["y"].mean()) if len(sub_c) > 0 else 0.0
        ipw_t = float((sub_t["y"] * sub_t["w"]).sum() / sub_t["w"].sum()) if len(sub_t) > 0 else 0.0
        ipw_c = float((sub_c["y"] * sub_c["w"]).sum() / sub_c["w"].sum()) if len(sub_c) > 0 else 0.0
        records.append({
            "model": model_name,
            "decile": d,
            "total_count": len(sub),
            "treated_count": len(sub_t),
            "control_count": len(sub_c),
            "treated_conv_rate": rate_t,
            "control_conv_rate": rate_c,
            "actual_uplift": rate_t - rate_c,
            "ipw_treated_conv_rate": ipw_t,
            "ipw_control_conv_rate": ipw_c,
            "ipw_actual_uplift": ipw_t - ipw_c,
            "mean_pred_uplift": float(sub["pred_uplift"].mean()),
        })
    return pd.DataFrame(records)


def _eval_raw_and_ipw_single_array(
    y_b: np.ndarray,
    t_b: np.ndarray,
    w_b: np.ndarray,
    preds_b: np.ndarray,
    n: int,
    k_idx: int,
    auc_perf_raw: float,
    auc_perf_ipw: float,
) -> Tuple[float, float, float, float]:
    """Compute raw Qini AUC, IPW Qini AUC, raw Uplift@k, IPW Uplift@k in one sort."""
    order = np.argsort(-preds_b, kind="quicksort")
    y_s = y_b[order]
    t_s = t_b[order]
    w_s = w_b[order]
    p_s = preds_b[order]

    t_mask = t_s == 1
    c_mask = ~t_mask

    # Uplift@k (raw and IPW) on top k_idx rows
    y_top = y_s[:k_idx]
    tm_top = t_mask[:k_idx]
    cm_top = c_mask[:k_idx]
    w_top = w_s[:k_idx]

    raw_u_t = float(y_top[tm_top].mean()) if np.any(tm_top) else 0.0
    raw_u_c = float(y_top[cm_top].mean()) if np.any(cm_top) else 0.0
    raw_u30 = raw_u_t - raw_u_c

    wt_sum_top = float(np.sum(w_top[tm_top]))
    wc_sum_top = float(np.sum(w_top[cm_top]))
    ipw_u_t = float(np.sum(w_top[tm_top] * y_top[tm_top]) / wt_sum_top) if wt_sum_top > 0 else 0.0
    ipw_u_c = float(np.sum(w_top[cm_top] * y_top[cm_top]) / wc_sum_top) if wc_sum_top > 0 else 0.0
    ipw_u30 = ipw_u_t - ipw_u_c

    # Distinct threshold indices
    th = np.r_[np.where(np.diff(p_s))[0], n - 1]
    num_all = th + 1
    x_cv = np.r_[0, num_all]

    # Raw Qini AUC (use subtraction identities to halve cumsum calls)
    num_t = np.cumsum(t_s, dtype=np.int64)[th]
    num_c = num_all - num_t
    y_all_c = np.cumsum(y_s, dtype=np.int64)[th]
    y_t = np.cumsum(t_s * y_s, dtype=np.int64)[th]
    y_c = y_all_c - y_t
    cv_raw = y_t - y_c * np.divide(num_t, num_c, out=np.zeros_like(num_t, dtype=float), where=num_c != 0)
    y_cv_raw = np.r_[0.0, cv_raw]
    auc_raw = float(np.trapezoid(y_cv_raw, x_cv) - 0.5 * n * y_cv_raw[-1])
    raw_qini = float(auc_raw / auc_perf_raw) if auc_perf_raw != 0 else 0.0

    # IPW Qini AUC
    w_all = np.cumsum(w_s)[th]
    w_trmnt = np.cumsum(t_s * w_s)[th]
    w_ctrl = w_all - w_trmnt
    wy_s = w_s * y_s
    wy_all = np.cumsum(wy_s)[th]
    y_tw = np.cumsum(t_s * wy_s)[th]
    y_cw = wy_all - y_tw
    cv_ipw = y_tw - y_cw * np.divide(w_trmnt, w_ctrl, out=np.zeros_like(w_trmnt, dtype=float), where=w_ctrl != 0)
    y_cv_ipw = np.r_[0.0, cv_ipw]
    auc_ipw = float(np.trapezoid(y_cv_ipw, x_cv) - 0.5 * n * y_cv_ipw[-1])
    ipw_qini = float(auc_ipw / auc_perf_ipw) if auc_perf_ipw != 0 else 0.0

    return raw_qini, ipw_qini, raw_u30, ipw_u30


def _eval_presorted_counts(
    cs: np.ndarray,
    t_m: np.ndarray,
    y_m: np.ndarray,
    ty_m: np.ndarray,
    w_m: np.ndarray,
    tw_m: np.ndarray,
    wy_m: np.ndarray,
    twy_m: np.ndarray,
    th_m: np.ndarray,
    n: int,
    k_idx: int,
    auc_perf_raw: float,
    auc_perf_ipw: float,
) -> Tuple[float, float, float, float]:
    """Evaluate raw and IPW Qini AUC + Uplift@k from bootstrap multiplicity counts."""
    cum_n = np.cumsum(cs)
    pos = int(np.searchsorted(cum_n, k_idx, side="left"))
    rem = k_idx - (int(cum_n[pos - 1]) if pos > 0 else 0)

    cum_t = np.cumsum(cs * t_m)
    cum_y = np.cumsum(cs * y_m)
    cum_ty = np.cumsum(cs * ty_m)

    n_top_t = float((cum_t[pos - 1] if pos > 0 else 0) + rem * t_m[pos])
    n_top_c = float(k_idx) - n_top_t
    y_top_t = float((cum_ty[pos - 1] if pos > 0 else 0) + rem * ty_m[pos])
    y_top_c = float((cum_y[pos - 1] if pos > 0 else 0) + rem * y_m[pos]) - y_top_t
    raw_u30 = (y_top_t / n_top_t if n_top_t > 0 else 0.0) - (y_top_c / n_top_c if n_top_c > 0 else 0.0)

    cum_w = np.cumsum(cs * w_m)
    cum_tw = np.cumsum(cs * tw_m)
    cum_wy = np.cumsum(cs * wy_m)
    cum_twy = np.cumsum(cs * twy_m)

    w_top_t = float((cum_tw[pos - 1] if pos > 0 else 0.0) + rem * tw_m[pos])
    w_top_c = float((cum_w[pos - 1] if pos > 0 else 0.0) + rem * w_m[pos]) - w_top_t
    wy_top_t = float((cum_twy[pos - 1] if pos > 0 else 0.0) + rem * twy_m[pos])
    wy_top_c = float((cum_wy[pos - 1] if pos > 0 else 0.0) + rem * wy_m[pos]) - wy_top_t
    ipw_u30 = (wy_top_t / w_top_t if w_top_t > 0 else 0.0) - (wy_top_c / w_top_c if w_top_c > 0 else 0.0)

    num_all = cum_n[th_m]
    x_cv = np.r_[0, num_all]

    num_t = cum_t[th_m]
    num_c = num_all - num_t
    y_t = cum_ty[th_m]
    y_c = cum_y[th_m] - y_t
    cv_raw = y_t - y_c * np.divide(num_t, num_c, out=np.zeros_like(num_t, dtype=float), where=num_c != 0)
    y_cv_raw = np.r_[0.0, cv_raw]
    auc_raw = float(np.trapezoid(y_cv_raw, x_cv) - 0.5 * n * y_cv_raw[-1])
    raw_qini = float(auc_raw / auc_perf_raw) if auc_perf_raw != 0 else 0.0

    w_trmnt = cum_tw[th_m]
    w_ctrl = cum_w[th_m] - w_trmnt
    y_tw = cum_twy[th_m]
    y_cw = cum_wy[th_m] - y_tw
    cv_ipw = y_tw - y_cw * np.divide(w_trmnt, w_ctrl, out=np.zeros_like(w_trmnt, dtype=float), where=w_ctrl != 0)
    y_cv_ipw = np.r_[0.0, cv_ipw]
    auc_ipw = float(np.trapezoid(y_cv_ipw, x_cv) - 0.5 * n * y_cv_ipw[-1])
    ipw_qini = float(auc_ipw / auc_perf_ipw) if auc_perf_ipw != 0 else 0.0

    return raw_qini, ipw_qini, raw_u30, ipw_u30


def compute_multiseed_paired_bootstrap_comparison(
    seed_data_list: List[Dict[str, Any]],
    uplift_model_names: List[str],
    response_model_name: str,
    n_bootstraps: int = 1000,
    confidence_level: float = 0.95,
    k: float = 0.3,
    random_state: int = 42,
    n_jobs: int = -1,
    clip_min: float = 0.05,
    clip_max: float = 0.95,
) -> Dict[str, Dict[str, Any]]:
    """Compute paired bootstrap 95% CI across ALL seeds vs tuned Response Model for raw and IPW metrics.

    Pre-sorts each model's predictions once per seed and resamples via multiplicity counts so
    1,000 resamples across all seeds execute rapidly with exact Qini curve calculations.
    Verdict rule: 'BEATS' if CI_lower > 0, 'WORSE' if CI_upper < 0, else 'TIED'.
    """
    all_eval_models = [response_model_name] + list(uplift_model_names)
    prepared_seeds = []
    for sd in seed_data_list:
        y_arr = np.asarray(sd["y_test"], dtype=np.int8)
        t_arr = np.asarray(sd["t_test"], dtype=np.int8)
        w_arr = compute_ipw_weights(t_arr, sd["prop_test"], clip_min=clip_min, clip_max=clip_max)
        n = len(y_arr)
        ty_arr = (t_arr & y_arr).astype(np.int8)
        tw_arr = t_arr * w_arr
        wy_arr = w_arr * y_arr
        twy_arr = ty_arr * w_arr

        presorted = {}
        for m in all_eval_models:
            preds_m = np.asarray(sd["preds"][m], dtype=np.float32)
            ord_m = np.argsort(-preds_m, kind="quicksort")
            th_m = np.r_[np.where(np.diff(preds_m[ord_m]))[0], n - 1]
            presorted[m] = {
                "ord": ord_m,
                "th": th_m,
                "t": t_arr[ord_m],
                "y": y_arr[ord_m],
                "ty": ty_arr[ord_m],
                "w": w_arr[ord_m],
                "tw": tw_arr[ord_m],
                "wy": wy_arr[ord_m],
                "twy": twy_arr[ord_m],
            }

        prepared_seeds.append({
            "y": y_arr,
            "t": t_arr,
            "w": w_arr,
            "n": n,
            "k_idx": int(n * k),
            "presorted": presorted,
        })

    alpha = 1.0 - confidence_level
    lower_pct = 100.0 * (alpha / 2.0)
    upper_pct = 100.0 * (1.0 - alpha / 2.0)
    n_seeds = len(prepared_seeds)

    def _assign_verdict(ci_low: float, ci_high: float) -> str:
        if ci_low > 0.0:
            return "BEATS"
        if ci_high < 0.0:
            return "WORSE"
        return "TIED"

    def _bootstrap_iter(iter_seed: int) -> Dict[str, Dict[str, float]]:
        rng = np.random.default_rng(iter_seed)
        accum = {
            m: {"raw_qini": 0.0, "ipw_qini": 0.0, "raw_u30": 0.0, "ipw_u30": 0.0}
            for m in uplift_model_names
        }
        for sd in prepared_seeds:
            n = sd["n"]
            k_idx = sd["k_idx"]
            idx = rng.integers(0, n, size=n)
            c = np.bincount(idx, minlength=n)

            # Perfect raw & IPW Qini AUC on this bootstrap sample
            t_tot_b = float(np.sum(c * sd["t"]))
            c_tot_b = float(n - t_tot_b)
            ty_c = c * (sd["t"] & sd["y"])
            cy_c = c * ((1 - sd["t"]) & sd["y"])
            yt_tot_b = float(np.sum(ty_c))
            yc_tot_b = float(np.sum(cy_c))
            base_end_raw = yt_tot_b - yc_tot_b * (t_tot_b / c_tot_b if c_tot_b > 0 else 0.0)

            n1 = int(np.sum(ty_c))
            n3 = int(np.sum(cy_c))
            n2 = n - n1 - n3
            x_p = [0]
            y_p = [0.0]
            if n1 > 0:
                x_p.append(n1)
                y_p.append(float(n1))
            if n2 > 0:
                x_p.append(n1 + n2)
                y_p.append(float(n1))
            if n3 > 0:
                x_p.append(n)
                y_p.append(float(base_end_raw))
            auc_perf_raw = float(np.trapezoid(np.array(y_p, dtype=float), np.array(x_p, dtype=float)) - 0.5 * n * base_end_raw)

            cw = c * sd["w"]
            wt_tot_b = float(np.sum(cw[sd["t"] == 1]))
            wc_tot_b = float(np.sum(cw[sd["t"] == 0]))
            m1_mask = (sd["t"] == 1) & (sd["y"] == 1)
            m3_mask = (sd["t"] == 0) & (sd["y"] == 1)
            ywt_tot_b = float(np.sum(cw[m1_mask]))
            ywc_tot_b = float(np.sum(cw[m3_mask]))
            base_end_ipw = ywt_tot_b - ywc_tot_b * (wt_tot_b / wc_tot_b if wc_tot_b > 0 else 0.0)

            x_pi = [0]
            y_pi = [0.0]
            if n1 > 0:
                x_pi.append(n1)
                y_pi.append(ywt_tot_b)
            if n2 > 0:
                x_pi.append(n1 + n2)
                y_pi.append(ywt_tot_b)
            if n3 > 0:
                x_pi.append(n)
                y_pi.append(float(base_end_ipw))
            auc_perf_ipw = float(np.trapezoid(np.array(y_pi, dtype=float), np.array(x_pi, dtype=float)) - 0.5 * n * base_end_ipw)

            r_ps = sd["presorted"][response_model_name]
            r_rq, r_iq, r_ru, r_iu = _eval_presorted_counts(
                c[r_ps["ord"]], r_ps["t"], r_ps["y"], r_ps["ty"],
                r_ps["w"], r_ps["tw"], r_ps["wy"], r_ps["twy"],
                r_ps["th"], n, k_idx, auc_perf_raw, auc_perf_ipw,
            )

            for m in uplift_model_names:
                m_ps = sd["presorted"][m]
                m_rq, m_iq, m_ru, m_iu = _eval_presorted_counts(
                    c[m_ps["ord"]], m_ps["t"], m_ps["y"], m_ps["ty"],
                    m_ps["w"], m_ps["tw"], m_ps["wy"], m_ps["twy"],
                    m_ps["th"], n, k_idx, auc_perf_raw, auc_perf_ipw,
                )
                accum[m]["raw_qini"] += (m_rq - r_rq)
                accum[m]["ipw_qini"] += (m_iq - r_iq)
                accum[m]["raw_u30"] += (m_ru - r_ru)
                accum[m]["ipw_u30"] += (m_iu - r_iu)

        for m in uplift_model_names:
            for key in accum[m]:
                accum[m][key] /= float(n_seeds)
        return accum

    results_list = Parallel(n_jobs=n_jobs, prefer="threads", batch_size=max(1, n_bootstraps // 32))(
        delayed(_bootstrap_iter)(random_state + i) for i in range(n_bootstraps)
    )

    summary: Dict[str, Dict[str, Any]] = {}
    for m in uplift_model_names:
        out_m: Dict[str, Any] = {}
        for metric_key in ("raw_qini", "ipw_qini", "raw_u30", "ipw_u30"):
            dist = np.array([res[m][metric_key] for res in results_list], dtype=np.float64)
            ci_low = float(np.percentile(dist, lower_pct))
            ci_high = float(np.percentile(dist, upper_pct))
            out_m[f"{metric_key}_boot_mean_diff"] = float(np.mean(dist))
            out_m[f"{metric_key}_ci_lower"] = ci_low
            out_m[f"{metric_key}_ci_upper"] = ci_high
            out_m[f"{metric_key}_verdict"] = _assign_verdict(ci_low, ci_high)
        summary[m] = out_m

    return summary


if __name__ == "__main__":
    from src.baselines import RandomBaseline, ResponseModelBaseline
    from src.load_data import load_hillstrom
    from src.models import TLearner, XLearner
    from src.split import stratified_train_val_test_split

    X, y, t = load_hillstrom()
    X_train, _, X_test, y_train, _, y_test, t_train, _, t_test = (
        stratified_train_val_test_split(X, y, t, random_state=42)
    )

    models = {
        "Random": RandomBaseline(random_state=42).predict_uplift(X_test),
        "Response Model": ResponseModelBaseline(n_estimators=50, random_state=42, verbose=-1)
        .fit(X_train, y_train)
        .predict_uplift(X_test),
        "T-Learner": TLearner(n_estimators=50, random_state=42).fit(X_train, y_train, t_train).predict_uplift(X_test),
        "X-Learner": XLearner(n_estimators=50, random_state=42).fit(X_train, y_train, t_train).predict_uplift(X_test),
    }

    print("\nModel Evaluation Summary on Test Set (Seed 42):")
    for name, preds in models.items():
        res = evaluate_predictions(y_test, preds, t_test)
        print(f"  {name:<15}: Qini AUC = {res['qini_auc']:+.4f} | Uplift@30% = {res['uplift_at_30']:+.4%}")

    # Generate test plots and deciles
    out_dir = Path("outputs")
    plot_qini_curves(models, y_test, t_test, out_dir / "qini.png")

    best_preds = models["T-Learner"]
    dec_df = compute_decile_table(y_test, best_preds, t_test, model_name="T-Learner")
    dec_df.to_csv(out_dir / "deciles.csv", index=False)
    plot_decile_uplift(dec_df, out_dir / "deciles.png", model_name="T-Learner")
    print(f"\nSaved plots and decile table to {out_dir}/")

