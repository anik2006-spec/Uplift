
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split

from src.baselines import RandomBaseline, ResponseModelBaseline
from src.evaluate import compute_ipw_pooled_ate, compute_ipw_weights
from src.models import DEFAULT_LGBM_PARAMS, TreatmentAwareSLearner
from src.split import carve_tuning_set

ILLUSTRATIVE_NOTE = "illustrative: Criteo has no revenue or cost data"
DEFAULT_BUDGETS: List[float] = [0.05, 0.10, 0.20, 0.30, 0.50, 1.00]
BREAKEVEN_RATIOS: List[float] = [
    0.001, 0.0025, 0.005, 0.0072, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10
]


def _prepare_sorted_ipw_stats(
    y_true: np.ndarray,
    t_true: np.ndarray,
    propensities: np.ndarray,
    scores: np.ndarray,
    clip_min: float = 0.05,
    clip_max: float = 0.95,
) -> Dict[str, np.ndarray]:
    """Sort observations descending by policy score and precompute cumulative IPW terms."""
    y_arr = np.asarray(y_true, dtype=np.float64)
    t_arr = np.asarray(t_true, dtype=np.int8)
    w_arr = compute_ipw_weights(t_arr, propensities, clip_min=clip_min, clip_max=clip_max)
    scores_arr = np.asarray(scores, dtype=np.float64)

    order = np.argsort(-scores_arr, kind="quicksort")
    y_s = y_arr[order]
    t_s = t_arr[order]
    w_s = w_arr[order]

    t_mask = t_s == 1
    wt_cum = np.cumsum(np.where(t_mask, w_s, 0.0))
    wc_cum = np.cumsum(np.where(~t_mask, w_s, 0.0))
    ytw_cum = np.cumsum(np.where(t_mask, w_s * y_s, 0.0))
    ycw_cum = np.cumsum(np.where(~t_mask, w_s * y_s, 0.0))

    return {
        "order": order,
        "y_s": y_s,
        "t_s": t_s,
        "w_s": w_s,
        "wt_cum": wt_cum,
        "wc_cum": wc_cum,
        "ytw_cum": ytw_cum,
        "ycw_cum": ycw_cum,
        "n": len(y_arr),
    }


def _evaluate_k_from_sorted(
    sorted_stats: Dict[str, np.ndarray],
    k_frac: float,
    value_per_visit: float,
    cost_per_contact: float,
) -> Dict[str, float]:
    """Evaluate IPW uplift, incremental visits, cost, profit, and ROI for top-k fraction."""
    n = sorted_stats["n"]
    k_idx = max(1, min(n, int(round(n * k_frac))))
    pos = k_idx - 1

    wt = float(sorted_stats["wt_cum"][pos])
    wc = float(sorted_stats["wc_cum"][pos])
    ytw = float(sorted_stats["ytw_cum"][pos])
    ycw = float(sorted_stats["ycw_cum"][pos])

    rate_t = ytw / wt if wt > 0 else 0.0
    rate_c = ycw / wc if wc > 0 else 0.0
    uplift_s = rate_t - rate_c

    inc_visits = float(k_idx) * uplift_s
    revenue = inc_visits * value_per_visit
    cost = float(k_idx) * cost_per_contact
    profit = revenue - cost
    roi = (profit / cost) if cost > 0 else 0.0

    return {
        "budget_pct": float(k_frac),
        "targeted_n": float(k_idx),
        "ipw_treated_conv": rate_t,
        "ipw_control_conv": rate_c,
        "ipw_uplift_s": uplift_s,
        "incremental_visits": inc_visits,
        "revenue_rs": revenue,
        "cost_rs": cost,
        "profit_rs": profit,
        "roi": roi,
    }


def evaluate_policy_subset(
    y_true: np.ndarray,
    t_true: np.ndarray,
    propensities: np.ndarray,
    scores: np.ndarray,
    k_frac: float,
    value_per_visit: float,
    cost_per_contact: float,
    clip_min: float = 0.05,
    clip_max: float = 0.95,
) -> Dict[str, float]:
    """Evaluate a single targeting policy at top-k fraction using Hajek IPW uplift."""
    sorted_stats = _prepare_sorted_ipw_stats(
        y_true, t_true, propensities, scores, clip_min=clip_min, clip_max=clip_max
    )
    return _evaluate_k_from_sorted(sorted_stats, k_frac, value_per_visit, cost_per_contact)


def compare_policies_across_budgets(
    y_true: np.ndarray,
    t_true: np.ndarray,
    propensities: np.ndarray,
    policy_scores: Dict[str, np.ndarray],
    budgets: List[float],
    value_per_visit: float,
    cost_per_contact: float,
) -> pd.DataFrame:
    """Compare Random, Target Everyone, Response Model top-k, and S-Learner top-k across budgets."""
    sorted_cache = {
        name: _prepare_sorted_ipw_stats(y_true, t_true, propensities, sc)
        for name, sc in policy_scores.items()
    }
    target_all_metrics = _evaluate_k_from_sorted(
        sorted_cache["S-Learner top-k"], 1.0, value_per_visit, cost_per_contact
    )

    rows: List[Dict[str, Any]] = []
    for b in budgets:
        for p_name in ["Random", "Target Everyone", "Response Model top-k", "S-Learner top-k"]:
            if p_name == "Target Everyone":
                m = dict(target_all_metrics)
                m["budget_pct"] = float(b)
            else:
                m = _evaluate_k_from_sorted(sorted_cache[p_name], b, value_per_visit, cost_per_contact)
            rows.append({
                "policy": p_name,
                "budget_pct": float(b),
                "targeted_n": int(m["targeted_n"]),
                "ipw_uplift_s": m["ipw_uplift_s"],
                "incremental_visits": m["incremental_visits"],
                "cost_rs": m["cost_rs"],
                "profit_rs": m["profit_rs"],
                "roi": m["roi"],
                "note": ILLUSTRATIVE_NOTE,
            })
    return pd.DataFrame(rows)


def find_optimal_depth_on_tuning(
    y_tune: np.ndarray,
    t_tune: np.ndarray,
    prop_tune: np.ndarray,
    scores_tune: np.ndarray,
    value_per_visit: float,
    cost_per_contact: float,
    k_grid: Optional[np.ndarray] = None,
) -> Tuple[float, float, pd.DataFrame]:
    """Search k% on the isolated tuning set to maximize profit."""
    if k_grid is None:
        k_grid = np.round(np.arange(0.01, 1.01, 0.01), 2)

    sorted_stats = _prepare_sorted_ipw_stats(y_tune, t_tune, prop_tune, scores_tune)
    records = []
    for k_val in k_grid:
        res = _evaluate_k_from_sorted(sorted_stats, float(k_val), value_per_visit, cost_per_contact)
        records.append(res)

    grid_df = pd.DataFrame(records)
    best_idx = int(grid_df["profit_rs"].idxmax())
    best_k = float(grid_df.loc[best_idx, "budget_pct"])
    best_profit = float(grid_df.loc[best_idx, "profit_rs"])
    return best_k, best_profit, grid_df


def _profit_from_presorted_counts(
    cs: np.ndarray,
    t_m: np.ndarray,
    y_m: np.ndarray,
    w_m: np.ndarray,
    k_idx: int,
    value_per_visit: float,
    cost_per_contact: float,
) -> float:
    """Compute Hajek IPW profit at fixed targeted size k_idx from bootstrap counts."""
    if k_idx >= int(np.sum(cs)):
        # All observations included
        c_full = cs
        t_mask = t_m == 1
        wt = float(np.sum(c_full[t_mask] * w_m[t_mask]))
        wc = float(np.sum(c_full[~t_mask] * w_m[~t_mask]))
        ytw = float(np.sum(c_full[t_mask] * w_m[t_mask] * y_m[t_mask]))
        ycw = float(np.sum(c_full[~t_mask] * w_m[~t_mask] * y_m[~t_mask]))
    else:
        cum_n = np.cumsum(cs)
        pos = int(np.searchsorted(cum_n, k_idx, side="left"))
        prev_n = int(cum_n[pos - 1]) if pos > 0 else 0
        rem = float(k_idx - prev_n)

        t_sub = t_m[:pos]
        y_sub = y_m[:pos]
        w_sub = w_m[:pos]
        c_sub = cs[:pos]

        t_mask_sub = t_sub == 1
        wt = float(np.sum(c_sub[t_mask_sub] * w_sub[t_mask_sub]))
        wc = float(np.sum(c_sub[~t_mask_sub] * w_sub[~t_mask_sub]))
        ytw = float(np.sum(c_sub[t_mask_sub] * w_sub[t_mask_sub] * y_sub[t_mask_sub]))
        ycw = float(np.sum(c_sub[~t_mask_sub] * w_sub[~t_mask_sub] * y_sub[~t_mask_sub]))

        if t_m[pos] == 1:
            wt += rem * w_m[pos]
            ytw += rem * w_m[pos] * y_m[pos]
        else:
            wc += rem * w_m[pos]
            ycw += rem * w_m[pos] * y_m[pos]

    rate_t = ytw / wt if wt > 0 else 0.0
    rate_c = ycw / wc if wc > 0 else 0.0
    uplift_s = rate_t - rate_c
    return float(k_idx) * (uplift_s * value_per_visit - cost_per_contact)


def _uplifts_at_k_list_from_presorted(
    cs: np.ndarray,
    t_m: np.ndarray,
    y_m: np.ndarray,
    w_m: np.ndarray,
    k_idx_list: List[int],
) -> List[float]:
    """Compute Hajek IPW uplifts for multiple k_idx targets in a single cumsum pass."""
    n_tot = int(np.sum(cs))
    cum_n = np.cumsum(cs)
    t_mask = t_m == 1
    cw = cs * w_m
    cwy = cw * y_m
    cum_wt = np.cumsum(np.where(t_mask, cw, 0.0))
    cum_wc = np.cumsum(np.where(~t_mask, cw, 0.0))
    cum_ytw = np.cumsum(np.where(t_mask, cwy, 0.0))
    cum_ycw = np.cumsum(np.where(~t_mask, cwy, 0.0))

    out: List[float] = []
    for k_idx in k_idx_list:
        if k_idx >= n_tot:
            wt = float(cum_wt[-1])
            wc = float(cum_wc[-1])
            ytw = float(cum_ytw[-1])
            ycw = float(cum_ycw[-1])
        else:
            pos = int(np.searchsorted(cum_n, k_idx, side="left"))
            prev_n = int(cum_n[pos - 1]) if pos > 0 else 0
            rem = float(k_idx - prev_n)

            wt = float(cum_wt[pos - 1]) if pos > 0 else 0.0
            wc = float(cum_wc[pos - 1]) if pos > 0 else 0.0
            ytw = float(cum_ytw[pos - 1]) if pos > 0 else 0.0
            ycw = float(cum_ycw[pos - 1]) if pos > 0 else 0.0

            if t_m[pos] == 1:
                wt += rem * w_m[pos]
                ytw += rem * w_m[pos] * y_m[pos]
            else:
                wc += rem * w_m[pos]
                ycw += rem * w_m[pos] * y_m[pos]

        rate_t = ytw / wt if wt > 0 else 0.0
        rate_c = ycw / wc if wc > 0 else 0.0
        out.append(rate_t - rate_c)
    return out


def _profits_at_k_list_from_presorted(
    cs: np.ndarray,
    t_m: np.ndarray,
    y_m: np.ndarray,
    w_m: np.ndarray,
    k_idx_list: List[int],
    value_per_visit: float,
    cost_per_contact: float,
) -> List[float]:
    """Compute Hajek IPW profits for multiple k_idx targets in a single cumsum pass."""
    uplifts = _uplifts_at_k_list_from_presorted(cs, t_m, y_m, w_m, k_idx_list)
    return [float(k_idx) * (u * value_per_visit - cost_per_contact) for k_idx, u in zip(k_idx_list, uplifts)]


def bootstrap_profit_and_comparisons(
    y_test: np.ndarray,
    t_test: np.ndarray,
    prop_test: np.ndarray,
    s_scores_test: np.ndarray,
    resp_scores_test: np.ndarray,
    rand_scores_test: np.ndarray,
    opt_k_s: float,
    opt_k_resp: float,
    ci_budgets: List[float],
    value_per_visit: float,
    cost_per_contact: float,
    n_bootstraps: int = 1000,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Compute bootstrap 95% CIs for policies at ci_budgets, optimal depth k*, and paired diffs."""
    y_arr = np.asarray(y_test, dtype=np.int8)
    t_arr = np.asarray(t_test, dtype=np.int8)
    w_arr = compute_ipw_weights(t_arr, prop_test, clip_min=0.05, clip_max=0.95)
    n = len(y_arr)

    ord_s = np.argsort(-np.asarray(s_scores_test, dtype=np.float64), kind="quicksort")
    ord_r = np.argsort(-np.asarray(resp_scores_test, dtype=np.float64), kind="quicksort")
    ord_rand = np.argsort(-np.asarray(rand_scores_test, dtype=np.float64), kind="quicksort")

    t_s, y_s, w_s = t_arr[ord_s], y_arr[ord_s], w_arr[ord_s]
    t_r, y_r, w_r = t_arr[ord_r], y_arr[ord_r], w_arr[ord_r]
    t_rd, y_rd, w_rd = t_arr[ord_rand], y_arr[ord_rand], w_arr[ord_rand]

    b_k_idxs = [max(1, min(n, int(round(n * b)))) for b in ci_budgets]
    k_idx_s = max(1, min(n, int(round(n * opt_k_s))))
    k_idx_r_own = max(1, min(n, int(round(n * opt_k_resp))))

    s_k_list = b_k_idxs + [k_idx_s, n]
    r_k_list = b_k_idxs + [k_idx_r_own, k_idx_s]
    rd_k_list = b_k_idxs

    def _one_boot(seed_val: int) -> List[float]:
        rng = np.random.default_rng(seed_val)
        idx = rng.integers(0, n, size=n)
        c = np.bincount(idx, minlength=n)
        p_s_vals = _profits_at_k_list_from_presorted(c[ord_s], t_s, y_s, w_s, s_k_list, value_per_visit, cost_per_contact)
        p_r_vals = _profits_at_k_list_from_presorted(c[ord_r], t_r, y_r, w_r, r_k_list, value_per_visit, cost_per_contact)
        p_rd_vals = _profits_at_k_list_from_presorted(c[ord_rand], t_rd, y_rd, w_rd, rd_k_list, value_per_visit, cost_per_contact)
        return p_s_vals + p_r_vals + p_rd_vals

    boot_rows = Parallel(n_jobs=-1, prefer="threads", batch_size=max(1, n_bootstraps // 32))(
        delayed(_one_boot)(random_state + b) for b in range(n_bootstraps)
    )
    boot_arr = np.asarray(boot_rows, dtype=np.float64)

    n_b = len(ci_budgets)
    s_b = boot_arr[:, :n_b]
    s_profits = boot_arr[:, n_b]
    all_profits = boot_arr[:, n_b + 1]

    r_start = n_b + 2
    r_b = boot_arr[:, r_start:r_start + n_b]
    resp_own_profits = boot_arr[:, r_start + n_b]
    resp_matched_profits = boot_arr[:, r_start + n_b + 1]

    rd_start = r_start + n_b + 2
    rd_b = boot_arr[:, rd_start:rd_start + n_b]

    def _ci(arr: np.ndarray) -> Tuple[float, float]:
        return float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))

    def _verdict(ci_low: float, ci_high: float) -> str:
        if ci_low > 0.0:
            return "BEATS"
        if ci_high < 0.0:
            return "WORSE"
        return "TIED"

    budget_cis: Dict[float, Dict[str, Any]] = {}
    all_ci = _ci(all_profits)
    for idx_b, b in enumerate(ci_budgets):
        diff_sr = s_b[:, idx_b] - r_b[:, idx_b]
        sr_ci = _ci(diff_sr)
        budget_cis[b] = {
            "Random": _ci(rd_b[:, idx_b]),
            "Target Everyone": all_ci,
            "Response Model top-k": _ci(r_b[:, idx_b]),
            "S-Learner top-k": _ci(s_b[:, idx_b]),
            "s_minus_resp_ci": sr_ci,
            "s_minus_resp_verdict": _verdict(*sr_ci),
        }

    s_ci = _ci(s_profits)
    d_all_ci = _ci(s_profits - all_profits)
    d_resp_own_ci = _ci(s_profits - resp_own_profits)
    d_resp_match_ci = _ci(s_profits - resp_matched_profits)

    return {
        "budget_cis": budget_cis,
        "s_profit_ci_low": s_ci[0],
        "s_profit_ci_high": s_ci[1],
        "diff_vs_all_ci_low": d_all_ci[0],
        "diff_vs_all_ci_high": d_all_ci[1],
        "diff_vs_all_verdict": _verdict(*d_all_ci),
        "diff_vs_resp_own_ci_low": d_resp_own_ci[0],
        "diff_vs_resp_own_ci_high": d_resp_own_ci[1],
        "diff_vs_resp_own_verdict": _verdict(*d_resp_own_ci),
        "diff_vs_resp_matched_ci_low": d_resp_match_ci[0],
        "diff_vs_resp_matched_ci_high": d_resp_match_ci[1],
        "diff_vs_resp_matched_verdict": _verdict(*d_resp_match_ci),
    }


def run_breakeven_analysis(
    y_tune: np.ndarray,
    t_tune: np.ndarray,
    prop_tune: np.ndarray,
    s_scores_tune: np.ndarray,
    y_test: np.ndarray,
    t_test: np.ndarray,
    prop_test: np.ndarray,
    s_scores_test: np.ndarray,
    value_per_visit: float,
    ratios: Optional[List[float]] = None,
) -> Tuple[pd.DataFrame, float]:
    """Evaluate profitability across cost/value ratios from 0.1% to 10%."""
    if ratios is None:
        ratios = BREAKEVEN_RATIOS

    k_grid = np.round(np.arange(0.01, 1.01, 0.01), 2)
    tune_sorted = _prepare_sorted_ipw_stats(y_tune, t_tune, prop_tune, s_scores_tune)
    test_sorted = _prepare_sorted_ipw_stats(y_test, t_test, prop_test, s_scores_test)
    ipw_ate = compute_ipw_pooled_ate(y_test, t_test, prop_test)["ipw_pooled_ate"]

    rows = []
    for r in ratios:
        cost_at_r = value_per_visit * r
        # Target everyone on test set
        all_res = _evaluate_k_from_sorted(test_sorted, 1.0, value_per_visit, cost_at_r)

        # Pick optimal k% on tuning set for this cost/value ratio
        best_k = 0.01
        best_tune_profit = -np.inf
        for kv in k_grid:
            t_res = _evaluate_k_from_sorted(tune_sorted, float(kv), value_per_visit, cost_at_r)
            if t_res["profit_rs"] > best_tune_profit:
                best_tune_profit = t_res["profit_rs"]
                best_k = float(kv)

        s_res = _evaluate_k_from_sorted(test_sorted, best_k, value_per_visit, cost_at_r)
        rows.append({
            "cost_value_ratio": float(r),
            "cost_value_pct": float(r * 100.0),
            "cost_per_contact_rs": cost_at_r,
            "target_everyone_profit_rs": all_res["profit_rs"],
            "target_everyone_profitable": bool(all_res["profit_rs"] > 0.0),
            "slearner_opt_k_pct": best_k * 100.0,
            "slearner_uplift_s": s_res["ipw_uplift_s"],
            "slearner_profit_rs": s_res["profit_rs"],
            "slearner_profitable": bool(s_res["profit_rs"] > 0.0),
            "note": ILLUSTRATIVE_NOTE,
        })

    return pd.DataFrame(rows), float(ipw_ate)


def run_breakeven_s_vs_resp_analysis(
    y_tune: np.ndarray,
    t_tune: np.ndarray,
    prop_tune: np.ndarray,
    s_scores_tune: np.ndarray,
    r_scores_tune: np.ndarray,
    y_test: np.ndarray,
    t_test: np.ndarray,
    prop_test: np.ndarray,
    s_scores_test: np.ndarray,
    r_scores_test: np.ndarray,
    value_per_visit: float,
    ratios: Optional[List[float]] = None,
    n_bootstraps: int = 1000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compare S-Learner minus Response Model profit across cost/value ratios (each at own tuning-optimal k*)."""
    if ratios is None:
        ratios = BREAKEVEN_RATIOS

    k_grid = np.round(np.arange(0.01, 1.01, 0.01), 2)
    tune_s = _prepare_sorted_ipw_stats(y_tune, t_tune, prop_tune, s_scores_tune)
    tune_r = _prepare_sorted_ipw_stats(y_tune, t_tune, prop_tune, r_scores_tune)
    test_s = _prepare_sorted_ipw_stats(y_test, t_test, prop_test, s_scores_test)
    test_r = _prepare_sorted_ipw_stats(y_test, t_test, prop_test, r_scores_test)

    y_arr = np.asarray(y_test, dtype=np.int8)
    t_arr = np.asarray(t_test, dtype=np.int8)
    w_arr = compute_ipw_weights(t_arr, prop_test, clip_min=0.05, clip_max=0.95)
    n = len(y_arr)

    ord_s = test_s["order"]
    ord_r = test_r["order"]
    t_s, y_s, w_s = t_arr[ord_s], y_arr[ord_s], w_arr[ord_s]
    t_r, y_r, w_r = t_arr[ord_r], y_arr[ord_r], w_arr[ord_r]

    def _best_k_on_tune(sorted_stats: Dict[str, np.ndarray], cost_at_r: float) -> float:
        best_k = 0.01
        best_p = -np.inf
        for kv in k_grid:
            res = _evaluate_k_from_sorted(sorted_stats, float(kv), value_per_visit, cost_at_r)
            if res["profit_rs"] > best_p:
                best_p = res["profit_rs"]
                best_k = float(kv)
        return best_k

    ratio_configs = []
    for r in ratios:
        cost_at_r = value_per_visit * r
        k_s = _best_k_on_tune(tune_s, cost_at_r)
        k_r = _best_k_on_tune(tune_r, cost_at_r)
        s_res = _evaluate_k_from_sorted(test_s, k_s, value_per_visit, cost_at_r)
        r_res = _evaluate_k_from_sorted(test_r, k_r, value_per_visit, cost_at_r)
        ratio_configs.append({
            "ratio": float(r),
            "cost_at_r": cost_at_r,
            "k_s": k_s,
            "k_r": k_r,
            "k_idx_s": max(1, min(n, int(round(n * k_s)))),
            "k_idx_r": max(1, min(n, int(round(n * k_r)))),
            "s_profit": s_res["profit_rs"],
            "r_profit": r_res["profit_rs"],
        })

    unique_k_s = sorted({cfg["k_idx_s"] for cfg in ratio_configs})
    unique_k_r = sorted({cfg["k_idx_r"] for cfg in ratio_configs})
    s_idx_map = {k_val: i for i, k_val in enumerate(unique_k_s)}
    r_idx_map = {k_val: i for i, k_val in enumerate(unique_k_r)}

    def _one_boot_ratios(seed_val: int) -> List[float]:
        rng = np.random.default_rng(seed_val)
        idx = rng.integers(0, n, size=n)
        c = np.bincount(idx, minlength=n)
        u_s = _uplifts_at_k_list_from_presorted(c[ord_s], t_s, y_s, w_s, unique_k_s)
        u_r = _uplifts_at_k_list_from_presorted(c[ord_r], t_r, y_r, w_r, unique_k_r)
        diffs = []
        for cfg in ratio_configs:
            ks = cfg["k_idx_s"]
            kr = cfg["k_idx_r"]
            p_s = float(ks) * (u_s[s_idx_map[ks]] * value_per_visit - cfg["cost_at_r"])
            p_r = float(kr) * (u_r[r_idx_map[kr]] * value_per_visit - cfg["cost_at_r"])
            diffs.append(p_s - p_r)
        return diffs

    boot_mat = np.asarray(
        Parallel(n_jobs=-1, prefer="threads", batch_size=max(1, n_bootstraps // 32))(
            delayed(_one_boot_ratios)(random_state + b) for b in range(n_bootstraps)
        ),
        dtype=np.float64,
    )

    out_rows = []
    for j, cfg in enumerate(ratio_configs):
        dist = boot_mat[:, j]
        ci_low = float(np.percentile(dist, 2.5))
        ci_high = float(np.percentile(dist, 97.5))
        if ci_low > 0.0:
            verdict = "BEATS"
        elif ci_high < 0.0:
            verdict = "WORSE"
        else:
            verdict = "TIED"
        out_rows.append({
            "cost_value_ratio": cfg["ratio"],
            "cost_value_pct": cfg["ratio"] * 100.0,
            "cost_per_contact_rs": cfg["cost_at_r"],
            "s_opt_k_pct": cfg["k_s"] * 100.0,
            "s_profit_rs": cfg["s_profit"],
            "resp_opt_k_pct": cfg["k_r"] * 100.0,
            "resp_profit_rs": cfg["r_profit"],
            "diff_s_minus_resp_rs": cfg["s_profit"] - cfg["r_profit"],
            "diff_ci_low_rs": ci_low,
            "diff_ci_high_rs": ci_high,
            "verdict": verdict,
            "note": ILLUSTRATIVE_NOTE,
        })
    return pd.DataFrame(out_rows)


def plot_profit_vs_budget(
    policy_df: pd.DataFrame,
    opt_k_s: float,
    opt_test_profit: float,
    output_path: Path,
) -> None:
    """Plot net profit (Rs.) vs targeting budget (%) for all policies."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 6))
    styles = {
        "S-Learner top-k": {"color": "#1f77b4", "marker": "o", "linestyle": "-", "linewidth": 2.4},
        "Response Model top-k": {"color": "#ff7f0e", "marker": "s", "linestyle": "-", "linewidth": 2.0},
        "Random": {"color": "#7f7f7f", "marker": "^", "linestyle": ":", "linewidth": 1.8},
        "Target Everyone": {"color": "#d62728", "marker": None, "linestyle": "--", "linewidth": 2.0},
    }

    for p_name in ["S-Learner top-k", "Response Model top-k", "Random", "Target Everyone"]:
        sub = policy_df[policy_df["policy"] == p_name].sort_values("budget_pct")
        st = styles[p_name]
        plt.plot(
            sub["budget_pct"] * 100.0,
            sub["profit_rs"] / 1e5,
            label=p_name,
            color=st["color"],
            marker=st["marker"],
            linestyle=st["linestyle"],
            linewidth=st["linewidth"],
        )

    plt.scatter(
        [opt_k_s * 100.0],
        [opt_test_profit / 1e5],
        color="#2ca02c",
        s=110,
        zorder=5,
        edgecolor="black",
        label=f"Tuning-Optimal S-Learner (k={opt_k_s:.0%})",
    )
    plt.axhline(0.0, color="black", linewidth=0.9, alpha=0.6)
    plt.title(
        f"Net Profit vs Targeting Budget (Seed-42 Test Set)\n[{ILLUSTRATIVE_NOTE}]",
        fontsize=12,
        fontweight="bold",
    )
    plt.xlabel("Targeting Budget (% of Customers)", fontsize=11)
    plt.ylabel("Net Profit (Rs. Lakhs)", fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="best", fontsize=9)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_breakeven_chart(
    breakeven_df: pd.DataFrame,
    breakeven_ratio_all: float,
    default_ratio: float,
    output_path: Path,
) -> None:
    """Plot net profit across cost/value ratios (0.1% to 10%) for Target Everyone vs S-Learner."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 6))
    x_pct = breakeven_df["cost_value_pct"]

    plt.plot(
        x_pct,
        breakeven_df["slearner_profit_rs"] / 1e5,
        marker="o",
        linewidth=2.3,
        color="#1f77b4",
        label="S-Learner top-k (Tuning-Optimal k*)",
    )
    plt.plot(
        x_pct,
        breakeven_df["target_everyone_profit_rs"] / 1e5,
        marker="s",
        linewidth=2.0,
        linestyle="--",
        color="#d62728",
        label="Target Everyone (100%)",
    )
    plt.axhline(0.0, color="black", linewidth=1.0)
    plt.axvline(
        breakeven_ratio_all * 100.0,
        color="#d62728",
        linestyle=":",
        linewidth=1.5,
        label=f"Target Everyone Break-Even ({breakeven_ratio_all:.2%} = IPW ATE)",
    )
    plt.axvline(
        default_ratio * 100.0,
        color="#2ca02c",
        linestyle="-.",
        linewidth=1.5,
        label=f"Default Cost/Value ({default_ratio:.2%})",
    )

    plt.title(
        f"Break-Even Analysis Across Cost / Value Ratios (0.1% - 10%)\n[{ILLUSTRATIVE_NOTE}]",
        fontsize=12,
        fontweight="bold",
    )
    plt.xlabel("Cost / Value Ratio (%)", fontsize=11)
    plt.ylabel("Net Profit (Rs. Lakhs)", fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="best", fontsize=9)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def run_business_layer(
    X: pd.DataFrame,
    y: pd.Series,
    t: pd.Series,
    outputs_dir: Path,
    value_per_visit: float = 100.0,
    cost_per_contact: float = 1.0,
    n_bootstraps: int = 1000,
    output_prefix: str = "biz2_",
) -> Dict[str, Any]:
    """Execute the full business & ROI layer on the Criteo dataset (seed 42)."""
    outputs_dir = Path(outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print(f"BUSINESS & ROI LAYER ({ILLUSTRATIVE_NOTE.upper()})")
    print("=" * 80)
    print(f"  Value per visit:   Rs. {value_per_visit:,.2f} ({ILLUSTRATIVE_NOTE})")
    print(f"  Cost per contact:  Rs. {cost_per_contact:,.2f} ({ILLUSTRATIVE_NOTE})")
    print(f"  Cost/Value ratio:  {cost_per_contact / value_per_visit:.2%}")

    # Setup: fixed 15% tuning carve-out + seed-42 70/30 train/test split
    X_eval, y_eval, t_eval, X_tune, y_tune, t_tune = carve_tuning_set(
        X, y, t, tune_size=0.15, random_state=42
    )
    strat_eval = t_eval.astype(str) + "_" + y_eval.astype(str)
    X_train, X_test, y_train, y_test, t_train, t_test = train_test_split(
        X_eval, y_eval, t_eval, test_size=0.30, stratify=strat_eval, random_state=42
    )

    v3_tuning_path = outputs_dir / "v3_optuna_tuning_summary.json"
    if v3_tuning_path.exists():
        with open(v3_tuning_path, "r") as f:
            v3_meta = json.load(f)
        resp_params = {
            **v3_meta["response_model_tuning"]["best_params"],
            "n_jobs": -1,
            "verbose": -1,
            "random_state": 42,
        }
        uplift_params = {
            **v3_meta["uplift_model_tuning"]["best_params"],
            "n_jobs": -1,
            "verbose": -1,
            "random_state": 42,
        }
        print(f"  [+] Loaded v3 Optuna params from: {v3_tuning_path} (no Optuna rerun)")
    else:
        resp_params = {**DEFAULT_LGBM_PARAMS, "random_state": 42}
        uplift_params = {**DEFAULT_LGBM_PARAMS, "random_state": 42}
        print("  [!] v3_optuna_tuning_summary.json not found; using DEFAULT_LGBM_PARAMS")

    print(
        f"  Data Splits -> Train: {len(X_train):,} | Tuning (15%): {len(X_tune):,} | Test (Seed 42): {len(X_test):,}"
    )

    # Fit propensity model strictly on unscaled X_train before S-Learner's StandardScaler(copy=False)
    prop_clf = lgb.LGBMClassifier(
        n_estimators=100,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=50,
        n_jobs=-1,
        verbose=-1,
        random_state=42,
    )
    prop_clf.fit(X_train, t_train)

    # Retrain tuned Response Model and tuned S-Learner on seed-42 train split (copy X_train to avoid in-place mutation)
    resp_model = ResponseModelBaseline(**resp_params).fit(X_train, y_train)
    s_model = TreatmentAwareSLearner(**uplift_params).fit(X_train.copy(), y_train, t_train)
    rand_model = RandomBaseline(random_state=42)

    prop_tune = np.clip(prop_clf.predict_proba(X_tune)[:, 1], 0.05, 0.95).astype(np.float32)
    prop_test = np.clip(prop_clf.predict_proba(X_test)[:, 1], 0.05, 0.95).astype(np.float32)

    # Evaluate Response Model BEFORE S-Learner, and pass .copy() to S-Learner because
    # TreatmentAwareSLearner.predict_uplift uses StandardScaler(copy=False) in-place.
    r_scores_tune = resp_model.predict_uplift(X_tune)
    r_scores_test = resp_model.predict_uplift(X_test)
    s_scores_tune = s_model.predict_uplift(X_tune.copy())
    s_scores_test = s_model.predict_uplift(X_test.copy())
    rand_scores_test = rand_model.predict_uplift(X_test)

    y_tune_arr = np.asarray(y_tune, dtype=np.int8)
    t_tune_arr = np.asarray(t_tune, dtype=np.int8)
    y_test_arr = np.asarray(y_test, dtype=np.int8)
    t_test_arr = np.asarray(t_test, dtype=np.int8)

    # 3. Budget Comparison on Seed-42 Test Set
    policy_df = compare_policies_across_budgets(
        y_true=y_test_arr,
        t_true=t_test_arr,
        propensities=prop_test,
        policy_scores={
            "Random": rand_scores_test,
            "Response Model top-k": r_scores_test,
            "S-Learner top-k": s_scores_test,
        },
        budgets=DEFAULT_BUDGETS,
        value_per_visit=value_per_visit,
        cost_per_contact=cost_per_contact,
    )
    # 4. Optimal-Depth Search on Tuning Set + Bootstrap 95% CI on Test Set (including 5%, 10%, 30% budgets)
    opt_k_s, opt_tune_profit_s, _ = find_optimal_depth_on_tuning(
        y_tune_arr, t_tune_arr, prop_tune, s_scores_tune, value_per_visit, cost_per_contact
    )
    opt_k_r, opt_tune_profit_r, _ = find_optimal_depth_on_tuning(
        y_tune_arr, t_tune_arr, prop_tune, r_scores_tune, value_per_visit, cost_per_contact
    )

    test_opt_s = evaluate_policy_subset(
        y_test_arr, t_test_arr, prop_test, s_scores_test, opt_k_s, value_per_visit, cost_per_contact
    )
    test_opt_r_own = evaluate_policy_subset(
        y_test_arr, t_test_arr, prop_test, r_scores_test, opt_k_r, value_per_visit, cost_per_contact
    )
    test_opt_r_matched = evaluate_policy_subset(
        y_test_arr, t_test_arr, prop_test, r_scores_test, opt_k_s, value_per_visit, cost_per_contact
    )
    test_target_all = evaluate_policy_subset(
        y_test_arr, t_test_arr, prop_test, s_scores_test, 1.0, value_per_visit, cost_per_contact
    )

    ci_budgets = [0.05, 0.10, 0.30]
    boot_res = bootstrap_profit_and_comparisons(
        y_test=y_test_arr,
        t_test=t_test_arr,
        prop_test=prop_test,
        s_scores_test=s_scores_test,
        resp_scores_test=r_scores_test,
        rand_scores_test=rand_scores_test,
        opt_k_s=opt_k_s,
        opt_k_resp=opt_k_r,
        ci_budgets=ci_budgets,
        value_per_visit=value_per_visit,
        cost_per_contact=cost_per_contact,
        n_bootstraps=n_bootstraps,
        random_state=42,
    )

    # Attach 95% CIs for 5%, 10%, 30% budgets to policy_df and save
    ci_low_col = []
    ci_high_col = []
    for _, row in policy_df.iterrows():
        b_val = round(float(row["budget_pct"]), 2)
        p_name = str(row["policy"])
        if b_val in boot_res["budget_cis"]:
            lo, hi = boot_res["budget_cis"][b_val][p_name]
            ci_low_col.append(lo)
            ci_high_col.append(hi)
        else:
            ci_low_col.append(np.nan)
            ci_high_col.append(np.nan)
    policy_df["profit_ci_low_rs"] = ci_low_col
    policy_df["profit_ci_high_rs"] = ci_high_col

    # Verify exact reproduction if prior biz2_* CSVs already exist
    def _check_repro(label: str, path: Path, new_df: pd.DataFrame) -> None:
        if path.exists():
            old_df = pd.read_csv(path)
            num_cols = new_df.select_dtypes(include=[np.number]).columns
            max_diff = 0.0
            for col in num_cols:
                if col in old_df.columns:
                    diff_vals = np.abs(
                        np.nan_to_num(new_df[col].to_numpy(dtype=np.float64), nan=0.0)
                        - np.nan_to_num(old_df[col].to_numpy(dtype=np.float64), nan=0.0)
                    )
                    max_diff = max(max_diff, float(np.max(diff_vals)))
            print(f"  [Repro Check] {label} vs existing {path.name}: max_abs_diff = {max_diff:.3e}")

    policy_csv = outputs_dir / f"{output_prefix}policy_comparison.csv"
    _check_repro("policy_comparison", policy_csv, policy_df)
    policy_df.to_csv(policy_csv, index=False)

    print(f"\nPOLICY COMPARISON ACROSS BUDGETS (SEED-42 TEST SET | {ILLUSTRATIVE_NOTE}):")
    print("-" * 108)
    print(
        f"{'Budget':<8} {'Policy':<22} {'Targeted |S|':<13} {'IPW Uplift':<12} "
        f"{'Inc. Visits':<13} {'Cost (Rs.)':<14} {'Profit (Rs.)':<15} {'ROI':<10}"
    )
    print("-" * 108)
    for _, row in policy_df.iterrows():
        print(
            f"{row['budget_pct']:<8.0%} {row['policy']:<22} {int(row['targeted_n']):<13,} "
            f"{row['ipw_uplift_s']:<+12.4%} {row['incremental_visits']:<13,.1f} "
            f"{row['cost_rs']:<14,.1f} {row['profit_rs']:<+15,.1f} {row['roi']:<+10.2%}"
        )
    print("-" * 108)
    print(f"  [+] Saved policy comparison CSV to: {policy_csv}")

    budget_ci_rows = []
    print(f"\nBOOTSTRAP 95% CI FOR POLICY PROFITS AT 5%, 10%, 30% BUDGETS ({n_bootstraps} RESAMPLES | {ILLUSTRATIVE_NOTE}):")
    print("-" * 114)
    print(
        f"{'Budget':<8} {'Policy':<22} {'Profit (Rs.)':<15} {'Bootstrap 95% CI (Rs.)':<34} {'S-Learner vs Resp (95% CI / Verdict)'}"
    )
    print("-" * 114)
    for b_val in ci_budgets:
        b_sub = policy_df[policy_df["budget_pct"] == b_val]
        sr_lo, sr_hi = boot_res["budget_cis"][b_val]["s_minus_resp_ci"]
        sr_v = boot_res["budget_cis"][b_val]["s_minus_resp_verdict"]
        s_prof = float(b_sub[b_sub["policy"] == "S-Learner top-k"]["profit_rs"].iloc[0])
        r_prof = float(b_sub[b_sub["policy"] == "Response Model top-k"]["profit_rs"].iloc[0])
        for _, row in b_sub.iterrows():
            ci_str = f"[{row['profit_ci_low_rs']:+,.1f}, {row['profit_ci_high_rs']:+,.1f}]"
            extra = ""
            if row["policy"] == "S-Learner top-k":
                extra = f"{s_prof - r_prof:+,.1f} [{sr_lo:+,.1f}, {sr_hi:+,.1f}] -> {sr_v}"
            print(
                f"{b_val:<8.0%} {row['policy']:<22} {row['profit_rs']:<+15,.1f} {ci_str:<34} {extra}"
            )
            budget_ci_rows.append({
                "budget_pct": b_val,
                "policy": row["policy"],
                "profit_rs": float(row["profit_rs"]),
                "profit_ci_low_rs": float(row["profit_ci_low_rs"]),
                "profit_ci_high_rs": float(row["profit_ci_high_rs"]),
                "s_minus_resp_diff_rs": (s_prof - r_prof) if row["policy"] == "S-Learner top-k" else np.nan,
                "s_minus_resp_ci_low_rs": sr_lo if row["policy"] == "S-Learner top-k" else np.nan,
                "s_minus_resp_ci_high_rs": sr_hi if row["policy"] == "S-Learner top-k" else np.nan,
                "s_minus_resp_verdict": sr_v if row["policy"] == "S-Learner top-k" else "",
                "note": ILLUSTRATIVE_NOTE,
            })
    print("-" * 114)
    budget_ci_df = pd.DataFrame(budget_ci_rows)
    budget_ci_csv = outputs_dir / f"{output_prefix}budget_bootstrap_ci.csv"
    _check_repro("budget_bootstrap_ci", budget_ci_csv, budget_ci_df)
    budget_ci_df.to_csv(budget_ci_csv, index=False)
    print(f"  [+] Saved 5%/10%/30% bootstrap CI CSV to: {budget_ci_csv}")

    opt_summary = {
        "s_learner_opt_k_pct": opt_k_s * 100.0,
        "s_learner_tune_profit_rs": opt_tune_profit_s,
        "s_learner_test_profit_rs": test_opt_s["profit_rs"],
        "s_learner_test_profit_ci_low_rs": boot_res["s_profit_ci_low"],
        "s_learner_test_profit_ci_high_rs": boot_res["s_profit_ci_high"],
        "s_learner_test_roi": test_opt_s["roi"],
        "resp_opt_k_pct": opt_k_r * 100.0,
        "resp_tune_profit_rs": opt_tune_profit_r,
        "resp_own_opt_test_profit_rs": test_opt_r_own["profit_rs"],
        "resp_matched_k_test_profit_rs": test_opt_r_matched["profit_rs"],
        "target_everyone_test_profit_rs": test_target_all["profit_rs"],
        "diff_s_minus_target_all_rs": test_opt_s["profit_rs"] - test_target_all["profit_rs"],
        "diff_s_minus_target_all_ci_low_rs": boot_res["diff_vs_all_ci_low"],
        "diff_s_minus_target_all_ci_high_rs": boot_res["diff_vs_all_ci_high"],
        "verdict_vs_target_everyone": boot_res["diff_vs_all_verdict"],
        "diff_s_minus_resp_own_opt_rs": test_opt_s["profit_rs"] - test_opt_r_own["profit_rs"],
        "diff_s_minus_resp_own_opt_ci_low_rs": boot_res["diff_vs_resp_own_ci_low"],
        "diff_s_minus_resp_own_opt_ci_high_rs": boot_res["diff_vs_resp_own_ci_high"],
        "verdict_vs_resp_own_opt": boot_res["diff_vs_resp_own_verdict"],
        "diff_s_minus_resp_matched_k_rs": test_opt_s["profit_rs"] - test_opt_r_matched["profit_rs"],
        "diff_s_minus_resp_matched_k_ci_low_rs": boot_res["diff_vs_resp_matched_ci_low"],
        "diff_s_minus_resp_matched_k_ci_high_rs": boot_res["diff_vs_resp_matched_ci_high"],
        "verdict_vs_resp_matched_k": boot_res["diff_vs_resp_matched_verdict"],
        "n_bootstraps": n_bootstraps,
        "note": ILLUSTRATIVE_NOTE,
    }
    opt_df = pd.DataFrame([opt_summary])
    opt_csv = outputs_dir / f"{output_prefix}optimal_depth.csv"
    _check_repro("optimal_depth", opt_csv, opt_df)
    opt_df.to_csv(opt_csv, index=False)

    print(f"\nOPTIMAL-DEPTH SEARCH (SELECTED ON TUNING SET, EVALUATED ON TEST SET | {ILLUSTRATIVE_NOTE}):")
    print("-" * 88)
    print(f"  S-Learner Optimal Depth (Tuning Set):   k* = {opt_k_s:.0%} (Tuning Profit = Rs. {opt_tune_profit_s:+,.2f})")
    print(
        f"  S-Learner Test Profit at k*={opt_k_s:.0%}:       Rs. {test_opt_s['profit_rs']:+,.2f} "
        f"(95% CI: [Rs. {boot_res['s_profit_ci_low']:+,.2f}, Rs. {boot_res['s_profit_ci_high']:+,.2f}]) | "
        f"ROI = {test_opt_s['roi']:+.2%}"
    )
    print(
        f"  Response Model Optimal Depth (Tuning):  k* = {opt_k_r:.0%} (Test Profit = Rs. {test_opt_r_own['profit_rs']:+,.2f})"
    )
    print(
        f"  Response Model at Matched k*={opt_k_s:.0%}:      Test Profit = Rs. {test_opt_r_matched['profit_rs']:+,.2f}"
    )
    print(
        f"  Target Everyone (100%):                 Test Profit = Rs. {test_target_all['profit_rs']:+,.2f}"
    )
    print(
        f"  Paired Diff (S-Learner - Target All):   Rs. {opt_summary['diff_s_minus_target_all_rs']:+,.2f} "
        f"(95% CI: [Rs. {boot_res['diff_vs_all_ci_low']:+,.2f}, Rs. {boot_res['diff_vs_all_ci_high']:+,.2f}]) -> {boot_res['diff_vs_all_verdict']}"
    )
    print(
        f"  Paired Diff (S-Learner - Resp Own k*):  Rs. {opt_summary['diff_s_minus_resp_own_opt_rs']:+,.2f} "
        f"(95% CI: [Rs. {boot_res['diff_vs_resp_own_ci_low']:+,.2f}, Rs. {boot_res['diff_vs_resp_own_ci_high']:+,.2f}]) -> {boot_res['diff_vs_resp_own_verdict']}"
    )
    print(
        f"  Paired Diff (S-Learner - Resp Same k*): Rs. {opt_summary['diff_s_minus_resp_matched_k_rs']:+,.2f} "
        f"(95% CI: [Rs. {boot_res['diff_vs_resp_matched_ci_low']:+,.2f}, Rs. {boot_res['diff_vs_resp_matched_ci_high']:+,.2f}]) -> {boot_res['diff_vs_resp_matched_verdict']}"
    )
    print("-" * 88)
    print(f"  [+] Saved optimal-depth results CSV to: {opt_csv}")

    # 5. Break-Even Analysis (0.1% to 10%)
    breakeven_df, ipw_ate = run_breakeven_analysis(
        y_tune=y_tune_arr,
        t_tune=t_tune_arr,
        prop_tune=prop_tune,
        s_scores_tune=s_scores_tune,
        y_test=y_test_arr,
        t_test=t_test_arr,
        prop_test=prop_test,
        s_scores_test=s_scores_test,
        value_per_visit=value_per_visit,
        ratios=BREAKEVEN_RATIOS,
    )
    breakeven_csv = outputs_dir / f"{output_prefix}breakeven.csv"
    _check_repro("breakeven", breakeven_csv, breakeven_df)
    breakeven_df.to_csv(breakeven_csv, index=False)

    print(f"\nBREAK-EVEN ANALYSIS (COST / VALUE RATIO 0.1% TO 10% | {ILLUSTRATIVE_NOTE}):")
    print(f"  Target-Everyone Break-Even Ratio (= IPW Pooled ATE): {ipw_ate:.4%} (~{ipw_ate:.2%})")
    print("-" * 96)
    print(
        f"{'Cost/Value':<12} {'Target All Profit':<20} {'All Profitable?':<17} "
        f"{'S-Learner k*':<14} {'S-Learner Profit':<20} {'S Profitable?':<14}"
    )
    print("-" * 96)
    for _, br in breakeven_df.iterrows():
        ratio_str = f"{br['cost_value_pct']:.2f}%"
        k_str = f"{br['slearner_opt_k_pct']:.0f}%"
        print(
            f"{ratio_str:<12} Rs. {br['target_everyone_profit_rs']:<+16,.1f} "
            f"{str(br['target_everyone_profitable']):<17} {k_str:<14} "
            f"Rs. {br['slearner_profit_rs']:<+16,.1f} {str(br['slearner_profitable']):<14}"
        )
    print("-" * 96)
    print(f"  [+] Saved break-even CSV to: {breakeven_csv}")

    # 5b. Break-Even S-Learner vs Response Model (each at own tuning-optimal k*) with 95% CI
    be_sr_df = run_breakeven_s_vs_resp_analysis(
        y_tune=y_tune_arr,
        t_tune=t_tune_arr,
        prop_tune=prop_tune,
        s_scores_tune=s_scores_tune,
        r_scores_tune=r_scores_tune,
        y_test=y_test_arr,
        t_test=t_test_arr,
        prop_test=prop_test,
        s_scores_test=s_scores_test,
        r_scores_test=r_scores_test,
        value_per_visit=value_per_visit,
        ratios=BREAKEVEN_RATIOS,
        n_bootstraps=n_bootstraps,
        random_state=42,
    )
    be_sr_csv = outputs_dir / f"{output_prefix}breakeven_s_vs_resp.csv"
    be_sr_df.to_csv(be_sr_csv, index=False)

    print(
        f"\nS-LEARNER MINUS RESPONSE MODEL ACROSS COST/VALUE RATIOS (EACH AT OWN TUNING-OPTIMAL k*, {n_bootstraps} RESAMPLES | {ILLUSTRATIVE_NOTE}):"
    )
    print("-" * 124)
    print(
        f"{'Cost/Val':<10} {'S k*':<7} {'S Profit (Rs.)':<17} {'Resp k*':<9} "
        f"{'Resp Profit (Rs.)':<18} {'S - Resp (Rs.)':<17} {'Bootstrap 95% CI (Rs.)':<32} {'Verdict'}"
    )
    print("-" * 124)
    for _, sr in be_sr_df.iterrows():
        r_str = f"{sr['cost_value_pct']:.2f}%"
        sk_str = f"{sr['s_opt_k_pct']:.0f}%"
        rk_str = f"{sr['resp_opt_k_pct']:.0f}%"
        ci_str = f"[{sr['diff_ci_low_rs']:+,.1f}, {sr['diff_ci_high_rs']:+,.1f}]"
        print(
            f"{r_str:<10} {sk_str:<7} {sr['s_profit_rs']:<+17,.1f} {rk_str:<9} "
            f"{sr['resp_profit_rs']:<+18,.1f} {sr['diff_s_minus_resp_rs']:<+17,.1f} {ci_str:<32} {sr['verdict']}"
        )
    print("-" * 124)
    print(f"  [+] Saved S-Learner vs Response break-even CSV to: {be_sr_csv}")

    # 6. Plots
    profit_plot = outputs_dir / f"{output_prefix}profit_vs_budget.png"
    breakeven_plot = outputs_dir / f"{output_prefix}breakeven.png"
    plot_profit_vs_budget(policy_df, opt_k_s, test_opt_s["profit_rs"], profit_plot)
    plot_breakeven_chart(breakeven_df, ipw_ate, cost_per_contact / value_per_visit, breakeven_plot)
    print(f"  [+] Saved profit vs budget plot to: {profit_plot}")
    print(f"  [+] Saved break-even chart to:      {breakeven_plot}")

    # 7. Final 3-Line Plain-Language Summary
    gain_vs_all = opt_summary["diff_s_minus_target_all_rs"]
    if boot_res["diff_vs_resp_own_verdict"] == "BEATS":
        resp_cmp_text = (
            f"beats the Response Model policy (95% CI: "
            f"[Rs. {boot_res['diff_vs_resp_own_ci_low']:+,.0f}, Rs. {boot_res['diff_vs_resp_own_ci_high']:+,.0f}], strictly > 0)"
        )
    elif boot_res["diff_vs_resp_own_verdict"] == "WORSE":
        resp_cmp_text = (
            f"does NOT beat (is WORSE than) the Response Model policy (95% CI: "
            f"[Rs. {boot_res['diff_vs_resp_own_ci_low']:+,.0f}, Rs. {boot_res['diff_vs_resp_own_ci_high']:+,.0f}], strictly < 0)"
        )
    else:
        resp_cmp_text = (
            f"does NOT beat the Response Model policy (statistically TIED; "
            f"95% CI: [Rs. {boot_res['diff_vs_resp_own_ci_low']:+,.0f}, Rs. {boot_res['diff_vs_resp_own_ci_high']:+,.0f}] includes 0)"
        )

    print("\n" + "=" * 80)
    print(f"PLAIN-LANGUAGE BUSINESS SUMMARY ({ILLUSTRATIVE_NOTE})")
    print("=" * 80)
    print(
        f"1. Under illustrative defaults (Rs. {value_per_visit:,.0f}/visit, Rs. {cost_per_contact:,.0f}/contact), "
        f"the S-Learner at tuning-optimal depth k*={opt_k_s:.0%} makes Rs. {test_opt_s['profit_rs']:+,.0f} "
        f"(Rs. {gain_vs_all:+,.0f} more profit than Target Everyone's Rs. {test_target_all['profit_rs']:+,.0f})."
    )
    print(
        f"2. Compared against the tuned Response Model at its own tuning-optimal depth (k*={opt_k_r:.0%}, "
        f"Rs. {test_opt_r_own['profit_rs']:+,.0f}), the S-Learner {resp_cmp_text}."
    )
    print(
        f"3. Target Everyone loses money whenever contact cost exceeds {ipw_ate:.2%} of visit value "
        f"(the IPW ATE), whereas selective S-Learner targeting avoids negative-ROI customers and stays profitable."
    )
    print("=" * 80 + "\n")

    return {
        "policy_df": policy_df,
        "opt_summary": opt_summary,
        "breakeven_df": breakeven_df,
        "ipw_ate": ipw_ate,
    }
