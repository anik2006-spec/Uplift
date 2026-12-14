"""Randomization and covariate balance verification module.

Checks for balance between treated and control groups using Standardized Mean
Difference (SMD) and computes the naive Average Treatment Effect (ATE).
"""

from typing import Any, Dict, Tuple, Union
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


def compute_smd(X: pd.DataFrame, t: pd.Series) -> pd.DataFrame:
    """Compute Standardized Mean Difference (SMD) for all features between treated and control.

    Args:
        X: Feature matrix.
        t: Binary treatment indicator series (1 = treated, 0 = control).

    Returns:
        pd.DataFrame: Table with columns ['feature', 'mean_treated', 'mean_control',
            'smd', 'abs_smd', 'flag_imbalanced'] sorted by absolute SMD descending.
    """
    treated_mask = t == 1
    control_mask = t == 0

    X_treated = X[treated_mask]
    X_control = X[control_mask]

    mean_t = X_treated.mean()
    mean_c = X_control.mean()

    var_t = X_treated.var()
    var_c = X_control.var()

    pooled_std = np.sqrt((var_t + var_c) / 2.0)
    # Avoid zero division
    pooled_std_safe = np.where(pooled_std == 0, np.nan, pooled_std)
    smd = (mean_t - mean_c) / pooled_std_safe
    smd = smd.fillna(0.0)

    smd_df = pd.DataFrame(
        {
            "feature": X.columns,
            "mean_treated": mean_t.values,
            "mean_control": mean_c.values,
            "smd": smd.values,
            "abs_smd": np.abs(smd.values),
            "flag_imbalanced": np.abs(smd.values) > 0.1,
        }
    ).sort_values(by="abs_smd", ascending=False).reset_index(drop=True)

    return smd_df


def compute_naive_ate(y: pd.Series, t: pd.Series) -> Dict[str, float]:
    """Compute naive Average Treatment Effect (ATE) with a 95% confidence interval.

    ATE = E[Y | T=1] - E[Y | T=0]
    SE = sqrt(Var(Y1)/N1 + Var(Y0)/N0)
    95% CI = [ATE - 1.96 * SE, ATE + 1.96 * SE]

    Args:
        y: Binary outcome series.
        t: Binary treatment indicator series.

    Returns:
        Dict[str, float]: Dictionary containing treated_mean, control_mean,
            ate, se, ci_lower, and ci_upper.
    """
    y_treated = y[t == 1]
    y_control = y[t == 0]

    n_t = len(y_treated)
    n_c = len(y_control)

    mean_t = float(y_treated.mean())
    mean_c = float(y_control.mean())

    ate = mean_t - mean_c

    var_t = float(y_treated.var(ddof=1)) if n_t > 1 else 0.0
    var_c = float(y_control.var(ddof=1)) if n_c > 1 else 0.0

    se = float(np.sqrt((var_t / n_t) + (var_c / n_c)))
    ci_lower = ate - 1.96 * se
    ci_upper = ate + 1.96 * se

    return {
        "treated_conversion": mean_t,
        "control_conversion": mean_c,
        "naive_ate": ate,
        "se": se,
        "ci_lower_95": ci_lower,
        "ci_upper_95": ci_upper,
    }


def compute_propensity_cv(
    X: pd.DataFrame,
    t: pd.Series,
    n_splits: int = 5,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, float, float]:
    """Compute 5-fold cross-validated propensity AUC predicting treatment from covariates.

    Args:
        X: Feature matrix.
        t: Binary treatment indicator.
        n_splits: Number of CV folds (default: 5).
        random_state: Random seed for fold splitting.

    Returns:
        Tuple of (cv_results_df, feature_importance_df, mean_auc, std_auc).
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    t_arr = np.asarray(t, dtype=np.int8)

    importances_split = np.zeros(X.shape[1], dtype=np.float64)
    importances_gain = np.zeros(X.shape[1], dtype=np.float64)
    fold_records = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, t_arr), start=1):
        X_tr, t_tr = X.iloc[train_idx], t_arr[train_idx]
        X_va, t_va = X.iloc[val_idx], t_arr[val_idx]

        clf = lgb.LGBMClassifier(
            n_estimators=100,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=50,
            n_jobs=-1,
            verbose=-1,
            random_state=random_state + fold,
        )
        clf.fit(X_tr, t_tr)
        preds = clf.predict_proba(X_va)[:, 1]
        auc = float(roc_auc_score(t_va, preds))

        importances_split += clf.booster_.feature_importance(importance_type="split")
        importances_gain += clf.booster_.feature_importance(importance_type="gain")
        fold_records.append({
            "fold": fold,
            "train_samples": len(train_idx),
            "val_samples": len(val_idx),
            "auc": auc,
        })

    importances_split /= float(n_splits)
    importances_gain /= float(n_splits)
    total_gain = float(np.sum(importances_gain))
    gain_pct = (importances_gain / total_gain * 100.0) if total_gain > 0 else np.zeros_like(importances_gain)

    cv_results_df = pd.DataFrame(fold_records)
    mean_auc = float(cv_results_df["auc"].mean())
    std_auc = float(cv_results_df["auc"].std())

    feature_importance_df = pd.DataFrame({
        "feature": X.columns,
        "importance_split": importances_split,
        "importance_gain": importances_gain,
        "importance_gain_pct": gain_pct,
    }).sort_values(by="importance_gain", ascending=False).reset_index(drop=True)

    return cv_results_df, feature_importance_df, mean_auc, std_auc


def check_randomization(
    X: pd.DataFrame,
    y: pd.Series,
    t: pd.Series,
    threshold: float = 0.1,
    verbose: bool = True,
    return_propensity: bool = False,
) -> Union[Tuple[pd.DataFrame, Dict[str, float]], Tuple[pd.DataFrame, Dict[str, float], Dict[str, Any]]]:
    """Run full randomization check: covariate balance (SMD), naive ATE with 95% CI, and 5-fold propensity AUC.

    Args:
        X: Feature matrix.
        y: Outcome series.
        t: Treatment series.
        threshold: Imbalance threshold for absolute SMD (default 0.1).
        verbose: If True, print formatted report to stdout.
        return_propensity: If True, also return 5-fold propensity diagnostics dict.

    Returns:
        Tuple of (smd_table, ate_results) or (smd_table, ate_results, propensity_results).
    """
    smd_df = compute_smd(X, t)
    ate_results = compute_naive_ate(y, t)
    cv_df, fi_df, prop_mean_auc, prop_std_auc = compute_propensity_cv(X, t, n_splits=5, random_state=42)
    propensity_results = {
        "mean_auc": prop_mean_auc,
        "std_auc": prop_std_auc,
        "cv_df": cv_df,
        "feature_importance_df": fi_df,
    }

    if verbose:
        print("=" * 78)
        print("RANDOMIZATION & COVARIATE BALANCE CHECK")
        print("=" * 78)
        print(f"Total Sample Size: {len(X):,} | Treated: {(t == 1).sum():,} | Control: {(t == 0).sum():,}")
        print("\nCovariate Balance (Standardized Mean Difference - sorted by |SMD|):")
        print("-" * 78)
        print(f"{'Feature':<35} {'Treated':<10} {'Control':<10} {'SMD':<10} {'|SMD|':<10} {'Flag (>0.1)'}")
        print("-" * 78)

        flagged_count = 0
        for _, row in smd_df.iterrows():
            flag = " [!] IMBALANCED" if row["abs_smd"] > threshold else " OK"
            if row["abs_smd"] > threshold:
                flagged_count += 1
            print(
                f"{row['feature']:<35} {row['mean_treated']:<10.4f} {row['mean_control']:<10.4f} "
                f"{row['smd']:<10.4f} {row['abs_smd']:<10.4f}{flag}"
            )

        print("-" * 78)
        if flagged_count == 0:
            print("Balance Check Passed: All features have |SMD| <= 0.1 (valid randomized trial).")
        else:
            print(f"Warning: {flagged_count} feature(s) exceeded the |SMD| threshold of {threshold}.")

        print("\n" + "=" * 78)
        print("5-FOLD PROPENSITY CHECK (TREATMENT PREDICTABILITY)")
        print("=" * 78)
        fold_str = " | ".join([f"F{int(r['fold'])}={r['auc']:.5f}" for _, r in cv_df.iterrows()])
        print(f"  5-Fold CV Propensity AUC: {prop_mean_auc:.5f} +/- {prop_std_auc:.5f}")
        print(f"  Per-Fold AUCs:            {fold_str}")

        print("\n" + "=" * 78)
        print("NAIVE AVERAGE TREATMENT EFFECT (ATE)")
        print("=" * 78)
        print(f"  Treated Conversion:  {ate_results['treated_conversion']:.4%}")
        print(f"  Control Conversion:  {ate_results['control_conversion']:.4%}")
        print(f"  Naive ATE:           {ate_results['naive_ate']:+.4%} ({ate_results['naive_ate']:+.5f})")
        print(f"  Standard Error (SE): {ate_results['se']:.5f}")
        print(f"  95% Conf. Interval:  [{ate_results['ci_lower_95']:+.4%}, {ate_results['ci_upper_95']:+.4%}]")
        print("=" * 78 + "\n")

    if return_propensity:
        return smd_df, ate_results, propensity_results
    return smd_df, ate_results


if __name__ == "__main__":
    from src.load_data import load_hillstrom

    X, y, t = load_hillstrom()
    check_randomization(X, y, t)

