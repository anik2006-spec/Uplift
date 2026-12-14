"""Data splitting module with combined treatment-outcome stratification.

Ensures that train, validation, and test subsets maintain balanced proportions
of all four counterfactual quadrants (Treated/Control x Converted/Non-Converted).
"""

from typing import Tuple
import pandas as pd
from sklearn.model_selection import train_test_split


def stratified_train_val_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    t: pd.Series,
    test_size: float = 0.3,
    val_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.Series,
    pd.Series,
    pd.Series,
    pd.Series,
    pd.Series,
]:
    """Split dataset into train, validation, and test sets with joint (treatment, outcome) stratification.

    Args:
        X: Feature matrix.
        y: Binary outcome series.
        t: Binary treatment series.
        test_size: Fraction of the data reserved for the test set (default 0.3).
        val_size: Fraction of the remaining training data reserved for validation (default 0.2).
        random_state: Seed for reproducible random splitting.

    Returns:
        Tuple of (X_train, X_val, X_test, y_train, y_val, y_test, t_train, t_val, t_test).
    """
    # Create combined stratification key: e.g. "0_0", "0_1", "1_0", "1_1"
    strat_key = t.astype(str) + "_" + y.astype(str)

    # First split: Separate test set (e.g. 30%)
    X_train_val, X_test, y_train_val, y_test, t_train_val, t_test, strat_train_val, _ = (
        train_test_split(
            X,
            y,
            t,
            strat_key,
            test_size=test_size,
            random_state=random_state,
            stratify=strat_key,
        )
    )

    # Second split: Carve validation set from training portion
    if val_size > 0.0:
        X_train, X_val, y_train, y_val, t_train, t_val = train_test_split(
            X_train_val,
            y_train_val,
            t_train_val,
            test_size=val_size,
            random_state=random_state,
            stratify=strat_train_val,
        )
    else:
        X_train, y_train, t_train = X_train_val, y_train_val, t_train_val
        X_val, y_val, t_val = pd.DataFrame(columns=X.columns), pd.Series(dtype=int), pd.Series(dtype=int)

    return (
        X_train.reset_index(drop=True),
        X_val.reset_index(drop=True),
        X_test.reset_index(drop=True),
        y_train.reset_index(drop=True),
        y_val.reset_index(drop=True),
        y_test.reset_index(drop=True),
        t_train.reset_index(drop=True),
        t_val.reset_index(drop=True),
        t_test.reset_index(drop=True),
    )


def carve_tuning_set(
    X: pd.DataFrame,
    y: pd.Series,
    t: pd.Series,
    tune_size: float = 0.15,
    random_state: int = 42,
) -> Tuple[
    pd.DataFrame,
    pd.Series,
    pd.Series,
    pd.DataFrame,
    pd.Series,
    pd.Series,
]:
    """Carve out a fixed tuning set strictly before any evaluation seed splits.

    Stratified jointly on treatment AND outcome to preserve counterfactual balance.
    The resulting tuning set is strictly quarantined for hyperparameter tuning
    and excluded from all subsequent train/test splits across all random seeds.

    Args:
        X: Feature matrix.
        y: Binary outcome series.
        t: Binary treatment series.
        tune_size: Fraction of the data reserved for the tuning set (default 0.15).
        random_state: Random seed for reproducibility (default 42).

    Returns:
        Tuple of (X_eval, y_eval, t_eval, X_tune, y_tune, t_tune).
    """
    strat_key = t.astype(str) + "_" + y.astype(str)
    X_eval, X_tune, y_eval, y_tune, t_eval, t_tune = train_test_split(
        X,
        y,
        t,
        test_size=tune_size,
        stratify=strat_key,
        random_state=random_state,
    )
    return (
        X_eval.reset_index(drop=True),
        y_eval.reset_index(drop=True),
        t_eval.reset_index(drop=True),
        X_tune.reset_index(drop=True),
        y_tune.reset_index(drop=True),
        t_tune.reset_index(drop=True),
    )


if __name__ == "__main__":
    from src.load_data import load_hillstrom

    X, y, t = load_hillstrom()
    X_train, X_val, X_test, y_train, y_val, y_test, t_train, t_val, t_test = (
        stratified_train_val_test_split(X, y, t, test_size=0.3, val_size=0.2, random_state=42)
    )

    print("Stratified Split Summary:")
    print(f"  Train Set: {len(X_train):,} samples ({(len(X_train)/len(X)):.1%}) | "
          f"Treated: {t_train.mean():.2%} | Conv: {y_train.mean():.2%}")
    print(f"  Val Set:   {len(X_val):,} samples ({(len(X_val)/len(X)):.1%}) | "
          f"Treated: {t_val.mean():.2%} | Conv: {y_val.mean():.2%}")
    print(f"  Test Set:  {len(X_test):,} samples ({(len(X_test)/len(X)):.1%}) | "
          f"Treated: {t_test.mean():.2%} | Conv: {y_test.mean():.2%}")

