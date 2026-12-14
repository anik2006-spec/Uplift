"""Baseline models for uplift benchmarking.

Includes:
1. Random Baseline: Assigns uniform random uplift scores.
2. Response Model Baseline: A standard supervised LightGBM classifier that
   predicts conversion probability P(Y=1 | X), ignoring treatment.
"""

from typing import Any, Dict, Optional
import lightgbm as lgb
import numpy as np
import pandas as pd


class RandomBaseline:
    """Random uplift baseline model.

    Generates uniformly distributed random scores to serve as an uninformative benchmark.
    """

    def __init__(self, random_state: Optional[int] = 42):
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None, t: Optional[pd.Series] = None) -> "RandomBaseline":
        """No-op fit method to conform to estimator interface."""
        return self

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray:
        """Generate random uplift predictions for each sample in X.

        Args:
            X: Feature matrix.

        Returns:
            np.ndarray: Random scores in [0, 1] as float32.
        """
        rng = np.random.default_rng(self.random_state)
        return rng.uniform(0.0, 1.0, size=len(X)).astype(np.float32)


class ResponseModelBaseline:
    """Response model baseline.

    Trains a LightGBM classifier to estimate P(Y=1 | X), ignoring treatment entirely.
    In traditional marketing, users with high conversion probability are targeted,
    often misallocating spend to 'Sure Things'.
    """

    def __init__(self, **lgb_params: Any):
        """Initialize with LightGBM hyperparameters."""
        self.params: Dict[str, Any] = lgb_params
        self.model: Optional[lgb.LGBMClassifier] = None

    def fit(self, X: pd.DataFrame, y: pd.Series, t: Optional[pd.Series] = None) -> "ResponseModelBaseline":
        """Fit LightGBM on features X to predict outcome y, ignoring treatment t.

        Args:
            X: Training features.
            y: Training binary outcome.
            t: Ignored treatment series.

        Returns:
            self: Fitted instance.
        """
        self.model = lgb.LGBMClassifier(**self.params)
        self.model.fit(X, y)
        return self

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray:
        """Predict probability of response P(Y=1 | X) as the targeting score.

        Args:
            X: Feature matrix.

        Returns:
            np.ndarray: Predicted response probabilities as float32.
        """
        if self.model is None:
            raise RuntimeError("Model has not been fitted yet. Call fit() first.")
        # Return probability of positive class (Y=1) as float32
        return self.model.predict_proba(X)[:, 1].astype(np.float32)


if __name__ == "__main__":
    from src.load_data import load_hillstrom
    from src.split import stratified_train_val_test_split

    X, y, t = load_hillstrom()
    X_train, _, X_test, y_train, _, y_test, _, _, _ = stratified_train_val_test_split(X, y, t)

    # Random model test
    rand_m = RandomBaseline(random_state=42)
    rand_scores = rand_m.predict_uplift(X_test)
    print(f"Random Baseline Sample Scores: {rand_scores[:5]}")

    # Response model test
    resp_m = ResponseModelBaseline(n_estimators=50, random_state=42, verbose=-1)
    resp_m.fit(X_train, y_train)
    resp_scores = resp_m.predict_uplift(X_test)
    print(f"Response Model Sample Probabilities: {resp_scores[:5]}")

