"""Uplift models module: T-Learner and X-Learner implementations.

T-Learner fits two separate LightGBM classifiers (one for treated, one for control)
and predicts uplift as the difference in estimated conversion probabilities.
X-Learner uses CausalML's BaseXClassifier with LightGBM base learners.
"""

import warnings
from typing import Any, Dict, Optional
import lightgbm as lgb
import numpy as np
import pandas as pd
from causalml.inference.meta import BaseXClassifier
from sklearn.preprocessing import StandardScaler

# Suppress pandas Copy-on-Write ChainedAssignmentError triggered inside CausalML Cython internals
if hasattr(pd, "errors") and hasattr(pd.errors, "ChainedAssignmentError"):
    warnings.filterwarnings("ignore", category=pd.errors.ChainedAssignmentError)

# Shared LightGBM hyperparameters for fair model comparison
DEFAULT_LGBM_PARAMS: Dict[str, Any] = {
    "n_estimators": 100,
    "learning_rate": 0.05,
    "max_depth": 5,
    "num_leaves": 31,
    "min_child_samples": 50,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "n_jobs": -1,
    "random_state": 42,
    "verbose": -1,
}


class TLearner:
    """Two-Model T-Learner for uplift estimation.

    Estimates:
        tau(x) = E[Y | X=x, T=1] - E[Y | X=x, T=0]
    by fitting separate LightGBM classifiers on treated and control cohorts.
    """

    def __init__(self, **lgb_params: Any):
        """Initialize with hyperparameters (merging with defaults)."""
        self.params: Dict[str, Any] = {**DEFAULT_LGBM_PARAMS, **lgb_params}
        self.model_treated: Optional[lgb.LGBMClassifier] = None
        self.model_control: Optional[lgb.LGBMClassifier] = None
        self.feature_names_: Optional[list] = None
        self.scaler: Optional[StandardScaler] = None

    def fit(self, X: pd.DataFrame, y: pd.Series, t: pd.Series) -> "TLearner":
        """Fit treated and control classifiers on their respective subsets.

        Preprocessing is fitted on training data only.

        Args:
            X: Training features.
            y: Training binary outcome.
            t: Training binary treatment (1 = treated, 0 = control).

        Returns:
            self: Fitted instance.
        """
        self.feature_names_ = list(X.columns)

        # Preprocessing fitted strictly on training data
        self.scaler = StandardScaler(copy=True)
        X_scaled = self.scaler.fit_transform(X).astype(np.float32)

        t_arr = np.asarray(t)
        y_arr = np.asarray(y)

        # Split into treated and control training groups
        X_t = X_scaled[t_arr == 1]
        y_t = y_arr[t_arr == 1]

        X_c = X_scaled[t_arr == 0]
        y_c = y_arr[t_arr == 0]

        # Model 1: E[Y | X, T=1]
        self.model_treated = lgb.LGBMClassifier(**self.params)
        self.model_treated.fit(X_t, y_t)

        # Model 0: E[Y | X, T=0]
        self.model_control = lgb.LGBMClassifier(**self.params)
        self.model_control.fit(X_c, y_c)

        return self

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray:
        """Estimate uplift: P(Y=1 | X, T=1) - P(Y=1 | X, T=0).

        Args:
            X: Features matrix.

        Returns:
            np.ndarray: Estimated uplift scores.
        """
        if self.model_treated is None or self.model_control is None or self.scaler is None:
            raise RuntimeError("Model has not been fitted yet. Call fit() first.")

        # Transform using training scaler
        X_scaled = self.scaler.transform(X).astype(np.float32)

        p_treated = self.model_treated.predict_proba(X_scaled)[:, 1]
        p_control = self.model_control.predict_proba(X_scaled)[:, 1]

        return (p_treated - p_control).astype(np.float32)


class XLearner:
    """X-Learner using CausalML BaseXClassifier with LightGBM.

    The X-Learner performs two-stage counterfactual imputation and propensity-weighted
    treatment effect aggregation, especially effective with imbalanced treatment splits.
    """

    def __init__(self, **lgb_params: Any):
        """Initialize with hyperparameters (merging with defaults)."""
        self.params: Dict[str, Any] = {**DEFAULT_LGBM_PARAMS, **lgb_params}
        self.model: Optional[BaseXClassifier] = None
        self.feature_names_: Optional[list] = None
        self.scaler: Optional[StandardScaler] = None
        self.propensity_: Optional[float] = None

    def fit(self, X: pd.DataFrame, y: pd.Series, t: pd.Series) -> "XLearner":
        """Fit the X-Learner on training features, outcomes, and treatment assignments.

        Preprocessing is fitted on training data only.

        Args:
            X: Training features.
            y: Training outcome.
            t: Training treatment indicator.

        Returns:
            self: Fitted instance.
        """
        self.feature_names_ = list(X.columns)

        # Preprocessing fitted strictly on training data
        self.scaler = StandardScaler(copy=True)
        X_scaled = self.scaler.fit_transform(X).astype(np.float32)

        # Stage 1: Classification for outcomes
        outcome_learner = lgb.LGBMClassifier(**self.params)
        # Stage 2: Regression for imputed treatment effects
        effect_learner = lgb.LGBMRegressor(**self.params)

        self.model = BaseXClassifier(
            outcome_learner=outcome_learner,
            effect_learner=effect_learner,
            control_name=0,
        )

        t_arr = np.asarray(t, dtype=np.int8)
        y_arr = np.asarray(y, dtype=np.int8)

        # In randomized trials, pass empirical propensity to avoid costly CV LogisticRegression
        self.propensity_ = float(t_arr.mean())
        p_train = np.full(len(t_arr), self.propensity_, dtype=np.float32)

        self.model.fit(
            X=X_scaled,
            treatment=t_arr,
            y=y_arr,
            p=p_train,
        )

        return self

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray:
        """Estimate Individual Treatment Effect (ITE) / uplift using X-Learner.

        Args:
            X: Features matrix.

        Returns:
            np.ndarray: Estimated uplift scores.
        """
        if self.model is None or self.scaler is None or self.propensity_ is None:
            raise RuntimeError("Model has not been fitted yet. Call fit() first.")

        X_scaled = self.scaler.transform(X).astype(np.float32)
        p_test = np.full(len(X), self.propensity_, dtype=np.float32)
        pred = self.model.predict(X=X_scaled, p=p_test)

        # CausalML returns (n_samples, 1); flatten to 1D float32 array
        return np.asarray(pred, dtype=np.float32).ravel()


class ClassTransformationLearner:
    """Class-Transformation Model (Jaskowski & Jaroszewicz 2012).

    Transforms binary outcome y and treatment t into adjusted target:
        z = y*t + (1-y)*(1-t)
    with inverse propensity sample weights:
        w = 1/(2*p) for t=1, w = 1/(2*(1-p)) for t=0
    where p = P(T=1) is the treatment share (e.g. 0.85 in Criteo).
    Trains a single LightGBM classifier on (X, z, sample_weight=w).
    Uplift is predicted as:
        tau_hat(X) = 2 * P(Z=1 | X) - 1.
    """

    def __init__(self, **lgb_params: Any):
        """Initialize with LightGBM hyperparameters."""
        self.params: Dict[str, Any] = {**DEFAULT_LGBM_PARAMS, **lgb_params}
        self.model: Optional[lgb.LGBMClassifier] = None
        self.scaler: Optional[StandardScaler] = None
        self.feature_names_: Optional[list] = None
        self.p_: Optional[float] = None

    def fit(self, X: pd.DataFrame, y: pd.Series, t: pd.Series) -> "ClassTransformationLearner":
        """Fit class-transformation model on training data.

        Args:
            X: Training features.
            y: Training binary outcome.
            t: Training binary treatment.

        Returns:
            self: Fitted instance.
        """
        self.feature_names_ = list(X.columns)
        self.scaler = StandardScaler(copy=True)
        X_scaled = self.scaler.fit_transform(X).astype(np.float32)

        y_arr = np.asarray(y, dtype=np.int8)
        t_arr = np.asarray(t, dtype=np.int8)

        # Empirical treatment proportion (e.g., 0.85 on Criteo)
        self.p_ = float(t_arr.mean())

        # Modified target: 1 if (treated and visited) or (control and no visit)
        z = (y_arr * t_arr + (1 - y_arr) * (1 - t_arr)).astype(np.int8)

        # Inverse propensity weights so weighted P(T=1) = 0.5
        w = np.where(
            t_arr == 1,
            1.0 / (2.0 * self.p_),
            1.0 / (2.0 * (1.0 - self.p_)),
        ).astype(np.float32)

        self.model = lgb.LGBMClassifier(**self.params)
        self.model.fit(X_scaled, z, sample_weight=w)
        return self

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray:
        """Estimate uplift: 2 * P(Z=1 | X) - 1.

        Args:
            X: Feature matrix.

        Returns:
            np.ndarray: Predicted uplift scores.
        """
        if self.model is None or self.scaler is None:
            raise RuntimeError("Model has not been fitted yet. Call fit() first.")
        X_scaled = self.scaler.transform(X).astype(np.float32)
        p_z1 = self.model.predict_proba(X_scaled)[:, 1]
        return (2.0 * p_z1 - 1.0).astype(np.float32)


class UpliftRandomForestModel:
    """Uplift Random Forest using CausalML's UpliftRandomForestClassifier.

    Splits decision trees using maximal uplift divergence criteria (KL divergence).
    Supports stratified subsampling to ensure fast, scalable training on large datasets.
    """

    def __init__(
        self,
        n_estimators: int = 10,
        max_depth: int = 4,
        min_samples_leaf: int = 100,
        max_samples: int = 50000,
        random_state: Optional[int] = 42,
        n_jobs: int = -1,
        **kwargs: Any,
    ):
        """Initialize Uplift Random Forest with tree hyperparameters."""
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_samples = max_samples
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.kwargs = kwargs
        self.model: Optional[Any] = None

    def fit(self, X: pd.DataFrame, y: pd.Series, t: pd.Series) -> "UpliftRandomForestModel":
        """Fit Uplift Random Forest on training data with stratified subsampling.

        Args:
            X: Training features.
            y: Training binary outcome.
            t: Training binary treatment.

        Returns:
            self: Fitted instance.
        """
        from causalml.inference.tree import UpliftRandomForestClassifier

        X_mat = np.array(X, dtype=np.float32, copy=True)
        y_arr = np.asarray(y, dtype=np.int8)
        t_str = np.where(np.asarray(t) == 1, "1", "0")

        n = len(X_mat)
        if self.max_samples is not None and n > self.max_samples:
            rng = np.random.default_rng(self.random_state)
            strat = t_str + "_" + y_arr.astype(str)
            unique_strats = np.unique(strat)
            indices = []
            frac = self.max_samples / n
            for s in unique_strats:
                s_idx = np.where(strat == s)[0]
                n_pick = max(1, int(len(s_idx) * frac))
                indices.append(rng.choice(s_idx, size=n_pick, replace=False))
            sub_idx = np.concatenate(indices)
            X_mat = X_mat[sub_idx]
            y_arr = y_arr[sub_idx]
            t_str = t_str[sub_idx]

        self.model = UpliftRandomForestClassifier(
            control_name="0",
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
            **self.kwargs,
        )
        self.model.fit(X_mat, t_str, y_arr)
        return self

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray:
        """Estimate treatment effects using Uplift Random Forest.

        Args:
            X: Feature matrix.

        Returns:
            np.ndarray: Predicted uplift scores.
        """
        if self.model is None:
            raise RuntimeError("Model has not been fitted yet. Call fit() first.")
        X_mat = np.array(X, dtype=np.float32, copy=True)
        pred = self.model.predict(X_mat)
        return np.asarray(pred, dtype=np.float32).ravel()


class TreatmentAwareSLearner:
    """Treatment-Aware S-Learner using CausalML BaseSClassifier.

    Prepends treatment t as an explicit feature into a single LightGBM classifier:
        E[Y | X, T]
    Predicts uplift as:
        tau_hat(X) = P(Y=1 | X, T=1) - P(Y=1 | X, T=0).
    """

    def __init__(self, **lgb_params: Any):
        """Initialize with LightGBM hyperparameters."""
        self.params: Dict[str, Any] = {**DEFAULT_LGBM_PARAMS, **lgb_params}
        self.model: Optional[Any] = None
        self.scaler: Optional[StandardScaler] = None
        self.feature_names_: Optional[list] = None

    def fit(self, X: pd.DataFrame, y: pd.Series, t: pd.Series) -> "TreatmentAwareSLearner":
        """Fit treatment-aware S-Learner on training data.

        Args:
            X: Training features.
            y: Training binary outcome.
            t: Training binary treatment.

        Returns:
            self: Fitted instance.
        """
        from causalml.inference.meta import BaseSClassifier

        self.feature_names_ = list(X.columns)
        self.scaler = StandardScaler(copy=True)
        X_scaled = self.scaler.fit_transform(X).astype(np.float32)

        lgb_clf = lgb.LGBMClassifier(**self.params)
        self.model = BaseSClassifier(learner=lgb_clf, control_name=0)

        t_arr = np.asarray(t, dtype=np.int8)
        y_arr = np.asarray(y, dtype=np.int8)

        self.model.fit(X=X_scaled, treatment=t_arr, y=y_arr)
        return self

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray:
        """Estimate uplift: P(Y=1 | X, T=1) - P(Y=1 | X, T=0).

        Args:
            X: Feature matrix.

        Returns:
            np.ndarray: Estimated uplift scores.
        """
        if self.model is None or self.scaler is None:
            raise RuntimeError("Model has not been fitted yet. Call fit() first.")
        X_scaled = self.scaler.transform(X).astype(np.float32)
        pred = self.model.predict(X_scaled)
        return np.asarray(pred, dtype=np.float32).ravel()


class DRLearner:
    """Doubly Robust Learner using CausalML BaseDRClassifier.

    Uses cross-fitting with outcome models and propensity weighting to estimate
    doubly robust treatment effect pseudo-outcomes.
    """

    def __init__(self, **lgb_params: Any):
        """Initialize with LightGBM hyperparameters."""
        self.params: Dict[str, Any] = {**DEFAULT_LGBM_PARAMS, **lgb_params}
        self.model: Optional[Any] = None
        self.scaler: Optional[StandardScaler] = None
        self.propensity_: Optional[float] = None

    def fit(self, X: pd.DataFrame, y: pd.Series, t: pd.Series) -> "DRLearner":
        """Fit DR-Learner on training data.

        Args:
            X: Training features.
            y: Training binary outcome.
            t: Training binary treatment.

        Returns:
            self: Fitted instance.
        """
        from causalml.inference.meta import BaseDRClassifier

        self.feature_names_ = list(X.columns)
        self.scaler = StandardScaler(copy=True)
        X_scaled = self.scaler.fit_transform(X).astype(np.float32)

        t_arr = np.asarray(t, dtype=np.int8)
        y_arr = np.asarray(y, dtype=np.int8)
        self.propensity_ = float(t_arr.mean())

        mu_c = lgb.LGBMClassifier(**self.params)
        mu_t = lgb.LGBMClassifier(**self.params)
        tau = lgb.LGBMRegressor(**self.params)

        self.model = BaseDRClassifier(
            control_outcome_learner=mu_c,
            treatment_outcome_learner=mu_t,
            treatment_effect_learner=tau,
            control_name=0,
        )

        p_vec = np.full(len(t_arr), self.propensity_, dtype=np.float32)
        dr_seed = self.params.get("random_state", 42)
        self.model.fit(X_scaled, t_arr, y_arr, p=p_vec, seed=dr_seed)
        return self

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray:
        """Estimate uplift using DR-Learner.

        Args:
            X: Feature matrix.

        Returns:
            np.ndarray: Estimated uplift scores.
        """
        if self.model is None or self.scaler is None:
            raise RuntimeError("Model has not been fitted yet. Call fit() first.")
        X_scaled = self.scaler.transform(X).astype(np.float32)
        pred = self.model.predict(X_scaled)
        return np.asarray(pred, dtype=np.float32).ravel()


if __name__ == "__main__":
    from src.load_data import load_hillstrom
    from src.split import stratified_train_val_test_split

    X, y, t = load_hillstrom()
    X_train, _, X_test, y_train, _, y_test, t_train, _, t_test = (
        stratified_train_val_test_split(X, y, t, random_state=42)
    )

    print("Fitting T-Learner...")
    tlearner = TLearner(n_estimators=50, random_state=42)
    tlearner.fit(X_train, y_train, t_train)
    t_uplift = tlearner.predict_uplift(X_test)
    print(f"T-Learner Sample Uplift: {t_uplift[:5]}")
    print(f"T-Learner Uplift Mean: {t_uplift.mean():.4f}")

    print("\nFitting X-Learner...")
    xlearner = XLearner(n_estimators=50, random_state=42)
    xlearner.fit(X_train, y_train, t_train)
    x_uplift = xlearner.predict_uplift(X_test)
    print(f"X-Learner Sample Uplift: {x_uplift[:5]}")
    print(f"X-Learner Uplift Mean: {x_uplift.mean():.4f}")

