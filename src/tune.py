"""Optuna hyperparameter tuning module for Response Model and Uplift Models.

Tunes LightGBM hyperparameters (n_estimators, learning_rate, num_leaves,
min_child_samples, reg_lambda) strictly on an isolated validation set using validation Qini AUC
as the objective. Never touches or evaluates on holdout test data.
Provides symmetric and identical 50-trial tuning budgets for both Response Model and Uplift Models.
"""

from typing import Any, Dict, Tuple
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklift.metrics import qini_auc_score

# Silence Optuna info logs during optimization
optuna.logging.set_verbosity(optuna.logging.WARNING)


def tune_response_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    t_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    t_val: pd.Series,
    n_trials: int = 50,
    random_state: int = 42,
) -> Tuple[Dict[str, Any], float, Dict[str, Any]]:
    """Tune Response Model (standard LightGBM predicting P(Y=1|X)) using Optuna.

    The objective is the validation Qini AUC of its predicted response probabilities,
    ensuring a completely symmetric and fair comparison with uplift models.

    Args:
        X_train: Training features.
        y_train: Training binary outcomes.
        t_train: Training binary treatment indicators.
        X_val: Validation features.
        y_val: Validation outcomes.
        t_val: Validation treatment indicators.
        n_trials: Number of Optuna optimization trials (default: 50).
        random_state: Random seed for reproducibility.

    Returns:
        Tuple[Dict[str, Any], float, Dict[str, Any]]:
            - best_params: Dictionary of tuned hyperparameters.
            - best_value: Maximum validation Qini AUC achieved.
            - study_info: Summary details of the optimization run.
    """
    X_tr_vals = X_train.values if isinstance(X_train, pd.DataFrame) else X_train
    y_tr_vals = y_train.values if isinstance(y_train, pd.Series) else y_train
    X_v_vals = X_val.values if isinstance(X_val, pd.DataFrame) else X_val

    def objective(trial: optuna.Trial) -> float:
        trial_params = {
            "n_estimators": trial.suggest_int("n_estimators", 40, 160, step=20),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "min_child_samples": trial.suggest_int("min_child_samples", 30, 250),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
            "n_jobs": -1,
            "verbose": -1,
            "random_state": random_state,
        }

        clf = lgb.LGBMClassifier(**trial_params)
        clf.fit(X_tr_vals, y_tr_vals)

        preds_val = clf.predict_proba(X_v_vals)[:, 1]
        qini = float(qini_auc_score(y_val, preds_val, t_val))
        return qini

    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)

    best_params = {
        **study.best_params,
        "n_jobs": -1,
        "verbose": -1,
        "random_state": random_state,
    }

    study_info = {
        "model_type": "Response Model",
        "n_trials": n_trials,
        "best_trial_number": study.best_trial.number,
        "best_validation_qini": float(study.best_value),
        "best_params": study.best_params,
    }

    return best_params, float(study.best_value), study_info


def tune_uplift_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    t_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    t_val: pd.Series,
    n_trials: int = 50,
    random_state: int = 42,
) -> Tuple[Dict[str, Any], float, Dict[str, Any]]:
    """Tune LightGBM hyperparameters for uplift models on the validation set using Optuna.

    Uses BaseSClassifier to evaluate uplift predictions against validation Qini AUC.

    Args:
        X_train: Training features.
        y_train: Training binary outcomes.
        t_train: Training binary treatment indicators.
        X_val: Validation features.
        y_val: Validation outcomes.
        t_val: Validation treatment indicators.
        n_trials: Number of Optuna optimization trials (default: 50).
        random_state: Random seed for reproducibility.

    Returns:
        Tuple[Dict[str, Any], float, Dict[str, Any]]:
            - best_params: Dictionary of tuned hyperparameters.
            - best_value: Maximum validation Qini AUC achieved.
            - study_info: Summary details of the optimization run.
    """
    from causalml.inference.meta import BaseSClassifier

    X_tr_vals = X_train.values if isinstance(X_train, pd.DataFrame) else X_train
    y_tr_vals = y_train.values if isinstance(y_train, pd.Series) else y_train
    t_tr_vals = t_train.values if isinstance(t_train, pd.Series) else t_train
    X_v_vals = X_val.values if isinstance(X_val, pd.DataFrame) else X_val

    def objective(trial: optuna.Trial) -> float:
        trial_params = {
            "n_estimators": trial.suggest_int("n_estimators", 40, 160, step=20),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "min_child_samples": trial.suggest_int("min_child_samples", 30, 250),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
            "n_jobs": -1,
            "verbose": -1,
            "random_state": random_state,
        }

        learner = BaseSClassifier(
            learner=lgb.LGBMClassifier(**trial_params),
            control_name=0,
        )
        learner.fit(X=X_tr_vals, treatment=t_tr_vals, y=y_tr_vals)

        preds_val = np.asarray(learner.predict(X_v_vals)).ravel()
        qini = float(qini_auc_score(y_val, preds_val, t_val))
        return qini

    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)

    best_params = {
        **study.best_params,
        "n_jobs": -1,
        "verbose": -1,
        "random_state": random_state,
    }

    study_info = {
        "model_type": "Uplift Model",
        "n_trials": n_trials,
        "best_trial_number": study.best_trial.number,
        "best_validation_qini": float(study.best_value),
        "best_params": study.best_params,
    }

    return best_params, float(study.best_value), study_info


# Backwards compatibility alias
tune_uplift_lightgbm = tune_uplift_model
