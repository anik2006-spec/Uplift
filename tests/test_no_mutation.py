"""Tests verifying no input mutation and deterministic reproducibility across all models."""

import warnings
import numpy as np
import pandas as pd
import pytest

from src.baselines import RandomBaseline, ResponseModelBaseline
from src.models import (
    ClassTransformationLearner,
    DRLearner,
    TLearner,
    TreatmentAwareSLearner,
    UpliftRandomForestModel,
    XLearner,
)

warnings.filterwarnings("ignore", category=FutureWarning)
if hasattr(pd, "errors") and hasattr(pd.errors, "ChainedAssignmentError"):
    warnings.filterwarnings("ignore", category=pd.errors.ChainedAssignmentError)


def _make_synthetic_data(n_train: int = 400, n_test: int = 200, seed: int = 42):
    rng = np.random.default_rng(seed)
    cols = [f"f{i}" for i in range(12)]
    # Non-zero means and varied scales to catch in-place standardization
    loc = np.linspace(-5.0, 20.0, 12, dtype=np.float32)
    scale = np.linspace(0.5, 4.0, 12, dtype=np.float32)

    X_train = pd.DataFrame(
        (rng.normal(0.0, 1.0, size=(n_train, 12)) * scale + loc).astype(np.float32),
        columns=cols,
    )
    X_test = pd.DataFrame(
        (rng.normal(0.0, 1.0, size=(n_test, 12)) * scale + loc).astype(np.float32),
        columns=cols,
    )

    t_train = pd.Series(rng.binomial(1, 0.7, size=n_train).astype(np.int8))
    logits_tr = 0.2 * X_train["f0"].values - 0.15 * X_train["f1"].values + 0.5 * t_train.values - 2.0
    p_tr = 1.0 / (1.0 + np.exp(-logits_tr))
    y_train = pd.Series(rng.binomial(1, p_tr).astype(np.int8))

    return X_train, y_train, t_train, X_test


def _build_all_estimators(seed: int = 42):
    lgb_kw = dict(n_estimators=10, num_leaves=8, min_child_samples=10, random_state=seed, n_jobs=1, verbose=-1)
    return [
        ("RandomBaseline", lambda: RandomBaseline(random_state=seed), False),
        ("ResponseModelBaseline", lambda: ResponseModelBaseline(**lgb_kw), False),
        ("TLearner", lambda: TLearner(**lgb_kw), True),
        ("XLearner", lambda: XLearner(**lgb_kw), True),
        ("ClassTransformationLearner", lambda: ClassTransformationLearner(**lgb_kw), True),
        (
            "UpliftRandomForestModel",
            lambda: UpliftRandomForestModel(
                n_estimators=4, max_depth=3, min_samples_leaf=10, max_samples=300, random_state=seed, n_jobs=1
            ),
            True,
        ),
        ("TreatmentAwareSLearner", lambda: TreatmentAwareSLearner(**lgb_kw), True),
        ("DRLearner", lambda: DRLearner(**lgb_kw), True),
    ]


@pytest.mark.parametrize("name,factory,uses_treatment", _build_all_estimators())
def test_no_input_mutation_and_repeat_predict_identical(name, factory, uses_treatment):
    """Ensure fit and double predict_uplift never modify X_train or X_test and give identical outputs."""
    X_train, y_train, t_train, X_test = _make_synthetic_data()
    X_train_orig = X_train.to_numpy(copy=True)
    X_test_orig = X_test.to_numpy(copy=True)

    est = factory()
    if uses_treatment:
        est.fit(X_train, y_train, t_train)
    else:
        est.fit(X_train, y_train)

    assert np.array_equal(X_train.to_numpy(), X_train_orig), f"{name}.fit mutated X_train"

    pred1 = est.predict_uplift(X_test)
    assert np.array_equal(X_test.to_numpy(), X_test_orig), f"{name}.predict_uplift (1st) mutated X_test"

    pred2 = est.predict_uplift(X_test)
    assert np.array_equal(X_test.to_numpy(), X_test_orig), f"{name}.predict_uplift (2nd) mutated X_test"
    assert np.array_equal(pred1, pred2), f"{name} returned different predictions on repeated predict_uplift calls"


def test_response_model_unaffected_by_slearner_order():
    """Response Model scores must be identical whether or not S-Learner fitted and scored first."""
    X_train, y_train, t_train, X_test = _make_synthetic_data()
    lgb_kw = dict(n_estimators=15, num_leaves=8, min_child_samples=10, random_state=42, n_jobs=1, verbose=-1)

    # Order A: Response Model alone on untouched inputs
    resp_alone = ResponseModelBaseline(**lgb_kw).fit(X_train, y_train)
    scores_alone = resp_alone.predict_uplift(X_test)

    # Order B: S-Learner fits and predicts first on the exact same X_train and X_test objects
    s_learner = TreatmentAwareSLearner(**lgb_kw).fit(X_train, y_train, t_train)
    _ = s_learner.predict_uplift(X_test)

    resp_after = ResponseModelBaseline(**lgb_kw).fit(X_train, y_train)
    scores_after = resp_after.predict_uplift(X_test)

    assert np.array_equal(scores_alone, scores_after), (
        "ResponseModelBaseline predictions changed after TreatmentAwareSLearner ran first"
    )


@pytest.mark.parametrize("name,factory,uses_treatment", _build_all_estimators())
def test_reproducibility_across_reruns(name, factory, uses_treatment):
    """Every model (especially DR-Learner with internal KFold cross-fitting) must be bit-reproducible."""
    X_train, y_train, t_train, X_test = _make_synthetic_data()

    est1 = factory()
    est2 = factory()
    if uses_treatment:
        est1.fit(X_train, y_train, t_train)
        est2.fit(X_train, y_train, t_train)
    else:
        est1.fit(X_train, y_train)
        est2.fit(X_train, y_train)

    p1 = est1.predict_uplift(X_test)
    p2 = est2.predict_uplift(X_test)
    assert np.array_equal(p1, p2), f"{name} is non-deterministic across seeded reruns"
