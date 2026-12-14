"""Main pipeline runner for Uplift Modeling project.

Supports both Kevin Hillstrom and Criteo uplift benchmark datasets.
Executes the full workflow:
1. Load dataset (Hillstrom or Criteo).
2. Randomization & Covariate Balance check (SMD + Naive ATE 95% CI).
3. Stratified Train / Validation / Test split:
   - In v3 mode: Carves out ONE fixed 15% tuning set before any seed splits,
     strictly excluding it from all 5 evaluation seeds.
4. Hyperparameter tuning:
   - In v3 mode: Symmetric Optuna tuning (50 trials each) for BOTH Response Model
     and Uplift Models on the isolated tuning set, optimizing validation Qini AUC.
5. Model training across 5 random seeds:
   - Baselines: Random, Response Model (Tuned in v3).
   - Core Uplift: T-Learner, X-Learner.
   - Advanced Uplift: Class-Transformation, Uplift RF, S-Learner, DR-Learner.
6. Rigorous paired statistical comparison vs Response Model:
   - Per-seed Qini difference (mean, std, seeds won).
   - Paired bootstrap 95% CI (1000 resamples) on seed-42 holdout test set.
   - Classification: "beats" (CI > 0), "statistically tied" (0 in CI), or "worse" (CI < 0).
7. Evaluation artifacts: Qini curves plot, Decile table, Decile bar plot.
8. Model persistence with joblib.
"""

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import argparse
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Suppress pandas Copy-on-Write ChainedAssignmentError triggered inside CausalML internals
if hasattr(pd, "errors") and hasattr(pd.errors, "ChainedAssignmentError"):
    warnings.filterwarnings("ignore", category=pd.errors.ChainedAssignmentError)

# Internal module imports
from src.baselines import RandomBaseline, ResponseModelBaseline
from src.business import run_business_layer
from src.check_random import check_randomization
from src.evaluate import (
    compute_decile_table,
    compute_ipw_decile_table,
    compute_ipw_pooled_ate,
    compute_multiseed_paired_bootstrap_comparison,
    compute_paired_bootstrap_comparison,
    evaluate_predictions,
    evaluate_predictions_ipw,
    plot_decile_uplift,
    plot_qini_curves,
)
from src.load_data import load_criteo, load_hillstrom
from src.models import (
    DEFAULT_LGBM_PARAMS,
    ClassTransformationLearner,
    DRLearner,
    TLearner,
    TreatmentAwareSLearner,
    UpliftRandomForestModel,
    XLearner,
)
from src.split import carve_tuning_set, stratified_train_val_test_split
from src.tune import tune_response_model, tune_uplift_lightgbm, tune_uplift_model

# Random seeds for multi-seed stability and fair cross-validation
RANDOM_SEEDS: List[int] = [42, 101, 202, 303, 404]


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run end-to-end Uplift Modeling pipeline across benchmark datasets."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["hillstrom", "criteo"],
        default="hillstrom",
        help="Dataset to train and evaluate on: 'hillstrom' (default) or 'criteo'.",
    )
    parser.add_argument(
        "--improve",
        action="store_true",
        help="Tune LightGBM with Optuna on validation Qini and evaluate improved uplift models (v2 mode).",
    )
    parser.add_argument(
        "--v3",
        action="store_true",
        help="Run v3 fair & statistically rigorous pipeline: 15%% tuning carve-out, 50 trials for Response and Uplift models, paired bootstrap 95%% CI.",
    )
    parser.add_argument(
        "--v4",
        action="store_true",
        help="Run v4 IPW re-evaluation using v3 Optuna params (no Optuna rerun), per-seed propensity clipping [0.05, 0.95], and multi-seed paired bootstrap.",
    )
    parser.add_argument(
        "--v5",
        action="store_true",
        help="Run v5 IPW re-evaluation after fixing StandardScaler input mutation & DR-Learner seed, saving v5_* outputs and comparing against v4.",
    )
    parser.add_argument(
        "--business",
        action="store_true",
        help="Run business & ROI layer (illustrative profit/budget/break-even evaluation on seed-42 test set).",
    )
    parser.add_argument(
        "--value_per_visit",
        type=float,
        default=100.0,
        help="Illustrative value per incremental visit in rupees (default: 100.0).",
    )
    parser.add_argument(
        "--cost_per_contact",
        type=float,
        default=1.0,
        help="Illustrative cost per customer contacted in rupees (default: 1.0).",
    )
    parser.add_argument(
        "--biz_prefix",
        type=str,
        default="biz2_",
        help="Filename prefix for business layer outputs (default: 'biz2_').",
    )
    parser.add_argument(
        "--n_trials",
        type=int,
        default=None,
        help="Number of Optuna tuning trials (default: 50 for --v3, 20 for --improve).",
    )
    parser.add_argument(
        "--subsample",
        type=float,
        default=None,
        help="Optional stratified subsample fraction (e.g. 0.05) for fast smoke testing.",
    )
    parser.add_argument(
        "--n_seeds",
        type=int,
        default=None,
        help="Optional number of seeds to run from RANDOM_SEEDS (e.g. 2 for smoke testing).",
    )
    parser.add_argument(
        "--n_bootstraps",
        type=int,
        default=1000,
        help="Number of paired bootstrap resamples (default: 1000).",
    )
    return parser.parse_args()


def run_pipeline(
    dataset: str = "hillstrom",
    improve: bool = False,
    v3: bool = False,
    v4: bool = False,
    v5: bool = False,
    business: bool = False,
    value_per_visit: float = 100.0,
    cost_per_contact: float = 1.0,
    biz_prefix: str = "biz2_",
    n_trials: int | None = None,
    subsample: float | None = None,
    n_seeds: int | None = None,
    n_bootstraps: int = 1000,
) -> None:
    """Run the complete uplift modeling pipeline for the selected dataset."""
    ipw_eval = v4 or v5
    if business:
        mode_label = "BUSINESS & ROI EVALUATION"
    elif v5:
        mode_label = "V5 POST-FIX IPW RE-EVALUATION & V4 COMPARISON"
    elif v4:
        mode_label = "V4 IPW RE-EVALUATION & MULTI-SEED BOOTSTRAP"
    elif v3:
        n_trials = 50 if n_trials is None else n_trials
        mode_label = "V3 FAIR & RIGOROUS STATISTICAL EVALUATION"
    elif improve:
        n_trials = 20 if n_trials is None else n_trials
        mode_label = "V2 IMPROVED & TUNED"
    else:
        n_trials = 20
        mode_label = "V1 BASELINE"

    active_seeds = RANDOM_SEEDS[:n_seeds] if n_seeds is not None else RANDOM_SEEDS

    base_dir = Path(__file__).resolve().parent
    models_dir = base_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    if dataset == "criteo":
        outputs_dir = base_dir / "outputs" / "criteo"
        if v5:
            prefix = "v5_"
            model_save_path = models_dir / "v5_criteo_best_uplift_model.joblib"
        elif v4:
            prefix = "v4_"
            model_save_path = models_dir / "v4_criteo_best_uplift_model.joblib"
        elif v3:
            prefix = "v3_"
            model_save_path = models_dir / "v3_criteo_best_uplift_model.joblib"
        elif improve:
            prefix = "improved_"
            model_save_path = models_dir / "criteo_best_improved_uplift_model.joblib"
        else:
            prefix = ""
            model_save_path = models_dir / "criteo_best_uplift_model.joblib"
    else:
        outputs_dir = base_dir / "outputs"
        if v5:
            prefix = "v5_"
            model_save_path = models_dir / "v5_best_uplift_model.joblib"
        elif v4:
            prefix = "v4_"
            model_save_path = models_dir / "v4_best_uplift_model.joblib"
        elif v3:
            prefix = "v3_"
            model_save_path = models_dir / "v3_best_uplift_model.joblib"
        elif improve:
            prefix = "improved_"
            model_save_path = models_dir / "best_improved_uplift_model.joblib"
        else:
            prefix = ""
            model_save_path = models_dir / "best_uplift_model.joblib"

    outputs_dir.mkdir(parents=True, exist_ok=True)
    summary_csv_path = outputs_dir / f"{prefix}model_comparison.csv"
    stats_csv_path = outputs_dir / f"{prefix}statistical_comparison.csv"
    qini_plot_file = outputs_dir / f"{prefix}qini.png"
    deciles_csv_file = outputs_dir / f"{prefix}deciles.csv"
    deciles_plot_file = outputs_dir / f"{prefix}deciles.png"
    tuning_summary_file = outputs_dir / f"{prefix}optuna_tuning_summary.json"
    prop_fi_csv_path = outputs_dir / f"{prefix}propensity_feature_importance.csv"
    pooled_ate_csv_path = outputs_dir / f"{prefix}pooled_ate_comparison.csv"

    print("\n" + "=" * 80)
    print(f"STEP 1: LOADING DATASET ({dataset.upper()}) [Mode: {mode_label}]")
    print("=" * 80)

    if dataset == "criteo":
        X, y, t = load_criteo(percent10=True)
        dataset_label = "Criteo (10% sample)"
    else:
        X, y, t = load_hillstrom()
        dataset_label = "Hillstrom (Email Marketing)"

    if subsample is not None and 0.0 < subsample < 1.0:
        strat_sub = t.astype(str) + "_" + y.astype(str)
        X, _, y, _, t, _ = train_test_split(
            X, y, t, train_size=subsample, stratify=strat_sub, random_state=42
        )
        X = X.reset_index(drop=True)
        y = y.reset_index(drop=True)
        t = t.reset_index(drop=True)
        dataset_label = f"{dataset_label} [Subsample: {subsample:.1%}]"

    print(f"Loaded {dataset_label} successfully:")
    print(f"  Total records:           {len(X):,}")
    print(f"  Feature count:           {X.shape[1]}")
    print(f"  Feature data type:       {X.dtypes.iloc[0]}")
    print(f"  Overall conversion rate: {y.mean():.4%}")
    print(f"  Treated fraction:        {t.mean():.4%}")
    print(f"  Memory footprint (X):    {X.memory_usage(index=True).sum() / (1024**2):.2f} MB")

    print("\n" + "=" * 80)
    print("STEP 2: RANDOMIZATION & COVARIATE BALANCE CHECK")
    print("=" * 80)
    _, _, prop_cv_results = check_randomization(X, y, t, threshold=0.1, verbose=True, return_propensity=True)

    if business:
        run_business_layer(
            X=X,
            y=y,
            t=t,
            outputs_dir=outputs_dir,
            value_per_visit=value_per_visit,
            cost_per_contact=cost_per_contact,
            n_bootstraps=n_bootstraps,
            output_prefix=biz_prefix,
        )
        return

    if ipw_eval:
        fi_df = prop_cv_results["feature_importance_df"]
        fi_df.to_csv(prop_fi_csv_path, index=False)
        print("PROPENSITY CLASSIFIER FEATURE IMPORTANCES (5-FOLD CV, RANKED BY GAIN):")
        print("-" * 60)
        print(f"{'Feature':<12} {'Split Count':<14} {'Total Gain':<16} {'Gain Share (%)':<16}")
        print("-" * 60)
        for _, r in fi_df.iterrows():
            print(f"{r['feature']:<12} {r['importance_split']:<14.1f} {r['importance_gain']:<16.2f} {r['importance_gain_pct']:<15.2f}%")
        print("-" * 60)
        print(f"  [+] Saved propensity feature importances to: {prop_fi_csv_path}")

    tuned_resp_params = {**DEFAULT_LGBM_PARAMS}
    tuned_uplift_params = {**DEFAULT_LGBM_PARAMS}

    if ipw_eval:
        print("\n" + "=" * 80)
        print("STEP 3: CARVING OUT FIXED 15% TUNING SET & LOADING V3 OPTUNA PARAMS")
        print("=" * 80)
        X_eval, y_eval, t_eval, X_tune, y_tune, t_tune = carve_tuning_set(
            X, y, t, tune_size=0.15, random_state=42
        )
        print(f"  [+] Full Dataset:        {len(X):,} records")
        print(f"  [+] Fixed Tuning Set:    {len(X_tune):,} records (15.0% - excluded identically to v3)")
        print(f"  [+] Evaluation Data:     {len(X_eval):,} records (85.0% - used for {len(active_seeds)}-seed evaluation)")

        v3_tuning_path = outputs_dir / "v3_optuna_tuning_summary.json"
        if not v3_tuning_path.exists():
            raise FileNotFoundError(f"Required v3 Optuna summary not found: {v3_tuning_path}")
        with open(v3_tuning_path, "r") as f:
            v3_tuning_data = json.load(f)

        tuned_resp_params = {
            **v3_tuning_data["response_model_tuning"]["best_params"],
            "n_jobs": -1,
            "verbose": -1,
        }
        tuned_uplift_params = {
            **v3_tuning_data["uplift_model_tuning"]["best_params"],
            "n_jobs": -1,
            "verbose": -1,
        }
        print(f"  [+] Loaded Optuna params from: {v3_tuning_path} (Optuna NOT rerun)")
        print(f"      Response Best Params: {v3_tuning_data['response_model_tuning']['best_params']}")
        print(f"      Uplift Best Params:   {v3_tuning_data['uplift_model_tuning']['best_params']}")

    elif v3:
        print("\n" + "=" * 80)
        print("STEP 3: CARVING OUT FIXED 15% TUNING SET (BEFORE SEED SPLITS)")
        print("=" * 80)
        X_eval, y_eval, t_eval, X_tune, y_tune, t_tune = carve_tuning_set(
            X, y, t, tune_size=0.15, random_state=42
        )
        print(f"  [+] Full Dataset:        {len(X):,} records")
        print(f"  [+] Fixed Tuning Set:    {len(X_tune):,} records (15.0% - quarantined for Optuna)")
        print(f"  [+] Evaluation Data:     {len(X_eval):,} records (85.0% - used for 5-seed evaluation)")
        print(f"      (Tuning set is strictly excluded from every train/test split in all 5 seeds)")

        print("\n" + "=" * 80)
        print(f"STEP 4: FAIR OPTUNA HYPERPARAMETER TUNING ({n_trials} TRIALS PER MODEL TYPE)")
        print("=" * 80)
        # Split tuning set into 70% train / 30% val
        strat_tune = t_tune.astype(str) + "_" + y_tune.astype(str)
        X_tune_tr, X_tune_val, y_tune_tr, y_tune_val, t_tune_tr, t_tune_val = train_test_split(
            X_tune, y_tune, t_tune, test_size=0.30, stratify=strat_tune, random_state=42
        )
        print(f"  Tuning Set Split: Train = {len(X_tune_tr):,}, Val = {len(X_tune_val):,}")

        # 1. Tune Response Model (50 trials)
        print(f"\n  [1/2] Tuning Response Model with Optuna ({n_trials} trials, Objective: Val Qini)...")
        t0 = time.perf_counter()
        tuned_resp_params, resp_val_qini, resp_study_info = tune_response_model(
            X_tune_tr, y_tune_tr, t_tune_tr,
            X_tune_val, y_tune_val, t_tune_val,
            n_trials=n_trials,
            random_state=42,
        )
        t_resp_tune = time.perf_counter() - t0
        print(f"        Response Model Tuning finished in {t_resp_tune:.2f}s | Best Val Qini: {resp_val_qini:+.4f}")
        print(f"        Best Params: {resp_study_info['best_params']}")

        # 2. Tune Uplift Model (50 trials)
        print(f"\n  [2/2] Tuning Uplift Models with Optuna ({n_trials} trials, Objective: Val Qini)...")
        t0 = time.perf_counter()
        tuned_uplift_params, uplift_val_qini, uplift_study_info = tune_uplift_model(
            X_tune_tr, y_tune_tr, t_tune_tr,
            X_tune_val, y_tune_val, t_tune_val,
            n_trials=n_trials,
            random_state=42,
        )
        t_up_tune = time.perf_counter() - t0
        print(f"        Uplift Model Tuning finished in {t_up_tune:.2f}s | Best Val Qini: {uplift_val_qini:+.4f}")
        print(f"        Best Params: {uplift_study_info['best_params']}")

        # Save tuning summary
        tuning_combined = {
            "tuning_set_size": len(X_tune),
            "eval_set_size": len(X_eval),
            "n_trials": n_trials,
            "response_model_tuning": resp_study_info,
            "uplift_model_tuning": uplift_study_info,
        }
        with open(tuning_summary_file, "w") as f:
            json.dump(tuning_combined, f, indent=2)
        print(f"\n  [+] Saved Optuna tuning summary to: {tuning_summary_file}")

    elif improve:
        print("\n" + "=" * 80)
        print("OPTUNA HYPERPARAMETER TUNING (VALIDATION SET ONLY - V2)")
        print("=" * 80)
        X_tr_opt, X_val_opt, _, y_tr_opt, y_val_opt, _, t_tr_opt, t_val_opt, _ = (
            stratified_train_val_test_split(X, y, t, test_size=0.3, val_size=0.2, random_state=42)
        )
        tune_start = time.perf_counter()
        tuned_uplift_params, best_val_qini, study_info = tune_uplift_lightgbm(
            X_tr_opt, y_tr_opt, t_tr_opt,
            X_val_opt, y_val_opt, t_val_opt,
            n_trials=n_trials,
            random_state=42,
        )
        print(f"  [+] Optuna Tuning Completed in {time.perf_counter() - tune_start:.2f}s | Best Val Qini: {best_val_qini:+.4f}")
        X_eval, y_eval, t_eval = X, y, t
    else:
        X_eval, y_eval, t_eval = X, y, t

    print("\n" + "=" * 80)
    print(f"STEP 5: MULTI-SEED MODEL TRAINING & EVALUATION ({len(active_seeds)} SEEDS)")
    print("=" * 80)

    if v3 or ipw_eval:
        resp_model_name = "Response Model (Tuned)"
        model_names = [
            "Random",
            resp_model_name,
            "T-Learner (Tuned)",
            "X-Learner (Tuned)",
            "Class-Transformation (Tuned)",
            "Uplift RF",
            "S-Learner (Tuned)",
            "DR-Learner (Tuned)",
        ]
    elif improve:
        resp_model_name = "Response Model"
        model_names = [
            "Random",
            "Response Model",
            "T-Learner (Tuned)",
            "X-Learner (Tuned)",
            "Class-Transformation (Tuned)",
            "Uplift RF",
            "S-Learner (Tuned)",
            "DR-Learner (Tuned)",
        ]
    else:
        resp_model_name = "Response Model"
        model_names = ["Random", "Response Model", "T-Learner", "X-Learner"]

    qini_scores: Dict[str, List[float]] = {m: [] for m in model_names}
    uplift30_scores: Dict[str, List[float]] = {m: [] for m in model_names}
    ipw_qini_scores: Dict[str, List[float]] = {m: [] for m in model_names}
    ipw_uplift30_scores: Dict[str, List[float]] = {m: [] for m in model_names}
    training_times: Dict[str, List[float]] = {m: [] for m in model_names}

    seed_eval_records: List[Dict[str, Any]] = []
    ref_models: Dict[str, Any] = {}
    ref_predictions: Dict[str, np.ndarray] = {}
    ref_y_test: np.ndarray = np.array([])
    ref_t_test: np.ndarray = np.array([])
    ref_prop_test: np.ndarray = np.array([])

    for idx, seed in enumerate(active_seeds, 1):
        print(f"\n[Seed {idx}/{len(active_seeds)}: {seed}] Splitting evaluation data and training models...")

        # Splitting from evaluation data (which strictly excludes X_tune in v3/v4 mode)
        strat_eval = t_eval.astype(str) + "_" + y_eval.astype(str)
        X_train, X_test, y_train, y_test, t_train, t_test = train_test_split(
            X_eval, y_eval, t_eval, test_size=0.30, stratify=strat_eval, random_state=seed
        )

        active_resp_params = {**tuned_resp_params, "random_state": seed}
        active_uplift_params = {**tuned_uplift_params, "random_state": seed}
        baseline_params = {**DEFAULT_LGBM_PARAMS, "random_state": seed}

        seed_models: Dict[str, Any] = {}
        seed_preds: Dict[str, np.ndarray] = {}

        # 1. Random Baseline
        t0 = time.perf_counter()
        rand_m = RandomBaseline(random_state=seed)
        p_rand = rand_m.predict_uplift(X_test)
        training_times["Random"].append(time.perf_counter() - t0)
        seed_models["Random"] = rand_m
        seed_preds["Random"] = p_rand

        # 2. Response Model Baseline (Tuned in v3/v4/v5, Untuned in v1/v2)
        t0 = time.perf_counter()
        resp_p = active_resp_params if (v3 or ipw_eval) else baseline_params
        resp_m = ResponseModelBaseline(**resp_p)
        resp_m.fit(X_train, y_train)
        training_times[resp_model_name].append(time.perf_counter() - t0)
        p_resp = resp_m.predict_uplift(X_test)
        seed_models[resp_model_name] = resp_m
        seed_preds[resp_model_name] = p_resp

        if not improve and not v3 and not ipw_eval:
            # Standard baseline T-Learner and X-Learner
            t0 = time.perf_counter()
            t_learner = TLearner(**baseline_params)
            t_learner.fit(X_train, y_train, t_train)
            training_times["T-Learner"].append(time.perf_counter() - t0)
            p_t = t_learner.predict_uplift(X_test)
            seed_models["T-Learner"] = t_learner
            seed_preds["T-Learner"] = p_t

            t0 = time.perf_counter()
            x_learner = XLearner(**baseline_params)
            x_learner.fit(X_train, y_train, t_train)
            training_times["X-Learner"].append(time.perf_counter() - t0)
            p_x = x_learner.predict_uplift(X_test)
            seed_models["X-Learner"] = x_learner
            seed_preds["X-Learner"] = p_x
        else:
            # 3. T-Learner (Tuned)
            t0 = time.perf_counter()
            t_learner = TLearner(**active_uplift_params)
            t_learner.fit(X_train, y_train, t_train)
            training_times["T-Learner (Tuned)"].append(time.perf_counter() - t0)
            seed_models["T-Learner (Tuned)"] = t_learner
            seed_preds["T-Learner (Tuned)"] = t_learner.predict_uplift(X_test)

            # 4. X-Learner (Tuned)
            t0 = time.perf_counter()
            x_learner = XLearner(**active_uplift_params)
            x_learner.fit(X_train, y_train, t_train)
            training_times["X-Learner (Tuned)"].append(time.perf_counter() - t0)
            seed_models["X-Learner (Tuned)"] = x_learner
            seed_preds["X-Learner (Tuned)"] = x_learner.predict_uplift(X_test)

            # 5. Class-Transformation (Tuned)
            t0 = time.perf_counter()
            ct_learner = ClassTransformationLearner(**active_uplift_params)
            ct_learner.fit(X_train, y_train, t_train)
            training_times["Class-Transformation (Tuned)"].append(time.perf_counter() - t0)
            seed_models["Class-Transformation (Tuned)"] = ct_learner
            seed_preds["Class-Transformation (Tuned)"] = ct_learner.predict_uplift(X_test)

            # 6. Uplift Random Forest (50k stratified subsample)
            t0 = time.perf_counter()
            urf = UpliftRandomForestModel(
                n_estimators=10,
                max_depth=4,
                min_samples_leaf=100,
                max_samples=50000,
                random_state=seed,
                n_jobs=-1,
            )
            urf.fit(X_train, y_train, t_train)
            training_times["Uplift RF"].append(time.perf_counter() - t0)
            seed_models["Uplift RF"] = urf
            seed_preds["Uplift RF"] = urf.predict_uplift(X_test)

            # 7. Treatment-Aware S-Learner (Tuned)
            t0 = time.perf_counter()
            s_learner = TreatmentAwareSLearner(**active_uplift_params)
            s_learner.fit(X_train, y_train, t_train)
            training_times["S-Learner (Tuned)"].append(time.perf_counter() - t0)
            seed_models["S-Learner (Tuned)"] = s_learner
            seed_preds["S-Learner (Tuned)"] = s_learner.predict_uplift(X_test)

            # 8. DR-Learner (Tuned)
            t0 = time.perf_counter()
            dr_learner = DRLearner(**active_uplift_params)
            dr_learner.fit(X_train, y_train, t_train)
            training_times["DR-Learner (Tuned)"].append(time.perf_counter() - t0)
            seed_models["DR-Learner (Tuned)"] = dr_learner
            seed_preds["DR-Learner (Tuned)"] = dr_learner.predict_uplift(X_test)

        prop_test = np.array([])
        if ipw_eval:
            # Fit propensity model strictly on this seed's training data, clip to [0.05, 0.95]
            prop_clf = lgb.LGBMClassifier(
                n_estimators=100,
                learning_rate=0.05,
                num_leaves=31,
                min_child_samples=50,
                n_jobs=-1,
                verbose=-1,
                random_state=seed,
            )
            prop_clf.fit(X_train, t_train)
            prop_test = np.clip(prop_clf.predict_proba(X_test)[:, 1], 0.05, 0.95).astype(np.float32)

        # Log metrics for this seed
        for m_name in model_names:
            preds = seed_preds[m_name]
            res = evaluate_predictions(y_test, preds, t_test)
            qini_scores[m_name].append(res["qini_auc"])
            uplift30_scores[m_name].append(res["uplift_at_30"])
            fit_t = training_times[m_name][-1]
            if ipw_eval:
                ipw_res = evaluate_predictions_ipw(
                    y_test, preds, t_test, prop_test, k=0.3, clip_min=0.05, clip_max=0.95
                )
                ipw_qini_scores[m_name].append(ipw_res["ipw_qini_auc"])
                ipw_uplift30_scores[m_name].append(ipw_res["ipw_uplift_at_30"])
                print(
                    f"  {m_name:<28} Fit: {fit_t:5.2f}s | "
                    f"Raw Qini={res['qini_auc']:+.4f} U30={res['uplift_at_30']:+.4%} | "
                    f"IPW Qini={ipw_res['ipw_qini_auc']:+.4f} U30={ipw_res['ipw_uplift_at_30']:+.4%}"
                )
            else:
                print(f"  {m_name:<28} Fit: {fit_t:5.2f}s | Qini = {res['qini_auc']:+.4f} | Uplift@30% = {res['uplift_at_30']:+.4%}")

        if ipw_eval:
            print(f"  [Sanity Check] Seed {seed} Random IPW Qini = {ipw_qini_scores['Random'][-1]:+.5f} (expected ~0)")
            seed_eval_records.append({
                "seed": seed,
                "y_test": np.asarray(y_test, dtype=np.int8),
                "t_test": np.asarray(t_test, dtype=np.int8),
                "prop_test": prop_test,
                "preds": {m: np.asarray(p, dtype=np.float32) for m, p in seed_preds.items()},
            })

        if seed == 42:
            ref_models = seed_models
            ref_predictions = seed_preds
            ref_y_test = np.asarray(y_test, dtype=np.int8)
            ref_t_test = np.asarray(t_test, dtype=np.int8)
            if ipw_eval:
                ref_prop_test = prop_test

        gc.collect()

    print("\n" + "=" * 80)
    print(f"STEP 6: SUMMARY COMPARISON TABLE ACROSS {len(active_seeds)} SEEDS ({dataset.upper()})")
    print("=" * 80)

    summary_rows = []
    for m in model_names:
        mean_q = float(np.mean(qini_scores[m]))
        std_q = float(np.std(qini_scores[m]))
        mean_u = float(np.mean(uplift30_scores[m]))
        std_u = float(np.std(uplift30_scores[m]))
        mean_t = float(np.mean(training_times[m]))
        row_dict: Dict[str, Any] = {
            "Model": m,
            "Mean Fit Time (s)": mean_t,
            "Mean Qini AUC": mean_q,
            "Std Qini AUC": std_q,
            "Mean Uplift@30%": mean_u,
            "Std Uplift@30%": std_u,
        }
        if ipw_eval:
            row_dict["Mean IPW Qini AUC"] = float(np.mean(ipw_qini_scores[m]))
            row_dict["Std IPW Qini AUC"] = float(np.std(ipw_qini_scores[m]))
            row_dict["Mean IPW Uplift@30%"] = float(np.mean(ipw_uplift30_scores[m]))
            row_dict["Std IPW Uplift@30%"] = float(np.std(ipw_uplift30_scores[m]))
        summary_rows.append(row_dict)

    summary_df = pd.DataFrame(summary_rows)
    if ipw_eval:
        print(
            f"{'Model':<28} {'Fit':<7} {'Raw Qini (Mean+/-Std)':<23} {'IPW Qini (Mean+/-Std)':<23} "
            f"{'Raw U@30 (Mean+/-Std)':<23} {'IPW U@30 (Mean+/-Std)':<23}"
        )
        print("-" * 128)
        for _, r in summary_df.iterrows():
            rq_str = f"{r['Mean Qini AUC']:+.4f} +/- {r['Std Qini AUC']:.4f}"
            iq_str = f"{r['Mean IPW Qini AUC']:+.4f} +/- {r['Std IPW Qini AUC']:.4f}"
            ru_str = f"{r['Mean Uplift@30%']:+.4%} +/- {r['Std Uplift@30%']:.4%}"
            iu_str = f"{r['Mean IPW Uplift@30%']:+.4%} +/- {r['Std IPW Uplift@30%']:.4%}"
            t_str = f"{r['Mean Fit Time (s)']:.2f}s"
            print(f"{r['Model']:<28} {t_str:<7} {rq_str:<23} {iq_str:<23} {ru_str:<23} {iu_str:<23}")
        print("=" * 128)
        print(f"  [Sanity Check] Mean Random IPW Qini AUC across {len(active_seeds)} seeds: {np.mean(ipw_qini_scores['Random']):+.5f}")
    else:
        print(f"{'Model':<28} {'Fit Time (s)':<14} {'Qini AUC (Mean +/- Std)':<26} {'Uplift@30% (Mean +/- Std)':<24}")
        print("-" * 80)
        for _, r in summary_df.iterrows():
            q_str = f"{r['Mean Qini AUC']:+.4f} +/- {r['Std Qini AUC']:.4f}"
            u_str = f"{r['Mean Uplift@30%']:+.4%} +/- {r['Std Uplift@30%']:.4%}"
            t_str = f"{r['Mean Fit Time (s)']:.2f}s"
            print(f"{r['Model']:<28} {t_str:<14} {q_str:<26} {u_str:<24}")
        print("=" * 80)

    summary_df.to_csv(summary_csv_path, index=False)
    print(f"  [+] Saved Summary table to: {summary_csv_path}")

    # Uplift model candidates
    uplift_candidates = [m for m in model_names if m not in ("Random", resp_model_name)]
    sub_df = summary_df[summary_df["Model"].isin(uplift_candidates)]
    sort_col = "Mean IPW Qini AUC" if ipw_eval else "Mean Qini AUC"
    best_uplift_row = sub_df.sort_values(by=sort_col, ascending=False).iloc[0]
    best_uplift_name = best_uplift_row["Model"]

    # STEP 7: PAIRED STATISTICAL COMPARISON VS RESPONSE MODEL
    if ipw_eval:
        print("\n" + "=" * 80)
        print(f"STEP 7: ALL-SEED PAIRED BOOTSTRAP VS RESPONSE MODEL ({len(active_seeds)} SEEDS, {n_bootstraps} RESAMPLES)")
        print("=" * 80)

        t_b0 = time.perf_counter()
        boot_multi = compute_multiseed_paired_bootstrap_comparison(
            seed_data_list=seed_eval_records,
            uplift_model_names=uplift_candidates,
            response_model_name=resp_model_name,
            n_bootstraps=n_bootstraps,
            confidence_level=0.95,
            k=0.3,
            random_state=42,
            n_jobs=-1,
            clip_min=0.05,
            clip_max=0.95,
        )
        print(f"  [+] All-seed paired bootstrap finished in {time.perf_counter() - t_b0:.2f}s!")

        stats_rows = []
        resp_rq = qini_scores[resp_model_name]
        resp_iq = ipw_qini_scores[resp_model_name]
        resp_ru = uplift30_scores[resp_model_name]
        resp_iu = ipw_uplift30_scores[resp_model_name]

        for m in uplift_candidates:
            rq_diffs = [qini_scores[m][i] - resp_rq[i] for i in range(len(active_seeds))]
            iq_diffs = [ipw_qini_scores[m][i] - resp_iq[i] for i in range(len(active_seeds))]
            ru_diffs = [uplift30_scores[m][i] - resp_ru[i] for i in range(len(active_seeds))]
            iu_diffs = [ipw_uplift30_scores[m][i] - resp_iu[i] for i in range(len(active_seeds))]
            bm = boot_multi[m]

            stats_rows.append({
                "Model": m,
                "Raw_Qini_Mean_Diff": float(np.mean(rq_diffs)),
                "Raw_Qini_Seeds_Won": f"{sum(1 for d in rq_diffs if d > 0)}/{len(active_seeds)}",
                "Raw_Qini_CI_Lower": bm["raw_qini_ci_lower"],
                "Raw_Qini_CI_Upper": bm["raw_qini_ci_upper"],
                "Raw_Qini_Verdict": bm["raw_qini_verdict"],
                "IPW_Qini_Mean_Diff": float(np.mean(iq_diffs)),
                "IPW_Qini_Seeds_Won": f"{sum(1 for d in iq_diffs if d > 0)}/{len(active_seeds)}",
                "IPW_Qini_CI_Lower": bm["ipw_qini_ci_lower"],
                "IPW_Qini_CI_Upper": bm["ipw_qini_ci_upper"],
                "IPW_Qini_Verdict": bm["ipw_qini_verdict"],
                "Raw_U30_Mean_Diff": float(np.mean(ru_diffs)),
                "Raw_U30_Seeds_Won": f"{sum(1 for d in ru_diffs if d > 0)}/{len(active_seeds)}",
                "Raw_U30_CI_Lower": bm["raw_u30_ci_lower"],
                "Raw_U30_CI_Upper": bm["raw_u30_ci_upper"],
                "Raw_U30_Verdict": bm["raw_u30_verdict"],
                "IPW_U30_Mean_Diff": float(np.mean(iu_diffs)),
                "IPW_U30_Seeds_Won": f"{sum(1 for d in iu_diffs if d > 0)}/{len(active_seeds)}",
                "IPW_U30_CI_Lower": bm["ipw_u30_ci_lower"],
                "IPW_U30_CI_Upper": bm["ipw_u30_ci_upper"],
                "IPW_U30_Verdict": bm["ipw_u30_verdict"],
            })

        stats_df = pd.DataFrame(stats_rows)
        stats_df.to_csv(stats_csv_path, index=False)
        print(f"  [+] Saved V4 Paired Statistical Comparison table to: {stats_csv_path}")

        print("\nPAIRED QINI AUC COMPARISON VS TUNED RESPONSE MODEL (ALL SEEDS):")
        print("-" * 124)
        print(
            f"{'Model':<28} {'Raw Diff':<10} {'Won':<6} {'Raw 95% CI':<22} {'Raw':<8} "
            f"{'IPW Diff':<10} {'Won':<6} {'IPW 95% CI':<22} {'IPW':<8}"
        )
        print("-" * 124)
        for _, r in stats_df.iterrows():
            r_ci = f"[{r['Raw_Qini_CI_Lower']:+.4f}, {r['Raw_Qini_CI_Upper']:+.4f}]"
            i_ci = f"[{r['IPW_Qini_CI_Lower']:+.4f}, {r['IPW_Qini_CI_Upper']:+.4f}]"
            print(
                f"{r['Model']:<28} {r['Raw_Qini_Mean_Diff']:<+10.4f} {r['Raw_Qini_Seeds_Won']:<6} {r_ci:<22} {r['Raw_Qini_Verdict']:<8} "
                f"{r['IPW_Qini_Mean_Diff']:<+10.4f} {r['IPW_Qini_Seeds_Won']:<6} {i_ci:<22} {r['IPW_Qini_Verdict']:<8}"
            )
        print("-" * 124)

        print("\nPAIRED UPLIFT@30% COMPARISON VS TUNED RESPONSE MODEL (ALL SEEDS):")
        print("-" * 124)
        print(
            f"{'Model':<28} {'Raw Diff':<10} {'Won':<6} {'Raw 95% CI':<22} {'Raw':<8} "
            f"{'IPW Diff':<10} {'Won':<6} {'IPW 95% CI':<22} {'IPW':<8}"
        )
        print("-" * 124)
        for _, r in stats_df.iterrows():
            r_ci = f"[{r['Raw_U30_CI_Lower']:+.4%}, {r['Raw_U30_CI_Upper']:+.4%}]"
            i_ci = f"[{r['IPW_U30_CI_Lower']:+.4%}, {r['IPW_U30_CI_Upper']:+.4%}]"
            print(
                f"{r['Model']:<28} {r['Raw_U30_Mean_Diff']:<+10.4%} {r['Raw_U30_Seeds_Won']:<6} {r_ci:<22} {r['Raw_U30_Verdict']:<8} "
                f"{r['IPW_U30_Mean_Diff']:<+10.4%} {r['IPW_U30_Seeds_Won']:<6} {i_ci:<22} {r['IPW_U30_Verdict']:<8}"
            )
        print("-" * 124)

        if v5:
            v4_sum_path = outputs_dir / "v4_model_comparison.csv"
            v4_stat_path = outputs_dir / "v4_statistical_comparison.csv"
            if v4_sum_path.exists() and v4_stat_path.exists():
                v4_sum_df = pd.read_csv(v4_sum_path).set_index("Model")
                v5_sum_df = summary_df.set_index("Model")
                v4_stat_df = pd.read_csv(v4_stat_path).set_index("Model")
                v5_stat_df = stats_df.set_index("Model")

                print("\nV4 VS V5 COMPARISON (MEAN QINI ACROSS SEEDS; FLAG IF |DELTA| > 1e-6):")
                print("-" * 118)
                print(
                    f"{'Model':<28} {'v4 Raw Qini':<13} {'v5 Raw Qini':<13} {'Raw Delta':<13} "
                    f"{'v4 IPW Qini':<13} {'v5 IPW Qini':<13} {'IPW Delta':<13} {'Flag (>1e-6)'}"
                )
                print("-" * 118)
                flagged_models = []
                for m in model_names:
                    r4 = float(v4_sum_df.loc[m, "Mean Qini AUC"])
                    r5 = float(v5_sum_df.loc[m, "Mean Qini AUC"])
                    i4 = float(v4_sum_df.loc[m, "Mean IPW Qini AUC"])
                    i5 = float(v5_sum_df.loc[m, "Mean IPW Qini AUC"])
                    dr = r5 - r4
                    di = i5 - i4
                    changed = (abs(dr) > 1e-6) or (abs(di) > 1e-6)
                    if changed:
                        flagged_models.append(m)
                    flag_str = "CHANGED" if changed else "UNCHANGED"
                    print(
                        f"{m:<28} {r4:<+13.6f} {r5:<+13.6f} {dr:<+13.6f} "
                        f"{i4:<+13.6f} {i5:<+13.6f} {di:<+13.6f} {flag_str}"
                    )
                print("-" * 118)

                print("\nV4 VS V5 STATISTICAL VERDICT COMPARISON:")
                print("-" * 88)
                print(f"{'Model':<28} {'v4 Raw':<10} {'v5 Raw':<10} {'v4 IPW':<10} {'v5 IPW':<10} {'Verdict Changed?'}")
                print("-" * 88)
                verdict_changes = []
                for m in uplift_candidates:
                    vr4 = str(v4_stat_df.loc[m, "Raw_Qini_Verdict"])
                    vr5 = str(v5_stat_df.loc[m, "Raw_Qini_Verdict"])
                    vi4 = str(v4_stat_df.loc[m, "IPW_Qini_Verdict"])
                    vi5 = str(v5_stat_df.loc[m, "IPW_Qini_Verdict"])
                    v_chg = (vr4 != vr5) or (vi4 != vi5)
                    if v_chg:
                        verdict_changes.append(m)
                    print(f"{m:<28} {vr4:<10} {vr5:<10} {vi4:<10} {vi5:<10} {'YES' if v_chg else 'NO'}")
                print("-" * 88)
                dr_affected = "DR-Learner (Tuned)" in flagged_models
                print(f"  Flagged models (|delta| > 1e-6): {flagged_models if flagged_models else 'None'}")
                print(f"  DR-Learner affected (> 1e-6):    {dr_affected}")
                print(f"  Any verdict changed:             {bool(verdict_changes)} ({verdict_changes if verdict_changes else 'None'})")

    elif v3:
        print("\n" + "=" * 80)
        print("STEP 7: PAIRED STATISTICAL COMPARISON VS RESPONSE MODEL (5 SEEDS & 1000 BOOTSTRAP RESAMPLES)")
        print("=" * 80)

        # 1. Per-seed Qini differences
        resp_qinis = qini_scores[resp_model_name]
        per_seed_diffs: Dict[str, Dict[str, Any]] = {}
        for m in uplift_candidates:
            diffs = [qini_scores[m][i] - resp_qinis[i] for i in range(len(active_seeds))]
            mean_d = float(np.mean(diffs))
            std_d = float(np.std(diffs))
            won = sum(1 for d in diffs if d > 0)
            per_seed_diffs[m] = {
                "mean_diff": mean_d,
                "std_diff": std_d,
                "seeds_won": f"{won}/{len(active_seeds)}",
            }

        # 2. Bootstrap 95% CI on Seed-42 test set (1000 resamples)
        print("  Running paired bootstrap on Seed-42 test set (1,000 resamples in parallel)...")
        t_b0 = time.perf_counter()
        uplift_test_preds = {m: ref_predictions[m] for m in uplift_candidates}
        resp_test_preds = ref_predictions[resp_model_name]

        boot_results = compute_paired_bootstrap_comparison(
            y_true=ref_y_test,
            t_true=ref_t_test,
            uplift_preds_dict=uplift_test_preds,
            response_preds=resp_test_preds,
            n_bootstraps=1000,
            confidence_level=0.95,
            random_state=42,
            n_jobs=-1,
        )
        t_boot = time.perf_counter() - t_b0
        print(f"  [+] Bootstrap finished in {t_boot:.2f}s!")

        # Compile statistical comparison table
        stats_rows = []
        for m in uplift_candidates:
            s_diff = per_seed_diffs[m]
            b_diff = boot_results[m]
            stats_rows.append({
                "Model": m,
                "Per-Seed Mean Diff": s_diff["mean_diff"],
                "Per-Seed Std Diff": s_diff["std_diff"],
                "Seeds Won": s_diff["seeds_won"],
                "Bootstrap Mean Diff": b_diff["mean_diff"],
                "Bootstrap 95% CI Lower": b_diff["ci_lower"],
                "Bootstrap 95% CI Upper": b_diff["ci_upper"],
                "Statistical Verdict": b_diff["verdict"],
            })

        stats_df = pd.DataFrame(stats_rows)
        stats_df.to_csv(stats_csv_path, index=False)
        print(f"  [+] Saved Paired Statistical Comparison table to: {stats_csv_path}")

        print("\nPAIRED STATISTICAL COMPARISON TABLE (UPLIFT MODELS VS RESPONSE MODEL):")
        print("-" * 92)
        print(f"{'Model':<28} {'Mean Diff':<12} {'Seeds Won':<11} {'Bootstrap 95% CI':<24} {'Verdict':<16}")
        print("-" * 92)
        for _, r in stats_df.iterrows():
            m_diff_str = f"{r['Per-Seed Mean Diff']:+.4f}"
            ci_str = f"[{r['Bootstrap 95% CI Lower']:+.4f}, {r['Bootstrap 95% CI Upper']:+.4f}]"
            verdict_str = r['Statistical Verdict'].upper()
            print(f"{r['Model']:<28} {m_diff_str:<12} {r['Seeds Won']:<11} {ci_str:<24} {verdict_str:<16}")
        print("-" * 92)

        print("\nRIGOROUS STATISTICAL VERDICTS (Decision rule: CI excludes 0 -> beats / worse; else statistically tied):")
        for _, r in stats_df.iterrows():
            m = r["Model"]
            v = r["Statistical Verdict"]
            low = r["Bootstrap 95% CI Lower"]
            high = r["Bootstrap 95% CI Upper"]
            if v == "beats":
                print(f"  [+] {m:<28}: BEATS Response Model (95% CI: [{low:+.4f}, {high:+.4f}] strictly > 0)")
            elif v == "worse":
                print(f"  [-] {m:<28}: WORSE than Response Model (95% CI: [{low:+.4f}, {high:+.4f}] strictly < 0)")
            else:
                print(f"  [=] {m:<28}: STATISTICALLY TIED with Response Model (95% CI: [{low:+.4f}, {high:+.4f}] contains 0)")

    print("\n" + "=" * 80)
    print("STEP 8: GENERATING EVALUATION PLOTS & DECILE BREAKDOWN")
    print("=" * 80)

    plot_qini_curves(ref_predictions, ref_y_test, ref_t_test, qini_plot_file)
    print(f"  [+] Saved Qini curves chart to: {qini_plot_file}")

    best_preds = ref_predictions[best_uplift_name]
    if ipw_eval:
        decile_table = compute_ipw_decile_table(
            ref_y_test, best_preds, ref_t_test, ref_prop_test, model_name=best_uplift_name
        )
        ate_comp = compute_ipw_pooled_ate(ref_y_test, ref_t_test, ref_prop_test)
        decile_avg_raw = float(decile_table["actual_uplift"].mean())
        decile_avg_ipw = float(decile_table["ipw_actual_uplift"].mean())
        ate_comp["decile_avg_uplift"] = decile_avg_raw
        ate_comp["ipw_decile_avg_uplift"] = decile_avg_ipw
        pd.DataFrame([ate_comp]).to_csv(pooled_ate_csv_path, index=False)

        print("\nSEED-42 TEST SET POOLED ATE & DECILE-AVERAGE UPLIFT COMPARISON:")
        print("-" * 72)
        print(f"  Raw Pooled ATE:          {ate_comp['raw_pooled_ate']:+.6f} ({ate_comp['raw_pooled_ate']:+.4%})")
        print(f"    - Treated Conv Rate:   {ate_comp['raw_treated_conv']:.4%}")
        print(f"    - Control Conv Rate:   {ate_comp['raw_control_conv']:.4%}")
        print(f"  IPW (Hajek) Pooled ATE:  {ate_comp['ipw_pooled_ate']:+.6f} ({ate_comp['ipw_pooled_ate']:+.4%})")
        print(f"    - IPW Treated Rate:    {ate_comp['ipw_treated_conv']:.4%}")
        print(f"    - IPW Control Rate:    {ate_comp['ipw_control_conv']:.4%}")
        print(f"  Decile-Average Uplift:   {decile_avg_raw:+.6f} ({decile_avg_raw:+.4%}) [{best_uplift_name}]")
        print(f"  IPW Decile-Avg Uplift:   {decile_avg_ipw:+.6f} ({decile_avg_ipw:+.4%}) [{best_uplift_name}]")
        print("-" * 72)
        print(f"  [+] Saved Pooled ATE comparison to: {pooled_ate_csv_path}")
    else:
        decile_table = compute_decile_table(ref_y_test, best_preds, ref_t_test, model_name=best_uplift_name)

    decile_table.to_csv(deciles_csv_file, index=False)
    plot_decile_uplift(decile_table, deciles_plot_file, model_name=best_uplift_name)

    print(f"  [+] Saved Decile table to:       {deciles_csv_file}")
    print(f"  [+] Saved Decile bar plot to:    {deciles_plot_file}")

    print(f"\nDecile Breakdown Table (Best Uplift Model: {best_uplift_name} on {dataset.upper()}):")
    print("-" * 80)
    print(
        f"{'Decile':<8} {'Total':<10} {'Treated':<10} {'Control':<10} "
        f"{'Treated Conv':<14} {'Control Conv':<14} {'Actual Uplift':<14}"
    )
    print("-" * 80)
    for _, d_row in decile_table.iterrows():
        print(
            f"D{int(d_row['decile']):<7} {int(d_row['total_count']):<10} {int(d_row['treated_count']):<10} "
            f"{int(d_row['control_count']):<10} {d_row['treated_conv_rate']:<14.2%} "
            f"{d_row['control_conv_rate']:<14.2%} {d_row['actual_uplift']:<+14.2%}"
        )
    print("-" * 80)

    print("\n" + "=" * 80)
    print("STEP 9: PERSISTING BEST MODEL")
    print("=" * 80)
    best_model_obj = ref_models[best_uplift_name]
    joblib.dump(best_model_obj, model_save_path)
    print(f"  [+] Best model ({best_uplift_name}) serialized to: {model_save_path}")

    # STEP 10: PANDAS CHAINED ASSIGNMENT ERROR DIAGNOSIS
    print("\n" + "=" * 80)
    print("STEP 10: PANDAS CHAINEDASSIGNMENTERROR DIAGNOSIS & EXPLANATION")
    print("=" * 80)
    print("  [Diagnosis Report]:")
    print("  - Offending Model:  Uplift Random Forest (causalml.inference.tree.UpliftRandomForestClassifier)")
    print("  - Root Cause:       Under pandas 3.0+ (pandas 3.0.6 installed), Copy-on-Write (CoW) is enabled.")
    print("                      In causalml/inference/tree/uplift.pyx (lines 2728-2737), .predict() creates a")
    print("                      DataFrame df_res and immediately mutates columns via df_res['recommended_treatment']")
    print("                      and df_res['delta_%s']. Under pandas 3.0+ CoW, this pattern triggers a ChainedAssignmentError.")
    print("  - Location:         INSIDE CAUSALML compiled Cython extension (uplift.cp311-win_amd64.pyd).")
    print("                      It is NOT within user project application code.")
    print("  - Fix/Mitigation:   Handled in project code via targeted warning filters in main.py and src/models.py.")
    print("=" * 80)
    print(f"PIPELINE COMPLETED SUCCESSFULLY FOR DATASET: {dataset.upper()} (MODE: {mode_label})!")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    args = parse_arguments()
    run_pipeline(
        dataset=args.dataset,
        improve=args.improve,
        v3=args.v3,
        v4=args.v4,
        v5=args.v5,
        business=args.business,
        value_per_visit=args.value_per_visit,
        cost_per_contact=args.cost_per_contact,
        biz_prefix=args.biz_prefix,
        n_trials=args.n_trials,
        subsample=args.subsample,
        n_seeds=args.n_seeds,
        n_bootstraps=args.n_bootstraps,
    )
