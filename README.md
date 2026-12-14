# Uplift Modeling & Targeting Policy Evaluation

Causal uplift modeling pipeline evaluated on the **Hillstrom** email campaign benchmark and the **Criteo** uplift dataset (10% sample) across baseline, Optuna-tuned (`v3`), Inverse-Propensity-Weighted (`v4`/`v5`), and illustrative business/ROI (`biz2`) stages.

---

## 1. Problem Statement & Core Concepts

Standard supervised propensity/response models rank customers by baseline outcome probability $P(Y=1 \mid X)$. When a treatment (an email or ad impression) is costly or can alienate some users, baseline conversion probability does not equal causal treatment effect:

| Customer Type | Without Treatment ($T=0$) | With Treatment ($T=1$) | Treatment Effect ($\tau$) | Targeting Decision |
| :--- | :--- | :--- | :---: | :--- |
| **Persuadables** | Does not convert | Converts | Positive ($\tau > 0$) | **Target** (incremental gain) |
| **Sure Things** | Converts | Converts | Zero ($\tau = 0$) | Do not waste contact budget |
| **Lost Causes** | Does not convert | Does not convert | Zero ($\tau = 0$) | Do not waste contact budget |
| **Sleeping Dogs** | Converts | Does not convert | Negative ($\tau < 0$) | **Avoid** (treatment hurts conversion) |

- **Uplift ($\tau(X)$):** The individual causal effect of treatment on the outcome, defined as $\tau(X) = P(Y=1 \mid T=1, X) - P(Y=1 \mid T=0, X)$. Uplift models estimate $\tau(X)$ directly rather than $P(Y=1 \mid X)$.
- **Qini Curve & Qini AUC:** Customers are sorted from highest to lowest predicted uplift $\hat{\tau}(X)$. As targeting depth increases from 0% to 100%, the Qini curve tracks cumulative incremental conversions generated relative to a non-targeted baseline. **Qini AUC** is the area between the model's curve and the straight random-targeting diagonal; higher values mean incremental conversions are concentrated earlier in the ranking.
- **Inverse Propensity Weighting (IPW):** In randomized data with uneven or slightly imbalanced assignment (for example ~85% treated vs. ~15% control in Criteo, or slight covariate leakage into assignment), unweighted pooling can misstate average or subpopulation effects. Using a propensity model $\hat{e}(X) = P(T=1 \mid X)$ fit only on each seed's training split and clipped to $[0.05, 0.95]$, **Hajek normalized IPW** weights treated observations by $1/\hat{e}(X)$ and control observations by $1/(1-\hat{e}(X))$ and normalizes within each group so evaluated metrics recover unbiased causal differences.

---

## 2. Repository Structure

```text
Uplift/
├── src/
│   ├── load_data.py        # Hillstrom and Criteo data loaders
│   ├── check_random.py     # Covariate balance (SMD), Naive ATE & 5-fold propensity AUC
│   ├── split.py            # Treatment x outcome stratified splitting
│   ├── baselines.py        # Random and LightGBM Response Model baselines
│   ├── models.py           # T-, X-, Class-Transformation, S-, DR-Learner, and Uplift RF
│   ├── tune.py             # Optuna hyperparameter tuning utilities
│   ├── evaluate.py         # Raw & Hajek IPW Qini AUC, Uplift@30%, decile & bootstrap tools
│   ├── business.py         # Budget comparison, tuning-optimal depth & break-even analysis
│   └── propensity_check.py # Treatment assignment & IPW diagnostic script
├── tests/
│   └── test_no_mutation.py # Pytest suite for input immutability & seeded reproducibility
├── outputs/                # Hillstrom CSV/JSON/PNG outputs
│   └── criteo/             # Criteo CSV/JSON/PNG outputs (v1-v5, propensity, biz, biz2)
├── requirements.txt        # Package versions (plus pytest for tests)
├── main.py                 # CLI orchestrator
└── README.md
```

---

## 3. Setup, CLI Modes & Tests

### Environment Setup

Pinned dependencies in `requirements.txt`: `scikit-uplift==0.5.1`, `causalml==0.17.0`, `lightgbm==4.7.0`, `pandas==3.0.6`, `numpy==2.4.6`, `scikit-learn==1.9.1`, `matplotlib==3.11.2`, `joblib==1.6.0`, and `optuna==5.0.0` (with `pytest` installed in the local virtual environment `venv/`).

```powershell
# Optional activation
.\venv\Scripts\Activate.ps1
```

### How to Run Each Mode

| Mode | Command | Description |
| :--- | :--- | :--- |
| **v1 Baseline** | `.\venv\Scripts\python.exe main.py --dataset hillstrom` | Runs Random, Response Model, T-Learner, and X-Learner on Hillstrom or Criteo (5 seeds). |
| **v2 Tuned (`--improve`)** | `.\venv\Scripts\python.exe main.py --dataset criteo --improve` | Runs Optuna tuning (`--n_trials`, default `20`) and evaluates improved models. |
| **v3 Fair Benchmark (`--v3`)** | `.\venv\Scripts\python.exe main.py --dataset criteo --v3` | Carves out a fixed 15% tuning set, runs Optuna (`--n_trials`, default `50`), evaluates all 8 models across 5 seeds, and runs paired bootstrap (`--n_bootstraps`, default `1000`). |
| **v4 IPW Re-Eval (`--v4`)** | `.\venv\Scripts\python.exe main.py --dataset criteo --v4` | Reuses saved params from `outputs/criteo/v3_optuna_tuning_summary.json` (no Optuna rerun); adds train-only propensity IPW `[0.05, 0.95]` and all-seed paired bootstrap. |
| **v5 Post-Fix Re-Eval (`--v5`)** | `.\venv\Scripts\python.exe main.py --dataset criteo --v5` | Reruns `--v4` logic after fixing `StandardScaler` input mutation and `DRLearner` seeding, writing `v5_*` outputs. |
| **Business Layer (`--business`)** | `.\venv\Scripts\python.exe main.py --dataset criteo --business` | Evaluates Response Model and S-Learner on seed-42 test set (depths chosen on tuning set) across budgets, optimal depth, and break-even ratios. |

### Complete CLI Flag Reference (`main.py`)

- `--dataset`: `'hillstrom'` (default) or `'criteo'`.
- `--improve`: Enable v2 Optuna tuning mode.
- `--v3`: Enable v3 fair 15%-tuning-split benchmark and paired bootstrap.
- `--v4`: Enable v4 IPW re-evaluation without rerunning Optuna.
- `--v5`: Enable post-bugfix IPW re-evaluation (`v5_*` prefix).
- `--business`: Enable illustrative business/ROI policy evaluation on seed-42 test set.
- `--value_per_visit`: Float, illustrative visit value in rupees (default: `100.0`).
- `--cost_per_contact`: Float, illustrative contact cost in rupees (default: `1.0`).
- `--biz_prefix`: Output filename prefix for `--business` (default: `'biz2_'`).
- `--n_trials`: Int Optuna trial count (default: `None` -> `50` for `--v3`, `20` for `--improve`).
- `--subsample`: Optional float stratified subsample fraction (default: `None`, e.g. `0.05` for smoke testing).
- `--n_seeds`: Optional int number of seeds from `RANDOM_SEEDS` (default: `None`, uses all 5 seeds `[42, 101, 202, 303, 404]`).
- `--n_bootstraps`: Int paired bootstrap resample count (default: `1000`).

### Automated Tests

```powershell
.\venv\Scripts\python.exe -m pytest tests/test_no_mutation.py -v
```

---

## 4. Benchmark Results (5 Seeds, Mean +/- Std)

### Hillstrom Dataset (`outputs/v3_model_comparison.csv` & `outputs/v3_statistical_comparison.csv`)

Hillstrom outputs record unweighted (raw) metrics only across 5 seeds. All 6 uplift models are `statistically tied` with `Response Model (Tuned)` in `outputs/v3_statistical_comparison.csv`:

| Model | Mean Fit Time (s) | Raw Qini AUC | Raw Uplift@30% | Paired Bootstrap Verdict vs. Response Model (`outputs/v3_statistical_comparison.csv`) |
| :--- | :---: | :---: | :---: | :--- |
| **Random** | 0.0002 | `+0.0006 +/- 0.0077` | `6.19% +/- 0.74%` (`0.0619`) | — |
| **Response Model (Tuned)** | 0.2278 | `+0.0090 +/- 0.0091` | `6.73% +/- 0.64%` (`0.0673`) | Baseline |
| **T-Learner (Tuned)** | 0.2557 | `+0.0062 +/- 0.0086` | `6.29% +/- 0.40%` (`0.0629`) | `statistically tied` (2/5 seeds won, CI `[-0.0527, +0.0114]`) |
| **X-Learner (Tuned)** | 0.6494 | `+0.0056 +/- 0.0088` | `6.23% +/- 0.28%` (`0.0623`) | `statistically tied` (2/5 seeds won, CI `[-0.0468, +0.0140]`) |
| **Class-Transformation (Tuned)** | 0.2160 | `+0.0095 +/- 0.0106` | `6.83% +/- 0.62%` (`0.0683`) | `statistically tied` (2/5 seeds won, CI `[-0.0495, +0.0238]`) |
| **Uplift RF** | 1.8908 | `+0.0119 +/- 0.0079` | `6.88% +/- 0.97%` (`0.0688`) | `statistically tied` (3/5 seeds won, CI `[-0.0403, +0.0222]`) |
| **S-Learner (Tuned)** | 0.1967 | `+0.0138 +/- 0.0088` | `7.04% +/- 0.81%` (`0.0704`) | `statistically tied` (4/5 seeds won, CI `[-0.0357, +0.0188]`) |
| **DR-Learner (Tuned)** | 0.7158 | `+0.0009 +/- 0.0102` | `6.17% +/- 0.80%` (`0.0617`) | `statistically tied` (2/5 seeds won, CI `[-0.0506, +0.0055]`) |

For reference, the v1 Hillstrom baseline (`outputs/model_comparison.csv`) recorded Raw Qini AUC of `-0.0043 +/- 0.0101` (`Random`), `0.0145 +/- 0.0078` (`Response Model`), `0.0119 +/- 0.0063` (`T-Learner`), and `0.0204 +/- 0.0063` (`X-Learner`).

![Hillstrom v3 Qini Curves](outputs/v3_qini.png)
![Hillstrom v3 Decile Uplift](outputs/v3_deciles.png)

### Criteo 10% Dataset — Post-Fix `v5` Results (`outputs/criteo/v5_model_comparison.csv` & `v5_statistical_comparison.csv`)

| Model | Fit Time (s) | Raw Qini AUC | IPW Qini AUC | Raw Uplift@30% | IPW Uplift@30% | Paired Verdict vs. Resp (Raw / IPW Qini) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random** | 0.0031 | `+0.0024 +/- 0.0061` | `+0.0034 +/- 0.0064` | `1.0132% +/- 0.1817%` | `0.7444% +/- 0.1868%` | — |
| **Response Model (Tuned)** | 1.7292 | `+0.0798 +/- 0.0008` | `+0.0679 +/- 0.0018` | `2.7924% +/- 0.0301%` | `2.2658% +/- 0.0250%` | Baseline |
| **T-Learner (Tuned)** | 3.5171 | `+0.0801 +/- 0.0069` | `+0.0647 +/- 0.0065` | `2.8032% +/- 0.0943%` | `2.2070% +/- 0.1209%` | `TIED` / `TIED` |
| **X-Learner (Tuned)** | 8.7305 | `+0.0779 +/- 0.0066` | `+0.0650 +/- 0.0076` | `2.6998% +/- 0.1187%` | `2.1797% +/- 0.1386%` | `TIED` / `TIED` |
| **Class-Transformation (Tuned)** | 3.1182 | `+0.0585 +/- 0.0091` | `+0.0373 +/- 0.0101` | `2.4223% +/- 0.2057%` | `1.6690% +/- 0.2509%` | `WORSE` / `WORSE` |
| **Uplift RF** | 3.1904 | `+0.0697 +/- 0.0123` | `+0.0528 +/- 0.0106` | `2.5900% +/- 0.1634%` | `1.9901% +/- 0.1705%` | `WORSE` / `WORSE` |
| **S-Learner (Tuned)** | 2.8291 | **`+0.0830 +/- 0.0028`** | **`+0.0714 +/- 0.0038`** | `2.7782% +/- 0.0363%` | **`2.2854% +/- 0.0437%`** | **`BEATS` / `BEATS`** |
| **DR-Learner (Tuned)** | 7.6239 | `+0.0700 +/- 0.0063` | `+0.0605 +/- 0.0075` | `2.5736% +/- 0.1258%` | `2.0831% +/- 0.1666%` | `WORSE` / `TIED` |

Exact `S-Learner (Tuned)` vs. `Response Model (Tuned)` paired bootstrap differences (`outputs/criteo/v5_statistical_comparison.csv`):
- **Raw Qini diff:** `+0.003211` (`5/5` seeds, 95% CI `[+0.000935, +0.005527]`, **`BEATS`**)
- **IPW Qini diff:** `+0.003583` (`5/5` seeds, 95% CI `[+0.001426, +0.005851]`, **`BEATS`**)
- **Raw Uplift@30% diff:** `-0.000142` (`1/5` seeds, 95% CI `[-0.000784, +0.000354]`, **`TIED`**)
- **IPW Uplift@30% diff:** `+0.000197` (`4/5` seeds, 95% CI `[-0.000432, +0.000688]`, **`TIED`**)

![Criteo v5 Qini Curves](outputs/criteo/v5_qini.png)
![Criteo v5 Decile Uplift](outputs/criteo/v5_deciles.png)

### Criteo Illustrative Business & ROI Summary (`outputs/criteo/biz2_*`)

All business metrics assume illustrative defaults of `Rs. 100.0` per incremental visit and `Rs. 1.0` per contact (`note: illustrative: Criteo has no revenue or cost data` in every `biz2_*.csv`).

#### Fixed-Budget Policy Comparison (`biz2_policy_comparison.csv` & `biz2_budget_bootstrap_ci.csv`)

| Budget | Target Everyone Profit (ROI) | Response Model Profit [95% CI] | S-Learner Profit [95% CI] | S-Learner vs. Response Model Diff [95% CI] |
| :---: | :---: | :---: | :---: | :---: |
| **5%** (`17,824`) | `-98,520.0` (`-27.64%`) | `89,351.4` `[51,216.8, 130,009.5]` | `166,449.9` `[131,627.3, 205,022.6]` | `+77,098.5` `[+38,609.5, +112,460.0]` (`BEATS`) |
| **10%** (`35,648`) | `-98,520.0` (`-27.64%`) | `134,452.7` `[83,235.1, 183,078.1]` | `179,956.4` `[132,894.4, 226,456.2]` | `+45,503.7` `[+13,070.5, +76,149.8]` (`BEATS`) |
| **20%** (`71,296`) | `-98,520.0` (`-27.64%`) | `155,169.7` (ROI `217.64%`) | `174,134.4` (ROI `244.24%`) | — |
| **30%** (`106,944`) | `-98,520.0` (`-27.64%`) | `138,145.0` `[73,209.9, 200,478.6]` | `144,990.9` `[79,065.9, 205,098.4]` | `+6,845.9` `[-6,769.3, +19,194.9]` (`TIED`) |
| **50%** (`178,240`) | `-98,520.0` (`-27.64%`) | `90,553.9` (ROI `50.80%`) | `85,248.1` (ROI `47.83%`) | — |
| **100%** (`356,480`) | `-98,520.0` (`-27.64%`) | `-98,520.0` (`-27.64%`) | `-98,520.0` (`-27.64%`) | — |

- **Tuning-Optimal Depth (`biz2_optimal_depth.csv`):** On the tuning set, `S-Learner` selects `k* = 9.0%` (`Rs. 175,552.14` test profit, 95% CI `[128,580.75, 221,861.06]`, ROI `547.18%`), beating `Target Everyone` (`-98,519.97`) by `274,072.11` (`[222,489.08, 325,827.21]`, **`BEATS`**). `Response Model` selects `k* = 20.0%` (`Rs. 155,169.69` test profit). When each model uses its own tuning-optimal depth, the profit difference is `20,382.46` (`[-20,161.68, 59,332.48]`, **`TIED`**). At matched depth `9.0%`, `Response Model` earns `134,157.30` and `S-Learner` **`BEATS`** it by `41,394.85` (`[8,398.02, 74,251.11]`).

![Criteo Business Profit vs Budget](outputs/criteo/biz2_profit_vs_budget.png)
![Criteo Business Break-Even Analysis](outputs/criteo/biz2_breakeven.png)

---

## 5. Honest Findings

1. **IPW Pooled Effect Is +0.72% vs. Naive +0.99% (`outputs/criteo/v5_pooled_ate_comparison.csv`, `propensity_cv_auc.csv`, `propensity_decile_table.csv`):**
   - Naive pooled conversion rates on the seed-42 test set give `0.048642` (treated) vs. `0.038731` (control), an apparent `+0.9912%` ATE (`0.009912`).
   - Hajek IPW adjusts this to `0.048076` vs. `0.040840`, giving a true pooled ATE of **`+0.7236%`** (`0.007236`).
   - This inflation came from a small assignment imbalance: 5-fold propensity CV AUC is **`0.50906 +/- 0.00109`** (`outputs/criteo/propensity_summary.csv` and `propensity_cv_auc.csv`, range `0.5077`–`0.5103`), and Decile 1 has an `86.67%` (`0.866669`) treated share compared with `84.60%`–`85.12%` across Deciles 2–10 (`outputs/criteo/propensity_decile_table.csv`).
2. **About 85% of the Incremental Effect Comes from the Top 10% of Customers (`outputs/criteo/v5_deciles.csv`, `biz2_policy_comparison.csv`):**
   - In `v5_deciles.csv`, `S-Learner (Tuned)` Decile 1 achieves `+6.0481%` IPW uplift (`0.060481`) vs. an IPW decile average of `+0.6949%` (`0.006949`), with Deciles 2–10 dropping sharply (`+0.6878%` in D2, `+0.1676%` in D3, down to `-0.2092%` in D10).
   - In `biz2_policy_comparison.csv`, targeting the top `10%` with S-Learner generates `2,156.04` incremental visits vs. `2,579.60` when targeting `100%` of test customers (`Target Everyone`).
3. **S-Learner vs. Tuned Response Model Depends on Metric, Budget, and Contact Cost:**
   - **Qini AUC (`v5_statistical_comparison.csv`):** S-Learner beats Response Model across `5/5` seeds on both Raw Qini (`+0.003211`, CI `[+0.000935, +0.005527]`) and IPW Qini (`+0.003583`, CI `[+0.001426, +0.005851]`).
   - **Uplift@30% (`v5_statistical_comparison.csv`):** **`TIED`** on both Raw Uplift@30% (`-0.0142%`, CI `[-0.0784%, +0.0354%]`) and IPW Uplift@30% (`+0.0197%`, CI `[-0.0432%, +0.0688%]`).
   - **Profit at Own Best Depth (`biz2_optimal_depth.csv`):** **`TIED`** when each model uses its own tuning-optimal depth (`9.0%` vs. `20.0%`, diff `+20,382.46`, CI `[-20,161.68, +59,332.48]`).
   - **Budget & Cost Regimes (`biz2_budget_bootstrap_ci.csv`, `biz2_breakeven.csv`, `biz2_breakeven_s_vs_resp.csv`):** S-Learner **`BEATS`** Response Model at `5%` and `10%` budgets and at **every high contact-cost ratio from `3.0%` to `10.0%` of visit value** (for example `+92,145.51` CI `[+55,452.38, +129,869.50]` at `5.0%`), whereas the two are **`TIED`** for `0.1%`–`2.0%` ratios and at `30%` budget. Under `Target Everyone`, profitability turns negative once contact cost passes the ~`0.72%` IPW pooled ATE (`+1,294.43` at `0.72%` vs. `-98,519.97` at `1.0%`), while S-Learner remains positive (`+24,368.42`) even at `10.0%`.

---

## 6. Known Limitations

- **Sample & Outcome Scope:** Criteo experiments use a 10% sample and model the `'visit'` outcome only rather than downstream purchases or revenue.
- **Illustrative Economics:** `biz_*` and `biz2_*` rupee profits/costs (`value_per_visit=100.0`, `cost_per_contact=1.0`) are illustrative placeholders; Criteo includes no revenue or cost fields.
- **Seed-Reshuffling CIs:** The 5 evaluation seeds (`[42, 101, 202, 303, 404]`) reshuffle train/val/test splits over the same underlying customers, so multi-seed variance and confidence intervals are somewhat optimistic compared to independent population draws.
- **Single-Fit Business Bootstrap:** `biz2_*` bootstrap CIs resample test observations around a single seed-42 fitted model per policy and do not capture training-split refit variance.
- **Nearly Uniform Hillstrom Effects:** In `outputs/v3_deciles.csv`, Hillstrom treatment uplift is nearly flat across deciles (`0.0786` in D1 and `0.0791` in D10; range `0.0399`–`0.0791`), leaving all uplift models statistically tied with the tuned Response Model (`outputs/v3_statistical_comparison.csv`).

---

## 7. Bugs Found and Fixed

1. **In-Place Feature Mutation (`src/models.py`):** Learners originally initialized `StandardScaler(copy=False)` (and `UpliftRandomForestModel` cast inputs via `np.asarray(..., dtype=np.float32)`), mutating caller arrays/DataFrames in place. In the business layer, scoring `TreatmentAwareSLearner` altered features prior to `ResponseModelBaseline`, corrupting downstream Response Model scores until fixed with `StandardScaler(copy=True)` and `np.array(..., copy=True)`. Comparing `v4_model_comparison.csv` vs. `v5_model_comparison.csv`, `Response Model (Tuned)` IPW Qini shifted from `0.067711` to `0.067863` (raw Qini unchanged at `0.079825`).
2. **`DRLearner` Unseeded Cross-Fitting (`src/models.py`):** `DRLearner.fit()` did not pass a seed into `causalml`'s `BaseDRClassifier.fit()`, causing run-to-run drift across identical commands (Raw Qini `0.070222` in `v4` vs. `0.069990` in `v5`; IPW Qini `0.060416` vs. `0.060482`). Fixed by passing `seed=self.params.get("random_state", 42)`. All `v4_statistical_comparison.csv` vs. `v5_statistical_comparison.csv` verdicts (`BEATS` / `TIED` / `WORSE`) remained unchanged.

Verification in `tests/test_no_mutation.py` checks zero input mutation across every model/baseline, repeat-predict consistency, order-invariance of `ResponseModelBaseline` when `TreatmentAwareSLearner` scores first, and deterministic `DRLearner` reproducibility.
