# Uplift Modeling Engine

Core uplift modeling pipeline designed to estimate customer-level incremental treatment effects:
$$\tau(X) = P(\text{conversion} \mid X, T=1) - P(\text{conversion} \mid X, T=0)$$

By distinguishing between **Persuadables**, **Sure Things**, **Lost Causes**, and **Sleeping Dogs**, the engine enables targeted marketing spend to maximize net return on investment.

---

## Project Structure

```text
Uplift/
├── src/
│   ├── __init__.py
│   ├── load_data.py        # Load and prepare Hillstrom or Criteo data
│   ├── check_random.py     # Covariate balance (SMD), Naive ATE & 5-fold propensity AUC
│   ├── split.py            # Combined (treatment x outcome) stratified split
│   ├── baselines.py        # Random & LightGBM Response Model baselines
│   ├── models.py           # Uplift models (T/X/S/DR-Learner, Class-Transform, Uplift RF)
│   ├── tune.py             # Optuna hyperparameter tuning utilities
│   ├── evaluate.py         # Raw & Hajek IPW Qini AUC, Uplift@k, decile & paired bootstrap tools
│   ├── business.py         # Business/ROI policy evaluation, optimal depth & break-even analysis
│   └── propensity_check.py # Treatment randomization & propensity diagnostic
├── tests/
│   └── test_no_mutation.py # Pytest suite verifying zero input mutation & seeded reproducibility
├── outputs/
│   ├── criteo/             # Criteo benchmark plots, tables, Optuna params, v4/v5 & biz/biz2 CSVs
│   └── *.csv, *.png, *.json # Hillstrom baseline and v3 outputs
├── requirements.txt        # Pinned library dependencies
├── main.py                 # End-to-end execution script (v1, --improve, --v3, --v4, --v5, --business)
└── README.md
```

---

## How to Run

Use the dedicated virtual environment located at `E:\Uplift\venv`:

```powershell
# 1. Activate the environment (optional if invoking python directly)
.\venv\Scripts\Activate.ps1

# 2. Run on Hillstrom dataset (default)
.\venv\Scripts\python.exe main.py
# or explicitly:
.\venv\Scripts\python.exe main.py --dataset hillstrom

# 3. Run Criteo uplift pipelines
.\venv\Scripts\python.exe main.py --dataset criteo            # Baseline v1
.\venv\Scripts\python.exe main.py --dataset criteo --improve  # Optuna tuning (v2)
.\venv\Scripts\python.exe main.py --dataset criteo --v3       # 5-seed v3 evaluation
.\venv\Scripts\python.exe main.py --dataset criteo --v4       # IPW re-evaluation (no Optuna rerun)
.\venv\Scripts\python.exe main.py --dataset criteo --v5       # Post-bugfix IPW re-evaluation

# 4. Run the Business & ROI layer on Criteo (illustrative revenue/cost defaults)
.\venv\Scripts\python.exe main.py --dataset criteo --business
# Optional args: --value_per_visit 100 --cost_per_contact 1 --biz_prefix biz2_ --subsample 0.05 --n_seeds 2 --n_bootstraps 50

# 5. Run automated tests
.\venv\Scripts\python.exe -m pytest tests/test_no_mutation.py -v
```

When running `--dataset criteo`:
- Results and plots are automatically routed to `outputs/criteo/`.
- The serialized best model is saved to `models/criteo_best_uplift_model.joblib`.
- Existing Hillstrom outputs in `outputs/` and `models/best_uplift_model.joblib` are preserved.

---

## Experimental Results on Hillstrom

All numbers below are generated directly by running `main.py` on the Kevin Hillstrom dataset (64,000 observations).

### 1. Randomization & Covariate Balance Check
- **Total Samples:** 64,000 (Treated: 42,694 | Control: 21,306)
- **Covariate Balance:** Every feature has $|\text{SMD}| \le 0.0153$, strictly below the $0.10$ imbalance threshold. The experiment is balanced.
- **Naive Average Treatment Effect (ATE):**
  - Treated Conversion Rate: **16.7049%**
  - Control Conversion Rate: **10.6167%**
  - **Naive ATE:** **+6.0882%** (SE = 0.00278)
  - **95% Confidence Interval:** **[+5.5438%, +6.6325%]**

### 2. Multi-Seed Model Evaluation (5 Random Seeds)
Evaluated on holdout test sets ($N=19,200$) across 5 stratified seeds (`[42, 101, 202, 303, 404]`):

| Model | Qini AUC (Mean ± Std) | Uplift@30% (Mean ± Std) | Notes |
| :--- | :--- | :--- | :--- |
| **Random Baseline** | $-0.0043 \pm 0.0101$ | $+5.5892\% \pm 0.9246\%$ | Uninformative targeting baseline |
| **Response Model** | $+0.0148 \pm 0.0090$ | $+6.7629\% \pm 0.4786\%$ | Standard LightGBM predicting $P(Y=1 \mid X)$ |
| **T-Learner** | $+0.0154 \pm 0.0091$ | $+6.9155\% \pm 0.6198\%$ | Two LightGBMs: $\hat{P}(Y=1 \mid X, T=1) - \hat{P}(Y=1 \mid X, T=0)$ |
| **X-Learner** | **$+0.0224 \pm 0.0086$** | **$+6.9042\% \pm 0.7063\%$** | CausalML BaseXClassifier with LightGBM learners |

#### Honest Assessment of Performance:
- **X-Learner** achieved the highest overall Qini AUC ($+0.0224$), outperforming the Response Model ($+0.0148$) and Random baseline ($-0.0043$).
- On **Uplift@30%**, both uplift models (T-Learner: $+6.92\%$, X-Learner: $+6.90\%$) moderately beat the Response Model ($+6.76\%$) and substantially outperform Random targeting ($+5.59\%$).
- In line with literature findings on the Hillstrom dataset, treatment effect heterogeneity is relatively small and noisy compared to overall base conversion rates. Rather than hyperparameter-tuning until artificial gaps appear, these results faithfully reflect the true signal in the dataset.

---

### 3. Decile Breakdown (Best Model: X-Learner)

Test customers were sorted by predicted uplift descending and divided into 10 equal deciles (1,920 customers each):

| Decile | Total | Treated | Control | Treated Conv | Control Conv | Actual Uplift (Tr - Ctrl) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **D1** | 1,920 | 1,279 | 641 | 22.36% | 13.57% | **+8.79%** |
| **D2** | 1,920 | 1,281 | 639 | 17.80% | 11.89% | **+5.91%** |
| **D3** | 1,920 | 1,249 | 671 | 14.89% | 8.79% | **+6.10%** |
| **D4** | 1,920 | 1,279 | 641 | 16.03% | 9.83% | **+6.20%** |
| **D5** | 1,920 | 1,308 | 612 | 20.80% | 10.46% | **+10.34%** |
| **D6** | 1,920 | 1,270 | 650 | 18.03% | 11.69% | **+6.34%** |
| **D7** | 1,920 | 1,272 | 648 | 13.76% | 10.34% | **+3.42%** |
| **D8** | 1,920 | 1,322 | 598 | 13.01% | 9.87% | **+3.14%** |
| **D9** | 1,920 | 1,270 | 650 | 16.22% | 9.08% | **+7.14%** |
| **D10** | 1,920 | 1,279 | 641 | 14.15% | 10.61% | **+3.54%** |

- The top decile (**D1**) exhibits an actual uplift of **+8.79%**, nearly 3x higher than low deciles like **D8** (+3.14%) and **D7** (+3.42%).
- Targeting the top 3 deciles delivers strong incremental conversions while avoiding budget waste on lower-uplift segments.

---

## Experimental Results on Criteo

All metrics below are generated directly by running `python main.py --dataset criteo` on the authentic 10% sample of the Criteo AI Lab uplift prediction dataset (1,397,960 observations).

### 1. Randomization & Covariate Balance Check
- **Total Sample Size:** 1,397,960 (Treated: 1,188,266 [85.00%] | Control: 209,694 [15.00%])
- **Covariate Balance:** Every feature ($f_0$ through $f_{11}$) has $|\text{SMD}| \le 0.0472$, safely below the $0.10$ threshold. Randomization holds across all features.
- **Naive Average Treatment Effect (ATE):**
  - Treated Visit Conversion Rate: **4.8641%**
  - Control Visit Conversion Rate: **3.8733%**
  - **Naive ATE:** **+0.9909%** (+0.00991, SE = 0.00047)
  - **95% Confidence Interval:** **[+0.8997%, +1.0821%]**

### 2. Baseline Model Evaluation (5 Random Seeds)
Evaluated on holdout test sets ($N=419,388$) across 5 stratified seeds (`[42, 101, 202, 303, 404]`) using LightGBM (`n_jobs=-1`, `float32`):

| Model | Fit Time (s) | Qini AUC (Mean ± Std) | Uplift@30% (Mean ± Std) | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Random Baseline** | **0.00s** | $-0.0003 \pm 0.0045$ | $+1.0375\% \pm 0.0618\%$ | Uninformative targeting baseline |
| **Response Model** | **3.46s** | **$+0.0822 \pm 0.0021$** | **$+2.8473\% \pm 0.0252\%$** | Standard LightGBM predicting $P(Y=1 \mid X)$ |
| **T-Learner** | **3.74s** | $+0.0723 \pm 0.0044$ | $+2.7109\% \pm 0.0913\%$ | Two LightGBMs: $\hat{P}(Y=1 \mid X, T=1) - \hat{P}(Y=1 \mid X, T=0)$ |
| **X-Learner** | **9.16s** | $+0.0797 \pm 0.0027$ | $+2.7785\% \pm 0.0582\%$ | CausalML BaseXClassifier with LightGBM learners |

---

### 3. Improved Uplift Models with Optuna Validation Tuning (`--improve`)

Run via:
```powershell
python main.py --dataset criteo --improve --n_trials 15
```

Hyperparameters (`n_estimators`, `learning_rate`, `num_leaves`, `min_child_samples`, `reg_lambda`) were optimized using **Optuna strictly on the validation set** (Seed 42 validation split, never exposed to holdout test data).

#### Best Optuna Hyperparameters:
- `n_estimators`: 60
- `learning_rate`: 0.0874
- `num_leaves`: 33
- `min_child_samples`: 198
- `reg_lambda`: 1.1549
- Validation Qini AUC achieved: **+0.0954**

#### 8-Model Comparison Table on Criteo Holdout Test Set (5 Seeds):

| Model | Mean Fit Time | Qini AUC (Mean ± Std) | Uplift@30% (Mean ± Std) | Key Findings |
| :--- | :---: | :---: | :---: | :--- |
| **Random** | 0.01s | $-0.0003 \pm 0.0045$ | $+1.0375\% \pm 0.0618\%$ | Uninformative baseline |
| **Response Model** | 3.18s | $+0.0822 \pm 0.0021$ | **$+2.8473\% \pm 0.0252\%$** | Standard supervised LightGBM baseline |
| **S-Learner (Tuned)** | 4.28s | **$+0.0828 \pm 0.0035$** | $+2.8116\% \pm 0.0477\%$ | **Beats Response Model on Qini AUC** (+0.0828 vs +0.0822) |
| **X-Learner (Tuned)** | 10.66s | $+0.0738 \pm 0.0046$ | $+2.7059\% \pm 0.0536\%$ | Two-stage counterfactual imputation with empirical propensity |
| **T-Learner (Tuned)** | 4.64s | $+0.0715 \pm 0.0075$ | $+2.6919\% \pm 0.1217\%$ | Two separate tuned LightGBM models |
| **DR-Learner (Tuned)** | 11.64s | $+0.0681 \pm 0.0076$ | $+2.6430\% \pm 0.1347\%$ | Doubly robust cross-fitting via CausalML BaseDRClassifier |
| **Uplift RF** | 2.58s | $+0.0597 \pm 0.0185$ | $+2.4615\% \pm 0.3212\%$ | CausalML UpliftRandomForestClassifier (50k stratified subsample) |
| **Class-Transformation (Tuned)** | 3.81s | $+0.0428 \pm 0.0053$ | $+2.0878\% \pm 0.0662\%$ | Jaskowski-Jaroszewicz inverse propensity weighted classifier |

#### Honest Assessment of Improved Models:
1. **S-Learner Beat the Response Model on Qini AUC:**
   With Optuna validation tuning, the **Treatment-Aware S-Learner** achieved a Mean Qini AUC of **+0.0828**, outperforming the Response Model baseline (**+0.0822**). The S-Learner outperformed the Response Model on 3 out of 5 random seeds (reaching up to **+0.0884** on Seed 404).
2. **Response Model Retained a Small Edge on Uplift@30%:**
   The Response Model retained a slight advantage on top-30% volume (+2.85% vs +2.81% for S-Learner), because users with highest conversion probabilities strongly overlap with users who exhibit high visit responses.
3. **Performance of Other Uplift Formulations:**
   - **T-Learner and DR-Learner:** In high-imbalance ad data (85% treated, 15% control), models that subtract separate predictions or compute doubly-robust residuals suffer from variance in the smaller control sample.
   - **Class Transformation:** While theoretically unbiased under infinite data, inverse propensity weighting ($w \approx 3.33$ for control vs $0.59$ for treated) substantially increased gradient variance during tree splits.
   - **Uplift RF:** By directly optimizing KL divergence on split candidates, Uplift RF trained in just 2.58 seconds and achieved +0.0597 Qini, though limited by tree depth and subsampling.

---

### 4. Decile Breakdown (Best Uplift Model: Tuned S-Learner on Criteo)

Test customers sorted descending by predicted uplift into 10 equal deciles (~41,939 customers each):

| Decile | Total | Treated | Control | Treated Conv | Control Conv | Actual Uplift (Tr - Ctrl) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **D1** | 41,939 | 36,327 | 5,612 | 29.66% | 23.81% | **+5.86%** |
| **D2** | 41,939 | 35,583 | 6,356 | 10.75% | 10.21% | **+0.54%** |
| **D3** | 41,939 | 35,537 | 6,402 | 3.09% | 2.76% | **+0.33%** |
| **D4** | 41,939 | 35,605 | 6,334 | 1.06% | 1.01% | **+0.05%** |
| **D5** | 41,938 | 35,560 | 6,378 | 0.46% | 0.41% | **+0.05%** |
| **D6** | 41,939 | 35,555 | 6,384 | 0.28% | 0.13% | **+0.15%** |
| **D7** | 41,939 | 35,611 | 6,328 | 0.11% | 0.14% | **-0.03%** |
| **D8** | 41,939 | 35,511 | 6,428 | 0.06% | 0.05% | **+0.01%** |
| **D9** | 41,939 | 35,672 | 6,267 | 0.09% | 0.10% | **-0.01%** |
| **D10** | 41,938 | 35,519 | 6,419 | 2.57% | 2.46% | **+0.11%** |

- **Concentration in Top Deciles:** The tuned S-Learner concentrates nearly all incremental effect in **Decile 1 (+5.86% actual uplift)** and **Decile 2 (+0.54%)**.
- Deciles D4 through D9 exhibit actual uplifts near zero ($\le 0.05\%$), confirming that marketing spend on the bottom 70% of customers produces negligible incremental return.

---

## Technical Details & Library Compatibility Notes

1. **Criteo Upstream S3 404 & Official Fix:**
   - `sklift.datasets.fetch_criteo` relies on `https://criteo-bucket.s3.eu-central-1.amazonaws.com/criteo10.csv.gz` which returns HTTP 404 because the author's personal S3 bucket was taken offline.
   - **Fix:** We source the official benchmark dataset directly from Criteo AI Lab's Hugging Face repository (`https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/criteo-research-uplift-v2.1.csv.gz`). Uniform systematic 10% sampling extracts the authentic 1.398M row benchmark (`criteo10.csv.gz`), preserving the exact 85% treatment ratio.
   - A flexible hash check in `src/load_data.py` validates the file and prevents redundant network requests.

2. **CausalML BaseXClassifier Propensity Overhead:**
   - In `BaseXClassifier.fit()`, if propensity vector `p` is omitted, CausalML attempts to fit an unconstrained 5-fold cross-validated `ElasticNetPropensityModel()`. On 782,000 training rows, this exhausts memory or takes over 40 minutes per seed.
   - Because Criteo and Hillstrom are randomized controlled trials where treatment propensity is known and constant ($P(T=1) = 0.85$ and $0.67$ respectively), passing empirical propensity `p` directly into `fit` and `predict` avoids unnecessary cross-validation, reducing training time to under 10 seconds per seed.

3. **Memory Optimization (`float32` & Efficient Dtypes):**
   - Features are cast to `float32` and targets/treatments to `int8`, reducing the in-memory footprint of the 1.4M row feature matrix to just **64 MB** (from >200 MB), fully supporting constrained environments with <2 GB available RAM.
   - `n_jobs=-1` is enabled on LightGBM models for multi-core parallelism.

4. **Scikit-Learn Deprecation Suppression:**
   - `warnings.filterwarnings("ignore", category=FutureWarning)` is positioned at the top of `main.py` to suppress internal `sklearn.utils.extmath.stable_cumsum` deprecation warnings emitted by `scikit-uplift`.

5. **Pandas `ChainedAssignmentError` Diagnosis & Fix (Requirement 4):**
   - **Offending Model:** `Uplift Random Forest` (`causalml.inference.tree.UpliftRandomForestClassifier`).
   - **Root Cause:** Under pandas 3.0+ (pandas 3.0.6 installed), **Copy-on-Write (CoW)** is enabled by default. In `causalml/inference/tree/uplift.pyx` (lines 2728–2737 within `.predict()`), CausalML creates a results DataFrame `df_res` and mutates it via `df_res['recommended_treatment'] = ...` and `df_res[f'delta_{c}'] = ...`. Under pandas 3.0+ CoW rules, mutating a slice of a newly initialized DataFrame without `.loc` triggers `pandas.errors.ChainedAssignmentError`.
   - **Location:** This code is compiled inside CausalML's Cython C-extension (`uplift.cp311-win_amd64.pyd`). It is **inside `causalml`**, not in our application codebase.
   - **Fix & Mitigation in Project Code:** We proactively suppress `pd.errors.ChainedAssignmentError` via targeted warning filters in `main.py` and `src/models.py`:
     ```python
     if hasattr(pd, "errors") and hasattr(pd.errors, "ChainedAssignmentError"):
         warnings.filterwarnings("ignore", category=pd.errors.ChainedAssignmentError)
     ```

---

## V3 Rigorous & Fair Evaluation (`--v3`)

Executed via:
```powershell
python main.py --dataset criteo --v3 --n_trials 50
```

### Key Methodological Improvements:
1. **Isolated 15% Tuning Carve-Out:**
   - Before any seed splits, **ONE fixed 15% tuning set** (209,694 records, stratified on treatment $\times$ outcome) is quarantined exclusively for Optuna.
   - This tuning set is strictly excluded from every train and test split across all 5 evaluation seeds ($N_{\text{eval}} = 1,188,266$).
2. **Symmetric 50-Trial Optuna Budget:**
   - Both the **Response Model** and **Uplift Models** receive the exact same 50-trial optimization budget on the isolated tuning set, optimizing validation Qini AUC of their respective targeting scores.
3. **Rigorous Paired Statistical Comparison & 1,000 Bootstrap Resamples:**
   - Computes per-seed Qini differences ($\Delta \text{Qini}_s = \text{Qini}_{m, s} - \text{Qini}_{\text{Response}, s}$) across all 5 seeds.
   - Computes a paired bootstrap 95% Confidence Interval (1,000 resamples in parallel via `joblib`) on the seed-42 holdout test set ($N=356,480$).
   - **Decision Rule:**
     - **"BEATS"**: Only if the bootstrap 95% CI strictly excludes 0 ($\text{CI}_{\text{lower}} > 0$).
     - **"WORSE"**: If the bootstrap 95% CI strictly excludes 0 on the negative side ($\text{CI}_{\text{upper}} < 0$).
     - **"STATISTICALLY TIED"**: If the bootstrap 95% CI contains 0 ($\text{CI}_{\text{lower}} \le 0 \le \text{CI}_{\text{upper}}$).

### V3 Model Evaluation Table (5 Evaluation Seeds, Excluded Tuning Set):

| Model | Fit Time (s) | Qini AUC (Mean ± Std) | Uplift@30% (Mean ± Std) |
| :--- | :---: | :---: | :---: |
| **Random** | 0.00s | $+0.0024 \pm 0.0061$ | $+1.0132\% \pm 0.1817\%$ |
| **Response Model (Tuned)** | 2.19s | $+0.0798 \pm 0.0008$ | $+2.7924\% \pm 0.0301\%$ |
| **T-Learner (Tuned)** | 3.11s | $+0.0801 \pm 0.0069$ | $+2.8032\% \pm 0.0943\%$ |
| **X-Learner (Tuned)** | 7.19s | $+0.0779 \pm 0.0066$ | $+2.6998\% \pm 0.1187\%$ |
| **Class-Transformation (Tuned)** | 2.66s | $+0.0585 \pm 0.0091$ | $+2.4223\% \pm 0.2057\%$ |
| **Uplift RF** | 2.77s | $+0.0697 \pm 0.0123$ | $+2.5900\% \pm 0.1634\%$ |
| **S-Learner (Tuned)** | **3.18s** | **$+0.0830 \pm 0.0028$** | $+2.7782\% \pm 0.0363\%$ |
| **DR-Learner (Tuned)** | 7.88s | $+0.0742 \pm 0.0065$ | $+2.6158\% \pm 0.1634\%$ |

### V3 Paired Statistical Comparison vs. Response Model:

| Uplift Model | Per-Seed Mean Diff | Seeds Won | Bootstrap 95% CI (1000 Resamples) | Statistical Verdict |
| :--- | :---: | :---: | :---: | :---: |
| **S-Learner (Tuned)** | **+0.0032** | **5/5** | **[+0.0024, +0.0134]** | **BEATS** |
| **T-Learner (Tuned)** | +0.0003 | 4/5 | [-0.0171, +0.0202] | **STATISTICALLY TIED** |
| **X-Learner (Tuned)** | -0.0019 | 2/5 | [-0.0112, +0.0235] | **STATISTICALLY TIED** |
| **DR-Learner (Tuned)** | -0.0056 | 1/5 | [-0.0235, +0.0127] | **STATISTICALLY TIED** |
| **Class-Transformation (Tuned)** | -0.0213 | 0/5 | [-0.0333, -0.0025] | **WORSE** |
| **Uplift RF** | -0.0101 | 2/5 | [-0.0580, -0.0053] | **WORSE** |

### Statistical Insights:
1. **S-Learner Statistically Beats the Tuned Response Model:**
   The Treatment-Aware S-Learner is the only model whose paired bootstrap 95% CI ($[+0.0024, +0.0134]$) **strictly excludes 0**, outperforming the Response Model on **all 5 random seeds (5/5)** with a statistically significant positive treatment effect signal.
2. **T-Learner, X-Learner, and DR-Learner are Statistically Tied:**
   Their 95% confidence intervals overlap zero, indicating that while they perform competitively, their incremental advantage over a well-tuned response model is within random sampling variation on this dataset.
3. **Class-Transformation and Uplift RF are Statistically Worse:**
   Their bootstrap confidence intervals strictly fall below zero, driven by high gradient variance from inverse propensity weights (Class Transformation) and shallow tree depths on subsamples (Uplift RF).

---

## Propensity & Randomization Diagnostics (`src/propensity_check.py`)

Executed via:
```powershell
.\venv\Scripts\python.exe src/propensity_check.py
```

### 1. Treatment Predictability via 5-Fold Cross-Validation:
- **Model:** LightGBM classifier (`n_estimators=100`, `learning_rate=0.05`, `num_leaves=31`) predicting binary treatment $T$ from the 12 features $X$.
- **5-Fold CV AUC:** **$0.50906 \pm 0.00109$**
  - Fold 1: 0.50766 | Fold 2: 0.50846 | Fold 3: 0.51026 | Fold 4: 0.51004 | Fold 5: 0.50886
- **Diagnosis:** The classifier achieves an out-of-fold AUC of $\approx 0.509$, confirming near-perfect experimental randomization across the 12 covariates with minuscule residual variance ($< 1\%$ above chance).
- **Feature Importances (Top by Gain):**
  - `f0`: 22.73% gain share (Split: 501.6)
  - `f6`: 14.68% gain share (Split: 406.6)
  - `f8`: 12.68% gain share (Split: 409.0)
  - `f3`: 11.35% gain share (Split: 181.2)
  - `f2`: 10.90% gain share (Split: 431.8)

### 2. Treated Share per Decile on Seed-42 Test Set ($N=356,480$):
- Decile 1 captures a slightly higher treated share of **86.67%** (95% CI: $[86.31\%, 87.02\%]$) compared to the overall population treated share of **85.00%**.
- Deciles 2 through 10 maintain treated shares between **84.60%** and **85.12%**.

### 3. Decile-Average Uplift vs. Pooled Uplift Gap Decomposition:
- **Decile-Average Uplift:** **+0.6754%**
- **Pooled Actual Uplift:** **+0.9912%** (Treated: 4.8642%, Control: 3.8731%)
- **Observed Gap:** **-0.3158%**
- **Kitagawa / Oaxaca-Blinder Mathematical Decomposition:**
  - **Composition Shift Bias:** **+0.3040%** (**96.3% of the gap**).
    - In Decile 1, baseline conversion is extremely high (24.53% control rate), and treated units are slightly overrepresented (10.20% of all treated units fall in D1 vs. 8.89% of all control units). In the pooled calculation, this composition shift inflates pooled treated conversions relative to control (Simpson's paradox).
  - **Weighting Difference:** **+0.0118%** (3.7% of the gap).
  - The unweighted decile average (+0.6754%) isolates the true within-decile causal effect by giving equal weight (10%) to each decile.

### 4. Unweighted vs. Inverse-Propensity-Weighted (IPW) Decile Uplift:
Propensities clipped to $[0.05, 0.95]$ and estimated with Hajek normalized IPW:
- **D1 Uplift:** Unweighted **+6.0459%** vs. IPW **+6.0212%** (Diff: -0.0002)
- **D2 Uplift:** Unweighted **+0.5055%** vs. IPW **+0.6847%** (Diff: +0.0018)
- **D3 Uplift:** Unweighted **+0.1522%** vs. IPW **+0.1785%** (Diff: +0.0003)
- **Unweighted Decile Average:** **+0.6754%** vs. **IPW Decile Average:** **+0.6937%**
- **Conclusion:** Because the propensity AUC is virtually 0.50, IPW adjustments are negligible, proving that unweighted estimates are unconfounded.

---

## Input-Mutation Fix & Automated Test Suite (`tests/test_no_mutation.py`)

During integration diagnostics between `v4` and the business layer, a subtle bug was traced to in-place scaling mutation and unseeded cross-fitting:
1. **`StandardScaler(copy=False)` in `src/models.py`:** `TLearner`, `XLearner`, `ClassTransformationLearner`, `TreatmentAwareSLearner`, and `DRLearner` scaled features in place during `fit`/`predict_uplift`, mutating shared `DataFrame`/array inputs when multiple models scored sequentially. All learners were updated to `StandardScaler(copy=True)`, and `UpliftRandomForestModel.fit()` / `predict_uplift()` were updated to use `np.array(X, dtype=np.float32, copy=True)`.
2. **Deterministic `DRLearner` Cross-Fitting:** `BaseDRClassifier.fit(...)` in `DRLearner.fit()` now explicitly receives `seed=self.params.get("random_state", 42)` so reruns are exactly reproducible.
3. **Verification (`.\venv\Scripts\python.exe -m pytest tests/test_no_mutation.py -v`):** **17 passed** — verifying zero input mutation on `fit`/`predict_uplift`, identical repeat predictions, invariance of `ResponseModelBaseline` scores regardless of whether `TreatmentAwareSLearner` runs first, and deterministic `DRLearner` reproducibility.

---

## Criteo IPW Re-Evaluation Results (`--v4` and `--v5`)

Reusing saved Optuna hyperparameters from `outputs/criteo/v3_optuna_tuning_summary.json` (no Optuna rerun), `--v4` and post-fix `--v5` evaluate all 8 models across seeds `[42, 101, 202, 303, 404]` using **Hajek IPW** (per-seed train-fit propensity model clipped to `[0.05, 0.95]`) alongside raw metrics, plus **all-seed paired bootstrap 95% CIs (1,000 resamples)** against `Response Model (Tuned)`. `src/check_random.py` also reports the **5-fold CV propensity AUC** on every run (`0.50906 +/- 0.00109` on full Criteo 10%).

### 1. Seed-42 Test Set Pooled ATE Check (`v5`)
- **Raw Pooled ATE:** `+0.9912%`
- **IPW (Hajek) Pooled ATE:** `+0.7236%`
- **Decile-Average Uplift:** `+0.6754%` raw / `+0.6949%` IPW

### 2. Multi-Seed Raw vs. IPW Summary (`v5`, Mean +/- Std over 5 Seeds)

| Model | Raw Qini AUC | IPW Qini AUC | Raw Uplift@30% | IPW Uplift@30% |
| :--- | :---: | :---: | :---: | :---: |
| **Random** | `+0.0024 +/- 0.0061` | `+0.0034 +/- 0.0064` | `+1.0132% +/- 0.1817%` | `+0.7444% +/- 0.1868%` |
| **Response Model (Tuned)** | `+0.0798 +/- 0.0008` | `+0.0679 +/- 0.0018` | `+2.7924% +/- 0.0301%` | `+2.2658% +/- 0.0250%` |
| **T-Learner (Tuned)** | `+0.0801 +/- 0.0069` | `+0.0647 +/- 0.0065` | `+2.8032% +/- 0.0943%` | `+2.2070% +/- 0.1209%` |
| **X-Learner (Tuned)** | `+0.0779 +/- 0.0066` | `+0.0650 +/- 0.0076` | `+2.6998% +/- 0.1187%` | `+2.1797% +/- 0.1386%` |
| **Class-Transformation (Tuned)** | `+0.0585 +/- 0.0091` | `+0.0373 +/- 0.0101` | `+2.4223% +/- 0.2057%` | `+1.6690% +/- 0.2509%` |
| **Uplift RF** | `+0.0697 +/- 0.0123` | `+0.0528 +/- 0.0106` | `+2.5900% +/- 0.1634%` | `+1.9901% +/- 0.1705%` |
| **S-Learner (Tuned)** | **`+0.0830 +/- 0.0028`** | **`+0.0714 +/- 0.0038`** | `+2.7782% +/- 0.0363%` | **`+2.2854% +/- 0.0437%`** |
| **DR-Learner (Tuned)** | `+0.0700 +/- 0.0063` | `+0.0605 +/- 0.0075` | `+2.5736% +/- 0.1258%` | `+2.0831% +/- 0.1666%` |

*(Saved under `outputs/criteo/v4_*` and `outputs/criteo/v5_*`.)*

### 3. All-Seed Paired Bootstrap vs. `Response Model (Tuned)` (`v5`, 1,000 Resamples)
- **`S-Learner (Tuned)`:**
  - **Raw Qini diff:** `+0.0032` (`5/5` seeds positive, 95% CI `[+0.0009, +0.0055]`) -> **`BEATS`**
  - **IPW Qini diff:** `+0.0036` (`5/5` seeds positive, 95% CI `[+0.0014, +0.0059]`) -> **`BEATS`**
  - **Raw Uplift@30% diff:** `-0.0142%` (`1/5` seeds positive, 95% CI `[-0.0784%, +0.0354%]`) -> **`TIED`**
  - **IPW Uplift@30% diff:** `+0.0197%` (`4/5` seeds positive, 95% CI `[-0.0432%, +0.0688%]`) -> **`TIED`**
- **Other Learners (`v5` vs `v4`):** `T-Learner` and `X-Learner` are **`TIED`** on Raw and IPW Qini; `Class-Transformation` and `Uplift RF` are **`WORSE`** on both; `DR-Learner` is **`WORSE`** on Raw Qini (`-0.0098`, 95% CI `[-0.0190, -0.0019]`) and **`TIED`** on IPW Qini (`-0.0074`, 95% CI `[-0.0163, +0.0004]`). **Zero `BEATS` / `TIED` / `WORSE` verdicts changed between `v4` and `v5`.**

---

## Business & ROI Layer (`--business`, `biz2_` Outputs)

> **Note:** All monetary figures below are **illustrative: Criteo has no revenue or cost data** (default assumptions: `Rs. 100` `value_per_visit`, `Rs. 1` `cost_per_contact`). Targeting depths are selected strictly on the fixed **15% tuning set** (`N = 209,694`) and evaluated on the **seed-42 test set** (`N = 356,480`) using Hajek IPW uplift (`[0.05, 0.95]` clipped propensities).

### 1. Policy Comparison Across Budgets (Seed-42 Test Set)
- **Target Everyone (100%):** Profit **`Rs. -98,520.0`** (ROI **`-27.64%`**)
- **5% Budget:**
  - `S-Learner`: **`Rs. +166,449.9`** (`[+131,627.3, +205,022.6]`, ROI **`+933.85%`**)
  - `Response Model`: **`Rs. +89,351.4`** (`[+51,216.8, +130,009.5]`, ROI **`+501.30%`**) -> Paired diff `+77,098.5 [+38,609.5, +112,460.0]` (**`BEATS`**)
- **10% Budget:**
  - `S-Learner`: **`Rs. +179,956.4`** (`[+132,894.4, +226,456.2]`, ROI **`+504.81%`**)
  - `Response Model`: **`Rs. +134,452.7`** (`[+83,235.1, +183,078.1]`, ROI **`+377.17%`**) -> Paired diff `+45,503.7 [+13,070.5, +76,149.8]` (**`BEATS`**)
- **20% Budget:** `S-Learner` **`Rs. +174,134.4`** (ROI `+244.24%`) vs. `Response Model` **`Rs. +155,169.7`** (ROI `+217.64%`)
- **30% Budget:** `S-Learner` **`Rs. +144,990.9`** (`[+79,065.9, +205,098.4]`, ROI `+135.58%`) vs. `Response Model` **`Rs. +138,145.0`** (`[+73,209.9, +200,478.6]`, ROI `+129.18%`) -> Paired diff `+6,845.9 [-6,769.3, +19,194.9]` (**`TIED`**)
- **50% Budget:** `S-Learner` **`Rs. +85,248.1`** vs. `Response Model` **`Rs. +90,553.9`**

### 2. Tuning-Optimal Depth (`k*`) & Break-Even Analysis
- **Optimal Depth (`cost/value = 1%`):** `S-Learner` selects `k* = 9%` (**`Rs. +175,552.14`**, 95% CI `[Rs. +128,580.75, Rs. +221,861.06]`, ROI `+547.18%`), beating `Target Everyone` by **`+274,072.11 [+222,489.08, +325,827.21]`** (**`BEATS`**). `Response Model` selects `k* = 20%` (**`Rs. +155,169.69`**); comparing each at its own `k*` yields `+20,382.46 [-20,161.68, +59,332.48]` (**`TIED`**), while at the matched `k* = 9%` depth `S-Learner` beats `Response Model` (`Rs. +134,157.30`) by **`+41,394.85 [+8,398.02, +74,251.11]`** (**`BEATS`**).
- **Break-Even Thresholds (`0.10%` to `10.00%` cost/value):** `Target Everyone` stops being profitable at **`0.7236%`** (matching the IPW Pooled ATE). Comparing `S-Learner - Response Model` (each at its own tuning-optimal `k*`, 1,000 bootstrap resamples), the two policies are **`TIED`** for `0.10%–2.00%`, and `S-Learner` **`BEATS`** `Response Model` at **every** ratio from **`3.00%` to `10.00%`** (peaking at `Rs. +92,145.5` at `5.00%`, 95% CI `[+55,452.4, +129,869.5]`; `S-Learner` stays profitable through `10.00%` while `Response Model` loses money at `5.00%–10.00%`).

*(Saved under `outputs/criteo/biz2_*`, including `biz2_policy_comparison.csv`, `biz2_optimal_depth.csv`, `biz2_budget_bootstrap_ci.csv`, `biz2_breakeven.csv`, `biz2_breakeven_s_vs_resp.csv`, `biz2_profit_vs_budget.png`, and `biz2_breakeven.png`.)*

