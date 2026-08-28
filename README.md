# 📱 Predicting Smartphone Addiction

Binary classification model that predicts whether a person is addicted to their smartphone, based on behavioral and lifestyle data (screen time, social media/gaming usage, sleep, notifications, stress, etc.).

Built for the Kaggle **Playground Series — Season 6, Episode 8** competition.

**Final result: 5-fold CV AUC = 0.9634 (std 0.0005)** using CatBoost with engineered interaction features.

![CV AUC Scores](images/cv_auc_scores.png)

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Feature Engineering](#feature-engineering)
- [Modeling](#modeling)
- [Results](#results)
- [Project Structure](#project-structure)
- [How to Run](#how-to-run)
- [Key Takeaways](#key-takeaways)
- [Possible Improvements](#possible-improvements)

---

## Overview

Smartphone addiction is framed here as a binary classification problem: given a set of self-reported digital-habit and lifestyle features, predict `addicted_label` (0 = not addicted, 1 = addicted). The pipeline covers:

1. Exploratory data analysis (distributions, missingness, correlations)
2. Missingness-vs-target analysis (checking whether missing values are informative)
3. Domain-driven feature engineering (ratios, interactions, polynomial terms)
4. Gradient-boosted tree model (CatBoost) trained with 5-fold stratified cross-validation
5. Out-of-fold evaluation and averaged test-set predictions for submission

## Dataset

| | Train | Test |
|---|---|---|
| Rows | 691,369 | 296,302 |
| Columns | 14 (incl. target) | 13 |

**Target distribution** (`addicted_label`): ~71% addicted (1), ~29% not addicted (0) — a moderately imbalanced target handled via AUC-based evaluation and stratified folds.

**Features:**

| Feature | Type | Description |
|---|---|---|
| `age` | numeric | Respondent age |
| `daily_screen_time_hours` | numeric | Average daily screen time |
| `social_media_hours` | numeric | Daily social media usage |
| `gaming_hours` | numeric | Daily gaming time |
| `work_study_hours` | numeric | Daily work/study screen time |
| `sleep_hours` | numeric | Average sleep duration |
| `notifications_per_day` | numeric | Number of notifications received |
| `app_opens_per_day` | numeric | Number of app opens |
| `weekend_screen_time` | numeric | Screen time on weekends |
| `gender` | categorical | Male / Female / Other |
| `stress_level` | categorical | Low / Medium / High |
| `academic_work_impact` | categorical | Whether usage impacts academic/work performance |

All numeric features have meaningful missingness (4%–19% missing per column), addressed by CatBoost's native handling of missing values and by treating missing categoricals as an explicit `"Missing"` category.

## Exploratory Data Analysis

**Missingness is essentially non-informative.** For every feature, the addiction rate among rows with a missing value is nearly identical to the rate among rows with the value present (differences are all under ~0.5 percentage points). This rules out "missing-as-signal" and confirms the missingness is closer to random than a leak.

**Screen time dominates the signal.** Correlation of each numeric feature with the target:

![Feature correlation with target](images/feature_correlation.png)

`daily_screen_time_hours` (r = 0.61), `weekend_screen_time` (r = 0.59) and `social_media_hours` (r = 0.53) are by far the strongest linear predictors. `work_study_hours` and `gaming_hours` show weak-to-moderate correlation, while `notifications_per_day`, `app_opens_per_day`, `sleep_hours`, and `age` are close to uncorrelated on their own.

**The relationship is highly non-linear.** Binning `daily_screen_time_hours` into deciles and looking at the addiction rate per bin reveals a sharp S-curve rather than a straight line — addiction rate goes from ~27% in the lowest usage decile to essentially 100% in the highest:

![Screen time vs addiction rate](images/screentime_vs_addiction.png)

This non-linearity is exactly what a gradient-boosted tree model is built to capture, and it motivated adding polynomial/interaction terms so a simpler model could also exploit it.

**Categorical features carry little independent signal** — addiction rate by `gender`, `stress_level`, and `academic_work_impact` barely deviates from the overall base rate (~70–72% across all groups). They were still kept in the model since tree-based boosting can still extract small, conditional gains from them.

**No leakage from row order.** Grouping by `id` in blocks of 10k/50k shows the addiction rate is stable (~70–71%) across the whole dataset, ruling out drift or an id-based leak.

## Feature Engineering

On top of the raw features, a set of domain-motivated engineered features was added (`add_features()` in the notebook):

- **Screen-time features**: `total_screen_time`, `screen_time_gap` (weekend − weekday), `screen_time_ratio` (weekend / weekday)
- **Digital activity aggregates**: `total_digital_activity` (social + gaming + work/study), `leisure_hours` (social + gaming), `social_gaming_ratio`
- **Interaction terms**: `screen_x_social`, `screen_x_gaming`, `screen_x_weekend`, `weekend_x_social`, `social_x_gaming`
- **Non-linear/polynomial terms**: squared versions of `daily_screen_time_hours`, `weekend_screen_time`, `social_media_hours`, `gaming_hours`
- **Activity-intensity ratios**: `social_per_screen`, `gaming_per_screen`, `work_per_screen` (share of total screen time each activity accounts for)

Pairwise correlations among the raw numeric features were checked to understand redundancy before engineering (e.g. `daily_screen_time_hours` × `weekend_screen_time` = 0.80, while most cross-activity pairs like `social_media_hours` × `gaming_hours` are near-zero), confirming that screen-time-based interactions were the most promising direction.

## Modeling

**Algorithm:** [CatBoost](https://catboost.ai/) `CatBoostClassifier`, chosen for its native handling of missing values and categorical features (no manual encoding needed).

**Key configuration:**

```python
CatBoostClassifier(
    iterations=4000,
    learning_rate=0.03,
    depth=8,
    loss_function="Logloss",
    eval_metric="AUC",
    cat_features=["gender", "stress_level", "academic_work_impact"],
    l2_leaf_reg=5,
    random_strength=1,
    early_stopping_rounds=200,
)
```

**Validation strategy:** 5-fold `StratifiedKFold` (`shuffle=True`, `random_state=42`) to preserve the class balance in every fold. Each fold trains an independent model with early stopping on its own validation split; test-set predictions are averaged across all 5 fold models.

## Results

| Fold | Validation AUC |
|---|---|
| 1 | 0.962680 |
| 2 | 0.963293 |
| 3 | 0.963496 |
| 4 | 0.964254 |
| 5 | 0.963230 |
| **Mean** | **0.963390** |
| **Std** | **0.000509** |
| **Out-of-fold AUC** | **0.963389** |

The very low standard deviation across folds (0.0005) indicates a stable, well-generalizing model rather than one fold getting lucky. Out-of-fold AUC matches the mean fold AUC almost exactly, confirming no leakage between folds.

Final submission predictions are the average of the 5 fold models' probabilities on the held-out test set.

## Project Structure

```
.
├── README.md
├── requirements.txt
├── notebooks/
│   └── smartphone_addiction_catboost.ipynb   # full EDA + modeling notebook
└── images/
    ├── feature_correlation.png
    ├── screentime_vs_addiction.png
    └── cv_auc_scores.png
```

## How to Run

```bash
git clone https://github.com/<your-username>/smartphone-addiction-prediction.git
cd smartphone-addiction-prediction
pip install -r requirements.txt
```

Then open `notebooks/smartphone_addiction_catboost.ipynb` in Jupyter. The notebook downloads the competition data automatically via `kagglehub` (requires a Kaggle account/API token) and runs the full EDA → feature engineering → CatBoost CV → submission pipeline end to end.

## Key Takeaways

- **Screen time is the strongest single predictor**, and its relationship to addiction is a sharp S-curve, not linear — daily screen time alone separates low-risk from high-risk users almost perfectly at the extremes.
- **Missingness is not informative** here, so imputation strategy matters less than usual; CatBoost's native NaN handling was sufficient.
- **Interaction and ratio features** between screen-time and activity-type features gave the model more explicit signal to work with on top of what boosting can already learn implicitly from raw features.
- **CatBoost + native categorical handling** avoided the need for manual encoding while still cross-validating consistently around 0.963 AUC.

## Possible Improvements

- Hyperparameter tuning (Optuna/Bayesian search) over `depth`, `learning_rate`, `l2_leaf_reg`
- Ensembling CatBoost with LightGBM/XGBoost for a small blending gain
- SHAP-based feature importance to prune low-value engineered features
- Target encoding of categoricals as an alternative to CatBoost's built-in handling, for comparison
- Threshold/calibration analysis if a hard 0/1 prediction (vs. probability) is required downstream

---

*Built on the Kaggle Playground Series S6E8 dataset. This project is for educational/competition purposes and does not constitute a validated clinical or psychological measure of smartphone addiction.*
