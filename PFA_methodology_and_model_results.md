# PFA Methodology And Model Results

This document summarizes the full workflow implemented in `PFA.ipynb`, `data_cleaning_code.py`, and `predictive_modeling_code.py`, and reports the latest saved model results from the `model_outputs/` folder.

## 1. Project Goal

The project has three predictive objectives built from the jobs dataset:

1. Predict salary for job postings with salary information.
2. Classify the job role from posting attributes.
3. Forecast weekly job demand over time.

## 2. Dataset Overview

- Raw dataset file: `data_jobs.csv`
- Cleaned dataset file: `cleaned_data_jobs.csv`
- Raw dataset shape: `785,741 rows x 17 columns`
- Cleaned dataset shape: `618,255 rows x 43 columns`
- Exact duplicate rows in raw data: `101`
- Exact duplicate rows after cleaning: `0`
- Rows with usable annual salary for salary modeling: `25,929`
- Distinct job-role classes in cleaned data: `10`
- Weekly demand series used for forecasting: `50` weekly points from `2023-01-01` to `2023-12-10`

## 3. End-To-End Workflow

### Step 1. Load And Inspect The Raw Data

The notebook starts by loading `data_jobs.csv` with pandas and inspecting:

- shape and columns
- missing values
- duplicate rows
- salary-rate values
- date parsing behavior
- sample rows with missing country, location, or title

It also generates a profiling report:

- `jobs_data_profile.html`

### Step 2. Clean The Data

The cleaning pipeline is implemented in `data_cleaning_code.py`. Main operations:

1. Normalize the base schema.
   - Parse `job_posted_date`
   - Convert `salary_year_avg` and `salary_hour_avg` to numeric
   - Standardize string columns

2. Fill or infer missing values.
   - Fill `job_title` from `job_title_short`
   - Fill `job_location` from `search_location`
   - Infer `job_country` from the last token in `search_location`
   - Fill sparse categoricals such as `company_name`, `job_via`, and `job_schedule_type`

3. Repair salary information.
   - Infer missing `salary_rate`
   - Convert hourly salary to annual salary when needed
   - Convert annual salary to hourly salary when needed
   - Remove salary outliers and inconsistent salary pairs

4. Normalize skill information.
   - Parse serialized skill lists
   - Merge aliases such as `aws -> amazon web services`, `gcp -> google cloud`, `py -> python`
   - Remove duplicated and noisy skill tokens

5. Create engineered features.
   - `job_schedule_primary`
   - normalized skill list and `skills_count`
   - binary flags such as remote, no-degree mention, health insurance
   - title seniority features such as `is_senior`, `is_junior`, `is_manager`, `seniority_score`
   - calendar features from posting date
   - common-skill flags such as Python, SQL, Excel, Tableau, Power BI

6. Remove duplicates and export the cleaned dataset.
   - Output file: `cleaned_data_jobs.csv`

### Step 3. Exploratory Visualizations

The notebook then builds visual summaries from the cleaned data:

- `fig1_job_roles.png`
- `fig2_top_countries.png`
- `fig3_remote_schedule.png`
- `fig4_salary_by_role.png`
- `fig5_monthly_trend.png`
- `fig6_top_skills.png`

### Step 4. Shared Modeling Preparation

Before training the models, `predictive_modeling_code.py` prepares a shared modeling dataframe:

1. Reload `cleaned_data_jobs.csv`
2. Enforce required columns and default values
3. Rebuild salary fields if one of annual/hourly values is missing
4. Create date-based features:
   - month
   - year
   - quarter
   - weekday
   - ISO week
   - weekend flag
   - Q4 flag
   - days since epoch
5. Create binary posting flags:
   - work from home
   - no degree mention
   - health insurance
6. Rebuild `skills_count` if needed
7. Group rare countries into broader categories for modeling

## 4. Modeling Methodology

### Objective 1. Salary Prediction

Goal: predict `salary_year_avg`.

Preparation used by the salary model:

- keep only rows with valid salary
- clip the training target at the 95th percentile to reduce extreme-value influence
- use `log1p` / `expm1` target transformation
- create top-skill indicator columns
- create interaction features between remote work, skill count, and job title groups

Feature families used:

- text features from `job_title` with TF-IDF
- target encoding for high-cardinality columns such as title, company, and location
- one-hot encoding for standard categoricals
- scaled numeric and engineered features

Models evaluated:

- `MedianBaseline`
- `GradientBoostingRegressor`
- `LGBMRegressor`

Tuning:

- Bayesian optimization used for `GradientBoostingRegressor` and `LGBMRegressor`

### Objective 2. Job Role Classification

Goal: predict `job_title_short`.

Preparation used by the role model:

- keep only classes with at least 2 samples
- because the class imbalance ratio is about `13.69`, oversampling is activated
- because the full dataset is large, the code caps the classification sample at `60,000` rows for training efficiency

Feature families used:

- TF-IDF on raw job title text
- target encoding for company
- grouped categoricals
- scaled numeric and engineered features
- binary indicators for top skills

Models evaluated:

- `MostFrequentBaseline`
- `LogisticRegression`
- `LGBMClassifier`

Tuning:

- Bayesian optimization used for `LogisticRegression` and `LGBMClassifier`

### Objective 3. Weekly Job Demand Forecasting

Goal: forecast weekly posting counts.

Preparation used by the demand model:

- sort rows by `job_posted_date`
- resample to weekly frequency (`W-SUN`)
- remove the last 3 weeks before modeling
- build lag features, rolling averages, exponential moving averages, and calendar features
- evaluate with time-series cross-validation

Models evaluated:

- `NaiveLastWeek`
- `Ridge`
- `RandomForestRegressor`
- `GradientBoostingRegressor`
- `HoltWinters`
- `ARIMA(1,1,1)`
- `ARIMA(2,1,1)`
- `SARIMA(1,1,1)`
- `SARIMA(2,1,1)`
- `Prophet`

Tuning:

- Bayesian optimization used for `GradientBoostingRegressor`

## 5. Metric Definitions

### Classification Metrics

- `Accuracy`: proportion of correctly classified examples.
- `Precision`: among predicted labels, how many are correct.
- `Recall` (`Rappel`): among true labels, how many are correctly found.
- `F1-weighted`: weighted harmonic mean of precision and recall across classes.
- `F1-macro`: arithmetic mean of class-level F1 scores, useful when classes are imbalanced.

### Regression And Forecasting Metrics

- `MAE` (Mean Absolute Error): average absolute prediction error.
- `MSE` (Mean Squared Error): average squared prediction error.
- `RMSE` (Root Mean Squared Error): square root of MSE.
- `R²`: proportion of variance explained by the model. Higher is better. Negative values mean the model performs worse than a simple baseline.
- `MAPE` (Mean Absolute Percentage Error): average percentage prediction error.

Notes:

- `MSE` is not written directly in the saved CSV files, so it is derived here as `RMSE²`.
- Accuracy, precision, recall, and F1 do not apply to salary regression and demand forecasting.
- MAE, MSE, RMSE, R², and MAPE do not apply to multiclass classification in this report.

## 6. Best Current Models

Based on `model_outputs/model_summary.csv`, the current best models are:

| Objective | Best Model | Main Result |
| --------- | ---------- | ----------- |
| Salary prediction | `GradientBoostingRegressor` | `R² = 0.4197`, `MAE = 25,819.60`, `RMSE = 37,208.72` |
| Job role classification | `LogisticRegression` | `Accuracy = 0.8753`, `Recall = 0.8753`, `F1-weighted = 0.8767` |
| Weekly demand forecasting | `NaiveLastWeek` | `MAE = 962.47`, `RMSE = 1,148.84`, `MAPE = 8.50%` |

## 7. Detailed Results For Every Model

### 7.1 Salary Prediction Models

Cross-validated mean results:

| model                     | bayes | mae_fmt   | mse_fmt          | rmse_fmt  | r2_fmt | mape_fmt |
| ------------------------- | ----- | --------- | ---------------- | --------- | ------ | -------- |
| GradientBoostingRegressor | Yes   | 25,819.60 | 1,384,488,921.31 | 37,208.72 | 0.4197 | 25.48%   |
| LGBMRegressor             | Yes   | 25,863.17 | 1,385,654,868.26 | 37,224.39 | 0.4192 | 25.54%   |
| MedianBaseline            | No    | 37,243.45 | 2,403,791,062.64 | 49,028.47 | -0.0077 | 40.86%  |

Interpretation:

- `GradientBoostingRegressor` is the best salary model.
- `LGBMRegressor` is very close, but slightly worse on MAE, RMSE, R², and MAPE.
- `MedianBaseline` is much weaker and confirms the boosted models are learning useful signal.

### 7.2 Job Role Classification Models

Cross-validated mean results:

| model                | bayes | accuracy_fmt | precision_fmt | recall_fmt | f1_weighted_fmt | f1_macro_fmt |
| -------------------- | ----- | ------------ | ------------- | ---------- | --------------- | ------------ |
| LogisticRegression   | Yes   | 0.8753       | 0.8791        | 0.8753     | 0.8767          | 0.8120       |
| LGBMClassifier       | Yes   | 0.8248       | 0.8238        | 0.8248     | 0.8239          | 0.7272       |
| MostFrequentBaseline | No    | 0.0682       | 0.0046        | 0.0682     | 0.0087          | 0.0128       |

Interpretation:

- `LogisticRegression` is the best classifier.
- `LGBMClassifier` is clearly better than the baseline, but noticeably below logistic regression.
- `F1-macro = 0.8120` for logistic regression shows the model remains strong even with class imbalance.

### 7.3 Weekly Job Demand Forecasting Models

Cross-validated mean results:

| model                     | family       | bayes | mae_fmt   | mse_fmt           | rmse_fmt   | r2_fmt     | mape_fmt |
| ------------------------- | ------------ | ----- | --------- | ----------------- | ---------- | ---------- | -------- |
| NaiveLastWeek             | ml           | No    | 962.47    | 1,319,842.00      | 1,148.84   | -0.6639    | 8.50%    |
| GradientBoostingRegressor | ml           | Yes   | 1,252.41  | 2,311,922.37      | 1,520.50   | -1.8657    | 10.48%   |
| RandomForestRegressor     | ml           | No    | 1,611.15  | 3,355,302.65      | 1,831.75   | -6.7584    | 13.83%   |
| HoltWinters               | holt_winters | No    | 2,028.65  | 6,352,554.75      | 2,520.43   | -4.3859    | 18.01%   |
| Ridge                     | ml           | No    | 2,538.69  | 8,471,848.39      | 2,910.64   | -28.8446   | 21.66%   |
| ARIMA(2,1,1)              | arima        | No    | 2,803.96  | 11,039,273.79     | 3,322.54   | -9.4096    | 27.35%   |
| ARIMA(1,1,1)              | arima        | No    | 3,002.32  | 11,727,026.67     | 3,424.47   | -12.4576   | 33.85%   |
| SARIMA(2,1,1)             | sarima       | No    | 4,127.53  | 24,660,288.46     | 4,965.91   | -19.4713   | 62.08%   |
| SARIMA(1,1,1)             | sarima       | No    | 6,120.19  | 56,161,247.06     | 7,494.08   | -34.3765   | 50.73%   |
| Prophet                   | prophet      | No    | 84,801.83 | 13,187,796,506.21 | 114,838.13 | -18407.0560 | 1724.31% |

Interpretation:

- `NaiveLastWeek` is the best current demand forecaster.
- The more complex models do not beat the naive baseline on this dataset.
- The strongly negative `R²` values show that weekly demand is the hardest objective in the current pipeline.

## 8. Output Files Produced By The Modeling Pipeline

Main summary files:

- `model_outputs/model_summary.csv`
- `model_outputs/model_cv_results_summary.csv`

Salary outputs:

- `model_outputs/salary/salary_model_comparison.csv`
- `model_outputs/salary/salary_cv_results_table.csv`
- `model_outputs/salary/salary_best_predictions.csv`
- `model_outputs/salary/salary_feature_importances.csv`
- `model_outputs/salary/salary_best_model.joblib`
- `model_outputs/salary/salary_actual_vs_predicted.png`

Role outputs:

- `model_outputs/role/role_model_comparison.csv`
- `model_outputs/role/role_cv_results_table.csv`
- `model_outputs/role/role_best_predictions.csv`
- `model_outputs/role/role_feature_importances.csv`
- `model_outputs/role/role_confusion_matrix.csv`
- `model_outputs/role/role_best_model.joblib`
- `model_outputs/role/role_f1_comparison.png`

Demand outputs:

- `model_outputs/demand/demand_model_comparison.csv`
- `model_outputs/demand/demand_cv_results_table.csv`
- `model_outputs/demand/demand_test_predictions.csv`
- `model_outputs/demand/demand_future_forecast.csv`
- `model_outputs/demand/demand_feature_importances.csv`
- `model_outputs/demand/demand_best_model.joblib`
- `model_outputs/demand/demand_forecast_plot.png`

## 9. Final Takeaways

1. The cleaning pipeline substantially enriches the raw dataset and removes duplicate or unreliable records.
2. The strongest current predictive result is job role classification with `87.53%` accuracy.
3. Salary prediction is usable but still moderate, with `R² ≈ 0.42`.
4. Weekly demand forecasting is currently weak, because even the best advanced models do not outperform the naive last-week baseline.
5. For presentation, the strongest story is:
   - solid data cleaning and feature engineering
   - strong role classification
   - moderate salary prediction
   - demand forecasting remains an improvement opportunity
