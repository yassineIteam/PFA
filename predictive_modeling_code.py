"""Train and compare the three predictive objectives for the jobs project.

The script expects `cleaned_data_jobs.csv` to exist in the project root. It
runs salary regression, role classification, and weekly demand forecasting,
then writes per-objective artifacts plus an overall cross-validated summary to
`model_outputs/`.
"""

import ast
import importlib
import json
import os
import subprocess
import sys
import warnings
from collections import Counter
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

PROJECT_ROOT = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
VENV_PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"

required_modules = {
    "sklearn": "scikit-learn",
    "joblib": "joblib",
    "skopt": "scikit-optimize",
    "statsmodels": "statsmodels",
    "prophet": "prophet",
    "category_encoders": "category_encoders",
    "lightgbm": "lightgbm",
    "imblearn": "imbalanced-learn",
}
missing_packages = []
for module_name, package_name in required_modules.items():
    try:
        importlib.import_module(module_name)
    except ImportError:
        missing_packages.append(package_name)

if missing_packages:
    if VENV_PYTHON.exists() and Path(sys.executable).resolve() != VENV_PYTHON.resolve():
        if __name__ == "__main__":
            raise SystemExit(
                subprocess.call(
                    [str(VENV_PYTHON), str(PROJECT_ROOT / "predictive_modeling_code.py"), *sys.argv[1:]]
                )
            )
        missing_str = ", ".join(missing_packages)
        raise ImportError(
            f"Missing packages for {sys.executable}: {missing_str}. "
            f"Run this module with {VENV_PYTHON}."
        )
    subprocess.check_call([sys.executable, "-m", "pip", "install", *missing_packages])

import matplotlib

try:
    get_ipython
except NameError:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from IPython.display import display
except ImportError:
    def display(obj):
        print(obj)

from category_encoders import TargetEncoder
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from joblib import dump
from lightgbm import LGBMClassifier, LGBMRegressor
from prophet import Prophet
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, TimeSeriesSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from skopt import BayesSearchCV
from skopt.space import Categorical, Integer, Real
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
OUTPUT_ROOT = PROJECT_ROOT / "model_outputs"
OUTPUT_ROOT.mkdir(exist_ok=True)
SALARY_MIN = 15_000
SALARY_MAX = 800_000
TOP_SKILLS = 75
FORECAST_HORIZON = 8
SALARY_BAYES_ITER = 8
ROLE_BAYES_ITER = 8
DEMAND_BAYES_ITER = 10
ROLE_MAX_ROWS = 60_000
SALARY_TUNE_ROWS = 25_000
ROLE_TUNE_ROWS = 20_000
PERMUTATION_SAMPLE_ROWS = 4_000
MODEL_DUMP_COMPRESS = 3
MIN_DEMAND_MODEL_ROWS = 30


def parse_skills(value):
    """Parse a serialized skills list into normalized unique tokens."""
    if not isinstance(value, str) or value.strip() in {"", "[]", "nan"}:
        return []
    try:
        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return []
    if not isinstance(parsed, list):
        return []

    cleaned = []
    seen = set()
    for item in parsed:
        skill = str(item).strip().lower()
        if skill and skill not in seen:
            cleaned.append(skill)
            seen.add(skill)
    return cleaned


def to_binary(series):
    """Convert truthy text and boolean-like values into 0/1 integers."""
    return (
        series.fillna(False)
        .map(lambda value: str(value).strip().lower() in {"1", "true", "yes"})
        .astype(int)
    )


def group_top_categories(series, top_n):
    """Keep the most common categories and map the rest to `Other`."""
    filled = series.fillna("Unknown").astype(str).str.strip()
    top_values = filled.value_counts().head(top_n).index
    return filled.where(filled.isin(top_values), "Other")


def choose_top_skills(series, top_n=50):
    """Return the most frequent normalized skills from a serialized skills column."""
    counter = Counter()
    for value in series:
        counter.update(parse_skills(value))
    return [skill for skill, _count in counter.most_common(top_n)]


def sanitize_name(value):
    """Build a file-safe and column-safe slug from arbitrary text."""
    return "".join(ch if ch.isalnum() else "_" for ch in value.lower()).strip("_")


def add_skill_columns(df, top_skills):
    """Expand top skills into binary indicator columns."""
    working = df.copy()
    skill_sets = working["job_skills"].map(lambda value: set(parse_skills(value)))
    created_columns = []
    for idx, skill in enumerate(top_skills, start=1):
        column_name = f"skill_{idx:02d}_{sanitize_name(skill)}"
        working[column_name] = skill_sets.map(lambda values, s=skill: int(s in values))
        created_columns.append(column_name)
    return working, created_columns


def add_salary_interaction_columns(df, title_values):
    """Add remote/title and skills/title interaction features for salary models."""
    working = df.copy()
    interaction_columns = []
    title_indicator_cache = {}
    for title in title_values:
        slug = sanitize_name(title)
        indicator = (working["job_title_short"] == title).astype(int)
        title_indicator_cache[title] = indicator

        remote_col = f"remote_x_{slug}"
        skills_col = f"skills_x_{slug}"
        working[remote_col] = working["job_work_from_home_flag"] * indicator
        working[skills_col] = working["skills_count"] * indicator
        interaction_columns.extend([remote_col, skills_col])

    return working, interaction_columns


def make_one_hot_encoder():
    """Create a version-compatible sparse one-hot encoder."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=True)


class CrossFoldTargetEncoder(BaseEstimator, TransformerMixin):
    """Leakage-aware target encoding for regression via out-of-fold fitting."""

    def __init__(
        self,
        cols=None,
        n_splits=5,
        smoothing=10,
        min_samples_leaf=20,
        shuffle=True,
        random_state=RANDOM_STATE,
    ):
        self.cols = cols
        self.n_splits = n_splits
        self.smoothing = smoothing
        self.min_samples_leaf = min_samples_leaf
        self.shuffle = shuffle
        self.random_state = random_state

    def _ensure_frame(self, X):
        if isinstance(X, pd.DataFrame):
            frame = X.copy()
        else:
            frame = pd.DataFrame(X, columns=self.cols)
        if self.cols is not None:
            frame = frame[list(self.cols)].copy()
        return frame.reset_index(drop=True)

    def _build_encoder(self):
        return TargetEncoder(
            cols=self.cols_,
            smoothing=self.smoothing,
            min_samples_leaf=self.min_samples_leaf,
        )

    def fit(self, X, y):
        X_frame = self._ensure_frame(X)
        y_series = pd.Series(y).reset_index(drop=True)
        self.cols_ = list(X_frame.columns)
        self.encoder_ = self._build_encoder().fit(X_frame, y_series)
        return self

    def fit_transform(self, X, y):
        X_frame = self._ensure_frame(X)
        y_series = pd.Series(y).reset_index(drop=True)
        self.cols_ = list(X_frame.columns)

        if len(X_frame) < self.n_splits:
            self.encoder_ = self._build_encoder().fit(X_frame, y_series)
            return self.encoder_.transform(X_frame)[self.cols_]

        splitter = KFold(
            n_splits=self.n_splits,
            shuffle=self.shuffle,
            random_state=self.random_state,
        )
        encoded = pd.DataFrame(index=X_frame.index, columns=self.cols_, dtype=float)

        for train_idx, valid_idx in splitter.split(X_frame, y_series):
            encoder = self._build_encoder().fit(
                X_frame.iloc[train_idx],
                y_series.iloc[train_idx],
            )
            fold_encoded = encoder.transform(X_frame.iloc[valid_idx])[self.cols_]
            encoded.iloc[valid_idx] = fold_encoded.to_numpy()

        self.encoder_ = self._build_encoder().fit(X_frame, y_series)
        return encoded

    def transform(self, X):
        X_frame = self._ensure_frame(X)
        return self.encoder_.transform(X_frame)[self.cols_]

    def get_feature_names_out(self, input_features=None):
        if hasattr(self, "cols_"):
            return np.asarray(self.cols_, dtype=object)
        if self.cols is not None:
            return np.asarray(self.cols, dtype=object)
        if input_features is None:
            return np.asarray([], dtype=object)
        return np.asarray(input_features, dtype=object)


class MultiClassTargetEncoder(BaseEstimator, TransformerMixin):
    """One-vs-rest target encoding for multiclass classification features."""

    def __init__(self, cols=None, smoothing=10, min_samples_leaf=20):
        self.cols = cols
        self.smoothing = smoothing
        self.min_samples_leaf = min_samples_leaf

    def _ensure_frame(self, X):
        if isinstance(X, pd.DataFrame):
            frame = X.copy()
        else:
            frame = pd.DataFrame(X, columns=self.cols)
        if self.cols is not None:
            frame = frame[list(self.cols)].copy()
        return frame.reset_index(drop=True)

    def _build_encoder(self):
        return TargetEncoder(
            cols=self.cols_,
            smoothing=self.smoothing,
            min_samples_leaf=self.min_samples_leaf,
        )

    def fit(self, X, y):
        X_frame = self._ensure_frame(X)
        y_series = pd.Series(y).reset_index(drop=True)
        self.cols_ = list(X_frame.columns)
        self.classes_ = sorted(y_series.dropna().unique().tolist())
        self.encoders_ = {}
        self.output_columns_ = []

        for class_value in self.classes_:
            suffix = sanitize_name(str(class_value))
            encoder = self._build_encoder().fit(
                X_frame,
                (y_series == class_value).astype(int),
            )
            self.encoders_[class_value] = encoder
            self.output_columns_.extend(
                [f"{column}_target_{suffix}" for column in self.cols_]
            )
        return self

    def transform(self, X):
        X_frame = self._ensure_frame(X)
        encoded_parts = []
        for class_value in self.classes_:
            suffix = sanitize_name(str(class_value))
            encoded = self.encoders_[class_value].transform(X_frame)[self.cols_].copy()
            encoded.columns = [
                f"{column}_target_{suffix}" for column in encoded.columns
            ]
            encoded_parts.append(encoded)
        return pd.concat(encoded_parts, axis=1)

    def get_feature_names_out(self, input_features=None):
        if hasattr(self, "output_columns_"):
            return np.asarray(self.output_columns_, dtype=object)
        if input_features is None:
            return np.asarray([], dtype=object)
        return np.asarray(input_features, dtype=object)


def safe_mape(y_true, y_pred):
    """Compute MAPE while guarding against division by zero."""
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    denominator = np.where(np.abs(actual) < 1e-9, 1.0, np.abs(actual))
    return float(np.mean(np.abs((actual - predicted) / denominator)) * 100)


def regression_metrics(y_true, y_pred):
    """Return the common regression metrics used across objectives."""
    predicted = np.maximum(np.asarray(y_pred, dtype=float), 0.0)
    return {
        "mae": float(mean_absolute_error(y_true, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, predicted))),
        "r2": float(r2_score(y_true, predicted)),
    }


def classification_metrics(y_true, y_pred):
    """Return the classification metrics used for model selection and reporting."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(
            precision_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
    }


def sample_training_subset(X, y, max_rows, stratify_labels=None):
    """Downsample large training tables for tuning without changing full evaluation."""
    if len(X) <= max_rows:
        return X, y
    X_sample, _, y_sample, _ = train_test_split(
        X,
        y,
        train_size=max_rows,
        stratify=stratify_labels,
        random_state=RANDOM_STATE,
    )
    return X_sample, y_sample


def save_json(path, payload):
    """Persist a small JSON artifact such as best hyperparameters."""
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def safe_dump(model, path):
    """Save a model while tolerating serializer limitations."""
    try:
        dump(model, path, compress=MODEL_DUMP_COMPRESS)
    except Exception as exc:
        print(f"Could not save model to {path.name}: {exc}")


def format_mean_std(mean_value, std_value):
    """Format a cross-validated metric as `mean +/- std`."""
    return f"{mean_value:.4f} +/- {std_value:.4f}"


def append_metric_summary(row, fold_metrics_df, metric_names):
    """Attach mean, std, and display strings for each metric to a result row."""
    for metric_name in metric_names:
        mean_value = float(fold_metrics_df[metric_name].mean())
        std_value = float(fold_metrics_df[metric_name].std(ddof=0))
        row[metric_name] = mean_value
        row[f"{metric_name}_std"] = std_value
        row[f"{metric_name}_summary"] = format_mean_std(mean_value, std_value)
    return row


def build_results_table(objective_name, results, metric_names):
    """Create a compact cross-validated summary table for export and display."""
    available_columns = ["model"]
    if "family" in results.columns:
        available_columns.append("family")
    for column_name in ["tuned_with_bayes", "bayes_best_score"]:
        if column_name in results.columns:
            available_columns.append(column_name)
    available_columns.extend(
        [
            f"{metric_name}_summary"
            for metric_name in metric_names
            if f"{metric_name}_summary" in results.columns
        ]
    )
    table = results[available_columns].copy()
    table.insert(0, "objective", objective_name)
    return table


def fit_bayes_search(
    model_name,
    estimator,
    search_spaces,
    X_train,
    y_train,
    scoring,
    cv,
    n_iter,
    output_dir,
    tune_rows=None,
    stratify_labels=None,
):
    """Tune one estimator with Bayesian optimization and export the search trace."""
    X_tune, y_tune = X_train, y_train
    if tune_rows is not None:
        X_tune, y_tune = sample_training_subset(
            X_train, y_train, tune_rows, stratify_labels=stratify_labels
        )

    search = BayesSearchCV(
        estimator=estimator,
        search_spaces=search_spaces,
        n_iter=n_iter,
        scoring=scoring,
        cv=cv,
        n_jobs=1,
        random_state=RANDOM_STATE,
        refit=False,
        return_train_score=False,
    )
    search.fit(X_tune, y_tune)

    results_df = (
        pd.DataFrame(search.cv_results_)
        .sort_values("rank_test_score")
        .reset_index(drop=True)
    )
    slug = sanitize_name(model_name)
    results_df.to_csv(output_dir / f"{slug}_bayes_search.csv", index=False)
    save_json(output_dir / f"{slug}_best_params.json", search.best_params_)
    return search.best_params_, float(search.best_score_)


def evaluate_regression_cv(estimator, X, y, splitter, y_eval=None):
    """Run fold-by-fold regression evaluation and return OOF predictions."""
    fold_rows = []
    oof_predictions = pd.Series(index=y.index, dtype=float)
    last_fold_export = None
    if y_eval is None:
        y_eval = y

    for fold_number, (train_idx, valid_idx) in enumerate(splitter.split(X, y), start=1):
        fitted_estimator = clone(estimator)
        X_train = X.iloc[train_idx]
        X_valid = X.iloc[valid_idx]
        y_train = y.iloc[train_idx]
        y_valid_eval = y_eval.iloc[valid_idx]

        fitted_estimator.fit(X_train, y_train)
        predictions = np.maximum(
            np.asarray(fitted_estimator.predict(X_valid), dtype=float), 0.0
        )
        metrics = regression_metrics(y_valid_eval, predictions)
        metrics["mape"] = safe_mape(y_valid_eval, predictions)
        metrics["fold"] = fold_number
        fold_rows.append(metrics)
        oof_predictions.iloc[valid_idx] = predictions
        last_fold_export = pd.DataFrame(
            {
                "index": y_valid_eval.index,
                "actual": y_valid_eval.to_numpy(),
                "predicted": predictions,
            }
        )

    return pd.DataFrame(fold_rows), oof_predictions, last_fold_export


def evaluate_classification_cv(estimator, X, y, splitter):
    """Run fold-by-fold classification evaluation and return OOF predictions."""
    fold_rows = []
    oof_predictions = pd.Series(index=y.index, dtype=int)
    last_fold_export = None

    for fold_number, (train_idx, valid_idx) in enumerate(splitter.split(X, y), start=1):
        fitted_estimator = clone(estimator)
        X_train = X.iloc[train_idx]
        X_valid = X.iloc[valid_idx]
        y_train = y.iloc[train_idx]
        y_valid = y.iloc[valid_idx]

        fitted_estimator.fit(X_train, y_train)
        predictions = np.asarray(fitted_estimator.predict(X_valid), dtype=int)
        metrics = classification_metrics(y_valid, predictions)
        metrics["fold"] = fold_number
        fold_rows.append(metrics)
        oof_predictions.iloc[valid_idx] = predictions
        last_fold_export = pd.DataFrame(
            {
                "index": y_valid.index,
                "actual": y_valid.to_numpy(),
                "predicted": predictions,
            }
        )

    return pd.DataFrame(fold_rows), oof_predictions, last_fold_export


def choose_season_length(n_points):
    """Choose a seasonal length based on the amount of weekly history available."""
    if n_points >= 60:
        return 52
    if n_points >= 52:
        return 26
    if n_points >= 26:
        return 13
    return None


def prepare_model_df():
    """Load the cleaned dataset and enforce the schema expected by all models."""
    cleaned_path = PROJECT_ROOT / "cleaned_data_jobs.csv"
    if cleaned_path.exists():
        df = pd.read_csv(cleaned_path).copy()
    elif "df" in globals():
        df = globals()["df"].copy()
    else:
        raise FileNotFoundError(
            "Run the cleaning section first or make sure cleaned_data_jobs.csv exists."
        )

    default_columns = {
        "job_title": "Unknown",
        "job_title_short": "Unknown",
        "job_country": "Unknown",
        "job_location": "Unknown",
        "search_location": "Unknown",
        "company_name": "Unknown",
        "job_via": "Unknown",
        "job_skills": "[]",
        "job_schedule_type": "Unknown",
        "job_work_from_home": False,
        "job_no_degree_mention": False,
        "job_health_insurance": False,
        "job_skills_normalized": "[]",
    }
    for column_name, default_value in default_columns.items():
        if column_name not in df.columns:
            df[column_name] = default_value

    df["job_posted_date"] = pd.to_datetime(df.get("job_posted_date"), errors="coerce")
    df["salary_year_avg"] = pd.to_numeric(df.get("salary_year_avg"), errors="coerce")
    df["salary_hour_avg"] = pd.to_numeric(df.get("salary_hour_avg"), errors="coerce")

    hours_per_year = 2080
    mask_hour_to_year = df["salary_year_avg"].isna() & df["salary_hour_avg"].notna()
    mask_year_to_hour = df["salary_hour_avg"].isna() & df["salary_year_avg"].notna()
    df.loc[mask_hour_to_year, "salary_year_avg"] = (
        df.loc[mask_hour_to_year, "salary_hour_avg"] * hours_per_year
    )
    df.loc[mask_year_to_hour, "salary_hour_avg"] = (
        df.loc[mask_year_to_hour, "salary_year_avg"] / hours_per_year
    )

    df["job_schedule_type"] = df["job_schedule_type"].fillna("Unknown").astype(str)
    if "job_schedule_primary" not in df.columns:
        df["job_schedule_primary"] = (
            df["job_schedule_type"].str.split(" and ").str[0].str.strip()
        )
    df["job_schedule_primary"] = df["job_schedule_primary"].fillna("Unknown").astype(str)

    df["job_title_short"] = df["job_title_short"].fillna("Unknown").astype(str)
    df["job_title"] = df["job_title"].fillna(df["job_title_short"]).fillna("Unknown").astype(str)
    inferred_country = (
        df["search_location"]
        .fillna("Unknown")
        .astype(str)
        .str.split(",")
        .str[-1]
        .str.strip()
    )
    df["job_country"] = df["job_country"].fillna(inferred_country).fillna("Unknown").astype(str)
    df["job_location"] = df["job_location"].fillna(df["search_location"]).fillna("Unknown").astype(str)
    df["company_name"] = df["company_name"].fillna("Unknown").astype(str)
    df["job_via"] = df["job_via"].fillna("Unknown").astype(str)
    df["job_skills_normalized"] = df["job_skills_normalized"].fillna("[]").astype(str)
    df["job_skills"] = (
        df["job_skills_normalized"]
        .where(df["job_skills_normalized"].ne("[]"), df["job_skills"].fillna("[]").astype(str))
        .astype(str)
    )

    df["job_work_from_home_flag"] = to_binary(df["job_work_from_home"])
    df["job_no_degree_mention_flag"] = to_binary(df["job_no_degree_mention"])
    df["job_health_insurance_flag"] = to_binary(df["job_health_insurance"])
    df["is_remote_friendly"] = to_binary(df["job_work_from_home"])
    df["job_posted_month"] = df["job_posted_date"].dt.month.fillna(0).astype(int)
    df["job_posted_year"] = df["job_posted_date"].dt.year.fillna(0).astype(int)
    df["job_posted_quarter"] = df["job_posted_date"].dt.quarter.fillna(0).astype(int)
    df["job_posted_weekday"] = df["job_posted_date"].dt.weekday.fillna(-1).astype(int)
    df["job_posted_week"] = (
        df["job_posted_date"].dt.isocalendar().week.fillna(0).astype(int)
    )
    df["is_weekend_post"] = (df["job_posted_weekday"] >= 5).astype(int)
    df["is_q4_post"] = (df["job_posted_quarter"] == 4).astype(int)
    df["days_since_epoch"] = (
        (df["job_posted_date"] - pd.Timestamp("2020-01-01")).dt.days.fillna(-1).astype(int)
    )

    if "skills_count" in df.columns:
        df["skills_count"] = (
            pd.to_numeric(df["skills_count"], errors="coerce").fillna(0).astype(int)
        )
    else:
        df["skills_count"] = df["job_skills"].map(lambda value: len(parse_skills(value)))

    binary_feature_defaults = {
        "is_senior": 0,
        "is_junior": 0,
        "is_manager": 0,
        "seniority_score": 0,
        "title_word_count": 0,
        "has_any_skill": 0,
        "has_python": 0,
        "has_sql": 0,
        "has_excel": 0,
        "has_tableau": 0,
        "has_power_bi": 0,
        "is_usa": 0,
    }
    for column_name, default_value in binary_feature_defaults.items():
        if column_name not in df.columns:
            df[column_name] = default_value
        df[column_name] = pd.to_numeric(df[column_name], errors="coerce").fillna(default_value).astype(int)

    df["job_country_grouped"] = group_top_categories(df["job_country"], top_n=20)
    return df


def get_estimator_for_importance(estimator):
    """Unwrap meta-estimators so feature importance is computed on the fitted core model."""
    if hasattr(estimator, "regressor_"):
        estimator = estimator.regressor_
    elif hasattr(estimator, "regressor"):
        estimator = estimator.regressor
    return estimator


def export_feature_importance(estimator, output_path, X_reference, y_reference=None):
    """Export feature importance using native importances, coefficients, or permutation."""
    estimator = get_estimator_for_importance(estimator)
    model = estimator.named_steps.get("model") if hasattr(estimator, "named_steps") else estimator

    feature_names = None
    if hasattr(estimator, "named_steps"):
        if "svd" in estimator.named_steps:
            n_components = estimator.named_steps["svd"].n_components
            feature_names = [f"svd_component_{idx + 1:03d}" for idx in range(int(n_components))]
        elif "preprocessor" in estimator.named_steps:
            try:
                feature_names = estimator.named_steps["preprocessor"].get_feature_names_out().tolist()
            except Exception:
                feature_names = None
        elif "poly" in estimator.named_steps:
            try:
                feature_names = estimator.named_steps["poly"].get_feature_names_out(
                    X_reference.columns
                ).tolist()
            except Exception:
                feature_names = None

    if feature_names is None and X_reference is not None:
        feature_names = list(X_reference.columns)

    if hasattr(model, "feature_importances_") and feature_names is not None:
        importance_values = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_") and feature_names is not None:
        coef_array = np.asarray(model.coef_, dtype=float)
        if coef_array.ndim == 1:
            importance_values = np.abs(coef_array)
        else:
            importance_values = np.mean(np.abs(coef_array), axis=0)
    elif X_reference is not None and y_reference is not None:
        sample_X = X_reference.iloc[:PERMUTATION_SAMPLE_ROWS]
        sample_y = y_reference.iloc[:PERMUTATION_SAMPLE_ROWS]
        perm = permutation_importance(
            estimator,
            sample_X,
            sample_y,
            n_repeats=5,
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
        feature_names = list(sample_X.columns)
        importance_values = np.asarray(perm.importances_mean, dtype=float)
    else:
        pd.DataFrame(
            [{"feature": "not_available", "importance": np.nan, "note": "Feature importance is unavailable for this model family."}]
        ).to_csv(output_path, index=False)
        return

    importance_df = pd.DataFrame(
        {
            "feature": feature_names[: len(importance_values)],
            "importance": importance_values[: len(feature_names)],
        }
    ).sort_values("importance", ascending=False)
    importance_df.to_csv(output_path, index=False)


def run_salary_modeling(base_df):
    """Train and compare salary regression models with cross-validated evaluation."""
    salary_df = base_df[
        base_df["salary_year_avg"].notna()
        & base_df["salary_year_avg"].between(SALARY_MIN, SALARY_MAX)
    ].copy()
    if salary_df.empty:
        raise ValueError("No valid salary rows are available for salary prediction.")

    salary_df["salary_band"] = pd.qcut(
        salary_df["salary_year_avg"],
        q=10,
        labels=False,
        duplicates="drop",
    ).astype(float)
    p95 = salary_df["salary_year_avg"].quantile(0.95)
    salary_df["salary_train_target"] = salary_df["salary_year_avg"].clip(upper=p95)

    # Expand skill and title interactions before preprocessing.
    top_skills = choose_top_skills(salary_df["job_skills"], top_n=TOP_SKILLS)
    salary_df, skill_columns = add_skill_columns(salary_df, top_skills)
    title_values = sorted(salary_df["job_title_short"].dropna().unique().tolist())
    salary_df, interaction_columns = add_salary_interaction_columns(salary_df, title_values)

    high_card_columns = ["job_title", "company_name", "job_location"]
    categorical_columns = ["job_title_short", "job_country_grouped", "job_schedule_primary"]
    numeric_columns = [
        "job_work_from_home_flag",
        "is_remote_friendly",
        "job_no_degree_mention_flag",
        "job_health_insurance_flag",
        "job_posted_year",
        "job_posted_month",
        "job_posted_quarter",
        "job_posted_weekday",
        "job_posted_week",
        "is_weekend_post",
        "is_q4_post",
        "skills_count",
        "is_senior",
        "is_junior",
        "is_manager",
        "seniority_score",
        "title_word_count",
        "has_any_skill",
        "is_usa",
        "days_since_epoch",
        "has_python",
        "has_sql",
        "has_excel",
        "has_tableau",
        "has_power_bi",
        "salary_band",
        *skill_columns,
        *interaction_columns,
    ]
    feature_columns = high_card_columns + categorical_columns + numeric_columns
    X = salary_df[feature_columns].copy()
    y = salary_df["salary_train_target"].copy()
    y_eval = salary_df["salary_year_avg"].copy()

    # Combine text, leakage-safe target encoding, standard categoricals, and numeric signals.
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "title_tfidf",
                TfidfVectorizer(
                    max_features=2000,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
                "job_title",
            ),
            (
                "target_encoded",
                CrossFoldTargetEncoder(
                    cols=high_card_columns,
                    n_splits=5,
                    smoothing=10,
                    min_samples_leaf=20,
                    random_state=RANDOM_STATE,
                ),
                high_card_columns,
            ),
            ("categorical", make_one_hot_encoder(), categorical_columns),
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_columns,
            ),
        ],
        sparse_threshold=0.0,
    )

    def build_salary_estimator(model):
        return TransformedTargetRegressor(
            regressor=Pipeline(
                steps=[
                    ("preprocessor", clone(preprocessor)),
                    ("model", clone(model)),
                ]
            ),
            func=np.log1p,
            inverse_func=np.expm1,
            check_inverse=False,
        )

    model_configs = [
        {
            "name": "MedianBaseline",
            "estimator": build_salary_estimator(DummyRegressor(strategy="median")),
            "search_space": None,
            "scoring": None,
        },
        {
            "name": "GradientBoostingRegressor",
            "estimator": build_salary_estimator(
                GradientBoostingRegressor(
                    n_estimators=500,
                    learning_rate=0.05,
                    max_depth=5,
                    subsample=0.8,
                    random_state=RANDOM_STATE,
                )
            ),
            "search_space": {
                "regressor__model__n_estimators": Integer(300, 650),
                "regressor__model__learning_rate": Real(0.02, 0.08, prior="log-uniform"),
                "regressor__model__max_depth": Integer(3, 6),
                "regressor__model__subsample": Real(0.65, 1.0),
                "regressor__model__min_samples_leaf": Integer(3, 25),
            },
            "scoring": "neg_root_mean_squared_error",
        },
        {
            "name": "LGBMRegressor",
            "estimator": build_salary_estimator(
                LGBMRegressor(
                    n_estimators=500,
                    learning_rate=0.05,
                    max_depth=5,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    num_leaves=31,
                    min_child_samples=20,
                    n_jobs=1,
                    num_threads=1,
                    random_state=RANDOM_STATE,
                    verbosity=-1,
                )
            ),
            "search_space": {
                "regressor__model__n_estimators": Integer(350, 700),
                "regressor__model__learning_rate": Real(0.02, 0.08, prior="log-uniform"),
                "regressor__model__max_depth": Integer(3, 8),
                "regressor__model__subsample": Real(0.65, 1.0),
                "regressor__model__colsample_bytree": Real(0.65, 1.0),
                "regressor__model__num_leaves": Integer(20, 80),
                "regressor__model__min_child_samples": Integer(10, 80),
            },
            "scoring": "neg_root_mean_squared_error",
        },
    ]

    output_dir = OUTPUT_ROOT / "salary"
    output_dir.mkdir(exist_ok=True)
    tune_cv = KFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    eval_cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    result_rows = []
    configured_estimators = {}
    oof_predictions = {}

    # Tune where configured, then score each model with 5-fold cross-validation.
    for config in model_configs:
        estimator = config["estimator"]
        best_params = None
        bayes_best_score = np.nan
        if config["search_space"] is not None:
            best_params, bayes_best_score = fit_bayes_search(
                model_name=config["name"],
                estimator=estimator,
                search_spaces=config["search_space"],
                X_train=X,
                y_train=y,
                scoring=config["scoring"],
                cv=tune_cv,
                n_iter=SALARY_BAYES_ITER,
                output_dir=output_dir,
                tune_rows=SALARY_TUNE_ROWS,
            )
            estimator = clone(estimator).set_params(**best_params)

        fold_metrics_df, predictions, _last_fold = evaluate_regression_cv(
            estimator=estimator,
            X=X,
            y=y,
            splitter=eval_cv,
            y_eval=y_eval,
        )
        fold_metrics_df.to_csv(
            output_dir / f"{sanitize_name(config['name'])}_cv_folds.csv", index=False
        )

        row = {
            "model": config["name"],
            "tuned_with_bayes": bool(config["search_space"] is not None),
            "bayes_best_score": bayes_best_score,
            "best_params": json.dumps(best_params, default=str) if best_params else "",
        }
        row = append_metric_summary(row, fold_metrics_df, ["mae", "rmse", "r2", "mape"])
        result_rows.append(row)
        configured_estimators[config["name"]] = estimator
        oof_predictions[config["name"]] = predictions

    results = (
        pd.DataFrame(result_rows)
        .sort_values(["rmse", "mae"], ascending=[True, True])
        .reset_index(drop=True)
    )
    results_table = build_results_table(
        "salary_prediction",
        results,
        ["mae", "rmse", "r2", "mape"],
    )
    display(results)
    display(results_table)

    # Refit the best model on all available rows for artifact export.
    best_model_name = results.iloc[0]["model"]
    best_estimator = configured_estimators[best_model_name]
    best_estimator.fit(X, y)
    best_predictions = np.maximum(oof_predictions[best_model_name].to_numpy(), 0.0)

    results.to_csv(output_dir / "salary_model_comparison.csv", index=False)
    results_table.to_csv(output_dir / "salary_cv_results_table.csv", index=False)
    safe_dump(best_estimator, output_dir / "salary_best_model.joblib")

    prediction_export = salary_df[["job_title_short", "job_country", "company_name"]].copy()
    prediction_export["actual_salary_year_avg"] = y_eval.to_numpy()
    prediction_export["predicted_salary_year_avg"] = best_predictions
    prediction_export["absolute_error"] = (
        prediction_export["actual_salary_year_avg"]
        - prediction_export["predicted_salary_year_avg"]
    ).abs()
    prediction_export.to_csv(output_dir / "salary_best_predictions.csv", index=False)

    export_feature_importance(
        estimator=best_estimator,
        output_path=output_dir / "salary_feature_importances.csv",
        X_reference=X,
        y_reference=y,
    )

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(
        prediction_export["actual_salary_year_avg"],
        prediction_export["predicted_salary_year_avg"],
        alpha=0.25,
        s=18,
    )
    low = min(
        prediction_export["actual_salary_year_avg"].min(),
        prediction_export["predicted_salary_year_avg"].min(),
    )
    high = max(
        prediction_export["actual_salary_year_avg"].max(),
        prediction_export["predicted_salary_year_avg"].max(),
    )
    ax.plot([low, high], [low, high], color="red", linestyle="--", linewidth=1.2)
    ax.set_title(f"Salary Prediction: {best_model_name}")
    ax.set_xlabel("Actual salary")
    ax.set_ylabel("Predicted salary")
    plt.tight_layout()
    fig.savefig(output_dir / "salary_actual_vs_predicted.png", dpi=160, bbox_inches="tight")
    if "get_ipython" in globals():
        plt.show()
    plt.close(fig)

    summary = {
        "objective": "salary_prediction",
        "best_model": best_model_name,
        "mae": float(results.iloc[0]["mae"]),
        "mae_std": float(results.iloc[0]["mae_std"]),
        "rmse": float(results.iloc[0]["rmse"]),
        "rmse_std": float(results.iloc[0]["rmse_std"]),
        "r2": float(results.iloc[0]["r2"]),
        "r2_std": float(results.iloc[0]["r2_std"]),
    }
    display(pd.DataFrame([summary]))
    print(f"Salary outputs saved to: {output_dir.resolve()}")
    return summary, results_table


def run_role_modeling(base_df):
    """Train and compare multiclass job-role classifiers with imbalance handling."""
    role_df = base_df[base_df["job_title_short"].notna()].copy()
    class_counts = role_df["job_title_short"].value_counts()
    valid_classes = class_counts[class_counts >= 2].index
    role_df = role_df[role_df["job_title_short"].isin(valid_classes)].copy()
    if role_df.empty or role_df["job_title_short"].nunique() < 2:
        raise ValueError("Not enough class diversity is available for role classification.")

    if len(role_df) > ROLE_MAX_ROWS:
        role_df, _ = train_test_split(
            role_df,
            train_size=ROLE_MAX_ROWS,
            stratify=role_df["job_title_short"],
            random_state=RANDOM_STATE,
        )

    top_skills = choose_top_skills(role_df["job_skills"], top_n=TOP_SKILLS)
    role_df, skill_columns = add_skill_columns(role_df, top_skills)

    text_column = "job_title"
    target_encoded_columns = ["company_name"]
    categorical_columns = ["job_country_grouped", "job_schedule_primary"]
    numeric_columns = [
        "job_work_from_home_flag",
        "is_remote_friendly",
        "job_no_degree_mention_flag",
        "job_health_insurance_flag",
        "job_posted_year",
        "job_posted_month",
        "job_posted_quarter",
        "job_posted_weekday",
        "skills_count",
        "is_senior",
        "is_junior",
        "is_manager",
        "seniority_score",
        "has_any_skill",
        "is_usa",
        "title_word_count",
        *skill_columns,
    ]
    feature_columns = [text_column, *target_encoded_columns, *categorical_columns, *numeric_columns]
    X = role_df[feature_columns].copy()

    label_names = sorted(role_df["job_title_short"].astype(str).unique().tolist())
    label_to_id = {label: idx for idx, label in enumerate(label_names)}
    id_to_label = {idx: label for label, idx in label_to_id.items()}
    y = role_df["job_title_short"].map(label_to_id).astype(int)

    class_distribution = role_df["job_title_short"].value_counts()
    imbalance_ratio = class_distribution.max() / class_distribution.min()
    use_oversampling = imbalance_ratio > 10
    print(f"Role imbalance ratio: {imbalance_ratio:.2f}. Oversampling: {use_oversampling}")

    # Mix raw-title text, company target encoding, grouped categoricals, and engineered numerics.
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "title_tfidf",
                TfidfVectorizer(
                    max_features=3000,
                    min_df=2,
                    ngram_range=(1, 2),
                    strip_accents="unicode",
                    sublinear_tf=True,
                ),
                text_column,
            ),
            (
                "company_target",
                MultiClassTargetEncoder(
                    cols=target_encoded_columns,
                    smoothing=10,
                    min_samples_leaf=20,
                ),
                target_encoded_columns,
            ),
            ("categorical", make_one_hot_encoder(), categorical_columns),
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler(with_mean=False)),
                    ]
                ),
                numeric_columns,
            ),
        ],
        sparse_threshold=0.3,
    )

    def build_role_estimator(model, use_svd=False):
        steps = [("preprocessor", clone(preprocessor))]
        if use_oversampling:
            steps.append(("sampler", RandomOverSampler(random_state=RANDOM_STATE)))
        if use_svd:
            steps.append(("svd", TruncatedSVD(n_components=200, random_state=RANDOM_STATE)))
        steps.append(("model", clone(model)))
        if use_oversampling:
            return ImbPipeline(steps=steps)
        return Pipeline(steps=steps)

    model_configs = [
        {
            "name": "MostFrequentBaseline",
            "estimator": build_role_estimator(DummyClassifier(strategy="most_frequent")),
            "search_space": None,
            "scoring": None,
        },
        {
            "name": "LogisticRegression",
            "estimator": build_role_estimator(
                LogisticRegression(
                    solver="saga",
                    max_iter=1200,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                )
            ),
            "search_space": {
                "model__C": Real(1e-3, 20.0, prior="log-uniform"),
                "model__fit_intercept": Categorical([True, False]),
            },
            "scoring": "f1_macro",
        },
        {
            "name": "LGBMClassifier",
            "estimator": build_role_estimator(
                LGBMClassifier(
                    class_weight="balanced",
                    n_estimators=400,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    num_leaves=31,
                    min_child_samples=20,
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                    num_threads=1,
                    verbosity=-1,
                ),
                use_svd=True,
            ),
            "search_space": {
                "model__n_estimators": Integer(250, 550),
                "model__learning_rate": Real(0.02, 0.08, prior="log-uniform"),
                "model__num_leaves": Integer(20, 80),
                "model__max_depth": Integer(3, 10),
                "model__min_child_samples": Integer(10, 80),
                "model__subsample": Real(0.65, 1.0),
                "model__colsample_bytree": Real(0.65, 1.0),
            },
            "scoring": "f1_macro",
        },
        {
            "name": "LinearSVC",
            "estimator": build_role_estimator(
                LinearSVC(
                    C=1.0,
                    class_weight="balanced",
                    max_iter=3000,
                    random_state=RANDOM_STATE,
                )
            ),
            "search_space": {
                "model__C": Real(1e-2, 20.0, prior="log-uniform"),
            },
            "scoring": "f1_macro",
        },
    ]

    output_dir = OUTPUT_ROOT / "role"
    output_dir.mkdir(exist_ok=True)
    tune_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    eval_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    result_rows = []
    configured_estimators = {}
    oof_predictions = {}

    # Tune and evaluate every candidate on macro-F1-oriented cross-validation.
    for config in model_configs:
        estimator = config["estimator"]
        best_params = None
        bayes_best_score = np.nan
        if config["search_space"] is not None:
            best_params, bayes_best_score = fit_bayes_search(
                model_name=config["name"],
                estimator=estimator,
                search_spaces=config["search_space"],
                X_train=X,
                y_train=y,
                scoring=config["scoring"],
                cv=tune_cv,
                n_iter=ROLE_BAYES_ITER,
                output_dir=output_dir,
                tune_rows=ROLE_TUNE_ROWS,
                stratify_labels=y,
            )
            estimator = clone(estimator).set_params(**best_params)

        fold_metrics_df, predictions, _last_fold = evaluate_classification_cv(
            estimator=estimator,
            X=X,
            y=y,
            splitter=eval_cv,
        )
        fold_metrics_df.to_csv(
            output_dir / f"{sanitize_name(config['name'])}_cv_folds.csv", index=False
        )

        row = {
            "model": config["name"],
            "tuned_with_bayes": bool(config["search_space"] is not None),
            "bayes_best_score": bayes_best_score,
            "best_params": json.dumps(best_params, default=str) if best_params else "",
        }
        row = append_metric_summary(
            row,
            fold_metrics_df,
            ["accuracy", "precision_weighted", "recall_weighted", "f1_weighted", "f1_macro"],
        )
        result_rows.append(row)
        configured_estimators[config["name"]] = estimator
        oof_predictions[config["name"]] = predictions

    results = (
        pd.DataFrame(result_rows)
        .sort_values(["f1_macro", "f1_weighted", "accuracy"], ascending=[False, False, False])
        .reset_index(drop=True)
    )
    results_table = build_results_table(
        "job_role_classification",
        results,
        ["accuracy", "precision_weighted", "recall_weighted", "f1_weighted", "f1_macro"],
    )
    display(results)
    display(results_table)

    # Refit the winning classifier and export prediction diagnostics.
    best_model_name = results.iloc[0]["model"]
    best_estimator = configured_estimators[best_model_name]
    best_estimator.fit(X, y)
    best_predictions = oof_predictions[best_model_name].map(id_to_label)

    results.to_csv(output_dir / "role_model_comparison.csv", index=False)
    results_table.to_csv(output_dir / "role_cv_results_table.csv", index=False)
    safe_dump(best_estimator, output_dir / "role_best_model.joblib")

    prediction_export = role_df[["job_country", "job_schedule_primary", "skills_count"]].copy()
    prediction_export["actual_job_title_short"] = role_df["job_title_short"].to_numpy()
    prediction_export["predicted_job_title_short"] = best_predictions.to_numpy()
    prediction_export.to_csv(output_dir / "role_best_predictions.csv", index=False)

    y_true_labels = role_df["job_title_short"].astype(str)
    y_pred_labels = oof_predictions[best_model_name].map(id_to_label).astype(str)
    cm_df = pd.DataFrame(
        confusion_matrix(y_true_labels, y_pred_labels, labels=label_names),
        index=label_names,
        columns=label_names,
    )
    cm_df.to_csv(output_dir / "role_confusion_matrix.csv")
    print("Confusion matrix saved.")

    export_feature_importance(
        estimator=best_estimator,
        output_path=output_dir / "role_feature_importances.csv",
        X_reference=X,
        y_reference=y,
    )

    fig, ax = plt.subplots(figsize=(7, 4))
    plot_df = results.sort_values("f1_macro", ascending=True)
    ax.barh(plot_df["model"], plot_df["f1_macro"], color="#2c7bb6")
    ax.set_title("Role Classification Model Comparison")
    ax.set_xlabel("Macro F1 score")
    plt.tight_layout()
    fig.savefig(output_dir / "role_f1_comparison.png", dpi=160, bbox_inches="tight")
    if "get_ipython" in globals():
        plt.show()
    plt.close(fig)

    summary = {
        "objective": "job_role_classification",
        "best_model": best_model_name,
        "accuracy": float(results.iloc[0]["accuracy"]),
        "accuracy_std": float(results.iloc[0]["accuracy_std"]),
        "f1_weighted": float(results.iloc[0]["f1_weighted"]),
        "f1_weighted_std": float(results.iloc[0]["f1_weighted_std"]),
        "f1_macro": float(results.iloc[0]["f1_macro"]),
        "f1_macro_std": float(results.iloc[0]["f1_macro_std"]),
    }
    display(pd.DataFrame([summary]))
    print(f"Role outputs saved to: {output_dir.resolve()}")
    return summary, results_table


def choose_available_lags(n_points):
    """Keep only lags that leave enough rows for time-series modeling."""
    candidates = [1, 2, 3, 4, 8, 12, 26, 52]
    return [lag for lag in candidates if (n_points - lag) >= MIN_DEMAND_MODEL_ROWS]


def build_weekly_feature_frame(weekly_series, lag_list):
    """Convert a weekly count series into a supervised learning feature frame."""
    weekly = weekly_series.to_frame(name="job_count").copy()
    weekly["time_index"] = np.arange(len(weekly))
    weekly["days_since_epoch"] = (
        weekly.index - pd.Timestamp("2020-01-01")
    ).days.astype(int)
    weekly["year"] = weekly.index.year.astype(int)
    weekly["week_number"] = weekly.index.isocalendar().week.astype(int)
    weekly["month"] = weekly.index.month.astype(int)
    weekly["quarter"] = weekly.index.quarter.astype(int)
    weekly["sin_week"] = np.sin(2 * np.pi * weekly["week_number"] / 52)
    weekly["cos_week"] = np.cos(2 * np.pi * weekly["week_number"] / 52)
    weekly["is_december"] = (weekly.index.month == 12).astype(int)
    weekly["is_q1"] = (weekly.index.quarter == 1).astype(int)
    for lag in lag_list:
        weekly[f"lag_{lag}"] = weekly["job_count"].shift(lag)
    weekly["rolling_mean_4"] = weekly["job_count"].shift(1).rolling(4).mean()
    weekly["rolling_mean_8"] = weekly["job_count"].shift(1).rolling(8).mean()
    weekly["ewm_4"] = weekly["job_count"].shift(1).ewm(span=4, adjust=False).mean()
    weekly["ewm_12"] = weekly["job_count"].shift(1).ewm(span=12, adjust=False).mean()
    weekly = weekly.dropna().reset_index(names="week_end")
    return weekly


def build_demand_feature_row(history_counts, next_date, lag_list, next_index):
    """Build the next-step feature row used for recursive future forecasting."""
    history_series = pd.Series(history_counts, dtype=float)
    row = {
        "time_index": next_index,
        "days_since_epoch": int((next_date - pd.Timestamp("2020-01-01")).days),
        "year": int(next_date.year),
        "week_number": int(next_date.isocalendar().week),
        "month": int(next_date.month),
        "quarter": int(next_date.quarter),
        "sin_week": float(np.sin(2 * np.pi * next_date.isocalendar().week / 52)),
        "cos_week": float(np.cos(2 * np.pi * next_date.isocalendar().week / 52)),
        "is_december": int(next_date.month == 12),
        "is_q1": int(next_date.quarter == 1),
        "rolling_mean_4": float(history_series.tail(4).mean()),
        "rolling_mean_8": float(history_series.tail(8).mean()),
        "ewm_4": float(history_series.ewm(span=4, adjust=False).mean().iloc[-1]),
        "ewm_12": float(history_series.ewm(span=12, adjust=False).mean().iloc[-1]),
    }
    for lag in lag_list:
        row[f"lag_{lag}"] = float(history_counts[-lag])
    return row


def fit_arima_model(train_series, order):
    """Fit a non-seasonal ARIMA model with relaxed stationarity constraints."""
    model = ARIMA(
        train_series,
        order=order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    return model.fit()


def fit_sarima_model(train_series, order, seasonal_order):
    """Fit a SARIMA model for weekly demand when enough history exists."""
    model = SARIMAX(
        train_series,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    return model.fit(disp=False)


def fit_prophet_model(train_series, config):
    """Fit Prophet with yearly seasonality and US holiday effects."""
    prophet_train = pd.DataFrame({"ds": train_series.index, "y": train_series.values})
    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False,
        changepoint_prior_scale=config["changepoint_prior_scale"],
        seasonality_prior_scale=config["seasonality_prior_scale"],
        seasonality_mode=config["seasonality_mode"],
    )
    model.add_country_holidays(country_name="US")
    model.fit(prophet_train)
    return model


def fit_holt_winters_model(train_series):
    """Fit a Holt-Winters baseline, adding seasonality only when justified by history."""
    seasonal_periods = choose_season_length(len(train_series))
    if seasonal_periods is None:
        model = ExponentialSmoothing(train_series, trend="add", seasonal=None)
    else:
        model = ExponentialSmoothing(
            train_series,
            trend="add",
            seasonal="add",
            seasonal_periods=seasonal_periods,
        )
    return model.fit(optimized=True, use_brute=False)


def evaluate_demand_forecaster_cv(model_name, family, config, weekly_series, splitter):
    """Cross-validate one statistical forecaster on rolling time-series splits."""
    fold_rows = []
    last_fold_export = None

    for fold_number, (train_idx, valid_idx) in enumerate(splitter.split(weekly_series), start=1):
        train_series = weekly_series.iloc[train_idx]
        valid_series = weekly_series.iloc[valid_idx]

        if family == "arima":
            fitted = fit_arima_model(train_series, config["order"])
            predictions = np.asarray(fitted.forecast(steps=len(valid_series)), dtype=float)
        elif family == "sarima":
            configured_season_length = config["seasonal_order"][3]
            seasonal_length = (
                configured_season_length
                if configured_season_length
                else choose_season_length(len(train_series))
            )
            if seasonal_length is None:
                continue
            seasonal_order = (
                config["seasonal_order"][0],
                config["seasonal_order"][1],
                config["seasonal_order"][2],
                seasonal_length,
            )
            fitted = fit_sarima_model(train_series, config["order"], seasonal_order)
            predictions = np.asarray(fitted.forecast(steps=len(valid_series)), dtype=float)
            config = {"order": config["order"], "seasonal_order": seasonal_order}
        elif family == "prophet":
            fitted = fit_prophet_model(train_series, config)
            forecast = fitted.predict(pd.DataFrame({"ds": list(valid_series.index)}))
            predictions = np.asarray(forecast["yhat"], dtype=float)
        elif family == "holt_winters":
            fitted = fit_holt_winters_model(train_series)
            predictions = np.asarray(fitted.forecast(steps=len(valid_series)), dtype=float)
        else:
            raise ValueError(f"Unsupported forecast family: {family}")

        metrics = regression_metrics(valid_series.to_numpy(), predictions)
        metrics["mape"] = safe_mape(valid_series.to_numpy(), predictions)
        metrics["fold"] = fold_number
        fold_rows.append(metrics)
        last_fold_export = pd.DataFrame(
            {
                "week_end": valid_series.index,
                "job_count": valid_series.to_numpy(),
                "predicted_job_count": predictions,
            }
        )

    fold_metrics_df = pd.DataFrame(fold_rows)
    return fold_metrics_df, last_fold_export


def run_demand_modeling(base_df):
    """Train and compare ML and statistical weekly demand forecasters."""
    valid = base_df.dropna(subset=["job_posted_date"]).copy()
    weekly_series = (
        valid.sort_values("job_posted_date")
        .set_index("job_posted_date")
        .resample("W-SUN")
        .size()
        .rename("job_count")
    )
    weekly_series = weekly_series.iloc[:-3]
    print(f"Trimmed last 3 weeks. Series now ends: {weekly_series.index[-1]}")
    lag_list = choose_available_lags(len(weekly_series))
    weekly_features = build_weekly_feature_frame(weekly_series, lag_list)
    if len(weekly_features) < 30:
        raise ValueError("Not enough weekly history is available for demand forecasting.")

    # Use only lagged and calendar-safe features that can be built recursively.
    feature_columns = [
        "time_index",
        "days_since_epoch",
        "year",
        "week_number",
        "month",
        "quarter",
        "sin_week",
        "cos_week",
        "is_december",
        "is_q1",
        *[f"lag_{lag}" for lag in lag_list],
        "rolling_mean_4",
        "rolling_mean_8",
        "ewm_4",
        "ewm_12",
    ]
    X = weekly_features[feature_columns].copy()
    y = weekly_features["job_count"].copy()

    output_dir = OUTPUT_ROOT / "demand"
    output_dir.mkdir(exist_ok=True)

    eval_cv = TimeSeriesSplit(n_splits=5)
    tune_cv = TimeSeriesSplit(n_splits=5)

    def build_demand_estimator(model):
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", clone(model)),
            ]
        )

    ml_configs = [
        {
            "name": "NaiveLastWeek",
            "estimator": None,
            "search_space": None,
        },
        {
            "name": "Ridge",
            "estimator": build_demand_estimator(Ridge(alpha=1.0)),
            "search_space": None,
        },
        {
            "name": "RandomForestRegressor",
            "estimator": build_demand_estimator(
                RandomForestRegressor(
                    n_estimators=250,
                    min_samples_leaf=2,
                    n_jobs=1,
                    random_state=RANDOM_STATE,
                )
            ),
            "search_space": None,
        },
        {
            "name": "GradientBoostingRegressor",
            "estimator": build_demand_estimator(
                GradientBoostingRegressor(
                    n_estimators=300,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.85,
                    random_state=RANDOM_STATE,
                )
            ),
            "search_space": {
                "model__n_estimators": Integer(180, 450),
                "model__max_depth": Integer(2, 5),
                "model__learning_rate": Real(0.02, 0.08, prior="log-uniform"),
                "model__subsample": Real(0.7, 1.0),
                "model__min_samples_leaf": Integer(2, 20),
            },
        },
    ]

    statistical_configs = [
        ("HoltWinters", "holt_winters", {}),
        ("ARIMA(1,1,1)", "arima", {"order": (1, 1, 1)}),
        ("ARIMA(2,1,1)", "arima", {"order": (2, 1, 1)}),
        ("SARIMA(1,1,1)", "sarima", {"order": (1, 1, 1), "seasonal_order": (1, 0, 1, 0)}),
        ("SARIMA(2,1,1)", "sarima", {"order": (2, 1, 1), "seasonal_order": (0, 1, 1, 0)}),
        (
            "Prophet",
            "prophet",
            {
                "changepoint_prior_scale": 0.3,
                "seasonality_prior_scale": 10.0,
                "seasonality_mode": "multiplicative",
            },
        ),
    ]
    if len(weekly_series) >= 60:
        statistical_configs.append(
            (
                "SARIMA(1,1,1,52)",
                "sarima",
                {"order": (1, 1, 1), "seasonal_order": (1, 0, 1, 52)},
            )
        )

    result_rows = []
    configured_models = {}
    last_fold_predictions = {}

    # Evaluate supervised models with time-series cross-validation.
    for config in ml_configs:
        model_name = config["name"]
        estimator = config["estimator"]
        best_params = None
        bayes_best_score = np.nan

        if model_name == "NaiveLastWeek":
            fold_rows = []
            last_fold_export = None
            for fold_number, (_train_idx, valid_idx) in enumerate(eval_cv.split(X), start=1):
                y_valid = y.iloc[valid_idx]
                predictions = X.iloc[valid_idx]["lag_1"].to_numpy()
                metrics = regression_metrics(y_valid, predictions)
                metrics["mape"] = safe_mape(y_valid, predictions)
                metrics["fold"] = fold_number
                fold_rows.append(metrics)
                last_fold_export = pd.DataFrame(
                    {
                        "week_end": weekly_features.iloc[valid_idx]["week_end"].to_numpy(),
                        "job_count": y_valid.to_numpy(),
                        "predicted_job_count": predictions,
                    }
                )
            fold_metrics_df = pd.DataFrame(fold_rows)
            configured_models[model_name] = None
            last_fold_predictions[model_name] = last_fold_export
        else:
            if config["search_space"] is not None:
                best_params, bayes_best_score = fit_bayes_search(
                    model_name=model_name,
                    estimator=estimator,
                    search_spaces=config["search_space"],
                    X_train=X,
                    y_train=y,
                    scoring="neg_root_mean_squared_error",
                    cv=tune_cv,
                    n_iter=DEMAND_BAYES_ITER,
                    output_dir=output_dir,
                )
                estimator = clone(estimator).set_params(**best_params)

            fold_metrics_df, _oof_predictions, last_fold_export = evaluate_regression_cv(
                estimator=estimator,
                X=X,
                y=y,
                splitter=eval_cv,
            )
            configured_models[model_name] = estimator
            last_fold_predictions[model_name] = last_fold_export.rename(
                columns={"actual": "job_count", "predicted": "predicted_job_count"}
            )

        fold_metrics_df.to_csv(
            output_dir / f"{sanitize_name(model_name)}_cv_folds.csv", index=False
        )

        row = {
            "model": model_name,
            "family": "ml",
            "tuned_with_bayes": bool(config["search_space"] is not None),
            "bayes_best_score": bayes_best_score,
            "best_params": json.dumps(best_params, default=str) if best_params else "",
        }
        row = append_metric_summary(row, fold_metrics_df, ["mae", "rmse", "r2", "mape"])
        result_rows.append(row)

    # Evaluate classical statistical baselines on the same rolling splits.
    for model_name, family, config in statistical_configs:
        fold_metrics_df, last_fold_export = evaluate_demand_forecaster_cv(
            model_name=model_name,
            family=family,
            config=config,
            weekly_series=weekly_series,
            splitter=eval_cv,
        )
        if fold_metrics_df.empty:
            continue

        fold_metrics_df.to_csv(
            output_dir / f"{sanitize_name(model_name)}_cv_folds.csv", index=False
        )
        row = {
            "model": model_name,
            "family": family,
            "tuned_with_bayes": False,
            "bayes_best_score": np.nan,
            "best_params": json.dumps(config, default=str),
        }
        row = append_metric_summary(row, fold_metrics_df, ["mae", "rmse", "r2", "mape"])
        result_rows.append(row)
        configured_models[model_name] = {"family": family, "config": config}
        last_fold_predictions[model_name] = last_fold_export

    results = (
        pd.DataFrame(result_rows)
        .sort_values(["rmse", "mae"], ascending=[True, True])
        .reset_index(drop=True)
    )
    results_table = build_results_table(
        "weekly_job_demand_forecast",
        results,
        ["mae", "rmse", "r2", "mape"],
    )
    display(results)
    display(results_table)

    # Refit the winning approach on the full series and generate an 8-week forecast.
    best_model_name = results.iloc[0]["model"]
    best_family = results.iloc[0]["family"]

    if best_family == "ml":
        best_estimator = configured_models[best_model_name]
        if best_estimator is not None:
            best_estimator.fit(X, y)
            safe_dump(best_estimator, output_dir / "demand_best_model.joblib")
            export_feature_importance(
                estimator=best_estimator,
                output_path=output_dir / "demand_feature_importances.csv",
                X_reference=X,
                y_reference=y,
            )
            future_rows = []
            history_counts = weekly_series.tolist()
            next_date = pd.Timestamp(weekly_series.index[-1])
            for step in range(1, FORECAST_HORIZON + 1):
                next_date = next_date + pd.Timedelta(days=7)
                next_row = build_demand_feature_row(
                    history_counts=history_counts,
                    next_date=next_date,
                    lag_list=lag_list,
                    next_index=int(len(weekly_series) + step - 1),
                )
                next_frame = pd.DataFrame([next_row])[feature_columns]
                prediction = float(best_estimator.predict(next_frame)[0])
                history_counts.append(prediction)
                future_rows.append(
                    {"forecast_week": next_date, "predicted_job_count": prediction}
                )
            future_forecast = pd.DataFrame(future_rows)
        else:
            pd.DataFrame(
                [{"feature": "lag_1", "importance": 1.0, "note": "Naive baseline importance placeholder."}]
            ).to_csv(output_dir / "demand_feature_importances.csv", index=False)
            history_counts = weekly_series.tolist()
            future_rows = []
            next_date = pd.Timestamp(weekly_series.index[-1])
            for _ in range(FORECAST_HORIZON):
                next_date = next_date + pd.Timedelta(days=7)
                prediction = float(history_counts[-1])
                history_counts.append(prediction)
                future_rows.append(
                    {"forecast_week": next_date, "predicted_job_count": prediction}
                )
            future_forecast = pd.DataFrame(future_rows)
            safe_dump({"model": "naive_last_week"}, output_dir / "demand_best_model.joblib")
    else:
        if best_family == "arima":
            config = configured_models[best_model_name]["config"]
            fitted = fit_arima_model(weekly_series, config["order"])
            safe_dump(fitted, output_dir / "demand_best_model.joblib")
            future_index = pd.date_range(
                weekly_series.index[-1] + pd.Timedelta(days=7),
                periods=FORECAST_HORIZON,
                freq="W-SUN",
            )
            future_values = np.asarray(fitted.forecast(steps=FORECAST_HORIZON), dtype=float)
        elif best_family == "sarima":
            config = configured_models[best_model_name]["config"]
            configured_season_length = config["seasonal_order"][3]
            season_length = (
                configured_season_length
                if configured_season_length
                else (choose_season_length(len(weekly_series)) or 13)
            )
            seasonal_order = (
                config["seasonal_order"][0],
                config["seasonal_order"][1],
                config["seasonal_order"][2],
                season_length,
            )
            fitted = fit_sarima_model(weekly_series, config["order"], seasonal_order)
            safe_dump(fitted, output_dir / "demand_best_model.joblib")
            future_index = pd.date_range(
                weekly_series.index[-1] + pd.Timedelta(days=7),
                periods=FORECAST_HORIZON,
                freq="W-SUN",
            )
            future_values = np.asarray(fitted.forecast(steps=FORECAST_HORIZON), dtype=float)
        elif best_family == "prophet":
            config = configured_models[best_model_name]["config"]
            fitted = fit_prophet_model(weekly_series, config)
            safe_dump(fitted, output_dir / "demand_best_model.joblib")
            future_index = pd.date_range(
                weekly_series.index[-1] + pd.Timedelta(days=7),
                periods=FORECAST_HORIZON,
                freq="W-SUN",
            )
            forecast = fitted.predict(pd.DataFrame({"ds": list(future_index)}))
            future_values = np.asarray(forecast["yhat"], dtype=float)
        else:
            fitted = fit_holt_winters_model(weekly_series)
            safe_dump(fitted, output_dir / "demand_best_model.joblib")
            future_index = pd.date_range(
                weekly_series.index[-1] + pd.Timedelta(days=7),
                periods=FORECAST_HORIZON,
                freq="W-SUN",
            )
            future_values = np.asarray(fitted.forecast(steps=FORECAST_HORIZON), dtype=float)

        pd.DataFrame(
            [{"feature": "not_available", "importance": np.nan, "note": f"Feature importance is unavailable for {best_family} models."}]
        ).to_csv(output_dir / "demand_feature_importances.csv", index=False)
        future_forecast = pd.DataFrame(
            {"forecast_week": future_index, "predicted_job_count": future_values}
        )

    results.to_csv(output_dir / "demand_model_comparison.csv", index=False)
    results_table.to_csv(output_dir / "demand_cv_results_table.csv", index=False)
    last_fold_predictions[best_model_name].to_csv(
        output_dir / "demand_test_predictions.csv", index=False
    )
    future_forecast.to_csv(output_dir / "demand_future_forecast.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 4))
    if best_model_name in last_fold_predictions:
        prediction_df = last_fold_predictions[best_model_name]
        ax.plot(prediction_df["week_end"], prediction_df["job_count"], label="Validation actual")
        ax.plot(
            prediction_df["week_end"],
            prediction_df["predicted_job_count"],
            label=f"Validation predicted ({best_model_name})",
        )
    ax.plot(
        future_forecast["forecast_week"],
        future_forecast["predicted_job_count"],
        linestyle="--",
        label="Future forecast",
    )
    ax.set_title("Weekly Job Demand Forecast")
    ax.set_xlabel("Week")
    ax.set_ylabel("Job postings")
    ax.legend()
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    fig.savefig(output_dir / "demand_forecast_plot.png", dpi=160, bbox_inches="tight")
    if "get_ipython" in globals():
        plt.show()
    plt.close(fig)

    summary = {
        "objective": "weekly_job_demand_forecast",
        "best_model": best_model_name,
        "mae": float(results.iloc[0]["mae"]),
        "mae_std": float(results.iloc[0]["mae_std"]),
        "rmse": float(results.iloc[0]["rmse"]),
        "rmse_std": float(results.iloc[0]["rmse_std"]),
        "mape": float(results.iloc[0]["mape"]),
        "mape_std": float(results.iloc[0]["mape_std"]),
        "r2": float(results.iloc[0]["r2"]),
        "r2_std": float(results.iloc[0]["r2_std"]),
    }
    display(pd.DataFrame([summary]))
    display(future_forecast)
    print(f"Demand outputs saved to: {output_dir.resolve()}")
    return summary, results_table


def main():
    """Run all three objectives and export the combined project summaries."""
    base_model_df = prepare_model_df()
    print(f"Predictive modeling data ready: {len(base_model_df):,} rows")
    print(f"Outputs folder: {OUTPUT_ROOT.resolve()}")

    salary_summary, salary_results_table = run_salary_modeling(base_model_df)
    role_summary, role_results_table = run_role_modeling(base_model_df)
    demand_summary, demand_results_table = run_demand_modeling(base_model_df)

    model_summary = pd.DataFrame([salary_summary, role_summary, demand_summary])
    model_summary.to_csv(OUTPUT_ROOT / "model_summary.csv", index=False)

    cv_results_table = pd.concat(
        [salary_results_table, role_results_table, demand_results_table],
        ignore_index=True,
    )
    cv_results_table.to_csv(OUTPUT_ROOT / "model_cv_results_summary.csv", index=False)

    summary_path = (OUTPUT_ROOT / "model_summary.csv").resolve()
    cv_results_path = (OUTPUT_ROOT / "model_cv_results_summary.csv").resolve()
    print(f"Overall summary saved to: {summary_path}")
    print(f"Cross-validated results table saved to: {cv_results_path}")
    display(model_summary)
    display(cv_results_table)
    return model_summary, cv_results_table


if __name__ == "__main__":
    main()
