"""Clean and enrich the raw jobs dataset for downstream analysis and modeling.

This module standardizes noisy raw fields, applies salary sanity checks,
engineers persistent features, removes duplicates, and exports
`cleaned_data_jobs.csv` in the project root.
"""

import ast
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
RAW_DATA_PATH = PROJECT_ROOT / "data_jobs.csv"
CLEANED_DATA_PATH = PROJECT_ROOT / "cleaned_data_jobs.csv"

HOURS_PER_YEAR = 2080
SALARY_YEAR_MIN = 20_000
SALARY_YEAR_MAX = 600_000
SALARY_HOUR_MAX = 300
VALID_RATES = {"year", "month", "week", "day", "hour"}
TRUE_VALUES = {"1", "true", "yes"}

SKILL_ALIASES = {
    "ms excel": "excel",
    "microsoft excel": "excel",
    "ms sql": "sql server",
    "microsoft sql server": "sql server",
    "js": "javascript",
    "node": "node.js",
    "nodejs": "node.js",
    "py": "python",
    "golang": "go",
    "reactjs": "react",
    "postgresql": "postgres",
    "gcp": "google cloud",
    "aws": "amazon web services",
    "azure": "microsoft azure",
    "powerbi": "power bi",
    "tableau desktop": "tableau",
    "scikit learn": "scikit-learn",
    "sklearn": "scikit-learn",
    "tensorflow 2": "tensorflow",
    "tf": "tensorflow",
    "natural language processing": "nlp",
    "machine learning": "ml",
}

COUNTRY_MAP = {
    "US": "United States",
    "USA": "United States",
    "U.S.": "United States",
    "UK": "United Kingdom",
    "U.K.": "United Kingdom",
    "GB": "United Kingdom",
    "UAE": "United Arab Emirates",
    "KSA": "Saudi Arabia",
    "Deutschland": "Germany",
    "Espana": "Spain",
}

HIGH_VALUE_SKILLS = ["python", "sql", "excel", "tableau", "power bi"]


def parse_skill_list(value):
    """Return a Python list from a serialized skills field."""
    if isinstance(value, list):
        return value
    if not isinstance(value, str) or value.strip() in {"", "[]", "nan"}:
        return []
    try:
        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return []
    return parsed if isinstance(parsed, list) else []


def normalize_skill_text(skill):
    """Normalize a single skill token and collapse known aliases."""
    normalized = str(skill).strip().lower()
    normalized = " ".join(normalized.split())
    normalized = SKILL_ALIASES.get(normalized, normalized)
    return normalized


def normalize_skills(value):
    """Normalize, de-duplicate, and filter noisy skill values."""
    parsed = parse_skill_list(value)
    cleaned = []
    seen = set()
    for raw_skill in parsed:
        skill = normalize_skill_text(raw_skill)
        if len(skill) < 2:
            continue
        if skill.isdigit():
            continue
        if skill and skill not in seen:
            cleaned.append(skill)
            seen.add(skill)
    return cleaned


def to_binary(series):
    """Convert truthy text and boolean-like values into 0/1 integers."""
    return (
        series.fillna(False)
        .map(lambda value: str(value).strip().lower() in TRUE_VALUES)
        .astype(int)
    )


def infer_country_from_search(search_location):
    """Infer a country from the last token of a comma-delimited location."""
    return (
        search_location.fillna("")
        .astype(str)
        .str.split(",")
        .str[-1]
        .str.strip()
        .replace("", np.nan)
    )


def main():
    """Run the full cleaning pipeline and save the cleaned dataset."""
    raw_df = pd.read_csv(RAW_DATA_PATH)
    original_row_count = len(raw_df)
    original_columns = list(raw_df.columns)
    df = raw_df.copy()

    print(f"Loaded {original_row_count:,} rows from {RAW_DATA_PATH.name}")

    if "salary_rate" not in df.columns:
        df["salary_rate"] = np.nan

    # Normalize core schema so later feature engineering can rely on stable types.
    df["job_posted_date"] = pd.to_datetime(df.get("job_posted_date"), errors="coerce")
    df["salary_year_avg"] = pd.to_numeric(df.get("salary_year_avg"), errors="coerce")
    df["salary_hour_avg"] = pd.to_numeric(df.get("salary_hour_avg"), errors="coerce")

    df["job_title_short"] = df["job_title_short"].fillna("Unknown").astype(str).str.strip()
    df["job_title"] = (
        df["job_title"]
        .fillna(df["job_title_short"])
        .fillna("Unknown")
        .astype(str)
        .str.strip()
    )
    df["job_location"] = (
        df["job_location"].fillna(df["search_location"]).fillna("Unknown").astype(str).str.strip()
    )
    df["job_country"] = (
        df["job_country"]
        .fillna(infer_country_from_search(df["search_location"]))
        .fillna("Unknown")
        .astype(str)
        .str.strip()
        .replace(COUNTRY_MAP)
    )
    df["company_name"] = df["company_name"].fillna("Unknown").astype(str).str.strip()
    df["job_via"] = df["job_via"].fillna("Unknown").astype(str).str.strip()
    df["job_schedule_type"] = df["job_schedule_type"].fillna("Unknown").astype(str).str.strip()
    df["job_schedule_primary"] = (
        df["job_schedule_type"].str.split(" and ").str[0].str.strip().replace("", "Unknown")
    )
    df["job_skills"] = df["job_skills"].fillna("[]").astype(str)
    if "job_type_skills" in df.columns:
        df["job_type_skills"] = df["job_type_skills"].fillna("{}").astype(str)

    # Repair or infer the salary unit before applying salary filters.
    df["salary_rate"] = df["salary_rate"].astype(str).str.strip().str.lower()
    needs_infer = ~df["salary_rate"].isin(VALID_RATES)
    year_has = df["salary_year_avg"].notna()
    hour_has = df["salary_hour_avg"].notna()
    df["salary_rate"] = np.select(
        condlist=[
            ~needs_infer,
            needs_infer & year_has,
            needs_infer & ~year_has & hour_has,
        ],
        choicelist=[df["salary_rate"], "year", "hour"],
        default="unknown",
    )

    mask_hour_to_year = df["salary_year_avg"].isna() & df["salary_hour_avg"].notna()
    mask_year_to_hour = df["salary_hour_avg"].isna() & df["salary_year_avg"].notna()
    df.loc[mask_hour_to_year, "salary_year_avg"] = (
        df.loc[mask_hour_to_year, "salary_hour_avg"] * HOURS_PER_YEAR
    )
    df.loc[mask_year_to_hour, "salary_hour_avg"] = (
        df.loc[mask_year_to_hour, "salary_year_avg"] / HOURS_PER_YEAR
    )

    # Remove obvious salary outliers and inconsistent annual/hourly pairs.
    salary_filter_before = len(df)
    salary_filter_mask = (
        (df["salary_year_avg"].notna() & (df["salary_year_avg"] < SALARY_YEAR_MIN))
        | (df["salary_year_avg"].notna() & (df["salary_year_avg"] > SALARY_YEAR_MAX))
        | (df["salary_hour_avg"].notna() & (df["salary_hour_avg"] > SALARY_HOUR_MAX))
    )
    df = df.loc[~salary_filter_mask].copy()
    print(f"Salary outlier filter removed {salary_filter_before - len(df):,} rows")

    implied_year = df["salary_hour_avg"] * HOURS_PER_YEAR
    ratio = df["salary_year_avg"] / implied_year
    inconsistent_mask = (
        df["salary_year_avg"].notna()
        & df["salary_hour_avg"].notna()
        & ~ratio.between(0.5, 2.0)
    )
    inconsistent_removed = int(inconsistent_mask.sum())
    df = df.loc[~inconsistent_mask].copy()
    print(f"Salary consistency filter removed {inconsistent_removed:,} rows")

    df["salary_year_log"] = np.log1p(df["salary_year_avg"])

    # Standardize titles and derive seniority signals once during cleaning.
    df["job_title"] = (
        df["job_title"]
        .fillna("Unknown")
        .astype(str)
        .str.strip()
        .str.replace(r"[^\w\s\-\/]", "", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.title()
    )
    df["is_senior"] = df["job_title"].str.contains(
        r"\b(?:Senior|Sr|Lead|Principal|Staff|Director|Vp|Head)\b",
        case=False,
        regex=True,
    ).astype(int)
    df["is_junior"] = df["job_title"].str.contains(
        r"\b(?:Junior|Jr|Associate|Intern|Entry)\b",
        case=False,
        regex=True,
    ).astype(int)
    df["is_manager"] = df["job_title"].str.contains(
        r"\b(?:Manager|Director|Vp|Chief|Cto|Cfo|Ceo)\b",
        case=False,
        regex=True,
    ).astype(int)
    df["seniority_score"] = (
        df["is_senior"] - df["is_junior"] + (df["is_manager"] * 2)
    )
    df["title_word_count"] = (
        df["job_title"].str.split().str.len().fillna(0).astype(int)
    )

    # Normalize skills into a reusable representation and persist headline flags.
    normalized_skill_lists = df["job_skills"].map(normalize_skills)
    df["job_skills_normalized"] = normalized_skill_lists
    df["job_skills"] = normalized_skill_lists.map(str)
    df["job_skills_normalized"] = normalized_skill_lists.map(str)
    df["skills_count"] = normalized_skill_lists.map(len).astype(int)
    df["has_any_skill"] = (df["skills_count"] > 0).astype(int)
    for skill in HIGH_VALUE_SKILLS:
        column_name = f"has_{skill.replace(' ', '_').replace('.', '_')}"
        df[column_name] = normalized_skill_lists.map(lambda skills, s=skill: int(s in skills))

    # Add geography and remote-work flags used by both analysis and modeling.
    df["is_usa"] = (df["job_country"] == "United States").astype(int)
    df["is_remote_friendly"] = to_binary(df["job_work_from_home"])

    # Persist richer temporal features for later demand forecasting.
    df["job_posted_year"] = df["job_posted_date"].dt.year.fillna(0).astype(int)
    df["job_posted_month"] = df["job_posted_date"].dt.month.fillna(0).astype(int)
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

    # Build a stable row identifier and then apply exact and broad deduplication.
    df["job_id"] = (
        df["job_title"].str.lower().str.strip()
        + "|"
        + df["company_name"].str.lower().str.strip()
        + "|"
        + df["job_country"].str.lower().str.strip()
        + "|"
        + df["job_posted_date"].astype(str)
    )

    dedup_before = len(df)
    df = df.drop_duplicates(subset=["job_id"]).copy()
    df = df.drop_duplicates(
        subset=["job_title", "company_name", "job_location", "job_country"]
    ).copy()
    print(
        f"Deduplication removed {dedup_before - len(df):,} rows. Remaining: {len(df):,}"
    )

    new_columns = [column for column in df.columns if column not in original_columns]

    # Export the cleaned table that the notebook and modeling script load directly.
    df.to_csv(CLEANED_DATA_PATH, index=False)

    print("\n=== DATA QUALITY REPORT ===")
    print(f"Total rows: {len(df):,}")
    print(f"Rows with salary: {df['salary_year_avg'].notna().sum():,}")
    print(f"Rows with skills: {df['has_any_skill'].sum():,}")
    print(
        f"Date range: {df['job_posted_date'].min()} -> {df['job_posted_date'].max()}"
    )
    print(f"Unique companies: {df['company_name'].nunique():,}")
    print(f"Unique countries: {df['job_country'].nunique():,}")
    print(f"Unique job titles: {df['job_title'].nunique():,}")
    print("===========================\n")

    print(f"Saved cleaned data to: {CLEANED_DATA_PATH.resolve()}")
    print(
        f"Cleaning summary: rows {original_row_count:,} -> {len(df):,} "
        f"(removed {original_row_count - len(df):,})"
    )
    print("New columns added:")
    for column in new_columns:
        print(f"- {column}")


if __name__ == "__main__":
    main()
