from pathlib import Path

import pandas as pd
import numpy as np


CLEANED_FILE = Path(__file__).resolve().parent.parent / "data" / "future_jobs_dataset_cleaned.csv"
OUTPUT_FILE = Path(__file__).resolve().parent.parent / "reports" / "eda_summary.txt"


def load_dataset() -> pd.DataFrame:
    """Load the cleaned dataset."""
    return pd.read_csv(CLEANED_FILE, parse_dates=["posting_date"])


def calculate_basic_statistics(df: pd.DataFrame) -> None:
    """Calculate and print basic statistics for numeric and categorical columns."""
    print("Task 3 Exploratory Data Analysis")
    print()
    print("Basic Statistics for Numeric Columns")
    print()

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        print(f"{col}")
        print(f"Count {df[col].count()}")
        print(f"Mean {df[col].mean():.2f}")
        print(f"Median {df[col].median():.2f}")
        print(f"Std Dev {df[col].std():.2f}")
        print(f"Min {df[col].min():.2f}")
        print(f"Max {df[col].max():.2f}")
        print(f"25th percentile {df[col].quantile(0.25):.2f}")
        print(f"75th percentile {df[col].quantile(0.75):.2f}")
        print()


def identify_outliers(df: pd.DataFrame) -> None:
    """Identify outliers using the Interquartile Range method."""
    print("Outlier Detection for Salary")
    print()

    salary = df["salary_usd"]
    Q1 = salary.quantile(0.25)
    Q3 = salary.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = df[(salary < lower_bound) | (salary > upper_bound)]
    print(f"Lower bound {lower_bound:.2f}")
    print(f"Upper bound {upper_bound:.2f}")
    print(f"Number of outliers {len(outliers)}")
    print(f"Percentage of outliers {len(outliers) / len(df) * 100:.2f} percent")
    print()


def analyze_categorical_distributions(df: pd.DataFrame) -> None:
    """Analyze distributions of categorical columns."""
    print("Categorical Distributions")
    print()

    categorical_cols = [
        "industry",
        "location",
        "company_size",
        "remote_option",
        "job_title",
    ]
    for col in categorical_cols:
        print(f"{col}")
        print(f"Unique values {df[col].nunique()}")
        print(f"Top 5 values")
        top_5 = df[col].value_counts().head(5)
        for value, count in top_5.items():
            print(f"{value} {count}")
        print()


def analyze_salary_by_groups(df: pd.DataFrame) -> None:
    """Analyze salary statistics grouped by categorical variables."""
    print("Salary Analysis by Groups")
    print()

    group_columns = ["industry", "location", "company_size", "remote_option"]

    for col in group_columns:
        print(f"Salary by {col}")
        salary_stats = df.groupby(col)["salary_usd"].agg(
            ["count", "mean", "median", "std", "min", "max"]
        )
        salary_stats.columns = ["count", "mean", "median", "std", "min", "max"]
        salary_stats = salary_stats.round(2)
        print(salary_stats.to_string())
        print()


def analyze_skills(df: pd.DataFrame) -> None:
    """Analyze the most common skills required."""
    print("Skills Analysis")
    print()

    all_skills = []
    for skills_str in df["skills_required"].astype(str):
        skills = [s.strip() for s in skills_str.split(",")]
        all_skills.extend(skills)

    skill_counts = pd.Series(all_skills).value_counts()
    print("Top 10 Most Common Skills")
    for skill, count in skill_counts.head(10).items():
        percentage = count / len(df) * 100
        print(f"{skill} appears in {count} postings ({percentage:.1f} percent)")
    print()


def analyze_temporal_patterns(df: pd.DataFrame) -> None:
    """Analyze job posting trends over time."""
    print("Temporal Patterns")
    print()

    df["posting_month"] = df["posting_date"].dt.to_period("M")
    monthly_posts = df["posting_month"].value_counts().sort_index()
    print("Monthly Job Postings")
    for month, count in monthly_posts.items():
        print(f"{month} {count} postings")
    print()


def generate_summary(df: pd.DataFrame) -> str:
    """Generate a text summary of key findings."""
    summary = "Exploratory Data Analysis Summary\n\n"

    summary += "Dataset Overview\n"
    summary += f"Total records {len(df)}\n"
    summary += f"Date range {df['posting_date'].min()} to {df['posting_date'].max()}\n\n"

    summary += "Salary Insights\n"
    summary += f"Average salary {df['salary_usd'].mean():.2f} USD\n"
    summary += f"Median salary {df['salary_usd'].median():.2f} USD\n"
    summary += f"Salary range {df['salary_usd'].min():.2f} to {df['salary_usd'].max():.2f} USD\n\n"

    summary += "Industry Distribution\n"
    top_industries = df["industry"].value_counts().head(3)
    for industry, count in top_industries.items():
        percentage = count / len(df) * 100
        summary += f"{industry} {count} postings ({percentage:.1f} percent)\n"
    summary += "\n"

    summary += "Location Distribution\n"
    top_locations = df["location"].value_counts().head(5)
    for location, count in top_locations.items():
        percentage = count / len(df) * 100
        summary += f"{location} {count} postings ({percentage:.1f} percent)\n"
    summary += "\n"

    summary += "Remote Work Opportunities\n"
    remote_stats = df["remote_option"].value_counts()
    for option, count in remote_stats.items():
        percentage = count / len(df) * 100
        summary += f"{option} {count} postings ({percentage:.1f} percent)\n"
    summary += "\n"

    summary += "Company Size Distribution\n"
    size_stats = df["company_size"].value_counts()
    for size, count in size_stats.items():
        percentage = count / len(df) * 100
        summary += f"{size} {count} postings ({percentage:.1f} percent)\n"

    return summary


def main() -> None:
    df = load_dataset()

    calculate_basic_statistics(df)
    identify_outliers(df)
    analyze_categorical_distributions(df)
    analyze_salary_by_groups(df)
    analyze_skills(df)
    analyze_temporal_patterns(df)

    summary = generate_summary(df)
    with open(OUTPUT_FILE, "w") as f:
        f.write(summary)

    print("EDA Summary")
    print(summary)
    print(f"Summary saved to {OUTPUT_FILE.name}")


if __name__ == "__main__":
    main()
