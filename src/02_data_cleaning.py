from pathlib import Path

import pandas as pd


DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "future_jobs_dataset.csv"
CLEANED_FILE = Path(__file__).resolve().parent.parent / "data" / "future_jobs_dataset_cleaned.csv"


def load_dataset() -> pd.DataFrame:
    """Load the future jobs dataset from the data folder."""
    return pd.read_csv(DATA_FILE, parse_dates=["posting_date"])


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and format the dataset for analysis."""
    cleaned = df.copy()

    before_rows = len(cleaned)
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    duplicates_removed = before_rows - len(cleaned)

    text_columns = [
        "job_title",
        "industry",
        "location",
        "skills_required",
        "remote_option",
        "company_size",
    ]

    for column in text_columns:
        cleaned[column] = cleaned[column].fillna("Unknown").astype(str).str.strip()

    cleaned["remote_option"] = cleaned["remote_option"].str.title()
    cleaned["company_size"] = cleaned["company_size"].str.title()

    cleaned["job_id"] = pd.to_numeric(cleaned["job_id"], errors="coerce")
    cleaned["salary_usd"] = pd.to_numeric(cleaned["salary_usd"], errors="coerce")
    cleaned["posting_date"] = pd.to_datetime(cleaned["posting_date"], errors="coerce")

    cleaned["skills_required"] = cleaned["skills_required"].apply(
        lambda value: ", ".join(part.strip() for part in str(value).split(","))
    )

    cleaned["job_id"] = cleaned["job_id"].fillna(0).astype("int64")
    cleaned["salary_usd"] = cleaned["salary_usd"].fillna(cleaned["salary_usd"].median())
    cleaned["posting_date"] = cleaned["posting_date"].fillna(cleaned["posting_date"].mode().iloc[0])

    cleaned = cleaned.dropna().reset_index(drop=True)

    if duplicates_removed > 0:
        print(f"Removed duplicates {duplicates_removed}")
    else:
        print("Removed duplicates 0")

    return cleaned


def print_report(original: pd.DataFrame, cleaned: pd.DataFrame) -> None:
    print("Task 2 Data Cleaning and Preprocessing")
    print(f"Original rows {len(original)}")
    print(f"Cleaned rows {len(cleaned)}")
    print(f"Columns {len(cleaned.columns)}")

    print()
    print("Missing values after cleaning")
    for column, count in cleaned.isna().sum().items():
        print(f"{column} {count}")

    print()
    print("Data types after cleaning")
    for column, dtype in cleaned.dtypes.items():
        print(f"{column} {dtype}")

    print()
    print("Formatting applied")
    print("posting_date converted to datetime")
    print("job_id converted to integer")
    print("salary_usd kept as numeric")
    print("text columns trimmed and standardized")
    print("skills_required cleaned for spacing around commas")


def main() -> None:
    original = load_dataset()
    cleaned = clean_dataset(original)
    cleaned.to_csv(CLEANED_FILE, index=False)
    print_report(original, cleaned)
    print()
    print(f"Cleaned file saved to {CLEANED_FILE.name}")


if __name__ == "__main__":
    main()