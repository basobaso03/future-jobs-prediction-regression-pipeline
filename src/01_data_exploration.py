from pathlib import Path

import pandas as pd


DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "future_jobs_dataset.csv"


def load_dataset() -> pd.DataFrame:
    """Load the future jobs dataset from the data folder."""
    return pd.read_csv(DATA_FILE, parse_dates=["posting_date"])


def print_summary(df: pd.DataFrame) -> None:
    print("Dataset summary")
    print(f"Rows {df.shape[0]}")
    print(f"Columns {df.shape[1]}")

    print()
    print("Columns and data types")
    for column, dtype in df.dtypes.items():
        print(f"{column} {dtype}")

    print()
    print("Dataset size and features")
    print(f"Total rows {df.shape[0]}")
    print(f"Total columns {df.shape[1]}")
    print(f"Numeric features {len(df.select_dtypes(include='number').columns)}")
    print(f"Text or categorical features {len(df.select_dtypes(exclude='number').columns)}")

    print()
    print("Missing values")
    missing = df.isna().sum()
    for column, count in missing.items():
        print(f"{column} {count}")

    print()
    print("What the data represents")
    print(
        "This dataset contains future job postings across emerging industries. "
        "Each row describes one job with details such as title, industry, location, salary, "
        "required skills, remote work option, company size, and posting date."
    )


def main() -> None:
    df = load_dataset()
    print_summary(df)


if __name__ == "__main__":
    main()
