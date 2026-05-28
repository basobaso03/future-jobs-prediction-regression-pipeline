from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


CLEANED_FILE = Path(__file__).resolve().parent.parent / "data" / "future_jobs_dataset_cleaned.csv"
VIZ_FOLDER = Path(__file__).resolve().parent.parent / "visualizations"


def setup_folders() -> None:
    """Create visualizations folder if it does not exist."""
    VIZ_FOLDER.mkdir(exist_ok=True)


def load_dataset() -> pd.DataFrame:
    """Load the cleaned dataset."""
    return pd.read_csv(CLEANED_FILE, parse_dates=["posting_date"])


def set_style() -> None:
    """Set consistent styling for all visualizations."""
    sns.set_style("whitegrid")
    plt.rcParams["figure.figsize"] = (12, 6)
    plt.rcParams["font.size"] = 10


def visualize_salary_distribution(df: pd.DataFrame) -> None:
    """Create histogram of salary distribution."""
    print("Creating salary distribution histogram")
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.hist(df["salary_usd"], bins=50, color="skyblue", edgecolor="black", alpha=0.7)
    ax.axvline(df["salary_usd"].mean(), color="red", linestyle="--", linewidth=2, label=f"Mean {df['salary_usd'].mean():.0f}")
    ax.axvline(df["salary_usd"].median(), color="green", linestyle="--", linewidth=2, label=f"Median {df['salary_usd'].median():.0f}")
    ax.set_xlabel("Salary (USD)")
    ax.set_ylabel("Frequency")
    ax.set_title("Salary Distribution Across All Job Postings")
    ax.legend()
    plt.tight_layout()
    plt.savefig(VIZ_FOLDER / "01_salary_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()


def visualize_salary_by_industry(df: pd.DataFrame) -> None:
    """Create box plot of salary by industry."""
    print("Creating salary by industry box plot")
    fig, ax = plt.subplots(figsize=(12, 6))
    df.boxplot(column="salary_usd", by="industry", ax=ax)
    ax.set_xlabel("Industry")
    ax.set_ylabel("Salary (USD)")
    ax.set_title("Salary Distribution by Industry")
    plt.suptitle("")
    plt.tight_layout()
    plt.savefig(VIZ_FOLDER / "02_salary_by_industry.png", dpi=300, bbox_inches="tight")
    plt.close()


def visualize_salary_by_location(df: pd.DataFrame) -> None:
    """Create box plot of salary by location."""
    print("Creating salary by location box plot")
    fig, ax = plt.subplots(figsize=(12, 6))
    df.boxplot(column="salary_usd", by="location", ax=ax)
    ax.set_xlabel("Location")
    ax.set_ylabel("Salary (USD)")
    ax.set_title("Salary Distribution by Location")
    plt.suptitle("")
    plt.tight_layout()
    plt.savefig(VIZ_FOLDER / "03_salary_by_location.png", dpi=300, bbox_inches="tight")
    plt.close()


def visualize_salary_by_company_size(df: pd.DataFrame) -> None:
    """Create bar chart of average salary by company size."""
    print("Creating average salary by company size bar chart")
    fig, ax = plt.subplots(figsize=(10, 6))
    salary_by_size = df.groupby("company_size")["salary_usd"].mean().sort_values(ascending=False)
    salary_by_size.plot(kind="bar", ax=ax, color="coral", edgecolor="black")
    ax.set_xlabel("Company Size")
    ax.set_ylabel("Average Salary (USD)")
    ax.set_title("Average Salary by Company Size")
    ax.tick_params(axis="x", rotation=0)
    plt.tight_layout()
    plt.savefig(VIZ_FOLDER / "04_salary_by_company_size.png", dpi=300, bbox_inches="tight")
    plt.close()


def visualize_industry_distribution(df: pd.DataFrame) -> None:
    """Create pie chart of industry distribution."""
    print("Creating industry distribution pie chart")
    fig, ax = plt.subplots(figsize=(10, 8))
    industry_counts = df["industry"].value_counts()
    colors = ["#FF6B6B", "#4ECDC4", "#45B7D1", "#FFA07A"]
    ax.pie(industry_counts, labels=industry_counts.index, autopct="%1.1f%%", colors=colors, startangle=90)
    ax.set_title("Job Postings Distribution by Industry")
    plt.tight_layout()
    plt.savefig(VIZ_FOLDER / "05_industry_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()


def visualize_top_job_titles(df: pd.DataFrame) -> None:
    """Create bar chart of top job titles."""
    print("Creating top job titles bar chart")
    fig, ax = plt.subplots(figsize=(12, 6))
    top_titles = df["job_title"].value_counts().head(9)
    top_titles.plot(kind="barh", ax=ax, color="lightgreen", edgecolor="black")
    ax.set_xlabel("Number of Postings")
    ax.set_ylabel("Job Title")
    ax.set_title("Top 9 Job Titles by Posting Count")
    plt.tight_layout()
    plt.savefig(VIZ_FOLDER / "06_top_job_titles.png", dpi=300, bbox_inches="tight")
    plt.close()


def visualize_location_distribution(df: pd.DataFrame) -> None:
    """Create bar chart of location distribution."""
    print("Creating location distribution bar chart")
    fig, ax = plt.subplots(figsize=(12, 6))
    location_counts = df["location"].value_counts().sort_values(ascending=False)
    location_counts.plot(kind="bar", ax=ax, color="steelblue", edgecolor="black")
    ax.set_xlabel("Location")
    ax.set_ylabel("Number of Postings")
    ax.set_title("Job Postings Distribution by Location")
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.savefig(VIZ_FOLDER / "07_location_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()


def visualize_remote_distribution(df: pd.DataFrame) -> None:
    """Create pie chart of remote work distribution."""
    print("Creating remote work distribution pie chart")
    fig, ax = plt.subplots(figsize=(10, 8))
    remote_counts = df["remote_option"].value_counts()
    colors = ["#FF9999", "#66B2FF"]
    ax.pie(remote_counts, labels=remote_counts.index, autopct="%1.1f%%", colors=colors, startangle=90)
    ax.set_title("Remote Work Opportunities Distribution")
    plt.tight_layout()
    plt.savefig(VIZ_FOLDER / "08_remote_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()


def visualize_company_size_distribution(df: pd.DataFrame) -> None:
    """Create bar chart of company size distribution."""
    print("Creating company size distribution bar chart")
    fig, ax = plt.subplots(figsize=(10, 6))
    size_counts = df["company_size"].value_counts()
    size_counts.plot(kind="bar", ax=ax, color="mediumpurple", edgecolor="black")
    ax.set_xlabel("Company Size")
    ax.set_ylabel("Number of Postings")
    ax.set_title("Job Postings Distribution by Company Size")
    ax.tick_params(axis="x", rotation=0)
    plt.tight_layout()
    plt.savefig(VIZ_FOLDER / "09_company_size_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()


def visualize_top_skills(df: pd.DataFrame) -> None:
    """Create bar chart of top 10 skills."""
    print("Creating top skills bar chart")
    all_skills = []
    for skills_str in df["skills_required"].astype(str):
        skills = [s.strip() for s in skills_str.split(",")]
        all_skills.extend(skills)

    skill_counts = pd.Series(all_skills).value_counts().head(10)
    fig, ax = plt.subplots(figsize=(12, 6))
    skill_counts.plot(kind="barh", ax=ax, color="gold", edgecolor="black")
    ax.set_xlabel("Frequency in Job Postings")
    ax.set_ylabel("Skill")
    ax.set_title("Top 10 Most Common Skills Required")
    plt.tight_layout()
    plt.savefig(VIZ_FOLDER / "10_top_skills.png", dpi=300, bbox_inches="tight")
    plt.close()


def visualize_monthly_postings(df: pd.DataFrame) -> None:
    """Create line chart of monthly job postings."""
    print("Creating monthly postings line chart")
    df["posting_month"] = df["posting_date"].dt.to_period("M")
    monthly_posts = df["posting_month"].value_counts().sort_index()
    
    fig, ax = plt.subplots(figsize=(14, 6))
    months = [str(m) for m in monthly_posts.index]
    ax.plot(months, monthly_posts.values, marker="o", linewidth=2, markersize=8, color="darkblue")
    ax.fill_between(range(len(months)), monthly_posts.values, alpha=0.3, color="skyblue")
    ax.set_xlabel("Month")
    ax.set_ylabel("Number of Postings")
    ax.set_title("Job Postings Trend Throughout 2025")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(VIZ_FOLDER / "11_monthly_postings.png", dpi=300, bbox_inches="tight")
    plt.close()


def visualize_salary_over_time(df: pd.DataFrame) -> None:
    """Create scatter plot of salary over time."""
    print("Creating salary over time scatter plot")
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.scatter(df["posting_date"], df["salary_usd"], alpha=0.3, s=20, color="purple")
    ax.set_xlabel("Posting Date")
    ax.set_ylabel("Salary (USD)")
    ax.set_title("Salary Trends Over Time")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(VIZ_FOLDER / "12_salary_over_time.png", dpi=300, bbox_inches="tight")
    plt.close()


def visualize_salary_by_remote_and_size(df: pd.DataFrame) -> None:
    """Create grouped bar chart of salary by remote and company size."""
    print("Creating salary by remote and company size grouped bar chart")
    fig, ax = plt.subplots(figsize=(12, 6))
    salary_pivot = df.groupby(["remote_option", "company_size"])["salary_usd"].mean().unstack()
    salary_pivot.plot(kind="bar", ax=ax, color=["#FF6B6B", "#4ECDC4", "#45B7D1"])
    ax.set_xlabel("Remote Option")
    ax.set_ylabel("Average Salary (USD)")
    ax.set_title("Average Salary by Remote Option and Company Size")
    ax.legend(title="Company Size")
    ax.tick_params(axis="x", rotation=0)
    plt.tight_layout()
    plt.savefig(VIZ_FOLDER / "13_salary_remote_company.png", dpi=300, bbox_inches="tight")
    plt.close()


def main() -> None:
    """Generate all visualizations."""
    print("Task 4 Data Visualization")
    print()
    
    setup_folders()
    set_style()
    df = load_dataset()

    visualize_salary_distribution(df)
    visualize_salary_by_industry(df)
    visualize_salary_by_location(df)
    visualize_salary_by_company_size(df)
    visualize_industry_distribution(df)
    visualize_top_job_titles(df)
    visualize_location_distribution(df)
    visualize_remote_distribution(df)
    visualize_company_size_distribution(df)
    visualize_top_skills(df)
    visualize_monthly_postings(df)
    visualize_salary_over_time(df)
    visualize_salary_by_remote_and_size(df)

    print()
    print("All visualizations created successfully")
    print(f"Visualizations saved to {VIZ_FOLDER.name} folder")


if __name__ == "__main__":
    main()
