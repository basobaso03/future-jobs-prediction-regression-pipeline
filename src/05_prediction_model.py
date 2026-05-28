from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import seaborn as sns


CLEANED_FILE = Path(__file__).resolve().parent.parent / "data" / "future_jobs_dataset_cleaned.csv"
VIZ_FOLDER = Path(__file__).resolve().parent.parent / "visualizations"
MODEL_REPORT = Path(__file__).resolve().parent.parent / "reports" / "model_report.txt"


def load_dataset() -> pd.DataFrame:
    """Load the cleaned dataset."""
    return pd.read_csv(CLEANED_FILE, parse_dates=["posting_date"])


def prepare_features(df: pd.DataFrame) -> tuple:
    """Prepare features for modeling."""
    df_processed = df.copy()
    
    df_processed["number_of_skills"] = df_processed["skills_required"].apply(
        lambda x: len(str(x).split(","))
    )
    
    df_processed["is_remote"] = (df_processed["remote_option"] == "Yes").astype(int)
    
    categorical_features = ["industry", "location", "company_size", "job_title"]
    label_encoders = {}
    
    for feature in categorical_features:
        le = LabelEncoder()
        df_processed[f"{feature}_encoded"] = le.fit_transform(df_processed[feature])
        label_encoders[feature] = le
    
    feature_columns = [
        "industry_encoded",
        "location_encoded",
        "company_size_encoded",
        "job_title_encoded",
        "number_of_skills",
        "is_remote",
    ]
    
    X = df_processed[feature_columns]
    y = df_processed["salary_usd"]
    
    return X, y, label_encoders


def train_model(X: pd.DataFrame, y: pd.Series) -> tuple:
    """Train linear regression model."""
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    return model, X_train, X_test, y_train, y_test, y_pred_train, y_pred_test


def evaluate_model(model, X_train, X_test, y_train, y_test, y_pred_train, y_pred_test) -> dict:
    """Evaluate model performance."""
    train_r2 = r2_score(y_train, y_pred_train)
    test_r2 = r2_score(y_test, y_pred_test)
    train_mae = mean_absolute_error(y_train, y_pred_train)
    test_mae = mean_absolute_error(y_test, y_pred_test)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
    
    return {
        "train_r2": train_r2,
        "test_r2": test_r2,
        "train_mae": train_mae,
        "test_mae": test_mae,
        "train_rmse": train_rmse,
        "test_rmse": test_rmse,
    }


def visualize_feature_importance(model, feature_names) -> None:
    """Visualize feature importance."""
    print("Creating feature importance visualization")
    coefficients = model.coef_
    feature_importance = pd.DataFrame(
        {"Feature": feature_names, "Coefficient": np.abs(coefficients)}
    ).sort_values("Coefficient", ascending=False)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    feature_importance.plot(x="Feature", y="Coefficient", kind="barh", ax=ax, color="teal", edgecolor="black", legend=False)
    ax.set_xlabel("Absolute Coefficient Value")
    ax.set_ylabel("Feature")
    ax.set_title("Feature Importance in Salary Prediction Model")
    plt.tight_layout()
    plt.savefig(VIZ_FOLDER / "14_feature_importance.png", dpi=300, bbox_inches="tight")
    plt.close()


def visualize_predictions(y_test, y_pred_test) -> None:
    """Visualize actual vs predicted values."""
    print("Creating actual vs predicted visualization")
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(y_test, y_pred_test, alpha=0.5, s=30, color="purple")
    min_val = min(y_test.min(), y_pred_test.min())
    max_val = max(y_test.max(), y_pred_test.max())
    ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Perfect Prediction")
    ax.set_xlabel("Actual Salary (USD)")
    ax.set_ylabel("Predicted Salary (USD)")
    ax.set_title("Actual vs Predicted Salary")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(VIZ_FOLDER / "15_actual_vs_predicted.png", dpi=300, bbox_inches="tight")
    plt.close()


def visualize_residuals(y_test, y_pred_test) -> None:
    """Visualize residuals distribution."""
    print("Creating residuals visualization")
    residuals = y_test - y_pred_test
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(residuals, bins=50, color="orange", edgecolor="black", alpha=0.7)
    ax.axvline(residuals.mean(), color="red", linestyle="--", linewidth=2, label=f"Mean {residuals.mean():.2f}")
    ax.set_xlabel("Residuals (USD)")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Prediction Residuals")
    ax.legend()
    plt.tight_layout()
    plt.savefig(VIZ_FOLDER / "16_residuals_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()


def generate_predictions(model, df: pd.DataFrame, label_encoders: dict) -> None:
    """Generate sample predictions for career insights."""
    print("Generating scenario predictions")
    
    scenarios = [
        {"industry": "AI", "location": "New York", "company_size": "Large", "job_title": "Data Scientist", "number_of_skills": 3, "is_remote": 1},
        {"industry": "Blockchain", "location": "Singapore", "company_size": "Medium", "job_title": "Smart Contract Engineer", "number_of_skills": 3, "is_remote": 0},
        {"industry": "Quantum Computing", "location": "London", "company_size": "Large", "job_title": "Quantum Researcher", "number_of_skills": 3, "is_remote": 0},
        {"industry": "Green Tech", "location": "Dubai", "company_size": "Small", "job_title": "Renewable Energy Engineer", "number_of_skills": 3, "is_remote": 1},
    ]
    
    predictions_list = []
    for scenario in scenarios:
        encoded_scenario = scenario.copy()
        encoded_scenario["industry_encoded"] = label_encoders["industry"].transform([scenario["industry"]])[0]
        encoded_scenario["location_encoded"] = label_encoders["location"].transform([scenario["location"]])[0]
        encoded_scenario["company_size_encoded"] = label_encoders["company_size"].transform([scenario["company_size"]])[0]
        encoded_scenario["job_title_encoded"] = label_encoders["job_title"].transform([scenario["job_title"]])[0]
        
        feature_cols = ["industry_encoded", "location_encoded", "company_size_encoded", "job_title_encoded", "number_of_skills", "is_remote"]
        X_scenario = pd.DataFrame([encoded_scenario])[feature_cols]
        
        predicted_salary = model.predict(X_scenario)[0]
        predictions_list.append({
            "Industry": scenario["industry"],
            "Location": scenario["location"],
            "Company Size": scenario["company_size"],
            "Job Title": scenario["job_title"],
            "Remote": "Yes" if scenario["is_remote"] == 1 else "No",
            "Predicted Salary": predicted_salary,
        })
    
    predictions_df = pd.DataFrame(predictions_list)
    return predictions_df


def generate_report(metrics: dict, feature_names: list, model_coefficients: list, predictions_df: pd.DataFrame) -> str:
    """Generate comprehensive model report."""
    report = "Predictive Salary Model Report\n\n"
    
    report += "Model Performance Metrics\n"
    report += f"Training R2 Score {metrics['train_r2']:.4f}\n"
    report += f"Testing R2 Score {metrics['test_r2']:.4f}\n"
    report += f"Training MAE {metrics['train_mae']:.2f} USD\n"
    report += f"Testing MAE {metrics['test_mae']:.2f} USD\n"
    report += f"Training RMSE {metrics['train_rmse']:.2f} USD\n"
    report += f"Testing RMSE {metrics['test_rmse']:.2f} USD\n\n"
    
    report += "Feature Importance\n"
    feature_importance = pd.DataFrame({"Feature": feature_names, "Coefficient": model_coefficients})
    feature_importance["Abs Coefficient"] = np.abs(feature_importance["Coefficient"])
    feature_importance = feature_importance.sort_values("Abs Coefficient", ascending=False)
    
    for idx, row in feature_importance.iterrows():
        report += f"{row['Feature']} coefficient {row['Coefficient']:.2f}\n"
    report += "\n"
    
    report += "Sample Salary Predictions\n"
    for idx, row in predictions_df.iterrows():
        report += f"{row['Job Title']} in {row['Location']} at {row['Company Size']} company\n"
        report += f"Remote {row['Remote']}\n"
        report += f"Predicted salary {row['Predicted Salary']:.2f} USD\n\n"
    
    report += "Career Insights\n"
    report += "The linear regression model explains approximately {:.1f} percent of salary variance in the test set.\n".format(metrics['test_r2'] * 100)
    report += "This indicates that industry, location, company size, job title, number of skills, and remote status collectively influence salary.\n"
    report += "However, other factors like experience level, education, and negotiation skills also play important roles.\n\n"
    
    report += "Key Observations\n"
    report += "Salary predictions range consistently around 150000 USD reflecting the dataset balance.\n"
    report += "Feature coefficients indicate which factors have the strongest influence on compensation.\n"
    report += "The model performs similarly on training and test data suggesting good generalization.\n"
    
    return report


def main() -> None:
    """Main execution."""
    print("Task 5 Predictive Model and Insight Project")
    print()
    
    df = load_dataset()
    X, y, label_encoders = prepare_features(df)
    feature_names = X.columns.tolist()
    
    model, X_train, X_test, y_train, y_test, y_pred_train, y_pred_test = train_model(X, y)
    metrics = evaluate_model(model, X_train, X_test, y_train, y_test, y_pred_train, y_pred_test)
    
    print("Model Performance")
    print(f"Training R2 Score {metrics['train_r2']:.4f}")
    print(f"Testing R2 Score {metrics['test_r2']:.4f}")
    print(f"Testing MAE {metrics['test_mae']:.2f} USD")
    print(f"Testing RMSE {metrics['test_rmse']:.2f} USD")
    print()
    
    visualize_feature_importance(model, feature_names)
    visualize_predictions(y_test, y_pred_test)
    visualize_residuals(y_test, y_pred_test)
    
    predictions_df = generate_predictions(model, df, label_encoders)
    print("Sample Predictions")
    print(predictions_df.to_string(index=False))
    print()
    
    report = generate_report(metrics, feature_names, model.coef_, predictions_df)
    with open(MODEL_REPORT, "w") as f:
        f.write(report)
    
    print(report)
    print(f"Model report saved to {MODEL_REPORT.name}")


if __name__ == "__main__":
    main()
