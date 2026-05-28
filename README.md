# Future Jobs & Salary Analysis Pipeline 🚀

An end-to-end Python data science pipeline that explores, cleans, analyzes, visualizes, and models employment trends and compensation structures in emerging technology and sustainability sectors (Artificial Intelligence, Green Technology, Blockchain, and Quantum Computing).

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](src/)
[![Pandas](https://img.shields.io/badge/Library-Pandas-orange.svg)](src/)
[![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-green.svg)](src/)

---

## 📋 Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Screen Demonstrations (Visualizations)](#screen-demonstrations-visualizations)
- [Pipeline Architecture & Schema](#pipeline-architecture--schema)
- [Model Diagnostics & Evaluation](#model-diagnostics--evaluation)
- [Skills Learned](#skills-learned)
- [Project Goals & Requirements](#project-goals--requirements)
- [Future Enhancements](#future-enhancements)
- [License](#license)
- [Author & Contact](#author--contact)
- [Contributing](#contributing)
- [Support & Contacts](#support--contacts)
- [Educational Value](#educational-value)

---

## ✨ Features

### 🧹 Data Cleaning & Preprocessing
* **Duplicate Removal:** Automatically identifies and filters out duplicate job postings.
* **Missing Value Imputation:**
  * Categorical missing entries are filled with `"Unknown"`.
  * Missing salaries are imputed using the column **median**.
  * Missing posting dates are filled using the column **mode**.
* **Type Normalization:** Coerces data types (e.g., date strings to datetimes) and standardizes text casing and whitespace.

### 📈 Statistical Analysis (EDA)
* **Descriptive Statistics:** Calculates count, mean, median, standard deviation, and percentiles.
* **Outlier Auditing:** Implements the Interquartile Range (IQR) method to isolate anomaly records.
* **Group Aggregation:** Compares salary trends across locations, industries, remote options, and company sizes.

### 🎨 Visual Analytics
* **High-Resolution Visualizations:** Generates 16 high-DPI Seaborn/Matplotlib charts.
* **Multi-Dimensional Graphs:** Outlines salary distributions, monthly hiring patterns, skills demand, and grouped comparisons.

### 🤖 Predictive Modeling
* **Linear Regression Pipeline:** Encodes categorical features and trains a multi-variable estimator to forecast salaries.
* **Model Diagnostic Reports:** Computes evaluation metrics ($R^2$, MAE, RMSE) and calculates feature coefficients.

---

## 📁 Project Structure

The project follows a clean, modular structure:

```
Project1/
├── README.md                           # Consolidated documentation & dashboard (This file)
├── .gitignore                          # Python-specific git ignore rules
├── requirements.txt                    # Project library requirements
│
├── data/
│   ├── future_jobs_dataset.csv         # Raw dataset (10,000 postings)
│   └── future_jobs_dataset_cleaned.csv # Standardized cleaned dataset
│
├── src/
│   ├── 01_data_exploration.py          # Task 1: Dataset exploration
│   ├── 02_data_cleaning.py             # Task 2: Missing values & format handling
│   ├── 03_exploratory_analysis.py      # Task 3: Statistical analysis & grouping
│   ├── 04_data_visualization.py        # Task 4: Matplotlib/Seaborn visualization suite
│   └── 05_prediction_model.py          # Task 5: ML modeling & evaluation
│
├── visualizations/
│   ├── 01_salary_distribution.png       # Salary frequency histogram
│   ├── 02_salary_by_industry.png       # Salary distribution across sectors
│   └── ... (16 charts total)
│
└── reports/
    ├── eda_summary.txt                 # EDA statistical findings
    └── model_report.txt                # ML metrics and scenario predictions
```

---

## 🔧 Requirements

### System Requirements
* **Python**: Version `3.8` or higher
* **Disk Space**: ~`50MB` available space

### Python Dependencies
* `pandas==2.0.0`
* `numpy==1.24.0`
* `scikit-learn==1.2.0`
* `matplotlib==3.7.0`
* `seaborn==0.12.0`

---

## 💻 Installation

### Step 1: Clone or Download the Project
```bash
cd Project1
```

### Step 2: Set Up Python Environment
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🚀 Usage

Run the scripts sequentially to execute the full data science pipeline:

```bash
# Task 1: Initial exploration of raw data schema
python src/01_data_exploration.py

# Task 2: Data cleaning and imputation
python src/02_data_cleaning.py

# Task 3: Run EDA statistical groupings
python src/03_exploratory_analysis.py

# Task 4: Generate all 16 visualizations
python src/04_data_visualization.py

# Task 5: Train model and write report
python src/05_prediction_model.py
```

---

## 📸 Screen Demonstrations (Visualizations)

Below are the 16 high-resolution charts generated throughout the execution of the pipeline (saved in the [visualizations/](visualizations/) folder):

### 💵 Salary & Compensation Insights

| 📊 Overall Salary Distribution | 💼 Salary by Industry |
| :---: | :---: |
| ![Overall Salary Distribution](visualizations/01_salary_distribution.png) | ![Salary by Industry](visualizations/02_salary_by_industry.png) |
| *Central tendency and frequency range centered around $150K.* | *Box plot comparison across AI, Blockchain, Green Tech, and Quantum.* |

| 📍 Salary by Location | 🏢 Salary by Company Size |
| :---: | :---: |
| ![Salary by Location](visualizations/03_salary_by_location.png) | ![Salary by Company Size](visualizations/04_salary_by_company_size.png) |
| *Geographic compensation profiles across 6 global tech hubs.* | *Impact of Small, Medium, and Large enterprises on base pay.* |

| 📅 Salary Trends Over Time | 🌐 Salary by Remote Status & Size |
| :---: | :---: |
| ![Salary Trends Over Time](visualizations/12_salary_over_time.png) | ![Salary by Remote Status & Size](visualizations/13_salary_remote_company.png) |
| *Scatter plot of job salaries tracked daily throughout the year 2025.* | *Grouped bar comparison demonstrating pay equity across configurations.* |

### 📊 Market Variables & Categorical Distributions

| 🥧 Job Industry Share | 🏆 Top 9 Job Titles |
| :---: | :---: |
| ![Job Industry Share](visualizations/05_industry_distribution.png) | ![Top 9 Job Titles](visualizations/06_top_job_titles.png) |
| *Pie chart demonstrating near-identical share (≈25% each) across sectors.* | *Horizontal bar chart indicating top roles by hiring posting counts.* |

| 🗺️ Postings by Location | 🏠 Remote Work Split |
| :---: | :---: |
| ![Postings by Location](visualizations/07_location_distribution.png) | ![Remote Work Split](visualizations/08_remote_distribution.png) |
| *Hiring postings frequency across 6 major global cities.* | *Pie chart displaying the 50.9% remote vs. 49.1% on-site split.* |

| 🏢 Enterprise Size Distribution | |
| :---: | :---: |
| ![Enterprise Size Distribution](visualizations/09_company_size_distribution.png) | |
| *Balanced distribution of postings across S/M/L business tiers.* | |

### 📈 Trends & Skills Demand

| 🛠️ Top 10 Most Common Skills | 📅 Monthly Postings Timeline |
| :---: | :---: |
| ![Top 10 Most Common Skills](visualizations/10_top_skills.png) | ![Monthly Postings Timeline](visualizations/11_monthly_postings.png) |
| *Demand frequencies for skills (Green Tech and emerging technologies lead).* | *Line plot highlighting hiring posting patterns across months of 2025.* |

### 🤖 Predictive Model Diagnostics

| 🎯 Feature Coefficients Importance | ⚖️ Actual vs. Predicted Salaries |
| :---: | :---: |
| ![Feature Coefficients Importance](visualizations/14_feature_importance.png) | ![Actual vs. Predicted Salaries](visualizations/15_actual_vs_predicted.png) |
| *Relative weight of features influencing the Linear Regression model.* | *Scatter comparison highlighting predictions clustering around $150K.* |

| 📉 Distribution of Residuals | |
| :---: | :---: |
| ![Distribution of Residuals](visualizations/16_residuals_distribution.png) | |
| *Error frequency distribution highlighting model generalization.* | |

---

## 🏗️ Pipeline Architecture & Schema

### Data Dictionary & Schema
The dataset consists of **10,000 records** from emerging tech sectors:

| Column Name | Data Type | Description |
| :--- | :--- | :--- |
| **`job_id`** | Integer | Unique identifier for each job posting |
| **`job_title`** | Categorical (String) | Name of the role (e.g., Data Scientist, Quantum Researcher) |
| **`industry`** | Categorical (String) | Emerging sector (AI, Blockchain, Green Tech, Quantum Computing) |
| **`location`** | Categorical (String) | Job location (6 major cities: NY, London, Tokyo, Singapore, Dubai, Berlin) |
| **`salary_usd`** | Numeric (Float/Int) | Annual base salary in USD |
| **`skills_required`**| Text (CSV String) | Key technical skills needed (e.g., TensorFlow, Quantum Algorithms) |
| **`remote_option`** | Categorical (Yes/No) | Denotes if the position offers remote work options |
| **`company_size`** | Categorical (S/M/L) | Enterprise size classification |
| **`posting_date`** | Temporal (Date) | Date of job advertisement (within the year 2025) |

---

## 🛠️ Detailed Walkthrough of the 5 Tasks

### 🔍 Task 1: Dataset Exploration & Initial Audit
* **Script File:** [01_data_exploration.py](src/01_data_exploration.py)
* **Goal:** Inspect schema, verify dimensions, and perform a structural assessment.
* **Findings:**
  * Dataset dimensions: **10,000 rows × 9 columns**.
  * Identifies 2 numeric features (`job_id`, `salary_usd`) and 7 textual/categorical columns.
  * Captures initial counts of missing values to inform cleaning policies in Task 2.

### 🧹 Task 2: Data Cleaning & Preprocessing
* **Script File:** [02_data_cleaning.py](src/02_data_cleaning.py)
* **Goal:** Resolve data anomalies and output a normalized, analytical-ready dataset.
* **Operations Executed:**
  * **Duplicate Removal:** Identifies and drops identical records.
  * **Missing Value Imputation:**
    * Fills text-based categorical columns with `"Unknown"` and strips padding whitespace.
    * Imputes missing `salary_usd` entries with the **median** value of the column.
    * Imputes missing `posting_date` fields with the **mode** (most frequent date).
  * **DataType Coercion:** Casts `posting_date` to `datetime64`, `job_id` and `salary_usd` to numeric formats.
  * **Text Normalization:** Standardizes casings for values in columns like `remote_option` and `company_size` (Title Case) and comma spacing for `skills_required`.
* **Output:** Saves the cleaned file to `data/future_jobs_dataset_cleaned.csv`.

### 📈 Task 3: Exploratory Data Analysis (EDA)
* **Script File:** [03_exploratory_analysis.py](src/03_exploratory_analysis.py)
* **Goal:** Uncover distributions, calculate statistics, and perform outlier analysis.
* **Key Observations:**
  * **Salaries:** Average salary sits at **$150,131.52 USD** (median **$150,398.50 USD**), spanning from $50,013 to $249,990 USD.
  * **Outlier Detection:** Applying the Interquartile Range (IQR) method:
$$\text{Lower Bound} = Q1 - 1.5 \times \text{IQR} = -\$23,248.88$$
$$\text{Upper Bound} = Q3 + 1.5 \times \text{IQR} = \$323,171.62$$
    There are **0 outliers** in the salary distribution, indicating a stable and evenly distributed salary envelope.
  * **Categorical Proportions:**
    * *Industries:* Uniformly spread across Quantum Computing (25.2%), Blockchain (25.0%), AI (24.9%), and Green Tech.
    * *Geographic:* Well-distributed across six cities with New York slightly leading at 16.9%.
    * *Remote Options:* Highly balanced with **50.9%** remote work and **49.1%** on-site.
  * **Skills Frequency:** Climate Data Analysis and Energy Modeling appear in 24.9% of postings, while Quantum Algorithms, TensorFlow, and Ethereum appear in approximately 17% each.
* **Output:** Summary saved in [reports/eda_summary.txt](reports/eda_summary.txt).

### 🎨 Task 4: High-Resolution Data Visualization
* **Script File:** [04_data_visualization.py](src/04_data_visualization.py)
* **Goal:** Model structural variables visually to clearly communicate underlying patterns.
* **Generated Assets:** Creates and exports **16 plots** in the [visualizations/](visualizations/) folder, categorised as follows:
  * **Salary Insights:** Distribution histogram (01), box plots by industry/location/company size (02, 03, 04), scatter plot over time (12), and remote-by-size comparison (13).
  * **Variable Splits:** Industry (05), top job titles (06), location counts (07), remote percentage (08), and company size distribution (09).
  * **Core Trends:** Top 10 skills demanded (10) and line plot of monthly posting counts (11).

### 🤖 Task 5: Predictive Modeling & Performance Analytics
* **Script File:** [05_prediction_model.py](src/05_prediction_model.py)
* **Goal:** Construct a multi-variable Linear Regression model to forecast salaries and assess predictive capabilities.
* **Data Processing & Encoding:**
  * Uses `LabelEncoder` to transform `industry`, `location`, `company_size`, and `job_title` into numerical targets.
  * Engineers `number_of_skills` from the raw skill strings.
  * Extracts remote status as binary (`is_remote`).
* **Train/Test Splitting:** Splitted using an 80/20 train-test ratio (`random_state=42`).
* **Performance Metrics:**
  
| Metric | Training Set | Testing Set |
| :--- | :--- | :--- |
| **Coefficient of Determination ($R^2$)** | `0.0005` | `-0.0011` |
| **Mean Absolute Error (MAE)** | \$49,629.78 USD | \$49,722.60 USD |
| **Root Mean Squared Error (RMSE)** | \$57,539.12 USD | \$57,475.63 USD |

> [!IMPORTANT]
  > **Model Diagnostics Insight:** The near-zero $R^2$ score indicates that the target variable (`salary_usd`) has a highly uniform distribution that is statistically independent of location, industry, or company size in this dataset. It demonstrates that under this scenario, compensation packages are standardized across sectors, and factors like tenure, specific credentials, or negotiation leverage (which are outside this feature set) would be required to predict individual salaries.

### Feature Coefficients (Importance)
* **Company Size:** `-1344.32`
* **Location:** `-342.34`
* **Remote Status:** `+303.51`
* **Job Title:** `+153.50`
* **Industry:** `-103.33`
* **Number of Skills:** `0.00`

### Scenario Predictions
* *Data Scientist in NY at Large Company, Remote (Yes):* **$151,197.82 USD**
* *Quantum Researcher in London at Large Company, Remote (No):* **$151,233.64 USD**
* *Smart Contract Engineer in Singapore at Medium Company, Remote (No):* **$149,871.82 USD**

---

## 📚 Skills Learned

This project demonstrates proficiency in the following data science competencies:

### 1. **Data Engineering & ETL**
- Imputation strategies for missing numerical/categorical data.
- Structured data cleaning, deduplication, and schema validation.
- Casting types and normalizing text inputs.

### 2. **Exploratory Data Analysis**
- Statistical thinking (standard deviations, percentiles, averages).
- Interquartile Range (IQR) outlier verification.
- Categorical aggregation and grouping analysis.

### 3. **Data Visualization**
- Formulating high-DPI plots with Seaborn and Matplotlib.
- Plotting distributions, box plots, grouped bars, and timelines.

### 4. **Machine Learning**
- Feature encoding using `LabelEncoder`.
- Basic feature engineering (extracting count parameters from string arrays).
- Training Linear Regression estimators.
- Evaluating regression boundaries using $R^2$, MAE, and RMSE.

---

## 🎯 Project Goals & Requirements

### Completed Deliverables
- [x] **Task 1:** Audit dataset columns, dimensions, and types.
- [x] **Task 2:** Resolve duplicates, clean strings, and impute missing values.
- [x] **Task 3:** Run basic descriptive statistics and test for outliers.
- [x] **Task 4:** Generate 13+ high-resolution PNG charts.
- [x] **Task 5:** Build and evaluate a multi-variable predictive model.

---
## 🎓 Skills & Methodologies Demonstrated
* **Machine Learning & Modeling:** Splitting datasets, training Linear Regression algorithms, feature coefficient mapping, model residuals diagnostics, and performance metric evaluations ($R^2$, MAE, RMSE).
* **Data Processing & ETL:** Deduplication patterns, datatype normalization, feature engineering, and custom categorical encodings (`LabelEncoder`).
* **Visual Storytelling & Design:** Formulating high-DPI box plots, histograms, grouped bar charts, and trends using Matplotlib/Seaborn.
* **Exploratory Data Analysis:** IQR outlier detection, data segmentation, aggregate calculations, and monthly pattern extraction.


## 🚀 Future Enhancements
* [ ] Implement advanced estimators (e.g. *Random Forest*, *Gradient Boosting*) to capture non-linear connections.
* [ ] Apply cross-validation splits to verify metric consistency.
* [ ] Implement feature scaling (StandardScaler/MinMaxScaler) to normalize inputs.
* [ ] Design an interactive web dashboard (e.g., Streamlit) to test live salary predictions.

---

## 📄 License
This project is licensed under the MIT License - see the LICENSE file for details.

---

## 🤝 Contributing
Contributions are welcome! Feel free to fork the repository, open issues, and submit pull requests to enhance the project.

---


## 👤 Author & Portfolio

* **Marlvin Basera**
  * 📧 **Email:** [marlvin.basera@gmail.com](mailto:baseramarlvin@gmail.com)
  * 💼 **LinkedIn:** [https://www.linkedin.com/in/marlvin-basera-359939286](https://www.linkedin.com/in/marlvin-basera-359939286)
  * **GitHub:** [github.com/marlvin-basera](https://github.com/basobaso03)
---

## 🎓 Educational Value
This project demonstrates proficiency in building end-to-end data pipelines, cleaning raw CSV sheets, visual storytelling through graphics, and testing predictive models.

---

**Last Updated**: May 28, 2026  
**Version**: 1.0.0
