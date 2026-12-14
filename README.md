# Customer Churn Prediction AI

**An end-to-end machine learning portfolio project for telecom customer churn analysis and risk scoring.**

**Developer:** Muhammad Annas Bukhari

**GitHub:** [annasbukhari](https://github.com/annasbukhari)

**Repository:** [customer-churn-prediction-ai](https://github.com/annasbukhari/customer-churn-prediction-ai)

**Live demo:** [Try the Streamlit dashboard](https://customer-churn-ai-annasbukhari.streamlit.app/)

**Project showcase:** [One-page project summary with results and screenshots](https://annas-churn-ai.netlify.app)

## Overview

Customer churn prediction helps a business identify customers who may be at risk of leaving. A risk ranking can help teams prioritize customer support or retention outreach. It does not establish why a customer leaves, and predictions should be evaluated alongside business costs and customer outcomes.

This project uses the IBM Telco Customer Churn sample dataset to build and inspect a complete workflow: exploratory analysis, data cleaning, model comparison, explainability, individual customer predictions, and a Streamlit dashboard available locally and through the public Streamlit Community Cloud demo.

## Problem statement

Customer churn reduces recurring revenue and increases the effort required to replace departing customers. This project explores whether historical telecom customer attributes can help rank customers by churn risk, so a business team can prioritize follow-up. A model score is a decision-support signal; it does not explain the cause of churn or guarantee that an intervention will retain a customer.

## Business objectives

- Explore and validate the supplied telecom churn data before modeling.
- Build a reproducible preprocessing and model-comparison workflow.
- Evaluate a selected model on a held-out test split using more than accuracy alone.
- Make model behavior inspectable through feature importance and customer-level sensitivity analysis.
- Present historical patterns and individual risk scoring through the local dashboard and its public Streamlit Community Cloud demo.

## Project features

- Exploratory data analysis with saved charts and a written report.
- Reproducible cleaning and validation, with the raw dataset kept separate.
- Comparison of Logistic Regression, Decision Tree, and Random Forest pipelines.
- Cross-validation and held-out test evaluation.
- Permutation feature importance and descriptive segment analysis.
- Validated single-customer prediction with risk bands and sensitivity explanations.
- Rule-based retention suggestions, clearly separated from model output.
- Six-page Streamlit dashboard for business overview, predictions, risk, explainability, recommendations, and model performance.
- SHA-256 integrity checks for the approved model and source datasets.
- Unit and dashboard tests, including an isolated full-regression runner.

## Dataset

The project uses the IBM Telco Customer Churn sample: **7,043 customers and 21 columns**.

- [IBM public sample repository](https://github.com/IBM/telco-customer-churn-on-icp4d)
- [Kaggle dataset reference](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

Exploratory analysis found 11 whitespace-only values in TotalCharges. All 11 rows have zero tenure. The cleaning step fills these values with 0.00 and records this as an assumption based on the observed data pattern, not as a confirmed billing rule. The raw CSV is retained separately from the cleaned copy.

## Machine learning workflow

1. **Explore:** Inspect dataset shape, types, missing and blank values, duplicates, churn balance, and churn patterns across customer groups.
2. **Clean and validate:** Clean a copy of the source data, convert TotalCharges to numeric, apply the project schema, and run validation rules before saving the processed dataset.
3. **Prepare features:** Use 19 input features; exclude customerID and use Churn as the target. Split the data into an 80% training set and a 20% test set with stratification and random_state 42.
4. **Train and compare:** Fit preprocessing and classifiers within scikit-learn pipelines. Use five-fold stratified cross-validation on training data to compare Logistic Regression, Decision Tree, and Random Forest. The model choice is based on cross-validation F1, not on the held-out test results.
5. **Evaluate once on held-out data:** Evaluate the selected model on 1,409 test customers at the fixed 0.50 decision threshold.
6. **Explain and apply:** Calculate permutation feature importance, review descriptive customer segments, validate individual customer input, and present results through the dashboard.

The numeric fields are tenure, MonthlyCharges, and TotalCharges. The remaining 16 inputs are categorical, including SeniorCitizen. The pipelines impute missing values and one-hot encode categories; Logistic Regression also scales numeric features. Class weights are balanced to account for class imbalance.

## Project architecture

```mermaid
flowchart LR
    raw["IBM Telco sample CSV"] --> eda["Day 1: exploratory analysis"]
    raw --> prep["Day 2: clean and validate"]
    prep --> clean["Processed customer dataset"]
    clean --> train["Day 3: train and compare models"]
    train --> model["Saved scikit-learn pipeline and metadata"]
    model --> explain["Day 4: model explainability"]
    clean --> explain
    model --> predict["Day 5: individual prediction"]
    model --> dashboard["Day 6: Streamlit dashboard"]
    clean --> dashboard
    eda --> artifacts["Reports and charts"]
    train --> artifacts
    explain --> artifacts
```

## Model performance

The selected Random Forest scored the following on the held-out test split:

| Metric | Test result |
|---|---:|
| Accuracy | 75.09% |
| Precision | 52.04% |
| Recall | 78.61% |
| F1-score | 62.62% |
| ROC-AUC | 84.20% |

These results describe one fixed test split from this sample dataset. The class-weighted model scores are **not calibrated real-world churn probabilities**. Use them to rank and compare customers, not as literal likelihood estimates. The 0.50 threshold determines the Yes/No class prediction; the dashboard's risk bands (Low below 0.35, Medium from 0.35 to below 0.65, High at or above 0.65) are separate presentation categories.

## Explainability and business use

Permutation importance on the held-out test set ranked Contract, tenure, and InternetService among the strongest predictive features. This measures how the model's predictive performance changes when feature values are shuffled; it does not show causation.

The project also includes descriptive segment analysis and one-feature-at-a-time sensitivity explanations for individual predictions. These explain model behavior, not the cause of churn. Retention suggestions are rule-based ideas and are not guaranteed to reduce churn; a business should test interventions with appropriate controls.

## Streamlit dashboard

The dashboard has six pages:

1. **Business Overview** — historical churn and model risk ranking on the held-out test split.
2. **Customer Prediction** — validated form for the 19 model inputs.
3. **Risk Assessment** — Low, Medium, and High model-score bands.
4. **Explainability** — global permutation importance and individual sensitivity analysis.
5. **Retention Recommendations** — rule-based suggestions based on customer attributes.
6. **Model Performance** — saved evaluation metrics and charts.

Before enabling predictions, the dashboard verifies the approved model fingerprint, the raw dataset fingerprint, and that the cleaned dataset matches the cleaning process. If verification fails, predictions are disabled. The dashboard is available locally and through the public Streamlit Community Cloud demo. The public demo requires no authentication; use sample inputs only and avoid personal or confidential customer data.

### Dashboard screenshots

These genuine screenshots were captured from the running Streamlit dashboard. The sidebar showed the approved model and dataset integrity checks as verified. The customer prediction uses the project's documented Sample A; its displayed score is a model ranking signal, not a calibrated churn probability.

<details>
<summary>Business Overview</summary>

![Business Overview page showing historical churn and model risk distribution](screenshots/business-overview.jpeg)
</details>

<details>
<summary>Individual Customer Prediction</summary>

![Customer prediction page with the documented Sample A prediction](screenshots/customer-prediction.jpeg)
</details>

<details>
<summary>Risk Assessment</summary>

![Risk Assessment page showing score bands and sample customer risk](screenshots/risk-assessment.jpeg)
</details>

<details>
<summary>Explainability</summary>

![Explainability page showing permutation feature importance and sample sensitivity analysis](screenshots/explainability.jpeg)
</details>

<details>
<summary>Retention Recommendations</summary>

![Retention Recommendations page showing rule-based suggestions for Sample A](screenshots/retention-recommendations.jpeg)
</details>

<details>
<summary>Model Performance</summary>

![Model Performance page showing held-out test metrics and model comparison](screenshots/model-performance.jpeg)
</details>


### Streamlit Community Cloud deployment

**Live demo:** [Open Customer Churn Prediction AI](https://customer-churn-ai-annasbukhari.streamlit.app/)

**Deployment status: live and verified.** The app is deployed from the `main` branch with `day6_dashboard.py` as its entrypoint. The successful Community Cloud build used Python 3.12.16, scikit-learn 1.9.1, and Streamlit 1.68.0. All six dashboard pages loaded, the dashboard showed model and dataset integrity as verified, and Sample A returned a churn prediction of **Yes** with a **High** risk band (model score 0.8726). The score is a ranking signal, not a calibrated real-world churn probability.

**Community Cloud note:** Community Cloud is free, but it has resource limits that can change. Apps without traffic for 12 hours go to sleep and need to be woken by a visitor. It suits portfolio demos; resource limits may affect app performance. See [Streamlit Community Cloud limits and app hibernation](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app).

## Technologies

- **Language:** Python 3.12
- **Data analysis:** pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Machine learning:** scikit-learn
- **Model persistence:** Joblib
- **Dashboard:** Streamlit
- **Testing:** pytest (install separately; it is not listed in requirements.txt)

## Project structure

~~~text
.
├── .streamlit/
│   └── config.toml
├── dataset/
│   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv
│   └── processed/
│       └── telco_churn_cleaned.csv
├── models/
│   ├── best_model.joblib
│   └── best_model_metadata.json
├── outputs/
│   ├── confusion_matrix_decision_tree.png
│   ├── confusion_matrix_logistic_regression.png
│   ├── confusion_matrix_random_forest.png
│   ├── day3_model_comparison.csv
│   ├── day4_feature_importance.png
│   ├── day4_permutation_importance.csv
│   ├── day4_segment_analysis.csv
│   ├── day5_reference_profile.json
│   ├── model_comparison.png
│   └── roc_curve_comparison.png
├── reports/
│   ├── 01_churn_distribution.png
│   ├── 02_monthly_charges_histogram.png
│   ├── 03_total_charges_histogram.png
│   ├── 04_tenure_histogram.png
│   ├── 05_churn_by_contract.png
│   ├── 06_churn_by_internet_service.png
│   ├── day1_eda_report.txt
│   ├── day2_cleaning_report.txt
│   ├── day3_model_comparison.txt
│   ├── day4_explainability_report.md
│   └── day5_prediction_report.md
├── screenshots/
│   ├── business-overview.jpeg
│   ├── customer-prediction.jpeg
│   ├── explainability.jpeg
│   ├── model-performance.jpeg
│   ├── retention-recommendations.jpeg
│   └── risk-assessment.jpeg
├── src/
│   ├── __init__.py
│   ├── day6_dashboard_data.py
│   ├── explainability.py
│   ├── model_training.py
│   ├── prediction.py
│   └── preprocessing.py
├── tests/
│   ├── test_day1_eda.py
│   ├── test_day2_preprocessing.py
│   ├── test_day3_model_training.py
│   ├── test_day4_explainability.py
│   ├── test_day5_prediction.py
│   └── test_day6_dashboard.py
├── day1_eda.py
├── day2_preprocessing.py
├── day3_train.py
├── day4_explain.py
├── day5_predict.py
├── day6_dashboard.py
├── day6_isolated_regression.py
├── requirements.txt
└── README.md
~~~

## Installation

The following commands are for Windows PowerShell with Python 3.12 installed.

~~~powershell
# From the project folder
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
~~~

## Run locally

### Run the Streamlit dashboard

The repository includes the saved model and datasets required by the dashboard.

~~~powershell
streamlit run day6_dashboard.py
~~~

Open the local URL shown in the terminal (usually http://localhost:8501). Stop the app with Ctrl+C.

### Run the individual-customer prediction demo

~~~powershell
python day5_predict.py
~~~

To predict from a JSON file containing all 19 model features:

~~~powershell
python day5_predict.py --customer path\to\customer.json
~~~

### Run the workflow scripts

From the project root, run the stages in order:

~~~powershell
python day1_eda.py
python day2_preprocessing.py
python day3_train.py
python day4_explain.py
python day5_predict.py
~~~

Training with day3_train.py regenerates the saved model. The dashboard checks the saved model against its approved SHA-256 fingerprint and will disable predictions if that artifact no longer matches. Preserve the provided model artifact for the dashboard, or deliberately update the approved fingerprint as part of a reviewed model refresh.

## Tests

Install pytest separately, then run the isolated full suite:

~~~powershell
python -m pip install pytest
python day6_isolated_regression.py
~~~

The runner executes historical tests in a temporary project copy because some earlier test suites regenerate reports or the model artifact. It checks that the real project remains unchanged after the run.

## Future improvements

- Evaluate performance on newer or time-based customer cohorts when suitable data is available.
- Calibrate model scores and choose decision thresholds using documented business costs.
- Test retention actions with controlled experiments before treating recommendations as effective.
- Add monitoring for data quality and model drift before any production use.
- If the dashboard is deployed for business users, review authentication, privacy, and data-handling requirements for that deployment.

## Limitations

- The dataset is a static sample; it does not establish how the model will perform on current customers or future periods.
- The test results are from a single stratified hold-out split.
- Balanced class weights affect model scores; probability calibration is not implemented.
- Risk bands are presentation thresholds, not statistically validated business segments.
- Feature importance and customer sensitivity results are not causal explanations.
- Retention suggestions are hypotheses and should be tested before operational use.
- The public demo has no authentication or production monitoring and is intended for portfolio evaluation, not customer data.

## 👨‍💻 Author

**Muhammad Annas Bukhari** — Original Project Author

Aspiring Data Analyst | Python Developer | Machine Learning Enthusiast

- **GitHub Profile:** [annasbukhari](https://github.com/annasbukhari)
- **Project:** Customer Churn Prediction AI
- **Showcase page:** [annas-churn-ai.netlify.app](https://annas-churn-ai.netlify.app)
