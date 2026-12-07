# Customer Churn Prediction AI

An end-to-end telecom customer churn project covering data exploration, cleaning, model training, explainability, individual predictions, and an interactive Streamlit dashboard.

## Project status

**Days 1–6 implemented.** The repository includes the full workflow and supporting reports, charts, saved model, and tests. See the day-by-day sections below for methods, assumptions, and limitations.

## Model performance

| Metric | Held-out test result |
|---|---:|
| Accuracy | 75.09% |
| Precision | 52.04% |
| Recall | 78.61% |
| F1-score | 62.62% |
| ROC-AUC | 84.20% |

These results are from a stratified 20% test split (1,409 customers). The model score is not a calibrated real-world churn probability; use it to rank customers, not as a literal likelihood.

## Run the dashboard

Use Python 3.12 and install the dependencies in `requirements.txt`. From the project root:

```powershell
python -m pip install -r requirements.txt
streamlit run day6_dashboard.py
```

The dashboard runs locally at `http://localhost:8501`. For the full test suite, use `python day6_isolated_regression.py`; it runs historical tests in a temporary project copy so generated and approved files in the working project are preserved.

## Technology

Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Joblib, Streamlit, and pytest.

## Dataset

The project uses the IBM Telco Customer Churn sample (7,043 rows). Source details and the raw file fingerprint are documented in the Day 1 section. The raw dataset is kept separate from the cleaned copy.

## Limitations

- Model scores are not calibrated probabilities.
- Risk bands are presentation thresholds, not statistically validated business segments.
- Explanations are predictive/descriptive, not causal.
- Retention suggestions are hypotheses that need business testing.
- The dashboard is intended for local use and has no authentication.

---

## Day 1: Exploratory data analysis
## 6. Key Day 1 findings (all computed by the script)

- 7,043 rows x 21 columns, matching the expected shape.
- 0 NaN missing values, but **11 blank values (a single space) in `TotalCharges`**. All 11 rows have `tenure = 0`.
- Because of those blanks, `TotalCharges` initially loads as text. Day 2 converts it to a numeric type after handling the blank values.
- `SeniorCitizen` is stored as 0/1 integers but is really a Yes/No category.
- 0 duplicate rows and 0 duplicate `customerID`s.
- Churn: No = 5,174 (73.46%), Yes = 1,869 (26.54%), so the classes are imbalanced.
- Churn rate by contract: Month-to-month 42.71%, One year 11.27%, Two year 2.83%.
- Churn rate by internet service: Fiber optic 41.89%, DSL 18.96%, No internet 7.40%.
- Median tenure: churned 10 months vs stayed 38 months.

See `reports/day1_eda_report.txt` for the full report, where every line is labelled `[FINDING]` (computed) or `[ASSUMPTION]` (interpretation).

---

## 7. Learning guide (beginner-friendly)

### What is EDA?
Exploratory Data Analysis is getting to know your data before you do anything with it. You look at its size,
its columns, what kind of values it has, what is missing or broken, and what patterns stand out, using tables
and charts. It is like inspecting a used car before you buy it.

### Why do data scientists do EDA before training a model?
A model learns whatever the data shows it, including mistakes. EDA catches problems early (for example, the
11 blank `TotalCharges` values would crash or silently break training), shows which features look useful
(contract type, tenure), and reveals traps such as class imbalance that change how you should judge a model later.
"Garbage in, garbage out."

### What are rows and columns?
A dataset is a table. Each **row** is one example (here, one customer). Each **column** is one piece of
information about every example (here, things like `gender`, `tenure`, `MonthlyCharges`).
This dataset has 7,043 rows (customers) and 21 columns.

### What are numerical and categorical features?
- **Numerical**: numbers where math makes sense, like `tenure` (months) or `MonthlyCharges` (dollars).
  You can average them.
- **Categorical**: labels from a fixed set of groups, like `Contract` (Month-to-month / One year / Two year)
  or `gender`. You count them instead of averaging them.
- Watch out: `SeniorCitizen` uses numbers (0/1) but is a category, and `TotalCharges` is a number
  that was loaded as text. Type on screen does not always equal meaning.

### What are missing values?
Cells with no data. pandas shows them as `NaN` and finds them with `isna()`. Some missing values are
**hidden**: here `TotalCharges` has cells containing just a space `" "`. pandas does not count that as
missing, so `isna()` reports 0, and we had to search for blank strings explicitly.

### What are duplicate records?
Rows that appear more than once. They make some customers count double and can make a model look better
than it really is. We checked both fully identical rows and repeated `customerID`s: there are none.

### What is a target variable?
The column you want the model to predict. All other columns are inputs (features) the model uses to make
that prediction.

### Why is Churn the target variable?
The business question is "Which customers are going to leave?". `Churn` (Yes/No) records whether each
customer left, so it is exactly the answer we want a model to learn to predict. Predicting churn early lets a
company act (offers, support) before the customer leaves.

### What insights do the charts give? (facts first, then interpretation)
1. **Churn distribution**: about 1 in 4 customers churned (26.5%). The classes are imbalanced, so a model that
   always says "No" would already be 73% accurate. That is why accuracy alone will be misleading later.
2. **Monthly charges**: a large group pays around $20 (mostly customers without internet), and another spread
   sits between $70 and $110. Churned customers appear more often in the higher range (median $79.65 vs $64.43).
3. **Total charges**: right-skewed (many small totals, few large). Churned customers tend to have smaller totals,
   which fits with them leaving early.
4. **Tenure**: two peaks, brand-new customers and customers at the 72-month maximum. Churn is concentrated in
   the first months (median tenure 10 vs 38 months).
5. **Churn by contract**: month-to-month customers churn at 42.7%, two-year customers at 2.8%.
6. **Churn by internet service**: fiber optic customers churn at 41.9%, much higher than DSL (19.0%).
   *Assumption:* this could relate to price or service quality, but Day 1 does not prove why.

Remember: these are correlations. They show *what* happens together, not *why*.

### Important Python and pandas functions used

| Code | What it does |
|---|---|
| `Path(__file__).resolve().parent` | pathlib: finds the folder the script lives in, so paths work on any computer |
| `pd.read_csv(path)` | reads the CSV into a DataFrame (a table in memory) |
| `df.head()` / `df.tail()` | first / last 5 rows |
| `df.shape` | `(rows, columns)` |
| `df.columns` | the column names |
| `df.dtypes` | the data type of each column (int64, float64, str/object) |
| `df.info()` | summary: types, non-null counts, memory use |
| `df.isna().sum()` | number of missing (NaN) values per column |
| `.astype(str).str.strip().eq("")` | turns values into text, removes spaces, checks for empty text (finds hidden blanks) |
| `df.duplicated().sum()` | number of rows that repeat an earlier row |
| `df.nunique()` / `.unique()` | how many / which distinct values a column has |
| `df.select_dtypes(include="number")` | picks the numeric columns |
| `pd.to_numeric(s, errors="coerce")` | converts text to numbers; anything that cannot convert becomes NaN (used only on a temporary copy for statistics) |
| `df.describe()` | count, mean, std, min, quartiles, max |
| `s.skew()` | how lopsided a distribution is (0 = symmetric) |
| `s.value_counts(normalize=True)` | counts per category (or percentages with `normalize=True`) |
| `pd.crosstab(a, b)` | table counting combinations of two columns (e.g. Contract x Churn) |
| `pd.cut(...)` | groups numbers into ranges (tenure buckets) |
| `df.groupby(col).median()` | median per group (churned vs stayed) |
| `sns.countplot` / `sns.histplot` | seaborn bar chart of counts / histogram |
| `fig.savefig(path, dpi=150)` | saves a chart as a PNG image |
| `try / except FileNotFoundError` | catches a missing file and prints a helpful message instead of crashing |

---

# Day 2: Data cleaning and validation

Day 2 cleans a **copy** of the data and saves it as a separate file. The raw CSV and every Day 1 file stay unchanged.

## New files

```
customer-churn-ai/
â”œâ”€â”€ src/
â”‚   â”œâ”€â”€ __init__.py                       # makes src/ an importable package
â”‚   â””â”€â”€ preprocessing.py                  # reusable cleaning + validation functions
â”œâ”€â”€ day2_preprocessing.py                 # Day 2 runner (run this)
â”œâ”€â”€ tests/test_day2_preprocessing.py      # focused Day 2 tests
â”œâ”€â”€ dataset/processed/telco_churn_cleaned.csv   # generated
â””â”€â”€ reports/day2_cleaning_report.txt            # generated
```

No new dependencies: `requirements.txt` is unchanged.

## Run Day 2 (PowerShell, from the project root, `.venv` active)

```powershell
python day2_preprocessing.py
python day6_isolated_regression.py   # full suite in a temporary copy
python -m pytest tests\test_day2_preprocessing.py -v   # Day 2 tests only
```

Note: the Day 1 test `test_script_runs_from_project_root_and_keeps_csv_unchanged` re-runs `day1_eda.py`,
which rewrites the Day 1 charts and report (the report's "Generated" timestamp changes). Their content stays the same.
The untouched originals are kept in the Day 1 checkpoint ZIP.

## What Day 2 does

1. Loads the raw CSV read-only and records its SHA-256 fingerprint.
2. Trims spaces around text values (only the 11 blank `" "` TotalCharges cells are affected).
3. Fills the 11 blank `TotalCharges` values with **0.00** (`BLANK_TOTALCHARGES_STRATEGY = "zero"` in `src/preprocessing.py`;
   `"drop"` and `"monthly"` are also available). All 7,043 rows are kept.
4. Converts `TotalCharges` from text to `float64` (any non-number stops the run with an error).
5. Applies one type schema (`DTYPE_SCHEMA`): `customerID` string, `tenure` int64, charges float64, the 17 label columns `category`.
6. Checks 10 validation rules. The report is always written; the cleaned CSV is saved only if every rule passes.

Load the cleaned data in later work with `load_cleaned_dataset()`, which restores the column types (a CSV file cannot store them).

## Important assumptions and notes

- **Zero imputation is an assumption.** It is based on the pattern observed in this dataset: all 11 blank rows have
  tenure 0, and elsewhere TotalCharges is almost exactly tenure x MonthlyCharges (median ratio 1.000). It is not a
  confirmed fact about the company's billing system.
- **Rule 6 (TotalCharges = 0 where tenure = 0) is dataset-specific.** It checks this cleaning step on this file.
  It is not a universal business rule (a real company might charge a setup fee before the first month).
- **SeniorCitizen** keeps its 0/1 values and is typed `category` on Day 2. Future ML preprocessing must handle it
  explicitly: it is already 0/1, so it must not be scaled like a continuous number or encoded twice.

## Learning guide: Day 2 concepts

- **Data cleaning**: fixing problems in the data (blanks, wrong types) so later steps get reliable input,
  without inventing information.
- **Imputation vs dropping**: imputation fills a missing value with a reasoned estimate; dropping removes the row.
  Here, filling with 0 keeps all customers and matches the observed pattern; dropping would lose 11 non-churners.
- **Data types**: tell pandas what a column *is*. `float64` allows maths on TotalCharges; `category` marks a column as
  a fixed set of labels and uses less memory; values do not change.
- **Validation**: automatic checks that prove the cleaning did only what it was meant to do. Rule 9 compares every
  cell with the raw file, so an accidental change anywhere would be caught.
- **Fingerprint (SHA-256)**: a 64-character code calculated from a file's bytes. Any change to the file changes it,
  which is how we prove the raw CSV and Day 1 files are untouched.

| Code | What it does |
|---|---|
| `df.copy()` | makes an independent copy so the original is never changed |
| `s.str.strip()` | removes spaces at the start and end of text |
| `pd.to_numeric(s, errors="raise")` | converts text to numbers and stops with an error on anything invalid |
| `s.astype("category")` | marks a column as labels from a fixed set |
| `df.set_index("customerID")` | lines rows up by customer, used to compare cleaned vs raw |
| `hashlib.sha256(...)` | computes a file fingerprint |
| `@dataclass` | a simple class that just holds named results (e.g. `RuleResult`) |

---

# Day 3: Model training and comparison

Day 3 trains Logistic Regression, Decision Tree and Random Forest on the Day 2 cleaned data, compares them,
and saves the recommended model **with its preprocessing** so it can predict on new customers directly.

## New and changed files

```
customer-churn-ai/
â”œâ”€â”€ src/model_training.py                 # pipelines, training, evaluation, charts, save/load
â”œâ”€â”€ day3_train.py                         # Day 3 runner (run this)
â”œâ”€â”€ tests/test_day3_model_training.py     # focused Day 3 tests
â”œâ”€â”€ models/best_model.joblib              # generated: full pipeline (preprocessing + model)
â”œâ”€â”€ models/best_model_metadata.json       # generated: features, params, sklearn version
â”œâ”€â”€ outputs/                              # generated: comparison CSV + 5 charts
â””â”€â”€ reports/day3_model_comparison.txt     # generated: detailed report
```

`requirements.txt` gained two lines: `scikit-learn` and `joblib` (no other changes). Install them with:

```powershell
pip install -r requirements.txt
```

## Run Day 3 (PowerShell, project root, `.venv` active)

```powershell
python day2_preprocessing.py   # only if dataset\processed\telco_churn_cleaned.csv is missing
python day3_train.py           # about 30 seconds on a 4-core machine
python day6_isolated_regression.py   # full suite in a temporary copy
```

## How it works

1. Load the cleaned data and build `X` (19 features; `customerID` and `Churn` excluded) and `y` (Churn Yes = 1, No = 0).
2. Split 80/20 with `stratify=y` and `random_state=42` **before anything is fitted**: 5,634 training rows, 1,409 test rows.
3. Each model is a scikit-learn `Pipeline`: a `ColumnTransformer` (median imputer + `StandardScaler` for the 3 numeric columns
   in Logistic Regression only; most-frequent imputer + `OneHotEncoder(handle_unknown="ignore")` for the 16 categorical
   columns, including `SeniorCitizen`) followed by the classifier with `class_weight="balanced"`.
4. A small `GridSearchCV` with `StratifiedKFold(5)` tunes each model on the **training set only** (scoring: F1).
5. The recommended model is chosen from **cross-validation F1 only** (ROC-AUC breaks near-ties). The test set is not used to choose.
6. All three models are evaluated once on the untouched test set at the standard 0.5 threshold.

## Using the saved model

```python
from src.model_training import load_model, predict_new
model = load_model()                       # models/best_model.joblib
print(predict_new(model, [customer_dict])) # churn_probability + churn_prediction (Yes/No)
```

`customer_dict` needs the 19 feature columns with the same values as the cleaned data (e.g. `"Contract": "Month-to-month"`,
`"SeniorCitizen": 0`). Load the model with the same scikit-learn version that saved it (see `best_model_metadata.json`).

## Learning guide: Day 3 concepts

- **Train/test split**: the model learns from 80% of customers and is graded on the other 20%, which it never saw.
  This estimates how it will do on future customers.
- **Stratify**: keeps the churn rate (about 26.5%) the same in both parts, so the test isn't accidentally easier or harder.
- **Data leakage**: when information from the test data sneaks into training (e.g. fitting a scaler on all rows).
  It makes results look better than they really are. Pipelines prevent it by fitting every step on training data only.
- **Pipeline / ColumnTransformer**: package preprocessing and model into one object, so the exact same steps run in training,
  in cross-validation and when predicting new customers.
- **One-hot encoding**: turns a label column like Contract into 0/1 columns (one per value), which models can use.
- **Scaling**: puts numbers on a similar scale. Logistic Regression needs it; decision trees do not.
- **Class imbalance / class_weight="balanced"**: churners are the minority, so mistakes on them are weighted more.
- **Cross-validation (StratifiedKFold)**: splits the training data into 5 parts and trains 5 times, each time checking on
  a different part. It gives a more reliable score for choosing settings and models without touching the test set.
- **Metrics**: Accuracy = share of all predictions that are right. Precision = of customers flagged as churners, how many
  really churn. Recall = of real churners, how many were caught. F1 = balance of precision and recall.
  ROC-AUC = how well the model ranks churners above non-churners across all thresholds (0.5 = random, 1.0 = perfect).
- **Confusion matrix**: a 2x2 table of correct and wrong predictions (TN, FP, FN, TP).

---

# Day 4: Model explainability and business insights

Day 4 explains the **approved Day 3 model** (`models/best_model.joblib`, Random Forest). It does not retrain, tune
or overwrite the model, and it does not change any Day 1-3 file. No new dependencies are needed.

## What was implemented

- `src/explainability.py`: permutation importance, direction of association, descriptive segment analysis, chart.
- `day4_explain.py`: Day 4 runner. It also writes the Markdown report.
- `tests/test_day4_explainability.py`: focused Day 4 tests.

## Methodology

1. Load the saved pipeline read-only and rebuild the **same Day 3 test set** with the unchanged Day 3 functions
   (80/20, `stratify=y`, `random_state=42`): 1,409 customers the model never saw.
2. Run scikit-learn `permutation_importance` on the full pipeline with `scoring="roc_auc"`, `n_repeats=10`,
   `random_state=42`. Each of the 19 original columns is shuffled and the drop in test ROC-AUC is recorded
   (mean and standard deviation). A feature is marked "clearly above noise" when its mean drop is more than 2 x its std.
3. Describe the direction of each feature from the full cleaned data (churn rate per category, or medians for numbers).
4. Descriptive segment analysis (Contract, tenure band, InternetService, PaymentMethod): group sizes, actual churn
   rates, and the model's mean predicted probability on the test set. The tenure band is made for the table only.

**Permutation importance measures predictive contribution for this model on this test set. It does not show causation.**

## Output files

| File | Content |
|---|---|
| `outputs/day4_permutation_importance.csv` | Importance mean and std for all 19 features, sorted |
| `outputs/day4_feature_importance.png` | Top 15 features, horizontal bar chart with error bars |
| `outputs/day4_segment_analysis.csv` | Segment sizes, churn rates and mean predicted probability |
| `reports/day4_explainability_report.md` | Findings, business interpretation, retention ideas, limitations |

## Run Day 4 (PowerShell, project root, `.venv` active)

```powershell
python day4_explain.py          # about 20 seconds
python day6_isolated_regression.py   # full suite in a temporary copy
python -m pytest tests\test_day4_explainability.py -v   # Day 4 tests only
```

Note: the Day 3 test `test_script_runs_from_root_and_keeps_earlier_days_unchanged` re-runs `day3_train.py`, which
writes `models/best_model.joblib` again (and the Day 1 test re-writes the Day 1 charts and report). With the same
library versions, the re-trained model file was byte-identical to the approved one in my runs (same SHA-256), because
every random step uses `random_state=42`. The approved originals are also kept in the checkpoint ZIPs.

## Known limitations

- Importance shows predictive contribution, not cause and effect.
- Correlated features share credit (tenure and TotalCharges; the internet add-on services), so single scores can understate them.
- One test set of 1,409 customers; the std reflects shuffle noise, not sampling uncertainty.
- Predicted probabilities are not calibrated (balanced class weights), so use them to rank customers, not as exact percentages.
- No cost or past-campaign data, so the business value of any retention action cannot be estimated here.
  Retention ideas in the report are hypotheses to test with a control group.

---

# Day 5: Churn prediction for one customer, with explanations

Day 5 is a standalone, tested prediction system built on the **approved Day 3 model** (`models/best_model.joblib`).
Nothing is retrained, no Day 1-4 file is changed, and no new dependencies are added.

## New files

| File | Purpose |
|---|---|
| `src/prediction.py` | Input validation, prediction, risk bands, sensitivity explanation, retention suggestions |
| `day5_predict.py` | Command-line demonstration, and prediction from a JSON file |
| `tests/test_day5_prediction.py` | Focused Day 5 tests |
| `outputs/day5_reference_profile.json` | Generated: reference profile used by the explanation |
| `reports/day5_prediction_report.md` | Generated: methodology and demonstration results |

## Run Day 5 (PowerShell, project root, `.venv` active)

```powershell
python day5_predict.py                          # demonstration with two documented sample customers
python day5_predict.py --customer my_customer.json   # predict one customer from a JSON file
python -m pytest tests\test_day5_prediction.py -v    # Day 5 tests only
python day6_isolated_regression.py   # full suite in a temporary copy
```

`my_customer.json` holds one JSON object with the 19 features, for example
`{"tenure": 3, "MonthlyCharges": 89.5, "TotalCharges": 268.5, "gender": "Female", "SeniorCitizen": 0, ...}`.

## Input schema (19 features, in the model's order)

- Numerical: `tenure` (whole number >= 0), `MonthlyCharges` (> 0), `TotalCharges` (>= 0). Values must be real numbers.
  Strings, booleans, NaN and infinity are rejected. A tenure above the training maximum (72) is accepted with a warning.
- `SeniorCitizen`: the integer 0 or 1.
- Text features with the values seen in training: `gender`, `Partner`, `Dependents`, `PhoneService`, `MultipleLines`,
  `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`,
  `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`. Empty or space-padded text is rejected.
- A text value never seen in training is **accepted with a warning**, because the pipeline's OneHotEncoder uses
  `handle_unknown="ignore"` (all its one-hot columns become 0). Use `allow_unseen_categories=False` to reject such values instead.
- Service consistency (true for every row of the dataset): InternetService "No" requires the six internet add-ons to be
  "No internet service" (and the other way round); PhoneService "No" requires MultipleLines "No phone service" (and the other way round).
- `customerID`, `Churn` and any other extra field are rejected. All problems are reported together, and nothing is silently replaced.

## Prediction and risk bands

- Predicted class: "Yes" if the model score is >= 0.5 (the unchanged Day 3 threshold), otherwise "No".
- **The model score (`predict_proba`) is not a calibrated real-world churn probability.** Balanced class weights push it upward.
  Use it to rank and compare customers.
- Risk bands are configurable with `RiskBands(low_upper, high_lower)`: by default Low < 0.35 <= Medium < 0.65 <= High.
  They sit symmetrically around the 0.5 threshold, so High is always predicted "Yes" and Low always "No".
  They are a presentation choice, **not statistically validated**, and they are separate from the decision threshold.

## Sensitivity explanation

1. Reference profile from the Day 3 **training split only** (5,634 rows): the median of each numerical feature and the
   most frequent value of each categorical feature.
2. For each of the 19 features, replace only that feature with its reference value and re-score the customer.
3. `score_change` = score with the reference value minus the original score, ranked by size.
   A negative change means the customer's own value raises the score; a positive change means it lowers the score.

Limitations: this is one-at-a-time sensitivity analysis, **not SHAP and not a causal explanation**. Correlated features
and interactions mean the changes do not add up. Features equal to the reference always show 0. Replacements that create a
service combination never seen in the data are flagged. The reference profile itself has a high score (about 0.72),
because the most common value of each column forms a high-risk profile, so read every result relative to it.

## Retention suggestions

These are rule-based and kept separate from the model. A rule fires only when it matches the customer's own values,
and never suggests something the customer already has:
month-to-month contract, tenure of 12 months or less, internet customer without OnlineSecurity, internet customer
without TechSupport, electronic check payment, and fiber optic service.
The suggestions assume no prices, discounts or company policies, and they are not guaranteed to reduce churn.

---

# Day 6: Interactive Streamlit dashboard

Day 6 adds a read-only web dashboard on top of the approved Day 1-5 work.
Nothing is retrained, no Day 1-5 file is changed, and the only new dependency is `streamlit==1.68.0`,
which you pinned in `requirements.txt` yourself.

## New files

| File | Purpose |
|---|---|
| `day6_dashboard.py` | The Streamlit app: six pages, user interface only |
| `src/day6_dashboard_data.py` | Integrity checks and data helpers (no Streamlit code, easy to test) |
| `tests/test_day6_dashboard.py` | Dashboard and page tests with Streamlit's `AppTest` (no browser needed) |
| `.streamlit/config.toml` | Turns off Streamlit's usage statistics (`gatherUsageStats = false`) |
| `day6_isolated_regression.py` | Runs the full Day 1-6 test suite in a temporary copy of the project |

## Run the dashboard (PowerShell, project root, `.venv` active)

```powershell
streamlit run day6_dashboard.py
```

Your browser opens at `http://localhost:8501`. Stop the app with `Ctrl+C` in PowerShell.

## Pages

1. **Business Overview**: actual churn history (7,043 customers, 26.5% churned), clearly labelled as historical data.
   It also shows the predicted risk distribution, labelled as model predictions. Those use only the 1,409 Day 3 test
   customers, which the model never trained on.
2. **Customer Prediction**: a form for all 19 features. You can load Sample A or Sample B from Day 5.
   Press **Predict** to see the predicted class, the model score and the risk band.
   Invalid input is rejected with the Day 5 validation messages, and nothing is guessed or corrected.
3. **Risk Assessment**: Low (score < 0.35), Medium (0.35 to < 0.65) and High (score >= 0.65).
   These bands are separate from the 0.50 threshold that decides the Yes / No class.
4. **Explainability**: Day 4 permutation importance (global), plus the Day 5 one-feature-at-a-time sensitivity
   for the current customer. This is not SHAP and not causal.
5. **Retention Recommendations**: the Day 5 rule-based suggestions for the current customer.
6. **Model Performance**: the saved Day 3 metrics, confusion matrix and charts. Nothing is recomputed.

## Safety checks

- Before any prediction, the dashboard checks four things:
  - The SHA-256 of `models/best_model.joblib` must match the approved value.
  - The SHA-256 of the original CSV must match the approved value.
  - The cleaned CSV must equal the original data run through the Day 2 cleaning. This is checked in memory,
    so Windows line endings do not matter.
  - The model is loaded from the same bytes that were checked.
- If any check fails, predictions are disabled. No other model is ever loaded.
- Model scores are not calibrated probabilities. Use them to rank and compare customers.

## Tests

Run only the Day 6 tests inside the project. They are read-only and check at the end that no project file changed:

```powershell
python -m pytest tests/test_day6_dashboard.py -v
```

Do **not** run `python -m pytest` on the whole `tests` folder inside the project.
The Day 1-5 test files re-run their scripts and rewrite outputs, and the Day 3 test re-trains and re-saves the model.
To run the full suite safely, use:

```powershell
python day6_isolated_regression.py
```

This script works in four steps:

1. It copies the project to a temporary folder.
2. It runs the Day 6 tests first, then the Day 1-5 tests.
3. It saves the full output and a report to `..\day6_regression_results\run_<date>_<time>\`, outside the project.
4. It confirms that the real project is unchanged, then deletes the temporary copy.

## Known limitations

- Streamlit 1.68.0 installs a recent `pyarrow`, which needs NumPy 2.0 or newer.
  With NumPy 1.26, the dashboard stops with an import error. Check with `python -c "import numpy; print(numpy.__version__)"`.
- The risk bands are a presentation choice and are not statistically validated.
- Explanations compare against the training median / most-common profile, which itself scores 0.72 (High risk).
- The dashboard runs locally for one user and has no login. Do not expose it on a public network.
