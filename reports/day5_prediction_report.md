# Customer Churn Prediction AI - Day 5 Prediction Report

Generated 2026-12-07 03:20:12 | Python 3.12.10 | scikit-learn 1.9.1 | model `models/best_model.joblib` (approved Day 3 model, not retrained)

## 1. What Day 5 provides
A validated prediction for one customer: predicted class, model score, risk band, a one-feature-at-a-time sensitivity explanation and rule-based retention suggestions.

> The model score is the Random Forest's predict_proba output. It is NOT a calibrated real-world churn probability: the model was trained with class_weight='balanced', which pushes scores upward. Use it to rank and compare customers.

## 2. Input schema (19 features, exact model order)
| # | Feature | Type | Values seen in training |
| --- | --- | --- | --- |
| 1 | tenure | whole number >= 0 | numeric |
| 2 | MonthlyCharges | number > 0 | numeric |
| 3 | TotalCharges | number >= 0 | numeric |
| 4 | gender | text | Female, Male |
| 5 | SeniorCitizen | integer 0/1 | 0, 1 |
| 6 | Partner | text | No, Yes |
| 7 | Dependents | text | No, Yes |
| 8 | PhoneService | text | No, Yes |
| 9 | MultipleLines | text | No, No phone service, Yes |
| 10 | InternetService | text | DSL, Fiber optic, No |
| 11 | OnlineSecurity | text | No, No internet service, Yes |
| 12 | OnlineBackup | text | No, No internet service, Yes |
| 13 | DeviceProtection | text | No, No internet service, Yes |
| 14 | TechSupport | text | No, No internet service, Yes |
| 15 | StreamingTV | text | No, No internet service, Yes |
| 16 | StreamingMovies | text | No, No internet service, Yes |
| 17 | Contract | text | Month-to-month, One year, Two year |
| 18 | PaperlessBilling | text | No, Yes |
| 19 | PaymentMethod | text | Bank transfer (automatic), Credit card (automatic), Electronic check, Mailed check |

`customerID`, `Churn` and any other extra field are rejected. NaN, infinity, strings for numbers, booleans and empty or space-padded text are rejected. A text value never seen in training is accepted with a warning (the pipeline's OneHotEncoder ignores it). Service consistency is enforced as in every dataset row: InternetService 'No' requires the six internet add-ons to be 'No internet service' (and vice versa); PhoneService 'No' requires MultipleLines 'No phone service' (and vice versa).

## 3. Risk bands (configurable, not statistically validated)
- Low: score < 0.35
- Medium: 0.35 <= score < 0.65
- High: score >= 0.65
- The bands are placed symmetrically around the model's unchanged 0.5 decision threshold, so High is always predicted 'Yes', Low always 'No', and Medium covers scores close to the threshold. They are a presentation choice, not a validated segmentation, and they can be changed with `RiskBands(low_upper=..., high_lower=...)`.

## 4. Reference profile for the sensitivity explanation
Derived from the Day 3 **training split only** (5,634 rows; the test set is not used): median for numerical features, most frequent value for categorical ones. Saved to `outputs/day5_reference_profile.json`.

| feature | reference_value |
| --- | --- |
| tenure | 29.0 |
| MonthlyCharges | 70.5 |
| TotalCharges | 1394.925 |
| gender | Male |
| SeniorCitizen | 0 |
| Partner | No |
| Dependents | No |
| PhoneService | Yes |
| MultipleLines | No |
| InternetService | Fiber optic |
| OnlineSecurity | No |
| OnlineBackup | No |
| DeviceProtection | No |
| TechSupport | No |
| StreamingTV | No |
| StreamingMovies | No |
| Contract | Month-to-month |
| PaperlessBilling | Yes |
| PaymentMethod | Electronic check |

**The reference profile's own model score is 0.7227.** The most common value of each column happens to form a high-risk profile (month-to-month, fiber optic, electronic check, no security or support). So for a high-risk customer many features equal the reference and show no change, while for a low-risk customer the same features show large changes. Read every explanation relative to this reference.

## 5. Demonstration results (hand-made sample customers)

### Sample A - new month-to-month fiber customer
- Predicted class: **Yes** | model score: **0.8726** | risk band: **High**

Top 5 sensitivity changes (score_change = score with reference value - original score):

| rank | feature | customer_value | reference_value | score_change | direction |
| --- | --- | --- | --- | --- | --- |
| 1 | tenure | 3 | 29.0 | -0.082582 | customer's value raises the score (reference lowers it) |
| 2 | TotalCharges | 268.5 | 1394.925 | -0.048445 | customer's value raises the score (reference lowers it) |
| 3 | MonthlyCharges | 89.5 | 70.5 | -0.020286 | customer's value raises the score (reference lowers it) |
| 4 | StreamingTV | Yes | No | -0.016654 | customer's value raises the score (reference lowers it) |
| 5 | gender | Female | Male | -0.001287 | customer's value raises the score (reference lowers it) |

Retention suggestions:
- Short tenure (12 months or less): consider onboarding and early-life support. *(sensitivity: raises score vs reference)*
- Month-to-month contract: consider offering an appropriate longer-term plan. *(sensitivity: same as reference)*
- No online security: consider explaining the available security options. *(sensitivity: same as reference)*
- No tech support: consider offering relevant support options. *(sensitivity: same as reference)*
- Electronic check payment: consider offering convenient automatic payment options. *(sensitivity: same as reference)*
- Fiber optic service: consider a service-experience check-in to understand any issues. *(sensitivity: same as reference)*

### Sample B - long-tenure two-year DSL customer
- Predicted class: **No** | model score: **0.0436** | risk band: **Low**

Top 5 sensitivity changes (score_change = score with reference value - original score):

| rank | feature | customer_value | reference_value | score_change | direction |
| --- | --- | --- | --- | --- | --- |
| 1 | Contract | Two year | Month-to-month | 0.155178 | customer's value lowers the score (reference raises it) |
| 2 | InternetService | DSL | Fiber optic | 0.05761 | customer's value lowers the score (reference raises it) |
| 3 | tenure | 58 | 29.0 | 0.021763 | customer's value lowers the score (reference raises it) |
| 4 | PaymentMethod | Credit card (automatic) | Electronic check | 0.018124 | customer's value lowers the score (reference raises it) |
| 5 | OnlineBackup | Yes | No | 0.012985 | customer's value lowers the score (reference raises it) |

Retention suggestions:
- No rule matched. *(sensitivity: -)*

### Invalid record (rejected, nothing predicted)
- 'customerID' must not be sent: it is not a model feature.
- tenure must be a whole number of months >= 0, got -3.
- MonthlyCharges must be a number, got str 'abc'.
- TotalCharges must be a finite number, got nan.
- Contract must not be empty.

## 6. Sensitivity method and limitations
- This is one-feature-at-a-time sensitivity analysis. It is **not SHAP** and **not a causal explanation**; it shows how the model's score reacts when one input is set to the reference value.
- Correlated features (tenure, TotalCharges, MonthlyCharges; the internet add-ons) and interactions mean that changing one feature alone can be unrealistic, and changes do not add up to the total.
- Replacements that create a service combination never seen in the data are flagged (`consistent_profile = False`).
- Features equal to the reference always show 0 change, even if they matter for the model.
- Scores are not calibrated probabilities; differences are differences in model score.

## 7. Retention suggestions
Rule-based suggestions from the customer's own values. They are separate from the model prediction, are not guaranteed to reduce churn, and should be tested (e.g. with a control group) before wide use. Rules: month-to-month contract; tenure of 12 months or less; internet customer without OnlineSecurity; internet customer without TechSupport; electronic check payment; fiber optic service. No prices, discounts or company policies are assumed.

## 8. Integrity
- Model SHA-256 before/after: `b9d330ca10d6c73f26f7e1fde3106312ac9bdd9dc31f711a89be6d4daed0f397` / `b9d330ca10d6c73f26f7e1fde3106312ac9bdd9dc31f711a89be6d4daed0f397` (unchanged: Yes)
- Raw CSV SHA-256 before/after: `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91` / `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91` (unchanged: Yes)
