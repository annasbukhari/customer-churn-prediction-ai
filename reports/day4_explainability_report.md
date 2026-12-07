# Customer Churn Prediction AI - Day 4 Explainability Report

Generated 2026-12-07 03:04:24 | Python 3.12.10 | pandas 3.1.2 | scikit-learn 1.9.1 | runtime 18.3 s

Labels used below: **[FINDING]** = computed from the data or the model in this run. **[INTERPRETATION]** = a possible business meaning, not proven. **[IDEA]** = an action a business could consider and test; not a guaranteed result.

## 1. What was explained
- [FINDING] Model: `best_model.joblib` = **Random Forest** {'max_depth': 8, 'min_samples_leaf': 1}, trained on Day 3 (not retrained, not modified).
- [FINDING] Model file SHA-256 before and after this run: `090ad6e7982714cf1a5e8fb992aa3ef4de20188176be20db4f5eddf9b19aded6` / `090ad6e7982714cf1a5e8fb992aa3ef4de20188176be20db4f5eddf9b19aded6` (unchanged: Yes).
- [FINDING] Evaluation data: the same Day 3 test set (1,409 customers, 374 churners), rebuilt with the unchanged Day 3 split (80/20, stratified, random_state=42).
- [FINDING] Baseline test ROC-AUC (nothing shuffled): **0.8420** (matches the Day 3 report's 0.8420).

## 2. Method: permutation feature importance
For each of the 19 original feature columns, its values in the test set were shuffled 10 times (random_state=42) and the saved pipeline re-scored the data with **ROC-AUC**. The importance is the average drop in ROC-AUC. A large drop means the model relies on that column to rank churners above non-churners.

- Importance is measured per original column (e.g. `Contract`), through the same preprocessing the model was trained with, so it is easy to read for business users.
- **This measures predictive contribution under this evaluation setup, not causation.** A feature can be important because it is a marker of something else (for example, payment method may reflect customer habits rather than cause churn).
- Correlated features share credit: when two columns carry similar information (tenure and TotalCharges; the internet add-on services), shuffling one can look less harmful because the model still sees the other. Their individual scores can understate their joint importance.
- Importance results were **not** used to retrain, tune or select the model.

## 3. Feature importance results
| rank | feature | feature_type | importance_mean | importance_std | clearly_above_noise |
| --- | --- | --- | --- | --- | --- |
| 1 | Contract | categorical | 0.0679 | 0.0065 | yes |
| 2 | tenure | numerical | 0.0211 | 0.0018 | yes |
| 3 | InternetService | categorical | 0.0161 | 0.0048 | yes |
| 4 | TotalCharges | numerical | 0.013 | 0.002 | yes |
| 5 | OnlineSecurity | categorical | 0.0054 | 0.0022 | yes |
| 6 | TechSupport | categorical | 0.0047 | 0.0016 | yes |
| 7 | PaymentMethod | categorical | 0.0025 | 0.0012 | yes |
| 8 | PaperlessBilling | categorical | 0.0025 | 0.0016 | no |
| 9 | StreamingTV | categorical | 0.0015 | 0.0013 | no |
| 10 | OnlineBackup | categorical | 0.0015 | 0.0018 | no |
| 11 | SeniorCitizen | categorical | 0.0012 | 0.0008 | no |
| 12 | StreamingMovies | categorical | 0.0009 | 0.0011 | no |
| 13 | Partner | categorical | 0.0006 | 0.0004 | no |
| 14 | Dependents | categorical | 0.0004 | 0.0006 | no |
| 15 | MultipleLines | categorical | 0.0003 | 0.0006 | no |
| 16 | MonthlyCharges | numerical | 0.0002 | 0.0022 | no |
| 17 | PhoneService | categorical | -0.0 | 0.0002 | no |
| 18 | gender | categorical | -0.0004 | 0.0005 | no |
| 19 | DeviceProtection | categorical | -0.0006 | 0.0007 | no |

`clearly_above_noise` = mean drop larger than 2 x its standard deviation across shuffles.
- [FINDING] 7 of 19 features are clearly above noise; 3 have a mean importance of zero or below (shuffling them did not hurt the test ROC-AUC).
- [FINDING] The top three features are **Contract** (0.0679), **tenure** (0.0211) and **InternetService** (0.0161).
- Chart: `outputs/day4_feature_importance.png` (top 15).

## 4. Top 8 predictive features: direction and possible meaning
Direction comes from the full cleaned dataset (7,043 customers) and is descriptive.

| Rank | Feature | Importance | Above noise | Direction in the data [FINDING] | Retention idea to test [IDEA] |
| --- | --- | --- | --- | --- | --- |
| 1 | Contract | 0.0679 | yes | highest churn: Month-to-month (42.7%, n=3,875); lowest: Two year (2.8%, n=1,695) | Test incentives for moving month-to-month customers to 1- or 2-year contracts (e.g. a discount or added service), and measure the effect with a control group. |
| 2 | tenure | 0.0211 | yes | median 10.00 for churners vs 38.00 for non-churners | Strengthen onboarding and proactive check-ins during the first months, where churn is concentrated. |
| 3 | InternetService | 0.0161 | yes | highest churn: Fiber optic (41.9%, n=3,096); lowest: No (7.4%, n=1,526) | Investigate why fiber-optic customers churn more (price, reliability, competition); the data does not tell us the reason. |
| 4 | TotalCharges | 0.0130 | yes | median 703.55 for churners vs 1,679.53 for non-churners | Read together with tenure and MonthlyCharges (TotalCharges is roughly their product); low totals mostly mean new customers, so the tenure actions apply. |
| 5 | OnlineSecurity | 0.0054 | yes | highest churn: No (41.8%, n=3,498); lowest: No internet service (7.4%, n=1,526) | Test trial offers or bundles of online security for customers without it. |
| 6 | TechSupport | 0.0047 | yes | highest churn: No (41.6%, n=3,473); lowest: No internet service (7.4%, n=1,526) | Test proactive tech-support outreach or trial support plans for customers without tech support. |
| 7 | PaymentMethod | 0.0025 | yes | highest churn: Electronic check (45.3%, n=2,365); lowest: Credit card (automatic) (15.2%, n=1,522) | Test encouraging automatic payment methods for electronic-check customers; the payment method itself may only be a marker of other factors. |
| 8 | PaperlessBilling | 0.0025 | no | highest churn: Yes (33.6%, n=4,171); lowest: No (16.3%, n=2,872) | Check whether billing experience (clarity, surprises) differs for paperless-billing customers before acting. |

## 5. Segment analysis (descriptive)
Actual churn rates per segment for the full dataset and the test set, plus the model's average predicted churn probability on the **test set only** (customers the model never saw). `tenure_band` is a grouping made for this table only; it is not a model feature. Full table: `outputs/day4_segment_analysis.csv`.

| segment | value | n_full | churn_rate_full | n_test | churn_rate_test | mean_predicted_prob_test |
| --- | --- | --- | --- | --- | --- | --- |
| Contract | Month-to-month | 3875 | 42.7% | 773 | 42.6% | 61.1% |
| Contract | One year | 1473 | 11.3% | 300 | 12.0% | 22.7% |
| Contract | Two year | 1695 | 2.8% | 336 | 2.7% | 9.1% |
| tenure_band | 0-12 months | 2186 | 47.4% | 449 | 47.9% | 61.9% |
| tenure_band | 13-24 months | 1024 | 28.7% | 206 | 29.1% | 48.4% |
| tenure_band | 25-48 months | 1594 | 20.4% | 304 | 21.1% | 34.6% |
| tenure_band | 49-72 months | 2239 | 9.5% | 450 | 7.8% | 19.5% |
| InternetService | Fiber optic | 3096 | 41.9% | 613 | 41.1% | 59.4% |
| InternetService | DSL | 2421 | 19.0% | 484 | 20.0% | 33.5% |
| InternetService | No | 1526 | 7.4% | 312 | 8.0% | 14.1% |
| PaymentMethod | Electronic check | 2365 | 45.3% | 474 | 43.5% | 60.9% |
| PaymentMethod | Mailed check | 1612 | 19.1% | 326 | 18.4% | 32.9% |
| PaymentMethod | Bank transfer (automatic) | 1544 | 16.7% | 300 | 19.0% | 28.8% |
| PaymentMethod | Credit card (automatic) | 1522 | 15.2% | 309 | 16.5% | 28.6% |

- [FINDING] In 14 of 14 segment rows the mean predicted probability is higher than the actual test churn rate. The model was trained with `class_weight='balanced'`, which shifts probabilities upward, so use them to **rank** customers by risk, not as calibrated percentages.
- [FINDING] In 4 of 4 segment groups (Contract, tenure_band, InternetService, PaymentMethod), the value with the highest actual test churn rate also has the highest mean predicted probability.
- [INTERPRETATION] Segment differences describe who churned; they do not show why.

## 6. Business interpretation
- [INTERPRETATION] Churn risk in this dataset is concentrated in **new customers on flexible (month-to-month) contracts**. The model relies most on contract type and tenure-related information (top 4 features: Contract, tenure, InternetService, TotalCharges) to identify them.
- [INTERPRETATION] Service-related columns (internet type, online security, tech support) and billing/payment columns also carry predictive signal. They may point to customer experience or price sensitivity, but this dataset cannot confirm the mechanism.
- [IDEA] A practical first use is **prioritisation**: rank current customers by the model's churn probability and focus retention effort on the highest-risk group, especially early-tenure month-to-month customers.
- [IDEA] Any retention offer should be tested with a control group (A/B test) before a full rollout, because a predictive association does not guarantee the offer will reduce churn.

## 7. Limitations
- Permutation importance shows predictive contribution for this model on this test set, not causation.
- Correlated features share importance (e.g. tenure and TotalCharges), so single-feature scores can mislead.
- Results come from one test set of 1,409 customers; standard deviations show shuffle noise, not sampling uncertainty.
- Importance describes the Random Forest; another model could rank features differently.
- Predicted probabilities are not calibrated (balanced class weights); use them for ranking.
- The dataset is a single, static IBM sample with no costs, offers or outcomes of past retention actions, so the value of any action cannot be estimated here.
- Segment tables are descriptive; small groups (see n) give less reliable rates.

## 8. Integrity
- [FINDING] Raw CSV SHA-256 before: `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`
- [FINDING] Raw CSV SHA-256 after: `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`
- [FINDING] Raw CSV unchanged: Yes
