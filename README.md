# CHECK24 Case Study: Sales Probability of a Loan Request

> **Passed.** This solution passed the case study round of CHECK24's Data Scientist interview process.

**Company:** CHECK24 · **Role:** Data Scientist (Loans) · **Stage:** Coding task · **When:** October 2022

**Notebook:** [`loan_sales_probability.ipynb`](loan_sales_probability.ipynb)

## The problem

CHECK24's sales agents advise customers who request a loan through the comparison platform. To help them prioritise, the business wants to show the **probability that a loan request ends in a signed contract (a "SALE")** inside the internal CRM tool.

The task had five parts:

1. What percentage of customers receive a loan?
2. How are sales distributed by loan amount (in €5,000 bins), loan purpose and device?
3. Train a model to predict the sales probability, with the constraint that management does **not want a black box model**: results and behaviour must be easy to interpret.
4. How good is the model, and what would improve it?
5. Now convince management that a black box model could predict better: train a second model and compare the two.

## The data

139,616 loan requests with 26 columns: the target `SALE`, the request (amount, duration, purpose, number of debtors, device, timestamp), the customer (age, marital status, nationality, housing situation, employment), their finances (net income, rent, existing loan and insurance payments), and behaviour on the site (login status, number of requests in the last 30 days, time spent in the application form).

The dataset is proprietary and is not included here; raw row previews have been removed from the notebook.

## Tasks 1 and 2: Exploration

**29.3% of loan requests end in a sale** (40,957 of 139,616).

![Sales by loan amount](images/sales_by_loan_amount.png)

Most successful loans are small: volume is concentrated in requests up to €15,000 and falls off quickly above €25,000.

![Sales by loan purpose](images/sales_by_purpose.png)

"Freie Verwendung" (free use) dominates by a wide margin, followed by debt rescheduling and used cars.

![Sales by device](images/sales_by_device.png)

Device is more interesting as a rate than as a count. Mobile web generates the most requests but converts worst:

| Device | Requests | Sales | Conversion |
|---|---|---|---|
| Desktop | 49,816 | 18,445 | 37.0% |
| Tablet | 8,233 | 3,144 | 38.2% |
| Tablet app | 619 | 237 | 38.3% |
| App | 10,777 | 3,168 | 29.4% |
| Mobile web | 70,171 | 15,963 | 22.7% |

## Task 3: Modelling

### Preparation

- Cleaned numeric columns stored as text with German decimal commas and `-` placeholders.
- A sklearn preprocessing pipeline: mean imputation and standard scaling for numerical features; most frequent imputation and one hot encoding for categoricals (185 features after encoding).
- **Time ordered split**: the first 75% of requests for training and the last 25% for testing, with no shuffling. The model is evaluated on requests that come *after* the ones it learned from, as it would be in production.
- **SMOTE** on the training set to balance the two classes.

### The interpretable model

**Logistic regression** on a reduced feature set chosen with **recursive feature elimination (RFE)**. Every remaining feature has one coefficient with a sign and a size, which is exactly what an agent or manager can be shown.

### The black box challenger

**LightGBM**, trained in three settings to separate the effect of each step: raw training data, with SMOTE, and with SMOTE on the RFE features.

## Tasks 4 and 5: Results and comparison

Test set: the most recent 34,904 requests (10,288 sales).

| Model | Gini | Accuracy | Precision (sale) | Recall (sale) | F1 (sale) |
|---|---|---|---|---|---|
| Logistic Regression + SMOTE + RFE *(interpretable)* | 0.350 | 0.62 | 0.41 | **0.64** | **0.50** |
| LightGBM | **0.430** | **0.71** | **0.54** | 0.19 | 0.28 |
| LightGBM + SMOTE | 0.419 | 0.71 | 0.51 | 0.29 | 0.37 |
| LightGBM + SMOTE + RFE features | n/a | 0.70 | 0.50 | 0.32 | 0.39 |

How to read this:

- **Ranking quality (Gini)** is what matters most for the use case, because agents see a probability and use it to prioritise. Here the black box model is clearly better: **0.43 vs 0.35**. That is the argument for management: the same agents, with a better ordered list.
- **At the default 0.5 threshold** the two models behave very differently. The logistic regression catches 64% of the sales but with many false alarms; LightGBM is more precise but only flags 19 to 32% of the sales. This is a threshold effect on top of the model difference, not a contradiction of the Gini result.
- **Am I satisfied?** Not fully. A Gini of 0.35 to 0.43 is usable for prioritisation but leaves a lot unexplained. The decision to sign depends heavily on things that are not in this data, above all the offers the customer actually received.

## What I would do next

- Use the features that were dropped for time: the request timestamp (hour, weekday, seasonality) and the "living at current address since" date.
- Add financial ratios: debt to income, requested amount relative to income, disposable income after fixed costs.
- Fit the preprocessing on the training split only, and replace SMOTE with class weights so the predicted probabilities stay calibrated. For a number shown to agents as a probability, calibration matters as much as ranking.
- Hyperparameter tuning for LightGBM and time series cross validation instead of a single split.
- Keep interpretability with the stronger model by adding SHAP explanations per request, so an agent sees *why* a request scores high, which removes most of the original objection to a black box.

## Tech stack

Python · pandas · NumPy · sklearn (pipelines, RFE, logistic regression) · LightGBM · imblearn (SMOTE) · matplotlib

## More case studies

Each of these also passed the case study round of the interview process it was written for.

- [Ride hailing demand prediction](https://github.com/berkekavak/RideHailingPrediction) (Bolt): spatial clustering, demand forecasting and a driver recommendation
- [US Census income prediction](https://github.com/berkekavak/CensusIncomePrediction) (Dataiku): imbalanced classification with a stakeholder presentation
- [Mobile game analytics](https://github.com/berkekavak/MobileGameAnalytics) (Dream Games): KPIs in SQL, an A/B test and purchase prediction
- [Entity name resolution](https://github.com/berkekavak/EntityNameResolution) (Alpas): fuzzy matching of company names
- [LLM extraction from patient interviews](https://github.com/berkekavak/PatientInterviewExtraction) (mama health): structured data from unstructured text, with evaluation

---

*Independent personal work, published as a portfolio piece. Not affiliated with or endorsed by CHECK24. The company's dataset and assignment document are not included in this repository.*
