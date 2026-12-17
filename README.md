# Telecom Customer Churn Prediction

**AI-generated worked reference for Machine Learning Project 2 — not independently authored student work.** The assignment requires that code and analysis be your own. Use this repository to learn the workflow and independently reproduce your own implementation; do not submit unchanged or misrepresent authorship. Confirm your instructor's AI-use and dataset-sharing policy.

## Executive summary

The supplied customer snapshot contains 5,986 records; 1,587 (26.51%) are churners. The goal is to rank customers by churn risk and identify predictive associations useful for retention research. This is supervised binary classification, not a causal or prospective study.

## Data and methods

- 22 original columns, including an exported index, unique customer ID and target. Drop index and ID; retain 19 predictors, including `Dependents` (present in the CSV). Convert `Churn` to 0/1.
- `TotalCharges` is numeric after coercion. Ten blanks all occur at zero tenure; set those to zero as an explicit assumption. Other missing values would be imputed within the pipeline. No duplicate customer IDs; no remaining missing fields after cleaning.
- Stratified 80/20 split (4,788 train, 1,198 test; seed 42). Use only training data for feature-target EDA and model selection. Use 5-fold stratified training CV; impute, standardize three numeric features and one-hot encode categoricals in each fold. Treat `SeniorCitizen` as categorical; distinguish `No internet service` from `No`.
- Compare a majority baseline, logistic regression (max_iter=2000) and random forest (200 trees, min_samples_leaf=5). Fixed settings, no hyperparameter search. Select by mean average precision (AP) to prioritize ranking positive cases; evaluate the selected pipeline on the holdout once at the predeclared threshold 0.5. No threshold tuning on test data.

## Findings

Training-set churn rates: month-to-month 43.37%, one-year 10.72%, two-year 2.91%; fiber optic 41.39%, DSL 19.42%, no internet 7.51%; no tech support 41.52%, tech support 15.22%. Churners have median tenure 10 months versus 38 for retained customers; median monthly charges 79.70 versus 64.80 (currency unspecified). These are associations, not causal effects.

![Contract type and churn](artifacts/figures/contract_churn.png)

### Five-fold training cross-validation (means)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | AP |
|---|---:|---:|---:|---:|---:|---:|
| Majority baseline | .735 | .000 | .000 | .000 | .500 | .265 |
| Logistic regression | .803 | .652 | .548 | .595 | .845 | .656 |
| Random forest | .802 | .669 | .503 | .574 | .844 | .664 |

Random forest wins on the predeclared AP criterion, but the margin is only .0083 and fold variation is much larger. Logistic regression offers a strong, simpler alternative and higher mean recall/F1 at threshold .5. The comparison does not establish a statistically significant difference.

### Held-out result — selected random forest

| Accuracy | Precision | Recall | F1 | ROC-AUC | AP |
|---:|---:|---:|---:|---:|---:|
| .7963 | .6568 | .4874 | .5596 | .8298 | .6445 |

![Confusion matrix](artifacts/figures/confusion_matrix.png)

Of 318 actual churners, 155 were identified and 163 missed; 81 false alarms among 880 retained customers. Accuracy exceeds the 73.46% holdout majority baseline but is not sufficient alone. AP exceeds prevalence (.265); ROC-AUC measures discrimination across thresholds. Recall at threshold .5 is too low for unqualified deployment.

![ROC and precision–recall](artifacts/figures/test_curves.png)

### Important predictors

Held-out permutation importance (12 repeats, AP decrease): tenure .075, contract .065, total charges .042, internet service .036, online security .015, technical support .012. This is original-feature predictive importance, not causal impact. Correlated variables may mask each other; repeated-shuffle standard deviations are not confidence intervals. No model selection or refitting uses this analysis.

![Permutation importance](artifacts/figures/feature_importance.png)

## Business recommendations

1. Test opt-in longer-term offers for month-to-month customers; evaluate incremental retention and margins rather than assuming contract type causes churn.
2. Strengthen onboarding and early-tenure check-ins; investigate high monthly charges and fiber service quality.
3. Pilot proactive technical support and clear billing/payment options, especially where observed churn is elevated.
4. Use predicted risk to prioritize outreach subject to capacity, fairness and actual contact/retention costs. Tune the threshold on training validation data before any new final test; compare against an untreated control group.

## Limitations

One snapshot with unknown sampling and observation horizon; cannot infer prospective prediction performance, verify when features were recorded, or establish causal effects. Cumulative charges may pose timing leakage if recorded after the prediction point. No external/temporal validation, hyperparameter search, calibration, fairness audit or campaign cost data. Minority recall remains modest. Do not use demographic attributes to deny service or discriminate. Validate with a later time period and a cost-sensitive pilot.

## Reproduce the workflow

Tested with Python 3.13 and the versions in `requirements.txt`. Obtain the instructor-provided `Project2_dataset.csv` separately and place it in `data/raw/` (create the directory if needed). The raw CSV and trained model are intentionally not included in this repository. From the repository root (Windows PowerShell):

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.workflow
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m jupyterlab
```

On Linux or macOS, use `python3.13 -m venv .venv` and replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`.

Open notebooks 01–05 in order. The CLI generates all charts, metrics and the fitted pipeline. Notebook 05 reads the measured importance output; recompute it using the CLI. Only load locally generated trusted joblib files. Results can vary slightly with library versions or hardware.

## Repository structure

```text
src/workflow.py          commented reusable implementation
notebooks/               five sequential learning notebooks
artifacts/figures/        generated charts
artifacts/metrics/        data audit, CV, test and interpretation results
artifacts/models/         locally trained selected pipeline (ignored by Git)
data/raw/                original course CSV (ignored by Git)
docs/                    presentation, speaker notes, learning and submission checklist
tests/                   validation tests
.github/workflows/       CI for tests
```

## Publishing and academic integrity

The archive contains the course CSV for local reproduction; `.gitignore` excludes it, the fitted model and virtual environments from Git. Confirm permission before distributing the dataset, and ensure the instructor has repository access. This AI-generated reference is not proof of independent student authorship and is published here only as a study reference; it has not been submitted. The assignment PDF specifies 3 December 2026; verify any rescheduling. The slides are study materials to adapt after reproducing the project and confirming permitted use.
