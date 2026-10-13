# Methodology and reproducibility notes

**Research question:** Can Logistic Regression or Random Forest catch rare card fraud better than a classifier that always predicts legitimate transactions?

## Dataset

The ULB/Worldline benchmark contains 284,807 anonymized transactions and 492 frauds (0.172%) over two days in September 2013. `Time` measures *elapsed seconds since first transaction*, not local clock time. All V1–V28 fields are PCA variables. Source: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

The loader checks for missing/non-finite values, invalid binary labels, missing columns, and negative amounts/times. It removes **exact** row duplicates before splitting; the audit logs how many. Removing duplicates is a documented analytical choice, not necessarily the only valid choice: separate recurring but identical transactions might be real distinct events.

## Chronological experiment

Sort in elapsed `Time` order. Use earliest 60% for training, next 20% for model/threshold selection, and final 20% as an untouched test. No scaler statistics or thresholds are fitted on held-out test data. Same timestamp may appear on two sides of a row boundary; account-level grouping cannot be checked because IDs are unavailable. The split simulates a model seeing later transactions but does not establish production validity.

**Feature engineering:** Use 28 anonymous PCA variables, log(1 + Amount), and sine/cosine of elapsed seconds modulo a day. The sine/cosine features represent repeating position in an elapsed-day cycle, **not observed clock-of-day behavior**; treat any apparent pattern as provisional.

**Models:** Logistic Regression (training-only StandardScaler, `class_weight='balanced'`); Random Forest (`class_weight='balanced_subsample'`, 100 trees, depth at most 14, minimum 2 leaves, seed 42). Training class weights help attention to rare positive samples without synthetically increasing positives in test.

**Selection:** Highest average precision (AP) on the validation partition. For that chosen model, determine the threshold that maximizes validation F1. Only then compute untouched test metrics. No cross-validation or systematic hyperparameter search is claimed.

**Baseline:** Always predict legitimate and compare test-set accuracy, recall, F1, and AP. On the *published full dataset* this rule has accuracy `(284807 - 492)/284807 = 99.827%`, but catches no fraud. This 99.827% is a **mathematical benchmark from public class counts** rather than a measured model score.

**Reported metrics:** AP, ROC-AUC, precision, recall, F1, accuracy, TN, FP, FN, TP. Use false positives/negatives to explain different stakeholder costs. Avoid interpreting uncalibrated model scores as literal fraud probabilities.

## Run record

After training, `artifacts/metrics.json` records cleaned counts, class prevalence, split sizes and positive counts, validation model scores and validation-selected thresholds, the chosen model, and final held-out test metrics. The plots are also generated automatically.

## Limitations and ethics

Only 2 historical days; feature meaning masked; no card/customer identity for customer-level leakage checks; possible drift; decision cost and alerts workload unspecified; no deployment/fairness/security audit. We do **not** represent the study as operational fraud prevention. For a serious deployment, additionally calibrate scores, establish error costs and capacity, use a longer temporal hold-out, evaluate by customer, and monitor drift and subgroup performance.

**References:** MLG–ULB/Worldline Kaggle dataset (linked above); scikit-learn guidance on avoiding test leakage: https://scikit-learn.org/stable/common_pitfalls.html ; scikit-learn model-evaluation documentation: https://scikit-learn.org/stable/modules/model_evaluation.html
