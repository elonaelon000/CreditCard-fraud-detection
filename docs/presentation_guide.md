# Seven-minute presentation guide

An editable companion slide deck is provided separately with the project download. This guide also works independently. The deck deliberately leaves evaluation results blank until `python scripts/train.py` is run against the real Kaggle/ULB CSV.

| Slide | Time | What to say |
| --- | --- | --- |
| 1: Title / question | 30 s | "Can ML find very rare fraud without flagging too many genuine transactions?" |
| 2: Dataset | 60 s | Attribute the Worldline / ULB dataset, 284,807 rows, 492 positives, anonymized PCA features. |
| 3: The accuracy trap | 55 s | A majority-class-only rule gets 99.83% full-dataset accuracy but 0 fraud recall. |
| 4: Approach | 65 s | Explain validation, train-only preprocessing, chronological 60/20/20 split and no tuning on the test set. |
| 5: Models and metrics | 70 s | Logistic Regression vs Random Forest. Explain precision, recall, AP, and why accuracy is insufficient. |
| 6: Results | 70 s | After actual training, insert chosen model, test AP, precision, recall, F1, confusion matrix. **Never invent values.** |
| 7: Limitations | 40 s | Historical and anonymous data, temporal split not customer-level, uncalibrated scores, not production safe. |
| 8: Q&A | 30 s | One main takeaway plus next experiment (calibration, drift, cost-sensitive thresholds). |

## Complete the results slide

1. Download `creditcard.csv` from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud.
2. Run `python scripts/train.py` in the project root.
3. Copy values from `artifacts/metrics.json`: `chosen_model`, `test_metrics.average_precision_pr_auc`, `precision`, `recall`, and `f1`.
4. Insert `artifacts/test_confusion_matrix.png` and (optionally) `artifacts/validation_pr_curves.png` into the slide deck. The provided slides include labeled placeholders.
5. Compare `always_legitimate_test_baseline` to `test_metrics`; note that the baseline always has zero recall.

## Questions your professor might ask

**Why is 99.83% accuracy not excellent?** Because the class is 99.83% legitimate in the published dataset; the naive rule catches no fraudulent transactions.

**Why not do random splits?** Chronological splits better represent a system evaluated on future transactions; they're still imperfect when customer IDs are not present.

**What is the difference between precision and recall?** Precision asks how trustworthy alerts are; recall asks how many real frauds are detected.

**What is the decision threshold?** A model produces a continuous score. The threshold determines which scores are classified as fraud. This experiment chooses it with validation labels, not test labels.

**Why is the test set untouched?** Otherwise we would indirectly optimize the approach for the very data meant to assess out-of-sample behavior.

**Did you train on synthetic data?** Synthetic transactions are used solely for automated code checks. Real experimental model evaluation needs the original Kaggle/ULB CSV.

**Is this a working bank fraud system?** No; dataset scope and anonymization prevent robust deployment claims.