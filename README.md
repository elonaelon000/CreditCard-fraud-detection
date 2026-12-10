# Credit Card Fraud Detection | Machine Learning

**A reproducible, educational comparison of Logistic Regression and Random Forest for detecting rare fraudulent transactions.**


## Research question

**Can a classification model identify fraudulent transactions substantially better than an always-legitimate baseline when fraud is extremely rare?** The goal is to compare precision, recall, F1, and average precision (AP; an area-under-precision-recall summary), not just overall accuracy.

## Dataset and attribution

- **Source:** Machine Learning Group (MLG), Université Libre de Bruxelles (ULB), jointly collected with Worldline; [Credit Card Fraud Detection on Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
- **Published dataset:** 284,807 anonymized transactions from European cardholders over two days in September 2013; 492 transactions (about **0.172%**) were fraudulent.
- **Columns:** `V1`–`V28` are anonymized PCA components; `Time` is seconds since the first transaction, `Amount` is the transaction amount, and `Class` is 0 (legitimate) or 1 (fraud).
- **Dataset licensing:** Refer to the license/terms shown on the Kaggle dataset page. This repository **does not redistribute the dataset**. Its original source code is licensed separately under MIT.

**Why accuracy alone is misleading:** A classifier labeling every transaction legitimate would achieve approximately **99.83% accuracy** on the full published dataset, yet catch **zero fraud**. This is a calculation from the dataset's published class counts, **not** a trained-model result.

## Run locally

1. Install Python 3.10+ and download `creditcard.csv` from the dataset link above (Kaggle login may be required).
2. Place the CSV at **`data/raw/creditcard.csv`**. Do not commit or upload it to GitHub.
3. From the root of this repository, run:

```bash
python -m pip install -r requirements.txt
python scripts/train.py
```

The training script also accepts explicit input and output locations:

```bash
python scripts/train.py --help
python scripts/train.py --data /path/to/creditcard.csv --output /path/to/local-results
```

Replace the example paths with real local paths. Separate output directories let you preserve previous experiment artifacts rather than writing a new run into the same directory. The default `data/raw/` and `artifacts/` contents are ignored by Git; keep any custom locations outside the repository or explicitly ignore them too. Do not publish the source dataset or per-transaction outputs.

4. Generated results will appear in **`artifacts/`** when using the default output location:

| File | Meaning |
| --- | --- |
| `metrics.json` | Data audit, validation comparisons, held-out test metrics, baseline |
| `class_balance.png` | Real dataset's class distribution (log scale) |
| `validation_pr_curves.png` | Both models' precision-recall curves on validation |
| `test_confusion_matrix.png` | Final chosen model on the untouched test set |
| `test_predictions.csv` | Anonymized held-out rows and predictions |
| `selected_model.joblib` | Trained classifier (load only trusted local artifacts) |

For the optional interactive dashboard, run:

```bash
streamlit run app.py
```

It shows setup instructions until *real* experiment artifacts exist; it never invents performance statistics. The dashboard reads from the default `artifacts/` directory, not the custom `--output` location. To use the dashboard, run the experiment with the default output path.

## Run in Google Colab

Open [the Colab setup notebook](notebooks/01_colab_quickstart.ipynb) or upload it into Colab. The notebook walks through cloning the repository, installing requirements, uploading the CSV into the appropriate folder, training, and viewing generated plots. Avoid committing `creditcard.csv` to your repository.

## Experiment design

1. Validate the CSV schema and remove **exact duplicate rows**, reporting the number removed.
2. Sort by `Time` and split into **60% train, 20% validation, 20% untouched test**. Each partition must include both classes.
3. Use the 28 PCA variables, `log1p(Amount)`, and two cyclic elapsed-time components as numerical features. `Time` is *elapsed time*; these periodic features are an approximation, not verified clock-of-day information.
4. Train **class-weighted Logistic Regression** with scaling fitted on training rows only, plus **class-weighted Random Forest**.
5. Compare validation **average precision (AP)**; select the highest-AP model and choose its decision threshold by validation F1 only.
6. Evaluate the chosen model *once* on untouched test rows. Compare against an always-legitimate baseline. Save plots and a machine-readable report.

All steps use `random_state=42` where randomness is involved. The pipeline deliberately avoids SMOTE or any test-set balancing; changes to class prevalence can distort evaluation. The script saves real outputs only after receiving the actual dataset.

## Run tests without downloading the dataset

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Tests generate a **small synthetic fixture only to check software behavior**, including input validation, chronological splitting, threshold selection, and end-to-end file creation. These synthetic test results are *not* claims about credit-card fraud model performance.

## Repository structure

```text
CreditCard-fraud-detection/
├── app.py                         # Streamlit presentation dashboard
├── data/raw/.gitkeep              # User-supplied CSV goes here, ignored by Git
├── docs/methodology.md            # Research choices and limitations
├── docs/presentation_guide.md     # 7-minute talk and anticipated Q&A
├── notebooks/01_colab_quickstart.ipynb
├── scripts/train.py               # CLI experiment
├── src/fraud_detection/
│   ├── data.py                    # CSV audit + chronological splits
│   ├── features.py                # Model features
│   └── experiment.py              # Training, selection, metrics, graphics
├── tests/                         # Self-contained synthetic code tests
├── .github/workflows/tests.yml    # GitHub Actions tests
├── requirements.txt
└── LICENSE                        # MIT; covers code only
```

## Interpreting the metrics

- **Precision:** Of transactions *flagged*, what fraction were really fraudulent? Higher precision reduces false alarms.
- **Recall:** Of *actual frauds*, what fraction were caught? Higher recall misses fewer frauds.
- **F1:** Harmonic mean of precision and recall at a specified threshold.
- **Average precision (AP):** Summary of precision-recall ranking quality, more informative than raw accuracy for this class imbalance. AP is a discrete summary, not necessarily the trapezoidal PR-AUC.
- **False negatives:** Fraud transactions missed by the model. **False positives:** Legitimate transactions incorrectly flagged.

## Presentation materials

A nine-slide editable PowerPoint accompanies the project download. It deliberately contains **no invented model results**. Use [`docs/presentation_guide.md`](docs/presentation_guide.md) for a seven-minute talk outline and question-and-answer preparation. After executing the real dataset, replace the Results slide placeholders with test metrics and `artifacts/test_confusion_matrix.png`.

## Important limitations

The dataset is historical (2013), covers only two days, contains anonymized PCA components, and lacks cardholder/business context. Chronological row splits are more realistic than random mixing but **cannot prevent customer/entity leakage** because no account identifiers are provided. Exact deduplication is a methodological choice that changes sample prevalence. Class-weighted models may yield *uncalibrated* scores, so do not treat them as reliable fraud probabilities without further calibration. No fairness, security, deployment, or real-world cost evaluation has been completed. **This is not an operational fraud-detector.**

## Credits and references

- MLG–ULB / Worldline. [Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
- Scikit-learn, [Common pitfalls: data leakage](https://scikit-learn.org/stable/common_pitfalls.html).
- Scikit-learn, [Precision-recall: AP and class imbalance](https://scikit-learn.org/stable/modules/model_evaluation.html#precision-recall-f-measure-metrics).

**Implementation:** Original educational experiment code in this repository. The external dataset remains credited to its providers.
