"""Read-only demo dashboard: shows *real training artifacts* when available.

To launch: streamlit run app.py
No fabricated sample results are shown if the dataset has not been analyzed.
"""
import json
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "artifacts"
METRICS = OUTPUT / "metrics.json"
PREDICTIONS = OUTPUT / "test_predictions.csv"

st.set_page_config(page_title="Fraud Detection | ML Lab", page_icon="💳", layout="wide")
st.markdown("""
<style>
.stApp {background: #0d0d13; color: #f7f7fc;}
h1,h2,h3 {color: #f7f7fc;}
[data-testid="stMetricValue"] {color: #ff4aa2;}
div[data-testid="stMetric"] {background: #20202b; border: 1px solid #43404c;
  border-radius: 12px; padding: 15px;}
</style>
""", unsafe_allow_html=True)
st.title("CREDIT CARD / FRAUD DETECTION")
st.caption("Educational model-comparison dashboard · ULB/Kaggle dataset · not a banking decision system")

if not (METRICS.exists() and PREDICTIONS.exists()):
    st.info("No results yet. Download the ULB dataset, place data/raw/creditcard.csv, "
            "then run: python scripts/train.py")
    st.markdown("[Dataset source (Kaggle)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)")
    st.stop()

info = json.loads(METRICS.read_text(encoding="utf-8"))
rows = pd.read_csv(PREDICTIONS)
test = info["test_metrics"]
st.subheader("Held-out test performance")
a, b, c, d = st.columns(4)
a.metric("Average precision (AP)", f"{test['average_precision_pr_auc']:.3f}")
b.metric("Recall", f"{test['recall']:.1%}")
c.metric("Precision", f"{test['precision']:.1%}")
d.metric("F1 score", f"{test['f1']:.3f}")
st.write(f"Selected on validation: **{info['chosen_model'].replace('_',' ').title()}**. "
         f"Threshold: **{test['threshold']:.3f}** (never tuned on this test set).")
st.write(f"True positives: **{test['tp']}** · False positives: **{test['fp']}** · "
         f"False negatives: **{test['fn']}** · True negatives: **{test['tn']}**")

st.subheader("Evaluation plots")
left, right = st.columns(2)
with left:
    st.image(str(OUTPUT / "validation_pr_curves.png"), caption="Models compared on validation only")
with right:
    st.image(str(OUTPUT / "test_confusion_matrix.png"), caption="Selected model on untouched test rows")

st.subheader("Inspect predictions from the held-out test")
st.caption("These anonymized scores come from the actual dataset. Do not interpret them as "
           "calibrated probabilities or real-world financial advice.")
filter_choice = st.radio("Filter", ["Flagged as fraud", "All", "Missed fraud"], horizontal=True)
if filter_choice == "Flagged as fraud":
    rows = rows[rows["predicted_class"] == 1]
elif filter_choice == "Missed fraud":
    rows = rows[(rows["actual_class"] == 1) & (rows["predicted_class"] == 0)]
st.dataframe(rows.sort_values("model_score", ascending=False).head(150), hide_index=True,
             use_container_width=True)
st.warning("Limited to two historical days and anonymized PCA features. Not validated for deployment.")
