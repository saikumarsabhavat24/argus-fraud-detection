"""Score one real CSV row at a time."""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from src.core import ACTIONS, COLUMNS, anomaly, costs, explain, features, probability

st.set_page_config(page_title="Argus", layout="wide")
st.title("Argus · Transaction review")
st.caption("Offline replay  /  European card transactions  /  September 2013")
path = Path("models/argus.joblib")
if not path.exists():
    st.info("Train first with python -m src.train")
    st.stop()
bundle = joblib.load(path)


@st.cache_data
def load_rows(filename, modified):
    # The file timestamp invalidates the cache when the CSV changes.
    # Pandas reads the single CSV inside the ZIP without extracting it.
    rows = pd.read_csv(filename, usecols=COLUMNS + ["Time", "Class"])
    # Cache just the test period used for replay.
    return rows[rows.Time >= rows.Time.quantile(0.8)].copy()


data = Path("data/creditcard.csv")
if not data.is_file():
    data = Path("data/creditcard.zip")
if data.is_file():
    rows = load_rows(data, data.stat().st_mtime)
    if st.checkbox("Browse known fraud examples only"):
        rows = rows[rows.Class == 1]
    number = st.number_input("Example number", 1, len(rows), 1)
    row = rows.iloc[[number - 1]]
else:
    upload = st.file_uploader("Select a one-row CSV with Amount and V1 through V28", "csv")
    if upload is None:
        st.stop()
    try:
        row = pd.read_csv(upload, nrows=1)
    except ValueError:
        st.error("Cannot read CSV. Check the header and encoding.")
        st.stop()

try:
    x = features(row[COLUMNS].astype(float))
    amount = float(row.Amount.iloc[0])
except (KeyError, IndexError, ValueError):
    st.error("Provide one numeric row with V1–V28 and a nonnegative Amount.")
    st.stop()

p = probability(bundle, x)[0]
expected = costs(p, amount)[0]
score = anomaly(x, bundle["mean"], bundle["spread"])[0]
left, middle, right = st.columns(3)
left.metric("Lowest expected cost", ACTIONS[expected.argmin()])
middle.metric("Estimated fraud probability", f"{p:.4%}")
right.metric("Transaction", f"€{amount:,.2f}")
st.caption("Expected cost  ·  " + "   /   ".join(
    f"{name} €{value:.3f}" for name, value in zip(ACTIONS, expected)))
st.write(f"Gaussian score {score:.2f} · Training cutoff {bundle['cutoff']:.2f}")
if score > bundle["cutoff"]:
    st.warning("Unusual transaction. This independent signal does not change the decision.")

st.subheader("What moved the model score?")
values = explain(bundle["model"], x)
effects = pd.Series(values.values[0], index=x.columns)
top = effects.abs().nlargest(8).index
st.bar_chart(effects[top].rename("SHAP").to_frame(), horizontal=True, sort=False)
st.caption("Positive bars raise the raw fraud score. These contributions precede calibration.")
with st.expander("Inspect inputs and recorded outcome"):
    st.dataframe(row)
