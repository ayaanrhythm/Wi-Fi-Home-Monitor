"""Models page: how good the activity model is, and what it can't do.

Every number is computed here from the saved model and the EHUNAM files.
"""

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

import charts
from predict import MODEL_PATH, load_model
from train import DATA_DIR, SPLITS, extract_features, load_split


@st.cache_data(show_spinner="Checking the model on the test data...", max_entries=2)
def evaluate(model_saved_at):
    """Score the saved model. model_saved_at makes a retrained model count as new."""
    model, names = load_model()
    out = {"names": names, "kind": type(model).__name__,
           "trees": getattr(model, "n_estimators", None) or getattr(model, "n_iter_", 0)}
    for split in ("train", "val", "test"):
        X, y = load_split(split)
        out[f"n_{split}"] = len(y)
        if split != "train":
            pred = model.predict(extract_features(X))
            out[split] = float((pred == y).mean())
    ids = list(range(len(names)))
    out["cm"] = confusion_matrix(y, pred, labels=ids)  # y, pred are the test split
    out["precision"], out["recall"], _, out["support"] = precision_recall_fscore_support(
        y, pred, labels=ids, zero_division=0)
    out["majority"] = float(np.bincount(y).max() / len(y))
    return out


st.title("Models")
st.caption("How well the activity model works, and where it doesn't.")

if not MODEL_PATH.exists():
    st.warning("No trained model yet. Run `train.py` first.")
    st.stop()
if not (DATA_DIR / "captures.csv").exists():
    st.warning("The EHUNAM dataset is missing. Run `download_data.py` first.")
    st.stop()

m = evaluate(MODEL_PATH.stat().st_mtime)

with st.container(key="card-model"):
    st.subheader("EHUNAM activity model")
    st.markdown(f":gray[Gradient-boosted trees ({m['trees']} rounds) on 4 s windows. "
                f"Trained on {m['n_train']:,} windows of {len(m['names'])} classes "
                f"(empty room + 6 activities). Tested on people {', '.join(SPLITS['test'])}, "
                f"who are not in the training data.]")
    with st.container(horizontal=True, gap="large"):
        st.metric("Test accuracy", f"{m['test']:.1%}", help=f"{m['n_test']} windows", width="content")
        st.metric("Validation accuracy", f"{m['val']:.1%}", help=f"{m['n_val']} windows", width="content")
        st.metric("Always guessing the most common", f"{m['majority']:.1%}", width="content",
                  help="The score to beat on the test windows")

with st.container(key="card-limits"):
    st.subheader(":orange[:material/warning:] Limitations")
    st.markdown("""
- **Only two rooms and seven people.** The test people are new, but the rooms are
  the same ones (a classroom and an office). Expect less in a new home.
- **It is not our hardware.** EHUNAM was recorded with a Raspberry Pi 4 (Nexmon,
  5 GHz, 80 MHz). Our ESP32 boards give different signals, so it needs retraining
  on ESP32 recordings.
- **Falls are staged.** Each fall capture is 60 s of a person dropping onto a mattress
  six times, so some "Fall" windows also contain lying or getting up.
- **Missing activities.** EHUNAM has no running, lying down or picking things up.
""")

with st.container(key="card-confusion"):
    st.subheader("Confusion matrix")
    st.caption(f"{m['n_test']} test windows. The diagonal is correct, everything else is a mistake.")
    rows = m["cm"].sum(axis=1)
    table = pd.DataFrame([
        {"true": t, "predicted": p, "n": int(m["cm"][i, j]),
         "share": m["cm"][i, j] / max(rows[i], 1)}
        for i, t in enumerate(m["names"]) for j, p in enumerate(m["names"])])
    st.altair_chart(charts.confusion(table), alt="True activity against the model's prediction")

with st.container(key="card-classes"):
    st.subheader("Per activity")
    percent = st.column_config.ProgressColumn(format="%d%%", min_value=0, max_value=100)
    st.dataframe(pd.DataFrame({
        "Activity": m["names"], "Test windows": m["support"],
        "Found (recall)": (m["recall"] * 100).round(),
        "Correct when predicted (precision)": (m["precision"] * 100).round(),
    }), hide_index=True, alt="Recall and precision for each activity",
        column_config={"Found (recall)": percent, "Correct when predicted (precision)": percent})
