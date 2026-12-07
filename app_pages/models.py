"""Models page: how good the activity model is, and what it can't do.

Every number is computed here from the saved model and the UT-HAR files.
"""

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

import charts
import ui
from predict import MODEL_PATH, load_model
from train import DATA_DIR, extract_features, load_split


@st.cache_data(show_spinner="Checking the model on the test data...", max_entries=2)
def evaluate(model_saved_at):
    """Score the saved model. model_saved_at makes a retrained model count as new."""
    model, names = load_model()
    out = {"names": names, "kind": type(model).__name__, "trees": model.n_estimators}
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


ui.page_head("Under the hood", "Models", "How well the activity model works, and where it doesn't.")

if not MODEL_PATH.exists():
    st.warning("No trained model yet. Run `train.py` first.")
    st.stop()
if not (DATA_DIR / "data" / "X_test.csv").exists():
    st.warning("The UT-HAR dataset is missing. Run `download_data.py` first.")
    st.stop()

m = evaluate(MODEL_PATH.stat().st_mtime)

with st.container(key="card-model"):
    ui.card_head("UT-HAR activity model", symbol="model_training",
                 sub=f"Random forest with {m['trees']} trees. Trained on {m['n_train']:,} "
                     f"windows of {len(m['names'])} activities.")
    with st.container(horizontal=True, gap="large"):
        st.metric("Test accuracy", f"{m['test']:.1%}", help=f"{m['n_test']} windows", width="content")
        st.metric("Validation accuracy", f"{m['val']:.1%}", help=f"{m['n_val']} windows", width="content")
        st.metric("Always guessing the most common", f"{m['majority']:.1%}", width="content",
                  help="The score to beat on the test windows")

with st.container(key="card-limits"):
    ui.card_head("Limitations", symbol="warning", sub="Read these before trusting the numbers")
    st.markdown("""
- **The accuracy is optimistic.** UT-HAR's test windows overlap its training windows,
  so the model has partly seen them before. Expect less on new people and rooms.
- **It is not our hardware.** UT-HAR was recorded with an Intel 5300 WiFi card. Our
  ESP32 boards give different signals, so it can't be assumed to work on them. It needs
  retraining on ESP32 recordings.
- **There is no "empty room" class.** The model always picks one of its activities,
  even if nobody is there.
- **The label names are not verified.** The dataset doesn't say which number is which
  activity. The names follow the order listed in the SenseFi paper.
""")

with st.container(key="card-confusion"):
    ui.card_head("Confusion matrix",
                 sub=f"{m['n_test']} test windows. The diagonal is correct, everything else is a mistake.")
    rows = m["cm"].sum(axis=1)
    table = pd.DataFrame([
        {"true": t, "predicted": p, "n": int(m["cm"][i, j]),
         "share": m["cm"][i, j] / max(rows[i], 1)}
        for i, t in enumerate(m["names"]) for j, p in enumerate(m["names"])])
    st.altair_chart(charts.confusion(table), alt="True activity against the model's prediction")

with st.container(key="card-classes"):
    ui.card_head("Per activity", sub="Recall and precision on the test windows")
    percent = st.column_config.ProgressColumn(format="%d%%", min_value=0, max_value=100)
    st.dataframe(pd.DataFrame({
        "Activity": m["names"], "Test windows": m["support"],
        "Found (recall)": (m["recall"] * 100).round(),
        "Correct when predicted (precision)": (m["precision"] * 100).round(),
    }), hide_index=True, alt="Recall and precision for each activity",
        column_config={"Found (recall)": percent, "Correct when predicted (precision)": percent})
