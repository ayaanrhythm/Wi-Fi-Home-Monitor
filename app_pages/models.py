"""Models page: the models behind the replay, how well they work, and what they can't do.

The headline scores come from the training scripts (train_esp32.py and
train.py), which test on people each model never saw. They are copied from RESULTS.md. The
"check" numbers are computed here: each saved model runs on the held-out
recordings that the replay uses.

The models are loaded with joblib, which uses pickle: only load models you
trained yourself with train_esp32.py and train.py.
"""

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

import charts
import ui

# Headline results from train_esp32.py and train.py (see RESULTS.md)
OVERVIEW = [
    ("activity", "Activity", "directions_walk", "MMU ESP32 dataset", "Unseen volunteer",
     0.579, "vs 20% by chance (5 activities)"),
    ("fall", "Falls", "personal_injury", "EHUNAM, Raspberry Pi 4", "Falls caught, unseen people",
     0.848, "16% of other activities flagged as falls"),
    ("room", "Empty room", "door_open", "EHUNAM, Raspberry Pi 4", "Empty rooms found, unseen people",
     0.961, "37% of sitting people called empty"),
]


def cm_table(y, pred, names):
    """Confusion matrix as rows for charts.confusion, plus the raw matrix."""
    cm = confusion_matrix(y, pred, labels=list(range(len(names))))
    totals = cm.sum(axis=1)
    table = pd.DataFrame([
        {"true": t, "predicted": p, "n": int(cm[i, j]), "share": cm[i, j] / max(totals[i], 1)}
        for i, t in enumerate(names) for j, p in enumerate(names)])
    return table, cm


def predict_labels(bundle, features):
    """Class indices (into bundle["class_names"]) the saved model predicts."""
    return bundle["model"].classes_[bundle["model"].predict_proba(features).argmax(axis=1)]


@st.cache_data(show_spinner="Checking the activity model on volunteers 7 and 8...", max_entries=2)
def check_activity(saved_at):
    """Saved ESP32 model on the volunteers it never trained on. saved_at: model file time."""
    import train_esp32 as te
    bundle = joblib.load(te.MODEL_PATH)
    X, meta = te.load_all()
    subj, act = meta[:, 1], meta[:, 2]
    keep = np.isin(act, list(bundle["class_map"])) & ~np.isin(subj, bundle["train_subjects"])
    names = bundle["class_names"]
    y = np.array([names.index(bundle["class_map"][a]) for a in act[keep]])
    pred = predict_labels(bundle, te.extract_esp32_features(X[keep]))
    table, _ = cm_table(y, pred, names)
    precision, recall, _, support = precision_recall_fscore_support(
        y, pred, labels=list(range(len(names))), zero_division=0)
    held = sorted(int(s) for s in set(subj[keep]))
    return {"acc": float((pred == y).mean()), "n": int(keep.sum()), "table": table,
            "names": names, "precision": precision, "recall": recall, "support": support,
            "held": held}


@st.cache_data(show_spinner="Checking the EHUNAM model on people c and e...", max_entries=2)
def check_ehunam(saved_at):
    """Saved EHUNAM model on the test people, the windows the replay uses."""
    from predict import load_model
    from train import SPLITS, extract_features, load_split
    model, names = load_model()
    X, y = load_split("test")
    pred = model.classes_[model.predict_proba(extract_features(X)).argmax(axis=1)]
    table, _ = cm_table(y, pred, names)
    precision, recall, _, support = precision_recall_fscore_support(
        y, pred, labels=list(range(len(names))), zero_division=0)
    fall, empty, sit = names.index("Fall"), names.index("Empty"), names.index("Sit")
    others = (y != fall) & (y != empty)
    return {"acc": float((pred == y).mean()), "n": len(y), "table": table, "names": names,
            "precision": precision, "recall": recall, "support": support,
            "people": SPLITS["test"], "rounds": int(getattr(model, "n_iter_", 0)),
            "falls_caught": float((pred[y == fall] == fall).mean()),
            "false_alarms": float((pred[others] == fall).mean()),
            "empty_found": float((pred[y == empty] == empty).mean()),
            "sit_as_empty": float((pred[y == sit] == empty).mean())}


def saved_at(path):
    return path.stat().st_mtime if path.exists() else None


def run_check(check, path, missing):
    """Run a check, or explain what to download if the model or data isn't there."""
    if not path.exists():
        st.info(f"No saved model yet. {missing}")
        return None
    try:
        return check(saved_at(path))
    except (OSError, KeyError, ValueError) as e:
        st.info(f"The recordings to check it on aren't on this computer. {missing}")
        st.caption(f"Details: {e}")
        return None


ui.page_head("Under the hood", "Models",
             "The two models behind the replay, tested on people they never saw.")

# Overview: one tile per model
cols = st.columns(3, gap="medium")
for col, (key, name, symbol, data, test, score, base) in zip(cols, OVERVIEW):
    with col, st.container(key=f"card-ov-{key}", height="stretch"):
        ui.card_head(name, sub=data, symbol=symbol)
        st.metric(test, f"{score:.1%}", help="Tested on people the model never trained on")
        st.caption(base)

with st.container(key="card-limits"):
    ui.card_head("Read this first", symbol="warning", sub="What these scores mean for the dashboard")
    st.markdown("""
- **The fair scores are modest.** On new people the activity model is right 58% of the
  time. When the same people are in training and testing, it looks like 98%, but that's
  because it learns each person's signal.
- **A new room is the hardest case.** Trained in two rooms and tested in a third, the
  activity model drops to 33%. EHUNAM's test people are new, but its two rooms are not.
  A real install would need some recordings from that room.
- **Falls are a "please check in", not a certainty.** The fall check catches about 85% of
  falls, but also flags 16% of other activities as falls, mostly walking and jumping.
- **A still person can look like an empty room.** 37% of sitting windows are called empty.
- **Falls and the empty room aren't ESP32.** EHUNAM was recorded on a Raspberry Pi 4 at
  5 GHz. Our boards would need their own recordings.
- **The confidences are too high.** Wrong predictions often show over 90%.
- **The replay is honest about all of this.** It only uses recordings the models never
  trained on, so its mistakes are the models' real mistakes.
""")

act_tab, ehunam_tab = st.tabs(["Activity", "Falls and empty room"])

with act_tab:
    import train_esp32 as te
    with st.container(key="card-act-about"):
        ui.card_head("Activity model", symbol="directions_walk",
                     sub="Gradient boosted trees on how each subcarrier's signal changes")
        ui.rows([
            ("database", "accent", "Data", "MMU ESP32",
             "Multimedia University, 2024. 1 ESP32, 52 subcarriers, 8 volunteers, 3 rooms"),
            ("category", "accent", "Activities", "5", "Walk, Jog, Bend down, Sit down, Stand"),
            ("person_search", "green", "Unseen volunteer", "57.9%",
             "The fair test. Range 44.5 to 69.3% across the 8 volunteers"),
            ("meeting_room", "orange", "Unseen room", "33.4%", "Trained in rooms 1 and 2, tested in room 3"),
            ("shuffle", "gray", "Random 80/20 split", "98.1%",
             "Same people in training and testing, so not a fair test"),
            ("casino", "gray", "Chance", "20%", "Guessing one of 5 activities"),
        ])
    with st.container(key="card-act-check"):
        r = run_check(check_activity, te.MODEL_PATH,
                      "Run `download_esp32.py`, then `train_esp32.py`.")
        if r:
            held = " and ".join(map(str, r["held"]))
            ui.card_head("Check: the saved model on new people",
                         sub=f"Volunteers {held}, whom the saved model never saw. "
                             f"{r['n']} windows, the same ones the replay uses.",
                         meta=f'<b class="num">{r["acc"]:.1%}</b> right')
            st.altair_chart(charts.confusion(r["table"]),
                            alt="True activity against the activity model's prediction")
            percent = st.column_config.ProgressColumn(format="%d%%", min_value=0, max_value=100)
            st.dataframe(pd.DataFrame({
                "Activity": r["names"], "Windows": r["support"],
                "Found (recall)": (r["recall"] * 100).round(),
                "Correct when predicted (precision)": (r["precision"] * 100).round(),
            }), hide_index=True, alt="Recall and precision for each activity",
                column_config={"Found (recall)": percent,
                               "Correct when predicted (precision)": percent})

with ehunam_tab:
    from predict import MODEL_PATH as EHUNAM_MODEL
    with st.container(key="card-ehunam-about"):
        ui.card_head("EHUNAM model", symbol="personal_injury",
                     sub="Gradient boosted trees on 4 s windows: signal level, motion and spectrum")
        ui.rows([
            ("database", "accent", "Data", "EHUNAM",
             "de Armas et al., 2025. Raspberry Pi 4, 5 GHz, 4 receivers, 2 rooms, 7 people"),
            ("category", "accent", "Classes", "7",
             "Empty room, Walk, Stand, Sit, Sit-stand, Jump, Fall"),
            ("person_search", "green", "Unseen people", "66.3%",
             "People c and e, all 7 classes. 80% on the validation person"),
            ("check_circle", "accent", "Falls caught", "84.8%", "The replay logs Fall or Movement"),
            ("warning", "orange", "False alarms", "16%",
             "Share of other activities flagged as falls (32% of walking)"),
            ("door_open", "accent", "Empty rooms found", "96.1%",
             "The replay logs Empty room or Resting"),
            ("chair", "orange", "Sitting called empty", "37%",
             "A still person often looks like an empty room"),
            ("casino", "gray", "Chance", "14%", "Guessing one of 7 classes"),
        ])
    with st.container(key="card-ehunam-check"):
        r = run_check(check_ehunam, EHUNAM_MODEL, "Run `download_data.py`, then `train.py`.")
        if r:
            ui.card_head("Check: the saved model on new people",
                         sub=f"People {' and '.join(r['people'])}, whom the model never saw. "
                             f"{r['n']:,} windows, the same ones the replay uses. It caught "
                             f"{r['falls_caught']:.0%} of falls, flagged {r['false_alarms']:.0%} "
                             f"of other activities as falls, and found {r['empty_found']:.0%} "
                             "of empty rooms.",
                         meta=f'<b class="num">{r["acc"]:.1%}</b> right')
            st.altair_chart(charts.confusion(r["table"], order=r["names"], truth="What happened"),
                            alt="True class against the EHUNAM model's prediction")
            percent = st.column_config.ProgressColumn(format="%d%%", min_value=0, max_value=100)
            st.dataframe(pd.DataFrame({
                "Class": r["names"], "Windows": r["support"],
                "Found (recall)": (r["recall"] * 100).round(),
                "Correct when predicted (precision)": (r["precision"] * 100).round(),
            }), hide_index=True, alt="Recall and precision for each class",
                column_config={"Found (recall)": percent,
                               "Correct when predicted (precision)": percent})
