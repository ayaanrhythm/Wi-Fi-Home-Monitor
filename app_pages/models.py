"""Models page: the models behind the replay, how well they work, and what they can't do.

The headline scores come from the training scripts, which test on people
(or a home) each model never saw. They are copied from RESULTS.md. The
"check" numbers are computed here: each saved model runs on the held-out
recordings that the replay uses.

The models are loaded with joblib, which uses pickle: only load models you
trained yourself with the train_*.py scripts.
"""

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

import charts
import ui

# Headline results from train_esp32.py and train_csibench.py (see RESULTS.md)
OVERVIEW = [
    ("activity", "Activity", "directions_walk", "MMU ESP32 dataset", "Unseen volunteer",
     0.579, "20% by chance (5 activities)"),
    ("fall", "Falls", "personal_injury", "CSI-Bench, ESP32 clips", "Unseen person",
     0.613, '56% by always saying "Fall"'),
    ("room", "Empty room", "door_open", "CSI-Bench, smart-home WiFi", "Unseen home",
     0.623, "50% by chance"),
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


@st.cache_data(show_spinner="Checking the fall model on people U19 and U21...", max_entries=2)
def check_fall(saved_at):
    import train_csibench as cb
    bundle = joblib.load(cb.FALL_MODEL)
    clips, meta = cb.load_fall()
    held = meta["user"].isin(bundle["replay_users"]).to_numpy()
    y = (meta["label"][held] == "Fall").astype(int).to_numpy()
    pred = predict_labels(bundle, np.stack([cb.fall_features(c) for c in clips[held]]))
    table, cm = cm_table(y, pred, ["No fall", "Fall"])
    return {"acc": float((pred == y).mean()), "n": int(held.sum()), "table": table, "cm": cm,
            "people": list(bundle["replay_users"])}


@st.cache_data(show_spinner="Checking the empty-room model on home E09...", max_entries=2)
def check_room(saved_at):
    import train_csibench as cb
    bundle = joblib.load(cb.PRESENCE_MODEL)
    clips, meta = cb.load_task("BreathingDetection", lambda m: m["environment"] == "E09")
    y = (meta["label"] == "sleep").astype(int).to_numpy()
    pred = predict_labels(bundle, np.stack([cb.presence_features(c) for c in clips]))
    table, cm = cm_table(y, pred, ["Empty room", "Asleep"])
    return {"acc": float((pred == y).mean()), "n": len(y), "table": table, "cm": cm}


@st.cache_data(show_spinner="Checking the UT-HAR model on its test data...", max_entries=2)
def check_uthar(saved_at):
    from predict import load_model
    from train import extract_features, load_split
    model, names = load_model()
    out = {"names": names, "trees": model.n_estimators}
    for split in ("train", "val", "test"):
        X, y = load_split(split)
        out[f"n_{split}"] = len(y)
        if split != "train":
            pred = model.predict(extract_features(X))
            out[split] = float((pred == y).mean())
    out["table"], _ = cm_table(y, pred, names)  # y, pred are the test split
    out["majority"] = float(np.bincount(y).max() / len(y))
    return out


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
             "The three models behind the replay, tested on people and homes they never saw.")

# Overview: one tile per model
cols = st.columns(3, gap="medium")
for col, (key, name, symbol, data, test, score, base) in zip(cols, OVERVIEW):
    with col, st.container(key=f"card-ov-{key}", height="stretch"):
        ui.card_head(name, sub=data, symbol=symbol)
        st.metric(test, f"{score:.1%}", help="Leave one out: tested on people or a home "
                                                "the model never trained on")
        st.caption(f"vs {base}")

with st.container(key="card-limits"):
    ui.card_head("Read this first", symbol="warning", sub="What these scores mean for the dashboard")
    st.markdown("""
- **The fair scores are modest.** On new people the models are right about 58 to 62% of
  the time. When the same people are in training and testing, the activity model looks
  like 98%, but that's because it learns each person's signal.
- **A new room is the hardest case.** Trained in two rooms and tested in a third, the
  activity model drops to 33%. A real install would need some recordings from that room.
- **Falls are a "please check in", not a certainty.** The fall model catches about 3 of 4
  falls, but also flags 45% of ordinary movements as falls.
- **The empty-room model isn't ESP32.** CSI-Bench has no ESP32 empty-room data, so it was
  trained on smart-home WiFi devices. It often mistakes a sleeping person for an empty room.
- **The confidences are too high.** Wrong predictions often show over 90%.
- **The replay is honest about all of this.** It only uses recordings the models never
  trained on, so its mistakes are the models' real mistakes.
""")

act_tab, fall_tab, room_tab, uthar_tab = st.tabs(
    ["Activity", "Falls", "Empty room", "UT-HAR (first model)"])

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

with fall_tab:
    import train_csibench as cb
    with st.container(key="card-fall-about"):
        ui.card_head("Fall model", symbol="personal_injury",
                     sub="Gradient boosted trees on bursts of motion and what comes before and after")
        ui.rows([
            ("database", "accent", "Data", "CSI-Bench",
             "ESP32 clips from its fall task: 494 clips of 5 s, 9 people, real homes"),
            ("person_search", "green", "Unseen person", "61.3%",
             "The fair test. Range 47.5 to 71.4% across the 9 people"),
            ("check_circle", "accent", "Falls caught", "74%", "About 3 of every 4 falls"),
            ("warning", "orange", "False alarms", "45%", "Share of ordinary movements flagged as falls"),
            ("casino", "gray", 'Always saying "Fall"', "56.1%", "The score to beat"),
        ])
    with st.container(key="card-fall-check"):
        r = run_check(check_fall, cb.FALL_MODEL,
                      "Run `download_csibench.py` (needs a Kaggle token), then `train_csibench.py`.")
        if r:
            (tn, fp), (fn, tp) = r["cm"]
            ui.card_head("Check: the saved model on new people",
                         sub=f"People {' and '.join(r['people'])}, whom the saved model never saw. "
                             f"{r['n']} clips. It caught {tp} of {tp + fn} falls and flagged "
                             f"{fp} of {tn + fp} ordinary movements.",
                         meta=f'<b class="num">{r["acc"]:.1%}</b> right')
            st.altair_chart(charts.confusion(r["table"], order=["Fall", "No fall"],
                                             truth="What happened", unit="Clips", height=220),
                            alt="Falls and non-falls against the fall model's prediction")

with room_tab:
    with st.container(key="card-room-about"):
        ui.card_head("Empty-room model", symbol="door_open",
                     sub="Gradient boosted trees on breathing-speed signal changes")
        ui.rows([
            ("database", "accent", "Data", "CSI-Bench",
             "Empty room vs. someone asleep, smart-home WiFi devices (not ESP32)"),
            ("home", "accent", "Trained on", "Home E10", "800 empty and 800 asleep clips of 10 s"),
            ("person_search", "green", "Unseen home", "62.3%",
             "Home E09: a different home, person and device type"),
            ("check_circle", "accent", "Empty rooms found", "81%", "On the unseen home"),
            ("bed", "orange", "Sleepers found", "44%", "A still, sleeping person often looks like an empty room"),
            ("casino", "gray", "Chance", "50%", "Two equal groups"),
        ])
    with st.container(key="card-room-check"):
        r = run_check(check_room, cb.PRESENCE_MODEL,
                      "Run `download_csibench.py` (needs a Kaggle token), then `train_csibench.py`.")
        if r:
            ui.card_head("Check: the saved model on a new home",
                         sub=f"Home E09, which the model never saw. {r['n']} clips, "
                             "the same ones the replay uses.",
                         meta=f'<b class="num">{r["acc"]:.1%}</b> right')
            st.altair_chart(charts.confusion(r["table"], order=["Empty room", "Asleep"],
                                             truth="What was there", unit="Clips", height=220),
                            alt="Empty room and asleep against the empty-room model's prediction")

with uthar_tab:
    from predict import MODEL_PATH as UTHAR_MODEL
    from train import DATA_DIR as UTHAR_DATA
    st.caption("The first model, from before we had ESP32 data. The replay doesn't use it.")
    if not (UTHAR_DATA / "data" / "X_test.csv").exists():
        st.info("The UT-HAR dataset isn't on this computer. Run `download_data.py`, then `train.py`.")
    else:
        r = run_check(check_uthar, UTHAR_MODEL, "Run `train.py`.")
        if r:
            with st.container(key="card-uthar"):
                ui.card_head("UT-HAR activity model", symbol="model_training",
                             sub=f"Random forest with {r['trees']} trees. Trained on "
                                 f"{r['n_train']:,} windows of {len(r['names'])} activities, "
                                 "recorded with an Intel 5300 WiFi card, not an ESP32.")
                with st.container(horizontal=True, gap="large"):
                    st.metric("Test accuracy", f"{r['test']:.1%}", help=f"{r['n_test']} windows",
                              width="content")
                    st.metric("Validation accuracy", f"{r['val']:.1%}",
                              help=f"{r['n_val']} windows", width="content")
                    st.metric("Always guessing the most common", f"{r['majority']:.1%}",
                              width="content", help="The score to beat on the test windows")
                st.markdown("""
- **The accuracy is optimistic.** UT-HAR's test windows overlap its training windows,
  so the model has partly seen them before.
- **There is no "empty room" class**, and the label names follow the order in the
  SenseFi paper, since the dataset doesn't say which number is which activity.
""")
            with st.container(key="card-uthar-confusion"):
                ui.card_head("Confusion matrix", sub=f"{r['n_test']} test windows. "
                             "The diagonal is correct, everything else is a mistake.")
                st.altair_chart(charts.confusion(r["table"]),
                                alt="True activity against the UT-HAR model's prediction")
