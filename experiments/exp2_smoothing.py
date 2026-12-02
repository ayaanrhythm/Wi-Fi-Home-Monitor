"""Experiment B2: does voting over several windows cut false fall alerts?

Same simulated routine as exp1, but every step now looks at k windows of the
true activity and averages their class probabilities (soft vote) before
logging one event. k = 1 is exp1. Run for the current model (RandomForest,
v1 features) and the best model from compare_models.py (HistGradientBoosting,
v2 features), so this also gives the system-level comparison of the two.

Caveat: the k windows are drawn independently from the test set. Real
consecutive windows are correlated, so real gains from voting will be smaller,
and each extra window adds one window of delay before an event is logged.

Run:
    python experiments/exp2_smoothing.py
Writes results/exp2/results.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from compare_models import features_v2  # noqa: E402
from exp1_many_days import ROUTINE, at, score_day  # noqa: E402
from train import CLASS_NAMES, extract_features, load_split  # noqa: E402

OUT = HERE.parent / "results" / "exp2"
DAYS = 1000
THRESHOLD = 0.5


def models():
    return {
        "RandomForest_v1": (RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                   n_jobs=-1, random_state=0), extract_features),
        "HistGradientBoosting_v2": (HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.08, early_stopping=False, class_weight="balanced",
            random_state=0), features_v2),
    }


def simulate(probs, classes, y_te, k):
    routine_idx = [CLASS_NAMES.index(a) for _, a in ROUTINE]
    by_class = {c: np.flatnonzero(y_te == c) for c in set(routine_idx)}
    times = pd.to_datetime([at(clock) for clock, _ in ROUTINE])
    rows = []
    for seed in range(DAYS):
        rng = np.random.default_rng(seed)
        acts, confs, correct = [], [], 0
        for c in routine_idx:
            idx = rng.choice(by_class[c], size=k, replace=len(by_class[c]) < k)
            p = probs[idx].mean(axis=0)
            best = p.argmax()
            acts.append(CLASS_NAMES[classes[best]])
            confs.append(float(p[best]))
            correct += classes[best] == c
        events = pd.DataFrame({"time": times, "activity": acts, "confidence": confs})
        rows.append({"correct": correct, **score_day(events, THRESHOLD, 2.0)})
    d = pd.DataFrame(rows)
    n = len(ROUTINE)
    return {
        "k": k,
        "step_accuracy": round(float(d["correct"].mean() / n), 4),
        "days_all_correct": round(float((d["correct"] == n).mean()), 4),
        "fall_caught": round(float(d["fall_caught"].mean()), 4),
        "false_red_falls_per_day": round(float(d["false_falls_confident"].mean()), 4),
        "false_soft_falls_per_day": round(float(d["false_falls_soft"].mean()), 4),
    }


def main():
    X_tr, y_tr = load_split("train")
    X_te, y_te = load_split("test")
    out = {}
    for name, (model, featurize) in models().items():
        model.fit(featurize(X_tr), y_tr)
        probs = model.predict_proba(featurize(X_te))
        out[name] = [simulate(probs, model.classes_, y_te, k) for k in (1, 3, 5)]
        for r in out[name]:
            print(name, json.dumps(r))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(out, indent=2))
    print(f"Wrote {OUT / 'results.json'}")


if __name__ == "__main__":
    main()
