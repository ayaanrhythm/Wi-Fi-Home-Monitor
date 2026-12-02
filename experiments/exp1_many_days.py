"""Experiment 1: how well does the whole system (model + alert rules) do over many days?

simulate_day.py replays one scripted day. Here we replay the same routine
with many different random seeds (a different UT-HAR test window for every
step each day) and score the alerts each day would raise, using the same
rule functions the dashboard uses (activity_log.find_falls / find_inactivity).

Nothing is written to data/activity_log.db: events are built in memory.

Per day we record:
  - fall caught:     the scripted 19:30 fall was predicted as Fall with
                     confidence >= threshold (a red "Possible fall" alert)
  - fall soft:       predicted Fall but below the threshold (orange notice)
  - false falls:     other steps predicted as Fall (confident / low-confidence)
  - quiet caught:    the scripted 13:10-16:20 quiet afternoon raised an
                     inactivity alert; extra gaps are counted too
  - status:          the colour the dashboard banner would show

The model is run once on every test window, then days are sampled from those
predictions, so 1000 days take seconds. Because each day draws from the same
500 test windows, the per-day numbers also have an exact expected value,
which is printed next to the simulated mean.

Run (after download_data.py and train.py):
    python experiments/exp1_many_days.py            # 1000 days, threshold 0.5
    python experiments/exp1_many_days.py --days 200 --threshold 0.6
"""

import argparse
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from activity_log import find_falls, find_inactivity  # noqa: E402
from predict import load_model  # noqa: E402
from simulate_day import ROUTINE  # noqa: E402
from train import extract_features, load_split  # noqa: E402

OUT = ROOT / "results" / "exp1"
DAY = date(2026, 1, 5)  # any fixed past date: only clock times matter
FALL_CLOCK = "19:30"
QUIET = ("13:10", "16:20")


def at(clock):
    h, m = map(int, clock.split(":"))
    return datetime.combine(DAY, datetime.min.time()) + timedelta(hours=h, minutes=m)


def predict_all(model, X):
    """Predicted class index and confidence for every window."""
    probs = model.predict_proba(extract_features(X))
    best = probs.argmax(axis=1)
    return model.classes_[best], probs[np.arange(len(probs)), best]


def score_day(events, threshold, hours):
    falls = find_falls(events, min_confidence=threshold)
    end_of_day = datetime.combine(DAY, datetime.max.time())
    gaps = find_inactivity(events, hours=hours, now=end_of_day)
    fall_t = at(FALL_CLOCK)
    at_fall = falls[falls["time"] == fall_t]
    other = falls[falls["time"] != fall_t]
    quiet_a, quiet_b = at(QUIET[0]), at(QUIET[1])
    quiet_hit = any(a <= quiet_a + timedelta(minutes=1) and b >= quiet_b - timedelta(minutes=1)
                    for a, b in gaps)
    caught = bool(at_fall["confident"].any())
    if falls["confident"].any():
        status = "red"
    elif gaps or not falls.empty:
        status = "orange"
    else:
        status = "green"
    return {
        "fall_caught": caught,
        "fall_soft": bool(not caught and not at_fall.empty),
        "false_falls_confident": int(other["confident"].sum()),
        "false_falls_soft": int((~other["confident"]).sum()),
        "red_banner_from_false_fall_only": bool(not caught and other["confident"].any()),
        "quiet_caught": quiet_hit,
        "extra_gaps": len(gaps) - int(quiet_hit),
        "status": status,
    }


def expected(pred, conf, y, fall_idx, routine_idx, threshold):
    """Exact per-day expectations, averaged over all test windows of each class."""
    def rate(cls, conf_ok):
        mask = y == cls
        return float(((pred[mask] == fall_idx) & conf_ok[mask]).mean())

    hi = conf >= threshold
    lo = ~hi
    others = [c for c in routine_idx if c != fall_idx] + [fall_idx] * (routine_idx.count(fall_idx) - 1)
    return {
        "fall_caught": rate(fall_idx, hi),
        "false_falls_confident": sum(rate(c, hi) for c in others),
        "false_falls_soft": sum(rate(c, lo) for c in others),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=1000)
    parser.add_argument("--threshold", type=float, default=0.5, help="fall alert min confidence")
    parser.add_argument("--hours", type=float, default=2.0, help="inactivity alert limit")
    args = parser.parse_args()

    model, class_names = load_model()
    X_test, y_test = load_split("test")
    pred, conf = predict_all(model, X_test)
    fall_idx = class_names.index("Fall")
    routine_idx = [class_names.index(a) for _, a in ROUTINE]
    by_class = {c: np.flatnonzero(y_test == c) for c in set(routine_idx)}
    times = [at(clock) for clock, _ in ROUTINE]

    rows, step_rows = [], []
    for seed in range(args.days):
        rng = np.random.default_rng(seed)
        picks = [rng.choice(by_class[c]) for c in routine_idx]
        events = pd.DataFrame({
            "time": pd.to_datetime(times),
            "activity": [class_names[pred[i]] for i in picks],
            "confidence": conf[picks],
        })
        correct = int(sum(pred[i] == c for i, c in zip(picks, routine_idx)))
        rows.append({"seed": seed, "correct_steps": correct, **score_day(events, args.threshold, args.hours)})
        for (clock, true_act), i in zip(ROUTINE, picks):
            step_rows.append({"seed": seed, "clock": clock, "true": true_act,
                              "predicted": class_names[pred[i]], "confidence": float(conf[i])})
    days = pd.DataFrame(rows)

    # Threshold sweep for the fall alert, exact expectations (no sampling noise)
    sweep = pd.DataFrame([{"threshold": t, **expected(pred, conf, y_test, fall_idx, routine_idx, t)}
                          for t in np.round(np.arange(0.0, 1.0001, 0.05), 2)])

    exp = expected(pred, conf, y_test, fall_idx, routine_idx, args.threshold)
    n = len(ROUTINE)
    summary = {
        "days": args.days,
        "threshold": args.threshold,
        "inactivity_hours": args.hours,
        "steps_per_day": n,
        "step_accuracy_mean": round(days["correct_steps"].mean() / n, 4),
        "days_all_steps_correct": round(float((days["correct_steps"] == n).mean()), 4),
        "fall_caught_rate": round(float(days["fall_caught"].mean()), 4),
        "fall_caught_expected": round(exp["fall_caught"], 4),
        "fall_soft_rate": round(float(days["fall_soft"].mean()), 4),
        "fall_missed_rate": round(float((~days["fall_caught"] & ~days["fall_soft"]).mean()), 4),
        "false_confident_falls_per_day": round(float(days["false_falls_confident"].mean()), 4),
        "false_confident_falls_expected": round(exp["false_falls_confident"], 4),
        "days_with_false_confident_fall": round(float((days["false_falls_confident"] > 0).mean()), 4),
        "false_soft_falls_per_day": round(float(days["false_falls_soft"].mean()), 4),
        "quiet_caught_rate": round(float(days["quiet_caught"].mean()), 4),
        "extra_gaps_per_day": round(float(days["extra_gaps"].mean()), 4),
        "status_counts": days["status"].value_counts().to_dict(),
    }

    steps = pd.DataFrame(step_rows)
    per_step = (steps.assign(ok=steps["true"] == steps["predicted"])
                .groupby(["clock", "true"], sort=False)
                .agg(accuracy=("ok", "mean"),
                     predicted_fall=("predicted", lambda s: (s == "Fall").mean()))
                .reset_index())
    confusions = (steps[steps["true"] != steps["predicted"]]
                  .value_counts(["true", "predicted"]).rename("count").reset_index())
    confusions["per_day"] = confusions["count"] / args.days

    OUT.mkdir(parents=True, exist_ok=True)
    days.to_csv(OUT / "days.csv", index=False)
    sweep.to_csv(OUT / "threshold_sweep.csv", index=False)
    per_step.to_csv(OUT / "per_step.csv", index=False)
    confusions.to_csv(OUT / "confusions.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))

    print(json.dumps(summary, indent=2))
    print("\nMost common mistakes per simulated day:")
    print(confusions.head(8).to_string(index=False))
    print("\nFall alert vs threshold (exact expectations):")
    print(sweep.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nWrote results to {OUT}")


if __name__ == "__main__":
    main()
    import plot_exp1  # same folder; draws the charts from the CSVs just written
    plot_exp1.main()
