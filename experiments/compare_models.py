"""Compare activity models on UT-HAR: pick on val, report test once.

Why: the baseline features in train.py (mean, std, min, max, range, mean
|diff| per channel) do not change if a window is played backwards. "Sit down"
and "Stand up" are close to time-reversed versions of each other, so the
baseline cannot tell them apart from the order of events. The v2 features add
order-aware ones: per-segment means (the window cut into 5 parts), a signed
trend per channel, and frequency band energy per antenna.

Run:
    python experiments/compare_models.py
Writes results/models/comparison.csv
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from train import CLASS_NAMES, extract_features, load_split  # noqa: E402

OUT = ROOT / "results" / "models"
SEGMENTS = 5
BANDS = [(1, 3), (3, 6), (6, 10), (10, 16), (16, 25), (25, 40), (40, 70), (70, 126)]  # FFT bins


def features_v2(X):
    """Baseline stats + order-aware features. (N, T, C) -> (N, F)."""
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 2:
        X = X[None]
    n, t, c = X.shape
    base = extract_features(X)
    seg = X[:, : t - t % SEGMENTS].reshape(n, SEGMENTS, -1, c).mean(axis=2)   # (n, 5, c)
    seg = (seg - X.mean(axis=1, keepdims=True)).reshape(n, -1)               # shape over time
    tt = np.linspace(-1, 1, t, dtype=np.float32)[None, :, None]
    trend = (X * tt).mean(axis=1) / (tt ** 2).mean()                          # signed slope
    centered = X - X.mean(axis=1, keepdims=True)
    power = np.abs(np.fft.rfft(centered, axis=1)) ** 2                        # (n, t//2+1, c)
    per_ant = power.reshape(n, power.shape[1], 3, c // 3).mean(axis=3)        # (n, f, 3)
    bands = np.stack([per_ant[:, a:b].sum(axis=1) for a, b in BANDS], axis=1)
    bands = np.log1p(bands).reshape(n, -1)
    return np.concatenate([base, seg, trend, bands], axis=1)


def reversal_check(model, featurize, X, y, cls):
    """Share of windows of class `cls` whose prediction changes when played backwards."""
    m = y == cls
    a = model.predict(featurize(X[m]))
    b = model.predict(featurize(X[m][:, ::-1]))
    return float((a != b).mean())


def main():
    X_tr, y_tr = load_split("train")
    X_va, y_va = load_split("val")
    X_te, y_te = load_split("test")
    sit, stand, fall = (CLASS_NAMES.index(k) for k in ("Sit down", "Stand up", "Fall"))

    feats = {"v1": extract_features, "v2": features_v2}
    cache = {}
    for name, fn in feats.items():
        t0 = time.perf_counter()
        cache[name] = [fn(X) for X in (X_tr, X_va, X_te)]
        print(f"features {name}: {cache[name][0].shape[1]} dims ({time.perf_counter() - t0:.1f} s)")

    candidates = [
        ("RandomForest (current)", "v1", lambda: RandomForestClassifier(
            n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=0)),
        ("RandomForest", "v2", lambda: RandomForestClassifier(
            n_estimators=500, class_weight="balanced", n_jobs=-1, random_state=0)),
        ("ExtraTrees", "v2", lambda: ExtraTreesClassifier(
            n_estimators=800, class_weight="balanced", n_jobs=-1, random_state=0)),
        ("HistGradientBoosting", "v2", lambda: HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.08, early_stopping=False, class_weight="balanced",
            random_state=0)),
        ("LogisticRegression", "v2", lambda: make_pipeline(
            StandardScaler(), LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced"))),
    ]

    rows = []
    for name, fset, make in candidates:
        F_tr, F_va, F_te = cache[fset]
        model = make()
        t0 = time.perf_counter()
        model.fit(F_tr, y_tr)
        fit_s = time.perf_counter() - t0
        p_va, p_te = model.predict(F_va), model.predict(F_te)
        t0 = time.perf_counter()
        for i in range(50):
            model.predict_proba(feats[fset](X_te[i]))
        ms = (time.perf_counter() - t0) / 50 * 1000
        row = {
            "model": name, "features": fset, "dims": F_tr.shape[1],
            "val_acc": (p_va == y_va).mean(), "val_macro_f1": f1_score(y_va, p_va, average="macro"),
            "val_sit_recall": recall_score(y_va, p_va, labels=[sit], average=None)[0],
            "val_fall_recall": recall_score(y_va, p_va, labels=[fall], average=None)[0],
            "test_acc": (p_te == y_te).mean(), "test_macro_f1": f1_score(y_te, p_te, average="macro"),
            "test_sit_recall": recall_score(y_te, p_te, labels=[sit], average=None)[0],
            "test_fall_recall": recall_score(y_te, p_te, labels=[fall], average=None)[0],
            "sit_changes_when_reversed": reversal_check(model, feats[fset], X_te, y_te, sit),
            "fit_s": fit_s, "ms_per_window": ms,
        }
        rows.append(row)
        print(f"{name:<24} {fset}  val {row['val_acc']:.3f}  f1 {row['val_macro_f1']:.3f}  "
              f"test {row['test_acc']:.3f}  fit {fit_s:.0f}s")

    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "comparison.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n" + df.round(3).to_string(index=False))
    print(f"\nWrote {OUT / 'comparison.csv'}")


if __name__ == "__main__":
    main()
