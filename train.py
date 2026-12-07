"""Train the activity model on EHUNAM (empty room + 6 activities).

Data (made by download_data.py):
    data/EHUNAM/captures.npz   one (6000, 30) array per 60 s capture: CSI
                               amplitude at 100 Hz in 30 subcarrier bands
    data/EHUNAM/captures.csv   room, person and activity of each capture

Two rooms (classroom, office), 7 people. Each person did every activity for
60 s, and each person's block starts with a 60 s capture of the empty room.
The captures are cut into 4 s windows (400 steps x 30 bands) every 1 s.

Split by person, so the test people are never seen in training:
    val  = person b,  test = people c and e,  train = everyone else.
An empty-room capture goes with the person whose block it starts; empty
captures taken between other runs go to train.

Model: summary and spectrum features per window (extract_features) ->
gradient-boosted trees. It beat a random forest on the val people (0.80 vs 0.78).
The model is fit on train, checked on val, and scored once on test.

Run:
    python train.py
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data" / "EHUNAM"
MODEL_PATH = ROOT / "models" / "activity_model.joblib"

# EHUNAM activity code -> name used everywhere else (log, dashboard, agent)
CODES = {"E": "Empty", "W": "Walk", "S": "Stand", "T": "Sit",
         "G": "Sit-stand", "J": "Jump", "F": "Fall"}
CLASS_NAMES = list(CODES.values())
EMPTY = "Empty"

WIN, STEP = 400, 100           # 4 s windows every 1 s at 100 Hz
SPLITS = {"val": ["b"], "test": ["c", "e"]}
# Captures with fewer frames (under ~500 per second, mostly receiver 4 in the
# office) are mostly gaps filled in by download_data.py, so they are skipped.
MIN_FRAMES = 30000
# Frequency bands (Hz) for the spectrum features
BANDS_HZ = [(0.1, 0.5), (0.5, 1), (1, 2), (2, 4), (4, 8), (8, 20), (20, 50)]


def captures():
    """Capture table with a `split` column."""
    meta = pd.read_csv(DATA_DIR / "captures.csv", dtype=str, keep_default_na=False)
    meta = meta[meta["frames"].astype(int) >= MIN_FRAMES].copy()
    meta["split"] = "train"
    for split, people in SPLITS.items():
        meta.loc[meta["person"].isin(people), "split"] = split
    return meta


def windows(capture):
    """Cut one (T, 30) capture into (N, WIN, 30) windows."""
    starts = range(0, len(capture) - WIN + 1, STEP)
    return np.stack([capture[s:s + WIN] for s in starts])


def load_split(split, with_capture=False):
    """Return (X, y) for 'train', 'val' or 'test'. X has shape (N, 400, 30).

    With with_capture=True also return each window's capture name; windows of
    one capture are consecutive and in time order.
    """
    meta = captures()
    meta = meta[meta["split"] == split]
    with np.load(DATA_DIR / "captures.npz") as z:
        parts = [windows(z[c]) for c in meta["capture"]]
    labels = [CLASS_NAMES.index(CODES[a]) for a in meta["activity"]]
    y = np.concatenate([np.full(len(p), lab) for p, lab in zip(parts, labels)])
    if with_capture:
        cap = np.concatenate([np.full(len(p), c) for p, c in zip(parts, meta["capture"])])
        return np.concatenate(parts), y, cap
    return np.concatenate(parts), y


def extract_features(X):
    """Turn CSI windows (N, T, C) into a feature matrix.

    Per subcarrier band: mean, std, min, max, range, and mean absolute first
    difference (how much the signal moves, a rough motion-energy measure).

    Then the same window relative to its own mean (so the receiver's gain
    drops out): how much it varies, summed over bands, the power in each
    frequency band (slow drift vs. walking vs. a sudden fall), and how much
    the bands move together (a body moving changes them all at once).
    """
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 2:  # a single window (T, C)
        X = X[None]
    diff = np.abs(np.diff(X, axis=1)).mean(axis=1)
    mn, mx = X.min(axis=1), X.max(axis=1)
    absolute = [X.mean(axis=1), X.std(axis=1), mn, mx, mx - mn, diff]

    R = X / (X.mean(axis=1, keepdims=True) + 1e-6) - 1
    std = R.std(axis=1)
    move = np.abs(np.diff(R, axis=1)).mean(axis=1)
    spread = np.percentile(R, 95, axis=1) - np.percentile(R, 5, axis=1)
    summary = lambda A: np.stack([A.mean(1), A.std(1), np.median(A, 1), A.max(1)], axis=1)

    power = np.abs(np.fft.rfft(R - R.mean(axis=1, keepdims=True), axis=1)) ** 2
    freq = np.fft.rfftfreq(X.shape[1], d=0.01)
    band_power = np.stack([power[:, (freq >= a) & (freq < b)].sum(axis=1) for a, b in BANDS_HZ],
                          axis=1).mean(axis=2)                      # (N, bands)
    share = band_power / (band_power.sum(axis=1, keepdims=True) + 1e-12)

    Z = (R - R.mean(axis=1, keepdims=True)) / (std[:, None] + 1e-9)
    corr = np.einsum("ntc,ntd->ncd", Z, Z) / X.shape[1]
    iu = np.triu_indices(X.shape[2], 1)
    together = np.stack([corr[:, iu[0], iu[1]].mean(1), np.abs(corr[:, iu[0], iu[1]]).mean(1)], axis=1)

    relative = [summary(std), summary(move), summary(spread), np.log(band_power + 1e-12), share,
                together, np.log(std + 1e-6)]
    return np.concatenate(absolute + relative, axis=1)


def main():
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")
    X_test, y_test = load_split("test")
    print(f"train {len(y_train)}  val {len(y_val)}  test {len(y_test)} windows "
          f"(test people: {', '.join(SPLITS['test'])})")

    F_train, F_val, F_test = map(extract_features, (X_train, X_val, X_test))

    model = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=0
    )
    model.fit(F_train, y_train)

    print(f"val accuracy:  {model.score(F_val, y_val):.3f}")
    test_pred = model.predict(F_test)
    print(f"test accuracy: {(test_pred == y_test).mean():.3f}\n")
    ids = list(range(len(CLASS_NAMES)))
    print(classification_report(y_test, test_pred, labels=ids, target_names=CLASS_NAMES,
                                digits=3, zero_division=0))
    print("Confusion matrix (rows = true, cols = predicted):")
    print(confusion_matrix(y_test, test_pred, labels=ids))

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "class_names": CLASS_NAMES}, MODEL_PATH)
    print(f"\nSaved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
