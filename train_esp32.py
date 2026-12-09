"""Train an activity model on real ESP32 CSI (the MMU dataset).

Data: data/ESP32_MMU/ from download_esp32.py. Each trial is about 185
packets (about 3-4 s) of 52 subcarrier amplitudes from one ESP32.

Classes: 5 of the dataset's 10 activities that happen at home. The two
walking directions are merged into Walk, and squatting and forward bend
into Bend down (the model mostly can't tell them apart). The other four
(jumping jack, hand swing, bouncing basketball) are left out.

Honest testing: the dataset has 8 volunteers. The headline score is
leave-one-volunteer-out: train on 7 people, test on the 8th, repeated for
all 8. Every test trial is from a person the model has never seen. For
comparison it also prints a random 80/20 split (same people in train and
test, much too optimistic) and a train-on-two-rooms, test-on-the-third
score.

The saved model is trained on volunteers 1-6 only, so volunteers 7 and 8
stay unseen for replay_esp32.py.

Run:
    .\\.venv\\Scripts\\python.exe train_esp32.py
"""

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix

from esp32_csi import list_trials, load_trial
from train import extract_features

ROOT = Path(__file__).parent
CACHE = ROOT / "data" / "esp32_mmu_cache.npz"
MODEL_PATH = ROOT / "models" / "esp32_model.joblib"

WINDOW = 180  # packets per window, about 3.5 s
# MMU activity number -> class name used on the dashboard
CLASS_MAP = {4: "Walk", 5: "Walk", 7: "Jog", 2: "Bend down", 8: "Bend down",
             9: "Sit down", 10: "Stand"}
CLASS_NAMES = ["Walk", "Jog", "Bend down", "Sit down", "Stand"]
TRAIN_SUBJECTS = [1, 2, 3, 4, 5, 6]  # 7 and 8 are held out for the replay


def fix_length(x, n=WINDOW):
    """Cut or pad (repeat last packet) a (packets, subcarriers) array to n packets."""
    if len(x) >= n:
        return x[:n]
    return np.pad(x, ((0, n - len(x)), (0, 0)), mode="edge")


def load_all():
    """Return windows (N, WINDOW, 52) and meta (N, 4) = env, subject, activity, trial.

    Parsing 4,800 CSV files takes about a minute, so the result is cached.
    """
    if CACHE.exists():
        d = np.load(CACHE)
        return d["X"], d["meta"]
    print("Reading trial files (about a minute, cached afterwards)...")
    trials = list_trials()
    X = np.stack([fix_length(load_trial(p)) for p, *_ in trials])
    meta = np.array([info for _, *info in trials])
    np.savez_compressed(CACHE, X=X, meta=meta)
    return X, meta


def extract_esp32_features(X):
    """Feature matrix for CSI windows (N, T, 52) or one window (T, 52).

    Raw amplitude depends a lot on the room and where the boards stand, so
    most features use the *relative* change of each subcarrier (amplitude
    divided by its own mean in the window), which is mostly movement.
    """
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 2:
        X = X[None]
    basic = extract_features(X)  # per-subcarrier mean/std/min/max/range/diff
    R = X / (X.mean(axis=1, keepdims=True) + 1e-3)
    S = R - R.mean(axis=1, keepdims=True)
    # How fast things change: spectrum of the relative change, averaged over subcarriers
    spec = np.abs(np.fft.rfft(S, axis=1)).mean(axis=2)[:, 1:41]
    # When in the window the movement happens (6 time chunks)
    chunks = np.stack([c.std(axis=1).mean(axis=1) for c in np.array_split(S, 6, axis=1)], 1)
    # Main patterns across subcarriers (top 3 principal components over time)
    pcs = []
    for s in S:
        u, sv, _ = np.linalg.svd(s, full_matrices=False)
        pc = u[:, :3] * sv[:3]
        pcs.append(np.concatenate([
            sv[:5] / (sv.sum() + 1e-6), sv[:5],
            np.abs(np.fft.rfft(pc, axis=0))[1:41].ravel(),
            np.abs(np.diff(pc, axis=0)).mean(axis=0),
            [np.abs(s).mean()], np.percentile(np.abs(s).mean(axis=1), [10, 50, 90]),
        ]))
    return np.concatenate([basic, R.std(axis=1), np.abs(np.diff(R, axis=1)).mean(axis=1),
                           spec, chunks, np.array(pcs)], axis=1)


def new_model():
    return HistGradientBoostingClassifier(max_iter=300, random_state=0)


def main():
    X, meta = load_all()
    env, subj, act = meta[:, 0], meta[:, 1], meta[:, 2]
    keep = np.isin(act, list(CLASS_MAP))
    X, env, subj = X[keep], env[keep], subj[keep]
    y = np.array([CLASS_NAMES.index(CLASS_MAP[a]) for a in act[keep]])
    print(f"{len(y)} windows, {len(CLASS_NAMES)} classes, "
          f"{len(set(subj))} volunteers, {len(set(env))} room setups")
    F = extract_esp32_features(X)

    # 1. Leave one volunteer out (the honest score)
    accs, preds = [], np.empty_like(y)
    for s in sorted(set(subj)):
        test = subj == s
        m = new_model().fit(F[~test], y[~test])
        preds[test] = m.predict(F[test])
        accs.append((preds[test] == y[test]).mean())
        print(f"  test on volunteer {s}: {accs[-1]:.3f}")
    print(f"\nLeave-one-volunteer-out accuracy: {np.mean(accs):.3f} "
          f"(std {np.std(accs):.3f}, chance {1 / len(CLASS_NAMES):.3f})\n")
    print(classification_report(y, preds, target_names=CLASS_NAMES, digits=3))
    print("Confusion matrix (rows = true, cols = predicted):")
    print(confusion_matrix(y, preds))

    # 2. New room: train on setups 1 and 2, test on setup 3 (through a wall)
    test = env == 3
    acc = new_model().fit(F[~test], y[~test]).score(F[test], y[test])
    print(f"\nTrain rooms 1+2, test room 3 (unseen room): {acc:.3f}")

    # 3. Random 80/20 split, for comparison only (same people in train and test)
    idx = np.random.default_rng(0).permutation(len(y))
    tr, te = idx[: int(0.8 * len(y))], idx[int(0.8 * len(y)):]
    acc = new_model().fit(F[tr], y[tr]).score(F[te], y[te])
    print(f"Random 80/20 split (optimistic, not a fair test): {acc:.3f}")

    # Final model: volunteers 1-6, scored once on unseen volunteers 7 and 8
    train = np.isin(subj, TRAIN_SUBJECTS)
    model = new_model().fit(F[train], y[train])
    print(f"\nSaved model (volunteers 1-6) on volunteers 7+8: "
          f"{model.score(F[~train], y[~train]):.3f}")
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "class_names": CLASS_NAMES, "class_map": CLASS_MAP,
                 "train_subjects": TRAIN_SUBJECTS, "window": WINDOW}, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
