"""Train the fall model and the empty-room model on CSI-Bench clips.

Data: data/CSI_Bench/ from download_csibench.py.

1. Fall model: ESP32 clips (64 subcarriers, 5 s), Fall vs Nonfall.
   Honest test: leave one person out (9 people). The saved model is
   trained without people U19 and U21, who are kept for replay_esp32.py.

2. Presence model: empty room vs. a person asleep in the room (the
   hardest case, since a sleeping person barely moves). Smart-home WiFi
   devices, not ESP32. Trained on home E10 only. Honest test: home E09, a
   different home, person and device type the model never saw. The
   features don't depend on the number of subcarriers, so a model trained
   on E10's 208 subcarriers can run on E09's 240.

Run:
    .\\.venv\\Scripts\\python.exe train_csibench.py
"""

from pathlib import Path

import h5py
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix


ROOT = Path(__file__).parent
DATA = ROOT / "data" / "CSI_Bench"
FALL_MODEL = ROOT / "models" / "fall_model.joblib"
PRESENCE_MODEL = ROOT / "models" / "presence_model.joblib"
REPLAY_FALL_USERS = ["U19", "U21"]  # kept out of the saved fall model


def load_clip(task, file_path):
    """CSI amplitudes of one clip as (time, subcarriers)."""
    with h5py.File(DATA / task / file_path.lstrip("./"), "r") as f:
        return f["CSI_amps"][:, :, 0].T.astype(np.float32)


def load_task(task, keep):
    """(clips, metadata rows) for the downloaded clips of one task that match keep()."""
    meta = pd.read_csv(DATA / task / "metadata" / "sample_metadata.csv")
    meta = meta[keep(meta)]
    meta = meta[[(DATA / task / p.lstrip("./")).exists() for p in meta["file_path"]]]
    clips = [load_clip(task, p) for p in meta["file_path"]]
    return clips, meta.reset_index(drop=True)


def load_fall():
    clips, meta = load_task("FallDetection", lambda m: m["device"] == "ESP32")
    return np.stack(clips), meta


def load_presence():
    clips, meta = load_task("BreathingDetection",
                            lambda m: m["environment"].isin(["E10", "E09"]))
    return clips, meta


def presence_features(x):
    """Features of one clip (time, subcarriers) that work for any subcarrier count.

    Relative change of each subcarrier, summarized across subcarriers: its
    spectrum in frequency bands (a sleeping person adds a slow breathing
    rhythm, about 0.2-0.5 Hz), how much it varies, and how similarly the
    subcarriers move. The clips are 10 s at 30 Hz.
    """
    x = x[:, x.mean(axis=0) > 1e-3]  # drop unused subcarriers
    r = x / x.mean(axis=0) - 1
    r = r - r.mean(axis=0)
    spec = np.abs(np.fft.rfft(r, axis=0))
    spec = (spec / (spec.sum(axis=0, keepdims=True) + 1e-9)).mean(axis=1)  # 0.1 Hz bins
    bands = [spec[a:b].sum() for a, b in [(1, 2), (2, 4), (4, 6), (6, 10), (10, 20),
                                          (20, 50), (50, None)]]
    sd = r.std(axis=0)
    corr = np.abs(np.corrcoef(r.T)[np.triu_indices(r.shape[1], 1)])
    f = np.concatenate([bands, np.percentile(sd, [10, 50, 90]),
                        [np.nanmean(corr), np.nanpercentile(corr, 90), np.log(np.median(sd) + 1e-9)]])
    return np.nan_to_num(f)


def fall_features(x):
    """Features of one ESP32 clip (time, subcarriers), 5 s at 100 Hz.

    A fall is a short burst of movement followed by stillness, so this looks
    at the motion energy over time: its peak, how long the burst lasts, and
    how much movement there is before and after it, plus the overall spectrum.
    """
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 3:
        return np.stack([fall_features(c) for c in x])
    x = x[:, x.mean(axis=0) > 0.5]  # drop unused subcarriers
    r = x / (x.mean(axis=0) + 1e-3) - 1
    energy = np.abs(np.diff(r, axis=0)).mean(axis=1)
    k = np.convolve(energy, np.ones(25) / 25, "same")  # smoothed over 0.25 s
    peak, med = k.max(), np.median(k) + 1e-6
    i = k.argmax()
    before = k[max(0, i - 150):max(1, i - 50)].mean() if i > 60 else k[:50].mean()
    after = k[i + 50:i + 150].mean() if i < len(k) - 60 else k[-50:].mean()
    chunks = np.sort([c.mean() for c in np.array_split(k, 10)])
    spec = np.abs(np.fft.rfft(r - r.mean(axis=0), axis=0)).mean(axis=1)[1:60]
    spec = spec / (spec.sum() + 1e-9)
    f = np.concatenate([[peak, med, peak / med, (k > 0.5 * peak).mean(), before / peak,
                         after / peak, (after + 1e-6) / (before + 1e-6), energy.std(),
                         np.percentile(k, 90) / med], chunks, spec])
    return np.nan_to_num(f)


def new_model():
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0)


def report(y, pred, names):
    print(classification_report(y, pred, target_names=names, digits=3))
    print("Confusion matrix (rows = true, cols = predicted):")
    print(confusion_matrix(y, pred))


def train_fall():
    print("=== Fall model (ESP32 clips) ===")
    X, meta = load_fall()
    y = (meta["label"] == "Fall").astype(int).to_numpy()  # 1 = Fall
    users = meta["user"].to_numpy()
    print(f"{len(y)} clips ({y.sum()} falls), {len(set(users))} people")
    F = fall_features(X)

    pred = np.empty_like(y)
    for u in sorted(set(users)):
        test = users == u
        pred[test] = new_model().fit(F[~test], y[~test]).predict(F[test])
        print(f"  test on {u}: {(pred[test] == y[test]).mean():.3f} ({test.sum()} clips)")
    print(f"\nLeave-one-person-out accuracy: {(pred == y).mean():.3f} "
          f"(always saying 'Fall' would get {y.mean():.3f})\n")
    report(y, pred, ["Nonfall", "Fall"])

    train = ~np.isin(users, REPLAY_FALL_USERS)
    model = new_model().fit(F[train], y[train])
    print(f"\nSaved model (without {', '.join(REPLAY_FALL_USERS)}) on them: "
          f"{model.score(F[~train], y[~train]):.3f}")
    joblib.dump({"model": model, "class_names": ["Nonfall", "Fall"],
                 "replay_users": REPLAY_FALL_USERS}, FALL_MODEL)


def train_presence():
    print("\n=== Presence model (empty room vs. person asleep) ===")
    clips, meta = load_presence()
    F = np.stack([presence_features(c) for c in clips])
    y = (meta["label"] == "sleep").astype(int).to_numpy()  # 1 = someone there
    home = meta["environment"].to_numpy()
    tr, te = home == "E10", home == "E09"
    print(f"train: home E10, {tr.sum()} clips   test: home E09, {te.sum()} clips")

    # Within E10: leave one device out (same home, a device it didn't see)
    dev = meta["device"].to_numpy()
    accs = []
    for d in sorted(set(dev[tr])):
        t = tr & (dev == d)
        accs.append(new_model().fit(F[tr & ~t], y[tr & ~t]).score(F[t], y[t]))
    print(f"Same home, unseen device: {np.mean(accs):.3f} (std {np.std(accs):.3f})")

    model = new_model().fit(F[tr], y[tr])
    pred = model.predict(F[te])
    print(f"Unseen home E09: {(pred == y[te]).mean():.3f}\n")
    report(y[te], pred, ["Empty", "Person"])
    joblib.dump({"model": model, "class_names": ["Empty", "Person"],
                 "train_homes": ["E10"]}, PRESENCE_MODEL)


def main():
    FALL_MODEL.parent.mkdir(exist_ok=True)
    train_fall()
    train_presence()
    print(f"\nSaved {FALL_MODEL.name} and {PRESENCE_MODEL.name} in {FALL_MODEL.parent}")


if __name__ == "__main__":
    main()
