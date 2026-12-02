"""Experiments A2-A7 on UT-HAR, written to results/ablations/results.json.

A2 leakage      how many test windows share raw CSI rows with training windows,
                and how well a plain 1-nearest-neighbour lookup does
A3 antennas     accuracy with 3 / 2 / 1 antennas and fewer subcarriers
                (the ESP32 has one antenna). Channels are antenna-major:
                0-29 antenna 1, 30-59 antenna 2, 60-89 antenna 3 (checked from
                the correlation drop between channels 29|30 and 59|60)
A4 window       accuracy with shorter windows (centre crop of the 250 steps)
A5 robustness   test accuracy under added noise, amplitude scaling and lost
                subcarriers, for the current model and the best one
A6 calibration  reliability bins and expected calibration error (ECE)
A7 learning     accuracy vs share of the training set used

A3, A4 and A7 use the current pipeline (v1 features + RandomForest) because
it trains in seconds; A5 and A6 compare it with HistGradientBoosting on the
v2 features (best on val in compare_models.py).

Run:
    python experiments/ablations.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_models import features_v2  # noqa: E402
from train import CLASS_NAMES, extract_features, load_split  # noqa: E402

OUT = ROOT / "results" / "ablations"
RESULTS = {}


def rf():
    return RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=0)


def hgb():
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, early_stopping=False,
                                          class_weight="balanced", random_state=0)


def fit_score(X_tr, y_tr, X_ev, y_ev, featurize=extract_features, make=rf):
    model = make().fit(featurize(X_tr), y_tr)
    return float((model.predict(featurize(X_ev)) == y_ev).mean())


def log(name, value):
    RESULTS[name] = value
    print(f"{name}: {json.dumps(value)}")


def leakage(X_tr, y_tr, X_te, y_te):
    """Exact raw-row overlap between test and train, plus 1-NN accuracy."""
    train_rows = {r.tobytes() for r in X_tr.reshape(-1, X_tr.shape[2])}
    shared = np.array([[r.tobytes() in train_rows for r in w] for w in X_te])  # (n_test, T)
    knn_raw = KNeighborsClassifier(n_neighbors=1).fit(X_tr.reshape(len(X_tr), -1), y_tr)
    knn_feat = KNeighborsClassifier(n_neighbors=1).fit(extract_features(X_tr), y_tr)
    log("A2_leakage", {
        "test_windows_sharing_any_row_with_train": round(float(shared.any(axis=1).mean()), 4),
        "test_windows_mostly_in_train_(>50%_rows)": round(float((shared.mean(axis=1) > 0.5).mean()), 4),
        "share_of_test_rows_found_in_train": round(float(shared.mean()), 4),
        "1nn_raw_test_acc": round(float((knn_raw.predict(X_te.reshape(len(X_te), -1)) == y_te).mean()), 4),
        "1nn_features_test_acc": round(float((knn_feat.predict(extract_features(X_te)) == y_te).mean()), 4),
    })


def antennas(X_tr, y_tr, X_va, y_va):
    ant = {1: [0], 2: [0, 1], 3: [0, 1, 2]}
    rows = []
    for n, ids in ant.items():
        for sc_step in (1, 2, 4):  # 30, 15, 8 subcarriers per antenna
            ch = [a * 30 + s for a in ids for s in range(0, 30, sc_step)]
            accs = [fit_score(X_tr[:, :, ch], y_tr, X_va[:, :, ch], y_va)]
            if n == 1:  # each antenna on its own, to see if one is special
                for a in (1, 2):
                    ch_a = [a * 30 + s for s in range(0, 30, sc_step)]
                    accs.append(fit_score(X_tr[:, :, ch_a], y_tr, X_va[:, :, ch_a], y_va))
            rows.append({"antennas": n, "subcarriers": len(range(0, 30, sc_step)),
                         "channels": len(ch), "val_acc": round(float(np.mean(accs)), 4),
                         "val_acc_min": round(float(np.min(accs)), 4)})
    log("A3_antennas", rows)


def window_length(X_tr, y_tr, X_va, y_va):
    rows = []
    for t in (25, 50, 100, 150, 200, 250):
        a = (250 - t) // 2
        rows.append({"steps": t, "val_acc": round(fit_score(X_tr[:, a:a + t], y_tr, X_va[:, a:a + t], y_va), 4)})
    log("A4_window", rows)


def learning_curve(X_tr, y_tr, X_va, y_va):
    rng = np.random.default_rng(0)
    rows = []
    for frac in (0.05, 0.1, 0.25, 0.5, 0.75, 1.0):
        accs = []
        for _ in range(3 if frac < 1 else 1):
            idx = rng.permutation(len(X_tr))[: max(int(frac * len(X_tr)), 50)]
            accs.append(fit_score(X_tr[idx], y_tr[idx], X_va, y_va))
        rows.append({"train_share": frac, "windows": max(int(frac * len(X_tr)), 50),
                     "val_acc": round(float(np.mean(accs)), 4)})
    log("A7_learning_curve", rows)


def robustness(models, X_te, y_te):
    rng = np.random.default_rng(0)
    sd = float(X_te.std())

    def acc(name, X):
        model, featurize = models[name]
        return round(float((model.predict(featurize(X)) == y_te).mean()), 4)

    rows = []
    perturb = [("clean", 0, lambda X, k: X)]
    perturb += [("noise", k, lambda X, k: X + rng.normal(0, k * sd, X.shape).astype(np.float32))
                for k in (0.05, 0.1, 0.2, 0.4)]
    perturb += [("scale", k, lambda X, k: X * k) for k in (0.8, 0.9, 1.1, 1.2)]
    perturb += [("drop_subcarriers", k, lambda X, k: drop(X, k, rng)) for k in (0.1, 0.25, 0.5)]
    for kind, level, fn in perturb:
        Xp = fn(X_te, level)
        rows.append({"perturbation": kind, "level": level, **{m: acc(m, Xp) for m in models}})
    log("A5_robustness", rows)


def drop(X, share, rng):
    """Lose a random share of channels per window (replaced by that window's mean)."""
    X = X.copy()
    n, _, c = X.shape
    for i in range(n):
        lost = rng.choice(c, int(share * c), replace=False)
        X[i, :, lost] = X[i].mean()
    return X


def calibration(models, X_te, y_te, bins=10):
    out = {}
    for name, (model, featurize) in models.items():
        p = model.predict_proba(featurize(X_te))
        conf, pred = p.max(axis=1), model.classes_[p.argmax(axis=1)]
        ok = pred == y_te
        edges = np.linspace(0, 1, bins + 1)
        rows, ece = [], 0.0
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (conf > lo) & (conf <= hi)
            if m.any():
                rows.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(m.sum()),
                             "mean_conf": round(float(conf[m].mean()), 4),
                             "accuracy": round(float(ok[m].mean()), 4)})
                ece += m.mean() * abs(conf[m].mean() - ok[m].mean())
        fall = CLASS_NAMES.index("Fall")
        out[name] = {"ece": round(float(ece), 4), "mean_conf": round(float(conf.mean()), 4),
                     "accuracy": round(float(ok.mean()), 4), "bins": rows,
                     "fall_conf_when_true_fall": round(float(conf[(y_te == fall) & ok].mean()), 4)}
    log("A6_calibration", out)


def main():
    t0 = time.perf_counter()
    X_tr, y_tr = load_split("train")
    X_va, y_va = load_split("val")
    X_te, y_te = load_split("test")

    leakage(X_tr, y_tr, X_te, y_te)
    antennas(X_tr, y_tr, X_va, y_va)
    window_length(X_tr, y_tr, X_va, y_va)
    learning_curve(X_tr, y_tr, X_va, y_va)

    models = {
        "RandomForest_v1": (rf().fit(extract_features(X_tr), y_tr), extract_features),
        "HistGradientBoosting_v2": (hgb().fit(features_v2(X_tr), y_tr), features_v2),
    }
    robustness(models, X_te, y_te)
    calibration(models, X_te, y_te)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(RESULTS, indent=2))
    print(f"\nWrote {OUT / 'results.json'} in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
