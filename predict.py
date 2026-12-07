"""Predict activities from CSI windows using the model saved by train.py.

For now this runs on a few EHUNAM test windows (people the model never saw).
Later, feed it windows of live CSI (read over serial with pyserial), shaped
(400, 30): 4 s at 100 Hz, amplitude in 30 subcarrier bands, made the same way
as in download_data.py. predict_recent() averages the last few windows, which
is steadier than one window on its own.

Run:
    .\\.venv\\Scripts\\python.exe predict.py
"""

from pathlib import Path

import numpy as np

from train import extract_features, load_split

MODEL_PATH = Path(__file__).parent / "models" / "activity_model.joblib"


def load_model():
    import joblib  # installed with scikit-learn
    # joblib uses pickle: only load models you trained yourself with train.py
    bundle = joblib.load(MODEL_PATH)
    return bundle["model"], bundle["class_names"]


def predict(model, class_names, window):
    """Return (activity name, confidence) for one CSI window of shape (400, 30).

    The name can be "Empty": nobody is in the room.
    """
    return predict_recent(model, class_names, [window])


def predict_recent(model, class_names, windows):
    """Like predict(), averaging the class probabilities of several windows."""
    probs = model.predict_proba(extract_features(np.stack(windows))).mean(axis=0)
    best = probs.argmax()
    return class_names[model.classes_[best]], float(probs[best])


def main():
    model, class_names = load_model()
    X_test, y_test = load_split("test")
    for i in range(0, len(X_test), 250):
        activity, conf = predict(model, class_names, X_test[i])
        print(f"Predicted activity: {activity}")
        print(f"Confidence: {conf:.0%}   (true: {class_names[y_test[i]]})\n")


if __name__ == "__main__":
    main()
