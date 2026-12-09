"""Read ESP32 CSI data (ESP-CSI tool format) into amplitude arrays.

The ESP32 prints one CSV line per received packet, starting with CSI_DATA.
Its last field is the raw CSI buffer: pairs of signed bytes (imaginary,
real) per subcarrier. For the MMU dataset that is 104 numbers = 52
subcarriers. The same parsing works for lines read live over serial.

Also loads trials from the MMU ESP32 dataset (see download_esp32.py).
Each trial file is named Ex_Sy_Az_Ti.csv: environment x (1-3), subject
(volunteer) y (1-8), activity z (1-10), trial i (1-20).
"""

import csv
import re
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).parent / "data" / "ESP32_MMU"
N_SUBCARRIERS = 52

# Activity number in the file name -> what the volunteer did (paper, Table 1)
MMU_ACTIVITIES = {
    1: "Jumping jack",
    2: "Squatting",
    3: "Hand swing",
    4: "Walking (towards Rx)",
    5: "Walking (towards Tx)",
    6: "Bouncing basketball",
    7: "Jogging in place",
    8: "Forward bend",
    9: "Sitting down on chair",
    10: "Standing",
}

_NAME = re.compile(r"E(\d)_S(\d)_A(\d+)_T(\d+)\.csv$", re.IGNORECASE)


def csi_amplitude(raw):
    """Turn one raw CSI buffer ("[i0, r0, i1, r1, ...]" or a list) into amplitudes."""
    if isinstance(raw, str):
        raw = [int(v) for v in re.findall(r"-?\d+", raw)]
    v = np.asarray(raw, dtype=np.float32).reshape(-1, 2)
    return np.hypot(v[:, 0], v[:, 1])


def parse_line(line):
    """Parse one CSI_DATA serial line. Returns (rssi, amplitudes) or None."""
    if not line.startswith("CSI_DATA"):
        return None
    head, _, raw = line.partition('"')
    fields = head.split(",")
    try:
        return int(fields[6]), csi_amplitude(raw)
    except (IndexError, ValueError):
        return None


def load_trial(path):
    """Return the amplitude matrix (packets, subcarriers) for one trial file."""
    rows = []
    with open(path, newline="") as f:
        for rec in csv.DictReader(f):
            amp = csi_amplitude(rec["data"])
            if len(amp) == N_SUBCARRIERS:
                rows.append(amp)
    return np.stack(rows)


def trial_info(path):
    """(environment, subject, activity, trial) numbers from a trial file name."""
    m = _NAME.search(Path(path).name)
    if not m:
        raise ValueError(f"Not a trial file name: {path}")
    return tuple(int(g) for g in m.groups())


def list_trials(data_dir=DATA_DIR):
    """All trial files, sorted, with their (env, subject, activity, trial) numbers."""
    files = sorted(p for p in Path(data_dir).rglob("*.csv") if _NAME.search(p.name))
    if not files:
        raise FileNotFoundError(f"No trial files in {data_dir}. Run download_esp32.py first.")
    return [(p, *trial_info(p)) for p in files]
