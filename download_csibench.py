"""Get the parts of CSI-Bench we use into data/CSI_Bench/ (about 300 MB).

CSI-Bench (Zhu et al., NeurIPS 2025 datasets track) is WiFi CSI recorded
in real homes on many kinds of WiFi devices. Kaggle:
https://www.kaggle.com/datasets/guozhenjennzhu/csi-bench (CC BY-NC-ND 4.0).
The full set is 81 GB, so this script downloads only:

1. Fall detection, ESP32 recordings only: all 494 clips (Fall / Nonfall,
   9 people, 64 subcarriers, 5 s at 100 Hz). About 14 MB.
2. Empty room vs. a person asleep in it (from the breathing task), only
   from setups that recorded both, so the model can't cheat by telling the
   setups apart:
     home E10, setup "near fridge", 208 subcarriers: 800 + 800 clips
     home E09, 240 subcarriers: 300 + 300 clips (a different home, person
     and device, used only for testing)
   These are smart-home WiFi devices, not ESP32 (CSI-Bench has no ESP32
   empty-room data). 10 s clips at 30 Hz.

Needs a Kaggle API token in %USERPROFILE%\\.kaggle\\kaggle.json
(kaggle.com -> Settings -> API -> Create New Token).

Run:
    python download_csibench.py
"""

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

REF = "guozhenjennzhu/csi-bench"
TARGET = Path(__file__).parent / "data" / "CSI_Bench"
META = {
    "FallDetection": "FallDetection/metadata/sample_metadata.csv",
    "BreathingDetection": "BreathingDetection/metadata/sample_metadata.csv",
}


def connect():
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        return api
    except Exception as e:  # missing token or package
        sys.exit(f"Kaggle login failed: {e}\nPut your token in %USERPROFILE%\\.kaggle\\kaggle.json "
                 "(kaggle.com -> Settings -> API -> Create New Token).")


def fetch(api, remote):
    """Download one dataset file to TARGET/<remote path>, unless it's already there.

    Kaggle limits how fast you can download (HTTP 429), so on errors this
    waits and tries again, longer each time.
    """
    if (TARGET / remote).exists():
        return
    for attempt in range(8):
        try:
            api.dataset_download_file(REF, remote, path=str(TARGET), quiet=True)
            return
        except Exception as e:  # requests.HTTPError and network errors
            wait = min(10 * 2 ** attempt, 300)
            print(f"  {type(e).__name__} on {Path(remote).name}, retrying in {wait} s")
            time.sleep(wait)
    sys.exit(f"Giving up on {remote}. Run the script again later; it skips finished files.")


def metadata(api, task):
    fetch(api, META[task])
    return pd.read_csv(TARGET / META[task])


def choose(api):
    """Return the list of clip files (paths inside the dataset) to download."""
    fall = metadata(api, "FallDetection")
    fall = fall[fall["device"] == "ESP32"]
    files = ["FallDetection/" + p.lstrip("./") for p in fall["file_path"]]

    br = metadata(api, "BreathingDetection")
    picks = []
    e10 = br[(br["environment"] == "E10") & (br["deplyoment"] == "HC_near_Fridge")]
    e09 = br[(br["environment"] == "E09") & (br["num_sub"] == 240)]
    for part, n in [(e10, 800), (e09, 300)]:
        for _, group in part.groupby("label"):
            picks.append(group.sample(n=min(n, len(group)), random_state=0))
    files += ["BreathingDetection/" + p.lstrip("./")
              for p in pd.concat(picks)["file_path"]]
    return files


def main():
    api = connect()
    files = choose(api)
    todo = [f for f in files if not (TARGET / f).exists()]
    print(f"{len(files)} clips, {len(todo)} still to download...")
    done = 0
    with ThreadPoolExecutor(max_workers=2) as pool:
        for _ in pool.map(lambda f: fetch(api, f), todo):
            done += 1
            if done % 100 == 0 or done == len(todo):
                print(f"  {done}/{len(todo)}")
    print(f"Done: {TARGET}")


if __name__ == "__main__":
    main()
