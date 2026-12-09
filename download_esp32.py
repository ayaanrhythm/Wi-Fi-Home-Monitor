"""Get the MMU ESP32 CSI activity dataset into data/ESP32_MMU/.

Dataset: "Radio Frequency-based Human Activity Dataset collected using the
ESP32 Microcontroller in Line-of-sight and Non-line-of-sight Indoor
Experiment Setups", Zhe Yu Lim and Lee-Yeng Ong, Multimedia University,
Malaysia. Mendeley Data, DOI 10.17632/x4x5xttvwt.1, licence CC BY 4.0.
Paper: Data in Brief 57 (2024) 111101, DOI 10.1016/j.dib.2024.111101.

An ESP32 receives packets from a D-Link AX3000 router. 8 volunteers did
10 activities, 20 trials each, in 3 room setups (E1 and E2 line of sight,
E3 through a wooden wall). One .csv file per trial, named Ex_Sy_Az_Ti.csv.

About 113 MB download.

Run:
    python download_esp32.py                    # download from Mendeley, then unzip
    python download_esp32.py path\\to\\file.zip   # unzip a copy you already have
"""

import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

DATASET_PAGE = "https://data.mendeley.com/datasets/x4x5xttvwt/1"
ZIP_URL = ("https://data.mendeley.com/public-files/datasets/x4x5xttvwt/files/"
           "1c84fdd2-4105-43d2-868a-2394c1287593/file_downloaded")
ZIP_SHA256 = "dbd2aace6430691d8e2c811d47cc43ce8ce60c076081995b31e32361162c87f4"
DATA_DIR = Path(__file__).parent / "data"
TARGET = DATA_DIR / "ESP32_MMU"


def download(zip_path):
    print("Downloading the ESP32 dataset (about 113 MB)...")
    tmp = zip_path.with_suffix(".part")
    try:
        # Mendeley refuses Python's default User-Agent, so send a plain one
        req = urllib.request.Request(ZIP_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
            total = int(r.headers.get("Content-Length", 0))
            done = 0
            while chunk := r.read(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {done / 1e6:.0f} / {total / 1e6:.0f} MB", end="")
        print()
        tmp.replace(zip_path)
    except OSError as e:
        tmp.unlink(missing_ok=True)
        sys.exit(f"Download failed: {e}\nDownload the zip by hand from {DATASET_PAGE}\n"
                 "and run:  python download_esp32.py path\\to\\file.zip")


def check_hash(zip_path):
    sha = hashlib.sha256()
    with open(zip_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
    if sha.hexdigest() != ZIP_SHA256:
        sys.exit(f"{zip_path} is not the expected dataset zip (SHA-256 mismatch).")


def unzip(zip_path):
    check_hash(zip_path)
    print(f"Unzipping {zip_path}...")
    TARGET.mkdir(parents=True, exist_ok=True)
    base = TARGET.resolve()
    with zipfile.ZipFile(zip_path) as z:
        members = [m for m in z.namelist() if m.lower().endswith(".csv")]
        if not members:
            sys.exit(f"{zip_path} has no .csv files inside. Is it the right file?")
        for m in members:  # refuse any entry that would land outside the target
            if not (base / m).resolve().is_relative_to(base):
                sys.exit(f"Unsafe path in archive: {m}")
        z.extractall(TARGET, members=members)
    print(f"Extracted {len(members)} trial files")


def main():
    if TARGET.exists() and any(TARGET.rglob("*.csv")):
        print(f"ESP32 dataset already present in {TARGET}")
        return
    DATA_DIR.mkdir(exist_ok=True)
    if len(sys.argv) > 1:
        unzip(Path(sys.argv[1]))
    else:
        zip_path = DATA_DIR / "ESP32_MMU.zip"
        if not zip_path.exists():
            download(zip_path)
        unzip(zip_path)
        zip_path.unlink()
    print(f"Done: {TARGET}")


if __name__ == "__main__":
    main()
