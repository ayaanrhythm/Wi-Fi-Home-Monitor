"""Get the EHUNAM WiFi CSI dataset into data/EHUNAM/.

EHUNAM (de Armas et al., Scientific Data 2025; figshare
https://doi.org/10.6084/m9.figshare.28541225, CC BY 4.0) is one 78 GB zip.
We only need the single-person activity and empty-room captures of two rooms,
classroom (set MC1-05) and office (set MC1-06), from all 4 receivers: 375
captures, about 15 GB. They are pulled out of the zip one by one with HTTP range
requests, so the full zip is never downloaded.

Each capture is 60 s of one activity by one person, or of the empty room,
recorded by a Raspberry Pi 4 (Nexmon, 5 GHz, 80 MHz, about 1100 frames/s).
Every person's block in a room starts with an empty-room capture, so empty
and occupied data come from the same session.

Each capture is shrunk right after download and the .mat file is deleted:
CSI amplitude of the 241 used subcarriers, averaged into 30 bands, averaged
into 10 ms steps (100 Hz). The result:
    data/EHUNAM/captures.npz   one (6000, 30) float32 array per capture
    data/EHUNAM/captures.csv   one row per capture: room, person, activity, ...

Run:
    python download_data.py            # about 25 min, needs internet
"""

import csv
import io
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
import requests
import scipy.io as sio

ZIP_URL = "https://ndownloader.figshare.com/files/52814369"  # EHUNAM.zip
DATA_DIR = Path(__file__).parent / "data"
TARGET = DATA_DIR / "EHUNAM"
SETS = {"MC1_05": "Classroom", "MC1_06": "Office"}
RECEIVERS = {"1", "2", "3", "4"}   # 4 receivers saw every capture
ACTIVITIES = set("EFGJSTW")   # single-person activities plus E (empty)

RATE = 100                    # Hz after resampling
SECONDS = 60
BANDS = 30
# Null and pilot subcarriers of the 80 MHz captures (Subcarrier.m in the
# EHUNAM repo, carrier_remove80A, converted to 0-based indices)
DROP = np.r_[0:6, 127:131, 251:256]


def wanted(name):
    """Single-person HAR or empty-room capture of our sets and receiver?"""
    p = name.removesuffix(".mat").split("_")
    # e.g. MC1_05_1_HAR_a_F_#_#_01 or MC1_05_1_E_#_#_#_#_01
    if len(p) != 9 or f"{p[0]}_{p[1]}" not in SETS or p[2] not in RECEIVERS:
        return False
    if p[3] == "E":
        return True
    return p[3] == "HAR" and p[5] in ACTIVITIES and len(p[4]) == 1


def read_member(session, info):
    """Download and decompress one zip member (Deflate64) by HTTP range."""
    import inflate64

    head = session.get(ZIP_URL, headers={"Range": f"bytes={info.header_offset}-{info.header_offset + 29}"})
    head.raise_for_status()
    name_len, extra_len = struct.unpack("<HH", head.content[26:30])
    start = info.header_offset + 30 + name_len + extra_len
    resp = session.get(ZIP_URL, headers={"Range": f"bytes={start}-{start + info.compress_size - 1}"},
                       stream=True)
    resp.raise_for_status()
    if info.compress_type == 0:
        return b"".join(resp.iter_content(1 << 20))
    if info.compress_type != 9:
        sys.exit(f"Unexpected compression {info.compress_type} for {info.filename}")
    inf = inflate64.Inflater()
    out = io.BytesIO()
    for chunk in resp.iter_content(1 << 20):
        out.write(inf.inflate(chunk))
    data = out.getvalue()
    if len(data) != info.file_size:
        sys.exit(f"{info.filename}: got {len(data)} bytes, expected {info.file_size}")
    return data


def shrink(mat):
    """(6000, 30) float32 amplitude at 100 Hz from one capture's raw CSI."""
    csi = np.delete(mat["CSI"], DROP, axis=1)
    amp = np.abs(csi).astype(np.float32)
    amp = np.stack([b.mean(axis=1) for b in np.array_split(amp, BANDS, axis=1)], axis=1)
    # A few captures have glitches in the timestamps (jumps back or far
    # ahead); replace any step outside 0..1 s by the typical step.
    d = np.diff(mat["TimeStamp"][:, 0])
    bad = (d < 0) | (d > 1)
    d[bad] = np.median(d[~bad])
    t = np.r_[0, np.cumsum(d)]
    step = np.floor(t * RATE).astype(int)
    keep = step < RATE * SECONDS
    n = RATE * SECONDS
    sums = np.zeros((n, BANDS), np.float64)
    np.add.at(sums, step[keep], amp[keep])
    counts = np.bincount(step[keep], minlength=n)
    out = np.full((n, BANDS), np.nan, np.float32)
    out[counts > 0] = (sums[counts > 0] / counts[counts > 0, None]).astype(np.float32)
    # fill 10 ms steps without a frame with the previous value
    idx = np.where(counts > 0, np.arange(n), 0)
    np.maximum.accumulate(idx, out=idx)
    return out[idx]


def text(mat, key):
    v = mat.get(key)
    return str(v[0]) if v is not None and v.size else ""


def main():
    try:
        from remotezip import RemoteZip
    except ImportError:
        sys.exit("Missing packages: pip install -r requirements.txt")
    TARGET.mkdir(parents=True, exist_ok=True)
    # Keep what an earlier run already finished
    arrays, rows = {}, []
    if (TARGET / "captures.csv").exists():
        with open(TARGET / "captures.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        with np.load(TARGET / "captures.npz") as z:
            arrays = {k: z[k] for k in z.files}
    done = set(arrays)

    print("Reading the file list of EHUNAM.zip...")
    with RemoteZip(ZIP_URL) as z:
        members = sorted((i for i in z.infolist() if wanted(i.filename)
                          and i.filename.removesuffix(".mat") not in done), key=lambda i: i.filename)
    if not members:
        print(f"EHUNAM already present in {TARGET} ({len(rows)} captures)")
        return
    total = sum(i.file_size for i in members) / 1e9
    print(f"{len(members)} captures to add, {total:.1f} GB to download")

    # Each finished capture is kept in parts/ so an interrupted run resumes.
    parts = TARGET / "parts"
    parts.mkdir(exist_ok=True)
    with requests.Session() as session, tempfile.TemporaryDirectory() as tmp:
        for k, info in enumerate(members, 1):
            key = info.filename.removesuffix(".mat")
            part = parts / f"{key.replace('#', '-')}.npz"
            if not part.exists():
                path = Path(tmp) / "capture.mat"
                path.write_bytes(read_member(session, info))
                mat = sio.loadmat(path)
                np.savez(part, amp=shrink(mat), meta=np.array([
                    text(mat, "Activity") or "E", text(mat, "People"), text(mat, "Time"),
                    str(len(mat["TimeStamp"]))]))
            with np.load(part) as p:
                arrays[key] = p["amp"]
                activity, person, block, frames = p["meta"]
            rows.append({"capture": key, "room": SETS[key[:6]], "receiver": key[7],
                         "activity": str(activity),
                         "person": str(person), "block": str(block),  # block = start time
                         "frames": int(frames)})
            print(f"  {k:3d}/{len(members)}  {key}  {frames} frames", flush=True)

    # An empty-room capture belongs to the person whose block it starts
    # (same start time); the rest were taken between people-counting runs.
    owner = {(r["room"], r["block"]): r["person"] for r in rows if r["activity"] != "E"}
    for r in rows:
        r["receiver"] = r["capture"][7]
        if r["activity"] == "E":
            r["person"] = owner.get((r["room"], r["block"]), "")
    rows.sort(key=lambda r: r["capture"])

    np.savez_compressed(TARGET / "captures.npz", **arrays)
    with open(TARGET / "captures.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["capture", "room", "receiver", "activity", "person", "block", "frames"])
        w.writeheader()
        w.writerows(rows)
    for part in parts.glob("*.npz"):
        part.unlink()
    parts.rmdir()
    print(f"Done: {TARGET} ({len(rows)} captures)")


if __name__ == "__main__":
    main()
