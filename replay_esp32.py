"""Replay recorded WiFi CSI through the models into the activity log.

This is a stand-in for a live ESP32 feed. Recorded CSI clips are run
through the trained models now, and the *predicted* result is logged to
data/activity_log.db. The dashboard and the AI agent read that log as
usual. The log is marked as replayed, and the dashboard says so.

Only clips the models never trained on are replayed:
  - activities: MMU ESP32 dataset, volunteers 7 and 8 (esp32_model)
  - falls and empty room: EHUNAM, people c and e (activity_model from
    train.py). Raspberry Pi 4 at 5 GHz, not ESP32.
EHUNAM's model has 7 classes; for a fall step only "Fall or not" is used,
and for a room step only "Empty or not". A fall step predicted as no fall
is logged as "Movement". A room step is logged as "Empty room" or "Resting"
(someone there but still: an EHUNAM "Sit" window).
Without the EHUNAM data (download_data.py, then train.py) the fall and room
steps are skipped.

Modes:
    python replay_esp32.py --days 60   # fill the last 60 days, ending today
    python replay_esp32.py --day       # fill only today
    python replay_esp32.py             # live: one clip every 10 s, logged at the current time
    python replay_esp32.py --every 3   # live, faster

--days and --day start from an empty log. The last day is always the
scripted demo day (ROUTINE below: a long quiet afternoon and a fall at
19:30). Every earlier day is a different, made-up routine built from the
same habits, so some days have a nap long enough to raise the quiet alert,
a few have a real fall, and many are calm. The same dates always get the
same days, so re-running gives the same history. Add --end 2026-12-07 to
end on another date.

Live mode keeps adding to the log until you press Ctrl+C. Refresh the
dashboard to see new events.

Run train_esp32.py (and train.py) first.
"""

import argparse
import time
from datetime import date, datetime, timedelta

import joblib
import numpy as np

from activity_log import DB_PATH, connect, log_event, log_events, set_source
from train_esp32 import MODEL_PATH, extract_esp32_features, load_all

# A daily routine as (time, kind, true label). kind is "act" (activity),
# "fall" (Fall / Nonfall) or "room" (Empty / Person). The afternoon nap
# (13:10 to 16:20, only "Resting") triggers the inactivity alert.
ROUTINE = [
    ("06:30", "room", "Person"),
    ("07:05", "act", "Stand"), ("07:07", "act", "Walk"), ("07:30", "act", "Bend down"),
    ("07:32", "act", "Walk"), ("07:50", "act", "Sit down"), ("08:20", "act", "Stand"),
    ("08:22", "act", "Walk"), ("09:00", "act", "Jog"), ("09:30", "act", "Walk"),
    ("09:40", "room", "Empty"), ("10:10", "room", "Empty"),  # out for a walk
    ("10:40", "act", "Walk"), ("10:42", "act", "Sit down"), ("11:15", "act", "Bend down"),
    ("11:17", "act", "Walk"), ("11:45", "fall", "Nonfall"), ("12:00", "act", "Sit down"),
    ("12:40", "act", "Stand"), ("12:42", "act", "Walk"), ("13:10", "act", "Sit down"),
    ("13:40", "room", "Person"), ("14:30", "room", "Person"), ("15:30", "room", "Person"),
    ("16:20", "act", "Stand"), ("16:22", "act", "Walk"), ("17:00", "act", "Bend down"),
    ("17:02", "act", "Walk"), ("18:00", "act", "Sit down"), ("18:45", "act", "Stand"),
    ("18:47", "act", "Walk"), ("19:10", "fall", "Nonfall"), ("19:30", "fall", "Fall"),
    ("19:40", "act", "Stand"), ("19:42", "act", "Walk"), ("20:00", "act", "Sit down"),
    ("21:30", "act", "Stand"), ("21:32", "act", "Walk"), ("21:50", "act", "Sit down"),
    ("23:00", "room", "Person"),
]


# Movements for the made-up days, with how often each one is picked
MOVES = ["Walk", "Sit down", "Stand", "Bend down", "Jog"]
MOVE_ODDS = [0.4, 0.2, 0.2, 0.15, 0.05]


def varied_routine(rng, day):
    """A made-up day with the same habits as ROUTINE, as (HH:MM, kind, true label).

    Wake-up, outings, naps and bedtime move around from day to day. Gaps
    between movements stay under 2 hours, except for a long nap on some
    afternoons, which is meant to raise the quiet alert. Most days have no
    fall. Some have a "Nonfall" fall-task clip (the fall model sometimes
    mistakes these for falls), and a few have a real fall.
    """
    steps = []

    def add(minute, kind, label):
        steps.append((int(minute), kind, label))

    def move_until(t, end, gap=(10, 45)):
        while t < end:
            add(t, "act", rng.choice(MOVES, p=MOVE_ODDS))
            t += int(rng.integers(*gap))
        return t

    weekend = day.weekday() >= 5
    wake = int(rng.integers(6 * 60 + 15, 7 * 60 + 45)) + (int(rng.integers(20, 60)) if weekend else 0)
    add(wake - int(rng.integers(20, 50)), "room", "Person")  # still in bed
    add(wake, "act", "Stand")
    add(wake + 2, "act", "Walk")
    t = move_until(wake + 15, 9 * 60 + int(rng.integers(0, 60)))

    if rng.random() < 0.5:  # out of the house for a while (under 2 h)
        out = t + int(rng.integers(5, 20))
        length = int(rng.integers(40, 90))
        add(out, "room", "Empty")
        if length > 60:
            add(out + length // 2, "room", "Empty")
        t = out + length
        add(t, "act", "Walk")
    t = move_until(t + 10, 12 * 60 + int(rng.integers(-20, 20)))

    add(t, "act", "Sit down")  # lunch
    t += int(rng.integers(30, 55))
    add(t, "act", "Stand")
    add(t + 2, "act", "Walk")
    t += 2

    nap = rng.random()
    if nap < 0.75:  # long nap (quiet alert) or short nap
        length = int(rng.integers(130, 210)) if nap < 0.3 else int(rng.integers(40, 100))
        start = t + int(rng.integers(10, 40))
        add(start, "act", "Sit down")
        for k in range(start + 30, start + length - 10, 50):
            add(k, "room", "Person")
        t = start + length
        add(t, "act", "Stand")
        add(t + 2, "act", "Walk")
    t = move_until(t + 10, 21 * 60 + int(rng.integers(0, 60)), gap=(15, 50))
    add(t, "act", "Sit down")  # evening, then bed
    add(t + int(rng.integers(40, 80)), "room", "Person")

    moves = [m for m, kind, _ in steps if kind == "act" and wake + 30 < m < 21 * 60]
    for _ in range(rng.choice([0, 1, 2], p=[0.75, 0.22, 0.03])):
        add(rng.choice(moves) + 1, "fall", "Nonfall")
    if rng.random() < 0.05:  # a real fall, then getting back up
        f = rng.choice(moves) + 1
        add(f, "fall", "Fall")
        add(f + int(rng.integers(3, 12)), "act", "Stand")
        add(f + int(rng.integers(13, 16)), "act", "Walk")

    steps = sorted({m: (m, k, lab) for m, k, lab in steps if 0 <= m < 24 * 60}.values())
    return [(f"{m // 60:02d}:{m % 60:02d}", k, lab) for m, k, lab in steps]


class Source:
    """One model plus the held-out clips it replays.

    With binary=(class, yes, no) only one class matters: the step is logged
    as `yes` when the model's top class is `class`, else as `no`, with the
    model's probability of that answer.
    """

    def __init__(self, bundle, clips, labels, features, log_names, binary=None):
        self.bundle, self.clips, self.labels = bundle, clips, np.asarray(labels)
        self.features, self.log_names, self.binary = features, log_names, binary

    def run(self, rng, true_label):
        """Pick a clip with this true label; return (logged name, confidence)."""
        clip = self.clips[rng.choice(np.flatnonzero(self.labels == true_label))]
        probs = self.bundle["model"].predict_proba(self.features(clip))[0]
        names = [self.bundle["class_names"][c] for c in self.bundle["model"].classes_]
        best = probs.argmax()
        if self.binary:
            target, yes, no = self.binary
            p = float(probs[names.index(target)])
            return (yes, p) if names[best] == target else (no, 1 - p)
        return self.log_names.get(names[best], names[best]), float(probs[best])


# EHUNAM class -> true label of a fall step or a room step (others are not used)
EHUNAM_FALL = {"Fall": "Fall", "Walk": "Nonfall", "Stand": "Nonfall", "Sit": "Nonfall",
               "Sit-stand": "Nonfall", "Jump": "Nonfall"}
EHUNAM_ROOM = {"Empty": "Empty", "Sit": "Person"}


def load_sources():
    # joblib uses pickle: only load models you trained yourself
    bundle = joblib.load(MODEL_PATH)
    X, meta = load_all()
    subj, act = meta[:, 1], meta[:, 2]
    keep = np.isin(act, list(bundle["class_map"])) & ~np.isin(subj, bundle["train_subjects"])
    sources = {"act": Source(bundle, X[keep], [bundle["class_map"][a] for a in act[keep]],
                             extract_esp32_features, {})}
    try:
        sources.update(load_ehunam())
    except (OSError, ImportError, ValueError, KeyError) as e:
        print(f"No EHUNAM model or data ({e}); replaying activities only.\n")
    return sources


def load_ehunam():
    """Fall and room sources from the EHUNAM test people (never trained on)."""
    import train as eh
    from predict import MODEL_PATH as EHUNAM_MODEL
    bundle = joblib.load(EHUNAM_MODEL)
    X, y = eh.load_split("test")
    names = np.array(eh.CLASS_NAMES)[y]
    return {
        "fall": Source(bundle, X, [EHUNAM_FALL.get(n, "") for n in names],
                       eh.extract_features, {}, binary=("Fall", "Fall", "Movement")),
        "room": Source(bundle, X, [EHUNAM_ROOM.get(n, "") for n in names],
                       eh.extract_features, {}, binary=("Empty", "Empty room", "Resting")),
    }


def source_text(sources):
    parts = ["activities from the MMU ESP32 dataset"]
    if "fall" in sources:
        parts.append("falls and empty room from the EHUNAM dataset (Raspberry Pi 4, not ESP32)")
    return ("Replayed CSI: real recordings of people the models never trained on, "
            f"run through the models now ({'; '.join(parts)}). Not live.")


def step(sources, rng, kind, true_label):
    """Run one routine step. Returns (logged name, confidence, correct) or None."""
    if kind not in sources:
        return None
    name, conf = sources[kind].run(rng, true_label)
    expected = {"Nonfall": "Movement", "Empty": "Empty room", "Person": "Resting"}
    return name, conf, name == expected.get(true_label, true_label)


def show(clock, name, conf, ok, true_label):
    print(f"{clock}  {name:<10} {conf:.0%}" + ("" if ok else f"   (true: {true_label})"),
          flush=True)


def replay_days(sources, end, n_days, seed):
    """Fill n_days ending on `end`: made-up days, then the scripted demo day."""
    if DB_PATH.exists():
        DB_PATH.unlink()  # start from an empty log
    conn = connect()
    set_source(conn, source_text(sources))
    total = correct = 0
    for i in range(n_days):
        day = end - timedelta(days=n_days - 1 - i)
        demo = day == end
        # The demo day uses the same random choices as before, so it doesn't
        # change; every other date gets its own seed and its own routine.
        rng = np.random.default_rng(seed if demo else [seed, day.toordinal()])
        routine = ROUTINE if demo else varied_routine(rng, day)
        midnight = datetime.combine(day, datetime.min.time())
        rows, ok_day, notes = [], 0, []
        for clock, kind, true_label in routine:
            result = step(sources, rng, kind, true_label)
            if result is None:
                continue
            name, conf, ok = result
            h, m = map(int, clock.split(":"))
            rows.append((midnight + timedelta(hours=h, minutes=m), name, conf))
            ok_day += ok
            if n_days == 1:
                show(clock, name, conf, ok, true_label)
            if name == "Fall":
                notes.append(f"fall flagged {clock} ({conf:.0%}{'' if true_label == 'Fall' else ', not a real fall'})")
        log_events(conn, rows)
        total, correct = total + len(rows), correct + ok_day
        if n_days > 1:
            label = "demo day" if demo else f"{day:%a}"
            print(f"{day}  {label:<8} {len(rows):>2} events, {ok_day:>2} correct"
                  + (f"   {'; '.join(notes)}" if notes else ""), flush=True)
    conn.close()
    print(f"\nLogged {total} events over {n_days} day{'s' * (n_days != 1)} to {DB_PATH} "
          f"({correct}/{total} predicted correctly)")


def replay_live(sources, rng, every):
    conn = connect()
    set_source(conn, source_text(sources))
    print(f"Replaying one clip every {every:g} s into {DB_PATH}. Ctrl+C to stop.")
    steps = [(k, t) for _, k, t in ROUTINE if k in sources]
    i = correct = 0
    try:
        while True:
            kind, true_label = steps[i % len(steps)]
            name, conf, ok = step(sources, rng, kind, true_label)
            now = datetime.now()
            log_event(conn, now, name, conf)
            i, correct = i + 1, correct + ok
            show(f"{now:%H:%M:%S}", name, conf, ok, true_label)
            time.sleep(every)
    except KeyboardInterrupt:
        print(f"\nStopped. {correct}/{i} predicted correctly.")
    finally:
        conn.close()


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--days", type=int, help="fill this many days, ending today (or --end)")
    p.add_argument("--day", action="store_true", help="fill only today (same as --days 1)")
    p.add_argument("--end", type=date.fromisoformat, default=date.today(),
                   help="last day to fill, as YYYY-MM-DD (default: today)")
    p.add_argument("--every", type=float, default=10, help="seconds between clips (live)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    sources = load_sources()
    rng = np.random.default_rng(args.seed)
    n_days = 1 if args.day else args.days
    if n_days:
        replay_days(sources, args.end, n_days, args.seed)
    else:
        replay_live(sources, rng, args.every)


if __name__ == "__main__":
    main()
