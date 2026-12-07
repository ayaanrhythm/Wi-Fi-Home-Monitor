"""Replay a simulated day of activity into the SQLite log.

Takes a scripted daily routine, picks EHUNAM test data of the matching true
activity for each step (from people the model never trained on), runs the
trained model on it, and logs the *predicted* activity with the scripted
timestamp. Each step uses 5 consecutive windows of one capture (8 s of
signal) and averages them, as a live system watching the room would. So the
log contains real model output (including its mistakes), just on a made-up
schedule.

When the model says "Empty" nothing is logged, since nobody is in the room.
An empty room that the model mistakes for an activity does get logged, like
any other wrong prediction.

The routine includes an afternoon out of the room (no events, so the
inactivity alert fires) and a fall in the evening (the fall alert).

Run (after train.py):
    python simulate_day.py
"""

from datetime import datetime, timedelta

import numpy as np

from activity_log import DB_PATH, connect, log_event
from predict import load_model, predict_recent
from train import EMPTY, load_split

RECENT = 5  # windows averaged per step

# (time of day, true activity) for the simulated day
ROUTINE = [
    ("07:05", "Sit-stand"), ("07:07", "Walk"), ("07:30", "Stand"), ("07:32", "Walk"),
    ("07:50", "Sit"), ("08:20", "Sit-stand"), ("08:22", "Walk"),
    ("09:00", "Jump"), ("09:30", "Walk"), ("09:45", "Sit"),
    ("10:40", "Sit-stand"), ("10:42", "Walk"), ("11:15", "Stand"), ("11:17", "Walk"),
    ("12:00", "Sit"), ("12:40", "Sit-stand"), ("12:42", "Walk"),
    # 12:45 -> 16:20: out of the room, so nothing should be logged
    ("13:10", EMPTY), ("14:00", EMPTY), ("15:00", EMPTY), ("16:00", EMPTY),
    ("16:20", "Walk"), ("16:22", "Stand"), ("17:00", "Walk"),
    ("18:00", "Sit"), ("18:45", "Sit-stand"), ("18:47", "Walk"),
    ("19:30", "Fall"),
    ("19:32", "Sit-stand"), ("19:34", "Walk"), ("20:00", "Sit"),
    ("21:30", "Sit-stand"), ("21:32", "Walk"), ("21:50", EMPTY),
]


def main(day=None, seed=0):
    day = day or datetime.now().date()
    rng = np.random.default_rng(seed)
    model, class_names = load_model()
    X_test, y_test, capture = load_split("test", with_capture=True)
    # windows that start a run of RECENT windows inside one capture
    starts = np.flatnonzero(np.r_[capture[RECENT - 1:] == capture[:len(capture) - RECENT + 1],
                                  np.zeros(RECENT - 1, bool)])

    if DB_PATH.exists():
        DB_PATH.unlink()  # start each replay from an empty log
    conn = connect()

    correct = logged = 0
    for clock, true_activity in ROUTINE:
        idx = rng.choice(starts[y_test[starts] == class_names.index(true_activity)])
        activity, conf = predict_recent(model, class_names, X_test[idx:idx + RECENT])
        correct += activity == true_activity
        flag = "" if activity == true_activity else f"   (true: {true_activity})"
        if activity == EMPTY:
            print(f"{clock}  {activity:<9} {conf:.0%}   not logged{flag}")
            continue
        h, m = map(int, clock.split(":"))
        t = datetime.combine(day, datetime.min.time()) + timedelta(hours=h, minutes=m)
        log_event(conn, t, activity, conf)
        logged += 1
        print(f"{clock}  {activity:<9} {conf:.0%}{flag}")
    conn.close()
    print(f"\nLogged {logged} events to {DB_PATH} "
          f"({correct}/{len(ROUTINE)} steps predicted correctly)")


if __name__ == "__main__":
    main()
