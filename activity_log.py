"""SQLite activity log and rule-based alerts.

Every prediction is stored as one row: (time, activity, confidence).
Alerts are plain rules over those rows, kept separate from the ML model
and from any future LLM, so they are easy to test and always behave the same.
"""

import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

DB_PATH = Path(__file__).parent / "data" / "activity_log.db"

# Logged states that are not movement: they don't end an inactivity gap
NO_MOVEMENT = {"Empty room", "Resting"}


def connect(db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS events (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               time TEXT NOT NULL,          -- ISO 8601, local time
               activity TEXT NOT NULL,
               confidence REAL NOT NULL
           )"""
    )
    # One row per setting, e.g. key 'source' = where the events came from
    conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
    return conn


def set_source(conn, text):
    """Record where the logged events come from (shown on the dashboard)."""
    conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('source', ?)", (text,))
    conn.commit()


def get_source(db_path=DB_PATH):
    """Return the source text saved with set_source, or None."""
    if not Path(db_path).exists():
        return None
    with sqlite3.connect(db_path) as conn:
        try:
            row = conn.execute("SELECT value FROM meta WHERE key = 'source'").fetchone()
        except sqlite3.OperationalError:  # log made before the meta table existed
            return None
    return row[0] if row else None


def log_events(conn, rows):
    """Log (time, activity, confidence) rows, with one commit."""
    conn.executemany(
        "INSERT INTO events (time, activity, confidence) VALUES (?, ?, ?)",
        [(t.isoformat(timespec="seconds"), a, float(c)) for t, a, c in rows],
    )
    conn.commit()


def day_range(db_path=DB_PATH):
    """(first day, last day) in the log as dates, or None if nothing is logged."""
    if not Path(db_path).exists():
        return None
    with sqlite3.connect(db_path) as conn:
        try:
            first, last = conn.execute("SELECT MIN(time), MAX(time) FROM events").fetchone()
        except sqlite3.OperationalError:  # no events table yet
            return None
    if first is None:
        return None
    return datetime.fromisoformat(first).date(), datetime.fromisoformat(last).date()


def log_version(db_path=DB_PATH):
    """(row count, last id): changes whenever the log gains or loses events."""
    if not Path(db_path).exists():
        return None
    with sqlite3.connect(db_path) as conn:
        try:
            return conn.execute("SELECT COUNT(*), MAX(id) FROM events").fetchone()
        except sqlite3.OperationalError:
            return None


def load_events(db_path=DB_PATH):
    """Return all events as a DataFrame sorted by time (empty if no DB yet)."""
    if not Path(db_path).exists():
        return pd.DataFrame(columns=["time", "activity", "confidence"])
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query(
            "SELECT time, activity, confidence FROM events ORDER BY time", conn
        )
    df["time"] = pd.to_datetime(df["time"])
    return df


def find_inactivity(events, hours=2.0, day_start=7, day_end=22, now=None):
    """Find gaps of at least `hours` with no detected activity during waking hours.

    Gaps are measured between consecutive events, from day_start to the first
    event, and from the last event to day_end (or to `now` if the day is still
    going). Days up to today are checked, so if data stops arriving that also
    shows up as a gap. Night hours (outside day_start..day_end) are ignored on
    purpose, since no activity while asleep is normal. "Empty room" and
    "Resting" events are not movement, so they don't end a gap.
    Returns a list of (start, end) datetimes.
    """
    events = events[~events["activity"].isin(NO_MOVEMENT)]
    if events.empty:
        return []
    now = now or datetime.now()
    limit = timedelta(hours=hours)
    times = sorted(t.to_pydatetime() for t in events["time"])
    gaps = []
    # Walk every calendar day from the first event to today, so a day with
    # no events at all still shows up as one long gap instead of being skipped.
    day = times[0].date()
    while day <= max(times[-1].date(), now.date()):
        midnight = datetime.combine(day, datetime.min.time())
        start = midnight + timedelta(hours=day_start)
        end = midnight + timedelta(hours=day_end)
        if now < start:
            break  # today's waking hours haven't started yet
        inside = [t for t in times if start <= t <= end]
        stop = max(min(end, now), inside[-1] if inside else start)
        points = [start] + inside + [stop]
        for a, b in zip(points, points[1:]):
            if b - a >= limit:
                gaps.append((a, b))
        day += timedelta(days=1)
    return gaps


def duration(a, b):
    """'45 min', '2 h' or '2 h 10 min' between two datetimes."""
    hours, mins = divmod(round((b - a).total_seconds() / 60), 60)
    if hours and mins:
        return f"{hours} h {mins} min"
    return f"{hours} h" if hours else f"{mins} min"


def find_falls(events, min_confidence=0.5):
    """Return every Fall event with a `confident` flag.

    Low-confidence falls are kept (not dropped) so the dashboard can still
    show them as a softer notice instead of silently hiding them.
    """
    falls = events[events["activity"] == "Fall"].copy()
    falls["confident"] = falls["confidence"] >= min_confidence
    return falls
