"""Home page hero: the living-room photo that replays one day of the log.

It runs in its own frame (scripts are needed for the replay), so it gets the
chosen day's events and alert rules as JSON and works the rest out itself.
"""

import json
from datetime import datetime
from pathlib import Path

import streamlit as st

from day_data import sensor_label
from styles import STATUS_HEX

TEMPLATE = (Path(__file__).parent / "templates" / "hero_room.html").read_text(encoding="utf-8")

# Served by Streamlit's static folder (enableStaticServing in config.toml)
PHOTO = dict(src="/app/static/hero_room.jpg", w=2048, h=1365, view=[0, 170, 2048, 1180])

# Lamps, candles and their reflections in the photo: x, y, glow radius (photo pixels)
LAMPS = [[580, 680, 150], [60, 880, 190], [1595, 595, 120], [1830, 760, 130], [850, 482, 85],
         [1275, 482, 85], [1022, 935, 70], [1213, 1050, 45], [1130, 560, 40], [1157, 555, 40],
         [200, 185, 70], [1565, 295, 60], [680, 660, 60], [1395, 625, 55]]

KIND = {"red": "fall", "orange": "quiet", "green": "ok", "violet": "none"}


def _split(headline):
    """'Possible fall at 19:30' -> ('Possible fall', 'at 19:30'), for the accent colour."""
    if " at " in headline:
        head, _, when = headline.rpartition(" at ")
        return head, f"at {when}"
    if headline.startswith("Quiet for "):
        return "Quiet for", headline[len("Quiet for "):]
    return headline, ""


def _minutes(t):
    return t.hour * 60 + t.minute


def hero_room(d, household="", height=620):
    """Draw the hero for the day in `d` (from day_data.load_day)."""
    hour = datetime.now().hour
    greet = "Good morning" if hour < 12 else "Good afternoon" if hour < 18 else "Good evening"
    if household.strip():
        greet = f"{greet}, {household.strip()}"

    ev = d.day_events
    title, em = _split(d.headline)
    config = dict(
        PHOTO, lamps=LAMPS,
        events=[[f"{t:%H:%M}", a, round(float(c), 2)]
                for t, a, c in zip(ev["time"], ev["activity"], ev["confidence"])],
        gaps=[[_minutes(a), _minutes(b)] for a, b in d.gaps],
        fallConf=d.fall_conf, quietH=d.hours, waking=[d.day_start, d.day_end],
        date=f"{d.day:%A} {d.day.day} {d.day:%B}", greet=greet,
        honest=f"{sensor_label()} data, not live",
        idle=dict(k=KIND[d.color], title=title, em=em, sub=d.sub, pill=d.label,
                  dot=STATUS_HEX[d.color]),
    )
    data = json.dumps(config).replace("</", "<\\/")
    st.iframe(TEMPLATE.replace("__CONFIG__", data), height=height)
