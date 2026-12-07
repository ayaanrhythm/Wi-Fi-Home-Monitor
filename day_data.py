"""Everything the pages need to know about the chosen day.

The alert settings and the day live in session state, so every page sees the
same values. Alert logic itself stays in activity_log.py.
"""

from datetime import date, timedelta
from types import SimpleNamespace

import streamlit as st

import agent
import charts
from activity_log import DB_PATH, find_falls, find_inactivity, get_source, load_events

DEFAULTS = {"hours": 2.0, "waking": (7, 22), "fall_conf": 0.5}

ICONS = {"Walk": "directions_walk", "Run": "directions_run", "Stand up": "accessibility_new",
         "Sit down": "chair", "Pick up": "back_hand", "Lie down": "bed",
         "Fall": "personal_injury", "Jog": "directions_run", "Stand": "man",
         "Bend down": "accessibility", "Empty room": "door_open",
         "Resting": "airline_seat_flat", "Movement": "sensors"}

SIMULATED_NOTE = ("Simulated day: real model predictions on UT-HAR windows, "
                  "replayed on a scripted schedule. Not live CSI.")


def data_note():
    """Where the logged events came from, as saved by the replay script."""
    return get_source() or SIMULATED_NOTE


def sensor_label():
    """Short name of the data source for the Sensor tiles."""
    return "Replayed CSI" if (get_source() or "").startswith("Replayed") else "Simulated"


def init_settings():
    for key, value in DEFAULTS.items():
        st.session_state.setdefault(key, value)


def load_day(day):
    """Load the log, apply the alert rules, and work out the day's status."""
    events = load_events()
    if events.empty:
        st.title("Ripple")
        st.warning(f"No activity logged yet in {DB_PATH.name}. "
                   "Run `simulate_day.py` to replay a simulated day.")
        st.stop()

    hours, fall_conf = st.session_state.hours, st.session_state.fall_conf
    day_start, day_end = st.session_state.waking

    # Alert rules run on the whole log, then we keep the chosen day. That way a
    # day with no events at all still shows up as one long quiet period.
    all_gaps = find_inactivity(events, hours=hours, day_start=day_start, day_end=day_end)
    all_falls = find_falls(events, min_confidence=fall_conf)
    day_events = events[events["time"].dt.date == day].reset_index(drop=True)
    gaps = [(a, b) for a, b in all_gaps if a.date() == day]
    falls = find_falls(day_events, min_confidence=fall_conf)
    confident = falls[falls["confident"]]

    if not confident.empty:
        status = ("red", "Possible fall",
                  f"Possible fall at {confident['time'].iloc[-1]:%H:%M}", "Please check in")
    elif gaps or not falls.empty:
        status = ("orange", "Check in", "Worth a check-in", "Something looked unusual")
    elif day_events.empty:
        status = ("violet", "No data", "No data for this day", "Nothing was recorded")
    else:
        status = ("green", "All clear", "Everything looks normal", "No alerts")
    color, label, headline, sub = status

    return SimpleNamespace(
        day=day, is_today=day == date.today(), events=events, day_events=day_events,
        prev_count=int((events["time"].dt.date == day - timedelta(days=1)).sum()),
        gaps=gaps, falls=falls, all_gaps=all_gaps, all_falls=all_falls,
        hours=hours, day_start=day_start, day_end=day_end, fall_conf=fall_conf,
        color=color, label=label, headline=headline, sub=sub,
        settings=agent.Settings(hours, day_start, day_end, fall_conf))


def alert_list(falls, gaps):
    """Alerts in time order as (time, icon, title, detail)."""
    alerts = []
    for _, f in falls.iterrows():
        if f["confident"]:
            alerts.append((f["time"], ":red[:material/emergency:]",
                           f"**Possible fall** at {f['time']:%H:%M}",
                           f"Confidence {f['confidence']:.0%}"))
        else:
            alerts.append((f["time"], ":orange[:material/help:]",
                           f"**Possible fall?** at {f['time']:%H:%M}",
                           f"Low confidence ({f['confidence']:.0%}), worth checking"))
    for a, b in gaps:
        alerts.append((a, ":orange[:material/hourglass_empty:]",
                       f"**No movement** {a:%H:%M}–{b:%H:%M}", f"For {charts.duration(a, b)}"))
    return sorted(alerts, key=lambda x: x[0])
