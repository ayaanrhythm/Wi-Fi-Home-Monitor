"""Home page: the day at a glance."""

from datetime import datetime
from html import escape

import streamlit as st

import charts
import ui
from ai_cards import summary_card
from day_data import ICONS, alert_list, data_note, moving, sensor_label
from hero_room import hero_room
from ui import icon

d = st.session_state["_d"]
day, day_events, gaps, falls = d.day, d.day_events, d.gaps, d.falls
day_start, day_end, fall_conf, color = d.day_start, d.day_end, d.fall_conf, d.color
alerts = alert_list(falls, gaps)
n_alerts = len(alerts)
moves = moving(day_events)
longest = max(gaps, key=lambda g: g[1] - g[0], default=None)


def recent_table():
    head = ('<tr><th>Activity</th><th>Status</th><th>Time</th><th>Confidence</th></tr>')
    body = []
    for _, ev in day_events.iloc[::-1].head(8).iterrows():
        act = ev["activity"]
        if act == "Fall":
            state = ("var(--red)", "Possible fall") if ev["confidence"] >= fall_conf \
                else ("var(--orange)", "Worth a look")
        elif act in ("Empty room", "Resting"):
            state = ("var(--muted)", "Still")
        else:
            state = ("var(--green)", "Normal")
        tint = charts.ACTIVITY_COLORS.get(act, charts.GRAY)
        body.append(
            f'<tr><td><div class="act" style="--c:{tint}"><div class="ico">'
            f'{icon(ICONS.get(act, "sensors"))}</div><div><b>{escape(act)}</b>'
            f'<small>WiFi sensing</small></div></div></td>'
            f'<td><span class="state" style="color:{state[0]}"><span class="dot"></span>'
            f'<span style="color:var(--text)">{state[1]}</span></span></td>'
            f'<td class="num">{ev["time"]:%H:%M}</td>'
            f'<td><div class="bar"><span><i style="width:{ev["confidence"]:.0%}"></i></span>'
            f'<em class="num">{ev["confidence"]:.0%}</em></div></td></tr>')
    st.html(f'<table class="tbl"><thead>{head}</thead><tbody>{"".join(body)}</tbody></table>')


hero_room(d, household=st.session_state.get("household", ""))

main, side = st.columns([2.25, 1], gap="medium")

with main:
    with st.container(key="card-recent"):
        left, right = st.columns([3, 1], vertical_alignment="top")
        with left:
            ui.card_head("Recent activity", tag=f"{len(day_events)} logged",
                         sub="The latest detections, newest first")
        with right, st.container(key="link-log"):
            st.page_link("app_pages/activity.py", label="Full log", icon=":material/arrow_outward:")
        if day_events.empty:
            st.caption("Nothing was recorded on this day.")
        else:
            recent_table()

    with st.container(key="card-timeline", height="stretch"):
        ui.card_head("Timeline", sub="Every detection across the day, 00:00 to 24:00")
        st.altair_chart(charts.timeline(day_events, gaps, falls, day_start, day_end, height=None),
                        height="stretch",
                        alt="When activity was detected during the day, "
                            "with quiet periods and possible falls marked")
        ui.legend([("var(--orange)", "Quiet period"), ("var(--red)", "Possible fall"),
                   ("rgba(140,138,134,0.35)", "Night, not checked")])

with side:
    # Status: is everything OK, and has someone checked?
    status_icon = {"green": "verified_user", "orange": "notifications_active",
                   "red": "emergency", "violet": "cloud_off"}[color]
    tone = {"violet": "gray"}.get(color, color)
    with st.container(key=f"card-status-{color}"):
        title, note = {"green": ("Home is safe", "No alerts on this day"),
                       "violet": ("No data", "Nothing to check on this day")}.get(
            color, ("Needs a check-in", f"{n_alerts} alert{'s' * (n_alerts != 1)} on this day"))
        st.html(f'<div class="status"><div class="ico {tone}">{icon(status_icon)}</div>'
                f'<div><div class="t">{title}</div><div class="d">{note}</div></div></div>')
        if n_alerts:
            # Tied to the alerts themselves, so a new alert needs a new check
            check_key = (day, tuple(a[0] for a in alerts))
            checked = st.session_state.setdefault("checked", {})
            if check_key in checked:
                st.html(f'<div class="honest" style="color:var(--green);font-size:.88rem">'
                        f'{icon("task_alt")} Checked in at {checked[check_key]:%H:%M}</div>')
            elif st.button("I've checked in", icon=":material/task_alt:", type="primary",
                           width="stretch", help="Remembered until this tab is reloaded"):
                checked[check_key] = datetime.now()
                st.rerun()
            st.page_link("app_pages/alerts.py", label="See all alerts",
                         icon=":material/arrow_forward:")

    # Active hours: waking hours in which someone actually moved
    with st.container(key="card-gauge"):
        ui.card_head("Active hours", sub="Waking hours with movement")
        span_end = min(day_end, datetime.now().hour + 1) if d.is_today else day_end
        waking = max(span_end - day_start, 1)
        hrs = moves["time"].dt.hour
        active = int(hrs[(hrs >= day_start) & (hrs < span_end)].nunique())
        frac = active / waking
        mood = "Active day" if frac >= 0.75 else "Quieter day" if frac >= 0.4 else "Very quiet"
        with st.container(horizontal_alignment="center"):
            st.altair_chart(charts.ring_gauge(frac, f"{active}/{waking}", mood),
                            width="content", alt=f"{active} of {waking} waking hours had movement")
        ui.rows([("wb_sunny", "accent", "Waking hours", f"{day_start:02d}:00 – {day_end:02d}:00"),
                 ("hourglass_empty", "orange" if gaps else "green", "Quiet time",
                  charts.duration(*longest) if longest else "None")])

    with st.container(key="card-alerts"):
        ui.card_head("Alerts", meta=f"{n_alerts} on this day")
        ui.alerts(alerts)

    summary_card(d)

    with st.container(key="card-detections", height="stretch"):
        ui.card_head("Detections", sub="Per hour")
        prev = d.prev_count
        if prev:
            diff = len(day_events) - prev
            note = f"{'+' if diff >= 0 else '−'}{abs(diff)} vs the day before"
        else:
            note = "No earlier day to compare"
        st.html(f'<div class="stat"><b>{len(day_events)}</b><span>{note}</span></div>')
        if not day_events.empty:
            st.altair_chart(charts.hourly_area(day_events), alt="Detections per hour")

col_glance, col_mix, col_rules = st.columns(3, gap="medium")

with col_glance, st.container(key="card-glance", height="stretch"):
    ui.card_head("Day at a glance", sub="From the activity log")
    if day_events.empty:
        st.caption("Nothing was recorded on this day.")
    else:
        low = int((day_events["confidence"] < 0.5).sum())
        first = f"{moves['time'].min():%H:%M}" if not moves.empty else "None"
        ui.rows([
            ("wb_twilight", "accent", "First movement", first),
            ("hourglass_empty", "accent", "Longest quiet",
             charts.duration(*longest) if longest else "None"),
            ("percent", "accent", "Average confidence", f"{day_events['confidence'].mean():.0%}"),
            ("help", "accent", "Under 50% sure", f"{low} of {len(day_events)}"),
        ])

with col_mix, st.container(key="card-mix", height="stretch"):
    ui.card_head("Activity mix", sub="Share of detections")
    if day_events.empty:
        st.caption("Nothing was recorded on this day.")
    else:
        st.altair_chart(charts.activity_mix(day_events), alt="Share of each activity")

with col_rules, st.container(key="card-monitoring", height="stretch"):
    ui.card_head("Monitoring", sub="Alert rules in use")
    ui.rows([
        ("personal_injury", "green", "Fall check", f"from {fall_conf:.0%}"),
        ("hourglass_empty", "green", "Quiet check", f"after {d.hours:g} h"),
        ("wb_sunny", "green", "Waking hours", f"{day_start:02d}–{day_end:02d}"),
        ("router", "accent", "Sensor", sensor_label()),
    ])

st.html(f'<p class="fine">{escape(data_note())}</p>')
