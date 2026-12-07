"""Dashboard page: the day at a glance."""

from datetime import datetime

import streamlit as st

import charts
from ai_cards import summary_card
from day_data import ICONS, alert_list


def info_row(key, tone, icon, name, value):
    """One row: [icon] Name ........ value"""
    with st.container(key=f"tile-{key}", horizontal=True, wrap=False,
                      vertical_alignment="center", gap="xsmall"):
        with st.container(key=f"tile-icon-{tone}-{key}", width=34, height=34):
            st.markdown(f":{tone}[:material/{icon}:]", text_alignment="center")
        st.markdown(f"**{name}**", width="stretch")
        st.markdown(f":gray[{value}]", width="content")


d = st.session_state["_d"]
day = d.day
day_events = d.day_events
prev_count = d.prev_count
gaps = d.gaps
falls = d.falls
hours = d.hours
day_start = d.day_start
day_end = d.day_end
fall_conf = d.fall_conf
color = d.color
label = d.label
headline = d.headline
sub = d.sub
n_alerts = len(falls) + len(gaps)

main, side = st.columns([2.2, 1], gap="medium")

with main:
    # Hero / status banner
    with st.container(key="hero"):
        top_left, top_right = st.columns([2.4, 1.6])
        with top_left:
            hour = datetime.now().hour
            greeting = ("Good morning" if hour < 12 else
                        "Good afternoon" if hour < 18 else "Good evening")
            st.markdown(f"#### {greeting},")
            st.markdown(f"## {'Today' if d.is_today else f'{day:%A %d %B}'}")
            st.caption("Here's what's happening at home.")
        with top_right, st.container(key="hero-status"):
            st.markdown(f":{color}[**{label}**]  \n:gray[{sub}]", text_alignment="right")

        with st.container(gap="small"):
            st.title(headline)
            with st.container(horizontal=True):
                last = (f"{day_events['time'].max():%H:%M}" if not day_events.empty else "--:--")
                for key, text in {
                    "last": f":material/schedule: Last activity **{last}**",
                    "count": f":material/directions_walk: **{len(day_events)}** detections",
                    "alerts": f":{color if n_alerts else 'green'}[:material/notifications:] "
                              f"**{n_alerts}** alert{'s' * (n_alerts != 1)}",
                }.items():
                    with st.container(key=f"chip-{key}", width="content"):
                        st.markdown(text)

    # Recent activity table (like a devices overview)
    with st.container(key="card-recent"):
        head_l, head_r = st.columns([3, 1], vertical_alignment="center")
        head_l.markdown(f"### Recent activity &nbsp; :violet[{len(day_events)} detections]")
        head_r.markdown(f":gray[:material/calendar_today:] {day:%b %d, %Y}", text_alignment="right")
        widths = [3, 2, 1.2, 1.4]
        with st.container(key="row-head"):
            for col, name in zip(st.columns(widths), ["Activity", "Status", "Time", "Confidence"]):
                col.markdown(name)
        if day_events.empty:
            st.caption("No activity recorded on this day.")
        for i, ev in day_events.iloc[::-1].head(8).iterrows():
            if ev["activity"] == "Fall":
                status = ":red[●] Possible fall" if ev["confidence"] >= fall_conf else ":orange[●] Check"
            else:
                status = ":green[●] Normal"
            with st.container(key=f"row-{i}"):
                c1, c2, c3, c4 = st.columns(widths, vertical_alignment="center")
                tint = charts.ACTIVITY_COLORS.get(ev["activity"], charts.GRAY)
                c1.markdown(f"<span style='color:{tint}'>"
                            f":material/{ICONS.get(ev['activity'], 'sensors')}:</span> "
                            f"**{ev['activity']}**  \n"
                            "<small style='color:#8A8FB3'>WiFi sensor</small>",
                            unsafe_allow_html=True)
                c2.markdown(status)
                c3.markdown(f"{ev['time']:%H:%M}")
                c4.markdown(f"{ev['confidence']:.0%}")

    # Timeline
    with st.container(key="card-timeline", height="stretch"):
        st.subheader("Timeline")
        st.altair_chart(charts.timeline(day_events, gaps, falls, day_start, day_end, height=None),
                        height="stretch",
                        alt="When activity was detected during the day, "
                            "with quiet periods and possible falls marked")
        st.caption("One color per activity   :orange[■] Quiet period   "
                   ":red[●] Possible fall   :gray[■] Night (not checked)")

with side:
    # Status: is everything OK, and has someone checked?
    status_icon = {"green": "verified_user", "orange": "notifications_active",
                   "red": "emergency", "violet": "cloud_off"}[color]
    status_title = "Home is safe" if color == "green" else headline
    with st.container(key=f"card-status-{color}"):
        st.markdown(f"### :{color}[:material/{status_icon}: {status_title}]")
        st.markdown(f":gray[{'No alerts on this day' if color == 'green' else sub}]")
        if n_alerts:
            # Tied to the alerts themselves, so a new alert needs a new check
            check_key = (day, tuple(a[0] for a in alert_list(falls, gaps)))
            checked = st.session_state.setdefault("checked", {})
            if check_key in checked:
                st.markdown(f":green[:material/task_alt:] Checked at **{checked[check_key]:%H:%M}**")
            elif st.button("I've checked in", icon=":material/task_alt:", type="primary",
                           width="stretch", help="Remembered until this tab is reloaded"):
                checked[check_key] = datetime.now()
                st.rerun()
            st.page_link("app_pages/alerts.py", label="View alerts", icon=":material/arrow_forward:")

    # Active hours gauge
    with st.container(key="card-gauge"):
        st.subheader("Active hours")
        st.caption("Waking hours with movement")
        if d.is_today:
            span_end = min(day_end, datetime.now().hour + 1)
        else:
            span_end = day_end
        waking = max(span_end - day_start, 1)
        hrs = day_events["time"].dt.hour
        active = int(hrs[(hrs >= day_start) & (hrs < span_end)].nunique())
        frac = active / waking
        mood = "Active day" if frac >= 0.6 else "Quieter day" if frac >= 0.3 else "Very quiet"
        st.altair_chart(charts.ring_gauge(frac, f"{active}/{waking}", mood),
                        width="content", alt=f"{active} of {waking} waking hours had movement")
        with st.container(horizontal=True, horizontal_alignment="distribute"):
            st.markdown(f":gray[:material/wb_sunny:] {day_start:02d}:00 – {day_end:02d}:00")
            st.markdown(f":gray[:material/percent:] {frac:.0%} active")

    # Alerts card
    with st.container(key="card-alerts"):
        st.subheader("Alerts")
        alerts = alert_list(falls, gaps)
        if not alerts:
            st.markdown(":green[:material/check_circle:] No alerts on this day.")
        for _, icon, title, detail in alerts:
            st.markdown(f"{icon} {title}  \n:gray[{detail}]")

    summary_card(d)

    # Detections
    with st.container(key="card-detections", height="stretch"):
        st.subheader("Detections")
        if prev_count:
            st.metric("Detections today", len(day_events), delta=len(day_events) - prev_count,
                      delta_color="off", delta_description="vs the day before",
                      label_visibility="collapsed")
        else:
            st.metric("Detections today", len(day_events), label_visibility="collapsed")
            st.caption("No data for the day before to compare with.")
        if not day_events.empty:
            st.altair_chart(charts.hourly_area(day_events), alt="Detections per hour")

# Bottom row
col_glance, col_mix, col_rules = st.columns(3, gap="medium")

with col_glance:
    with st.container(key="card-glance", height="stretch"):
        st.subheader("Day at a glance")
        st.caption("From the activity log")
        if day_events.empty:
            st.write("No events on this day.")
        else:
            low = int((day_events["confidence"] < 0.5).sum())
            longest = max(gaps, key=lambda g: g[1] - g[0], default=None)
            for key, icon, name, value in [
                ("first", "wb_twilight", "First activity", f"{day_events['time'].min():%H:%M}"),
                ("quiet", "hourglass_empty", "Longest quiet",
                 charts.duration(*longest) if longest else "None"),
                ("conf", "percent", "Avg. confidence", f"{day_events['confidence'].mean():.0%}"),
                ("low", "help", "Under 50% sure", f"{low} of {len(day_events)}"),
            ]:
                info_row(f"glance-{key}", "violet", icon, name, value)

with col_mix:
    with st.container(key="card-mix", height="stretch"):
        st.subheader("Activity mix")
        st.caption("By number of detections")
        if day_events.empty:
            st.write("No events on this day.")
        else:
            st.altair_chart(charts.activity_mix(day_events), alt="Share of each activity")

with col_rules:
    with st.container(key="card-monitoring", height="stretch"):
        st.subheader("Monitoring")
        st.caption("Alert rules in use")
        checks = [
            ("fall", "green", "personal_injury", "Fall check", f"from {fall_conf:.0%}"),
            ("quiet", "green", "hourglass_empty", "Quiet check", f"after {hours:g} h"),
            ("hours", "green", "wb_sunny", "Waking hours", f"{day_start:02d}–{day_end:02d}"),
            ("sensor", "violet", "wifi", "Sensor", "Simulated"),
        ]
        for key, tone, icon, name, value in checks:
            info_row(key, tone, icon, name, value)

st.caption("Simulated day: real model predictions on EHUNAM windows of people the model "
           "never trained on, replayed on a scripted schedule. Not live CSI.")
