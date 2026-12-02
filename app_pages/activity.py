"""Activity page: the day's timeline and every detection."""

import pandas as pd
import streamlit as st

import charts


def to_csv(events):
    return events[["time", "activity", "confidence"]].to_csv(index=False).encode("utf-8")


d = st.session_state["_d"]
day = d.day
day_events = d.day_events
gaps = d.gaps
falls = d.falls
day_start = d.day_start
day_end = d.day_end

st.title("Activity")
st.caption(f"{day:%A %d %B %Y}")

# Timeline
with st.container(key="card-timeline"):
    st.subheader("Timeline")
    st.altair_chart(charts.timeline(day_events, gaps, falls, day_start, day_end),
                    alt="When activity was detected during the day, "
                        "with quiet periods and possible falls marked")
    st.caption("One color per activity   :orange[■] Quiet period   "
               ":red[●] Possible fall   :gray[■] Night (not checked)")

# Every detection
with st.container(key="card-details"):
    st.subheader("All detections")
    with st.container(horizontal=True):
        st.download_button("Download this day (CSV)", to_csv(day_events),
                           f"ripple_{day}.csv", "text/csv", icon=":material/download:",
                           on_click="ignore", disabled=day_events.empty)
        st.download_button("Download full log (CSV)", to_csv(d.events), "ripple_log.csv",
                           "text/csv", icon=":material/download:", on_click="ignore")
    if day_events.empty:
        st.write("No events on this day.")
    else:
        table_col, chart_col = st.columns([3, 2], gap="medium")
        with table_col:
            table = pd.DataFrame({
                "Time": day_events["time"].dt.strftime("%H:%M"),
                "Activity": day_events["activity"],
                "Confidence": (day_events["confidence"] * 100).round(),
            })
            st.dataframe(table, hide_index=True,
                         column_config={"Confidence": st.column_config.ProgressColumn(
                             format="%d%%", min_value=0, max_value=100)},
                         alt="All detected events for the day")
        with chart_col:
            st.altair_chart(charts.activity_counts(day_events),
                            alt="How often each activity was detected")
