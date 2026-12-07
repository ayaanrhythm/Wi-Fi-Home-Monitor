"""Activity page: the day's timeline and every detection."""

import pandas as pd
import streamlit as st

import charts
import ui


def to_csv(events):
    table = events[["time", "activity", "confidence"]].round({"confidence": 3})
    return table.to_csv(index=False).encode("utf-8")


d = st.session_state["_d"]
day = d.day
day_events = d.day_events
gaps = d.gaps
falls = d.falls
day_start = d.day_start
day_end = d.day_end

ui.page_head(f"{day:%A} {day.day} {day:%B %Y}", "Activity",
             f"{len(day_events)} detections on this day, from the WiFi sensing log.")

# Timeline
with st.container(key="card-timeline"):
    ui.card_head("Timeline", sub="Every detection across the day, 00:00 to 24:00")
    st.altair_chart(charts.timeline(day_events, gaps, falls, day_start, day_end),
                    alt="When activity was detected during the day, "
                        "with quiet periods and possible falls marked")
    ui.legend([("var(--orange)", "Quiet period"), ("var(--red)", "Possible fall"),
               ("rgba(140,138,134,0.35)", "Night, not checked")])

# Every detection
with st.container(key="card-details"):
    ui.card_head("All detections", sub="Download the day or the whole log as CSV")
    with st.container(horizontal=True):
        st.download_button("Download this day (CSV)", to_csv(day_events),
                           f"la_casa_{day}.csv", "text/csv", icon=":material/download:",
                           on_click="ignore", disabled=day_events.empty)
        st.download_button("Download full log (CSV)", to_csv(d.events), "la_casa_log.csv",
                           "text/csv", icon=":material/download:", on_click="ignore")
    if day_events.empty:
        st.caption("Nothing was recorded on this day.")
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
