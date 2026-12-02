"""Alerts page: every alert in the log, newest day first."""

import streamlit as st

from day_data import alert_list

d = st.session_state["_d"]

st.title("Alerts")
st.caption("All days in the log, newest first. The rules can be changed in Settings.")

alerts = alert_list(d.all_falls, d.all_gaps)
if not alerts:
    st.success("No alerts in the log.", icon=":material/check_circle:")
for day in sorted({a[0].date() for a in alerts}, reverse=True):
    with st.container(key=f"card-alerts-{day}"):
        st.subheader(f"{day:%A %d %B}")
        for when, icon, title, detail in alerts:
            if when.date() == day:
                st.markdown(f"{icon} {title}  \n:gray[{detail}]")
