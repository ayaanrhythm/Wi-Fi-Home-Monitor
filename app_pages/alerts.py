"""Alerts page: every alert in the log, newest day first."""

import streamlit as st

import ui
from day_data import alert_list

d = st.session_state["_d"]
alerts = alert_list(d.all_falls, d.all_gaps)

ui.page_head("History", "Alerts",
             f"{len(alerts)} alert{'s' * (len(alerts) != 1)} across every day in the log, "
             "newest first. The rules can be changed in Settings.")

if not alerts:
    with st.container(key="card-alerts-none"):
        ui.alerts([], empty="No alerts anywhere in the log.")
for day in sorted({a[0].date() for a in alerts}, reverse=True):
    todays = [a for a in alerts if a[0].date() == day]
    with st.container(key=f"card-alerts-{day}"):
        ui.card_head(f"{day:%A} {day.day} {day:%B}", meta=f"{len(todays)} alert{'s' * (len(todays) != 1)}")
        ui.alerts(todays)
