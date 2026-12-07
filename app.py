"""Ripple: camera-free home monitor (caregiver dashboard).

Reads predictions from the SQLite activity log (data/activity_log.db).
The AI summary and "Ask about the log" use agent.py (Google Gemini, key in .env).
Fill it with a simulated day first:
    .\\.venv\\Scripts\\python.exe simulate_day.py
Then run:
    .\\.venv\\Scripts\\python.exe -m streamlit run app.py
"""

from datetime import date

import streamlit as st

import styles
from ai_cards import floating_chat
from day_data import init_settings, load_day, sensor_label

st.set_page_config(page_title="Ripple", page_icon=":material/wifi_tethering:",
                   layout="wide")
init_settings()

PAGES = [
    st.Page("app_pages/dashboard.py", title="Dashboard", icon=":material/home:", default=True),
    st.Page("app_pages/activity.py", title="Activity", icon=":material/timeline:"),
    st.Page("app_pages/alerts.py", title="Alerts", icon=":material/notifications:"),
    st.Page("app_pages/assistant.py", title="Assistant", icon=":material/forum:"),
    st.Page("app_pages/models.py", title="Models", icon=":material/model_training:"),
    st.Page("app_pages/settings.py", title="Settings", icon=":material/settings:"),
]
page = st.navigation(PAGES, position="hidden")

with st.sidebar:
    st.html(styles.LOGO)
    with st.container(key="nav", gap="xsmall"):
        for p in PAGES:
            st.page_link(p, width="stretch")
    day = st.date_input("Day", value=date.today(), key="day", persist_state="session")
    with st.container(key="who", gap=None):
        st.markdown(":violet[:material/account_circle:] **Caregiver view**")
        st.caption(f"{sensor_label()} data, not live")

d = load_day(day)
styles.inject(d.color)
st.session_state["_d"] = d  # the pages read the chosen day from here
page.run()

floating_chat(d)
