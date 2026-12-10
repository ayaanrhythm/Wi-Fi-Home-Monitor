"""La Casa: camera-free home monitor (caregiver dashboard).

Reads predictions from the SQLite activity log (data/activity_log.db).
The AI summary and the assistant use agent.py (Google Gemini, key in .env).
Fill the log with replayed days first:
    .\\.venv\\Scripts\\python.exe replay_esp32.py --days 60
Then run:
    .\\.venv\\Scripts\\python.exe -m streamlit run app.py
"""

from datetime import date

import streamlit as st

import styles
from activity_log import day_range, log_version
from ai_cards import floating_chat
from day_data import init_settings, load_day, sensor_label
from ui import icon

st.set_page_config(page_title="La Casa", page_icon=":material/home:", layout="wide")
init_settings()
st.session_state["log_version"] = log_version()  # what this run of the page shows


@st.fragment(run_every="5s")
def follow_log():
    """Rerun the whole page when the replay adds events, so it stays in step with the log."""
    if log_version() != st.session_state["log_version"]:
        st.rerun(scope="app")


PAGES = [
    st.Page("app_pages/dashboard.py", title="Home", icon=":material/home:", default=True),
    st.Page("app_pages/activity.py", title="Activity", icon=":material/timeline:"),
    st.Page("app_pages/alerts.py", title="Alerts", icon=":material/notifications:"),
    st.Page("app_pages/assistant.py", title="Assistant", icon=":material/forum:"),
    st.Page("app_pages/models.py", title="Models", icon=":material/model_training:"),
    st.Page("app_pages/settings.py", title="Settings", icon=":material/tune:"),
]
page = st.navigation(PAGES, position="hidden")

with st.sidebar:
    st.html(styles.LOGO)
    with st.container(key="nav", gap="xsmall"):
        for i, p in enumerate(PAGES):
            # the current page gets its own key so the CSS can highlight it
            with st.container(key="navcur" if p.title == page.title else f"navitem-{i}"):
                st.page_link(p, width="stretch")
    st.html('<div class="side-label">Viewing</div>')
    # The calendar only offers days in the log. It opens on today, or on the
    # last logged day if the log stops before today.
    first, last = day_range() or (None, None)
    shown = st.session_state.get("day")
    if shown and (not last or not first <= shown <= last  # a day from an older log
                  or shown == st.session_state.get("log_last") != last):  # the log reached a new day
        del st.session_state["day"]
    st.session_state["log_last"] = last
    opening = min(max(date.today(), first), last) if last else date.today()
    day = st.date_input("Day", value=opening, min_value=first, max_value=last, key="day",
                        persist_state="session", label_visibility="collapsed")
    st.html(f"""
<div class="side-foot">
  <div>{icon("person")} Caregiver view</div>
  <div>{icon("history")} {sensor_label()} data, not live</div>
  <div>{icon("lock")} Data stays on this computer</div>
</div>""")
    follow_log()  # before load_day, which stops the page while the log is empty

d = load_day(day)
styles.inject()
st.session_state["_d"] = d  # the pages read the chosen day from here
page.run()

floating_chat(d)
