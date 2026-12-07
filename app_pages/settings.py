"""Settings page: household name and alert rules, used by every page."""

import streamlit as st

import agent
import ui
from day_data import DEFAULTS, sensor_label


def reset():
    st.session_state.update(DEFAULTS)


ui.page_head("Preferences", "Settings",
             "Changes apply to every page until the browser tab is closed or reloaded.")

left, right = st.columns([1.6, 1], gap="medium")

with left:
    with st.container(key="card-rules"):
        ui.card_head("Alert rules", symbol="tune", sub="When La Casa should ask you to check in")
        st.slider("Alert after no movement for (hours)", 0.5, 6.0, step=0.5, key="hours",
                  persist_state="session")
        st.slider("Waking hours", 0, 24, key="waking", persist_state="session",
                  help="Stillness outside these hours is treated as sleep")
        st.slider("Flag a fall from this confidence", 0.0, 1.0, step=0.05, key="fall_conf",
                  persist_state="session")
        st.button("Reset to defaults", icon=":material/restart_alt:", on_click=reset)

with right:
    with st.container(key="card-home"):
        ui.card_head("Home", symbol="home", sub="Used in the greeting on the Home page")
        st.text_input("Household name", key="household", persist_state="session",
                      placeholder="e.g. the Rhythm household", max_chars=40)

    with st.container(key="card-system"):
        ui.card_head("System", symbol="memory")
        ui.rows([
            ("router", "accent", "Sensor", f"{sensor_label()} data"),
            ("auto_awesome", "green" if agent.has_key() else "gray", "Gemini",
             "Key found" if agent.has_key() else "No key in .env"),
            ("lock", "accent", "Storage", "This computer only"),
        ])
