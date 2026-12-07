"""Settings page: alert rules, used by every page."""

import streamlit as st

import agent
from day_data import DEFAULTS, sensor_label


def reset():
    st.session_state.update(DEFAULTS)


st.title("Settings")
st.caption("Changes apply to every page until the browser tab is closed or reloaded.")

with st.container(key="card-rules"):
    st.subheader("Alert rules")
    st.slider("Inactivity alert after (hours)", 0.5, 6.0, step=0.5, key="hours",
              persist_state="session")
    st.slider("Waking hours", 0, 24, key="waking", persist_state="session")
    st.slider("Fall alert min confidence", 0.0, 1.0, step=0.05, key="fall_conf",
              persist_state="session")
    st.button("Reset to defaults", icon=":material/restart_alt:", on_click=reset)

with st.container(key="card-system"):
    st.subheader("System")
    ai = ":green[Key found]" if agent.has_key() else ":gray[No key in .env]"
    st.markdown(f":material/wifi: Sensor: :gray[{sensor_label()} data]")
    st.markdown(f":material/auto_awesome: Gemini: {ai}")
