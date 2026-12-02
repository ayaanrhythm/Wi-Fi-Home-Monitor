"""Assistant page: ask Gemini about the log (see agent.py)."""

import streamlit as st

from ai_cards import chat_card

st.title("Assistant")
st.caption("Ask about the activity log in plain English.")
chat_card(st.session_state["_d"])
