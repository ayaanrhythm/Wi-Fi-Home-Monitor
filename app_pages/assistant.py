"""Assistant page: ask Gemini about the log (see agent.py)."""

import streamlit as st

import ui
from ai_cards import chat_card

ui.page_head("Assistant", "Ask about the day",
             "Plain-English questions, answered from the activity log only.")
chat_card(st.session_state["_d"])
