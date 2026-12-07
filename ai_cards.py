"""The summary and chat cards. Both call agent.py (Google Gemini)."""

import streamlit as st

import agent
import ui
from summary import summarize_day

AVATARS = {"user": ":material/person:", "assistant": ":material/auto_awesome:"}
SUGGESTIONS = ["Any falls today?", "When was it quiet?", "How was the afternoon?"]


def summary_card(d):
    """Plain rule-based text, or Gemini's version once the button is pressed.

    Cached per day and alert settings, so the API is only called on the
    button, not on every page refresh.
    """
    key = (str(d.day), d.hours, d.day_start, d.day_end, d.fall_conf, len(d.events))
    with st.container(key="card-summary"):
        saved = st.session_state.get("ai_summary")
        used_ai = bool(saved and saved[0] == key and saved[2])
        ui.card_head("Daily summary", symbol="notes",
                     sub="Written by Gemini from the log" if used_ai else "Plain-language recap of the log")
        if saved and saved[0] == key:
            text = saved[1]  # on failure this is the plain summary plus the reason
        else:
            text = summarize_day(d.day_events, d.gaps, d.falls)
        with st.container(key="prose-summary"):
            st.markdown(text)
        if not d.day_events.empty:
            if st.button("Rewrite with AI" if not used_ai else "Rewrite again",
                         icon=":material/auto_awesome:",
                         disabled=not agent.has_key(),
                         help=None if agent.has_key() else "Add GEMINI_API_KEY to .env"):
                with st.spinner("Asking Gemini..."):
                    st.session_state["ai_summary"] = (
                        key, *agent.daily_summary(d.events, d.day, d.settings))
                st.rerun()


def _chat(d, key, scroll_height=None):
    """Chat history, suggestions and text box.

    Every chat shares one history, so a question asked from the floating
    button can be continued on the Assistant page.
    """
    ready = agent.has_key()
    history = st.session_state.setdefault("chat", [])
    if history:
        with st.container(height=scroll_height or "content", border=False,
                          autoscroll=True if scroll_height else None):
            for msg in history:
                st.chat_message(msg["role"], avatar=AVATARS[msg["role"]]).write(msg["content"])

    question = None
    with st.container(horizontal=True, gap="xsmall"):
        for text in SUGGESTIONS:
            if st.button(text, key=f"{key}-{text}", disabled=not ready):
                question = text
    typed = st.chat_input("Ask a question", key=f"{key}-input", disabled=not ready)
    question = typed or question
    if not ready:
        st.caption("Add GEMINI_API_KEY to .env and restart to ask questions.")
    if question:
        with st.spinner("Looking through the log..."):
            answer, _ = agent.ask(d.events, question, history, d.settings, day=d.day)
        history += [{"role": "user", "content": question},
                    {"role": "assistant", "content": answer}]
        st.rerun(scope="fragment")


@st.fragment
def chat_card(d):
    """The full chat on the Assistant page."""
    with st.container(key="card-ask"):
        ui.card_head("Ask about the log", symbol="forum",
                     sub="Answers come only from the recorded events")
        _chat(d, "ask")


@st.fragment
def floating_chat(d):
    """Round chat button that stays in the corner of every page.

    A fragment, so asking a question doesn't reload the page behind it.
    """
    with st.container(key="fab", width="content"):
        with st.popover(":material/chat:", type="primary", key="fab-popover",
                        help="Ask the assistant"):
            with st.container(key="fab-body", width=360):
                ui.card_head("Ask La Casa", symbol="auto_awesome",
                             sub="Questions about the activity log")
                _chat(d, "fab", scroll_height=220)
