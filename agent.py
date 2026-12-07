"""LLM agent that explains the activity log in plain English (Google Gemini).

The agent never sees the database directly. Gemini gets a few read-only
look-up functions ("tools") that wrap activity_log.py. It decides which ones
to call, Python runs them, and Gemini writes the answer from what they
return. Every number in an answer comes from the log, not from the model.

Two jobs:
    daily_summary(...)  short summary of one day
    ask(...)            answer a question about the log

Without a GEMINI_API_KEY (or without internet) both fall back to a plain
summary written by code, so the dashboard always shows something.

Try it from the terminal:
    python agent.py                          # summary of the latest day
    python agent.py "When was the fall?"     # ask a question
"""

import os
import sys
from dataclasses import dataclass
from datetime import date, datetime, time

from dotenv import load_dotenv

from activity_log import NO_MOVEMENT, find_falls, find_inactivity, get_source, load_events
from summary import summarize_day

load_dotenv()  # reads GEMINI_API_KEY (and optional GEMINI_MODEL) from .env

# Free-tier models: the main one first, then a backup used when it's busy.
# flash-lite answers in a few seconds and was accurate in testing; the bigger
# flash model was taking 30+ s. Older models like gemini-2.5-flash are closed
# to new keys.
MODELS = ["gemini-3.1-flash-lite", "gemini-3.5-flash"]
MAX_EVENTS = 200  # cap on rows returned to the model in one look-up

SYSTEM_PROMPT = """You are the assistant for a WiFi smart home monitor.
An ML model guesses a person's activity from WiFi signals and logs each guess
with a time and a confidence. You help a family member understand that log.

Rules:
- Only state facts you got from the tools. Never guess times or counts.
- If the tools don't have the answer, say so.
- Predictions can be wrong. Mention low confidence (under 50%) when it matters.
- Falls and long inactivity are the important things. Mention them first.
- Call a logged fall a "possible fall", since the model can be wrong.
- "Quiet" or "inactive" means the inactivity alerts from get_alerts, not
  single "Empty room" or "Resting" events. Use the alerts for those questions.
- Write plain, friendly English. Use 12-hour times like 3:10 PM.
- Don't diagnose or give medical advice, and don't add disclaimers.

The day being looked at is {today}. Data exists for these days: {days}.
Alert settings: inactivity alert after {hours} hours with no activity between
{day_start}:00 and {day_end}:00, and falls count as confident at
{fall_conf:.0%} confidence or more.
Where the data comes from: {source} Only mention this when asked."""


@dataclass
class Settings:
    """Alert settings, matching the dashboard sliders."""
    hours: float = 2.0
    day_start: int = 7
    day_end: int = 22
    fall_conf: float = 0.5


def latest_day(events):
    return events["time"].max().date() if not events.empty else date.today()


# ---------------------------------------------------------------------------
# Tools: plain Python functions that read the log. Gemini reads each
# function's name, type hints and docstring to decide when to call it.
# ---------------------------------------------------------------------------

def make_tools(events, settings):
    def _day(day_str):
        try:
            return date.fromisoformat(day_str)
        except (TypeError, ValueError):
            return None

    def _rows(df):
        return [
            {"time": f"{t:%Y-%m-%d %H:%M}", "activity": a, "confidence": round(float(c), 2)}
            for t, a, c in zip(df["time"], df["activity"], df["confidence"])
        ]

    def list_days() -> list[str]:
        """List every day (YYYY-MM-DD) that has logged activity."""
        return sorted({f"{t:%Y-%m-%d}" for t in events["time"]})

    def get_day_stats(day: str) -> dict:
        """Get counts and times for one day.

        Args:
            day: The day as YYYY-MM-DD.
        """
        d = _day(day)
        if d is None:
            return {"error": "day must be YYYY-MM-DD"}
        df = events[events["time"].dt.date == d]
        if df.empty:
            return {"day": day, "events": 0}
        moves = df[~df["activity"].isin(NO_MOVEMENT)]["time"]  # not "Empty room"/"Resting"
        part = df["time"].dt.hour.map(
            lambda h: "morning" if h < 12 else "afternoon" if h < 17 else "evening")
        return {
            "day": day,
            "events": len(df),
            "first_movement": f"{moves.min():%H:%M}" if len(moves) else None,
            "last_movement": f"{moves.max():%H:%M}" if len(moves) else None,
            "activity_counts": {a: int(n) for a, n in df["activity"].value_counts().items()},
            "events_by_part_of_day": {p: int(n) for p, n in part.value_counts().items()},
            "average_confidence": round(float(df["confidence"].mean()), 2),
            "low_confidence_events": int((df["confidence"] < 0.5).sum()),
        }

    def get_events(day: str, start_time: str = "00:00", end_time: str = "23:59") -> dict:
        """Get the logged events of one day between two times, in order.

        Args:
            day: The day as YYYY-MM-DD.
            start_time: Start as HH:MM (24-hour), inclusive.
            end_time: End as HH:MM (24-hour), inclusive.
        """
        d = _day(day)
        try:
            start = datetime.combine(d, time.fromisoformat(start_time))
            end = datetime.combine(d, time.fromisoformat(end_time))
        except (TypeError, ValueError):
            return {"error": "use day YYYY-MM-DD and times HH:MM"}
        df = events[(events["time"] >= start) & (events["time"] <= end)]
        rows = _rows(df)
        return {"count": len(rows), "events": rows[:MAX_EVENTS],
                "truncated": len(rows) > MAX_EVENTS}

    def get_alerts(day: str) -> dict:
        """Get the fall and inactivity alerts for one day, using the current alert settings.

        Args:
            day: The day as YYYY-MM-DD.
        """
        d = _day(day)
        if d is None:
            return {"error": "day must be YYYY-MM-DD"}
        return day_alerts(events, d, settings)

    return [list_days, get_day_stats, get_events, get_alerts]


def day_alerts(events, d, settings):
    """Falls and inactivity gaps for one day, as plain dicts."""
    falls = find_falls(events, min_confidence=settings.fall_conf)
    falls = falls[falls["time"].dt.date == d]
    gaps = find_inactivity(events, hours=settings.hours,
                           day_start=settings.day_start, day_end=settings.day_end)
    return {
        "falls": [{"time": f"{t:%H:%M}", "confidence": round(float(c), 2), "confident": bool(ok)}
                  for t, c, ok in zip(falls["time"], falls["confidence"], falls["confident"])],
        "inactivity": [{"from": f"{a:%H:%M}", "to": f"{b:%H:%M}",
                        "hours": round((b - a).total_seconds() / 3600, 1)}
                       for a, b in gaps if a.date() == d],
    }


# ---------------------------------------------------------------------------
# Talking to Gemini
# ---------------------------------------------------------------------------

def has_key():
    return bool(os.getenv("GEMINI_API_KEY"))


def _run(events, settings, message, history=(), day=None):
    """Send one message to Gemini with the tools attached. Returns the reply text.

    history is a list of {"role": "user" | "assistant", "content": str}.
    """
    from google import genai  # imported here so the app still runs without it
    from google.genai import types

    source = get_source() or "not recorded in the log. Not live."
    system = SYSTEM_PROMPT.format(today=day or latest_day(events), days=describe_days(events),
                                  source=source, **vars(settings))
    # 30 s limit per request, so a slow or overloaded model can't freeze the app
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"),
                          http_options=types.HttpOptions(timeout=30_000))
    config = types.GenerateContentConfig(
        system_instruction=system,
        tools=make_tools(events, settings),  # the SDK runs the tool calls for us
        temperature=0.3,
    )
    past = [types.Content(role="model" if m["role"] == "assistant" else "user",
                          parts=[types.Part(text=m["content"])]) for m in history]

    # Try the main model, then the backup if it's busy, rate-limited or retired.
    models = [os.getenv("GEMINI_MODEL") or MODELS[0]] + MODELS[1:]
    for i, model in enumerate(models):
        try:
            chat = client.chats.create(model=model, config=config, history=past)
            response = chat.send_message(message)
            return (response.text or "").strip() or "I couldn't come up with an answer."
        except Exception as e:
            if i == len(models) - 1 or getattr(e, "code", None) not in (404, 429, 500, 503):
                raise


def describe_days(events):
    """The logged days for the prompt: a range when there are no gaps, else a list."""
    days = sorted(set(events["time"].dt.date))
    if not days:
        return "none"
    if len(days) > 3 and (days[-1] - days[0]).days == len(days) - 1:
        return f"every day from {days[0]} to {days[-1]} ({len(days)} days)"
    return ", ".join(map(str, days))


def _why(error):
    """Short, readable reason for a failed Gemini call."""
    code = getattr(error, "code", None)
    if code == 429:
        return "Gemini's free-tier limit was reached, try again in a minute"
    if code in (400, 401, 403):
        return "the API key was rejected, check GEMINI_API_KEY in .env"
    if code == 404:
        return "model not found, check GEMINI_MODEL in .env"
    return getattr(error, "message", None) or str(error)


def daily_summary(events, day=None, settings=None):
    """Return (text, used_ai) with a short summary of one day."""
    settings = settings or Settings()
    day = day or latest_day(events)
    if has_key():
        prompt = (f"Write the daily summary for {day}. Look up the stats and alerts "
                  "first. 3 to 5 sentences: alerts first, then when the person was "
                  "active or quiet, then anything worth checking.")
        try:
            return _run(events, settings, prompt, day=day), True
        except Exception as e:
            return (f"{fallback_summary(events, day, settings)}\n\n"
                    f"(Plain summary, AI unavailable: {_why(e)}.)"), False
    return fallback_summary(events, day, settings), False


def ask(events, question, history=(), settings=None, day=None):
    """Answer a question about the log. Returns (text, used_ai).

    history is the earlier chat, as a list of {"role": ..., "content": ...}.
    day is the day being looked at (defaults to the latest day in the log).
    """
    settings = settings or Settings()
    if not has_key():
        return ("Add a GEMINI_API_KEY to the .env file to ask questions. "
                "Here is the plain summary instead:\n\n"
                + fallback_summary(events, day or latest_day(events), settings)), False
    try:
        return _run(events, settings, question, history, day), True
    except Exception as e:
        return f"Sorry, I couldn't get an answer: {_why(e)}.", False


def fallback_summary(events, day, settings):
    """The dashboard's plain rule-based summary, used when Gemini can't be reached."""
    day_events = events[events["time"].dt.date == day]
    gaps = [(a, b) for a, b in find_inactivity(
                events, hours=settings.hours, day_start=settings.day_start,
                day_end=settings.day_end) if a.date() == day]
    falls = find_falls(day_events, min_confidence=settings.fall_conf)
    return summarize_day(day_events, gaps, falls)


if __name__ == "__main__":
    events = load_events()
    if events.empty:
        sys.exit("No events logged yet. Run replay_esp32.py --days 60 first.")
    if not has_key():
        print("(No GEMINI_API_KEY found, using the plain summary.)\n")
    if len(sys.argv) > 1:
        text, _ = ask(events, " ".join(sys.argv[1:]))
    else:
        text, _ = daily_summary(events)
    print(text)
