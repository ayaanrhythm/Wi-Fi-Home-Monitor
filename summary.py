"""Plain-language summary of one day of activity.

summarize_day() is the only public function. It takes the same data the
dashboard already has and returns a short paragraph of text. Right now it
uses simple rules; later it can be swapped for an LLM call with the same
inputs and output, without touching the pages.
"""

from activity_log import NO_MOVEMENT, duration

# How each logged label reads in a sentence
PHRASES = {
    "Walk": "walking", "Jog": "jogging", "Stand": "standing", "Sit down": "sitting down",
    "Bend down": "bending down", "Movement": "movement", "Resting": "resting",
    "Empty room": "nobody in the room", "Fall": "a possible fall",
}

# Not a sign that someone is up and about after a fall
NOT_MOVING = NO_MOVEMENT | {"Fall"}


def summarize_day(events, gaps, falls):
    """Describe one day in a few plain sentences.

    events: DataFrame with columns time, activity, confidence (one day only)
    gaps:   list of (start, end) datetimes with no detected activity
    falls:  DataFrame of Fall events with a boolean `confident` column
    Returns a string.
    """
    if events.empty:
        if gaps:
            return "No activity was detected at all on this day."
        return "There is no data for this day."

    moving = events[~events["activity"].isin(NOT_MOVING)]
    if moving.empty:
        parts = [f"There were {len(events)} detections, but none of them was movement."]
    else:
        first, last = moving["time"].min(), moving["time"].max()
        parts = [f"Movement started at {first:%H:%M} and was last seen at {last:%H:%M}, "
                 f"across {len(events)} detections."]

    counts = events.loc[events["activity"] != "Fall", "activity"].value_counts()
    if not counts.empty:
        top = counts.index[0]
        parts.append(f"The most common activity was "
                     f"{PHRASES.get(top, top.lower())} ({counts.iloc[0]} times).")

    for start, end in gaps:
        parts.append(f"It was quiet from {start:%H:%M} to {end:%H:%M} "
                     f"({duration(start, end)}) with no movement detected.")

    # A fall followed by more falls reads as one episode; describe it once,
    # then say when ordinary movement came back.
    episodes = []
    for _, fall in falls.iterrows():
        if episodes and not (moving["time"].between(episodes[-1][-1]["time"], fall["time"],
                                                     inclusive="neither")).any():
            episodes[-1].append(fall)
        else:
            episodes.append([fall])
    for episode in episodes:
        times = [f"{f['time']:%H:%M}" for f in episode]
        sure = "" if any(f["confident"] for f in episode) else ", though with low confidence"
        if len(times) == 1:
            sentence = f"A possible fall was detected at {times[0]}{sure}."
        else:
            sentence = (f"Possible falls were detected at {', '.join(times[:-1])} "
                        f"and {times[-1]}{sure}.")
        last = episode[-1]["time"]
        after = moving[moving["time"] > last]
        if not after.empty:
            nxt = after.iloc[0]
            phrase = PHRASES.get(nxt["activity"], nxt["activity"].lower())
            sentence += (f" Normal movement ({phrase}) resumed "
                         f"{duration(last, nxt['time'])} later.")
        else:
            sentence += " No movement has been detected since."
        parts.append(sentence)

    if not gaps and falls.empty:
        parts.append("Nothing unusual was noticed.")
    return " ".join(parts)
