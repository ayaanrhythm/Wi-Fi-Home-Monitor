"""Altair charts for the dashboard (timeline, ring gauge, hourly area chart)."""

import math

import altair as alt
import pandas as pd

ACCENT = "#D9BC8C"   # champagne, the one accent color
ORANGE = "#F2A65A"
RED = "#FF6B6B"
GRAY = "#8C8A86"
TEXT = "#ECEAE4"
TRACK = "#1C1D22"
DEEP_ACCENT = "#5E4E36"

# Fixed color per activity. Green, amber and red are left out on purpose: they
# only mean status (OK / check in / possible fall), so Fall is the only red.
# Jog, Stand, Bend down, Empty room, Resting and Movement come from the ESP32 replay.
ACTIVITY_COLORS = {"Walk": "#5B8CFF", "Run": "#22D3EE", "Jog": "#38BDF8",
                   "Stand up": "#A78BFA", "Stand": "#C4B5FD", "Sit down": "#E879F9",
                   "Pick up": "#F9A8D4", "Bend down": "#F0ABFC", "Lie down": "#94A3B8",
                   "Resting": "#64748B", "Movement": "#818CF8", "Empty room": "#475569",
                   "Fall": RED}
ACTIVITY_ORDER = ["Walk", "Run", "Jog", "Stand up", "Stand", "Sit down", "Pick up", "Bend down",
                  "Lie down", "Resting", "Movement", "Empty room", "Fall"]


def hour_of_day(t):
    """Position on a 0-24 axis."""
    return t.hour + t.minute / 60 + t.second / 3600


def duration(a, b):
    mins = round((b - a).total_seconds() / 60)
    return f"{mins // 60} h {mins % 60} min" if mins >= 60 else f"{mins} min"


def _hour_axis():
    return alt.X("hour:Q", title=None, scale=alt.Scale(domain=[0, 24], nice=False),
                 axis=alt.Axis(values=list(range(0, 25, 3)), grid=False, domain=False,
                               labelExpr="(datum.value < 10 ? '0' : '') + datum.value + ':00'"))


def _activity_color():
    return alt.Color("activity:N", legend=None,
                     scale=alt.Scale(domain=list(ACTIVITY_COLORS),
                                     range=list(ACTIVITY_COLORS.values())))


def timeline(day_events, gaps, falls, day_start, day_end, height=250):
    """00:00-24:00 chart: dots per detection, quiet periods, falls, night."""
    x = _hour_axis()
    night = pd.DataFrame({"hour": [0, day_end], "end": [day_start, 24],
                          "label": ["Night (not checked)"] * 2})
    layers = [alt.Chart(night).mark_rect(color=GRAY, opacity=0.07)
              .encode(x=x, x2="end:Q", tooltip=[alt.Tooltip("label:N", title="")])]

    if gaps:
        quiet = pd.DataFrame({
            "hour": [hour_of_day(a) for a, _ in gaps],
            "end": [hour_of_day(b) for _, b in gaps],
            "label": [f"No movement {a:%H:%M}–{b:%H:%M} ({duration(a, b)})" for a, b in gaps],
        })
        layers.append(alt.Chart(quiet).mark_rect(color=ORANGE, opacity=0.16, cornerRadius=4)
                      .encode(x=x, x2="end:Q",
                              tooltip=[alt.Tooltip("label:N", title="Quiet period")]))

    if not day_events.empty:
        points = day_events.assign(
            hour=day_events["time"].map(hour_of_day),
            clock=day_events["time"].dt.strftime("%H:%M"),
            sure=(day_events["confidence"] * 100).round().astype(int).astype(str) + "%",
        )
        order = [a for a in ACTIVITY_ORDER if a in set(points["activity"])]
        order += sorted(set(points["activity"]) - set(order))
        tooltip = [alt.Tooltip("clock:N", title="Time"),
                   alt.Tooltip("activity:N", title="Activity"),
                   alt.Tooltip("sure:N", title="Confidence")]
        if not falls.empty:
            layers.append(alt.Chart(points[points["activity"] == "Fall"])
                          .mark_rule(color=RED, strokeWidth=2, strokeDash=[4, 3])
                          .encode(x=x, tooltip=tooltip))
        layers.append(
            alt.Chart(points).mark_circle(size=110, opacity=0.95, stroke="#07080A", strokeWidth=1.5).encode(
                x=x,
                y=alt.Y("activity:N", sort=order, title=None,
                        axis=alt.Axis(grid=True, gridOpacity=0.06, domain=False, ticks=False,
                                      labelPadding=10)),
                color=_activity_color(),
                tooltip=tooltip,
            )
        )
    chart = alt.layer(*layers)
    return _clean(chart.properties(height=height) if height else chart)


def ring_gauge(fraction, big_text, small_text, color=ACCENT, size=210):
    """Dial of tick marks (270 degrees) with text in the middle."""
    n, start, sweep = 45, -0.75 * math.pi, 1.5 * math.pi
    step = sweep / n
    lit = round(n * max(0.0, min(1.0, fraction)))
    ticks = pd.DataFrame({"s": [start + i * step for i in range(n)]})
    ticks["e"] = ticks["s"] + step * 0.55
    ticks["c"] = [_mix(DEEP_ACCENT, color, i / n) if i < lit else TRACK for i in range(n)]
    ring = alt.Chart(ticks).mark_arc(innerRadius=size * 0.36, outerRadius=size * 0.43).encode(
        theta=alt.Theta("s:Q", scale=None), theta2="e:Q",
        color=alt.Color("c:N", scale=None))
    big = alt.Chart(pd.DataFrame({"t": [big_text]})).mark_text(
        fontSize=38, fontWeight=500, dy=-8, color=TEXT, font="Geist").encode(text="t:N")
    small = alt.Chart(pd.DataFrame({"t": [small_text]})).mark_text(
        fontSize=13, dy=24, color=GRAY, font="Geist").encode(text="t:N")
    return _clean(alt.layer(ring, big, small).properties(width=size, height=size))


def hourly_area(day_events, color=ACCENT):
    """Detections per hour as a smooth area chart with a gradient fill."""
    counts = (day_events["time"].dt.hour.value_counts()
              .reindex(range(24), fill_value=0).rename_axis("hour").reset_index(name="n"))
    counts["label"] = counts["hour"].map(lambda h: f"{h:02d}:00–{h + 1:02d}:00")
    base = alt.Chart(counts).encode(
        x=alt.X("hour:Q", title=None, scale=alt.Scale(domain=[0, 23], nice=False),
                axis=alt.Axis(values=[0, 6, 12, 18, 23], grid=False, domain=False, ticks=False,
                              labelExpr="(datum.value < 10 ? '0' : '') + datum.value + 'h'")),
        y=alt.Y("n:Q", title=None, axis=alt.Axis(grid=True, gridOpacity=0.06, domain=False,
                                                 ticks=False, tickMinStep=1)),
        tooltip=[alt.Tooltip("label:N", title="Hour"), alt.Tooltip("n:Q", title="Detections")],
    )
    fill = alt.Gradient(gradient="linear", x1=0, x2=0, y1=1, y2=0,
                        stops=[alt.GradientStop(color="rgba(217,188,140,0.0)", offset=0),
                               alt.GradientStop(color="rgba(217,188,140,0.34)", offset=1)])
    area = base.mark_area(interpolate="monotone", line={"color": color, "strokeWidth": 2},
                          color=fill)
    dots = base.mark_point(size=1, opacity=0)  # wider hover target for the tooltip
    return _clean(alt.layer(area, dots).properties(height=170))


def activity_counts(day_events):
    """Horizontal bars: how often each activity was detected."""
    counts = day_events["activity"].value_counts().rename_axis("activity").reset_index(name="n")
    bars = alt.Chart(counts).mark_bar(cornerRadiusEnd=6, height=14).encode(
        x=alt.X("n:Q", title="Times detected",
                axis=alt.Axis(grid=True, gridOpacity=0.06, domain=False, ticks=False, tickMinStep=1)),
        y=alt.Y("activity:N", sort="-x", title=None, axis=alt.Axis(domain=False, ticks=False)),
        color=_activity_color(),
        tooltip=[alt.Tooltip("activity:N", title="Activity"),
                 alt.Tooltip("n:Q", title="Times detected")],
    )
    return _clean(bars.properties(height=alt.Step(30)))


def activity_mix(day_events):
    """Donut: share of detections per activity."""
    counts = day_events["activity"].value_counts().rename_axis("activity").reset_index(name="n")
    order = [a for a in ACTIVITY_ORDER if a in set(counts["activity"])]
    counts["rank"] = counts["activity"].map(
        {a: i for i, a in enumerate(order)}).fillna(len(order))
    donut = alt.Chart(counts).mark_arc(innerRadius=50, outerRadius=72, cornerRadius=5,
                                       padAngle=0.025, stroke=None).encode(
        theta=alt.Theta("n:Q", stack=True), order="rank:Q",
        color=_activity_color().legend(title=None, orient="bottom", columns=2, values=order,
                                        labelFontSize=13, symbolType="circle",
                                        symbolSize=80, rowPadding=6, columnPadding=18),
        tooltip=[alt.Tooltip("activity:N", title="Activity"),
                 alt.Tooltip("n:Q", title="Detections")])
    return _clean(donut.properties(height=290, padding={"top": 10, "left": 5, "right": 5, "bottom": 5}))


def confusion(table, order=None, truth="True activity", unit="Windows", height=360):
    """Heatmap of true vs predicted class. table: columns true, predicted, n, share.

    order is the label order (default: the usual activity order).
    """
    order = order or [a for a in ACTIVITY_ORDER if a in set(table["true"])]
    base = alt.Chart(table).encode(
        x=alt.X("predicted:N", sort=order, title="Model said",
                axis=alt.Axis(labelAngle=0, domain=False, ticks=False, labelOverlap=False)),
        y=alt.Y("true:N", sort=order, title=truth,
                axis=alt.Axis(domain=False, ticks=False)),
        tooltip=[alt.Tooltip("true:N", title=truth),
                 alt.Tooltip("predicted:N", title="Model said"),
                 alt.Tooltip("n:Q", title=unit)])
    cells = base.mark_rect(cornerRadius=6).encode(
        color=alt.Color("share:Q", legend=None,
                        scale=alt.Scale(domain=[0, 1], range=["#131418", ACCENT], interpolate="rgb")))
    text = base.mark_text(fontSize=15).encode(
        text="n:Q", color=alt.condition("datum.share > 0.55", alt.value("#17130D"), alt.value(TEXT)))
    return _clean(alt.layer(cells, text).properties(height=height))


def _clean(chart):
    """Transparent background and no frame, so charts sit directly on the card."""
    return chart.properties(background="transparent").configure_view(stroke=None)


def _mix(a, b, t):
    """Blend two hex colors."""
    pairs = zip(bytes.fromhex(a[1:]), bytes.fromhex(b[1:]))
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in pairs)
