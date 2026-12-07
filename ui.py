"""Small HTML building blocks for the La Casa pages.

Each function returns or renders a snippet that uses the classes in
styles.py. Values are escaped, so text from the log can't break the page.
"""

from html import escape

import streamlit as st


def icon(name):
    """A Material Symbols icon by name, e.g. icon("home")."""
    return f'<span class="ms" aria-hidden="true">{escape(name)}</span>'


def card_head(title, sub=None, meta=None, symbol=None, tag=None):
    """Title (+ optional icon and tag) on the left, a small note on the right."""
    left = f'<div class="ch-title">{icon(symbol) if symbol else ""}{escape(title)}'
    if tag:
        left += f' <span class="tag">{escape(tag)}</span>'
    left += "</div>"
    if sub:
        left += f'<div class="ch-sub">{escape(sub)}</div>'
    right = f'<div class="ch-meta">{meta}</div>' if meta else ""
    st.html(f'<div class="ch"><div>{left}</div>{right}</div>')


def page_head(eyebrow, title, sub):
    st.html(f'<div class="page-head"><div class="eyebrow">{escape(eyebrow)}</div>'
            f'<h1>{escape(title)}</h1><p>{escape(sub)}</p></div>')


def rows(items):
    """items: (symbol, tone, name, value[, note]). tone: accent, green, orange, red or gray."""
    out = []
    for symbol, tone, name, value, *note in items:
        small = f"<small>{escape(note[0])}</small>" if note and note[0] else ""
        out.append(f'<div class="row"><div class="ico {tone}">{icon(symbol)}</div>'
                   f'<div class="row-name">{escape(name)}{small}</div>'
                   f'<div class="row-val num">{escape(value)}</div></div>')
    st.html(f'<div class="rows">{"".join(out)}</div>')


def alerts(items, empty="No alerts on this day."):
    """items: (time, tone, symbol, title, detail) as made by day_data.alert_list."""
    if not items:
        st.html(f'<div class="alerts"><div class="alert"><div class="ico green">'
                f'{icon("check_circle")}</div><div><div class="t">All clear</div>'
                f'<div class="d">{escape(empty)}</div></div></div></div>')
        return
    out = []
    for when, tone, symbol, title, detail in items:
        out.append(f'<div class="alert"><div class="ico {tone}">{icon(symbol)}</div>'
                   f'<div><div class="t">{escape(title)}</div><div class="d">{escape(detail)}</div></div>'
                   f'<div class="when num">{when:%H:%M}</div></div>')
    st.html(f'<div class="alerts">{"".join(out)}</div>')


def legend(entries):
    """entries: (css color, label)."""
    st.html('<div class="legend">' + "".join(
        f'<span><i style="background:{c}"></i>{escape(t)}</span>' for c, t in entries) + "</div>")
