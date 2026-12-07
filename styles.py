"""La Casa look: tokens, custom CSS and the logo.

Colors and the body font live in .streamlit/config.toml. This file adds what
the theme can't do: the page gradient, card surfaces, the sidebar menu and
the motion. Cards are containers whose key starts with "card-"
(st.container(key=...) -> .st-key-<key>). Small HTML pieces built in ui.py
use the classes defined here.

The Home page hero is its own page in templates/hero_room.html (see hero_room.py).
"""

from base64 import b64encode

import streamlit as st

ACCENT = "#D9BC8C"

# One status, one color. Used by the hero pill and the status card.
STATUS_HEX = {"green": "#5CD6A0", "orange": "#F2A65A", "red": "#FF6B6B", "violet": "#8C8A86"}

_LOGO_SVG = f"""
<svg xmlns="http://www.w3.org/2000/svg" width="44" height="44" viewBox="0 0 44 44" fill="none">
  <defs>
    <linearGradient id="g" x1="0" y1="0" x2="44" y2="44" gradientUnits="userSpaceOnUse">
      <stop offset="0" stop-color="#F3E3C4"/><stop offset="1" stop-color="#B8955F"/>
    </linearGradient>
  </defs>
  <rect x="0.5" y="0.5" width="43" height="43" rx="13" fill="#121317" stroke="#2A2620"/>
  <path d="M12 21.5 22 13l10 8.5V31a1.5 1.5 0 0 1-1.5 1.5h-17A1.5 1.5 0 0 1 12 31z"
        stroke="url(#g)" stroke-width="1.8" stroke-linejoin="round"/>
  <path d="M19 32.5v-5.2a3 3 0 0 1 6 0v5.2" stroke="url(#g)" stroke-width="1.8"
        stroke-linecap="round"/>
</svg>"""

# st.html removes inline <svg>, so the drawing is embedded as an image
LOGO = f"""
<div class="brand">
  <img width="44" height="44" alt=""
       src="data:image/svg+xml;base64,{b64encode(_LOGO_SVG.strip().encode()).decode()}">
  <div>
    <div class="brand-name">La&nbsp;Casa</div>
    <div class="brand-sub">Camera-free home care</div>
  </div>
</div>
"""

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&display=swap');

:root {
  --bg: #07080A;
  --surface: rgba(255, 255, 255, 0.022);
  --surface-2: rgba(255, 255, 255, 0.045);
  --line: rgba(255, 255, 255, 0.065);
  --line-strong: rgba(255, 255, 255, 0.12);
  --text: #ECEAE4;
  --muted: #8C8A86;
  --faint: #5F5D59;
  --accent: #D9BC8C;
  --accent-soft: rgba(217, 188, 140, 0.11);
  --green: #5CD6A0; --orange: #F2A65A; --red: #FF6B6B; --blue: #7FA6FF;
  --serif: 'Instrument Serif', 'Times New Roman', serif;
  --ease: cubic-bezier(0.2, 0.7, 0.2, 1);
}

/* Page: near-black with a warm light from the top and a cool one low right */
[data-testid="stApp"] {
  background:
    radial-gradient(1100px 520px at 30% -8%, rgba(217, 188, 140, 0.075), transparent 70%),
    radial-gradient(900px 600px at 100% 100%, rgba(110, 130, 190, 0.05), transparent 70%),
    var(--bg);
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { border-right: 1px solid var(--line); }
::selection { background: rgba(217, 188, 140, 0.3); }
* { scrollbar-width: thin; scrollbar-color: #24252B transparent; }
.block-container { padding-bottom: 5rem; }

/* Numbers line up in columns */
[data-testid="stMetricValue"], .num { font-variant-numeric: tabular-nums; letter-spacing: -0.02em; }

/* Material icon inside our own HTML (Streamlit already ships the font) */
.ms {
  font-family: 'Material Symbols Rounded'; font-weight: normal; font-style: normal;
  font-size: 20px; line-height: 1; letter-spacing: normal; text-transform: none;
  display: inline-block; white-space: nowrap; direction: ltr;
  font-feature-settings: 'liga'; -webkit-font-smoothing: antialiased;
  font-variation-settings: 'FILL' 0, 'wght' 300, 'GRAD' 0, 'opsz' 24;
}

/* ---------- Cards ---------- */
[class*="st-key-card-"] {
  position: relative;
  background: linear-gradient(180deg, rgba(255, 255, 255, 0.032), rgba(255, 255, 255, 0.012));
  border: 1px solid var(--line);
  border-radius: 22px;
  padding: 1.35rem 1.45rem 1.4rem;
  transition: border-color 0.3s var(--ease), background 0.3s var(--ease);
  animation: rise 0.7s var(--ease) both;
}
[class*="st-key-card-"]:hover { border-color: var(--line-strong); }
/* faint light catching the top edge */
[class*="st-key-card-"]::before {
  content: ""; position: absolute; inset: 0 18% auto; height: 1px; pointer-events: none;
  background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.10), transparent);
}

/* Stagger the cards as the page loads */
[data-testid="stColumn"]:nth-of-type(2) [class*="st-key-card-"] { animation-delay: 0.08s; }
[data-testid="stColumn"]:nth-of-type(3) [class*="st-key-card-"] { animation-delay: 0.16s; }
@keyframes rise { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: none; } }

/* Card header built by ui.card_head */
.ch { display: flex; align-items: flex-start; justify-content: space-between; gap: 1rem; }
.ch-title { font-size: 1.02rem; font-weight: 600; letter-spacing: -0.01em; color: var(--text);
            display: flex; align-items: center; gap: 0.5rem; }
.ch-title .ms { font-size: 19px; color: var(--accent); }
.ch-sub { font-size: 0.84rem; color: var(--muted); margin-top: 0.2rem; }
.ch-meta { font-size: 0.82rem; color: var(--muted); white-space: nowrap; display: flex;
           align-items: center; gap: 0.35rem; padding-top: 0.15rem; }
.ch-meta .ms { font-size: 16px; }
.tag { display: inline-flex; align-items: center; gap: 0.35rem; font-size: 0.74rem;
       font-weight: 500; letter-spacing: 0.02em; color: var(--accent);
       background: var(--accent-soft); border: 1px solid rgba(217, 188, 140, 0.18);
       padding: 0.18rem 0.55rem; border-radius: 999px; }

.eyebrow { font-size: 0.74rem; font-weight: 500; letter-spacing: 0.16em; text-transform: uppercase;
           color: var(--muted); }
.dot { width: 8px; height: 8px; border-radius: 50%; background: currentColor; flex-shrink: 0;
       box-shadow: 0 0 0 4px color-mix(in srgb, currentColor 18%, transparent); }
.honest { font-size: 0.76rem; color: var(--muted); display: flex; align-items: center; gap: 0.35rem; }
.honest .ms { font-size: 15px; }

/* ---------- Rows: [icon] Name ........ value ---------- */
.rows { display: flex; flex-direction: column; gap: 0.5rem; }
.row { display: flex; align-items: center; gap: 0.8rem; padding: 0.55rem 0.8rem 0.55rem 0.55rem;
       border-radius: 14px; background: var(--surface); border: 1px solid var(--line);
       transition: background 0.25s var(--ease), border-color 0.25s var(--ease); }
.row:hover { background: var(--surface-2); border-color: var(--line-strong); }
.ico { width: 34px; height: 34px; border-radius: 10px; flex-shrink: 0;
       display: grid; place-items: center; background: var(--accent-soft); color: var(--accent); }
.ico .ms { font-size: 19px; }
.ico.green { background: rgba(92, 214, 160, 0.11); color: var(--green); }
.ico.orange { background: rgba(242, 166, 90, 0.12); color: var(--orange); }
.ico.red { background: rgba(255, 107, 107, 0.13); color: var(--red); }
.ico.gray { background: rgba(255, 255, 255, 0.05); color: var(--muted); }
.row-name { flex: 1; font-size: 0.9rem; font-weight: 500; color: var(--text); min-width: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.row-name small { display: block; font-size: 0.78rem; font-weight: 400; color: var(--muted); margin-top: 1px; }
.row-val { font-size: 0.88rem; color: var(--muted); white-space: nowrap; }
.row-val.strong { color: var(--text); font-weight: 500; }

/* ---------- Activity table ---------- */
.tbl { width: 100%; border-collapse: collapse; font-size: 0.9rem; }
.tbl th { text-align: left; font-weight: 500; font-size: 0.72rem; letter-spacing: 0.12em;
          text-transform: uppercase; color: var(--faint); padding: 0 0.6rem 0.6rem; }
.tbl td { padding: 0.62rem 0.6rem; border-top: 1px solid var(--line); vertical-align: middle; color: var(--text); }
.tbl tr { transition: background 0.2s var(--ease); }
.tbl tbody tr:hover { background: rgba(255, 255, 255, 0.025); }
.tbl td:first-child, .tbl th:first-child { padding-left: 0.2rem; }
.act { display: flex; align-items: center; gap: 0.7rem; }
.act .ico { width: 32px; height: 32px; background: color-mix(in srgb, var(--c) 14%, transparent); color: var(--c); }
.act b { font-weight: 500; }
.act small { display: block; color: var(--muted); font-size: 0.76rem; }
.state { display: inline-flex; align-items: center; gap: 0.5rem; font-size: 0.86rem; }
.state .dot { width: 7px; height: 7px; box-shadow: none; }
.bar { display: flex; align-items: center; gap: 0.6rem; }
.bar span { flex: 1; max-width: 90px; height: 4px; border-radius: 4px; background: rgba(255, 255, 255, 0.07); overflow: hidden; }
.bar span i { display: block; height: 100%; border-radius: 4px; background: var(--accent); transform-origin: left;
              animation: grow 0.9s var(--ease) both; }
.bar em { font-style: normal; font-size: 0.84rem; color: var(--muted); min-width: 2.6rem; }
@keyframes grow { from { transform: scaleX(0); } to { transform: scaleX(1); } }

/* ---------- Alerts list ---------- */
.alerts { display: flex; flex-direction: column; }
.alert { display: flex; gap: 0.8rem; align-items: center; padding: 0.7rem 0; border-top: 1px solid var(--line); }
.alert:first-child { border-top: none; padding-top: 0.2rem; }
.alert .t { font-size: 0.9rem; font-weight: 500; }
.alert .d { font-size: 0.8rem; color: var(--muted); margin-top: 1px; }
.alert .when { margin-left: auto; font-size: 0.82rem; color: var(--muted); white-space: nowrap; }

/* ---------- Status card ---------- */
.status { display: flex; align-items: center; gap: 0.9rem; }
.status .ico { width: 46px; height: 46px; border-radius: 14px; }
.status .ico .ms { font-size: 24px; }
.status .t { font-size: 1.12rem; font-weight: 600; letter-spacing: -0.01em; }
.status .d { font-size: 0.86rem; color: var(--muted); margin-top: 2px; }
.st-key-card-status-green  { background: linear-gradient(150deg, rgba(92, 214, 160, 0.10), rgba(255,255,255,0.012) 60%); }
.st-key-card-status-orange { background: linear-gradient(150deg, rgba(242, 166, 90, 0.11), rgba(255,255,255,0.012) 60%); }
.st-key-card-status-red    { background: linear-gradient(150deg, rgba(255, 107, 107, 0.12), rgba(255,255,255,0.012) 60%); }
.st-key-card-status-red .status .ico { animation: alertglow 2.8s ease-in-out infinite; }
@keyframes alertglow { 0%, 100% { box-shadow: 0 0 0 0 rgba(255, 107, 107, 0.0); }
                       50% { box-shadow: 0 0 0 7px rgba(255, 107, 107, 0.10); } }

/* The gauge is a 270-degree ring, so its box has spare room at the bottom */
.st-key-card-gauge [data-testid="stVegaLiteChart"] { margin-bottom: -1.6rem; }

/* Big number + caption */
.stat { display: flex; align-items: baseline; gap: 0.6rem; }
.stat b { font-size: 2.6rem; font-weight: 500; letter-spacing: -0.03em; line-height: 1; font-variant-numeric: tabular-nums; }
.stat span { font-size: 0.85rem; color: var(--muted); }

/* Summary text */
[class*="st-key-prose-"] p { font-size: 0.94rem; line-height: 1.65; color: #CFCBC2; }
.prose { font-size: 0.94rem; line-height: 1.65; color: #CFCBC2; }
.prose p { margin: 0 0 0.6rem; }
.fine { font-size: 0.78rem; color: var(--faint); line-height: 1.55; }
.legend { display: flex; flex-wrap: wrap; gap: 0.4rem 1.1rem; font-size: 0.8rem; color: var(--muted); }
.legend span { display: inline-flex; align-items: center; gap: 0.4rem; }
.legend i { width: 9px; height: 9px; border-radius: 3px; display: inline-block; }

/* ---------- Page header (secondary pages) ---------- */
.page-head { margin: 0.4rem 0 0.6rem; animation: rise 0.6s var(--ease) both; }
.page-head h1 { font-family: var(--serif); font-weight: 400; font-size: 3rem; line-height: 1.05;
                letter-spacing: -0.01em; margin: 0.35rem 0 0.35rem; padding: 0; color: #F4F1EA; }
.page-head p { color: var(--muted); font-size: 0.98rem; margin: 0; }

/* ---------- Sidebar ---------- */
.brand { display: flex; align-items: center; gap: 0.8rem; padding: 0.2rem 0 0.2rem; }
.brand-name { font-family: var(--serif); font-size: 1.95rem; line-height: 1; color: #F4F1EA; letter-spacing: 0.005em; }
.brand-sub { font-size: 0.68rem; letter-spacing: 0.16em; text-transform: uppercase; color: var(--muted); margin-top: 0.3rem; }
.side-label { font-size: 0.68rem; letter-spacing: 0.16em; text-transform: uppercase; color: var(--faint);
              margin: 0 0 -0.2rem 0.15rem; }
.st-key-nav { margin: 1.1rem 0 0.4rem; }
.st-key-nav a { padding: 0.62rem 0.85rem; border-radius: 12px; border: 1px solid transparent;
                transition: background 0.2s var(--ease), border-color 0.2s var(--ease), transform 0.2s var(--ease); }
.st-key-nav a:hover { background: rgba(255, 255, 255, 0.035); transform: translateX(2px); }
.st-key-nav .st-key-navcur a { background: var(--accent-soft) !important; border-color: rgba(217, 188, 140, 0.18) !important; }
.st-key-navcur a * { color: var(--accent) !important; }
.st-key-nav .st-key-navcur a p { font-weight: 600; }
.st-key-nav .st-key-navcur a span[data-testid="stIconMaterial"] { color: var(--accent) !important; }
.st-key-nav a p { font-size: 0.92rem; }
.st-key-nav a span[data-testid="stIconMaterial"] { color: var(--muted) !important; }
.st-key-nav a p { font-weight: 400; }
.side-foot { border-top: 1px solid var(--line); padding-top: 1rem; display: flex; flex-direction: column; gap: 0.55rem; }
.side-foot div { display: flex; align-items: center; gap: 0.55rem; font-size: 0.82rem; color: var(--muted); }
.side-foot div:first-child { color: var(--text); font-weight: 500; font-size: 0.88rem; }
.side-foot .ms { font-size: 17px; color: var(--accent); }

/* ---------- Widgets ---------- */
[data-testid="stBaseButton-primary"] {
  background: linear-gradient(180deg, #E6CFA6, #CDAE7B); border: none; color: #17130D;
  box-shadow: 0 6px 20px rgba(217, 188, 140, 0.16), inset 0 1px 0 rgba(255, 255, 255, 0.35);
  transition: transform 0.2s var(--ease), box-shadow 0.2s var(--ease), filter 0.2s;
}
[data-testid="stBaseButton-primary"] * { color: #17130D !important; }
[data-testid="stBaseButton-primary"]:hover { transform: translateY(-1px); filter: brightness(1.05);
  box-shadow: 0 10px 26px rgba(217, 188, 140, 0.22), inset 0 1px 0 rgba(255, 255, 255, 0.35); }
[data-testid="stBaseButton-primary"]:active { transform: translateY(0) scale(0.98); }
[data-testid="stBaseButton-secondary"], [data-testid="stBaseButton-pills"] {
  background: rgba(255, 255, 255, 0.025); border: 1px solid var(--line-strong);
  transition: border-color 0.2s var(--ease), background 0.2s var(--ease), transform 0.2s var(--ease);
}
[data-testid="stBaseButton-secondary"]:hover { border-color: rgba(217, 188, 140, 0.5); background: var(--accent-soft); color: var(--accent); }
[data-testid="stBaseButton-secondary"]:active { transform: scale(0.98); }
[data-testid="stPageLink"] a { border-radius: 10px; transition: background 0.2s var(--ease); }
[data-testid="stPageLink"] a:hover { background: rgba(255, 255, 255, 0.04); }
.st-key-card-status-red [data-testid="stPageLink"] p, .st-key-card-status-orange [data-testid="stPageLink"] p,
[class*="st-key-link-"] [data-testid="stPageLink"] p { color: var(--accent); font-size: 0.86rem; }
[class*="st-key-link-"] { align-items: flex-end; }
[data-testid="stMetricValue"] { font-weight: 500; }
[data-testid="stDataFrame"] { border-radius: 14px; overflow: hidden; }
[data-testid="stExpander"] details { border-color: var(--line); border-radius: 16px; }
[data-testid="stChatMessage"] { background: var(--surface); border: 1px solid var(--line); border-radius: 16px; padding: 0.9rem 1rem; }

/* Floating chat button: stays in the corner while the page scrolls */
.st-key-fab { position: fixed; right: 1.8rem; bottom: 1.8rem; z-index: 999; width: auto !important; }
.st-key-fab button {
  width: 3.6rem; height: 3.6rem; padding: 0; border-radius: 50%; justify-content: center;
  box-shadow: 0 12px 32px rgba(0, 0, 0, 0.55), 0 0 0 6px rgba(217, 188, 140, 0.08);
}
.st-key-fab button:hover { transform: translateY(-2px) scale(1.03); }
.st-key-fab button p { font-size: 1.5rem; line-height: 1; }
/* hide the dropdown arrow: the only icon that is not inside the label */
.st-key-fab button [aria-hidden="true"], .st-key-fab button svg { display: none; }

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation: none !important; transition: none !important; }
}
</style>
"""


def inject():
    st.html(CSS)
