"""
About — methodology, metrics glossary, and project info.
"""

import sys
from pathlib import Path
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

st.set_page_config(
    page_title="About · Tactical Dashboard",
    page_icon="ℹ️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
  .stApp { background-color: #080c14; }
  header[data-testid="stHeader"] { background-color: #080c14; }
  section[data-testid="stSidebar"] {
      background-color: #0c1220;
      border-right: 1px solid rgba(255,255,255,0.04);
  }
  #MainMenu, footer { visibility: hidden; }
  .hero { text-align: center; padding: 16px 0 8px; }
  .hero-title {
      font-family: 'Inter', sans-serif; font-size: 26px; font-weight: 700;
      background: linear-gradient(135deg, #60a5fa 0%, #a78bfa 100%);
      -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  }
  .hero-sub { color: #5a6a8a; font-size: 13px; }
  .metric-card {
      background: rgba(255,255,255,0.02);
      border: 1px solid rgba(255,255,255,0.06);
      border-radius: 10px; padding: 16px 20px; margin-bottom: 12px;
  }
  .metric-name { font-size: 14px; font-weight: 700; color: #00d9f5; margin-bottom: 4px; }
  .metric-def  { font-size: 13px; color: #94a3b8; line-height: 1.6; }
  .metric-why  { font-size: 12px; color: #475569; margin-top: 6px; font-style: italic; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <div class="hero-title">ℹ️ About This Dashboard</div>
  <div class="hero-sub">Methodology · Metrics glossary · Data source</div>
</div>
""", unsafe_allow_html=True)

# ── Project overview ──────────────────────────────────────
st.markdown("## Project Overview")
st.markdown("""
This dashboard is a **football tactical analysis tool** built on StatsBomb open data.
It covers every phase of the game — pressing, build-up, shooting, passing structure,
and individual player profiles — across single matches and full competition seasons.

The goal is to translate raw event data into the kind of visual, actionable insight that
analysts at professional clubs use to prepare for opponents, evaluate players, and
support coaching decisions.

**Built with:** Python · Streamlit · mplsoccer · matplotlib · StatsBomb open data
""")

st.markdown("---")

# ── Pages guide ──────────────────────────────────────────
st.markdown("## Pages")

pages = [
    ("📊 Match Analysis",  "Single-match deep-dive across 6 analysis tabs: Overview, Passing Network, Pressing, Build-up, Shots & xG, Player Roles, and Player Radar."),
    ("📅 Season View",     "Aggregate a player's per-90 stats across a full competition season. Shows a season radar, match-by-match trend chart, and a full appearance log."),
    ("🔍 Recruitment",     "Find players with similar statistical profiles using cosine similarity on per-90 stat vectors. Includes a PCA player map to visualise the full pool."),
    ("📄 Match Report",    "One-click 5-page PDF export of any match. Cover page, shot map, pressing heatmap, passing networks, and build-up analysis — ready to share."),
    ("ℹ️ About",           "This page."),
]
for name, desc in pages:
    st.markdown(f"**{name}** — {desc}")

st.markdown("---")

# ── Metrics glossary ──────────────────────────────────────
st.markdown("## Metrics Glossary")

metrics = [
    (
        "xG — Expected Goals",
        "The probability that a shot results in a goal, based on factors like shot location, body part, assist type, and game state. Summed across all shots to give a team or player an xG total.",
        "A team that consistently creates high-xG chances is generating real danger, regardless of whether the ball goes in. Over a season, xG is a better predictor of future performance than actual goals.",
    ),
    (
        "PPDA — Passes Allowed Per Defensive Action",
        "The number of opposition passes a team allows before making a defensive action (tackle, interception, pressure) in the opponent's half. Calculated as opponent passes ÷ defensive actions.",
        "Lower PPDA = more intense pressing. A PPDA of 7 means the team makes a defensive action every 7 passes — very aggressive. A PPDA of 15+ indicates a passive, low-block approach.",
    ),
    (
        "Progressive Pass",
        "A completed pass that moves the ball at least 10 metres closer to the opponent's goal AND ends beyond the 40m line (roughly the middle third).",
        "Counts passes that actively break lines and advance play — not sideways or backward recycling. A key indicator of a team's ability to play through the press.",
    ),
    (
        "Progressive Carry",
        "A carry (dribble with the ball) that advances the ball at least 10 metres toward goal.",
        "Identifies players who can beat the press with their feet rather than with passing. High progressive carries = a player who drives forward with the ball.",
    ),
    (
        "Pressing Height",
        "The average x-coordinate (0–120 scale) of all defensive actions (pressures, tackles, interceptions) a team makes. Higher = pressing further up the pitch.",
        "A team pressing at x=70+ is operating in the opponent's half. One pressing at x=40 is sitting in a deep block. Reveals defensive structure without needing formation data.",
    ),
    (
        "Counter-Press Recoveries",
        "Defensive actions that occur within 5 seconds of losing possession. A measure of how aggressively a team hunts the ball back immediately after turning it over.",
        "Popularised by Jürgen Klopp's gegenpressing philosophy. High counter-press recoveries indicate a team that treats the 5 seconds after losing the ball as a key attacking opportunity.",
    ),
    (
        "Per-90 Normalisation",
        "All player statistics are divided by minutes played and multiplied by 90 to give a rate per 90 minutes of play.",
        "Without normalisation, a player with 10 goals in 900 minutes looks identical to one with 10 goals in 2700 minutes. Per-90 makes players with different playing times directly comparable.",
    ),
    (
        "Cosine Similarity",
        "A measure of how similar two players' per-90 stat vectors are, regardless of the absolute magnitude of those stats. A score of 100% means identical profiles; 0% means completely different.",
        "Used in the Recruitment tool to find players with matching statistical profiles. Min-max normalisation is applied first so no single stat dominates the comparison.",
    ),
    (
        "PCA — Principal Component Analysis",
        "A dimensionality reduction technique that projects the full 12-dimensional per-90 stat vector down to 2 dimensions for visualisation in the Recruitment player map.",
        "Players close together on the PCA map have similar overall statistical profiles. The axes don't have a direct interpretation — they're linear combinations of the original stats.",
    ),
]

for name, definition, why in metrics:
    st.markdown(f"""
<div class="metric-card">
  <div class="metric-name">{name}</div>
  <div class="metric-def">{definition}</div>
  <div class="metric-why">Why it matters: {why}</div>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# ── Data source ───────────────────────────────────────────
st.markdown("## Data Source")
st.markdown("""
All data comes from the **[StatsBomb Open Data](https://github.com/statsbomb/open-data)** repository,
accessed via the `statsbombpy` Python library. StatsBomb open data covers:

| Competition | Seasons available |
|---|---|
| La Liga | 2015/16 → 2020/21 |
| UEFA Champions League | 2017/18, 2018/19 |
| FIFA World Cup | 2018, 2022 |
| UEFA Euro | 2020, 2024 |

Match events are cached locally as Parquet files on first load, making subsequent analysis instant.
StatsBomb data is used under the [StatsBomb Open Data Licence](https://github.com/statsbomb/open-data/blob/master/LICENSE.pdf).
""")

st.markdown("---")

# ── Author ────────────────────────────────────────────────
st.markdown("## Author")
st.markdown("""
**Panos Penteskoufis** — Football Data Analyst

Built as a portfolio project demonstrating end-to-end football data analysis:
event data processing, tactical visualisation, player profiling, and recruitment tooling.
""")
