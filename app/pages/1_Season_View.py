"""
Season View — per-player aggregated stats across a full competition season.
"""

import sys
from pathlib import Path
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

st.set_page_config(
    page_title="Season View · Tactical Dashboard",
    page_icon="📅",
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
      background: linear-gradient(135deg, #00f5a0 0%, #00d9f5 100%);
      -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  }
  .hero-sub { color: #5a6a8a; font-size: 13px; }
  .section-header {
      font-size: 10px; color: #475569;
      letter-spacing: 0.12em; text-transform: uppercase; margin: 20px 0 8px 0;
  }
</style>
""", unsafe_allow_html=True)

from src.data.loader import COMPETITIONS
from src.analysis.season import (
    get_season_squads, get_player_season_stats,
    plot_season_radar, plot_season_trend,
)
from src.viz.theme import ACCENT_GREEN, ACCENT_RED, ACCENT_CYAN


# ── Header ───────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <div class="hero-title">📅 Season View</div>
  <div class="hero-sub">Per-90 aggregated stats · full competition season</div>
</div>
""", unsafe_allow_html=True)


# ── Sidebar ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("## Season Selection")

    competition = st.selectbox("Competition", list(COMPETITIONS.keys()))
    seasons = list(COMPETITIONS[competition]["seasons"].keys())
    season = st.selectbox("Season", seasons)

    st.markdown('<div class="section-header">Squad</div>', unsafe_allow_html=True)

    with st.spinner("Loading squad list…"):
        try:
            squads = get_season_squads(competition, season)
        except Exception as e:
            st.error(f"Could not load squads: {e}")
            st.stop()

    teams = sorted(squads.keys())
    if not teams:
        st.warning("No squad data found.")
        st.stop()

    team_sel = st.selectbox("Team", teams)
    players  = squads.get(team_sel, [])

    if not players:
        st.warning("No players found for this team.")
        st.stop()

    player_sel = st.selectbox("Player", players)

    analyze = st.button("Analyze Season", type="primary", use_container_width=True)

    st.markdown("---")
    st.markdown(
        '<div style="font-size:10px;color:#334155;">'
        'Data: StatsBomb Open Data<br>Built by Panos Penteskoufis</div>',
        unsafe_allow_html=True,
    )


# ── Main area ─────────────────────────────────────────────
if not analyze:
    st.info("Select a competition, season, team, and player in the sidebar, then click **Analyze Season**.")
    st.stop()

# Load with progress bar
st.markdown(f"### {player_sel} · {competition} {season}")

progress_bar = st.progress(0, text="Loading match data…")

def _update_progress(frac: float):
    pct = int(frac * 100)
    progress_bar.progress(pct, text=f"Loading match data… {pct}%")

try:
    result = get_player_season_stats(
        player_sel, competition, season,
        progress_cb=_update_progress,
    )
except Exception as e:
    progress_bar.empty()
    st.error(f"Error loading season data: {e}")
    st.stop()

progress_bar.empty()

if result["matches_played"] == 0:
    st.warning(f"No appearances found for **{player_sel}** in {competition} {season}.")
    st.stop()

s90   = result["season_per90"]
df_pm = result["per_match"]

# ── Summary metrics ──────────────────────────────────────
st.markdown("#### Season Summary")
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Appearances",  s90["matches_played"])
c2.metric("Minutes",      f"{s90['total_minutes']:.0f}")
c3.metric("Goals",        s90["total_goals"])
c4.metric("xG",           s90["total_xg"])
c5.metric("Goals p90",    s90["goals_p90"])
c6.metric("xG p90",       s90["xg_p90"])

c7, c8, c9, c10, c11, c12 = st.columns(6)
c7.metric("Passes p90",      s90["passes_p90"])
c8.metric("Pass Acc %",      s90["pass_acc_pct"])
c9.metric("Prog Passes p90", s90["prog_passes_p90"])
c10.metric("Pressures p90",  s90["pressures_p90"])
c11.metric("Dribbles p90",   s90["dribbles_p90"])
c12.metric("Tackles p90",    s90["tackles_p90"])

st.markdown("---")

# ── Radar + Trend side by side ───────────────────────────
col_radar, col_trend = st.columns([1, 2])

with col_radar:
    st.markdown("#### Season Radar")
    st.caption("Fixed elite-level bounds — shows how the player compares to world-class standards.")

    safe_p = player_sel.replace(" ", "_")[:25]
    comp_s = competition.replace(" ", "_")[:15]
    radar_path = f"data/charts/season_radar_{comp_s}_{season.replace('/','_')}_{safe_p}.png"

    with st.spinner("Rendering radar…"):
        try:
            path = plot_season_radar(
                player_sel, s90, competition, season,
                color=ACCENT_GREEN,
                save_path=radar_path,
            )
            if path:
                st.image(path, use_container_width=True)
        except Exception as e:
            st.warning(f"Could not render radar: {e}")

with col_trend:
    st.markdown("#### Match-by-Match Trend")
    st.caption("Bars = per-match value  ·  Line = 3-match rolling average  ·  Dashed = season mean")

    trend_path = f"data/charts/season_trend_{comp_s}_{season.replace('/','_')}_{safe_p}.png"

    with st.spinner("Rendering trend chart…"):
        try:
            path = plot_season_trend(player_sel, df_pm, save_path=trend_path)
            if path:
                st.image(path, use_container_width=True)
        except Exception as e:
            st.warning(f"Could not render trend: {e}")

st.markdown("---")

# ── Per-match table ──────────────────────────────────────
st.markdown("#### Match Log")

display_cols = {
    "match_date": "Date",
    "opponent":   "Opponent",
    "result":     "Result",
    "minutes":    "Mins",
    "goals":      "G",
    "shots":      "Sh",
    "xg":         "xG",
    "passes":     "Pass",
    "prog_passes":"Prog Pass",
    "key_passes": "Key Pass",
    "pressures":  "Press",
    "tackles":    "Tack",
    "dribbles":   "Drib",
}

table = df_pm[[c for c in display_cols if c in df_pm.columns]].copy()
table = table.rename(columns={k: v for k, v in display_cols.items() if k in table.columns})
if "xG" in table.columns:
    table["xG"] = table["xG"].round(2)

st.dataframe(
    table,
    use_container_width=True,
    hide_index=True,
    column_config={
        "Date":    st.column_config.TextColumn(width="small"),
        "Mins":    st.column_config.NumberColumn(format="%d"),
        "xG":      st.column_config.NumberColumn(format="%.2f"),
    },
)
