"""
Recruitment Tool — find players with similar statistical profiles.
"""

import sys
from pathlib import Path
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

st.set_page_config(
    page_title="Recruitment · Tactical Dashboard",
    page_icon="🔍",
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
      background: linear-gradient(135deg, #f59e0b 0%, #ef4444 100%);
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
from src.analysis.season import get_season_squads
from src.analysis.recruitment import (
    build_player_pool, find_similar_players,
    plot_similarity_bars, plot_recruitment_radar, plot_player_map,
)
from src.analysis.radar import PARAM_KEYS, PARAM_LABELS


# ── Header ───────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <div class="hero-title">🔍 Recruitment Tool</div>
  <div class="hero-sub">Find players with similar statistical profiles · per-90 normalised</div>
</div>
""", unsafe_allow_html=True)


# ── Sidebar ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("## Reference Player")

    comp_ref  = st.selectbox("Competition", list(COMPETITIONS.keys()), key="ref_comp")
    seas_ref  = st.selectbox("Season", list(COMPETITIONS[comp_ref]["seasons"].keys()), key="ref_seas")

    with st.spinner("Loading squads…"):
        try:
            squads_ref = get_season_squads(comp_ref, seas_ref)
        except Exception as e:
            st.error(f"Could not load squads: {e}")
            st.stop()

    teams_ref  = sorted(squads_ref.keys())
    team_ref   = st.selectbox("Team", teams_ref, key="ref_team")
    players_ref = squads_ref.get(team_ref, [])
    player_ref  = st.selectbox("Player", players_ref, key="ref_player")

    st.markdown("---")
    st.markdown("## Search Pool")
    st.caption("Which season to search for similar players in.")

    same_pool = st.checkbox("Same competition & season as reference", value=True)

    if same_pool:
        comp_pool = comp_ref
        seas_pool = seas_ref
    else:
        comp_pool = st.selectbox("Pool Competition", list(COMPETITIONS.keys()), key="pool_comp")
        seas_pool = st.selectbox("Pool Season",
                                 list(COMPETITIONS[comp_pool]["seasons"].keys()),
                                 key="pool_seas")

    st.markdown("---")
    st.markdown("## Filters")

    min_minutes    = st.slider("Min minutes in pool", 100, 1000, 300, step=50)
    n_results      = st.slider("Players to show", 3, 15, 8)
    excl_same_team = st.checkbox("Exclude same team", value=False)

    run = st.button("Find Similar Players", type="primary", use_container_width=True)

    st.markdown("---")
    st.markdown(
        '<div style="font-size:10px;color:#334155;">'
        'Data: StatsBomb Open Data<br>Built by Panos Penteskoufis</div>',
        unsafe_allow_html=True,
    )


# ── Main area ─────────────────────────────────────────────
if not run:
    st.info(
        "Select a **reference player** and a **search pool** in the sidebar, "
        "then click **Find Similar Players**."
    )
    st.stop()

st.markdown(f"### Finding players similar to **{player_ref}**")

# Build pool with progress
prog = st.progress(0, text="Building player pool…")

def _upd(frac):
    pct = int(frac * 100)
    prog.progress(pct, text=f"Building player pool… {pct}%")

try:
    pool = build_player_pool(comp_pool, seas_pool,
                             min_minutes=min_minutes,
                             progress_cb=_upd)
except Exception as e:
    prog.empty()
    st.error(f"Could not build player pool: {e}")
    st.stop()

prog.empty()

if pool.empty:
    st.warning("Player pool is empty — try lowering the minimum minutes threshold.")
    st.stop()

if player_ref not in pool.index:
    st.warning(
        f"**{player_ref}** does not appear in the pool "
        f"(may have played fewer than {min_minutes} minutes). "
        "Try lowering the minimum minutes threshold."
    )
    st.stop()

# Run similarity
try:
    similar = find_similar_players(
        player_ref, pool,
        n_results=n_results,
        exclude_same_team=excl_same_team,
    )
except Exception as e:
    st.error(f"Similarity error: {e}")
    st.stop()

# ── Reference player stats ───────────────────────────────
ref_row = pool.loc[player_ref]

st.markdown("#### Reference Player Profile")
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Apps (in pool)",  int(ref_row.get("matches_played", 0)))
c2.metric("Minutes",         f"{ref_row.get('total_minutes', 0):.0f}")
c3.metric("Goals p90",       ref_row.get("goals_p90", 0))
c4.metric("xG p90",          ref_row.get("xg_p90", 0))
c5.metric("Passes p90",      ref_row.get("passes_p90", 0))
c6.metric("Pass Acc %",      ref_row.get("pass_acc_pct", 0))

st.markdown("---")

# ── Similarity bars + Radar side by side ─────────────────
col_bars, col_radar = st.columns([1, 1])

safe_ref  = player_ref.replace(" ", "_")[:20]
pool_sfx  = f"{comp_pool}_{seas_pool}".replace("/", "_").replace(" ", "_")[:25]

with col_bars:
    st.markdown("#### Similarity Ranking")
    with st.spinner("Rendering similarity chart…"):
        try:
            bars_path = plot_similarity_bars(
                player_ref, similar,
                save_path=f"data/charts/recruit_bars_{safe_ref}_{pool_sfx}.png",
            )
            if bars_path:
                st.image(bars_path, use_container_width=True)
        except Exception as e:
            st.warning(f"Could not render bars: {e}")

with col_radar:
    st.markdown("#### Radar Comparison")
    st.caption("Reference (green) vs top 3 most similar")
    with st.spinner("Rendering radar…"):
        try:
            ref_stats = ref_row[PARAM_KEYS].to_dict()
            radar_path = plot_recruitment_radar(
                player_ref, ref_stats, similar, pool, n_overlay=3,
                save_path=f"data/charts/recruit_radar_{safe_ref}_{pool_sfx}.png",
            )
            if radar_path:
                st.image(radar_path, use_container_width=True)
        except Exception as e:
            st.warning(f"Could not render radar: {e}")

st.markdown("---")

# ── PCA player map ───────────────────────────────────────
st.markdown("#### Player Profile Map")
st.caption(
    "PCA projection of all players in the pool onto 2 dimensions. "
    "Players close together have similar statistical profiles."
)
with st.spinner("Rendering player map…"):
    try:
        map_path = plot_player_map(
            player_ref, pool, similar,
            save_path=f"data/charts/recruit_map_{safe_ref}_{pool_sfx}.png",
        )
        if map_path:
            st.image(map_path, use_container_width=True)
    except Exception as e:
        st.warning(f"Could not render player map: {e}")

st.markdown("---")

# ── Results table ─────────────────────────────────────────
st.markdown("#### Full Results Table")

display_cols = {
    "similarity_pct": "Similarity %",
    "team":           "Team",
    "matches_played": "Apps",
    "total_minutes":  "Minutes",
    "goals_p90":      "Goals p90",
    "shots_p90":      "Shots p90",
    "xg_p90":         "xG p90",
    "passes_p90":     "Passes p90",
    "pass_acc_pct":   "Pass Acc%",
    "prog_passes_p90":"Prog Pass p90",
    "pressures_p90":  "Press p90",
    "dribbles_p90":   "Drib p90",
    "tackles_p90":    "Tack p90",
}

table = similar.reset_index().rename(columns={"player": "Player"})
table = table.rename(columns={k: v for k, v in display_cols.items() if k in table.columns})
cols_order = ["Player"] + [v for k, v in display_cols.items() if v in table.columns]
table = table[[c for c in cols_order if c in table.columns]]

st.dataframe(
    table,
    use_container_width=True,
    hide_index=True,
    column_config={
        "Similarity %": st.column_config.ProgressColumn(
            "Similarity %", min_value=0, max_value=100, format="%.1f%%",
        ),
        "Minutes": st.column_config.NumberColumn(format="%d"),
    },
)
