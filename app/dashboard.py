"""
Football Tactical Analysis Dashboard
Interactive match analysis with StatsBomb open data.
"""

import logging
import sys
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))
logging.basicConfig(level=logging.INFO)

# ── Page config (must come first) ───────────────────────
st.set_page_config(
    page_title="Tactical Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Dark theme CSS ───────────────────────────────────────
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
      font-family: 'Inter', sans-serif; font-size: 28px; font-weight: 700;
      background: linear-gradient(135deg, #00f5a0 0%, #00d9f5 100%);
      -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  }
  .hero-sub { color: #5a6a8a; font-size: 14px; }

  .stat-card {
      background: rgba(255,255,255,0.02); border: 1px solid rgba(255,255,255,0.05);
      border-radius: 10px; padding: 16px; text-align: center;
  }
  .stat-num {
      font-size: 24px; font-weight: 700;
      background: linear-gradient(135deg, #00f5a0, #00d9f5);
      -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  }
  .stat-lbl { font-size: 10px; color: #475569; letter-spacing: 0.1em; text-transform: uppercase; }

  .section-header {
      font-family: 'Inter', sans-serif; font-size: 10px; color: #475569;
      letter-spacing: 0.12em; text-transform: uppercase; margin: 20px 0 8px 0;
  }
</style>
""", unsafe_allow_html=True)

# ── Analysis imports ─────────────────────────────────────
from src.data.loader import COMPETITIONS, get_available_matches, get_match_events, get_match_teams
from src.analysis.passing_network import (
    plot_passing_network, build_passing_network, get_network_stats,
)
from src.analysis.pressing import (
    compute_ppda, compute_pressing_height, compute_counter_pressing,
    plot_dual_pressing, plot_ppda_bars,
)
from src.analysis.buildup import (
    get_buildup_stats, plot_progressive_map,
    plot_buildup_origins, plot_possession_chains,
)
from src.analysis.shooting import (
    get_shot_stats, plot_shot_map, plot_xg_timeline,
    plot_xg_comparison, plot_shot_zones,
)
from src.analysis.player_roles import (
    get_players_by_team, get_player_stats,
    plot_player_touchmap, plot_player_territory, plot_player_action_zones,
)
from src.analysis.radar import (
    get_player_per90, plot_player_radar, plot_comparison_radar,
    PARAM_LABELS, PARAM_KEYS,
)
from src.viz.theme import ACCENT_GREEN, ACCENT_RED


# ══════════════════════════════════════════════════════════
# Utility
# ══════════════════════════════════════════════════════════

def _safe(path: Optional[str], label: str = "") -> None:
    """Display a chart image with a graceful fallback on error."""
    if not path:
        st.info(f"No data available{': ' + label if label else ''}.")
        return
    try:
        st.image(path, use_container_width=True)
    except Exception as exc:
        st.warning(f"⚠️ Could not display chart{': ' + label if label else ''}. ({exc})")


def _sfx(period: str) -> str:
    """Short filename suffix for the period."""
    return period.replace(" ", "_").lower()


# ══════════════════════════════════════════════════════════
# Cached event loader
# ══════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False)
def _events(match_id: int, period: str) -> pd.DataFrame:
    """Load and optionally filter events by half. Cached per (match_id, period)."""
    ev = get_match_events(match_id)
    if period == "1st Half":
        return ev[ev["period"] == 1].copy()
    if period == "2nd Half":
        return ev[ev["period"] == 2].copy()
    return ev.copy()


# ══════════════════════════════════════════════════════════
# Cached stat functions
# ══════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False)
def _pressing_metrics(match_id: int, period: str, team: str) -> dict:
    ev = _events(match_id, period)
    return {
        "ppda":    compute_ppda(ev, team),
        "height":  compute_pressing_height(ev, team),
        "counter": compute_counter_pressing(ev, team),
    }

@st.cache_data(show_spinner=False)
def _buildup_stats(match_id: int, period: str, team: str) -> dict:
    return get_buildup_stats(_events(match_id, period), team)

@st.cache_data(show_spinner=False)
def _shot_stats(match_id: int, period: str) -> dict:
    return get_shot_stats(_events(match_id, period))

@st.cache_data(show_spinner=False)
def _players_by_team(match_id: int, period: str) -> dict:
    return get_players_by_team(_events(match_id, period))

@st.cache_data(show_spinner=False)
def _player_stats(match_id: int, period: str, player: str) -> dict:
    return get_player_stats(_events(match_id, period), player)

@st.cache_data(show_spinner=False)
def _network_stats(match_id: int, period: str, team: str, min_passes: int) -> dict:
    _, _, G = build_passing_network(_events(match_id, period), team, min_passes)
    return get_network_stats(G)


# ══════════════════════════════════════════════════════════
# Cached chart wrappers — Tab 1: Passing Network
# ══════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False)
def _chart_passing_network(match_id: int, period: str, team: str, min_passes: int) -> Optional[str]:
    ev = _events(match_id, period)
    safe_team = team.replace(" ", "_")[:20]
    sp = f"data/charts/passnet_{match_id}_{_sfx(period)}_{safe_team}_mp{min_passes}.png"
    return plot_passing_network(ev, team, min_passes=min_passes,
                                title=f"Passing Network — {team}", save_path=sp)


# ══════════════════════════════════════════════════════════
# Cached chart wrappers — Tab 2: Pressing
# ══════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False)
def _chart_dual_pressing(match_id: int, period: str) -> Optional[str]:
    sp = f"data/charts/pressing_dual_{match_id}_{_sfx(period)}.png"
    return plot_dual_pressing(_events(match_id, period), save_path=sp)

@st.cache_data(show_spinner=False)
def _chart_ppda_bars(match_id: int, period: str) -> Optional[str]:
    sp = f"data/charts/pressing_bars_{match_id}_{_sfx(period)}.png"
    return plot_ppda_bars(_events(match_id, period), save_path=sp)


# ══════════════════════════════════════════════════════════
# Cached chart wrappers — Tab 3: Build-up
# ══════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False)
def _chart_prog_map(match_id: int, period: str, team: str, color: str) -> Optional[str]:
    safe_team = team.replace(" ", "_")[:20]
    sp = f"data/charts/buildup_prog_{match_id}_{_sfx(period)}_{safe_team}.png"
    return plot_progressive_map(_events(match_id, period), team, color=color, save_path=sp)

@st.cache_data(show_spinner=False)
def _chart_buildup_origins(match_id: int, period: str, team: str, color: str) -> Optional[str]:
    safe_team = team.replace(" ", "_")[:20]
    sp = f"data/charts/buildup_origins_{match_id}_{_sfx(period)}_{safe_team}.png"
    return plot_buildup_origins(_events(match_id, period), team, color=color, save_path=sp)

@st.cache_data(show_spinner=False)
def _chart_chains(match_id: int, period: str, team: str, color: str) -> Optional[str]:
    safe_team = team.replace(" ", "_")[:20]
    sp = f"data/charts/buildup_chains_{match_id}_{_sfx(period)}_{safe_team}.png"
    return plot_possession_chains(_events(match_id, period), team, color=color, save_path=sp)


# ══════════════════════════════════════════════════════════
# Cached chart wrappers — Tab 4: Shots & xG
# ══════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False)
def _chart_shot_map(match_id: int, period: str) -> Optional[str]:
    sp = f"data/charts/shot_map_{match_id}_{_sfx(period)}.png"
    return plot_shot_map(_events(match_id, period), save_path=sp)

@st.cache_data(show_spinner=False)
def _chart_xg_timeline(match_id: int, period: str) -> Optional[str]:
    sp = f"data/charts/xg_timeline_{match_id}_{_sfx(period)}.png"
    return plot_xg_timeline(_events(match_id, period), save_path=sp)

@st.cache_data(show_spinner=False)
def _chart_xg_comparison(match_id: int, period: str) -> Optional[str]:
    sp = f"data/charts/xg_comparison_{match_id}_{_sfx(period)}.png"
    return plot_xg_comparison(_events(match_id, period), save_path=sp)

@st.cache_data(show_spinner=False)
def _chart_shot_zones(match_id: int, period: str, team: str, color: str) -> Optional[str]:
    safe_team = team.replace(" ", "_")[:20]
    sp = f"data/charts/shot_zones_{match_id}_{_sfx(period)}_{safe_team}.png"
    return plot_shot_zones(_events(match_id, period), team, color=color, save_path=sp)


# ══════════════════════════════════════════════════════════
# Cached chart wrappers — Tab 5: Player Roles
# ══════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False)
def _chart_touchmap(match_id: int, period: str, player: str) -> Optional[str]:
    safe_p = player.replace(" ", "_")[:25]
    sp = f"data/charts/player_touch_{match_id}_{_sfx(period)}_{safe_p}.png"
    return plot_player_touchmap(_events(match_id, period), player, save_path=sp)

@st.cache_data(show_spinner=False)
def _chart_territory(match_id: int, period: str, player: str) -> Optional[str]:
    safe_p = player.replace(" ", "_")[:25]
    sp = f"data/charts/player_territory_{match_id}_{_sfx(period)}_{safe_p}.png"
    return plot_player_territory(_events(match_id, period), player, save_path=sp)

@st.cache_data(show_spinner=False)
def _chart_action_zones(match_id: int, period: str, player: str) -> Optional[str]:
    safe_p = player.replace(" ", "_")[:25]
    sp = f"data/charts/player_actions_{match_id}_{_sfx(period)}_{safe_p}.png"
    return plot_player_action_zones(_events(match_id, period), player, save_path=sp)


# ══════════════════════════════════════════════════════════
# Cached chart wrappers — Tab 6: Player Radar
# ══════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False)
def _player_per90(match_id: int, period: str, player: str) -> dict:
    return get_player_per90(_events(match_id, period), player)

@st.cache_data(show_spinner=False)
def _chart_radar(match_id: int, period: str, player: str) -> Optional[str]:
    safe_p = player.replace(" ", "_")[:25]
    sp = f"data/charts/radar_{match_id}_{_sfx(period)}_{safe_p}.png"
    return plot_player_radar(_events(match_id, period), player, save_path=sp)

@st.cache_data(show_spinner=False)
def _chart_radar_compare(match_id: int, period: str, p1: str, p2: str) -> Optional[str]:
    s1 = p1.replace(" ", "_")[:15]
    s2 = p2.replace(" ", "_")[:15]
    sp = f"data/charts/radar_compare_{match_id}_{_sfx(period)}_{s1}_vs_{s2}.png"
    return plot_comparison_radar(_events(match_id, period), p1, p2, save_path=sp)


# ══════════════════════════════════════════════════════════
# Page header
# ══════════════════════════════════════════════════════════

st.markdown("""
<div class="hero">
  <div class="hero-title">📊 Football Tactical Dashboard</div>
  <div class="hero-sub">Interactive match analysis · StatsBomb open data</div>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
# Sidebar
# ══════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## Match Selection")

    competition = st.selectbox("Competition", list(COMPETITIONS.keys()), index=0)
    seasons = list(COMPETITIONS[competition]["seasons"].keys())
    season = st.selectbox("Season", seasons, index=0)

    try:
        matches = get_available_matches(competition, season)
        match_display = st.selectbox("Match", matches["display_name"].tolist(), index=0)
        selected = matches[matches["display_name"] == match_display].iloc[0]
        match_id = int(selected["match_id"])

        st.markdown(f"""
        <div class="stat-card">
          <div class="stat-num">{selected['home_score']} – {selected['away_score']}</div>
          <div class="stat-lbl">{selected['home_team']} vs {selected['away_team']}</div>
        </div>""", unsafe_allow_html=True)
    except Exception as e:
        st.error(f"Could not load matches: {e}")
        st.stop()

    st.markdown('<div class="section-header">Analysis Options</div>', unsafe_allow_html=True)

    min_passes = st.slider("Min passes for network", 1, 10, 3)

    period = st.radio(
        "Period",
        options=["Full Match", "1st Half", "2nd Half"],
        index=0,
        horizontal=True,
        key="period_filter",
    )

    st.markdown("---")
    st.markdown(
        '<div style="font-size:10px;color:#334155;">'
        'Data: StatsBomb Open Data<br>Built by Panos Penteskoufis</div>',
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════
# Load full match data (always full — period filter is applied inside wrappers)
# ══════════════════════════════════════════════════════════

with st.spinner("Loading match events…"):
    events_full = get_match_events(match_id)
    home_team, away_team = get_match_teams(events_full)

period_label = "" if period == "Full Match" else f" · {period}"
st.success(f"**{home_team} vs {away_team}**{period_label} · {len(_events(match_id, period))} events")


# ══════════════════════════════════════════════════════════
# Tabs
# ══════════════════════════════════════════════════════════

tab0, tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📋 Overview",
    "🔗 Passing Network",
    "🏃 Pressing",
    "⚡ Build-up",
    "🎯 Shots & xG",
    "👤 Player Roles",
    "📡 Player Radar",
])


# ── Tab 0 · Overview ────────────────────────────────────
with tab0:
    # ── Match header ─────────────────────────────────────
    ss   = _shot_stats(match_id, period)
    hs   = ss.get(home_team, {})
    as_  = ss.get(away_team, {})
    hpm  = _pressing_metrics(match_id, period, home_team)
    apm  = _pressing_metrics(match_id, period, away_team)
    hbu  = _buildup_stats(match_id, period, home_team)
    abu  = _buildup_stats(match_id, period, away_team)

    home_goals = hs.get("goals", 0)
    away_goals = as_.get("goals", 0)
    home_xg    = round(float(hs.get("xg", 0)), 2)
    away_xg    = round(float(as_.get("xg", 0)), 2)

    st.markdown(f"""
    <div style="text-align:center; padding: 24px 0 8px;">
      <div style="font-size:13px; color:#475569; letter-spacing:0.12em; text-transform:uppercase; margin-bottom:8px;">
        {period}
      </div>
      <div style="display:flex; justify-content:center; align-items:center; gap:32px;">
        <div style="text-align:right;">
          <div style="font-size:22px; font-weight:700; color:#00f5a0;">{home_team}</div>
          <div style="font-size:11px; color:#475569;">xG {home_xg:.2f}</div>
        </div>
        <div style="font-size:56px; font-weight:800; color:#ffffff; letter-spacing:8px; line-height:1;">
          {home_goals} – {away_goals}
        </div>
        <div style="text-align:left;">
          <div style="font-size:22px; font-weight:700; color:#ef4444;">{away_team}</div>
          <div style="font-size:11px; color:#475569;">xG {away_xg:.2f}</div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # ── Key metrics grid ─────────────────────────────────
    st.markdown('<div style="font-size:10px;color:#475569;letter-spacing:.12em;text-transform:uppercase;margin-bottom:8px;">Key Statistics</div>', unsafe_allow_html=True)

    def _comparison_row(label, home_val, away_val, higher_is_better=True, fmt=None):
        """Render a metric comparison row with progress bars."""
        h = float(home_val) if home_val is not None else 0.0
        a = float(away_val) if away_val is not None else 0.0
        total = h + a if (h + a) > 0 else 1.0
        h_pct = int(h / total * 100)
        a_pct = 100 - h_pct

        h_str = fmt(h) if fmt else str(home_val)
        a_str = fmt(a) if fmt else str(away_val)

        if higher_is_better:
            h_color = "#00f5a0" if h >= a else "#475569"
            a_color = "#ef4444" if a > h  else "#475569"
        else:
            h_color = "#00f5a0" if h <= a else "#475569"
            a_color = "#ef4444" if a < h  else "#475569"

        st.markdown(f"""
        <div style="margin-bottom:10px;">
          <div style="display:flex;justify-content:space-between;margin-bottom:3px;">
            <span style="font-weight:700;color:{h_color};font-size:14px;">{h_str}</span>
            <span style="font-size:11px;color:#94a3b8;letter-spacing:.08em;">{label}</span>
            <span style="font-weight:700;color:{a_color};font-size:14px;">{a_str}</span>
          </div>
          <div style="display:flex;height:5px;border-radius:3px;overflow:hidden;background:#1e2d42;">
            <div style="width:{h_pct}%;background:#00f5a0;opacity:0.8;"></div>
            <div style="width:{a_pct}%;background:#ef4444;opacity:0.8;"></div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    col_stats, col_chart = st.columns([1, 2])

    with col_stats:
        _comparison_row("Shots",             hs.get("shots", 0),         as_.get("shots", 0))
        _comparison_row("Shots on Target",   hs.get("on_target", 0),     as_.get("on_target", 0))
        _comparison_row("xG",                home_xg,                    away_xg,    fmt=lambda v: f"{v:.2f}")
        _comparison_row("xG per Shot",       hs.get("xg_per_shot", 0),   as_.get("xg_per_shot", 0), fmt=lambda v: f"{v:.3f}")
        _comparison_row("Progressive Passes", hbu.get("prog_passes", 0),  abu.get("prog_passes", 0))
        _comparison_row("Prog Carries",      hbu.get("prog_carries", 0), abu.get("prog_carries", 0))
        _comparison_row("Final 3rd Passes",  hbu.get("final_third_passes", 0), abu.get("final_third_passes", 0))
        _comparison_row("PPDA",              hpm["ppda"]["ppda"],        apm["ppda"]["ppda"],  higher_is_better=False, fmt=lambda v: f"{v:.1f}")

    with col_chart:
        with st.spinner("xG timeline…"):
            _safe(_chart_xg_timeline(match_id, period))

    st.markdown("---")

    # ── Bottom row: shot zones + pressing bars ────────────
    col_l, col_r = st.columns(2)
    with col_l:
        with st.spinner("Shot map…"):
            _safe(_chart_shot_map(match_id, period))
    with col_r:
        with st.spinner("Pressing bars…"):
            _safe(_chart_ppda_bars(match_id, period))


# ── Tab 1 · Passing Network ──────────────────────────────
with tab1:
    st.markdown("### Passing Networks")
    col1, col2 = st.columns(2)

    for col, team in [(col1, home_team), (col2, away_team)]:
        with col:
            st.markdown(f"**{team}**")
            with st.spinner(f"Building network — {team}…"):
                path = _chart_passing_network(match_id, period, team, min_passes)
            _safe(path, team)

            ns = _network_stats(match_id, period, team, min_passes)
            if ns.get("most_central"):
                st.info(f"🎯 Most central: **{ns['most_central'].split()[-1]}**")
            if ns.get("most_distributed"):
                st.info(f"📤 Most passes: **{ns['most_distributed'].split()[-1]}**")


# ── Tab 2 · Pressing ────────────────────────────────────
with tab2:
    st.markdown("### Pressing Analysis")

    hm = _pressing_metrics(match_id, period, home_team)
    am = _pressing_metrics(match_id, period, away_team)

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric(f"{home_team.split()[-1]} PPDA",    hm["ppda"]["ppda"],
              help="Lower = more intense pressing")
    c2.metric(f"{away_team.split()[-1]} PPDA",    am["ppda"]["ppda"],
              help="Lower = more intense pressing")
    c3.metric(f"{home_team.split()[-1]} Style",   hm["height"]["style"],
              help="Pressing style derived from average height of defensive actions: Low / Mid / High block")
    c4.metric(f"{away_team.split()[-1]} Style",   am["height"]["style"],
              help="Pressing style derived from average height of defensive actions: Low / Mid / High block")
    c5.metric(f"{home_team.split()[-1]} C-Press", hm["counter"]["counter_press_recoveries"],
              help="Ball recoveries within 5 s of losing the ball")
    c6.metric(f"{away_team.split()[-1]} C-Press", am["counter"]["counter_press_recoveries"],
              help="Ball recoveries within 5 s of losing the ball")

    st.markdown("---")

    with st.spinner("Rendering pressing heatmaps…"):
        _safe(_chart_dual_pressing(match_id, period))

    with st.spinner("Rendering PPDA comparison…"):
        _safe(_chart_ppda_bars(match_id, period))


# ── Tab 3 · Build-up ────────────────────────────────────
with tab3:
    st.markdown("### Build-up Patterns")

    team_choice = st.radio(
        "Team", [home_team, away_team], horizontal=True, key="bu_team",
    )
    bu_color = ACCENT_GREEN if team_choice == home_team else ACCENT_RED

    bs = _buildup_stats(match_id, period, team_choice)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Progressive Passes",  bs["prog_passes"],
              help="Completed passes that move the ball ≥10m closer to goal and past the 40m line")
    c2.metric("Progressive Carries", bs["prog_carries"],
              help="Carries that advance the ball ≥10m toward goal")
    c3.metric("Into Final Third",    bs["final_third_passes"],
              help="Completed passes that enter the attacking third of the pitch")
    c4.metric("Total Passes",        bs["total_passes"])

    st.markdown("---")

    col_a, col_b = st.columns(2)
    with col_a:
        with st.spinner("Progressive map…"):
            _safe(_chart_prog_map(match_id, period, team_choice, bu_color))
    with col_b:
        with st.spinner("Build-up origins…"):
            _safe(_chart_buildup_origins(match_id, period, team_choice, bu_color))

    with st.spinner("Possession chains…"):
        _safe(_chart_chains(match_id, period, team_choice, bu_color))



# ── Tab 4 · Shots & xG ──────────────────────────────────
with tab4:
    st.markdown("### Shot & xG Analysis")

    ss = _shot_stats(match_id, period)
    hs = ss.get(home_team, {})
    as_ = ss.get(away_team, {})

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric(f"{home_team.split()[-1]} Shots",  hs.get("shots", 0))
    c2.metric(f"{away_team.split()[-1]} Shots",  as_.get("shots", 0))
    c3.metric(f"{home_team.split()[-1]} xG",     round(float(hs.get("xg", 0)), 2),
              help="Expected Goals — sum of shot quality probabilities. A measure of chance quality, not just quantity.")
    c4.metric(f"{away_team.split()[-1]} xG",     round(float(as_.get("xg", 0)), 2),
              help="Expected Goals — sum of shot quality probabilities. A measure of chance quality, not just quantity.")
    c5.metric(f"{home_team.split()[-1]} Goals",  hs.get("goals", 0))
    c6.metric(f"{away_team.split()[-1]} Goals",  as_.get("goals", 0))

    st.markdown("---")

    with st.spinner("Rendering shot map…"):
        _safe(_chart_shot_map(match_id, period))

    col_a, col_b = st.columns(2)
    with col_a:
        with st.spinner("xG timeline…"):
            _safe(_chart_xg_timeline(match_id, period))
    with col_b:
        with st.spinner("xG comparison…"):
            _safe(_chart_xg_comparison(match_id, period))

    st.markdown("#### Shot Zone Heatmaps")
    col_c, col_d = st.columns(2)
    with col_c:
        with st.spinner(f"{home_team} shot zones…"):
            _safe(_chart_shot_zones(match_id, period, home_team, ACCENT_GREEN))
    with col_d:
        with st.spinner(f"{away_team} shot zones…"):
            _safe(_chart_shot_zones(match_id, period, away_team, ACCENT_RED))


# ── Tab 5 · Player Roles ────────────────────────────────
with tab5:
    st.markdown("### Player Roles & Touch Maps")

    players_by_team = _players_by_team(match_id, period)
    compare_mode = st.checkbox("Compare two players", key="pr_compare")

    # ── Compare mode ────────────────────────────────────
    if compare_mode:
        col_sel_l, col_sel_r = st.columns(2)
        with col_sel_l:
            team_a = st.selectbox("Team (A)", [home_team, away_team], key="pr_team_a")
            player_a = st.selectbox(
                "Player (A)", players_by_team.get(team_a, []), key="pr_player_a",
            )
        with col_sel_r:
            team_b = st.selectbox("Team (B)", [home_team, away_team],
                                  index=1, key="pr_team_b")
            player_b = st.selectbox(
                "Player (B)", players_by_team.get(team_b, []), key="pr_player_b",
            )

        if player_a and player_b:
            # Stats comparison table
            sta = _player_stats(match_id, period, player_a)
            stb = _player_stats(match_id, period, player_b)

            keys   = ["total_touches", "passes", "pass_accuracy", "shots", "dribbles", "pressures"]
            labels = ["Touches", "Passes", "Pass Acc %", "Shots", "Dribbles", "Pressures"]

            def _fmt(v):
                if v is None:
                    return "—"
                if isinstance(v, float):
                    return f"{v:.1f}"
                return str(v)

            cmp_df = pd.DataFrame({
                "Stat":               labels,
                player_a[:22]:        [_fmt(sta.get(k)) for k in keys],
                player_b[:22]:        [_fmt(stb.get(k)) for k in keys],
            })
            st.dataframe(cmp_df, use_container_width=True, hide_index=True)

            st.markdown("---")

            # Side-by-side touch maps
            st.markdown("#### Touch Maps")
            col_a, col_b = st.columns(2)
            with col_a:
                with st.spinner(f"Touch map — {player_a}…"):
                    _safe(_chart_touchmap(match_id, period, player_a), player_a)
            with col_b:
                with st.spinner(f"Touch map — {player_b}…"):
                    _safe(_chart_touchmap(match_id, period, player_b), player_b)

            # Side-by-side territory maps
            st.markdown("#### Territory Coverage")
            col_c, col_d = st.columns(2)
            with col_c:
                with st.spinner(f"Territory — {player_a}…"):
                    _safe(_chart_territory(match_id, period, player_a), player_a)
            with col_d:
                with st.spinner(f"Territory — {player_b}…"):
                    _safe(_chart_territory(match_id, period, player_b), player_b)

    # ── Single-player mode ───────────────────────────────
    else:
        col_s1, col_s2 = st.columns([1, 3])
        with col_s1:
            team_sel = st.selectbox("Team", [home_team, away_team], key="pr_team")
        team_players = players_by_team.get(team_sel, [])
        with col_s2:
            player_sel = st.selectbox("Player", team_players, key="pr_player")

        if player_sel:
            ps = _player_stats(match_id, period, player_sel)

            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Touches",       ps["total_touches"],
                      help="All on-ball actions: passes, carries, shots, dribbles, etc.")
            c2.metric("Passes",        ps["passes"])
            c3.metric("Pass Acc %",
                      f"{ps['pass_accuracy']:.1f}" if ps["pass_accuracy"] else "—",
                      help="Percentage of attempted passes that were completed")
            c4.metric("Shots",         ps["shots"])
            c5.metric("Pressures",     ps["pressures"],
                      help="Number of times the player applied pressure to an opponent in possession")

            st.markdown("---")

            col_a, col_b = st.columns(2)
            with col_a:
                with st.spinner(f"Touch map — {player_sel}…"):
                    _safe(_chart_touchmap(match_id, period, player_sel))
            with col_b:
                with st.spinner(f"Territory — {player_sel}…"):
                    _safe(_chart_territory(match_id, period, player_sel))

            with st.spinner(f"Action zones — {player_sel}…"):
                _safe(_chart_action_zones(match_id, period, player_sel))


# ── Tab 6 · Player Radar ─────────────────────────────────
with tab6:
    st.markdown("### Player Radar — Per-90 Profile")
    st.caption(
        "Stats are per-90 minutes, bounded by the range of all players in this match. "
        "Larger area = better relative to this match."
    )

    players_by_team_r = _players_by_team(match_id, period)
    compare_radar = st.checkbox("Compare two players", key="radar_compare")

    if compare_radar:
        col_r1, col_r2 = st.columns(2)
        with col_r1:
            team_r1 = st.selectbox("Team (A)", [home_team, away_team], key="radar_team_a")
            player_r1 = st.selectbox(
                "Player (A)", players_by_team_r.get(team_r1, []), key="radar_player_a",
            )
        with col_r2:
            team_r2 = st.selectbox("Team (B)", [home_team, away_team],
                                   index=1, key="radar_team_b")
            player_r2 = st.selectbox(
                "Player (B)", players_by_team_r.get(team_r2, []), key="radar_player_b",
            )

        if player_r1 and player_r2:
            # Per-90 comparison table
            s1 = _player_per90(match_id, period, player_r1)
            s2 = _player_per90(match_id, period, player_r2)

            rows = []
            for key, label in zip(PARAM_KEYS, PARAM_LABELS):
                rows.append({
                    "Stat":        label,
                    player_r1[:22]: s1.get(key, 0),
                    player_r2[:22]: s2.get(key, 0),
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            st.markdown("---")
            with st.spinner("Generating comparison radar…"):
                _safe(_chart_radar_compare(match_id, period, player_r1, player_r2))

    else:
        col_rs1, col_rs2 = st.columns([1, 3])
        with col_rs1:
            team_rs = st.selectbox("Team", [home_team, away_team], key="radar_team")
        with col_rs2:
            player_rs = st.selectbox(
                "Player", players_by_team_r.get(team_rs, []), key="radar_player",
            )

        if player_rs:
            p90 = _player_per90(match_id, period, player_rs)

            c1, c2, c3, c4, c5, c6 = st.columns(6)
            c1.metric("Minutes",    f"{p90['minutes']:.0f}",
                      help="Estimated minutes played, derived from substitution events")
            c2.metric("Goals p90",  p90["goals_p90"],
                      help="Goals scored per 90 minutes played")
            c3.metric("xG p90",     p90["xg_p90"],
                      help="Expected Goals per 90 minutes — measures consistent chance creation/conversion")
            c4.metric("Passes p90", p90["passes_p90"],
                      help="Total passes attempted per 90 minutes")
            c5.metric("Press p90",  p90["pressures_p90"],
                      help="Pressures applied per 90 minutes — indicator of defensive work rate")
            c6.metric("Pass Acc %", p90["pass_acc_pct"],
                      help="Percentage of passes completed successfully")

            st.markdown("---")
            with st.spinner("Generating radar…"):
                _safe(_chart_radar(match_id, period, player_rs))
