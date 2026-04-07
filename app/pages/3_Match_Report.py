"""
Match Report — generate and download a PDF report for a single match.
"""

import sys
from pathlib import Path
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

st.set_page_config(
    page_title="Match Report · Tactical Dashboard",
    page_icon="📄",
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
</style>
""", unsafe_allow_html=True)

from src.data.loader import COMPETITIONS, get_available_matches, get_match_teams, get_match_events
from src.analysis.report import generate_match_report

# ── Header ───────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <div class="hero-title">📄 Match Report</div>
  <div class="hero-sub">Generate a 5-page PDF report for any match</div>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("## Match Selection")

    competition = st.selectbox("Competition", list(COMPETITIONS.keys()))
    seasons     = list(COMPETITIONS[competition]["seasons"].keys())
    season      = st.selectbox("Season", seasons)

    try:
        matches = get_available_matches(competition, season)
    except Exception as e:
        st.error(f"Could not load matches: {e}")
        st.stop()

    match_display = st.selectbox("Match", matches["display_name"].tolist())
    selected      = matches[matches["display_name"] == match_display].iloc[0]
    match_id      = int(selected["match_id"])

    min_passes = st.slider("Min passes for network", 1, 10, 3)

    generate = st.button("Generate PDF Report", type="primary", use_container_width=True)

    st.markdown("---")
    st.markdown(
        '<div style="font-size:10px;color:#334155;">'
        'Data: StatsBomb Open Data<br>Built by Panos Penteskoufis</div>',
        unsafe_allow_html=True,
    )

# ── Main area ─────────────────────────────────────────────
home_team = selected.get("home_team", "")
away_team = selected.get("away_team", "")
score     = f"{selected.get('home_score', '?')} – {selected.get('away_score', '?')}"

st.markdown(f"### {home_team}  {score}  {away_team}")
st.caption(f"{competition} · {season} · {selected.get('match_date', '')}")

st.markdown("""
**Report contents:**
- **Page 1** — Cover: scoreline, key stats (shots, xG, PPDA, pressing height, build-up)
- **Page 2** — Shooting & xG: shot map, cumulative xG timeline, xG vs goals comparison
- **Page 3** — Pressing: dual defensive heatmap, PPDA & pressing height bars
- **Page 4** — Passing networks: home & away side by side
- **Page 5** — Build-up: progressive actions map + build-up stats
""")

if not generate:
    st.info("Click **Generate PDF Report** in the sidebar to create the report.")
    st.stop()

# Generate
with st.spinner("Generating report — this may take 30–60 seconds on first run…"):
    try:
        report_path = generate_match_report(
            match_id,
            save_path=f"data/reports/match_report_{match_id}.pdf",
            min_passes=min_passes,
        )
    except Exception as e:
        st.error(f"Could not generate report: {e}")
        st.stop()

st.success("Report generated!")

# Download button
with open(report_path, "rb") as f:
    pdf_bytes = f.read()

safe_home = home_team.replace(" ", "_")[:15]
safe_away = away_team.replace(" ", "_")[:15]
filename  = f"report_{safe_home}_vs_{safe_away}.pdf"

st.download_button(
    label="⬇️ Download PDF Report",
    data=pdf_bytes,
    file_name=filename,
    mime="application/pdf",
    use_container_width=True,
)
