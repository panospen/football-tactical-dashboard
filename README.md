# Football Tactical Dashboard

A full-stack football data analysis platform built on **StatsBomb open data**. Covers every phase of the game — from single-match tactical breakdowns to full-season player profiling, recruitment similarity search, and automated PDF match reports.

Built as a portfolio project demonstrating the end-to-end workflow of a professional football data analyst.

---

## Screenshots

### Match Analysis

![Match Overview](assets/screenshots/overview.png)
*Overview tab — scoreline, side-by-side stat comparison bars, cumulative xG timeline*

![Passing Networks](assets/screenshots/passing_network.png)
*Passing Networks — player connection graphs for both teams*

![Pressing Analysis](assets/screenshots/pressing.png)
*Pressing — defensive action heatmaps, PPDA, pressing style*

![Build-up Patterns](assets/screenshots/buildup.png)
*Build-up — progressive actions map and possession chain analysis*

![Shots & xG](assets/screenshots/shots_xg.png)
*Shots & xG — shot map with xG sizing, cumulative timeline*

![Player Roles](assets/screenshots/player_roles.png)
*Player Roles — touch heatmap and territory coverage*

![Player Radar](assets/screenshots/player_radar.png)
*Player Radar — per-90 normalised profile*

### Season View

![Season View](assets/screenshots/season_view.png)
*Season summary — 35 appearances, 3148 minutes, key per-90 stats*

![Season Radar & Trend](assets/screenshots/season_radar_trend.png)
*Season radar (elite-level bounds) and match-by-match trend chart*

![Season Match Log](assets/screenshots/season_match_log.png)
*Season match log — per-match stats table across all appearances*

---

## Features

### Match Analysis — 7 tabs

| Tab | What it shows |
|-----|--------------|
| **Overview** | Scoreline, side-by-side stat comparison bars, xG timeline, shot map |
| **Passing Network** | Node-link graph of player connections, most central & most active passer |
| **Pressing** | Defensive action heatmaps, PPDA, pressing height, counter-press recoveries |
| **Build-up** | Progressive pass/carry maps, possession chains, final-third entries |
| **Shots & xG** | Shot map (size = xG), cumulative xG timeline, shot zone breakdown |
| **Player Roles** | Touch heatmap, territory convex hull, action-type zone map |
| **Player Radar** | Per-90 normalised radar; comparison overlay for two players |

All tabs support **period filtering** (Full Match / 1st Half / 2nd Half).

### Season View
- Per-90 stats aggregated across a full competition season (computed correctly from season totals)
- Season radar using fixed elite-level bounds
- Match-by-match trend chart with 3-match rolling average
- Full appearance log with goals, xG, passing, and defensive stats

### Recruitment Tool
- Cosine similarity on a 12-dimension per-90 stat vector to find similar players
- Cross-competition search (e.g. find La Liga equivalents of a Champions League player)
- Similarity bar chart, recruitment radar overlay, and PCA player map
- Player pool cached per season — builds once, queries instantly

### Match Report (PDF)
- One-click 5-page A4 landscape PDF with dark theme
- Cover, shot map, pressing heatmap, passing networks, build-up maps
- All charts generated fresh and embedded automatically

---

## Tech Stack

| Library | Purpose |
|---------|---------|
| `statsbombpy` | StatsBomb open data access |
| `pandas` / `numpy` | Data processing and aggregation |
| `mplsoccer` | Pitch drawing, radar charts |
| `matplotlib` | All visualisations |
| `scipy` | Convex hull (player territory) |
| `networkx` | Passing network graph analysis |
| `fpdf2` | PDF report generation |
| `streamlit` | Web application framework |

---

## Installation

```bash
git clone https://github.com/panospen/football-tactical-dashboard
cd football-tactical-dashboard

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

## Running

```bash
streamlit run app/dashboard.py
```

Open [http://localhost:8501](http://localhost:8501). The sidebar shows all pages:
**Match Analysis · Season View · Recruitment · Match Report · About**

---

## Data & Caching

All StatsBomb data is fetched via `statsbombpy` on first load and cached locally as Parquet files in `data/cache/`. Subsequent loads are instant. The recruitment player pool is cached per competition/season — first build takes ~2 minutes for a full La Liga season, then loads in under a second.

**Competitions included:**

| Competition | Seasons |
|-------------|---------|
| La Liga | 2015/16 → 2020/21 |
| Champions League | 2017/18, 2018/19 |
| FIFA World Cup | 2018, 2022 |
| UEFA Euro | 2020, 2024 |

---

## Project Structure

```
football-tactical-dashboard/
├── app/
│   ├── dashboard.py              # Main match analysis app
│   └── pages/
│       ├── 1_Season_View.py      # Season aggregation
│       ├── 2_Recruitment.py      # Player similarity / recruitment
│       ├── 3_Match_Report.py     # PDF report generator
│       └── 4_About.py            # Methodology & glossary
├── src/
│   ├── analysis/
│   │   ├── passing_network.py
│   │   ├── pressing.py
│   │   ├── buildup.py
│   │   ├── shooting.py
│   │   ├── player_roles.py
│   │   ├── radar.py              # Per-90 radar charts
│   │   ├── season.py             # Season aggregation
│   │   ├── recruitment.py        # Similarity search & PCA map
│   │   └── report.py             # PDF generation
│   ├── data/
│   │   └── loader.py             # StatsBomb loading & Parquet caching
│   └── viz/
│       └── theme.py              # Shared colour palette & chart helpers
├── data/
│   ├── cache/                    # Parquet event cache (auto-created)
│   └── reports/                  # Generated PDF reports (auto-created)
└── requirements.txt
```

---

## Key Metrics Explained

| Metric | Definition |
|--------|-----------|
| **xG** | Expected Goals — shot probability based on location, body part, and assist type |
| **PPDA** | Passes Allowed Per Defensive Action — lower = more intense pressing |
| **Progressive Pass** | Completed pass moving the ball ≥10m closer to goal, ending past the 40m line |
| **Pressing Height** | Average x-coordinate of defensive actions — higher = pressing further up the pitch |
| **Per-90** | Stats per 90 minutes played — makes players with different playing time comparable |
| **Cosine Similarity** | Similarity between two min-max normalised per-90 stat vectors (0–100%) |

Full methodology is available in the **About** page within the app.

---

## Author

**Panos Penteskoufis**

Data: [StatsBomb Open Data](https://github.com/statsbomb/open-data) — used under the StatsBomb Open Data Licence.
