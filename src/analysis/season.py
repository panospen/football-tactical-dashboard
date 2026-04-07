"""
Season Aggregation
Multi-match per-90 stats for a player across a full competition season.
"""

import logging
from pathlib import Path
from typing import Optional, Dict, List, Callable

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from mplsoccer import Radar

from src.data.loader import (
    COMPETITIONS, get_available_matches, get_match_events, extract_locations,
)
from src.viz.theme import (
    BG_DARK, BG_PITCH, BG_CARD,
    TEXT_PRIMARY, TEXT_SECONDARY, TEXT_MUTED, TEXT_DARK,
    LINE_GRID, LINE_PITCH,
    ACCENT_GREEN, ACCENT_RED, ACCENT_CYAN, ACCENT_ORANGE, ACCENT_BLUE, ACCENT_GOLD,
    FONT_TITLE, FONT_SUBTITLE, FONT_LABEL, FONT_SMALL,
    axis_style,
)
from src.analysis.radar import PARAM_KEYS, PARAM_LABELS, get_minutes_played

logger = logging.getLogger(__name__)

LINEUP_CACHE = Path("data/cache/lineups")
LINEUP_CACHE.mkdir(parents=True, exist_ok=True)

# Fixed upper bounds for season-level per-90 stats.
# These represent elite-end values so the radar shows relative standing.
SEASON_BOUNDS_LOW = [0.0,  0.0,  0.0,  0.00, 0.0,  50.0, 0.0,  0.0,  0.0,  0.0,  0.0,  0.0]
SEASON_BOUNDS_HIGH= [1.2,  8.0,  1.0,  0.25, 120., 100., 15.0, 5.0,  70.0, 6.0,  35.0, 6.0]


# ── Squad / player discovery ──────────────────────────────

def get_season_squads(competition: str, season: str) -> Dict[str, List[str]]:
    """
    Return {team: [player, ...]} for every team in the season.
    Uses StatsBomb lineups (lightweight) with parquet caching.
    """
    from statsbombpy import sb

    cache_key = f"{competition}_{season}".replace("/", "_").replace(" ", "_")
    cache_file = LINEUP_CACHE / f"squads_{cache_key}.parquet"

    if cache_file.exists():
        df = pd.read_parquet(cache_file)
        return df.groupby("team")["player"].apply(sorted).apply(list).to_dict()

    matches = get_available_matches(competition, season)
    rows = []

    for _, row in matches.iterrows():
        match_id = int(row["match_id"])
        try:
            lineups = sb.lineups(match_id=match_id)
            for team, lineup_df in lineups.items():
                for player in lineup_df["player_name"].dropna().unique():
                    rows.append({"team": team, "player": player})
        except Exception as exc:
            logger.warning(f"Could not load lineups for match {match_id}: {exc}")

    if rows:
        df = pd.DataFrame(rows).drop_duplicates()
        df.to_parquet(cache_file, index=False)
        return df.groupby("team")["player"].apply(sorted).apply(list).to_dict()

    return {}


# ── Raw stat extraction per match ─────────────────────────

def _extract_raw_stats(events: pd.DataFrame, player: str) -> Optional[Dict]:
    """
    Extract raw (non-normalised) counts for a player from one match's events.
    Returns None if the player didn't appear.
    """
    ev = extract_locations(events[events["player"] == player].copy())
    if ev.empty:
        return None

    minutes = get_minutes_played(events, player)
    if minutes < 5:
        return None

    # Goals & shots
    shots_ev = ev[ev["type"] == "Shot"]
    goals = 0
    if "shot_outcome" in shots_ev.columns:
        goals = int(shots_ev["shot_outcome"].apply(
            lambda v: v.get("name", str(v)) if isinstance(v, dict) else str(v)
        ).eq("Goal").sum())
    shots = len(shots_ev)

    # xG
    xg_col = next((c for c in ev.columns if "xg" in c.lower() and "shot" in c.lower()), None)
    xg_total = float(ev[xg_col].fillna(0).sum()) if xg_col else shots * 0.05

    # Passes
    passes_ev = ev[ev["type"] == "Pass"]
    n_passes = len(passes_ev)
    if "pass_outcome" in passes_ev.columns:
        completed = passes_ev[passes_ev["pass_outcome"].isna()]
    else:
        completed = passes_ev
    n_completed = len(completed)

    # Progressive passes
    prog_pass = 0
    if not completed.empty and "pass_end_x" in completed.columns:
        prog_pass = int((
            (completed["pass_end_x"] - completed["loc_x"] >= 10) &
            (completed["pass_end_x"] > 40)
        ).sum())

    # Key passes
    key_pass_cols = [c for c in ev.columns if "key_pass" in c.lower() or "shot_assist" in c.lower()]
    key_passes = int(ev[key_pass_cols[0]].notna().sum()) if key_pass_cols else 0

    # Carries
    carries = int((ev["type"] == "Carry").sum())

    # Dribbles (completed)
    dribbles_ev = ev[ev["type"] == "Dribble"]
    if "dribble_outcome" in dribbles_ev.columns:
        dribbles = int(dribbles_ev["dribble_outcome"].apply(
            lambda v: v.get("name", str(v)) if isinstance(v, dict) else str(v)
        ).eq("Complete").sum())
    else:
        dribbles = len(dribbles_ev)

    pressures = int((ev["type"] == "Pressure").sum())
    tackles   = int((ev["type"] == "Tackle").sum())

    return {
        "minutes":      minutes,
        "goals":        goals,
        "shots":        shots,
        "xg":           xg_total,
        "passes":       n_passes,
        "completed_passes": n_completed,
        "prog_passes":  prog_pass,
        "key_passes":   key_passes,
        "carries":      carries,
        "dribbles":     dribbles,
        "pressures":    pressures,
        "tackles":      tackles,
    }


# ── Season aggregation ────────────────────────────────────

def get_player_season_stats(
    player: str,
    competition: str,
    season: str,
    min_minutes_per_match: float = 10.0,
    progress_cb: Optional[Callable[[float], None]] = None,
) -> Dict:
    """
    Load all matches for the season, extract raw stats where the player appeared,
    then aggregate into season per-90 totals.

    progress_cb: optional callable(fraction 0→1) for Streamlit progress bar.
    """
    matches = get_available_matches(competition, season)
    match_ids = matches["match_id"].tolist()
    n = len(match_ids)

    per_match_rows = []

    for i, mid in enumerate(match_ids):
        if progress_cb:
            progress_cb(i / n)
        try:
            ev = get_match_events(int(mid))
            raw = _extract_raw_stats(ev, player)
            if raw is None or raw["minutes"] < min_minutes_per_match:
                continue

            # Match metadata
            meta = matches[matches["match_id"] == mid].iloc[0]
            raw["match_id"]   = int(mid)
            raw["match_date"] = str(meta.get("match_date", ""))
            raw["opponent"]   = (
                meta["away_team"] if player in
                ev[ev["team"] == meta["home_team"]]["player"].values
                else meta["home_team"]
            )
            raw["result"] = f"{meta.get('home_score', '?')}–{meta.get('away_score', '?')}"
            per_match_rows.append(raw)
        except Exception as exc:
            logger.warning(f"Could not process match {mid}: {exc}")

    if progress_cb:
        progress_cb(1.0)

    if not per_match_rows:
        return {"matches_played": 0, "total_minutes": 0.0, "per_match": pd.DataFrame(), "season_per90": {}}

    df = pd.DataFrame(per_match_rows).sort_values("match_date")

    # Aggregate raw totals
    total_minutes = df["minutes"].sum()
    scale = 90.0 / max(total_minutes, 1.0)

    totals_raw = {k: df[k].sum() for k in [
        "goals", "shots", "xg", "passes", "completed_passes",
        "prog_passes", "key_passes", "carries", "dribbles", "pressures", "tackles",
    ]}

    pass_acc = round(totals_raw["completed_passes"] / totals_raw["passes"] * 100, 1) \
        if totals_raw["passes"] > 0 else 0.0
    xg_per_shot = round(totals_raw["xg"] / totals_raw["shots"], 3) \
        if totals_raw["shots"] > 0 else 0.0

    season_per90 = {
        "goals_p90":        round(totals_raw["goals"]       * scale, 2),
        "shots_p90":        round(totals_raw["shots"]       * scale, 2),
        "xg_p90":           round(totals_raw["xg"]          * scale, 2),
        "xg_per_shot":      xg_per_shot,
        "passes_p90":       round(totals_raw["passes"]      * scale, 1),
        "pass_acc_pct":     pass_acc,
        "prog_passes_p90":  round(totals_raw["prog_passes"] * scale, 2),
        "key_passes_p90":   round(totals_raw["key_passes"]  * scale, 2),
        "carries_p90":      round(totals_raw["carries"]     * scale, 1),
        "dribbles_p90":     round(totals_raw["dribbles"]    * scale, 2),
        "pressures_p90":    round(totals_raw["pressures"]   * scale, 1),
        "tackles_p90":      round(totals_raw["tackles"]     * scale, 2),
        # season totals (raw)
        "total_goals":      int(totals_raw["goals"]),
        "total_xg":         round(totals_raw["xg"], 2),
        "total_minutes":    round(total_minutes, 0),
        "matches_played":   len(df),
    }

    return {
        "matches_played": len(df),
        "total_minutes":  round(total_minutes, 1),
        "per_match":      df,
        "season_per90":   season_per90,
    }


# ── Season radar ──────────────────────────────────────────

def plot_season_radar(
    player: str,
    season_per90: Dict,
    competition: str,
    season: str,
    color: str = ACCENT_GREEN,
    save_path: Optional[str] = None,
) -> Optional[str]:
    """Radar using fixed elite-level bounds for season-long context."""
    values = [float(season_per90.get(k, 0.0)) for k in PARAM_KEYS]
    # Clip to bounds
    values = [max(lo, min(hi, v)) for lo, hi, v in
              zip(SEASON_BOUNDS_LOW, SEASON_BOUNDS_HIGH, values)]

    radar = Radar(
        PARAM_LABELS,
        SEASON_BOUNDS_LOW,
        SEASON_BOUNDS_HIGH,
        num_rings=4,
        ring_width=1,
        center_circle_radius=1,
    )

    fig, ax = radar.setup_axis(figsize=(8, 8), facecolor=BG_DARK)
    fig.patch.set_facecolor(BG_DARK)

    radar.draw_circles(ax=ax, facecolor=BG_PITCH, edgecolor=LINE_GRID, lw=0.8, alpha=0.5)

    _, _, vertices = radar.draw_radar(
        values, ax=ax,
        kwargs_radar={"facecolor": color, "alpha": 0.28},
        kwargs_rings={"facecolor": "none", "alpha": 0.0},
    )
    radar.draw_radar_solid(values, ax=ax,
        kwargs={"color": color, "linewidth": 2.2, "alpha": 0.9, "zorder": 4})
    ax.scatter(vertices[:, 0], vertices[:, 1], s=28, c=color,
               zorder=5, edgecolors="white", linewidths=0.6)

    radar.draw_range_labels(ax=ax, fontsize=6.5, color=TEXT_MUTED, zorder=2)
    radar.draw_param_labels(ax=ax, fontsize=FONT_SMALL, color=TEXT_PRIMARY, fontweight="bold")

    short = _short_name(player)
    mins  = season_per90.get("total_minutes", 0)
    apps  = season_per90.get("matches_played", 0)

    fig.text(0.5, 0.97, short,
             ha="center", fontsize=FONT_TITLE, fontweight="bold", color=color)
    fig.text(0.5, 0.935,
             f"{competition} {season}  ·  {apps} apps  ·  {mins:.0f} min  ·  per-90 normalised",
             ha="center", fontsize=FONT_SUBTITLE, color=TEXT_MUTED)

    if save_path is None:
        safe = player.replace(" ", "_")[:25]
        save_path = f"data/charts/season_radar_{safe}.png"

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight", pad_inches=0.3, facecolor=BG_DARK)
    plt.close(fig)
    logger.info(f"Season radar saved: {save_path}")
    return save_path


# ── Season trend chart ────────────────────────────────────

def plot_season_trend(
    player: str,
    per_match: pd.DataFrame,
    save_path: Optional[str] = None,
) -> Optional[str]:
    """
    4-panel trend chart: Goals, xG p90, Pass Acc %, and Pressures p90
    plotted match-by-match with a rolling average.
    """
    if per_match.empty:
        return None

    df = per_match.copy().reset_index(drop=True)
    scale = 90.0 / df["minutes"].clip(lower=1)

    df["goals_p90"]     = df["goals"]     * scale
    df["xg_p90"]        = df["xg"]        * scale
    df["pass_acc_pct"]  = (df["completed_passes"] / df["passes"].clip(lower=1) * 100).round(1)
    df["pressures_p90"] = df["pressures"] * scale

    panels = [
        ("goals_p90",    "Goals p90",       ACCENT_GREEN),
        ("xg_p90",       "xG p90",          ACCENT_CYAN),
        ("pass_acc_pct", "Pass Accuracy %", ACCENT_ORANGE),
        ("pressures_p90","Pressures p90",   ACCENT_RED),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(16, 9))
    fig.patch.set_facecolor(BG_DARK)
    axes = axes.flatten()
    x = np.arange(len(df))
    labels = [f"M{i+1}" for i in x]

    for ax, (col, title, color) in zip(axes, panels):
        ax.set_facecolor(BG_PITCH)
        vals = df[col].values.astype(float)

        # Bar per match
        ax.bar(x, vals, color=color, alpha=0.45, width=0.6, zorder=2)

        # Rolling avg (3 matches)
        if len(vals) >= 3:
            roll = pd.Series(vals).rolling(3, min_periods=1).mean().values
            ax.plot(x, roll, color=color, linewidth=2.2, zorder=3, alpha=0.9)
            ax.fill_between(x, roll, color=color, alpha=0.10, zorder=1)

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=5.5, color=TEXT_MUTED, rotation=45)
        ax.set_title(title, fontsize=FONT_LABEL, color=color, fontweight="bold", pad=6)
        axis_style(ax, grid_axis="y")
        ax.set_xlim(-0.6, len(df) - 0.4)
        ax.set_ylim(bottom=0)

        # Season avg line
        avg = float(np.mean(vals))
        ax.axhline(avg, color="white", linewidth=1.0, linestyle="--", alpha=0.35)
        ax.text(len(df) - 0.4, avg, f" avg {avg:.2f}",
                va="center", fontsize=5.5, color=TEXT_MUTED)

    short = _short_name(player)
    fig.suptitle(f"Season Trend — {short}",
                 fontsize=FONT_TITLE, color=TEXT_PRIMARY, fontweight="bold", y=1.01)
    fig.text(0.5, 0.985, "Bars = per match  ·  Line = 3-match rolling average",
             ha="center", fontsize=FONT_SUBTITLE, color=TEXT_MUTED)
    plt.tight_layout()

    if save_path is None:
        safe = player.replace(" ", "_")[:25]
        save_path = f"data/charts/season_trend_{safe}.png"

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BG_DARK)
    plt.close(fig)
    logger.info(f"Season trend saved: {save_path}")
    return save_path


# ── Helper ────────────────────────────────────────────────

def _short_name(player: str) -> str:
    parts = player.split()
    if len(parts) >= 2 and parts[-1].lower() == "cuccittini":
        return "Messi"
    return parts[-1] if parts else player
