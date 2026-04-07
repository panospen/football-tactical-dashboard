"""
Shot & xG Analysis
Shot map, cumulative xG timeline, xG vs goals comparison, shot zone heatmap.
"""

import logging
from pathlib import Path
from typing import Optional, Dict, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from mplsoccer import Pitch, VerticalPitch

from src.data.loader import extract_locations, get_match_teams
from src.viz.theme import *

logger = logging.getLogger(__name__)

_CMAP = CMAP_HEAT  # imported from theme via *


# ── Helpers ───────────────────────────────────────────────

def _outcome_name(val) -> str:
    """Normalize shot_outcome which may be a str, dict, or NaN."""
    if isinstance(val, dict):
        return val.get("name", "")
    try:
        if pd.isna(val):
            return ""
    except Exception:
        pass
    return str(val)


def _get_shots(events: pd.DataFrame) -> pd.DataFrame:
    """Return shots with normalized outcome and xG columns."""
    shots = extract_locations(events[events["type"] == "Shot"].copy())
    shots = shots.dropna(subset=["loc_x", "loc_y"])

    # Normalize outcome
    if "shot_outcome" in shots.columns:
        shots["outcome"] = shots["shot_outcome"].apply(_outcome_name)
    else:
        shots["outcome"] = "Unknown"

    # xG column
    xg_col = next(
        (c for c in shots.columns if "xg" in c.lower() and "shot" in c.lower()),
        None,
    )
    shots["xg"] = shots[xg_col].fillna(0.05) if xg_col else 0.05

    return shots


# ── Analytics ─────────────────────────────────────────────

def get_shot_stats(events: pd.DataFrame) -> Dict[str, Dict]:
    """Return shot/xG summary for both teams."""
    home_team, away_team = get_match_teams(events)
    shots = _get_shots(events)
    result = {}

    for team in [home_team, away_team]:
        ts = shots[shots["team"] == team]
        goals = ts[ts["outcome"] == "Goal"]
        on_target = ts[ts["outcome"].isin(["Goal", "Saved"])]
        result[team] = {
            "shots": len(ts),
            "goals": len(goals),
            "on_target": len(on_target),
            "xg": round(ts["xg"].sum(), 2),
            "xg_per_shot": round(ts["xg"].mean(), 3) if len(ts) > 0 else 0.0,
        }
    return result


# ── Plotting ──────────────────────────────────────────────

def plot_shot_map(
    events: pd.DataFrame,
    save_path: Optional[str] = None,
) -> Optional[str]:
    """Side-by-side shot maps for both teams. Goals = stars, size ∝ xG."""
    home_team, away_team = get_match_teams(events)
    shots = _get_shots(events)

    fig, axes = plt.subplots(1, 2, figsize=(24, 10))
    fig.patch.set_facecolor(BG_DARK)

    for col_idx, (team, color) in enumerate([
        (home_team, ACCENT_GREEN),
        (away_team, ACCENT_RED),
    ]):
        ax = axes[col_idx]
        pitch = make_pitch()
        pitch.draw(ax=ax)

        ts = shots[shots["team"] == team]
        if ts.empty:
            ax.text(60, 40, "No shots", ha="center", fontsize=14, color=TEXT_MUTED)
        else:
            goals     = ts[ts["outcome"] == "Goal"]
            on_target = ts[ts["outcome"].isin(["Saved"])]
            blocked   = ts[ts["outcome"].isin(["Blocked"])]
            off_target = ts[ts["outcome"].isin(["Off T", "Wayward", "Post", "Unknown"])]

            def _draw(subset, marker, edge, alpha, zorder):
                if subset.empty:
                    return
                sizes = (subset["xg"] * 600 + 40).clip(40, 700)
                pitch.scatter(
                    subset["loc_x"], subset["loc_y"],
                    ax=ax, s=sizes, c=color, edgecolors=edge,
                    linewidths=1.2, alpha=alpha, zorder=zorder, marker=marker,
                )

            _draw(off_target, "x", "none",    0.45, 3)
            _draw(blocked,    "D", TEXT_DARK,  0.55, 3)
            _draw(on_target,  "o", "white",    0.75, 4)

            # Goal stars — glow effect
            if not goals.empty:
                g_sizes = (goals["xg"] * 900 + 200).clip(200, 1100)
                for gf, ga in [(2.8, 0.06), (1.8, 0.14)]:
                    ax.scatter(goals["loc_x"], goals["loc_y"],
                               s=g_sizes * gf, c=ACCENT_GOLD,
                               alpha=ga, zorder=4, linewidths=0)
                pitch.scatter(goals["loc_x"], goals["loc_y"],
                              ax=ax, s=g_sizes, c=ACCENT_GOLD, marker="*",
                              edgecolors="white", linewidth=0.8,
                              alpha=1.0, zorder=5)
                import matplotlib.patheffects as pe
                for _, row in goals.iterrows():
                    txt = ax.text(row["loc_x"] + 1.2, row["loc_y"] + 2.5,
                                  f"xG {row['xg']:.2f}", fontsize=6.5,
                                  color=ACCENT_GOLD, fontweight="bold", zorder=6)
                    txt.set_path_effects([pe.withStroke(linewidth=2, foreground=BG_DARK)])

        stats = get_shot_stats(events).get(team, {})
        ax.set_title(
            f"{team}\n"
            f"Shots: {stats.get('shots', 0)}   Goals: {stats.get('goals', 0)}"
            f"   On target: {stats.get('on_target', 0)}   xG: {stats.get('xg', 0):.2f}",
            fontsize=13, color=color, fontweight="bold", pad=10,
        )

    fig.suptitle(f"{home_team} vs {away_team} — Shot Map",
                 fontsize=FONT_TITLE, color=TEXT_PRIMARY, fontweight="bold", y=0.99)
    fig.text(0.5, 0.01,
             "★ = Goal   ○ = Saved   ◆ = Blocked   × = Off-target   Size = xG",
             ha="center", fontsize=FONT_SMALL, color=TEXT_DARK)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    if save_path is None:
        save_path = "data/charts/shot_map.png"

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BG_DARK)
    plt.close(fig)
    logger.info(f"Shot map saved: {save_path}")
    return save_path


def plot_xg_timeline(
    events: pd.DataFrame,
    save_path: Optional[str] = None,
) -> Optional[str]:
    """Cumulative xG line chart, minute by minute, for both teams."""
    home_team, away_team = get_match_teams(events)
    shots = _get_shots(events)

    fig, ax = plt.subplots(figsize=(14, 6))
    fig.patch.set_facecolor(BG_DARK)
    ax.set_facecolor(BG_PITCH)

    max_minute = int(events["minute"].max()) if "minute" in events.columns else 90

    for team, color, label in [
        (home_team, ACCENT_GREEN, home_team),
        (away_team, ACCENT_RED, away_team),
    ]:
        ts = shots[shots["team"] == team].copy()
        ts = ts.sort_values("minute")

        if ts.empty:
            mins, cumxg = [0, max_minute], [0, 0]
        else:
            mins = [0] + ts["minute"].tolist() + [max_minute]
            cumxg = [0] + ts["xg"].cumsum().tolist()
            cumxg.append(cumxg[-1])

        ax.step(mins, cumxg, where="post", color=color, linewidth=2.5,
                label=f"{label} (xG: {ts['xg'].sum():.2f})", zorder=3)
        ax.fill_between(mins, cumxg, step="post", color=color, alpha=0.12)

        # Goal markers on the line
        goals = ts[ts["outcome"] == "Goal"]
        for _, g in goals.iterrows():
            cum_at = ts[ts["minute"] <= g["minute"]]["xg"].sum()
            ax.scatter(g["minute"], cum_at, s=120, c=color, marker="*",
                       edgecolors="white", linewidth=0.8, zorder=5)

    # Half-time
    ax.axvline(x=45, color=TEXT_DARK, linewidth=1, linestyle="--", alpha=0.6)
    ax.text(45.5, ax.get_ylim()[1] * 0.95, "HT", color=TEXT_DARK, fontsize=FONT_SMALL)

    ax.set_xlabel("Minute", color=TEXT_SECONDARY, fontsize=FONT_LABEL)
    ax.set_ylabel("Cumulative xG", color=TEXT_SECONDARY, fontsize=FONT_LABEL)
    ax.tick_params(colors=TEXT_MUTED)
    for spine in ax.spines.values():
        spine.set_color(LINE_GRID)
    ax.set_xlim(0, max_minute + 2)
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=FONT_LABEL, facecolor=BG_CARD, edgecolor=LINE_PITCH,
              labelcolor=TEXT_PRIMARY)
    ax.yaxis.grid(True, color=LINE_GRID, linewidth=0.7, alpha=0.6)

    fig.text(0.5, 0.97, "Cumulative xG Timeline",
             ha="center", fontsize=FONT_TITLE, fontweight="bold", color=TEXT_PRIMARY)
    fig.text(0.5, 0.93, "★ = Goal",
             ha="center", fontsize=FONT_SUBTITLE, color=TEXT_MUTED)

    plt.tight_layout(rect=[0, 0, 1, 0.91])

    if save_path is None:
        save_path = "data/charts/xg_timeline.png"

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BG_DARK)
    plt.close(fig)
    logger.info(f"xG timeline saved: {save_path}")
    return save_path


def plot_xg_comparison(
    events: pd.DataFrame,
    save_path: Optional[str] = None,
) -> Optional[str]:
    """Grouped bar chart: xG vs actual goals for each team."""
    home_team, away_team = get_match_teams(events)
    stats = get_shot_stats(events)

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor(BG_DARK)
    ax.set_facecolor(BG_PITCH)

    teams = [home_team, away_team]
    xg_vals  = [stats.get(t, {}).get("xg", 0) for t in teams]
    goal_vals = [stats.get(t, {}).get("goals", 0) for t in teams]

    # Horizontal grouped bars — easier to read at a glance
    y = np.arange(len(teams))
    h = 0.32

    bars_xg   = ax.barh(y + h / 2, xg_vals,   height=h, label="xG",    color=ACCENT_BLUE,  alpha=0.88, edgecolor="none")
    bars_goal = ax.barh(y - h / 2, goal_vals,  height=h, label="Goals", color=ACCENT_GREEN, alpha=0.88, edgecolor="none")

    for bar, val in zip(bars_xg, xg_vals):
        ax.text(val + 0.03, bar.get_y() + bar.get_height() / 2,
                f"{val:.2f}", va="center", fontsize=FONT_LABEL,
                color=TEXT_PRIMARY, fontweight="bold")
    for bar, val in zip(bars_goal, goal_vals):
        ax.text(val + 0.03, bar.get_y() + bar.get_height() / 2,
                str(int(val)), va="center", fontsize=FONT_LABEL,
                color=TEXT_PRIMARY, fontweight="bold")

    # Shot counts inside the bars
    for i, team in enumerate(teams):
        n = stats.get(team, {}).get("shots", 0)
        ax.text(0.05, i, f"{n} shots", va="center", fontsize=FONT_SMALL,
                color=TEXT_MUTED, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels([t.split()[-1] for t in teams], fontsize=FONT_LABEL, color=TEXT_PRIMARY)
    axis_style(ax, grid_axis="x")
    ax.spines["left"].set_visible(False)
    ax.legend(fontsize=FONT_LABEL, facecolor=BG_CARD, edgecolor=LINE_GRID,
              labelcolor=TEXT_PRIMARY)

    fig.text(0.5, 0.97, "xG vs Actual Goals",
             ha="center", fontsize=FONT_TITLE, fontweight="bold", color=TEXT_PRIMARY)
    fig.text(0.5, 0.93, "Blue = xG (expected)   Green = Actual goals",
             ha="center", fontsize=FONT_SUBTITLE, color=TEXT_MUTED)

    plt.tight_layout(rect=[0, 0, 1, 0.91])

    if save_path is None:
        save_path = "data/charts/xg_comparison.png"

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BG_DARK)
    plt.close(fig)
    logger.info(f"xG comparison saved: {save_path}")
    return save_path


def plot_shot_zones(
    events: pd.DataFrame,
    team: str,
    color: str = ACCENT_ORANGE,
    save_path: Optional[str] = None,
) -> Optional[str]:
    """Shot location heatmap (bin statistic) for one team."""
    shots = _get_shots(events)
    ts = shots[shots["team"] == team]

    pitch = make_pitch()
    fig, ax = pitch.draw(figsize=(12, 8))
    fig.patch.set_facecolor(BG_DARK)

    if ts.empty:
        ax.text(60, 40, "No shots", ha="center", fontsize=14, color=TEXT_MUTED)
    else:
        try:
            bs = pitch.bin_statistic(ts["loc_x"], ts["loc_y"],
                                     statistic="count", bins=(10, 7))
            pitch.heatmap(bs, ax=ax, cmap=_CMAP, edgecolors="none", alpha=0.8)
        except Exception:
            pass

        # Overlay individual shots
        goals = ts[ts["outcome"] == "Goal"]
        others = ts[ts["outcome"] != "Goal"]
        if not others.empty:
            pitch.scatter(others["loc_x"], others["loc_y"], ax=ax,
                          s=(others["xg"] * 500 + 30).clip(30, 600),
                          c=color, alpha=0.65, zorder=4)
        if not goals.empty:
            pitch.scatter(goals["loc_x"], goals["loc_y"], ax=ax,
                          s=(goals["xg"] * 600 + 80).clip(80, 700),
                          c=ACCENT_GREEN, marker="*", edgecolors="white",
                          linewidth=0.8, zorder=5)

    stats = get_shot_stats(events).get(team, {})
    fig.text(0.5, 0.96, f"Shot Zones — {team}",
             ha="center", fontsize=FONT_TITLE, fontweight="bold", color=TEXT_PRIMARY)
    fig.text(
        0.5, 0.92,
        f"Shots: {stats.get('shots', 0)}   On target: {stats.get('on_target', 0)}"
        f"   Goals: {stats.get('goals', 0)}   xG: {stats.get('xg', 0):.2f}",
        ha="center", fontsize=FONT_SUBTITLE, color=TEXT_MUTED,
    )

    if save_path is None:
        safe = team.replace(" ", "_")[:20]
        save_path = f"data/charts/shot_zones_{safe}.png"

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BG_DARK)
    plt.close(fig)
    logger.info(f"Shot zones saved: {save_path}")
    return save_path
