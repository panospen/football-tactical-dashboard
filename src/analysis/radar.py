"""
Player Radar / Pizza Charts
Per-90 normalised stat profiles for outfield players.
"""

import logging
from pathlib import Path
from typing import Optional, Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from mplsoccer import Radar

from src.data.loader import extract_locations, get_match_teams
from src.viz.theme import (
    BG_DARK, BG_PITCH, BG_CARD,
    TEXT_PRIMARY, TEXT_SECONDARY, TEXT_MUTED, TEXT_DARK,
    LINE_GRID, LINE_PITCH,
    ACCENT_GREEN, ACCENT_RED, ACCENT_CYAN, ACCENT_ORANGE, ACCENT_BLUE,
    FONT_TITLE, FONT_SUBTITLE, FONT_LABEL, FONT_SMALL,
)

logger = logging.getLogger(__name__)

# ── Stat definitions ──────────────────────────────────────
# Each entry: (column_key, display_label, higher_is_better)
# Grouped by category for the radar layout order.

RADAR_PARAMS: List[Tuple[str, str]] = [
    # Attacking
    ("goals_p90",          "Goals"),
    ("shots_p90",          "Shots"),
    ("xg_p90",             "xG"),
    ("xg_per_shot",        "xG/Shot"),
    # Passing
    ("passes_p90",         "Passes"),
    ("pass_acc_pct",       "Pass Acc%"),
    ("prog_passes_p90",    "Prog Passes"),
    ("key_passes_p90",     "Key Passes"),
    # Carrying / dribbling
    ("carries_p90",        "Carries"),
    ("dribbles_p90",       "Dribbles"),
    # Defending
    ("pressures_p90",      "Pressures"),
    ("tackles_p90",        "Tackles"),
]

PARAM_LABELS = [label for _, label in RADAR_PARAMS]
PARAM_KEYS   = [key   for key, _   in RADAR_PARAMS]


# ── Minutes played estimation ─────────────────────────────

def get_minutes_played(events: pd.DataFrame, player: str) -> float:
    """
    Estimate minutes played from event data.
    - If the player was substituted off, use the substitution minute.
    - If the player was substituted on, use (max_minute - sub_on_minute).
    - Otherwise assume they played the full match duration.
    """
    max_minute = float(events["minute"].max()) if "minute" in events.columns else 90.0

    # Substituted off?
    if "substitution_replacement" in events.columns or "type" in events.columns:
        subs_off = events[
            (events["type"] == "Substitution") &
            (events["player"] == player)
        ]
        if not subs_off.empty:
            return float(subs_off["minute"].iloc[0])

    # Substituted on? (player appears as the replacement)
    subs_on = events[events["type"] == "Substitution"].copy()
    if not subs_on.empty and "substitution_replacement" in subs_on.columns:
        def _rep_name(val):
            if isinstance(val, dict):
                return val.get("name", "")
            return str(val) if pd.notna(val) else ""

        subs_on["_rep"] = subs_on["substitution_replacement"].apply(_rep_name)
        sub_on_row = subs_on[subs_on["_rep"] == player]
        if not sub_on_row.empty:
            sub_minute = float(sub_on_row["minute"].iloc[0])
            return max(1.0, max_minute - sub_minute)

    return max_minute


# ── Per-90 stat builder ───────────────────────────────────

def get_player_per90(events: pd.DataFrame, player: str) -> Dict:
    """Return per-90 normalised stats dict for one player."""
    ev = extract_locations(events[events["player"] == player].copy())
    minutes = get_minutes_played(events, player)
    scale = 90.0 / max(minutes, 1.0)

    # Goals
    goals = 0
    if "shot_outcome" in ev.columns:
        shots_ev = ev[ev["type"] == "Shot"]
        goals = int(shots_ev["shot_outcome"].apply(
            lambda v: v.get("name", str(v)) if isinstance(v, dict) else str(v)
        ).eq("Goal").sum())
    shots = int((ev["type"] == "Shot").sum())

    # xG
    xg_col = next(
        (c for c in ev.columns if "xg" in c.lower() and "shot" in c.lower()), None
    )
    xg_total = float(ev[xg_col].fillna(0).sum()) if xg_col else shots * 0.05

    # Passes
    passes_ev = ev[ev["type"] == "Pass"]
    n_passes = len(passes_ev)
    if "pass_outcome" in passes_ev.columns:
        completed = passes_ev[passes_ev["pass_outcome"].isna()]
    else:
        completed = passes_ev
    pass_acc = round(len(completed) / n_passes * 100, 1) if n_passes > 0 else 0.0

    # Progressive passes (completed, end_x at least 10m further than start_x and > 40)
    prog_pass = 0
    if not completed.empty and "pass_end_x" in completed.columns:
        prog_pass = int((
            (completed["pass_end_x"] - completed["loc_x"] >= 10) &
            (completed["pass_end_x"] > 40)
        ).sum())

    # Key passes (shot-creating passes — pass_shot_assist or pass_goal_assist)
    key_pass_cols = [c for c in ev.columns if "key_pass" in c.lower() or "shot_assist" in c.lower()]
    if key_pass_cols:
        key_passes = int(ev[key_pass_cols[0]].notna().sum())
    else:
        key_passes = 0

    # Carries
    carries_ev = ev[ev["type"] == "Carry"]
    carries = len(carries_ev)

    # Dribbles (completed)
    dribbles_ev = ev[ev["type"] == "Dribble"]
    if "dribble_outcome" in dribbles_ev.columns:
        dribbles = int(dribbles_ev["dribble_outcome"].apply(
            lambda v: v.get("name", str(v)) if isinstance(v, dict) else str(v)
        ).eq("Complete").sum())
    else:
        dribbles = len(dribbles_ev)

    # Pressures & tackles
    pressures = int((ev["type"] == "Pressure").sum())
    tackles   = int((ev["type"] == "Tackle").sum())

    xg_per_shot = round(xg_total / shots, 3) if shots > 0 else 0.0

    return {
        "player":          player,
        "minutes":         round(minutes, 1),
        # raw
        "goals":           goals,
        "shots":           shots,
        "xg":              round(xg_total, 2),
        "passes":          n_passes,
        "pass_accuracy":   pass_acc,
        "prog_passes":     prog_pass,
        "key_passes":      key_passes,
        "carries":         carries,
        "dribbles":        dribbles,
        "pressures":       pressures,
        "tackles":         tackles,
        # per-90
        "goals_p90":       round(goals       * scale, 2),
        "shots_p90":       round(shots       * scale, 2),
        "xg_p90":          round(xg_total    * scale, 2),
        "xg_per_shot":     xg_per_shot,
        "passes_p90":      round(n_passes    * scale, 1),
        "pass_acc_pct":    pass_acc,
        "prog_passes_p90": round(prog_pass   * scale, 2),
        "key_passes_p90":  round(key_passes  * scale, 2),
        "carries_p90":     round(carries     * scale, 1),
        "dribbles_p90":    round(dribbles    * scale, 2),
        "pressures_p90":   round(pressures   * scale, 1),
        "tackles_p90":     round(tackles     * scale, 2),
    }


def get_team_per90(events: pd.DataFrame, team: str) -> pd.DataFrame:
    """Return a DataFrame of per-90 stats for all players of a team."""
    players = events[events["team"] == team]["player"].dropna().unique().tolist()
    rows = [get_player_per90(events, p) for p in players]
    return pd.DataFrame(rows).set_index("player") if rows else pd.DataFrame()


# ── Radar bounds from match context ──────────────────────

def _compute_bounds(events: pd.DataFrame) -> Tuple[List[float], List[float]]:
    """
    Compute per-param min/max across all outfield players in the match
    so the radar reflects the match context.
    """
    all_players = events["player"].dropna().unique().tolist()
    rows = [get_player_per90(events, p) for p in all_players]
    if not rows:
        low  = [0.0] * len(PARAM_KEYS)
        high = [1.0] * len(PARAM_KEYS)
        return low, high

    df = pd.DataFrame(rows)
    low  = [max(0.0, float(df[k].min())) for k in PARAM_KEYS]
    high = [max(float(df[k].max()), low[i] + 0.01) for i, k in enumerate(PARAM_KEYS)]
    return low, high


# ── Single-player radar ───────────────────────────────────

def plot_player_radar(
    events: pd.DataFrame,
    player: str,
    save_path: Optional[str] = None,
) -> Optional[str]:
    """Pizza-style radar for one player, bounded by match context."""
    stats  = get_player_per90(events, player)
    low, high = _compute_bounds(events)
    values = [float(stats.get(k, 0.0)) for k in PARAM_KEYS]

    home_team, _ = get_match_teams(events)
    team = events[events["player"] == player]["team"].dropna().iloc[0] \
        if not events[events["player"] == player].empty else ""
    color = ACCENT_GREEN if team == home_team else ACCENT_RED

    radar = Radar(
        PARAM_LABELS,
        low, high,
        num_rings=4,
        ring_width=1,
        center_circle_radius=1,
    )

    fig, ax = radar.setup_axis(figsize=(8, 8), facecolor=BG_DARK)
    fig.patch.set_facecolor(BG_DARK)

    rings_inner = radar.draw_circles(
        ax=ax,
        facecolor=BG_PITCH,
        edgecolor=LINE_GRID,
        lw=0.8,
        alpha=0.5,
    )

    radar_poly, rings_outer, vertices = radar.draw_radar(
        values,
        ax=ax,
        kwargs_radar={"facecolor": color, "alpha": 0.30},
        kwargs_rings={"facecolor": "none", "edgecolor": color, "alpha": 0.0},
    )

    # Draw outline
    radar.draw_radar_solid(
        values,
        ax=ax,
        kwargs={"color": color, "linewidth": 2.2, "alpha": 0.9, "zorder": 4},
    )

    # Vertex dots
    ax.scatter(
        vertices[:, 0], vertices[:, 1],
        s=28, c=color, zorder=5, edgecolors="white", linewidths=0.6,
    )

    radar.draw_range_labels(
        ax=ax,
        fontsize=6.5,
        color=TEXT_MUTED,
        zorder=2,
    )

    radar.draw_param_labels(
        ax=ax,
        fontsize=FONT_SMALL,
        color=TEXT_PRIMARY,
        fontweight="bold",
    )

    # Title
    short = _short_name(player)
    minutes = stats["minutes"]
    fig.text(
        0.5, 0.97,
        short,
        ha="center", fontsize=FONT_TITLE, fontweight="bold",
        color=color,
    )
    fig.text(
        0.5, 0.935,
        f"{team}  ·  {minutes:.0f} min played  ·  per-90 normalised",
        ha="center", fontsize=FONT_SUBTITLE, color=TEXT_MUTED,
    )

    if save_path is None:
        safe = player.replace(" ", "_")[:25]
        save_path = f"data/charts/radar_{safe}.png"

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight",
                pad_inches=0.3, facecolor=BG_DARK)
    plt.close(fig)
    logger.info(f"Radar saved: {save_path}")
    return save_path


# ── Comparison radar ──────────────────────────────────────

def plot_comparison_radar(
    events: pd.DataFrame,
    player1: str,
    player2: str,
    save_path: Optional[str] = None,
) -> Optional[str]:
    """Overlapping radar for two players on the same axes."""
    s1 = get_player_per90(events, player1)
    s2 = get_player_per90(events, player2)
    low, high = _compute_bounds(events)

    v1 = [float(s1.get(k, 0.0)) for k in PARAM_KEYS]
    v2 = [float(s2.get(k, 0.0)) for k in PARAM_KEYS]

    home_team, _ = get_match_teams(events)
    def _color(player):
        t = events[events["player"] == player]["team"].dropna()
        return ACCENT_GREEN if (not t.empty and t.iloc[0] == home_team) else ACCENT_RED

    c1, c2 = _color(player1), _color(player2)
    # If same team, differentiate
    if c1 == c2:
        c2 = ACCENT_CYAN

    radar = Radar(
        PARAM_LABELS,
        low, high,
        num_rings=4,
        ring_width=1,
        center_circle_radius=1,
    )

    fig, ax = radar.setup_axis(figsize=(9, 9), facecolor=BG_DARK)
    fig.patch.set_facecolor(BG_DARK)

    radar.draw_circles(
        ax=ax,
        facecolor=BG_PITCH,
        edgecolor=LINE_GRID,
        lw=0.8,
        alpha=0.5,
    )

    # Player 1
    _, _, verts1 = radar.draw_radar(
        v1, ax=ax,
        kwargs_radar={"facecolor": c1, "alpha": 0.22},
        kwargs_rings={"facecolor": "none", "alpha": 0.0},
    )
    radar.draw_radar_solid(v1, ax=ax,
        kwargs={"color": c1, "linewidth": 2.2, "alpha": 0.9, "zorder": 4})
    ax.scatter(verts1[:, 0], verts1[:, 1], s=22, c=c1,
               zorder=5, edgecolors="white", linewidths=0.5)

    # Player 2
    _, _, verts2 = radar.draw_radar(
        v2, ax=ax,
        kwargs_radar={"facecolor": c2, "alpha": 0.22},
        kwargs_rings={"facecolor": "none", "alpha": 0.0},
    )
    radar.draw_radar_solid(v2, ax=ax,
        kwargs={"color": c2, "linewidth": 2.2, "alpha": 0.9, "zorder": 4})
    ax.scatter(verts2[:, 0], verts2[:, 1], s=22, c=c2,
               zorder=5, edgecolors="white", linewidths=0.5)

    radar.draw_range_labels(ax=ax, fontsize=6.5, color=TEXT_MUTED, zorder=2)
    radar.draw_param_labels(ax=ax, fontsize=FONT_SMALL, color=TEXT_PRIMARY, fontweight="bold")

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=c1, alpha=0.7, label=_short_name(player1)),
        Patch(facecolor=c2, alpha=0.7, label=_short_name(player2)),
    ]
    ax.legend(
        handles=legend_elements,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=2,
        fontsize=FONT_LABEL,
        facecolor=BG_CARD,
        edgecolor=LINE_GRID,
        labelcolor=TEXT_PRIMARY,
    )

    fig.text(0.5, 0.97, "Player Comparison Radar",
             ha="center", fontsize=FONT_TITLE, fontweight="bold", color=TEXT_PRIMARY)
    fig.text(0.5, 0.935, "Per-90 normalised  ·  bounded by match context",
             ha="center", fontsize=FONT_SUBTITLE, color=TEXT_MUTED)

    if save_path is None:
        s1n = player1.replace(" ", "_")[:15]
        s2n = player2.replace(" ", "_")[:15]
        save_path = f"data/charts/radar_compare_{s1n}_vs_{s2n}.png"

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight",
                pad_inches=0.3, facecolor=BG_DARK)
    plt.close(fig)
    logger.info(f"Comparison radar saved: {save_path}")
    return save_path


# ── Helpers ───────────────────────────────────────────────

def _short_name(player: str) -> str:
    """Return last name, with Messi special-cased."""
    parts = player.split()
    if len(parts) >= 2 and parts[-1].lower() == "cuccittini":
        return "Messi"
    return parts[-1] if parts else player
