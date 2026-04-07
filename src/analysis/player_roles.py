"""
Player Roles & Touch Maps
Individual touch map, average position + convex hull territory, action zones.
"""

import logging
from pathlib import Path
from typing import Optional, Dict, List

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from mplsoccer import Pitch

from src.data.loader import extract_locations, get_match_teams
from src.viz.theme import *

logger = logging.getLogger(__name__)

_CMAP = CMAP_GREEN_HEAT  # from theme

# Action types grouped for colour coding
_ACTION_GROUPS = {
    "Pass":        ACCENT_GREEN,
    "Carry":       ACCENT_CYAN,
    "Shot":        ACCENT_ORANGE,
    "Dribble":     ACCENT_PURPLE,
    "Pressure":    ACCENT_RED,
    "Tackle":      ACCENT_BLUE,
    "Interception": "#f59e0b",
    "Ball Receipt*": TEXT_DARK,
}


# ── Analytics ─────────────────────────────────────────────

def get_all_players(events: pd.DataFrame) -> List[str]:
    """Return sorted list of all player names in the match."""
    return sorted(events["player"].dropna().unique().tolist())


def get_players_by_team(events: pd.DataFrame) -> Dict[str, List[str]]:
    """Return {team: [players...]} dict."""
    result = {}
    for team in events["team"].dropna().unique():
        players = (
            events[events["team"] == team]["player"]
            .dropna().unique().tolist()
        )
        result[team] = sorted(players)
    return result


def get_player_stats(events: pd.DataFrame, player: str) -> Dict:
    """Return action counts and average position for a player."""
    ev = extract_locations(events[events["player"] == player].copy())

    positions = ev.dropna(subset=["loc_x", "loc_y"])
    avg_x = round(positions["loc_x"].mean(), 1) if not positions.empty else None
    avg_y = round(positions["loc_y"].mean(), 1) if not positions.empty else None

    counts = ev["type"].value_counts().to_dict()
    team = ev["team"].iloc[0] if not ev.empty else "Unknown"

    total_touches = len(positions)
    passes = ev[ev["type"] == "Pass"]
    completed = passes[passes["pass_outcome"].isna()] if "pass_outcome" in passes.columns else passes
    pass_acc = round(len(completed) / len(passes) * 100, 1) if len(passes) > 0 else None

    return {
        "player": player,
        "team": team,
        "total_touches": total_touches,
        "avg_x": avg_x,
        "avg_y": avg_y,
        "action_counts": counts,
        "passes": len(passes),
        "pass_accuracy": pass_acc,
        "shots": counts.get("Shot", 0),
        "dribbles": counts.get("Dribble", 0),
        "pressures": counts.get("Pressure", 0),
    }


# ── Plot functions ─────────────────────────────────────────

def plot_player_touchmap(
    events: pd.DataFrame,
    player: str,
    save_path: Optional[str] = None,
) -> Optional[str]:
    """Touch heatmap + individual action scatter for one player."""
    ev = extract_locations(events[events["player"] == player].copy())
    ev = ev.dropna(subset=["loc_x", "loc_y"])

    team = ev["team"].iloc[0] if not ev.empty else player
    color = ACCENT_GREEN if team == get_match_teams(events)[0] else ACCENT_CYAN

    pitch = make_pitch()
    fig, ax = pitch.draw(figsize=(14, 9))
    fig.patch.set_facecolor(BG_DARK)

    if ev.empty:
        ax.text(60, 40, "No touch data", ha="center", fontsize=14, color=TEXT_MUTED)
    else:
        # Density heatmap via bin_statistic (reliable, no seaborn dependency)
        try:
            import matplotlib.patheffects as pe
            bs = pitch.bin_statistic(
                ev["loc_x"].values, ev["loc_y"].values,
                statistic="count", bins=(16, 12),
            )
            pitch.heatmap(bs, ax=ax, cmap=_CMAP, edgecolors="none", alpha=0.70)
        except Exception:
            pass

        # Scatter by action type
        for action, ac in _ACTION_GROUPS.items():
            subset = ev[ev["type"] == action]
            if not subset.empty:
                pitch.scatter(
                    subset["loc_x"], subset["loc_y"],
                    ax=ax, s=22, c=ac, alpha=0.70, zorder=3,
                    label=f"{action} ({len(subset)})",
                )

        # Average position marker with glow
        avg_x, avg_y = ev["loc_x"].mean(), ev["loc_y"].mean()
        glow_scatter(ax, avg_x, avg_y, 320, color, zorder=6, edge="white", edge_lw=2)
        txt = ax.text(avg_x + 2, avg_y + 3, "Avg pos",
                      color=TEXT_PRIMARY, fontsize=FONT_SMALL, fontweight="bold", zorder=7)
        txt.set_path_effects([pe.withStroke(linewidth=2, foreground=BG_DARK)])

    ax.legend(loc="upper left", fontsize=FONT_SMALL, facecolor=BG_CARD,
              edgecolor=LINE_PITCH, labelcolor=TEXT_PRIMARY, markerscale=1.5)

    stats = get_player_stats(events, player)
    short = player.split()[-1]
    fig.text(0.5, 0.96, f"Touch Map — {player}",
             ha="center", fontsize=FONT_TITLE, fontweight="bold", color=TEXT_PRIMARY)
    fig.text(
        0.5, 0.92,
        f"{stats['total_touches']} touches   ·   {stats['passes']} passes"
        + (f" ({stats['pass_accuracy']}% acc)" if stats['pass_accuracy'] else "")
        + f"   ·   {stats['shots']} shots",
        ha="center", fontsize=FONT_SUBTITLE, color=TEXT_MUTED,
    )

    if save_path is None:
        safe = player.replace(" ", "_")[:25]
        save_path = f"data/charts/player_touch_{safe}.png"

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BG_DARK)
    plt.close(fig)
    logger.info(f"Touch map saved: {save_path}")
    return save_path


def plot_player_territory(
    events: pd.DataFrame,
    player: str,
    save_path: Optional[str] = None,
) -> Optional[str]:
    """Average position + convex hull (territory coverage) for one player."""
    try:
        from scipy.spatial import ConvexHull
    except ImportError:
        logger.error("scipy not installed; cannot draw convex hull")
        return None

    ev = extract_locations(events[events["player"] == player].copy())
    ev = ev.dropna(subset=["loc_x", "loc_y"])

    team = ev["team"].iloc[0] if not ev.empty else ""
    color = ACCENT_GREEN if team == get_match_teams(events)[0] else ACCENT_CYAN

    pitch = make_pitch()
    fig, ax = pitch.draw(figsize=(14, 9))
    fig.patch.set_facecolor(BG_DARK)

    if len(ev) >= 3:
        pts = ev[["loc_x", "loc_y"]].values

        # Scatter all touch points (light)
        pitch.scatter(ev["loc_x"], ev["loc_y"], ax=ax,
                      s=12, c=color, alpha=0.30, zorder=2)

        # Convex hull
        try:
            hull = ConvexHull(pts)
            hull_pts = np.append(hull.vertices, hull.vertices[0])
            ax.plot(
                pts[hull_pts, 0], pts[hull_pts, 1],
                color=color, linewidth=1.8, alpha=0.8, zorder=4,
            )
            ax.fill(
                pts[hull.vertices, 0], pts[hull.vertices, 1],
                color=color, alpha=0.12, zorder=3,
            )
            area_pct = round(hull.volume / (120 * 80) * 100, 1)
        except Exception:
            area_pct = None

        # Average position
        avg_x, avg_y = pts[:, 0].mean(), pts[:, 1].mean()
        pitch.scatter([avg_x], [avg_y], ax=ax, s=350, c=color,
                      marker="X", edgecolors="white", linewidth=2, zorder=6)

        # Std-deviation ellipse
        std_x, std_y = pts[:, 0].std(), pts[:, 1].std()
        from matplotlib.patches import Ellipse
        ellipse = Ellipse(
            (avg_x, avg_y), width=std_x * 2, height=std_y * 2,
            edgecolor=color, facecolor="none", linewidth=1.5,
            linestyle="--", alpha=0.6, zorder=5,
        )
        ax.add_patch(ellipse)

        area_txt = f"Territory: {area_pct}% of pitch" if area_pct else ""
        fig.text(0.5, 0.92,
                 f"Convex hull  ·  {area_txt}  ·  {len(ev)} touches",
                 ha="center", fontsize=FONT_SUBTITLE, color=TEXT_MUTED)
    else:
        ax.text(60, 40, "Not enough touches to compute territory",
                ha="center", fontsize=14, color=TEXT_MUTED)
        fig.text(0.5, 0.92, "", ha="center", fontsize=FONT_SUBTITLE, color=TEXT_MUTED)

    fig.text(0.5, 0.96, f"Territory Coverage — {player}",
             ha="center", fontsize=FONT_TITLE, fontweight="bold", color=TEXT_PRIMARY)

    if save_path is None:
        safe = player.replace(" ", "_")[:25]
        save_path = f"data/charts/player_territory_{safe}.png"

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BG_DARK)
    plt.close(fig)
    logger.info(f"Territory map saved: {save_path}")
    return save_path


def plot_player_action_zones(
    events: pd.DataFrame,
    player: str,
    save_path: Optional[str] = None,
) -> Optional[str]:
    """Three-panel: pass origins, carry paths, shot locations for one player."""
    ev = extract_locations(events[events["player"] == player].copy())

    team = ev["team"].iloc[0] if not ev.empty else ""
    color = ACCENT_GREEN if team == get_match_teams(events)[0] else ACCENT_CYAN

    fig, axes = plt.subplots(1, 3, figsize=(27, 9))
    fig.patch.set_facecolor(BG_DARK)

    panels = [
        ("Pass",  "Pass origins & ends",   color,       "pass_end_x",   "pass_end_y"),
        ("Carry", "Carry paths",            ACCENT_ORANGE, "carry_end_x", "carry_end_y"),
        ("Shot",  "Shot locations",         ACCENT_RED,  None,           None),
    ]

    for ax, (action_type, subtitle, ac, end_x_col, end_y_col) in zip(axes, panels):
        pitch = Pitch(pitch_type="statsbomb", pitch_color=BG_PITCH,
                      line_color=LINE_PITCH, linewidth=1)
        pitch.draw(ax=ax)

        subset = ev[ev["type"] == action_type].dropna(subset=["loc_x", "loc_y"])

        if subset.empty:
            ax.text(60, 40, f"No {action_type.lower()}s",
                    ha="center", fontsize=12, color=TEXT_MUTED)
        else:
            if end_x_col and end_y_col and end_x_col in subset.columns:
                sub_with_end = subset.dropna(subset=[end_x_col, end_y_col])
                if not sub_with_end.empty:
                    pitch.arrows(
                        sub_with_end["loc_x"], sub_with_end["loc_y"],
                        sub_with_end[end_x_col], sub_with_end[end_y_col],
                        ax=ax, width=1.2, headwidth=4, headlength=4,
                        color=ac, alpha=0.55, zorder=3,
                    )
                # Also scatter start positions
                pitch.scatter(subset["loc_x"], subset["loc_y"],
                              ax=ax, s=25, c=ac, alpha=0.75, zorder=4)
            else:
                # Shots: scatter with xG sizing
                xg_col = next((c for c in subset.columns if "xg" in c.lower()), None)
                sizes = (subset[xg_col] * 500 + 40).clip(40, 600) if xg_col else 60

                # Outcome distinction
                if "shot_outcome" in subset.columns:
                    subset = subset.copy()
                    subset["_outcome"] = subset["shot_outcome"].apply(
                        lambda v: v.get("name", str(v)) if isinstance(v, dict) else str(v)
                    )
                    goals = subset[subset["_outcome"] == "Goal"]
                    others = subset[subset["_outcome"] != "Goal"]
                    if not others.empty:
                        pitch.scatter(others["loc_x"], others["loc_y"],
                                      ax=ax, s=60, c=ac, alpha=0.65, zorder=3)
                    if not goals.empty:
                        pitch.scatter(goals["loc_x"], goals["loc_y"],
                                      ax=ax, s=120, c=ACCENT_GREEN, marker="*",
                                      edgecolors="white", linewidth=0.8, zorder=5)
                else:
                    pitch.scatter(subset["loc_x"], subset["loc_y"],
                                  ax=ax, s=60, c=ac, alpha=0.65, zorder=3)

        ax.set_title(f"{subtitle} ({len(subset)})",
                     fontsize=FONT_LABEL, color=ac, fontweight="bold", pad=8)

    short = player.split()[-1]
    fig.suptitle(f"Action Zones — {player}",
                 fontsize=FONT_TITLE, color=TEXT_PRIMARY, fontweight="bold", y=1.0)
    plt.tight_layout(rect=[0, 0, 1, 0.97])

    if save_path is None:
        safe = player.replace(" ", "_")[:25]
        save_path = f"data/charts/player_actions_{safe}.png"

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BG_DARK)
    plt.close(fig)
    logger.info(f"Action zones saved: {save_path}")
    return save_path
