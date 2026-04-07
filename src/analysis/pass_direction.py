"""
Pass Direction Analysis
Polar rose diagram showing forward / sideways / backward pass distribution per team.
"""

import logging
from pathlib import Path
from typing import Optional, Dict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data.loader import extract_locations, get_match_teams
from src.viz.theme import *

logger = logging.getLogger(__name__)

_N_BINS = 12          # rose petals — 30° each
_FWD_THRESH  = np.radians(60)   # ±60° cone = forward
_BACK_THRESH = np.radians(120)  # beyond ±120° = backward


# ── Analytics ─────────────────────────────────────────────

def _pass_angles(events: pd.DataFrame, team: str) -> np.ndarray:
    """Return bearing angles (radians, –π … π) of all completed passes by team."""
    ev = extract_locations(events[events["team"] == team].copy())
    mask = ev["type"] == "Pass"
    if "pass_outcome" in ev.columns:
        mask &= ev["pass_outcome"].isna()
    passes = ev[mask].dropna(subset=["loc_x", "loc_y", "pass_end_x", "pass_end_y"])
    if passes.empty:
        return np.array([])
    dx = passes["pass_end_x"].values - passes["loc_x"].values
    dy = passes["pass_end_y"].values - passes["loc_y"].values
    return np.arctan2(dy, dx)


def get_pass_direction_stats(events: pd.DataFrame, team: str) -> Dict:
    """Return forward / sideways / backward pass percentages for one team."""
    angles = _pass_angles(events, team)
    n = len(angles)
    if n == 0:
        return {"forward": 0.0, "sideways": 0.0, "backward": 0.0, "total": 0}
    abs_a = np.abs(angles)
    fwd  = int(np.sum(abs_a < _FWD_THRESH))
    back = int(np.sum(abs_a > _BACK_THRESH))
    side = n - fwd - back
    return {
        "forward":  round(fwd  / n * 100, 1),
        "sideways": round(side / n * 100, 1),
        "backward": round(back / n * 100, 1),
        "total": n,
    }


# ── Plot helpers ───────────────────────────────────────────

def _draw_rose(ax, angles: np.ndarray, color: str, team: str, stats: Dict) -> None:
    """Draw a single polar rose on `ax` (must be a polar projection)."""
    ax.set_facecolor(BG_PITCH)

    if angles.size == 0:
        ax.text(0, 0, "No pass data", ha="center", va="center",
                fontsize=FONT_LABEL, color=TEXT_MUTED, transform=ax.transAxes)
        ax.set_title(team, fontsize=FONT_LABEL, color=color,
                     fontweight="bold", pad=18)
        return

    bins = np.linspace(-np.pi, np.pi, _N_BINS + 1)
    counts, _ = np.histogram(angles, bins=bins)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    bar_width = 2 * np.pi / _N_BINS * 0.92

    # Colour by direction bucket
    bar_colors = []
    for theta in bin_centers:
        if abs(theta) < _FWD_THRESH:
            bar_colors.append(color)          # forward → team colour
        elif abs(theta) > _BACK_THRESH:
            bar_colors.append(ACCENT_RED)     # backward → red
        else:
            bar_colors.append(ACCENT_ORANGE)  # sideways → orange

    max_count = counts.max() if counts.max() > 0 else 1

    # Draw bars with solid alpha — visible at all frequencies
    bars = ax.bar(bin_centers, counts, width=bar_width, bottom=0,
                  color=bar_colors, alpha=0.82, edgecolor=BG_DARK,
                  linewidth=0.6, zorder=3)

    # Overlay a filled polygon tracing the bar tops for shape clarity
    poly_theta = np.repeat(bin_centers, 2)
    poly_r     = np.zeros(len(poly_theta))
    half_w = bar_width / 2
    for i, (bc, cnt) in enumerate(zip(bin_centers, counts)):
        poly_theta[2 * i]     = bc - half_w
        poly_theta[2 * i + 1] = bc + half_w
        poly_r[2 * i]         = cnt
        poly_r[2 * i + 1]     = cnt
    # Close the polygon
    poly_theta = np.append(poly_theta, poly_theta[0])
    poly_r     = np.append(poly_r,     poly_r[0])
    ax.plot(poly_theta, poly_r, color="white", linewidth=0.8, alpha=0.35, zorder=4)

    # Concentric reference rings
    for ring_frac in [0.33, 0.66, 1.0]:
        r = max_count * ring_frac
        theta_ring = np.linspace(0, 2 * np.pi, 200)
        ax.plot(theta_ring, [r] * 200, color=LINE_GRID,
                linewidth=0.6, alpha=0.4, zorder=1)

    # Cardinal spokes
    for spoke in [0, np.pi / 2, np.pi, -np.pi / 2]:
        ax.plot([spoke, spoke], [0, max_count], color=LINE_GRID,
                linewidth=0.8, alpha=0.5, zorder=2)

    # Polar axis styling
    ax.set_theta_zero_location("E")
    ax.set_theta_direction(1)
    ax.set_xticks([0, np.pi / 2, np.pi, -np.pi / 2])
    ax.set_xticklabels(["Forward ▶", "Left ▲", "◀ Back", "Right ▼"],
                       color=TEXT_SECONDARY, fontsize=FONT_SMALL)
    ax.tick_params(colors=TEXT_MUTED, pad=8)
    ax.yaxis.set_visible(False)
    ax.set_ylim(0, max_count * 1.20)
    for spine in ax.spines.values():
        spine.set_color(LINE_GRID)
    ax.grid(False)

    subtitle = (
        f"{stats['forward']}% fwd  ·  "
        f"{stats['sideways']}% side  ·  "
        f"{stats['backward']}% back\n"
        f"n = {stats['total']} completed passes"
    )
    ax.set_title(
        f"{team}\n{subtitle}",
        fontsize=FONT_LABEL, color=color, fontweight="bold", pad=22,
    )


# ── Public plot function ───────────────────────────────────

def plot_pass_direction(
    events: pd.DataFrame,
    save_path: Optional[str] = None,
) -> Optional[str]:
    """Side-by-side polar rose for both teams. Returns save path."""
    home_team, away_team = get_match_teams(events)

    fig, (ax_home, ax_away) = plt.subplots(
        1, 2,
        figsize=(14, 7),
        subplot_kw={"projection": "polar"},
    )
    fig.patch.set_facecolor(BG_DARK)

    for ax, team, color in [
        (ax_home, home_team, ACCENT_GREEN),
        (ax_away, away_team, ACCENT_RED),
    ]:
        angles = _pass_angles(events, team)
        stats  = get_pass_direction_stats(events, team)
        _draw_rose(ax, angles, color, team, stats)

    fig.suptitle(
        f"{home_team} vs {away_team} — Pass Direction",
        fontsize=FONT_TITLE, color=TEXT_PRIMARY, fontweight="bold", y=1.0,
    )
    fig.text(
        0.5, -0.02,
        "Team colour = forward (±60°)   Orange = sideways   Red = backward",
        ha="center", fontsize=FONT_SMALL, color=TEXT_DARK,
    )

    plt.tight_layout(pad=2.0)

    if save_path is None:
        save_path = "data/charts/pass_direction.png"

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight",
                pad_inches=0.4, facecolor=BG_DARK)
    plt.close(fig)
    logger.info(f"Pass direction saved: {save_path}")
    return save_path
