"""
Pressing Analysis
PPDA, defensive actions heatmap, pressing height, counter-pressing.
"""

import logging
from typing import Optional, Dict
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt

from src.data.loader import extract_locations, get_match_teams
from src.viz.theme import *

logger = logging.getLogger(__name__)

DEFENSIVE_ACTIONS = ["Pressure", "Tackle", "Interception", "Ball Recovery", "Clearance", "Block"]

_ACTION_COLORS = {
    "Pressure":      ACCENT_ORANGE,
    "Tackle":        ACCENT_GREEN,
    "Interception":  ACCENT_CYAN,
    "Ball Recovery": ACCENT_BLUE,
    "Clearance":     ACCENT_PURPLE,
    "Block":         ACCENT_RED,
}


# ── Analytics ─────────────────────────────────────────────

def compute_ppda(events: pd.DataFrame, team: str) -> Dict:
    home_team, away_team = get_match_teams(events)
    opponent = away_team if team == home_team else home_team
    opp_passes = len(events[(events["team"] == opponent) & (events["type"] == "Pass")])
    def_actions = len(events[
        (events["team"] == team) &
        (events["type"].isin(["Pressure", "Tackle", "Interception"]))
    ])
    ppda = opp_passes / def_actions if def_actions > 0 else 99.0
    return {"ppda": round(ppda, 2), "opp_passes": opp_passes, "def_actions": def_actions}


def compute_pressing_height(events: pd.DataFrame, team: str) -> Dict:
    ev = extract_locations(events)
    def_ev = ev[
        (ev["team"] == team) &
        (ev["type"].isin(DEFENSIVE_ACTIONS)) &
        (ev["loc_x"].notna())
    ]
    if def_ev.empty:
        return {"avg_x": 0.0, "style": "Unknown", "action_count": 0}
    avg_x = def_ev["loc_x"].mean()
    style = "High Press" if avg_x >= 66 else ("Mid Press" if avg_x >= 40 else "Low Block")
    return {"avg_x": round(float(avg_x), 1), "style": style, "action_count": len(def_ev)}


def compute_counter_pressing(events: pd.DataFrame, team: str) -> Dict:
    losses = events[(events["team"] == team) & (events["type"].isin(["Miscontrol", "Dispossessed"]))].copy()
    recoveries = events[(events["team"] == team) & (events["type"] == "Ball Recovery")].copy()
    if losses.empty or recoveries.empty:
        return {"counter_press_recoveries": 0, "total_recoveries": len(recoveries)}
    losses["ts"]     = losses["minute"] * 60 + losses["second"].fillna(0)
    recoveries["ts"] = recoveries["minute"] * 60 + recoveries["second"].fillna(0)
    counter = sum(
        len(recoveries[(recoveries["ts"] >= ts) & (recoveries["ts"] <= ts + 5)])
        for ts in losses["ts"]
    )
    return {"counter_press_recoveries": counter, "total_recoveries": len(recoveries)}


# ── Plot helpers ───────────────────────────────────────────

def _draw_pressing_pitch(ax, ev_loc, team, color, pitch):
    """Draw heatmap + action dots + pressing height line on one axis."""
    def_events = ev_loc[
        (ev_loc["team"] == team) &
        (ev_loc["type"].isin(DEFENSIVE_ACTIONS)) &
        (ev_loc["loc_x"].notna()) &
        (ev_loc["loc_y"].notna())
    ]
    if def_events.empty:
        ax.text(60, 40, "No defensive actions", ha="center",
                fontsize=13, color=TEXT_MUTED)
        return

    # Heatmap using bin_statistic (reliable, no seaborn dependency)
    try:
        bs = pitch.bin_statistic(
            def_events["loc_x"].values, def_events["loc_y"].values,
            statistic="count", bins=(16, 12),
        )
        pitch.heatmap(bs, ax=ax, cmap=CMAP_HEAT, edgecolors="none", alpha=0.80)
    except Exception:
        pass

    # Action dots
    for action, ac in _ACTION_COLORS.items():
        subset = def_events[def_events["type"] == action]
        if not subset.empty:
            ax.scatter(subset["loc_x"], subset["loc_y"],
                       c=ac, s=16, alpha=0.55, zorder=3,
                       label=f"{action} ({len(subset)})")

    # Pressing height line
    avg_x = def_events["loc_x"].mean()
    ax.axvline(x=avg_x, color=ACCENT_GOLD, linewidth=1.8,
               linestyle="--", alpha=0.90, zorder=4)
    txt = ax.text(avg_x + 1.2, 73, f"{avg_x:.0f}m",
                  color=ACCENT_GOLD, fontsize=FONT_SMALL,
                  fontweight="bold", zorder=5)
    txt.set_path_effects([pe.withStroke(linewidth=2, foreground=BG_DARK)])


# ── Public plot functions ──────────────────────────────────

def plot_defensive_heatmap(
    events: pd.DataFrame, team: str,
    title: Optional[str] = None, save_path: Optional[str] = None,
) -> Optional[str]:
    ev_loc = extract_locations(events)
    pitch  = make_pitch()
    fig, ax = pitch.draw(figsize=(14, 9))
    fig.patch.set_facecolor(BG_DARK)

    home_team = get_match_teams(events)[0]
    color = ACCENT_GREEN if team == home_team else ACCENT_RED
    _draw_pressing_pitch(ax, ev_loc, team, color, pitch)

    ax.legend(loc="upper left", fontsize=FONT_SMALL, facecolor=BG_CARD,
              edgecolor=LINE_GRID, labelcolor=TEXT_PRIMARY, markerscale=1.5)

    pressing_info = compute_pressing_height(events, team)
    fig.text(0.5, 0.96, title or f"Defensive Actions — {team}",
             ha="center", fontsize=FONT_TITLE, fontweight="bold", color=TEXT_PRIMARY)
    fig.text(0.5, 0.92,
             f"Style: {pressing_info['style']}  ·  "
             f"{pressing_info['action_count']} actions  ·  "
             f"Avg height: {pressing_info['avg_x']}",
             ha="center", fontsize=FONT_SUBTITLE, color=TEXT_MUTED)

    if save_path is None:
        save_path = f"data/charts/pressing_{team.replace(' ','_')[:20]}.png"
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BG_DARK)
    plt.close(fig)
    return save_path


def plot_dual_pressing(
    events: pd.DataFrame,
    title: Optional[str] = None,
    save_path: Optional[str] = None,
) -> Optional[str]:
    home_team, away_team = get_match_teams(events)
    ev_loc = extract_locations(events)

    fig, axes = plt.subplots(1, 2, figsize=(24, 10))
    fig.patch.set_facecolor(BG_DARK)

    for ax, team, color in [
        (axes[0], home_team, ACCENT_GREEN),
        (axes[1], away_team, ACCENT_RED),
    ]:
        pitch = make_pitch()
        pitch.draw(ax=ax)
        _draw_pressing_pitch(ax, ev_loc, team, color, pitch)

        pi = compute_pressing_height(ev_loc, team)
        pp = compute_ppda(events, team)
        cp = compute_counter_pressing(events, team)

        ax.set_title(
            f"{team}\n"
            f"PPDA {pp['ppda']}  ·  {pi['style']}  ·  "
            f"C-Press {cp['counter_press_recoveries']}",
            fontsize=13, color=color, fontweight="bold", pad=12,
        )

    fig.suptitle(title or f"{home_team} vs {away_team} — Pressing",
                 fontsize=FONT_TITLE, color=TEXT_PRIMARY, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.02, 1, 0.94])

    if save_path is None:
        save_path = "data/charts/pressing_dual.png"
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BG_DARK)
    plt.close(fig)
    return save_path


def plot_ppda_bars(
    events: pd.DataFrame,
    save_path: Optional[str] = None,
) -> Optional[str]:
    home_team, away_team = get_match_teams(events)
    hp = compute_ppda(events, home_team)
    ap = compute_ppda(events, away_team)
    hh = compute_pressing_height(events, home_team)
    ah = compute_pressing_height(events, away_team)

    teams_short = [home_team.split()[-1], away_team.split()[-1]]
    colors = [ACCENT_GREEN, ACCENT_RED]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor(BG_DARK)

    # ── PPDA (horizontal bars — lower = better) ──────────
    ax1 = axes[0]
    axis_style(ax1, grid_axis="x")
    ppda_vals = [hp["ppda"], ap["ppda"]]
    y = np.arange(2)
    bars = ax1.barh(y, ppda_vals, color=colors, alpha=0.88,
                    height=0.45, edgecolor="none")
    for bar, val in zip(bars, ppda_vals):
        ax1.text(val + 0.08, bar.get_y() + bar.get_height() / 2,
                 str(val), va="center", fontsize=FONT_LABEL,
                 color=TEXT_PRIMARY, fontweight="bold")
    ax1.set_yticks(y)
    ax1.set_yticklabels(teams_short, fontsize=FONT_LABEL, color=TEXT_PRIMARY)
    ax1.set_xlabel("PPDA", color=TEXT_SECONDARY, fontsize=FONT_SMALL)
    ax1.set_title("PPDA  (lower = more intense pressing)",
                  color=TEXT_PRIMARY, fontsize=FONT_LABEL, fontweight="bold", pad=10)
    ax1.invert_xaxis()   # best bar goes furthest right
    ax1.tick_params(axis="x", colors=TEXT_MUTED)
    ax1.spines["left"].set_visible(False)

    # ── Pressing height (horizontal bars) ────────────────
    ax2 = axes[1]
    axis_style(ax2, grid_axis="x")
    heights = [hh["avg_x"], ah["avg_x"]]
    bars2 = ax2.barh(y, heights, color=colors, alpha=0.88,
                     height=0.45, edgecolor="none")
    for bar, val in zip(bars2, heights):
        ax2.text(val + 0.5, bar.get_y() + bar.get_height() / 2,
                 str(val), va="center", fontsize=FONT_LABEL,
                 color=TEXT_PRIMARY, fontweight="bold")
    # Zone reference lines
    ax2.axvline(x=66, color=ACCENT_RED,    linewidth=1.2, linestyle="--", alpha=0.55)
    ax2.axvline(x=40, color=ACCENT_ORANGE, linewidth=1.2, linestyle="--", alpha=0.55)
    ax2.text(66.5, 1.55, "High press", color=ACCENT_RED,    fontsize=6.5, va="center")
    ax2.text(40.5, 1.55, "Mid press",  color=ACCENT_ORANGE, fontsize=6.5, va="center")
    ax2.set_yticks(y)
    ax2.set_yticklabels(teams_short, fontsize=FONT_LABEL, color=TEXT_PRIMARY)
    ax2.set_xlabel("Avg press x-coordinate (0–120)", color=TEXT_SECONDARY, fontsize=FONT_SMALL)
    ax2.set_xlim(0, 125)
    ax2.set_title("Pressing Height  (higher = more aggressive)",
                  color=TEXT_PRIMARY, fontsize=FONT_LABEL, fontweight="bold", pad=10)
    ax2.tick_params(axis="x", colors=TEXT_MUTED)
    ax2.spines["left"].set_visible(False)

    fig.suptitle("Pressing Metrics Comparison", fontsize=FONT_TITLE,
                 color=TEXT_PRIMARY, fontweight="bold", y=1.01)
    plt.tight_layout()

    if save_path is None:
        save_path = "data/charts/pressing_bars.png"
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BG_DARK)
    plt.close(fig)
    return save_path
