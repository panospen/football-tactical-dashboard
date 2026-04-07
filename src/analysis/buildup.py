"""
Build-up Analysis
Progressive passes/carries, build-up origin zones, passes into final third,
and possession chain visualization.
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

_CMAP = LinearSegmentedColormap.from_list("buildup", HEATMAP_COLORS)


# ── Progressive pass / carry helpers ──────────────────────

def _is_progressive_pass(row) -> bool:
    """Return True if pass qualifies as progressive (UEFA definition)."""
    x0, x1 = row.get("loc_x"), row.get("pass_end_x")
    if x0 is None or x1 is None or pd.isna(x0) or pd.isna(x1):
        return False
    dist = x1 - x0
    if x0 < 40:          # own third  → need 32 m gained AND cross into mid
        return dist >= 32 and x1 > 40
    elif x0 < 80:        # middle third → need 15 m gained
        return dist >= 15
    else:                # final third → need 10 m gained
        return dist >= 10


def _is_progressive_carry(row) -> bool:
    """Return True if carry qualifies as progressive (≥5 m toward goal, end > 60)."""
    x0, x1 = row.get("loc_x"), row.get("carry_end_x")
    if x0 is None or x1 is None or pd.isna(x0) or pd.isna(x1):
        return False
    return (x1 - x0) >= 5 and x1 > 60


# ── Analytics ─────────────────────────────────────────────

def get_buildup_stats(events: pd.DataFrame, team: str) -> Dict:
    """Return progressive passes/carries, origin zone %, final third passes."""
    ev = extract_locations(events[events["team"] == team].copy())

    # Progressive passes (completed only)
    passes = ev[
        (ev["type"] == "Pass") &
        (ev["pass_outcome"].isna() if "pass_outcome" in ev.columns else True)
    ].copy()
    passes["is_prog"] = passes.apply(_is_progressive_pass, axis=1)
    prog_passes = passes[passes["is_prog"]]

    # Progressive carries
    carries = ev[ev["type"] == "Carry"].copy()
    carries["is_prog"] = carries.apply(_is_progressive_carry, axis=1)
    prog_carries = carries[carries["is_prog"]]

    # Passes into final third (end_x > 80)
    final_third = passes[
        passes["pass_end_x"].notna() & (passes["pass_end_x"] > 80)
    ] if "pass_end_x" in passes.columns else pd.DataFrame()

    # Build-up origin zones
    all_actions = ev[ev["type"].isin(["Pass", "Carry"])].dropna(subset=["loc_x"])
    total = len(all_actions)
    if total > 0:
        gk_pct   = round(len(all_actions[all_actions["loc_x"] <  20]) / total * 100, 1)
        def_pct  = round(len(all_actions[(all_actions["loc_x"] >= 20) & (all_actions["loc_x"] < 40)]) / total * 100, 1)
        mid_pct  = round(len(all_actions[(all_actions["loc_x"] >= 40) & (all_actions["loc_x"] < 80)]) / total * 100, 1)
        att_pct  = round(len(all_actions[all_actions["loc_x"] >= 80]) / total * 100, 1)
    else:
        gk_pct = def_pct = mid_pct = att_pct = 0.0

    return {
        "total_passes": len(passes),
        "prog_passes": len(prog_passes),
        "prog_carries": len(prog_carries),
        "final_third_passes": len(final_third),
        "origin_gk_pct": gk_pct,
        "origin_def_pct": def_pct,
        "origin_mid_pct": mid_pct,
        "origin_att_pct": att_pct,
    }


def get_possession_chains(
    events: pd.DataFrame,
    team: str,
    min_passes: int = 4,
) -> List[pd.DataFrame]:
    """Extract possession chains with at least `min_passes` passes."""
    ev = extract_locations(events.sort_values(["minute", "second"]).copy())

    chains = []

    if "possession" in ev.columns and "possession_team" in ev.columns:
        team_poss = ev[ev["possession_team"] == team]
        for _, grp in team_poss.groupby("possession", sort=False):
            passes = grp[grp["type"] == "Pass"].dropna(subset=["loc_x", "loc_y", "pass_end_x", "pass_end_y"])
            if len(passes) >= min_passes:
                chains.append(passes[["loc_x", "loc_y", "pass_end_x", "pass_end_y", "minute"]].copy())
    else:
        # Fallback: scan for runs of passes by same team
        team_ev = ev[(ev["team"] == team) & (ev["type"] == "Pass")].dropna(
            subset=["loc_x", "loc_y", "pass_end_x", "pass_end_y"]
        )
        if not team_ev.empty:
            chains.append(team_ev.head(min_passes * 3)[
                ["loc_x", "loc_y", "pass_end_x", "pass_end_y", "minute"]
            ])

    return chains


# ── Plot functions ─────────────────────────────────────────

def plot_progressive_map(
    events: pd.DataFrame,
    team: str,
    color: str = ACCENT_GREEN,
    save_path: Optional[str] = None,
) -> Optional[str]:
    """Arrows showing progressive passes and carries for one team."""
    ev = extract_locations(events[events["team"] == team].copy())

    passes = ev[(ev["type"] == "Pass") & (ev["pass_outcome"].isna() if "pass_outcome" in ev.columns else True)].copy()
    passes["is_prog"] = passes.apply(_is_progressive_pass, axis=1)
    prog_passes = passes[passes["is_prog"]].dropna(subset=["loc_x", "loc_y", "pass_end_x", "pass_end_y"])

    carries = ev[ev["type"] == "Carry"].copy()
    carries["is_prog"] = carries.apply(_is_progressive_carry, axis=1)
    prog_carries = carries[carries["is_prog"]].dropna(subset=["loc_x", "loc_y", "carry_end_x", "carry_end_y"])

    pitch = make_pitch()
    fig, ax = pitch.draw(figsize=(14, 9))
    fig.patch.set_facecolor(BG_DARK)

    if prog_passes.empty and prog_carries.empty:
        ax.text(60, 40, "No progressive actions found", ha="center",
                fontsize=14, color=TEXT_MUTED)
    else:
        # Progressive passes as thin arrows
        if not prog_passes.empty:
            pitch.arrows(
                prog_passes["loc_x"], prog_passes["loc_y"],
                prog_passes["pass_end_x"], prog_passes["pass_end_y"],
                ax=ax, width=1.2, headwidth=4, headlength=4,
                color=color, alpha=0.55, zorder=3, label=f"Prog. passes ({len(prog_passes)})",
            )

        # Progressive carries as thicker orange arrows
        if not prog_carries.empty:
            pitch.arrows(
                prog_carries["loc_x"], prog_carries["loc_y"],
                prog_carries["carry_end_x"], prog_carries["carry_end_y"],
                ax=ax, width=2.0, headwidth=5, headlength=5,
                color=ACCENT_ORANGE, alpha=0.65, zorder=4,
                label=f"Prog. carries ({len(prog_carries)})",
            )

    # Final-third line
    ax.axvline(x=80, color=ACCENT_RED, linewidth=1.2, linestyle="--", alpha=0.6)
    ax.text(81, 76, "Final third", color=ACCENT_RED, fontsize=FONT_SMALL)

    # Midfield line
    ax.axvline(x=60, color=TEXT_DARK, linewidth=1, linestyle=":", alpha=0.5)

    ax.legend(loc="lower left", fontsize=FONT_SMALL, facecolor=BG_CARD,
              edgecolor=LINE_PITCH, labelcolor=TEXT_PRIMARY)

    fig.text(0.5, 0.96, f"Progressive Actions — {team}",
             ha="center", fontsize=FONT_TITLE, fontweight="bold", color=TEXT_PRIMARY)
    fig.text(0.5, 0.92,
             f"Green = progressive passes  ·  Orange = progressive carries",
             ha="center", fontsize=FONT_SUBTITLE, color=TEXT_MUTED)

    if save_path is None:
        safe = team.replace(" ", "_")[:20]
        save_path = f"data/charts/buildup_prog_{safe}.png"

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BG_DARK)
    plt.close(fig)
    logger.info(f"Progressive map saved: {save_path}")
    return save_path


def plot_buildup_origins(
    events: pd.DataFrame,
    team: str,
    color: str = ACCENT_GREEN,
    save_path: Optional[str] = None,
) -> Optional[str]:
    """Pie chart of build-up origin zones + final third entry heatmap."""
    stats = get_buildup_stats(events, team)

    ev = extract_locations(events[events["team"] == team].copy())
    passes = ev[(ev["type"] == "Pass") & (ev["pass_outcome"].isna() if "pass_outcome" in ev.columns else True)]
    final_third_passes = passes[
        passes["pass_end_x"].notna() & (passes["pass_end_x"] > 80)
    ] if "pass_end_x" in passes.columns else pd.DataFrame()

    fig = plt.figure(figsize=(16, 8), facecolor=BG_DARK)
    gs = fig.add_gridspec(1, 2, wspace=0.15)

    # Left: origin zones pie
    ax_pie = fig.add_subplot(gs[0])
    ax_pie.set_facecolor(BG_DARK)

    zone_labels = ["GK / Own goal", "Defensive third", "Middle third", "Final third"]
    zone_vals   = [
        stats["origin_gk_pct"], stats["origin_def_pct"],
        stats["origin_mid_pct"], stats["origin_att_pct"],
    ]
    zone_colors = [ACCENT_BLUE, ACCENT_CYAN, color, ACCENT_ORANGE]

    # Only show non-zero slices
    nonzero = [(l, v, c) for l, v, c in zip(zone_labels, zone_vals, zone_colors) if v > 0]
    if nonzero:
        lbls, vals, cols = zip(*nonzero)
        wedges, texts, autotexts = ax_pie.pie(
            vals, labels=lbls, colors=cols,
            autopct="%1.1f%%", startangle=90,
            textprops={"color": TEXT_PRIMARY, "fontsize": FONT_SMALL},
            wedgeprops={"edgecolor": BG_DARK, "linewidth": 2},
        )
        for at in autotexts:
            at.set_fontsize(FONT_SMALL)
            at.set_color(BG_DARK)
            at.set_fontweight("bold")
    else:
        ax_pie.text(0, 0, "No data", ha="center", fontsize=14, color=TEXT_MUTED)

    ax_pie.set_title(f"Build-up Origin Zones — {team}",
                     fontsize=FONT_LABEL, color=TEXT_PRIMARY, fontweight="bold", pad=15)

    # Right: final-third entry heatmap
    ax_pitch = fig.add_subplot(gs[1])
    pitch = make_pitch()
    pitch.draw(ax=ax_pitch)

    if not final_third_passes.empty:
        try:
            bs = pitch.bin_statistic(
                final_third_passes["pass_end_x"], final_third_passes["pass_end_y"],
                statistic="count", bins=(8, 6),
            )
            pitch.heatmap(bs, ax=ax_pitch, cmap=_CMAP, edgecolors="none", alpha=0.8)
        except Exception:
            pass
        pitch.scatter(
            final_third_passes["pass_end_x"], final_third_passes["pass_end_y"],
            ax=ax_pitch, s=18, c=color, alpha=0.6, zorder=4,
        )
    else:
        ax_pitch.text(60, 40, "No final-third passes", ha="center",
                      fontsize=12, color=TEXT_MUTED)

    ax_pitch.set_title(
        f"Passes into Final Third ({stats['final_third_passes']})",
        fontsize=FONT_LABEL, color=TEXT_PRIMARY, fontweight="bold", pad=10,
    )

    fig.suptitle(f"Build-up Analysis — {team}",
                 fontsize=FONT_TITLE, color=TEXT_PRIMARY, fontweight="bold", y=1.01)

    if save_path is None:
        safe = team.replace(" ", "_")[:20]
        save_path = f"data/charts/buildup_origins_{safe}.png"

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BG_DARK)
    plt.close(fig)
    logger.info(f"Build-up origins saved: {save_path}")
    return save_path


def plot_possession_chains(
    events: pd.DataFrame,
    team: str,
    n_chains: int = 6,
    color: str = ACCENT_GREEN,
    save_path: Optional[str] = None,
) -> Optional[str]:
    """Visualize the top N possession chains (most passes) on a pitch."""
    chains = get_possession_chains(events, team, min_passes=4)

    # Sort by length and take top N
    chains = sorted(chains, key=len, reverse=True)[:n_chains]

    pitch = make_pitch()
    fig, ax = pitch.draw(figsize=(14, 9))
    fig.patch.set_facecolor(BG_DARK)

    if not chains:
        ax.text(60, 40, "No possession chains (4+ passes) found",
                ha="center", fontsize=14, color=TEXT_MUTED)
    else:
        palette = [ACCENT_GREEN, ACCENT_CYAN, ACCENT_ORANGE, ACCENT_PURPLE,
                   ACCENT_RED, ACCENT_BLUE]
        for i, chain in enumerate(chains):
            c = palette[i % len(palette)]
            # Draw each pass as an arrow
            pitch.arrows(
                chain["loc_x"], chain["loc_y"],
                chain["pass_end_x"], chain["pass_end_y"],
                ax=ax, width=1.5, headwidth=4, headlength=4,
                color=c, alpha=0.7, zorder=3,
            )
            # Mark chain start
            pitch.scatter(
                [chain["loc_x"].iloc[0]], [chain["loc_y"].iloc[0]],
                ax=ax, s=80, c=c, zorder=5, marker="D", edgecolors="white", linewidth=0.8,
            )
            # Minute label
            ax.text(
                chain["loc_x"].iloc[0] - 2, chain["loc_y"].iloc[0] + 3,
                f"{int(chain['minute'].iloc[0])}'",
                fontsize=6, color=c, fontweight="bold", zorder=6,
            )

    fig.text(0.5, 0.96, f"Possession Chains — {team}",
             ha="center", fontsize=FONT_TITLE, fontweight="bold", color=TEXT_PRIMARY)
    chain_count = len(chains)
    fig.text(0.5, 0.92,
             f"Top {chain_count} chains of 4+ consecutive passes  ·  ◆ = chain start",
             ha="center", fontsize=FONT_SUBTITLE, color=TEXT_MUTED)

    if save_path is None:
        safe = team.replace(" ", "_")[:20]
        save_path = f"data/charts/buildup_chains_{safe}.png"

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BG_DARK)
    plt.close(fig)
    logger.info(f"Possession chains saved: {save_path}")
    return save_path
