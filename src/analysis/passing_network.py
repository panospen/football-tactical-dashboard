"""
Passing Network Analysis
Builds and visualizes passing networks from StatsBomb event data.
"""

import logging
from typing import Optional, Tuple, Dict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from mplsoccer import Pitch
import networkx as nx

from src.data.loader import extract_locations, get_match_teams
from src.viz.theme import *

logger = logging.getLogger(__name__)


def build_passing_network(
    events: pd.DataFrame,
    team: str,
    min_passes: int = 3,
) -> Tuple[Dict, pd.DataFrame, nx.DiGraph]:
    """Build a passing network for a team from match events.

    Args:
        events: Match events DataFrame
        team: Team name to analyze
        min_passes: Minimum passes between two players to show connection

    Returns:
        Tuple of (player_positions, pass_pairs, network_graph)
    """
    team_events = events[events["team"] == team].copy()
    team_events = extract_locations(team_events)

    # Get passes
    passes = team_events[
        (team_events["type"] == "Pass") &
        (team_events["pass_outcome"].isna())  # Completed passes only
    ].copy()

    if passes.empty:
        logger.warning(f"No completed passes found for {team}")
        return {}, pd.DataFrame(), nx.DiGraph()

    # Get recipient from pass_recipient
    if "pass_recipient" not in passes.columns:
        logger.warning("No pass_recipient column found")
        return {}, pd.DataFrame(), nx.DiGraph()

    # Calculate average positions
    player_positions = {}
    for player in passes["player"].unique():
        player_passes = passes[passes["player"] == player]
        avg_x = player_passes["loc_x"].mean()
        avg_y = player_passes["loc_y"].mean()
        total = len(player_passes)
        player_positions[player] = {
            "x": avg_x, "y": avg_y, "passes": total,
        }

    # Also add recipients' positions
    for player in passes["pass_recipient"].dropna().unique():
        if player not in player_positions:
            received = passes[passes["pass_recipient"] == player]
            if "pass_end_x" in received.columns:
                avg_x = received["pass_end_x"].mean()
                avg_y = received["pass_end_y"].mean()
            else:
                # Use their own passing positions if available
                own_passes = passes[passes["player"] == player]
                if not own_passes.empty:
                    avg_x = own_passes["loc_x"].mean()
                    avg_y = own_passes["loc_y"].mean()
                else:
                    continue
            player_positions[player] = {
                "x": avg_x, "y": avg_y, "passes": 0,
            }

    # Count pass pairs
    pass_pairs = (
        passes.groupby(["player", "pass_recipient"])
        .size()
        .reset_index(name="pass_count")
    )
    pass_pairs = pass_pairs[pass_pairs["pass_count"] >= min_passes]

    # Build networkx graph
    G = nx.DiGraph()
    for player, pos in player_positions.items():
        G.add_node(player, x=pos["x"], y=pos["y"], passes=pos["passes"])

    for _, row in pass_pairs.iterrows():
        G.add_edge(row["player"], row["pass_recipient"], weight=row["pass_count"])

    return player_positions, pass_pairs, G


def get_network_stats(G: nx.DiGraph) -> Dict:
    """Calculate network statistics.

    Returns:
        Dict with betweenness centrality, degree centrality, etc.
    """
    if len(G.nodes) == 0:
        return {}

    stats = {
        "betweenness": nx.betweenness_centrality(G, weight="weight"),
        "degree": nx.degree_centrality(G),
        "in_degree": nx.in_degree_centrality(G),
        "out_degree": nx.out_degree_centrality(G),
    }

    # Find key players
    if stats["betweenness"]:
        stats["most_central"] = max(stats["betweenness"], key=stats["betweenness"].get)
    if stats["in_degree"]:
        stats["most_received"] = max(stats["in_degree"], key=stats["in_degree"].get)
    if stats["out_degree"]:
        stats["most_distributed"] = max(stats["out_degree"], key=stats["out_degree"].get)

    return stats


def plot_passing_network(
    events: pd.DataFrame,
    team: str,
    min_passes: int = 3,
    title: Optional[str] = None,
    save_path: Optional[str] = None,
) -> Optional[str]:
    """Generate a passing network visualization.

    Args:
        events: Match events DataFrame
        team: Team name
        min_passes: Minimum passes to show connection
        title: Custom title
        save_path: Path to save image

    Returns:
        Path to saved image
    """
    positions, pairs, G = build_passing_network(events, team, min_passes)

    if not positions or pairs.empty:
        logger.warning(f"Not enough data to plot passing network for {team}")
        return None

    # Create figure
    pitch = make_pitch()
    fig, ax = pitch.draw(figsize=(14, 9))
    fig.patch.set_facecolor(BG_DARK)

    # Normalize values for sizing
    max_passes = max(p["passes"] for p in positions.values()) if positions else 1
    max_pair = pairs["pass_count"].max() if not pairs.empty else 1

    # Draw pass connections
    for _, row in pairs.iterrows():
        passer = row["player"]
        receiver = row["pass_recipient"]

        if passer in positions and receiver in positions:
            x_start = positions[passer]["x"]
            y_start = positions[passer]["y"]
            x_end = positions[receiver]["x"]
            y_end = positions[receiver]["y"]

            width = (row["pass_count"] / max_pair) * 5 + 0.5
            alpha = (row["pass_count"] / max_pair) * 0.55 + 0.15

            ax.plot(
                [x_start, x_end], [y_start, y_end],
                color=ACCENT_GREEN, linewidth=width, alpha=alpha,
                solid_capstyle="round", zorder=2,
            )

    # Draw player nodes with glow
    for player, pos in positions.items():
        size = (pos["passes"] / max_passes) * 1300 + 200
        glow_scatter(ax, pos["x"], pos["y"], size, ACCENT_GREEN, zorder=3)

        name_parts = player.split()
        short_name = name_parts[-1] if len(name_parts) > 1 else player
        if len(short_name) > 12:
            short_name = short_name[:10] + "."

        txt = ax.annotate(
            short_name, (pos["x"], pos["y"]),
            textcoords="offset points", xytext=(0, -18),
            ha="center", fontsize=FONT_SMALL,
            color=TEXT_PRIMARY, fontweight="bold", zorder=5,
        )
        txt.set_path_effects([pe.withStroke(linewidth=2.5, foreground=BG_DARK)])

    # Network stats
    stats = get_network_stats(G)

    # Title
    display_title = title or f"Passing Network — {team}"
    fig.text(0.5, 0.96, display_title, ha="center", fontsize=FONT_TITLE,
             fontweight="bold", color=TEXT_PRIMARY)

    # Subtitle with stats
    total_passes = sum(p["passes"] for p in positions.values())
    subtitle_parts = [f"{total_passes} passes shown"]
    if "most_central" in stats:
        name = stats["most_central"].split()[-1]
        subtitle_parts.append(f"Most central: {name}")
    if "most_distributed" in stats:
        name = stats["most_distributed"].split()[-1]
        subtitle_parts.append(f"Most passes: {name}")

    fig.text(0.5, 0.92, "  ·  ".join(subtitle_parts), ha="center",
             fontsize=FONT_SUBTITLE, color=TEXT_MUTED)

    # Legend
    fig.text(0.12, 0.04, "Node size = total passes", fontsize=FONT_SMALL, color=TEXT_DARK)
    fig.text(0.45, 0.04, "Line thickness = passes between pair", fontsize=FONT_SMALL, color=TEXT_DARK)
    fig.text(0.82, 0.04, f"Min {min_passes} passes", fontsize=FONT_SMALL, color=TEXT_DARK)

    # Save
    if save_path is None:
        safe_name = team.replace(" ", "_")[:20]
        save_path = f"data/charts/passnet_{safe_name}.png"

    from pathlib import Path
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BG_DARK)
    plt.close(fig)

    logger.info(f"Passing network saved: {save_path}")
    return save_path


def plot_dual_passing_network(
    events: pd.DataFrame,
    min_passes: int = 3,
    title: Optional[str] = None,
    save_path: Optional[str] = None,
) -> Optional[str]:
    """Generate side-by-side passing networks for both teams.

    Args:
        events: Match events DataFrame
        min_passes: Minimum passes to show
        title: Custom title
        save_path: Path to save

    Returns:
        Path to saved image
    """
    home_team, away_team = get_match_teams(events)

    home_pos, home_pairs, home_G = build_passing_network(events, home_team, min_passes)
    away_pos, away_pairs, away_G = build_passing_network(events, away_team, min_passes)

    if not home_pos and not away_pos:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(24, 10))
    fig.patch.set_facecolor(BG_DARK)

    for idx, (team, positions, pairs, G, color) in enumerate([
        (home_team, home_pos, home_pairs, home_G, ACCENT_GREEN),
        (away_team, away_pos, away_pairs, away_G, ACCENT_CYAN),
    ]):
        ax = axes[idx]

        make_pitch().draw(ax=ax)

        if not positions or pairs.empty:
            ax.text(60, 40, "No data", ha="center", fontsize=14, color=TEXT_MUTED)
            ax.set_title(team, fontsize=FONT_TITLE, color=TEXT_PRIMARY, fontweight="bold", pad=15)
            continue

        max_passes = max(p["passes"] for p in positions.values()) if positions else 1
        max_pair = pairs["pass_count"].max() if not pairs.empty else 1

        # Connections
        for _, row in pairs.iterrows():
            passer = row["player"]
            receiver = row["pass_recipient"]
            if passer in positions and receiver in positions:
                width = (row["pass_count"] / max_pair) * 5 + 0.5
                alpha = (row["pass_count"] / max_pair) * 0.55 + 0.15
                ax.plot(
                    [positions[passer]["x"], positions[receiver]["x"]],
                    [positions[passer]["y"], positions[receiver]["y"]],
                    color=color, linewidth=width, alpha=alpha,
                    solid_capstyle="round", zorder=2,
                )

        # Nodes with glow
        for player, pos in positions.items():
            size = (pos["passes"] / max_passes) * 1100 + 150
            glow_scatter(ax, pos["x"], pos["y"], size, color, zorder=3)
            name = player.split()[-1][:10]
            txt = ax.annotate(
                name, (pos["x"], pos["y"]),
                textcoords="offset points", xytext=(0, -15),
                ha="center", fontsize=7, color=TEXT_PRIMARY, fontweight="bold", zorder=5,
            )
            txt.set_path_effects([pe.withStroke(linewidth=2.5, foreground=BG_DARK)])

        # Team title
        stats = get_network_stats(G)
        total = sum(p["passes"] for p in positions.values())
        ax.set_title(f"{team}\n{total} passes", fontsize=14,
                     color=color, fontweight="bold", pad=10)

    # Main title
    display_title = title or f"{home_team} vs {away_team} — Passing Networks"
    fig.suptitle(display_title, fontsize=FONT_TITLE, color=TEXT_PRIMARY,
                 fontweight="bold", y=0.98)

    plt.tight_layout(rect=[0, 0.03, 1, 0.94])

    if save_path is None:
        save_path = "data/charts/passnet_dual.png"

    from pathlib import Path
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BG_DARK)
    plt.close(fig)

    logger.info(f"Dual passing network saved: {save_path}")
    return save_path


# ── Quick test ──────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from src.data.loader import get_match_events, get_available_matches

    # Get a Barcelona match
    matches = get_available_matches("La Liga", "2020/2021")
    barca_matches = matches[
        matches["home_team"].str.contains("Barcelona", case=False) |
        matches["away_team"].str.contains("Barcelona", case=False)
    ]

    if not barca_matches.empty:
        match_id = barca_matches.iloc[0]["match_id"]
        print(f"Analyzing: {barca_matches.iloc[0]['display_name']}")

        events = get_match_events(match_id)

        # Single network
        path = plot_passing_network(events, "Barcelona")
        print(f"Single network: {path}")

        # Dual network
        path = plot_dual_passing_network(events)
        print(f"Dual network: {path}")
    else:
        print("No Barcelona matches found")
