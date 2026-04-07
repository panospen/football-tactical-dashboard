"""
Recruitment / Player Similarity
Build a per-90 stat pool for a full season, then rank players by
cosine similarity to a reference player's profile.
"""

import logging
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Callable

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
from src.analysis.season import (
    _extract_raw_stats, SEASON_BOUNDS_LOW, SEASON_BOUNDS_HIGH, _short_name,
)
from src.analysis.radar import PARAM_KEYS, PARAM_LABELS, get_minutes_played
from src.viz.theme import (
    BG_DARK, BG_PITCH, BG_CARD,
    TEXT_PRIMARY, TEXT_SECONDARY, TEXT_MUTED, TEXT_DARK,
    LINE_GRID, LINE_PITCH,
    ACCENT_GREEN, ACCENT_RED, ACCENT_CYAN, ACCENT_ORANGE, ACCENT_BLUE, ACCENT_GOLD,
    FONT_TITLE, FONT_SUBTITLE, FONT_LABEL, FONT_SMALL,
    axis_style,
)

logger = logging.getLogger(__name__)

POOL_CACHE = Path("data/cache/pools")
POOL_CACHE.mkdir(parents=True, exist_ok=True)

RAW_STAT_COLS = [
    "minutes", "goals", "shots", "xg", "passes", "completed_passes",
    "prog_passes", "key_passes", "carries", "dribbles", "pressures", "tackles",
]


# ── Pool building ─────────────────────────────────────────

def build_player_pool(
    competition: str,
    season: str,
    min_minutes: float = 200.0,
    progress_cb: Optional[Callable[[float], None]] = None,
) -> pd.DataFrame:
    """
    Build a DataFrame of season per-90 stats for every player in the season
    who accumulated at least `min_minutes`.

    The full pool (all players, all minutes) is cached per (competition, season)
    so that changing the `min_minutes` slider never triggers a full rebuild.
    The minutes filter is applied after loading the cache.

    Returns DataFrame indexed by player with columns = PARAM_KEYS + metadata.
    """
    # Cache key is independent of min_minutes — one file per competition/season
    cache_key  = f"{competition}_{season}".replace("/", "_").replace(" ", "_")
    cache_file = POOL_CACHE / f"pool_{cache_key}.parquet"

    if cache_file.exists():
        logger.info(f"Loading cached player pool: {cache_file}")
        full_pool = pd.read_parquet(cache_file)
        return full_pool[full_pool["total_minutes"] >= min_minutes]

    matches   = get_available_matches(competition, season)
    match_ids = matches["match_id"].tolist()
    n         = len(match_ids)

    # Dict: player → list of raw stat dicts (one per match)
    player_matches: Dict[str, List[Dict]] = {}
    player_team:    Dict[str, str]        = {}

    for i, mid in enumerate(match_ids):
        if progress_cb:
            progress_cb(i / n)
        try:
            ev = get_match_events(int(mid))
            players_in_match = ev["player"].dropna().unique()

            for player in players_in_match:
                raw = _extract_raw_stats(ev, player)
                if raw is None:
                    continue
                if player not in player_matches:
                    player_matches[player] = []
                    team_vals = ev[ev["player"] == player]["team"].dropna()
                    player_team[player] = team_vals.iloc[0] if not team_vals.empty else "Unknown"
                player_matches[player].append(raw)

        except Exception as exc:
            logger.warning(f"Pool build: could not process match {mid}: {exc}")

    if progress_cb:
        progress_cb(1.0)

    rows = []
    for player, match_list in player_matches.items():
        df_p = pd.DataFrame(match_list)
        total_minutes = df_p["minutes"].sum()
        # No minutes filter here — store everyone, filter at query time
        scale = 90.0 / max(total_minutes, 1.0)
        totals = {k: df_p[k].sum() for k in RAW_STAT_COLS if k in df_p.columns}

        n_passes   = totals.get("passes", 0)
        n_comp     = totals.get("completed_passes", 0)
        n_shots    = totals.get("shots", 0)
        xg_total   = totals.get("xg", 0.0)
        pass_acc   = round(n_comp / n_passes * 100, 1) if n_passes > 0 else 0.0
        xg_per_sh  = round(xg_total / n_shots, 3)    if n_shots  > 0 else 0.0

        rows.append({
            "player":           player,
            "team":             player_team.get(player, "Unknown"),
            "matches_played":   len(match_list),
            "total_minutes":    round(total_minutes, 1),
            # per-90 stats
            "goals_p90":        round(totals.get("goals",      0) * scale, 2),
            "shots_p90":        round(n_shots                     * scale, 2),
            "xg_p90":           round(xg_total                    * scale, 2),
            "xg_per_shot":      xg_per_sh,
            "passes_p90":       round(n_passes                    * scale, 1),
            "pass_acc_pct":     pass_acc,
            "prog_passes_p90":  round(totals.get("prog_passes", 0) * scale, 2),
            "key_passes_p90":   round(totals.get("key_passes",  0) * scale, 2),
            "carries_p90":      round(totals.get("carries",     0) * scale, 1),
            "dribbles_p90":     round(totals.get("dribbles",    0) * scale, 2),
            "pressures_p90":    round(totals.get("pressures",   0) * scale, 1),
            "tackles_p90":      round(totals.get("tackles",     0) * scale, 2),
        })

    pool = pd.DataFrame(rows).set_index("player") if rows else pd.DataFrame()
    if not pool.empty:
        pool.to_parquet(cache_file)
        logger.info(f"Player pool cached: {cache_file} ({len(pool)} players)")

    return pool


# ── Similarity ────────────────────────────────────────────

def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors (no sklearn needed)."""
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 1e-9 else 0.0


def find_similar_players(
    reference_player: str,
    pool: pd.DataFrame,
    n_results: int = 10,
    exclude_same_team: bool = False,
) -> pd.DataFrame:
    """
    Rank all players in `pool` by cosine similarity to `reference_player`.

    The stat vector is min-max normalised within the pool so every dimension
    contributes equally regardless of raw scale.

    Returns a DataFrame sorted by similarity (descending), excluding the
    reference player themselves.
    """
    if reference_player not in pool.index:
        raise ValueError(
            f"'{reference_player}' not found in pool. "
            "They may have played fewer than the minimum minutes threshold."
        )

    stat_cols = [c for c in PARAM_KEYS if c in pool.columns]
    X = pool[stat_cols].fillna(0).values.astype(float)

    # Min-max normalise across the pool
    col_min = X.min(axis=0)
    col_max = X.max(axis=0)
    rng     = np.where((col_max - col_min) > 1e-9, col_max - col_min, 1.0)
    X_norm  = (X - col_min) / rng

    ref_idx  = pool.index.get_loc(reference_player)
    ref_vec  = X_norm[ref_idx]

    scores = np.array([_cosine_similarity(ref_vec, X_norm[i]) for i in range(len(X_norm))])

    result = pool.copy()
    result["similarity"] = scores
    result = result.drop(index=reference_player, errors="ignore")

    if exclude_same_team:
        ref_team = pool.at[reference_player, "team"]
        result = result[result["team"] != ref_team]

    result = result.sort_values("similarity", ascending=False).head(n_results)
    result["similarity_pct"] = (result["similarity"] * 100).round(1)
    return result


# ── Visualisations ────────────────────────────────────────

def plot_similarity_bars(
    reference_player: str,
    similar: pd.DataFrame,
    save_path: Optional[str] = None,
) -> Optional[str]:
    """
    Horizontal bar chart: top similar players ranked by similarity score,
    coloured by team.
    """
    if similar.empty:
        return None

    df = similar.head(10).iloc[::-1]  # reverse so best is at top
    short_ref = _short_name(reference_player)

    # Assign a colour per team (cycle through palette)
    teams   = df["team"].unique().tolist()
    palette = [ACCENT_GREEN, ACCENT_CYAN, ACCENT_ORANGE, ACCENT_BLUE,
               ACCENT_RED, ACCENT_GOLD, "#c084fc", "#fb7185", "#34d399", "#f472b6"]
    team_color = {t: palette[i % len(palette)] for i, t in enumerate(teams)}

    bar_colors = [team_color[t] for t in df["team"]]
    labels     = [_short_name(p) for p in df.index]
    scores     = df["similarity_pct"].values

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor(BG_DARK)
    ax.set_facecolor(BG_PITCH)

    bars = ax.barh(labels, scores, color=bar_colors, alpha=0.85,
                   height=0.6, edgecolor="none", zorder=3)

    # Value labels
    for bar, val, team in zip(bars, scores, df["team"]):
        ax.text(val + 0.3, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%  ({team.split()[-1]})",
                va="center", fontsize=FONT_SMALL, color=TEXT_PRIMARY)

    ax.set_xlabel("Cosine Similarity %", color=TEXT_SECONDARY, fontsize=FONT_LABEL)
    ax.set_xlim(0, min(scores.max() + 12, 105))
    axis_style(ax, grid_axis="x")
    ax.tick_params(axis="y", labelsize=FONT_LABEL, colors=TEXT_PRIMARY)
    ax.spines["left"].set_visible(False)

    fig.text(0.5, 0.97, f"Most Similar Players to {short_ref}",
             ha="center", fontsize=FONT_TITLE, fontweight="bold", color=TEXT_PRIMARY)
    fig.text(0.5, 0.93,
             "Cosine similarity on per-90 normalised stats  ·  100% = identical profile",
             ha="center", fontsize=FONT_SUBTITLE, color=TEXT_MUTED)

    plt.tight_layout(rect=[0, 0, 1, 0.91])

    if save_path is None:
        safe = reference_player.replace(" ", "_")[:20]
        save_path = f"data/charts/recruit_bars_{safe}.png"

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BG_DARK)
    plt.close(fig)
    logger.info(f"Similarity bars saved: {save_path}")
    return save_path


def plot_recruitment_radar(
    reference_player: str,
    reference_stats: Dict,
    similar: pd.DataFrame,
    pool: pd.DataFrame,
    n_overlay: int = 3,
    save_path: Optional[str] = None,
) -> Optional[str]:
    """
    Radar overlay: reference player + top N similar players.
    """
    candidates = similar.head(n_overlay)
    if candidates.empty:
        return None

    radar = Radar(
        PARAM_LABELS,
        SEASON_BOUNDS_LOW,
        SEASON_BOUNDS_HIGH,
        num_rings=4,
        ring_width=1,
        center_circle_radius=1,
    )

    fig, ax = radar.setup_axis(figsize=(9, 9), facecolor=BG_DARK)
    fig.patch.set_facecolor(BG_DARK)
    radar.draw_circles(ax=ax, facecolor=BG_PITCH, edgecolor=LINE_GRID, lw=0.8, alpha=0.5)

    ref_vals = [
        max(lo, min(hi, float(reference_stats.get(k, 0))))
        for k, lo, hi in zip(PARAM_KEYS, SEASON_BOUNDS_LOW, SEASON_BOUNDS_HIGH)
    ]

    palette = [ACCENT_GREEN, ACCENT_CYAN, ACCENT_ORANGE, ACCENT_RED]

    # Reference player
    _, _, verts = radar.draw_radar(
        ref_vals, ax=ax,
        kwargs_radar={"facecolor": ACCENT_GREEN, "alpha": 0.25},
        kwargs_rings={"facecolor": "none", "alpha": 0.0},
    )
    radar.draw_radar_solid(ref_vals, ax=ax,
        kwargs={"color": ACCENT_GREEN, "linewidth": 2.4, "alpha": 0.95, "zorder": 5})
    ax.scatter(verts[:, 0], verts[:, 1], s=26, c=ACCENT_GREEN,
               zorder=6, edgecolors="white", linewidths=0.6)

    # Similar players
    legend_patches = [
        plt.matplotlib.patches.Patch(
            facecolor=ACCENT_GREEN, alpha=0.7, label=_short_name(reference_player)
        )
    ]
    for i, (player, row) in enumerate(candidates.iterrows()):
        color = palette[i + 1]
        p_vals = [
            max(lo, min(hi, float(pool.at[player, k]) if k in pool.columns else 0))
            for k, lo, hi in zip(PARAM_KEYS, SEASON_BOUNDS_LOW, SEASON_BOUNDS_HIGH)
        ]
        _, _, verts_p = radar.draw_radar(
            p_vals, ax=ax,
            kwargs_radar={"facecolor": color, "alpha": 0.12},
            kwargs_rings={"facecolor": "none", "alpha": 0.0},
        )
        radar.draw_radar_solid(p_vals, ax=ax,
            kwargs={"color": color, "linewidth": 1.8, "alpha": 0.80, "zorder": 4})
        ax.scatter(verts_p[:, 0], verts_p[:, 1], s=18, c=color,
                   zorder=5, edgecolors="white", linewidths=0.4)

        sim_pct = row.get("similarity_pct", 0)
        legend_patches.append(
            plt.matplotlib.patches.Patch(
                facecolor=color, alpha=0.7,
                label=f"{_short_name(player)}  ({sim_pct:.1f}%)"
            )
        )

    radar.draw_range_labels(ax=ax, fontsize=6.5, color=TEXT_MUTED, zorder=2)
    radar.draw_param_labels(ax=ax, fontsize=FONT_SMALL, color=TEXT_PRIMARY, fontweight="bold")

    ax.legend(
        handles=legend_patches,
        loc="lower center", bbox_to_anchor=(0.5, -0.14),
        ncol=2, fontsize=FONT_LABEL,
        facecolor=BG_CARD, edgecolor=LINE_GRID, labelcolor=TEXT_PRIMARY,
    )

    fig.text(0.5, 0.97, f"Recruitment Radar — {_short_name(reference_player)}",
             ha="center", fontsize=FONT_TITLE, fontweight="bold", color=TEXT_PRIMARY)
    fig.text(0.5, 0.935, "Reference vs top similar players  ·  per-90 normalised",
             ha="center", fontsize=FONT_SUBTITLE, color=TEXT_MUTED)

    if save_path is None:
        safe = reference_player.replace(" ", "_")[:20]
        save_path = f"data/charts/recruit_radar_{safe}.png"

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight", pad_inches=0.3, facecolor=BG_DARK)
    plt.close(fig)
    logger.info(f"Recruitment radar saved: {save_path}")
    return save_path


def plot_player_map(
    reference_player: str,
    pool: pd.DataFrame,
    similar: pd.DataFrame,
    save_path: Optional[str] = None,
) -> Optional[str]:
    """
    2-D PCA scatter of all players in the pool.
    Reference = large star, similar = highlighted dots, rest = small grey dots.
    """
    if pool.empty:
        return None

    stat_cols = [c for c in PARAM_KEYS if c in pool.columns]
    X = pool[stat_cols].fillna(0).values.astype(float)

    # Min-max normalise
    col_min = X.min(axis=0)
    col_max = X.max(axis=0)
    rng     = np.where((col_max - col_min) > 1e-9, col_max - col_min, 1.0)
    X_norm  = (X - col_min) / rng

    # PCA (2 components, manual — no sklearn)
    X_centered = X_norm - X_norm.mean(axis=0)
    cov        = np.cov(X_centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order      = np.argsort(eigvals)[::-1]
    components = eigvecs[:, order[:2]]
    coords     = X_centered @ components  # (n_players, 2)

    players = pool.index.tolist()
    idx_map = {p: i for i, p in enumerate(players)}

    fig, ax = plt.subplots(figsize=(12, 8))
    fig.patch.set_facecolor(BG_DARK)
    ax.set_facecolor(BG_PITCH)

    sim_names = set(similar.index.tolist())

    # Background players
    for i, player in enumerate(players):
        if player == reference_player or player in sim_names:
            continue
        ax.scatter(coords[i, 0], coords[i, 1],
                   s=18, c=TEXT_DARK, alpha=0.5, zorder=2)

    # Similar players
    palette = [ACCENT_CYAN, ACCENT_ORANGE, ACCENT_BLUE, ACCENT_RED,
               ACCENT_GOLD, "#c084fc", "#fb7185", "#34d399", "#f472b6", "#60a5fa"]
    for rank, (player, row) in enumerate(similar.iterrows()):
        if player not in idx_map:
            continue
        i     = idx_map[player]
        color = palette[rank % len(palette)]
        ax.scatter(coords[i, 0], coords[i, 1],
                   s=90, c=color, alpha=0.9, zorder=4,
                   edgecolors="white", linewidths=0.8)
        short = _short_name(player)
        sim   = row.get("similarity_pct", 0)
        txt   = ax.text(coords[i, 0] + 0.015, coords[i, 1] + 0.015,
                        f"{short} {sim:.0f}%",
                        fontsize=6, color=color, fontweight="bold", zorder=5)
        txt.set_path_effects([pe.withStroke(linewidth=2, foreground=BG_DARK)])

    # Reference player
    if reference_player in idx_map:
        ri = idx_map[reference_player]
        ax.scatter(coords[ri, 0], coords[ri, 1],
                   s=320, c=ACCENT_GREEN, marker="*", zorder=6,
                   edgecolors="white", linewidths=1.0)
        txt = ax.text(coords[ri, 0] + 0.015, coords[ri, 1] + 0.015,
                      _short_name(reference_player),
                      fontsize=8, color=ACCENT_GREEN, fontweight="bold", zorder=7)
        txt.set_path_effects([pe.withStroke(linewidth=2.5, foreground=BG_DARK)])

    axis_style(ax, grid_axis="both")
    ax.set_xlabel("PC 1", color=TEXT_SECONDARY, fontsize=FONT_LABEL)
    ax.set_ylabel("PC 2", color=TEXT_SECONDARY, fontsize=FONT_LABEL)

    fig.text(0.5, 0.97, "Player Profile Map (PCA)",
             ha="center", fontsize=FONT_TITLE, fontweight="bold", color=TEXT_PRIMARY)
    fig.text(0.5, 0.93,
             "★ = reference player  ·  coloured = most similar  ·  grey = rest of pool",
             ha="center", fontsize=FONT_SUBTITLE, color=TEXT_MUTED)

    plt.tight_layout(rect=[0, 0, 1, 0.91])

    if save_path is None:
        safe = reference_player.replace(" ", "_")[:20]
        save_path = f"data/charts/recruit_map_{safe}.png"

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BG_DARK)
    plt.close(fig)
    logger.info(f"Player map saved: {save_path}")
    return save_path
