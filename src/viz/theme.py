"""
Dark Theme Constants + Shared Helpers
Consistent dark theme and pitch factory across all visualizations.
"""

from matplotlib.colors import LinearSegmentedColormap

# ── Backgrounds ──────────────────────────────────────────
BG_DARK  = "#0f172a"
BG_CARD  = "#111827"
BG_PITCH = "#0d1520"   # very slightly blue-tinted dark

# ── Pitch lines ──────────────────────────────────────────
LINE_PITCH = "#253a52"  # brighter than before → visible but not distracting
LINE_GRID  = "#1e293b"

# ── Accent colours ───────────────────────────────────────
ACCENT_GREEN  = "#00f5a0"
ACCENT_CYAN   = "#00d9f5"
ACCENT_ORANGE = "#f59e0b"
ACCENT_RED    = "#ef4444"
ACCENT_BLUE   = "#3b82f6"
ACCENT_PURPLE = "#a855f7"
ACCENT_GOLD   = "#fbbf24"

# ── Text ─────────────────────────────────────────────────
TEXT_PRIMARY   = "#e2e8f0"
TEXT_SECONDARY = "#94a3b8"
TEXT_MUTED     = "#64748b"
TEXT_DARK      = "#475569"

# ── Team defaults ────────────────────────────────────────
TEAM_HOME = "#00f5a0"
TEAM_AWAY = "#ef4444"

# ── Legacy list (kept for compatibility) ─────────────────
HEATMAP_COLORS = [BG_DARK, "#1e3a5f", ACCENT_BLUE, ACCENT_GREEN, ACCENT_ORANGE, ACCENT_RED]

# ── Professional colormaps ───────────────────────────────
CMAP_HEAT = LinearSegmentedColormap.from_list("tactical_heat", [
    (0.00, "#0d1520"),   # pitch background — empty zones invisible
    (0.12, "#1e1040"),   # deep indigo
    (0.30, "#4c1d95"),   # violet
    (0.52, "#0369a1"),   # sky blue
    (0.72, "#06b6d4"),   # cyan
    (0.88, "#f59e0b"),   # amber
    (1.00, "#ef4444"),   # red — hottest
], N=256)

CMAP_GREEN_HEAT = LinearSegmentedColormap.from_list("player_heat", [
    (0.00, "#0d1520"),
    (0.20, "#052e16"),
    (0.50, "#065f46"),
    (0.75, "#059669"),
    (1.00, "#00f5a0"),
], N=256)

# ── Font sizes ───────────────────────────────────────────
FONT_TITLE    = 18
FONT_SUBTITLE = 12
FONT_LABEL    = 10
FONT_SMALL    = 8


# ── Shared helpers ───────────────────────────────────────

def make_pitch(line_color=None, pitch_color=None, **kwargs):
    """Return a consistently styled mplsoccer Pitch.
    Adds corner arcs and box goals automatically.
    """
    from mplsoccer import Pitch
    defaults = dict(
        pitch_type="statsbomb",
        pitch_color=pitch_color if pitch_color is not None else BG_PITCH,
        line_color=line_color if line_color is not None else LINE_PITCH,
        linewidth=1.2,
        corner_arcs=True,
        goal_type="box",
    )
    defaults.update(kwargs)
    return Pitch(**defaults)


def axis_style(ax, grid_axis="y"):
    """Apply consistent dark styling to a non-pitch matplotlib axis."""
    ax.set_facecolor(BG_CARD)
    ax.tick_params(colors=TEXT_MUTED, labelsize=FONT_SMALL)
    for spine in ax.spines.values():
        spine.set_color(LINE_GRID)
        spine.set_linewidth(0.8)
    ax.set_axisbelow(True)
    if "y" in grid_axis:
        ax.yaxis.grid(True, color=LINE_GRID, linewidth=0.6, alpha=0.5)
    if "x" in grid_axis:
        ax.xaxis.grid(True, color=LINE_GRID, linewidth=0.6, alpha=0.5)


def glow_scatter(ax, x, y, size, color, zorder=3, edge="white", edge_lw=1.5):
    """Draw a scatter point with a soft glow halo underneath."""
    for gfactor, galpha in [(3.8, 0.04), (2.4, 0.09), (1.6, 0.16)]:
        ax.scatter(x, y, s=size * gfactor, c=color,
                   alpha=galpha, zorder=zorder - 1, linewidths=0)
    ax.scatter(x, y, s=size, c=color,
               edgecolors=edge, linewidth=edge_lw,
               zorder=zorder, alpha=0.95)


def label_with_outline(ax, x, y, text, **kwargs):
    """Annotate with a dark stroke outline for readability over busy backgrounds."""
    import matplotlib.patheffects as pe
    txt = ax.text(x, y, text, **kwargs)
    txt.set_path_effects([pe.withStroke(linewidth=2.5, foreground=BG_DARK)])
    return txt
