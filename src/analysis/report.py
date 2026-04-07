"""
PDF Match Report
Generates a multi-page PDF report for a single match using fpdf2.
"""

import logging
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict

import unicodedata
import pandas as pd

from src.data.loader import get_match_events, get_match_teams, extract_locations
from src.analysis.pressing import compute_ppda, compute_pressing_height, plot_dual_pressing, plot_ppda_bars
from src.analysis.shooting import get_shot_stats, plot_shot_map, plot_xg_timeline, plot_xg_comparison
from src.analysis.passing_network import plot_passing_network, build_passing_network, get_network_stats
from src.analysis.buildup import get_buildup_stats, plot_progressive_map
from src.viz.theme import ACCENT_GREEN, ACCENT_RED

logger = logging.getLogger(__name__)

# ── Colour palette (RGB tuples) ───────────────────────────
def _a(text: str) -> str:
    """Transliterate accented characters to ASCII for fpdf core fonts."""
    return unicodedata.normalize("NFKD", str(text)).encode("latin-1", "ignore").decode("latin-1")


C_BG        = (8,   12,  20)
C_CARD      = (15,  22,  40)
C_BORDER    = (30,  50,  80)
C_WHITE     = (255, 255, 255)
C_MUTED     = (100, 130, 170)
C_GREEN     = (0,   245, 160)
C_RED       = (239, 68,  68)
C_GOLD      = (251, 191, 36)
C_HEADING   = (180, 220, 255)


# ── PDF builder ───────────────────────────────────────────

def generate_match_report(
    match_id: int,
    save_path: Optional[str] = None,
    min_passes: int = 3,
) -> str:
    """
    Generate a PDF match report and return the file path.
    Pages:
      1. Cover — scoreline, teams, key stats summary
      2. Shooting — shot map + xG timeline
      3. Pressing — dual pressing heatmap + PPDA bars
      4. Passing networks — home & away
      5. Build-up — progressive maps home & away
    """
    from fpdf import FPDF

    events = get_match_events(match_id)
    home_team, away_team = get_match_teams(events)

    shot_stats  = get_shot_stats(events)
    hs          = shot_stats.get(home_team, {})
    as_         = shot_stats.get(away_team, {})

    home_press  = compute_ppda(events, home_team)
    away_press  = compute_ppda(events, away_team)
    home_height = compute_pressing_height(events, home_team)
    away_height = compute_pressing_height(events, away_team)
    home_bu     = get_buildup_stats(events, home_team)
    away_bu     = get_buildup_stats(events, away_team)

    _, _, G_home = build_passing_network(events, home_team, min_passes=min_passes)
    _, _, G_away = build_passing_network(events, away_team, min_passes=min_passes)
    ns_home = get_network_stats(G_home)
    ns_away = get_network_stats(G_away)

    # Generate all chart images into a temp directory
    tmp = Path(tempfile.mkdtemp())

    shot_map_path  = plot_shot_map(events,       save_path=str(tmp / "shot_map.png"))
    xg_time_path   = plot_xg_timeline(events,    save_path=str(tmp / "xg_timeline.png"))
    xg_comp_path   = plot_xg_comparison(events,  save_path=str(tmp / "xg_comp.png"))
    press_path     = plot_dual_pressing(events,  save_path=str(tmp / "pressing.png"))
    ppda_path      = plot_ppda_bars(events,       save_path=str(tmp / "ppda.png"))
    net_home_path  = plot_passing_network(
        events, home_team, min_passes=min_passes,
        save_path=str(tmp / "net_home.png"),
    )
    net_away_path  = plot_passing_network(
        events, away_team, min_passes=min_passes,
        save_path=str(tmp / "net_away.png"),
    )
    prog_home_path = plot_progressive_map(
        events, home_team, color=ACCENT_GREEN,
        save_path=str(tmp / "prog_home.png"),
    )
    prog_away_path = plot_progressive_map(
        events, away_team, color=ACCENT_RED,
        save_path=str(tmp / "prog_away.png"),
    )

    # ── Build PDF ─────────────────────────────────────────
    pdf = FPDF(orientation="L", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=False)
    W, H = 297, 210  # A4 landscape

    def _bg(r=C_BG[0], g=C_BG[1], b=C_BG[2]):
        pdf.set_fill_color(r, g, b)
        pdf.rect(0, 0, W, H, "F")

    def _card(x, y, w, h, r=C_CARD[0], g=C_CARD[1], b=C_CARD[2]):
        pdf.set_fill_color(r, g, b)
        pdf.set_draw_color(*C_BORDER)
        pdf.rect(x, y, w, h, "FD")

    def _t(text: str) -> str:
        """Sanitize text to latin-1 safe for fpdf core fonts."""
        return _a(text)

    def _section_title(text, y, color=C_HEADING):
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(*color)
        pdf.set_xy(10, y)
        pdf.cell(0, 6, _t(text).upper(), ln=True)

    def _stat_pair(label, home_val, away_val, x, y, w=60):
        """Draw label + home/away values as a small two-column stat row."""
        pdf.set_font("Helvetica", "", 8)
        pdf.set_text_color(*C_MUTED)
        pdf.set_xy(x, y)
        pdf.cell(w, 5, _t(label), align="L")

        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(*C_GREEN)
        pdf.set_xy(x + w, y)
        pdf.cell(20, 5, _t(str(home_val)), align="R")

        pdf.set_text_color(*C_MUTED)
        pdf.set_xy(x + w + 20, y)
        pdf.cell(6, 5, "-", align="C")

        pdf.set_text_color(*C_RED)
        pdf.set_xy(x + w + 26, y)
        pdf.cell(20, 5, _t(str(away_val)), align="L")

    def _image_safe(path, x, y, w, h):
        if path and Path(path).exists():
            pdf.image(path, x=x, y=y, w=w, h=h)

    # ══════════════════════════════════════════════════════
    # PAGE 1 — Cover
    # ══════════════════════════════════════════════════════
    pdf.add_page()
    _bg()

    # Header bar
    pdf.set_fill_color(15, 22, 40)
    pdf.rect(0, 0, W, 28, "F")

    pdf.set_font("Helvetica", "B", 22)
    pdf.set_text_color(*C_WHITE)
    pdf.set_xy(0, 7)
    pdf.cell(W, 12, _t(f"{home_team}  vs  {away_team}"), align="C")

    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(*C_MUTED)
    pdf.set_xy(0, 20)
    pdf.cell(W, 5, f"Match Report  -  StatsBomb Open Data  -  Generated {datetime.today().strftime('%d %b %Y')}", align="C")

    # Score cards
    score_w = 55
    for col_idx, (team, color, goals, xg) in enumerate([
        (home_team, C_GREEN, hs.get("goals", 0), hs.get("xg", 0)),
        (away_team, C_RED,   as_.get("goals", 0), as_.get("xg", 0)),
    ]):
        cx = 30 + col_idx * 180
        _card(cx, 32, score_w + 10, 48)

        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(*color)
        pdf.set_xy(cx, 36)
        pdf.cell(score_w + 10, 7, _t(team.split()[-1]), align="C")

        pdf.set_font("Helvetica", "B", 36)
        pdf.set_text_color(*C_WHITE)
        pdf.set_xy(cx, 44)
        pdf.cell(score_w + 10, 18, str(goals), align="C")

        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(*C_MUTED)
        pdf.set_xy(cx, 63)
        pdf.cell(score_w + 10, 5, f"xG: {xg:.2f}", align="C")

    # VS label in between
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_text_color(*C_MUTED)
    pdf.set_xy(0, 50)
    pdf.cell(W, 8, "VS", align="C")

    # Key stats table
    stats_x, stats_y = 12, 88
    _card(stats_x, stats_y, W - 24, 110)

    # Column headers
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_text_color(*C_GREEN)
    pdf.set_xy(stats_x + 68, stats_y + 4)
    pdf.cell(20, 5, _t(home_team.split()[-1]), align="R")
    pdf.set_text_color(*C_RED)
    pdf.set_xy(stats_x + 94, stats_y + 4)
    pdf.cell(20, 5, _t(away_team.split()[-1]), align="L")

    # Divider
    pdf.set_draw_color(*C_BORDER)
    pdf.line(stats_x + 2, stats_y + 10, stats_x + W - 26, stats_y + 10)

    row_h = 8
    stat_rows_left = [
        ("Shots",          hs.get("shots", 0),      as_.get("shots", 0)),
        ("Shots on Target", hs.get("on_target", 0), as_.get("on_target", 0)),
        ("Goals",          hs.get("goals", 0),       as_.get("goals", 0)),
        ("xG",             f"{hs.get('xg', 0):.2f}", f"{as_.get('xg', 0):.2f}"),
        ("xG / Shot",      f"{hs.get('xg_per_shot', 0):.3f}", f"{as_.get('xg_per_shot', 0):.3f}"),
    ]
    stat_rows_right = [
        ("PPDA",           home_press["ppda"],       away_press["ppda"]),
        ("Press Style",    home_height["style"],     away_height["style"]),
        ("Press Height",   home_height["avg_x"],     away_height["avg_x"]),
        ("Prog Passes",    home_bu["prog_passes"],   away_bu["prog_passes"]),
        ("Final 3rd Passes", home_bu["final_third_passes"], away_bu["final_third_passes"]),
    ]

    for i, (label, hv, av) in enumerate(stat_rows_left):
        _stat_pair(label, hv, av, stats_x + 4, stats_y + 13 + i * row_h, w=58)

    for i, (label, hv, av) in enumerate(stat_rows_right):
        _stat_pair(label, hv, av, stats_x + W // 2, stats_y + 13 + i * row_h, w=58)

    # Vertical divider
    mid_x = stats_x + W // 2 - 4
    pdf.set_draw_color(*C_BORDER)
    pdf.line(mid_x, stats_y + 10, mid_x, stats_y + 108)

    # Network highlights
    net_y = stats_y + 57
    for col_idx, (ns, color) in enumerate([(ns_home, C_GREEN), (ns_away, C_RED)]):
        cx = stats_x + 4 + col_idx * (W // 2)
        pdf.set_font("Helvetica", "B", 8)
        pdf.set_text_color(*C_HEADING)
        pdf.set_xy(cx, net_y)
        pdf.cell(100, 5, "PASSING NETWORK")
        if ns.get("most_central"):
            pdf.set_font("Helvetica", "", 8)
            pdf.set_text_color(*C_MUTED)
            pdf.set_xy(cx, net_y + 6)
            pdf.cell(60, 4, "Most central:")
            pdf.set_text_color(*color)
            pdf.set_xy(cx + 30, net_y + 6)
            pdf.cell(60, 4, _t(ns["most_central"].split()[-1]))
        if ns.get("most_distributed"):
            pdf.set_font("Helvetica", "", 8)
            pdf.set_text_color(*C_MUTED)
            pdf.set_xy(cx, net_y + 12)
            pdf.cell(60, 4, "Most passes:")
            pdf.set_text_color(*color)
            pdf.set_xy(cx + 30, net_y + 12)
            pdf.cell(60, 4, _t(ns["most_distributed"].split()[-1]))

    # Footer
    pdf.set_font("Helvetica", "", 7)
    pdf.set_text_color(*C_MUTED)
    pdf.set_xy(0, H - 8)
    pdf.cell(W, 5, "Football Tactical Dashboard  -  StatsBomb Open Data  -  1 / 5", align="C")

    # ══════════════════════════════════════════════════════
    # PAGE 2 — Shooting & xG
    # ══════════════════════════════════════════════════════
    pdf.add_page()
    _bg()
    _section_title("Shooting & xG Analysis", 6)

    _image_safe(shot_map_path,  8,  14, W - 16, 110)
    _image_safe(xg_time_path,   8, 126,  155,    70)
    _image_safe(xg_comp_path,  168, 126,  120,    70)

    pdf.set_font("Helvetica", "", 7)
    pdf.set_text_color(*C_MUTED)
    pdf.set_xy(0, H - 8)
    pdf.cell(W, 5, "Football Tactical Dashboard  -  StatsBomb Open Data  -  2 / 5", align="C")

    # ══════════════════════════════════════════════════════
    # PAGE 3 — Pressing
    # ══════════════════════════════════════════════════════
    pdf.add_page()
    _bg()
    _section_title("Pressing & Defensive Shape", 6)

    _image_safe(press_path,  8,  14, W - 16, 115)
    _image_safe(ppda_path,   8, 132, W - 16,  65)

    pdf.set_font("Helvetica", "", 7)
    pdf.set_text_color(*C_MUTED)
    pdf.set_xy(0, H - 8)
    pdf.cell(W, 5, "Football Tactical Dashboard  -  StatsBomb Open Data  -  3 / 5", align="C")

    # ══════════════════════════════════════════════════════
    # PAGE 4 — Passing Networks
    # ══════════════════════════════════════════════════════
    pdf.add_page()
    _bg()
    _section_title("Passing Networks", 6)

    half_w = (W - 20) // 2
    _image_safe(net_home_path, 8,       14, half_w, 182)
    _image_safe(net_away_path, 12 + half_w, 14, half_w, 182)

    # Team labels
    for col_idx, (team, color) in enumerate([(home_team, C_GREEN), (away_team, C_RED)]):
        cx = 8 + col_idx * (half_w + 4)
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(*color)
        pdf.set_xy(cx, 10)
        pdf.cell(half_w, 4, _t(team), align="C")

    pdf.set_font("Helvetica", "", 7)
    pdf.set_text_color(*C_MUTED)
    pdf.set_xy(0, H - 8)
    pdf.cell(W, 5, "Football Tactical Dashboard  -  StatsBomb Open Data  -  4 / 5", align="C")

    # ══════════════════════════════════════════════════════
    # PAGE 5 — Build-up / Progressive Actions
    # ══════════════════════════════════════════════════════
    pdf.add_page()
    _bg()
    _section_title("Build-up & Progressive Actions", 6)

    _image_safe(prog_home_path, 8,         14, half_w, 130)
    _image_safe(prog_away_path, 12 + half_w, 14, half_w, 130)

    # Build-up stat cards at bottom
    card_y = 148
    for col_idx, (team, bu, color) in enumerate([
        (home_team, home_bu, C_GREEN),
        (away_team, away_bu, C_RED),
    ]):
        cx = 8 + col_idx * (half_w + 4)
        _card(cx, card_y, half_w, 52)

        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(*color)
        pdf.set_xy(cx + 2, card_y + 3)
        pdf.cell(half_w - 4, 6, _t(team))

        bu_stats = [
            ("Total Passes",        bu.get("total_passes", 0)),
            ("Progressive Passes",  bu.get("prog_passes", 0)),
            ("Progressive Carries", bu.get("prog_carries", 0)),
            ("Final Third Passes",  bu.get("final_third_passes", 0)),
        ]
        for j, (label, val) in enumerate(bu_stats):
            pdf.set_font("Helvetica", "", 8)
            pdf.set_text_color(*C_MUTED)
            pdf.set_xy(cx + 4, card_y + 12 + j * 9)
            pdf.cell(50, 5, label)
            pdf.set_font("Helvetica", "B", 9)
            pdf.set_text_color(*C_WHITE)
            pdf.set_xy(cx + half_w - 20, card_y + 12 + j * 9)
            pdf.cell(16, 5, str(val), align="R")

    pdf.set_font("Helvetica", "", 7)
    pdf.set_text_color(*C_MUTED)
    pdf.set_xy(0, H - 8)
    pdf.cell(W, 5, "Football Tactical Dashboard  -  StatsBomb Open Data  -  5 / 5", align="C")

    # ── Save ──────────────────────────────────────────────
    if save_path is None:
        Path("data/reports").mkdir(parents=True, exist_ok=True)
        save_path = f"data/reports/match_report_{match_id}.pdf"

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    pdf.output(save_path)
    logger.info(f"PDF report saved: {save_path}")
    return save_path
