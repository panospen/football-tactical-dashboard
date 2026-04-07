"""
StatsBomb Data Loader
Fetches and caches match event data from StatsBomb open data.
"""

import logging
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd

logger = logging.getLogger(__name__)

CACHE_DIR = Path("data/cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# StatsBomb competition IDs
COMPETITIONS = {
    "La Liga": {"competition_id": 11, "seasons": {
        "2020/2021": 90, "2019/2020": 42, "2018/2019": 4,
        "2017/2018": 1, "2016/2017": 40, "2015/2016": 41,
    }},
    "Champions League": {"competition_id": 16, "seasons": {
        "2018/2019": 4, "2017/2018": 3,
    }},
    "FIFA World Cup": {"competition_id": 43, "seasons": {
        "2022": 106, "2018": 3,
    }},
    "Euro": {"competition_id": 55, "seasons": {
        "2024": 282, "2020": 43,
    }},
}


def get_available_matches(competition: str, season: str) -> pd.DataFrame:
    """Get all available matches for a competition/season.

    Args:
        competition: Competition name (e.g., "La Liga")
        season: Season name (e.g., "2020/2021")

    Returns:
        DataFrame with match info
    """
    from statsbombpy import sb

    comp = COMPETITIONS.get(competition)
    if comp is None:
        raise ValueError(f"Unknown competition: {competition}. Available: {list(COMPETITIONS.keys())}")

    season_id = comp["seasons"].get(season)
    if season_id is None:
        raise ValueError(f"Unknown season: {season}. Available: {list(comp['seasons'].keys())}")

    matches = sb.matches(
        competition_id=comp["competition_id"],
        season_id=season_id,
    )

    # Add display name
    matches["display_name"] = (
        matches["home_team"] + " vs " + matches["away_team"]
        + " (" + matches["match_date"].astype(str) + ")"
    )

    return matches.sort_values("match_date", ascending=False)


def get_match_events(match_id: int) -> pd.DataFrame:
    """Get all events for a match, with caching.

    Args:
        match_id: StatsBomb match ID

    Returns:
        DataFrame with all match events
    """
    from statsbombpy import sb

    cache_file = CACHE_DIR / f"events_{match_id}.parquet"

    if cache_file.exists():
        logger.info(f"Loading cached events for match {match_id}")
        return pd.read_parquet(cache_file)

    logger.info(f"Fetching events for match {match_id}...")
    events = sb.events(match_id=match_id)

    # Cache
    events.to_parquet(cache_file, index=False)
    logger.info(f"Cached {len(events)} events to {cache_file}")

    return events


def get_lineups(match_id: int) -> dict:
    """Get lineups for a match.

    Args:
        match_id: StatsBomb match ID

    Returns:
        Dict with team names as keys and lineup DataFrames as values
    """
    from statsbombpy import sb
    return sb.lineups(match_id=match_id)


def get_match_teams(events: pd.DataFrame) -> Tuple[str, str]:
    """Extract home and away team names from events.

    Returns:
        Tuple of (home_team, away_team)
    """
    teams = events["team"].dropna().unique()
    if len(teams) >= 2:
        # Starting XI events only exist in period 1; fall back to first event when filtered
        xi = events[events["type"] == "Starting XI"]["team"]
        first_team = xi.iloc[0] if not xi.empty else events["team"].dropna().iloc[0]
        second_team = [t for t in teams if t != first_team][0]
        return first_team, second_team
    if len(teams) == 1:
        return teams[0], "Unknown"
    return "Unknown", "Unknown"


def split_events_by_team(
    events: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split events into home and away team events.

    Returns:
        Tuple of (home_events, away_events)
    """
    home_team, away_team = get_match_teams(events)
    home = events[events["team"] == home_team].copy()
    away = events[events["team"] == away_team].copy()
    return home, away


def extract_locations(events: pd.DataFrame) -> pd.DataFrame:
    """Extract x, y coordinates from location column.

    Handles list, tuple, and numpy.ndarray values (parquet cache returns arrays).

    Returns:
        DataFrame with loc_x and loc_y columns added
    """
    import numpy as np

    def _coord(seq, idx):
        """Safely extract index `idx` from a sequence-like value."""
        try:
            if seq is None:
                return None
            # covers list, tuple, np.ndarray, and any other sequence
            if hasattr(seq, "__len__") and not isinstance(seq, (str, bytes)):
                if len(seq) > idx:
                    val = seq[idx]
                    return float(val) if val is not None else None
        except Exception:
            pass
        return None

    df = events.copy()

    if "location" in df.columns:
        df["loc_x"] = df["location"].apply(lambda x: _coord(x, 0))
        df["loc_y"] = df["location"].apply(lambda x: _coord(x, 1))

    if "pass_end_location" in df.columns:
        df["pass_end_x"] = df["pass_end_location"].apply(lambda x: _coord(x, 0))
        df["pass_end_y"] = df["pass_end_location"].apply(lambda x: _coord(x, 1))

    if "carry_end_location" in df.columns:
        df["carry_end_x"] = df["carry_end_location"].apply(lambda x: _coord(x, 0))
        df["carry_end_y"] = df["carry_end_location"].apply(lambda x: _coord(x, 1))

    return df
