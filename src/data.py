"""
data.py - load NFL weekly player stats, clean them, build the prediction target.

Core idea (D02): for every (player, week) row we attach target_ppr = that same
player's PPR points in their NEXT game. Each player's final game has no "next",
so it gets dropped.

D08: optionally keep only "fantasy-relevant" rows - games where the player had a
real role - defined by OPPORTUNITY (attempts/touches/targets), never by points.
"""
from __future__ import annotations
import nflreadpy as nfl
import pandas as pd

SKILL_POSITIONS = ["QB", "RB", "WR", "TE"]

KEEP_COLS = [
    "player_id", "player_display_name", "position",
    "season", "week", "season_type", "team", "opponent_team",
    "fantasy_points_ppr",
    "completions", "attempts", "passing_yards", "passing_tds", "interceptions",
    "carries", "rushing_yards", "rushing_tds",
    "receptions", "targets", "receiving_yards", "receiving_tds",
    "target_share", "air_yards_share", "wopr",
]


def load_weekly_stats(seasons: list[int]) -> pd.DataFrame:
    df = nfl.load_player_stats(seasons=seasons).to_pandas()
    if "team" not in df.columns and "recent_team" in df.columns:
        df = df.rename(columns={"recent_team": "team"})
    print(f"[data] loaded {df.shape[0]:,} player-weeks across seasons {seasons}")
    return df


def prepare_timeline(df: pd.DataFrame) -> pd.DataFrame:
    """Clean to REG/skill, sort chronologically, build target on the FULL timeline.

    No relevance filter and no dropna here - that happens later, AFTER features
    are computed, so "last N games" always means the true last N games.
    """
    cols = [c for c in KEEP_COLS if c in df.columns]
    df = df[cols].copy()
    df = df[df["season_type"] == "REG"]
    df = df[df["position"].isin(SKILL_POSITIONS)]
    df = df.dropna(subset=["fantasy_points_ppr"])
    df = df.sort_values(["player_id", "season", "week"]).reset_index(drop=True)
    df["target_ppr"] = df.groupby("player_id")["fantasy_points_ppr"].shift(-1)
    df["baseline_pred"] = df["fantasy_points_ppr"]
    return df


def filter_fantasy_relevant(df: pd.DataFrame) -> pd.DataFrame:
    """Keep rows where the player had a real role in THAT game (D08).

    Filters on opportunity (volume), never on points - filtering on the outcome
    would distort the very thing we are trying to predict.
    """
    pos = df["position"]
    touches = df["carries"].fillna(0) + df["targets"].fillna(0)
    keep = (
        ((pos == "QB") & (df["attempts"].fillna(0) >= 10)) |
        ((pos == "RB") & (touches >= 5)) |
        ((pos == "WR") & (df["targets"].fillna(0) >= 2)) |
        ((pos == "TE") & (df["targets"].fillna(0) >= 2))
    )
    return df[keep]


def clean_and_build_target(df: pd.DataFrame, relevant_only: bool = False) -> pd.DataFrame:
    """Full pipeline used by baseline.py: timeline -> (filter) -> drop last games."""
    df = prepare_timeline(df)
    if relevant_only:
        df = filter_fantasy_relevant(df)
    df = df.dropna(subset=["target_ppr"]).reset_index(drop=True)
    return df


if __name__ == "__main__":
    raw = load_weekly_stats([2021, 2022, 2023])
    data = clean_and_build_target(raw, relevant_only=True)
    print(f"[data] usable training rows (relevant): {data.shape[0]:,}")
