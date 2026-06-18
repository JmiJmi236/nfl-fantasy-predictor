"""
features.py - turn cleaned player-weeks into leak-free model features (Phase 3).

Leakage rule (D03): for a row at week N (target = week N+1), any stat from week N
or earlier is allowed; week N+1 is forbidden. Rolling windows INCLUDE the current
game (week N is known before we predict N+1) and are computed on the true game
sequence BEFORE the relevance filter, so "last N games" means the true last N.
"""
from __future__ import annotations
import pandas as pd
from data import load_weekly_stats, prepare_timeline, filter_fantasy_relevant

ROLL_WINDOWS = [3, 5]

FEATURES = ["ppr_last", "ppr_avg_3", "ppr_avg_5", "opp_avg_3", "opp_avg_5"]


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["player_id", "season", "week"]).reset_index(drop=True)
    g = df.groupby("player_id", group_keys=False)

    df["ppr_last"] = df["fantasy_points_ppr"]

    for w in ROLL_WINDOWS:
        df[f"ppr_avg_{w}"] = g["fantasy_points_ppr"].transform(
            lambda s: s.rolling(w, min_periods=1).mean())

    df["opportunity"] = (df["carries"].fillna(0) + df["targets"].fillna(0)
                         + df["attempts"].fillna(0))
    for w in ROLL_WINDOWS:
        df[f"opp_avg_{w}"] = g["opportunity"].transform(
            lambda s: s.rolling(w, min_periods=1).mean())

    return df


def build_dataset(seasons, relevant_only: bool = True) -> pd.DataFrame:
    raw = load_weekly_stats(seasons)
    df = prepare_timeline(raw)
    df = add_rolling_features(df)
    if relevant_only:
        df = filter_fantasy_relevant(df)
    df = df.dropna(subset=["target_ppr"]).reset_index(drop=True)
    return df


if __name__ == "__main__":
    SEASONS = [2019, 2020, 2021, 2022, 2023]
    data = build_dataset(SEASONS, relevant_only=True)
    print(f"[features] rows: {len(data):,}   features: {FEATURES}")
    print(f"[features] any NaN in feature columns? {data[FEATURES].isna().any().any()}")

    top = data["player_display_name"].value_counts().index[0]
    s = data[data["player_display_name"] == top]
    print(f"\n[verify] {top} - ppr_avg_3 should equal mean(current + prior 2 ppr_last):")
    print(s[["season", "week", "ppr_last", "ppr_avg_3", "ppr_avg_5", "opp_avg_3", "target_ppr"]]
          .head(7).to_string(index=False))
