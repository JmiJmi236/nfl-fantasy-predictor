"""
baseline.py - score the naive baseline on a held-out season, for both the full
skill-player pool and the fantasy-relevant pool (D08).

Naive baseline (D04): predict next game = most recent game. Measured with RMSE
and MAE (D13) on a season the models never train on (D05).
"""
from __future__ import annotations
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error

from data import load_weekly_stats, clean_and_build_target

SEASONS = [2019, 2020, 2021, 2022, 2023]


def build_split(data, test_season=None):
    if test_season is None:
        test_season = int(data["season"].max())
    train = data[data["season"] < test_season]
    test = data[data["season"] == test_season]
    return train, test, test_season


def score_baseline(test):
    y_true = test["target_ppr"]
    y_pred = test["baseline_pred"]
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    return rmse, mae


def position_summary(data):
    lines = []
    for pos in ["QB", "RB", "WR", "TE"]:
        s = data.loc[data.position == pos, "fantasy_points_ppr"]
        boom = (s >= 20).mean() * 100
        lines.append(f"  {pos}: mean {s.mean():5.1f}   std {s.std():5.1f}   boom_pct(>=20) {boom:4.1f}")
    return "\n".join(lines)


def main():
    raw = load_weekly_stats(SEASONS)

    full = clean_and_build_target(raw, relevant_only=False)
    rel = clean_and_build_target(raw, relevant_only=True)
    print(f"[pool] all skill players:     {len(full):,} rows")
    print(f"[pool] fantasy-relevant only: {len(rel):,} rows  ({len(rel)/len(full)*100:.0f}% kept)")

    train, test, ts = build_split(rel)
    print(f"\n[split] train rows: {len(train):,} (seasons < {ts})")
    print(f"[split] test rows:  {len(test):,} (season {ts})")

    print("\n[eda] points by position (fantasy-relevant pool):")
    print(position_summary(rel))

    _, test_full, _ = build_split(full)
    rf, mf = score_baseline(test_full)
    rr, mr = score_baseline(test)
    print(f"\n[BASELINE all players   on {ts}]  RMSE = {rf:.2f}   MAE = {mf:.2f}")
    print(f"[BASELINE relevant-only on {ts}]  RMSE = {rr:.2f}   MAE = {mr:.2f}")
    print("\nThe relevant-only bar is the real one now. Every model must beat it.")


if __name__ == "__main__":
    main()
