"""
evaluate.py - Phase 5 evaluation.

1. Walk-forward cross-validation (D14): is the model ranking stable across
   seasons, or was the single-season result luck? Standard k-fold CV is WRONG
   here - shuffling seasons would train on the future to predict the past. We use
   expanding-window (walk-forward) CV: each fold trains on all earlier seasons.
2. Error by position - which spots are predictable and which fight us.
3. Calibration - what actually happens at each predicted level, and how badly the
   model misses the booms (its honest failure mode).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor

from features import build_dataset, FEATURES

SEASONS = [2019, 2020, 2021, 2022, 2023]


def make_models():
    return {
        "linear_reg": LinearRegression(),
        "random_forest": RandomForestRegressor(
            n_estimators=300, max_depth=8, min_samples_leaf=25,
            n_jobs=-1, random_state=42),
        "xgboost": XGBRegressor(
            n_estimators=400, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1),
    }


def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def mae(y, p):
    return float(mean_absolute_error(y, p))


def walk_forward_cv(data):
    seasons = sorted(data["season"].unique())
    folds = seasons[2:]  # need >=2 seasons of history before the first test fold
    rows = []
    for ts in folds:
        train = data[data["season"] < ts]
        test = data[data["season"] == ts]
        Xtr, ytr = train[FEATURES], train["target_ppr"]
        Xte, yte = test[FEATURES], test["target_ppr"]
        rec = {"test_season": ts,
               "naive": rmse(yte, test["ppr_last"]),
               "smoothed": rmse(yte, test["ppr_avg_3"])}
        for name, m in make_models().items():
            m.fit(Xtr, ytr)
            rec[name] = rmse(yte, m.predict(Xte))
        rows.append(rec)
    return pd.DataFrame(rows).set_index("test_season")


def fit_lr(data, test_season):
    train = data[data["season"] < test_season]
    test = data[data["season"] == test_season].copy()
    lr = LinearRegression().fit(train[FEATURES], train["target_ppr"])
    test["pred"] = lr.predict(test[FEATURES])
    return test


def per_position(test):
    out = []
    for pos in ["QB", "RB", "WR", "TE"]:
        sub = test[test["position"] == pos]
        out.append({"pos": pos, "n": len(sub),
                    "naive_RMSE": rmse(sub["target_ppr"], sub["ppr_last"]),
                    "LR_RMSE": rmse(sub["target_ppr"], sub["pred"]),
                    "LR_MAE": mae(sub["target_ppr"], sub["pred"])})
    return pd.DataFrame(out).set_index("pos")


def calibration(test):
    bins = [0, 5, 10, 15, 20, 100]
    labels = ["0-5", "5-10", "10-15", "15-20", "20+"]
    test = test.copy()
    test["pred_bin"] = pd.cut(test["pred"], bins=bins, labels=labels, right=False)
    g = test.groupby("pred_bin", observed=True).agg(
        n=("pred", "size"), mean_pred=("pred", "mean"),
        mean_actual=("target_ppr", "mean"))
    booms = test[test["target_ppr"] >= 25]
    return g, len(booms), float(booms["pred"].mean())


def main():
    data = build_dataset(SEASONS, relevant_only=True)

    print("[walk-forward CV] RMSE by test season (train = all earlier seasons):\n")
    cv = walk_forward_cv(data)
    print(cv.round(2).to_string())
    print("\n[mean across folds]")
    print(cv.mean().round(2).to_string())

    ts = int(data["season"].max())
    test = fit_lr(data, ts)

    print(f"\n[error by position]  linear regression vs naive, {ts}")
    print(per_position(test).round(2).to_string())

    print(f"\n[calibration]  predicted bin -> what actually happened, {ts}")
    g, nboom, boom_pred = calibration(test)
    print(g.round(1).to_string())
    print(f"\n[boom miss] {nboom} games scored >= 25; the model predicted avg {boom_pred:.1f}")


if __name__ == "__main__":
    main()
