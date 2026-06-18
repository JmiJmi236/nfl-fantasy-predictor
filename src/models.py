"""
models.py - train and compare models against the naive and smoothed baselines on
the held-out season (D05 split, D13 metrics).

Models (D10/D11): linear regression -> random forest -> XGBoost. We compare all
three, plus two reference points, on the same held-out test set.
"""
from __future__ import annotations
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor

from features import build_dataset, FEATURES

SEASONS = [2019, 2020, 2021, 2022, 2023]


def rmse_mae(y_true, y_pred):
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    return rmse, mae


def main():
    data = build_dataset(SEASONS, relevant_only=True)
    test_season = int(data["season"].max())
    train = data[data["season"] < test_season]
    test = data[data["season"] == test_season]
    print(f"[split] train {len(train):,}  test {len(test):,} (season {test_season})")

    X_train, y_train = train[FEATURES], train["target_ppr"]
    X_test, y_test = test[FEATURES], test["target_ppr"]

    results = {}
    results["naive (last game)"] = rmse_mae(y_test, test["ppr_last"])
    results["smoothed (avg last 3)"] = rmse_mae(y_test, test["ppr_avg_3"])

    lr = LinearRegression().fit(X_train, y_train)
    results["linear regression"] = rmse_mae(y_test, lr.predict(X_test))

    rf = RandomForestRegressor(
        n_estimators=300, max_depth=8, min_samples_leaf=25,
        n_jobs=-1, random_state=42).fit(X_train, y_train)
    results["random forest"] = rmse_mae(y_test, rf.predict(X_test))

    xgb = XGBRegressor(
        n_estimators=400, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, n_jobs=-1).fit(X_train, y_train)
    results["xgboost"] = rmse_mae(y_test, xgb.predict(X_test))

    print(f"\n{'model':<26}{'RMSE':>8}{'MAE':>8}")
    print("-" * 42)
    bar = results["naive (last game)"][0]
    for name, (rmse, mae) in results.items():
        gain = "" if name == "naive (last game)" else f"  ({(bar-rmse)/bar*100:+.0f}% vs naive)"
        print(f"{name:<26}{rmse:>8.2f}{mae:>8.2f}{gain}")

    print("\n[feature importance]  random forest / xgboost")
    rf_imp = dict(zip(FEATURES, rf.feature_importances_))
    xgb_imp = dict(zip(FEATURES, xgb.feature_importances_))
    for f in sorted(FEATURES, key=lambda x: -rf_imp[x]):
        print(f"  {f:<12} RF {rf_imp[f]:.2f}   XGB {xgb_imp[f]:.2f}")


if __name__ == "__main__":
    main()
