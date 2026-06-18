"""
make_charts.py - Phase 6: generate the README figures, saved to outputs/.
  1. model_comparison.png   - RMSE of each model vs the naive bar
  2. predicted_vs_actual.png - regression diagnostic; the boom miss is visible
  3. calibration.png        - mean predicted vs mean actual per bin (unbiasedness)
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor

from features import build_dataset, FEATURES

SEASONS = [2019, 2020, 2021, 2022, 2023]
OUT = os.path.join(os.path.dirname(__file__), "..", "outputs")
NAVY, BLUE, GRAY, ACCENT = "#1f3864", "#2e75b6", "#9aa6b2", "#c0392b"


def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def main():
    os.makedirs(OUT, exist_ok=True)
    data = build_dataset(SEASONS, relevant_only=True)
    ts = int(data["season"].max())
    train = data[data.season < ts]
    test = data[data.season == ts].copy()
    Xtr, ytr = train[FEATURES], train["target_ppr"]
    Xte, yte = test[FEATURES], test["target_ppr"]

    lr = LinearRegression().fit(Xtr, ytr)
    rf = RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_leaf=25,
                               n_jobs=-1, random_state=42).fit(Xtr, ytr)
    xgb = XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.05,
                       subsample=0.8, colsample_bytree=0.8,
                       random_state=42, n_jobs=-1).fit(Xtr, ytr)
    test["pred"] = lr.predict(Xte)

    scores = {
        "naive\n(last game)": rmse(yte, test["ppr_last"]),
        "smoothed\n(avg 3)": rmse(yte, test["ppr_avg_3"]),
        "linear\nregression": rmse(yte, test["pred"]),
        "random\nforest": rmse(yte, rf.predict(Xte)),
        "xgboost": rmse(yte, xgb.predict(Xte)),
    }

    fig, ax = plt.subplots(figsize=(7, 4))
    names, vals = list(scores), list(scores.values())
    ax.bar(names, vals, color=[GRAY] + [BLUE] * 4, width=0.6)
    ax.axhline(vals[0], color=GRAY, ls="--", lw=1)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.06, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_ylabel("RMSE (PPR points) - lower is better")
    ax.set_title(f"Model comparison, {ts} held-out season", color=NAVY)
    ax.set_ylim(0, max(vals) * 1.15)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(f"{OUT}/model_comparison.png", dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(test["pred"], yte, s=6, alpha=0.15, color=BLUE)
    lim = [0, float(max(yte.max(), test["pred"].max())) + 2]
    ax.plot(lim, lim, color=ACCENT, lw=1.5, label="perfect prediction")
    ax.set_xlabel("predicted PPR"); ax.set_ylabel("actual PPR")
    ax.set_title(f"Predicted vs actual, linear regression ({ts})", color=NAVY)
    ax.set_xlim(lim); ax.set_ylim(lim); ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(f"{OUT}/predicted_vs_actual.png", dpi=140); plt.close(fig)

    bins, labels = [0, 5, 10, 15, 20, 100], ["0-5", "5-10", "10-15", "15-20", "20+"]
    test["pred_bin"] = pd.cut(test["pred"], bins=bins, labels=labels, right=False)
    g = test.groupby("pred_bin", observed=True).agg(mp=("pred", "mean"),
                                                     ma=("target_ppr", "mean"))
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    hi = float(max(g["mp"].max(), g["ma"].max())) + 3
    ax.plot([0, hi], [0, hi], color=GRAY, ls="--", lw=1, label="perfectly calibrated")
    ax.plot(g["mp"], g["ma"], "o-", color=BLUE, lw=2, label="model")
    ax.set_xlabel("mean predicted (per bin)"); ax.set_ylabel("mean actual (per bin)")
    ax.set_title(f"Calibration ({ts})", color=NAVY); ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(f"{OUT}/calibration.png", dpi=140); plt.close(fig)

    print(f"[charts] wrote 3 figures to {OUT}")


if __name__ == "__main__":
    main()
