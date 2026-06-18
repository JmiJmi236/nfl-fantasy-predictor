# NFL Fantasy Points Predictor

Predicting a skill-position player's **next-week PPR fantasy points** from their recent
performance and usage — with a leak-free pipeline and honest, cross-validated evaluation.

## Result

A simple linear model cuts next-week projection error **~22% below the standard
naive baseline**, and the improvement holds across every season tested — it is not
an artifact of one lucky year.

Held-out 2023 season:

| Model | RMSE | MAE |
|---|---|---|
| Naive (predict last game) | 8.77 | 6.54 |
| Smoothed (avg of last 3) | 7.37 | 5.56 |
| **Linear regression** | **6.91** | **5.29** |
| Random forest | 6.86 | 5.24 |
| XGBoost | 6.90 | 5.27 |

![Model comparison](outputs/model_comparison.png)

## The problem

A regression task: predict a player's PPR points in their **next** game using only
information available before kickoff. The bar to beat is the naive baseline —
"assume the player repeats their most recent game." That bar is harder than it
sounds, because recent performance genuinely persists.

## Data

Weekly player stats from [nflverse](https://github.com/nflverse) via `nflreadpy`
(free, no API keys, no scraping). Seasons 2019–2023, regular season, QB/RB/WR/TE.

## Approach

- **Fantasy-relevant filter.** Kept only games where a player had a real role,
  defined by *opportunity* (pass attempts, touches, targets) — never by points
  scored, which would be circular and leak the outcome into the input.
- **Leak-free features.** Rolling scoring averages (last 3 and 5 games) and rolling
  opportunity, computed on each player's true game sequence *before* the relevance
  filter so "last N games" stays honest. Windows include the current game (known
  before the next one) but never touch the target.
- **Time-based split.** Train on earlier seasons, test on the most recent — never
  shuffle across time.
- **Walk-forward cross-validation.** Each fold trains only on seasons before the
  test season. Standard k-fold is invalid here: shuffling seasons would train on
  the future to predict the past.

## Models compared

Cross-validated mean RMSE across held-out seasons 2021–2023:

| Model | Mean RMSE |
|---|---|
| Naive | 9.00 |
| Smoothed (avg 3) | 7.51 |
| Linear regression | 7.00 |
| Random forest | 6.99 |
| XGBoost | 7.04 |

The three models are statistically tied — within 0.05 RMSE, and the per-fold winner
flips between linear regression and random forest. I shipped **linear regression**:
it matches the ensembles, trains instantly, and is fully interpretable — it learns a
weighted recent average regressed toward the league mean. Reaching for XGBoost here
would add complexity and opacity for no measurable accuracy.

## Key findings

**The model is well-calibrated.** In every prediction bucket, the mean prediction
tracks the mean actual outcome — the model is unbiased, not just low-error.

![Calibration](outputs/calibration.png)

**Predicted vs. actual** shows the tight body of the distribution and the fan of
high-scoring games the model can't reach:

![Predicted vs actual](outputs/predicted_vs_actual.png)

## Limitations (read these)

- **Boom blindness.** Of 217 games that scored 25+ PPR in 2023, the model predicted
  an average of just 14.1. It regresses to the mean and structurally cannot foresee
  an explosion — nothing in a player's recent average hints at a 30-point game. This
  is the model's honest ceiling.
- **Classical ML, not a deployed system.** This is a reproducible notebook/script
  pipeline, not a served model with monitoring, retraining, or latency guarantees.
- **Football is high-variance.** An RMSE near 6.9 is a strong, honest result. Any
  fantasy model claiming tiny error is almost certainly leaking future information.

## How to run

```
git clone <your-repo-url>
cd nfl-fantasy-predictor

# needs Python 3.10+
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# macOS only: XGBoost needs the OpenMP runtime
brew install libomp

python src/baseline.py      # set the naive baseline
python src/models.py        # three-way model comparison
python src/evaluate.py      # walk-forward CV, error by position, calibration
python src/make_charts.py   # write figures to outputs/
```

## Project structure

```
src/
  data.py        load nflverse data, build the next-game target, filter
  features.py    leak-free rolling features
  baseline.py    naive baseline scoring
  models.py      linear regression / random forest / XGBoost comparison
  evaluate.py    walk-forward cross-validation + calibration
  make_charts.py figures for this README
outputs/         generated charts
DECISIONS.md     engineering decision log - why each choice was made
```

## Design decisions

Every non-obvious choice — the target definition, the opportunity-based filter, the
no-leakage feature construction, the time-based split, and the model selection — is
recorded with its reasoning in [DECISIONS.md](DECISIONS.md).
