# Engineering Decision Log — NFL Fantasy Points Predictor

This file records the real decisions behind the project: what I chose, what I
rejected, why, where I used AI tooling, and how I verified the result. It exists
so the reasoning is mine and on the record — the README's "Design Decisions"
section is generated from the entries here.

If you only read one thing: I made the calls. Claude scaffolded code and
surfaced options; every decision below has a human reason and a verification step.

---

## How to use this log

Add an entry whenever you make a non-obvious choice — a target definition, a
split strategy, a feature you included or cut, a model setting, a tooling swap.
Don't log trivia (variable names, formatting). Log the things an interviewer
would ask "why did you do it that way?"

### Entry template

```
## Dxx — <short title>
- Date:
- Status: Decided | Revisited | Superseded by Dyy
- Context: what choice or problem forced a decision
- Options: the realistic alternatives
- Decision: what I chose
- Why: the trade-off / reasoning
- AI's role: what Claude did, and what I caught or overrode
- Verification: the check that proves it's right (not just that it runs)
```

---

# Decisions

## D01 — Data source: nflreadpy, not nfl_data_py
- Date: 2026-06-17
- Status: Decided
- Context: The original plan named `nfl_data_py` as the data source.
- Options: `nfl_data_py` · `nflreadpy` · scrape sites manually · paid stats API.
- Decision: Use `nflreadpy`.
- Why: `nfl_data_py` was officially deprecated by the nflverse team and pins an
  old pandas that fails to build on modern Python. `nflreadpy` is the maintained
  successor with the same underlying nflverse data, free, no API keys, no scraping.
- AI's role: The deprecation surfaced when the install failed; I confirmed it on
  the nflverse GitHub before committing to the swap rather than trusting the error alone.
- Verification: `nfl.load_player_stats(seasons=[...])` returns a populated table
  (18,643 rows for 2023) with the expected columns (`fantasy_points_ppr`, `opponent_team`).

## D02 — Prediction target: next game's PPR points (regression)
- Date: 2026-06-17
- Status: Decided
- Context: Have to define exactly what the model predicts.
- Options: next-game points (regression) · season-long total · boom/bust
  classification · rest-of-season projection.
- Decision: Regression on a player's PPR points in their **next** game.
- Why: It mirrors the real weekly fantasy decision (start/sit), it's a clean
  regression problem that shows ML modeling, and there's enough signal to be
  learnable without being trivial.
- AI's role: Claude proposed the regression framing; I chose next-game over a
  season aggregate because it's the decision a real user actually makes.
- Verification: Target built by sorting each player's games chronologically and
  shifting points back by one game; each player's final game (no "next") is dropped.

## D03 — No data leakage (the non-negotiable rule)
- Date: 2026-06-17
- Status: Decided
- Context: Features must only use information available *before* the predicted game.
- Options: (none — this is a discipline, not a preference)
- Decision: Every feature is computed from games strictly before the one being predicted.
- Why: Leakage inflates test scores and collapses in production. This is the single
  most important correctness property in the project.
- AI's role: Claude generated the rolling-window code; my job was to audit that each
  window excludes future games before trusting any result.
- Verification: Traced one player-week (Stefon Diggs) by hand — rolling windows use
  only the current and prior games; the target column is never an input.

## D04 — Baseline: "predict last week"
- Date: 2026-06-17
- Status: Decided
- Context: Need a bar that every model must clear to justify its existence.
- Options: predict last week's points · predict a rolling average · predict the
  position's mean.
- Decision: Naive baseline = the player's points in their most recent game.
- Why: Simple, honest, and genuinely hard to beat (last game is a strong predictor).
  If a model can't beat this, it isn't earning its place.
- AI's role: n/a — standard practice, decision is mine.
- Verification: Baseline RMSE/MAE computed on the held-out season (8.77 / 6.54 on the
  relevant pool) and recorded as the scoreboard before training anything.

## D05 — Split by season, never random
- Date: 2026-06-17
- Status: Decided
- Context: How to split data into train and test.
- Options: random row split · time-based (train past seasons, test the latest).
- Decision: Train on earlier seasons (2019–2022), hold out the most recent (2023).
- Why: A random shuffle leaks the future into training (you'd learn from week 17 to
  predict week 3). A time-based split is the only honest mirror of real use.
- AI's role: n/a — decision is mine; Claude implemented the split I specified.
- Verification: Asserted zero season overlap between train and test sets.

## D06 — Communicate uncertainty as a range, not a point
- Date: 2026-06-17
- Status: Decided
- Context: How the app/output presents a projection.
- Options: single point estimate · point estimate + likely range · full distribution.
- Decision: Present a likely range (e.g. 11–22), not just one number.
- Why: Fantasy output is noisy; a lone number is fake-precise and misleads the user.
  A range is the honest representation of week-to-week variance.
- AI's role: Claude raised this while we discussed the UI mockup; I adopted it as a
  modeling stance, not just a display choice.
- Verification: A production version must emit a spread (prediction intervals or
  quantiles); the calibration analysis confirms the point estimate is unbiased, which
  a range would be built around.

## D07 — Feature set: recent-form and opportunity rolling averages
- Date: 2026-06-18
- Status: Decided
- Context: Need the first model features — what to actually feed the model.
- Options: recent scoring form · rolling opportunity · opponent/matchup · home/away ·
  usage share (target_share/wopr).
- Decision: `ppr_last`, `ppr_avg_3`, `ppr_avg_5`, `opp_avg_3`, `opp_avg_5`. Matchup
  and home/away deliberately deferred.
- Why: A multi-game scoring average is the strongest single signal because it smooths
  one-week noise; opportunity (touches/targets/attempts) is stickier than points.
  Started minimal to prove the value of recent form before adding complexity — and
  the evaluation later showed the extra features weren't needed.
- AI's role: Claude proposed rolling averages and the include-current-game convention;
  I chose the starting set and chose to defer matchup features.
- Verification: Spot-checked Stefon Diggs — `ppr_avg_3` equals the mean of the current
  and prior two games; no NaNs in the feature columns; target untouched.

## D08 — Filter to fantasy-relevant players, by opportunity
- Date: 2026-06-18
- Status: Decided
- Context: The full skill-position pool is diluted by deep-bench players who score
  near zero; predicting them is trivial and flatters every model.
- Options: model all skill players · filter by opportunity · filter by points (rejected).
- Decision: Keep only games with real opportunity — QB ≥10 attempts, RB ≥5 touches,
  WR/TE ≥2 targets.
- Why: This predicts the players people actually start, which is the useful and honest
  version of the problem. Filtering on points would be circular (filtering on the
  outcome we predict). The filter is applied *after* the target and features are built,
  so removing a week never reroutes another row's "next game."
- AI's role: Claude laid out the opportunity-vs-points trap and the filter-after-build
  ordering; I made the call to filter.
- Verification: Backup QBs and zero-target games dropped; a filtered week's value still
  correctly appears in its neighbors' rolling windows. The honest naive bar rose from
  7.83 (full pool) to 8.77 RMSE — confirming the easy rows are gone.

## D09 — Opponent-defense feature: scoped out of v1
- Date: 2026-06-18
- Status: Decided
- Context: The plan included an opponent-defense-strength matchup feature.
- Options: build it now · defer · drop.
- Decision: Not built in v1; flagged as a future extension.
- Why: Once the model comparison showed recent-average dominates and all three models
  tied just above the naive-beating floor, the expected marginal value of matchup
  features was low. Kept the model simple and interpretable instead.
- AI's role: n/a — scoping decision is mine, informed by the evaluation results.
- Verification: n/a (feature not built). Revisit if pushing for further accuracy; the
  README lists it as a known next step.

## D10 — One model for all positions
- Date: 2026-06-18
- Status: Decided
- Context: Whether to train a single model or one model per position.
- Options: single cross-position model · per-position models.
- Decision: A single model across QB/RB/WR/TE.
- Why: With a position-agnostic feature set (recent form, opportunity) the single model
  already beats the baseline by ~22% and stays simple. Per-position models add
  maintenance and overfitting risk for unclear gain; per-position *error analysis*
  captures the differences without needing separate models.
- AI's role: n/a — decision is mine; the per-position error breakdown informed it.
- Verification: Per-position RMSE (QB 7.68, RB 7.01, WR 7.13, TE 5.50) shows the single
  model beats the naive baseline in every position.

## D11 — Model selection: linear regression
- Date: 2026-06-18
- Status: Decided
- Context: Three models were compared; which one to ship.
- Options: linear regression · random forest · XGBoost.
- Decision: Ship linear regression. (Tree settings used for the comparison: RF —
  300 trees, depth 8, min_leaf 25; XGBoost — 400 trees, depth 4, lr 0.05,
  subsample/colsample 0.8. Lightly set, not heavily tuned.)
- Why: Cross-validated mean RMSE — LR 7.00, RF 6.99, XGBoost 7.04 — are tied within
  0.05, and the per-fold winner flips between LR and RF. With no accuracy gain, linear
  regression wins on simplicity, instant training, and full interpretability (a
  weighted recent average regressed to the league mean). I didn't over-tune the trees
  because they were never going to overtake a tied linear model.
- AI's role: Claude built the comparison and predicted up front that complexity
  wouldn't pay; I confirmed it with cross-validation and made the final call.
- Verification: Walk-forward CV (2021–2023) shows the three within 0.05 RMSE with no
  stable winner.

## D12 — Season weighting: all seasons equal
- Date: 2026-06-18
- Status: Decided
- Context: Whether to weight recent seasons more heavily than older ones.
- Options: equal weight · recency-weighted training.
- Decision: Weight all seasons (2019–2022 train) equally.
- Why: The signal is dominated by each player's own recent in-season games (the rolling
  features), not by which historical season a training row came from. Recency weighting
  adds a hyperparameter for speculative gain.
- AI's role: n/a — decision is mine.
- Verification: The ~22% improvement over naive is stable across every CV fold (2021,
  2022, 2023), indicating no season-recency problem.

## D13 — Report both RMSE and MAE; RMSE leads
- Date: 2026-06-18
- Status: Decided
- Context: Which error metric(s) to headline.
- Options: RMSE only · MAE only · both.
- Decision: Report both; lead with RMSE.
- Why: MAE is the typical miss in points (easy to explain); RMSE punishes the big
  misses — the boom/bust weeks that matter most here. RMSE leads because the tail is
  the hard part and the thing a model must improve. Reporting both shows I understand
  what each measures.
- AI's role: Claude explained the distinction; I adopted both.
- Verification: Both are reported throughout; the RMSE–MAE gap (8.77 vs 6.54) quantifies
  the heavy tail.

## D14 — Walk-forward cross-validation, not k-fold
- Date: 2026-06-18
- Status: Decided
- Context: A single held-out season can't tell whether a model ranking is real or luck.
- Options: single held-out season · random k-fold · walk-forward (expanding-window) CV.
- Decision: Walk-forward CV — each fold trains only on seasons before the test season
  (folds: test 2021, 2022, 2023).
- Why: Random k-fold is invalid for time series — shuffling seasons trains on the future
  to predict the past, which leaks information. Walk-forward mirrors real use and gives
  an honest read on stability.
- AI's role: Claude flagged that the single-season ranking couldn't be trusted and
  proposed walk-forward; I adopted it.
- Verification: CV confirmed the three models are tied (mean RMSE within 0.05) and that
  the ~22% beat over the naive baseline is stable across all folds.

## D15 — Packaging scope: README + charts; Streamlit deferred
- Date: 2026-06-18
- Status: Decided
- Context: How much to build for the deliverable.
- Options: notebook/writeup only · README + charts · README + charts + Streamlit app.
- Decision: README + three charts + this decision log. Streamlit demo deferred.
- Why: The portfolio value is the validated result, the honest limitations, and the
  documented reasoning — all captured in the README, charts, and this log. A Streamlit
  app is polish, not substance, and can be added later if a live demo is useful.
- AI's role: Claude recommended shipping the writeup first; I agreed and deferred Streamlit.
- Verification: README renders on GitHub with all three figures; the repo is reproducible
  via the documented run steps.

---

# Known limitations (state these honestly in interviews)

These are real gaps. Naming them is a strength; pretending the project covers them is not.

- **Boom blindness** — the model regresses to the mean and structurally cannot foresee
  explosions. Of 217 games that scored 25+ PPR in 2023, it predicted an average of 14.1.
- **No production serving** — this is a reproducible script pipeline, not a deployed
  service with monitoring, retraining, or latency guarantees.
- **No team MLOps** — no shared pipeline, CI for models, or experiment tracking at
  organizational scale (MLflow would be a natural stretch).
- **No model fine-tuning** — this is classical ML on tabular data, not LLM/deep-learning
  training. (MAKASI covers the LLM side; this project deliberately covers the ML side.)
- **Football is high-variance** — even a good model only modestly beats the naive
  baseline. The win is rigor and honesty, not a flashy accuracy number.
