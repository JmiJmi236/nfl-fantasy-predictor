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

Keep entries short. Revisit and mark `Superseded` rather than deleting — the
fact that you changed your mind *with a reason* is itself a signal.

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

# Decisions made so far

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
  on my machine with the expected columns (`fantasy_points_ppr`, `opponent_team`, etc.).

## D02 — Prediction target: next game's PPR points (regression)
- Date: 2026-06-17
- Status: Decided
- Context: Have to define exactly what the model predicts.
- Options: next-game points (regression) · season-lon