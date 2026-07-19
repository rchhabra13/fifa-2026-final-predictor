# FIFA 2026 World Cup Final Predictor

A machine learning model that predicted the outcome of the 2026 FIFA World Cup
final (Spain vs Argentina, 19 July 2026, MetLife Stadium) from 150 years of
international match history. The prediction was committed to this repository
approximately one hour before kickoff.

## Prediction vs. Outcome

| | Predicted (pre-kickoff) | Actual |
|---|---|---|
| 90-minute result | Spain 38.9% · Draw 27.6% · Argentina 33.6% | Draw (0-0) |
| Champion | **Spain, 53.6%** (Argentina 46.4%) | **Spain**, 1-0 a.e.t. (Ferran Torres, 106') |

The model's championship call was correct. The match followed the model's
second-most-likely 90-minute path — a draw — with the title then decided in
extra time in favor of the side the draw-split allocation favored. Spain's
victory secured their second World Cup title.

## Overview

The pipeline consists of four stages, implemented in a single script
([`fifa_model.py`](fifa_model.py)):

1. **Rating computation** — Elo ratings for every national team, computed
   chronologically over the full match history.
2. **Feature construction** — leakage-free, point-in-time features per match.
3. **Model training and evaluation** — a gradient-boosted classifier for
   win/draw/loss probabilities, benchmarked against an Elo-only baseline on
   held-out tournaments.
4. **Final prediction** — match-outcome probabilities for the final, converted
   to championship probabilities.

## Data

Source: [martj42/international_results](https://github.com/martj42/international_results)
(CC0 1.0), containing every full international match from 30 November 1872
onward. The snapshot committed at [`data/results.csv`](data/results.csv)
(49,521 matches) was frozen before the final kicked off; its last row is the
then-unplayed final with `NA` scores. Freezing the snapshot makes all
evaluations below reproducible exactly as they were run pre-match.

## Methodology

### Elo ratings

Ratings follow [World Football Elo](https://en.wikipedia.org/wiki/World_Football_Elo_Ratings)
conventions:

- Match-importance K-factors: World Cup 60; continental championships 50
  (Euro, Copa América, AFCON, Asian Cup, Gold Cup, Nations Leagues);
  qualifiers 40; friendlies 20; other competitions 30.
- Goal-difference multiplier: 1.0 (≤1), 1.5 (2), (11 + N) / 8 (≥3).
- Home advantage of +100 rating points, suppressed on neutral ground.
- Zero-sum symmetric updates, processed in strict date order.

### Features

Each match row contains only information available before that match was
played. The chronological feature builder records pre-match state, then
applies rating and form updates afterward, structurally preventing target
leakage.

| Feature | Description |
|---|---|
| `elo_home`, `elo_away` | Pre-match Elo rating of each team |
| `elo_diff` | Home-advantage-adjusted rating difference |
| `home_ppg`, `away_ppg` | Points per game over the previous 10 matches |
| `home_gdpg`, `away_gdpg` | Goal difference per game over the previous 10 matches |
| `neutral` | Neutral-venue indicator |
| `is_world_cup` | World Cup match indicator |

### Model

A `HistGradientBoostingClassifier` (scikit-learn) predicts three classes:
home win, draw, away win. A logistic regression on rating difference alone
serves as the baseline. Each team's first 30 matches are excluded from
training to allow Elo convergence. The production prediction retrains on all
matches played through the 2026 semifinals.

### Championship probability

Because a final cannot end drawn, the 90-minute draw probability is allocated
between the teams proportionally to their decisive-result probabilities, as a
proxy for extra time and penalties:

```
P(title_A) = P(A) + P(draw) · P(A) / (P(A) + P(B))
```

## Evaluation

All evaluations are strictly out-of-sample with time-ordered splits.

| Holdout | Model | Log-loss | Accuracy |
|---|---|---|---|
| 2022 World Cup (64 matches) | Elo baseline | 1.080 | 0.500 |
| 2022 World Cup (64 matches) | Gradient boosting | 1.089 | 0.531 |
| 2026 World Cup (103 matches) | Elo baseline | 0.851 | 0.650 |
| 2026 World Cup (103 matches) | **Gradient boosting** | **0.847** | 0.641 |

The 2026 evaluation is a walk-forward test: training uses only matches played
before the tournament began (11 June 2026), and the test set is the 103
tournament matches completed before the final. Reference points: uniform
random guessing yields log-loss 1.099; a class-frequency baseline
approximately 1.02.

## Verification

Before the prediction was finalized, the pipeline underwent an independent
adversarial review across three dimensions: data leakage, Elo-convention
correctness, and statistical methodology, with each finding re-verified
before acceptance. The review identified one defect: the CONCACAF Nations
League received the default K-factor (30) while its qualifiers received 40,
inverting the intended importance ordering. The correction (K=50, consistent
with the UEFA equivalent) shifted host-nation ratings by up to ~6 points and
final-match probabilities by ~0.7 percentage points; the predicted champion
was unchanged. Tournament facts (finalists and all knockout results) were
cross-verified against FIFA.com, ESPN, and Wikipedia.

## Reproducing

```bash
git clone https://github.com/rchhabra13/fifa-2026-final-predictor.git
cd fifa-2026-final-predictor
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python fifa_model.py
```

Any Python ≥3.10 environment with `pip install -r requirements.txt` is
equivalent. Note that re-downloading the upstream dataset will include the
final's result; the committed snapshot preserves the pre-match state on which
all reported metrics were produced.

## Repository structure

```
├── fifa_model.py      # full pipeline: ratings → features → training → evaluation → prediction
├── data/results.csv   # frozen pre-final snapshot (CC0, martj42/international_results)
├── requirements.txt
└── README.md
```

## Limitations

- The model observes teams only through match results. Player availability,
  injuries, suspensions, and tactical factors enter only indirectly.
- The extra-time/penalty allocation is a heuristic rather than a fitted
  model.
- Three-class football outcome prediction has an inherently low accuracy
  ceiling; log-loss relative to a strong baseline is the more informative
  metric than raw accuracy.
- A 53.6% championship probability represents a modest edge, not a
  confident classification. The correct call in a single match is weak
  evidence of model quality; the 103-match walk-forward evaluation is the
  substantive result.

## License

Code is released under the [MIT License](LICENSE). Data is CC0 1.0, from
[martj42/international_results](https://github.com/martj42/international_results).
