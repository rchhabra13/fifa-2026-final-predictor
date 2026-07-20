# FIFA 2026 World Cup Final Predictor

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-orange)
![Data](https://img.shields.io/badge/data-CC0-lightgrey)

A machine learning model that predicted the winner of the 2026 FIFA World Cup
final before kickoff. Trained on 150 years of international football results,
validated walk-forward on the 2026 tournament itself, and committed to this
repository roughly one hour before Spain and Argentina took the field at
MetLife Stadium on 19 July 2026.

The model gave Spain a 53.6% chance of lifting the trophy. Spain won 1-0 in
extra time.

## Prediction vs. outcome

| | Prediction | Result |
|---|---|---|
| Champion | **Spain** — 53.6% probability | **Spain** — beat Argentina 1-0 after extra time (Ferran Torres, 106') |
| 90-minute outcome | Spain win 38.9% · Draw 27.6% · Argentina win 33.6% | Draw — 0-0 after 90 minutes |

The championship call was correct, and the match itself followed the model's
second-most-likely path: level after 90 minutes, then decided in extra time in
favor of the side the model rated stronger. The prediction's timing is
verifiable from this repository's commit history.

## Quick start

```bash
git clone https://github.com/rchhabra13/fifa-2026-final-predictor.git
cd fifa-2026-final-predictor
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python fifa_model.py
```

The script trains the model, runs both backtests, and prints the final
prediction in about a minute. Everything runs from the committed data
snapshot, so the output reproduces the numbers reported below exactly.

## How it works

The entire pipeline lives in a single script, [`fifa_model.py`](fifa_model.py),
and moves through four stages.

**Data.** The model trains on
[martj42/international_results](https://github.com/martj42/international_results)
(CC0), a continuously updated record of every full international match since
Scotland and England drew 0-0 in 1872. The snapshot committed at
[`data/results.csv`](data/results.csv) holds 49,521 matches and was frozen
before the final kicked off — its last row is the then-unplayed final with
empty scores. That freeze is what keeps every evaluation in this repository
honest and reproducible: the data cannot know the answer.

**Elo ratings.** Team strength is computed chronologically using
[World Football Elo](https://en.wikipedia.org/wiki/World_Football_Elo_Ratings)
conventions. Matches move ratings in proportion to their stakes (K-factor 60
for World Cup matches, 50 for continental championships, 40 for qualifiers,
20 for friendlies), larger wins move them further through a goal-difference
multiplier, and home sides receive a +100 rating adjustment that is switched
off on neutral ground. Going into the final, Spain (2304) and Argentina (2281)
held the two highest ratings in the world.

**Features.** Each match is described by nine features: both teams' pre-match
Elo ratings, the home-advantage-adjusted rating gap, each side's points and
goal difference per game over its previous ten matches, a neutral-venue flag,
and a World Cup flag. The feature builder walks the history in date order and
records a match's features before applying its result, which structurally
rules out target leakage — no feature can ever see its own match's outcome.

**Model.** A gradient-boosted tree classifier (scikit-learn's
`HistGradientBoostingClassifier`) produces win, draw, and loss probabilities,
benchmarked against a logistic regression on rating difference alone. Because
a final cannot end in a draw, the 90-minute draw probability is reallocated
between the teams in proportion to their decisive-result strength, serving as
a simple proxy for extra time and penalties.

## Evaluation

Both backtests use strict time-ordered splits: the model only ever predicts
matches played after everything it trained on.

| Holdout | Model | Log-loss | Accuracy |
|---|---|---|---|
| 2022 World Cup (64 matches) | Elo baseline | 1.080 | 0.500 |
| 2022 World Cup (64 matches) | Gradient boosting | 1.089 | 0.531 |
| 2026 World Cup (103 matches) | Elo baseline | 0.851 | 0.650 |
| 2026 World Cup (103 matches) | **Gradient boosting** | **0.847** | 0.641 |

The 2026 test is the one that matters: trained only on matches played before
the tournament opened on 11 June 2026, the model then predicted all 103
tournament matches completed before the final — exactly the position a
forecaster faced in real time. For context, uniform guessing scores a
log-loss of 1.099 and a class-frequency baseline roughly 1.02.

## Verification

Before the prediction was locked, the pipeline went through an independent
adversarial review covering data leakage, Elo-convention correctness, and
statistical methodology, with each candidate finding re-verified before being
accepted. The review surfaced one genuine defect: the CONCACAF Nations League
fell through to the default K-factor of 30 while its own qualifiers received
40, so qualifying matches moved ratings more than the competition they led to.
Correcting it (to 50, matching the UEFA equivalent) shifted host-nation
ratings by up to six points and the final probabilities by about 0.7
percentage points, without changing the predicted champion. Tournament facts —
the finalists and all 31 knockout results — were cross-checked against
FIFA.com, ESPN, and Wikipedia.

## Repository structure

```
├── fifa_model.py      # full pipeline: ratings → features → training → evaluation → prediction
├── data/results.csv   # frozen pre-final snapshot (CC0, martj42/international_results)
├── requirements.txt
└── README.md
```

## Limitations

The model sees teams only through their results. Injuries, suspensions, squad
depth, and tactics enter the picture only as they show up on scoreboards. The
extra-time and penalty allocation is a heuristic rather than a fitted model.
And a single correct call, at 53.6% confidence, is weak evidence on its own —
the 103-match walk-forward evaluation is the substantive result here, and it
shows a modest but real edge over a strong Elo baseline rather than anything
resembling certainty. Three-way football outcomes carry an inherently low
accuracy ceiling; log-loss against a strong baseline is the honest metric.

## License

Code is released under the [MIT License](LICENSE). Match data is CC0 1.0,
generously maintained at
[martj42/international_results](https://github.com/martj42/international_results).
