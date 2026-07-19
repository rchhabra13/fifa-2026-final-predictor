# FIFA 2026 World Cup Final Predictor

A machine-learning model that predicts the winner of the 2026 FIFA World Cup
final — **Spain vs Argentina, 19 July 2026, MetLife Stadium** — trained on 150
years of international football history.

**Prediction (locked in before kickoff, 19 Jul 2026, ~2 PM EDT):**

| | Spain | Draw | Argentina |
|---|---|---|---|
| 90 minutes | 38.9% | 27.6% | 33.6% |
| **Trophy** | **53.6%** | — | **46.4%** |

**Predicted champion: Spain** — but effectively a coin flip (Elo gap of just
23 points: Spain 2304, Argentina 2281).

---

## How it works

### 1. Data

[martj42/international_results](https://github.com/martj42/international_results)
(CC0): ~49,500 full internationals from the first-ever match (Scotland 0-0
England, 1872) through the 2026 semifinals. The snapshot committed at
`data/results.csv` was frozen **before the final kicked off** — the last row is
the unplayed Spain–Argentina final with `NA` scores. This freeze is what makes
every backtest below honestly out-of-sample and reproducible.

### 2. Elo ratings

Ratings are computed chronologically over the entire history using
[World Football Elo](https://www.eloratings.net/about) conventions:

- K-factor by stakes: World Cup 60, continental championships 50
  (Euro, Copa América, AFCON, Asian Cup, Gold Cup, Nations Leagues),
  qualifiers 40, friendlies 20, other 30
- Goal-difference multiplier: 1.0 / 1.5 / (11 + diff) ⁄ 8
- +100 Elo home advantage, disabled on neutral ground
- Symmetric zero-sum updates

### 3. Features (leakage-free)

Each match row records only what was knowable **before** that match:

| Feature | Description |
|---|---|
| `elo_home`, `elo_away` | Pre-match Elo of each side |
| `elo_diff` | Home-advantage-adjusted Elo difference |
| `home_ppg`, `away_ppg` | Points per game, last 10 matches |
| `home_gdpg`, `away_gdpg` | Goal difference per game, last 10 matches |
| `neutral` | Neutral-venue flag |
| `is_world_cup` | World Cup match flag |

The feature builder walks matches in date order and updates ratings/form only
*after* emitting a row's features, so no feature ever sees its own result.

### 4. Model

`HistGradientBoostingClassifier` (scikit-learn) over three classes —
home win / draw / away win — benchmarked against a logistic regression on
Elo difference alone. Each team's first 30 matches are dropped from training
(Elo burn-in). The final prediction retrains on every played match through the
2026 semifinals.

### 5. Trophy odds

A knockout final can't end in a draw, so the 90-minute draw probability is
split between the teams in proportion to their decisive-result strength
(a proxy for extra time + penalties):
`P(trophy_A) = P(A) + P(draw) · P(A) / (P(A) + P(B))`.

## Backtests (all out-of-sample)

| Holdout | Model | Log-loss | Accuracy |
|---|---|---|---|
| 2022 World Cup (64 matches) | Elo baseline | 1.080 | 0.500 |
| 2022 World Cup (64 matches) | Gradient boosting | 1.089 | 0.531 |
| 2026 World Cup, all 103 played matches | Elo baseline | 0.851 | 0.650 |
| 2026 World Cup, all 103 played matches | **Gradient boosting** | **0.847** | 0.641 |

The 2026 backtest trains strictly on matches before the tournament kicked off
(2026-06-11) and predicts the 103 matches actually played — a true
walk-forward test on the very tournament being predicted. Random guessing
scores log-loss 1.099; a naive class-frequency model ~1.02.

## Verification

The pipeline was adversarially reviewed by independent passes across three
lenses (data leakage, Elo-convention correctness, statistical methodology),
with every finding re-verified before acceptance. One real defect was found
and fixed: the CONCACAF Nations League fell through to K=30 while its own
qualifiers matched the `qualification` rule at K=40 — a qualifier moved
ratings more than the competition it qualified for. Correcting it (K=50,
matching the UEFA equivalent) shifted host-nation Elos by up to ~6 points and
the final's trophy probabilities by ~0.7 pp; the predicted champion was
unchanged. Tournament facts (finalists, all 31 knockout scores) were
cross-checked against FIFA.com, ESPN, and Wikipedia.

## Reproduce

```bash
git clone https://github.com/rchhabra13/fifa-2026-final-predictor.git
cd fifa-2026-final-predictor
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python fifa_model.py
```

(Plain `pip install -r requirements.txt` in any Python ≥3.10 venv works too.)

To re-run with post-final data, re-download the live dataset — but note the
backtests are only honest against the frozen snapshot:

```bash
curl -L -o data/results.csv \
  https://raw.githubusercontent.com/martj42/international_results/master/results.csv
```

## Project structure

```
├── fifa_model.py      # entire pipeline: Elo → features → train → backtest → predict
├── data/results.csv   # frozen pre-final snapshot (CC0, martj42/international_results)
├── requirements.txt
└── README.md
```

## Limitations

- No player-level information: injuries, suspensions, squad quality, and
  Messi's existence are all invisible to the model except through results.
- Draw-split for extra time/penalties is a heuristic, not a fitted model —
  penalty shootouts are close to coin flips anyway.
- 3-class football prediction has a low accuracy ceiling (~55% is
  bookmaker-grade on knockout football); the honest signal is log-loss
  against the Elo baseline.
- A 53.6/46.4 edge is a lean, not a call. Football happens.

## License

Code: [MIT](LICENSE). Data: CC0 1.0, courtesy of
[martj42/international_results](https://github.com/martj42/international_results).
