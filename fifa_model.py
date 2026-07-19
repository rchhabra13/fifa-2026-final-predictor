"""FIFA 2026 World Cup final predictor.

Pipeline:
  1. Load full international results history (1872 -> today).
  2. Compute rolling Elo ratings (World Football Elo rules) chronologically.
  3. Build per-match features (pre-match Elo, recent form).
  4. Train a gradient-boosted classifier for W/D/L; compare against an
     Elo-only logistic baseline on held-out tournaments.
  5. Predict the 2026 final (Spain vs Argentina) and derive trophy odds.

Usage:
  python fifa_model.py            # trains, evaluates, predicts the final
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss

DATA_PATH = "data/results.csv"
INITIAL_ELO = 1500.0
HOME_ADVANTAGE = 100.0  # Elo points when not on neutral ground
FORM_WINDOW = 10

# K-factors per World Football Elo convention
K_BY_TOURNAMENT = {
    "FIFA World Cup": 60,
    "Friendly": 20,
}
K_QUALIFIER = 40
K_CONTINENTAL = 50  # Euro, Copa América, AFCON, Asian Cup, Gold Cup, Nations League finals
K_DEFAULT = 30

CONTINENTAL = {
    "UEFA Euro", "Copa América", "African Cup of Nations", "AFC Asian Cup",
    "Gold Cup", "UEFA Nations League", "CONCACAF Nations League",
    "CONMEBOL–UEFA Cup of Champions",
    "Confederations Cup", "Oceania Nations Cup",
}


def k_factor(tournament: str) -> float:
    if tournament in K_BY_TOURNAMENT:
        return K_BY_TOURNAMENT[tournament]
    if "qualification" in tournament:
        return K_QUALIFIER
    if tournament in CONTINENTAL:
        return K_CONTINENTAL
    return K_DEFAULT


def goal_multiplier(goal_diff: int) -> float:
    if goal_diff <= 1:
        return 1.0
    if goal_diff == 2:
        return 1.5
    return (11 + goal_diff) / 8.0


@dataclass
class TeamState:
    elo: float = INITIAL_ELO
    recent: list = field(default_factory=list)  # (points, goal_diff) tuples

    def form(self):
        if not self.recent:
            return 1.0, 0.0  # neutral prior: ~1 ppg, 0 gd
        window = self.recent[-FORM_WINDOW:]
        pts = np.mean([p for p, _ in window])
        gd = np.mean([g for _, g in window])
        return pts, gd


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Walk matches chronologically, recording pre-match state as features
    and updating Elo/form after each played match. No leakage: every
    feature uses only matches strictly before the row's date."""
    states: dict[str, TeamState] = {}
    rows = []
    for row in df.itertuples(index=False):
        home = states.setdefault(row.home_team, TeamState())
        away = states.setdefault(row.away_team, TeamState())
        home_ppg, home_gd = home.form()
        away_ppg, away_gd = away.form()
        elo_home_adj = home.elo + (0 if row.neutral else HOME_ADVANTAGE)
        rows.append({
            "date": row.date,
            "home_team": row.home_team,
            "away_team": row.away_team,
            "tournament": row.tournament,
            "elo_home": home.elo,
            "elo_away": away.elo,
            "elo_diff": elo_home_adj - away.elo,
            "home_ppg": home_ppg,
            "home_gdpg": home_gd,
            "away_ppg": away_ppg,
            "away_gdpg": away_gd,
            "neutral": int(row.neutral),
            "is_world_cup": int(row.tournament == "FIFA World Cup"),
            "home_score": row.home_score,
            "away_score": row.away_score,
        })
        if pd.isna(row.home_score):
            continue  # unplayed (the 2026 final) — features only, no update
        # Elo update
        expected = 1.0 / (1.0 + 10 ** ((away.elo - elo_home_adj) / 400.0))
        if row.home_score > row.away_score:
            actual, hp, ap = 1.0, 3, 0
        elif row.home_score < row.away_score:
            actual, hp, ap = 0.0, 0, 3
        else:
            actual, hp, ap = 0.5, 1, 1
        gd = int(abs(row.home_score - row.away_score))
        delta = k_factor(row.tournament) * goal_multiplier(gd) * (actual - expected)
        home.elo += delta
        away.elo -= delta
        home.recent.append((hp, row.home_score - row.away_score))
        away.recent.append((ap, row.away_score - row.home_score))
    feats = pd.DataFrame(rows)
    played = feats["home_score"].notna()
    feats.loc[played, "outcome"] = np.select(
        [feats.loc[played, "home_score"] > feats.loc[played, "away_score"],
         feats.loc[played, "home_score"] < feats.loc[played, "away_score"]],
        [0, 2], default=1)  # 0=home win, 1=draw, 2=away win
    return feats, states


FEATURES = ["elo_home", "elo_away", "elo_diff", "home_ppg", "home_gdpg",
            "away_ppg", "away_gdpg", "neutral", "is_world_cup"]


def fit_gbm(train: pd.DataFrame) -> HistGradientBoostingClassifier:
    model = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
        l2_regularization=1.0, random_state=42)
    model.fit(train[FEATURES], train["outcome"].astype(int))
    return model


def fit_elo_baseline(train: pd.DataFrame) -> LogisticRegression:
    model = LogisticRegression(max_iter=1000)
    model.fit(train[["elo_diff", "neutral"]], train["outcome"].astype(int))
    return model


def evaluate(name, model, cols, test):
    probs = model.predict_proba(test[cols])
    y = test["outcome"].astype(int)
    ll = log_loss(y, probs, labels=[0, 1, 2])
    acc = accuracy_score(y, probs.argmax(axis=1))
    print(f"  {name:<22} log-loss {ll:.4f}   accuracy {acc:.3f}   (n={len(test)})")
    return ll


def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    feats, states = build_features(df)
    played = feats[feats["outcome"].notna()].copy()
    # skip each team's first 30 matches — Elo still converging in the 1800s
    counts = {}
    keep = []
    for r in played.itertuples(index=False):
        counts[r.home_team] = counts.get(r.home_team, 0) + 1
        counts[r.away_team] = counts.get(r.away_team, 0) + 1
        keep.append(counts[r.home_team] > 30 and counts[r.away_team] > 30)
    played = played[keep]

    # ---- Backtest 1: hold out the 2022 World Cup ----
    print("\n== Backtest: 2022 World Cup (train < 2022-11-20) ==")
    train = played[played["date"] < "2022-11-20"]
    test = played[(played["tournament"] == "FIFA World Cup") & (played["date"].dt.year == 2022)]
    evaluate("Elo baseline", fit_elo_baseline(train), ["elo_diff", "neutral"], test)
    evaluate("Gradient boosting", fit_gbm(train), FEATURES, test)

    # ---- Backtest 2: the 2026 tournament itself (train < kickoff) ----
    print("\n== Backtest: 2026 World Cup, 103 played matches (train < 2026-06-11) ==")
    train = played[played["date"] < "2026-06-11"]
    test = played[(played["tournament"] == "FIFA World Cup") & (played["date"].dt.year == 2026)]
    evaluate("Elo baseline", fit_elo_baseline(train), ["elo_diff", "neutral"], test)
    gbm = evaluate("Gradient boosting", fit_gbm(train), FEATURES, test)

    # ---- Final prediction: retrain on everything played ----
    print("\n== 2026 Final: Spain vs Argentina (MetLife Stadium, neutral) ==")
    final_row = feats[feats["outcome"].isna()].iloc[[-1]]
    a, b = final_row.iloc[0]["home_team"], final_row.iloc[0]["away_team"]
    print(f"  Pre-match Elo: {a} {final_row.iloc[0]['elo_home']:.0f}, "
          f"{b} {final_row.iloc[0]['elo_away']:.0f}")
    model = fit_gbm(played)
    p_home, p_draw, p_away = model.predict_proba(final_row[FEATURES])[0]
    print(f"  90-minute result: {a} {p_home:.1%}, draw {p_draw:.1%}, {b} {p_away:.1%}")
    # Trophy odds: draws go to extra time + penalties; split the draw
    # probability by relative strength conditional on a decisive result.
    share_home = p_home / (p_home + p_away)
    trophy_home = p_home + p_draw * share_home
    trophy_away = p_away + p_draw * (1 - share_home)
    print(f"\n  TROPHY: {a} {trophy_home:.1%}  |  {b} {trophy_away:.1%}")
    winner = a if trophy_home > trophy_away else b
    print(f"  Predicted champion: {winner}")


if __name__ == "__main__":
    main()
