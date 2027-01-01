"""Season holdout for utilization. Run from the repo with

    python scripts/eval_utilization.py [--db data/nfl_data.db] [--save-model PATH]
    python -m pytest scripts/eval_utilization.py

Fantasy Life reports R² for stability as well as future PPR. Use squared
Pearson r (the R² of a simple regression with intercept) on held-out pairs.
The extra predictive R² columns use the frozen PPG forecasts directly.
"""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import settings
from src.features import feature_engineering as features
from src.features.utilization_score import UtilizationScoreCalculator
from src.features import utilization_weight_optimizer as fitting

TRAIN = range(2018, 2022)
TEST = range(2022, 2026)
# https://www.fantasylife.com/articles/fantasy/the-utilization-score-understanding-player-roles-and-performance
BENCHMARKS = {"RB": (.57, .37, .57), "WR": (.45, .29, .54), "TE": (.54, .34, .61)}


def load_weekly(path):
    """Use the repo's PPR label and regular seasons only. Keep bye-week gaps."""
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        data = pd.read_sql_query("""
            SELECT w.*, p.position
            FROM player_weekly_stats w JOIN players p ON p.player_id = w.player_id
            WHERE w.season BETWEEN 2018 AND 2025
              AND w.week BETWEEN 1 AND CASE WHEN w.season < 2021 THEN 17 ELSE 18 END
              AND p.position IN ('RB', 'WR', 'TE', 'QB')
              AND w.fantasy_points IS NOT NULL
        """, db)
    if data.duplicated(["player_id", "season", "week"]).any():
        raise ValueError("Duplicate player-weeks in player_weekly_stats")
    for pos in BENCHMARKS:
        missing = set(range(2018, 2026)) - set(data.loc[data.position == pos, "season"])
        if missing:
            raise ValueError(f"Missing {pos} seasons: {sorted(missing)}")
    totals = features.sameweek_team_totals(data, path).filter(regex="^sameweek_team_")
    return data.join(totals.fillna(0))


def metrics(rows, ceiling=None):
    """Four scores through t vs PPG in games t+1..t+4. No overlapping windows."""
    df = fitting.with_ppr_targets(rows)
    groups = df.groupby(["player_id", "season"], sort=False)
    score = df.utilization_score
    following = groups.utilization_score.shift(-1).where(groups.week.shift(-1) == df.week + 1)
    trailing = sum(groups.utilization_score.shift(i) for i in range(4)) / 4
    future = df.target_4w / 4
    weekly = score.notna() & df.target_1w.notna()
    four = trailing.notna() & future.notna()
    result = dict(stability=score.corr(following) ** 2, week=score.corr(df.target_1w) ** 2,
                  four=trailing.corr(future) ** 2, n_week=weekly.sum(), n_four=four.sum())
    if ceiling is not None:
        result["pred_week"] = r2_score(df.target_1w[weekly], score[weekly] * ceiling / 100)
        result["pred_four"] = r2_score(future[four], trailing[four] * ceiling / 100)
    return result


def evaluate(data):
    train = data[data.season.isin(TRAIN)]
    test = data[data.season.isin(TEST)]
    model = fitting.fit_utilization_model(train)
    scored = fitting.score_utilization(test, model)
    print("Fit 2018-21 | regular season | R² shown as observed/Fantasy Life")
    print("Test       Pos   WoW stability   Next-week PPR   Four-game PPG   PPG forecast R²    Pairs")
    print("                                                                  week    four    week / four")
    for period, subset in (("2022-25", scored), ("2024", scored[scored.season == 2024])):
        for pos, bench in BENCHMARKS.items():
            m = metrics(subset[subset.position == pos], model["__calibration__"][pos]["ceiling"])
            values = "     ".join(f"{m[k]:.3f}/{b:.2f}" for k, b in zip(("stability", "week", "four"), bench))
            print(f"{period:<10} {pos:<5} {values}       {m['pred_week']:6.3f}  {m['pred_four']:6.3f}"
                  f"    {m['n_week']:4d} / {m['n_four']:4d}")
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=settings.DB_PATH)
    parser.add_argument("--save-model", type=Path, help="New JSON file for this split only")
    args = parser.parse_args()
    if not args.db.is_file():
        parser.error(f"Missing SQLite database {args.db}. Pass --db with player_weekly_stats and players.")
    model = evaluate(load_weekly(args.db))
    if args.save_model:
        with args.save_model.open("x") as f:
            json.dump(model, f, indent=2, allow_nan=False)


# Run these offline regression checks explicitly with pytest on this file.
def test_season_boundaries_byes_and_nonoverlapping_windows():
    data = pd.DataFrame({
        "player_id": "p", "season": [2022] * 9 + [2023],
        "week": [1, 2, 3, 4, 6, 7, 8, 9, 10, 1],
        "fantasy_points": [1, 2, 3, 100, 5, 6, 7, 8, 9, 1000],
        "utilization_score": np.arange(10),
    })
    out = fitting.with_ppr_targets(data.iloc[::-1])
    assert np.isnan(out.loc[3, "target_1w"])  # bye
    assert out.loc[3, "target_4w"] == 26
    assert np.isnan(out.loc[8, "target_1w"]) and np.isnan(out.loc[5, "target_4w"])
    m = metrics(out)
    assert m["n_week"] == 7 and m["n_four"] == 2
    np.testing.assert_allclose([m["stability"], m["four"]], [1, 1])
    assert m["week"] < .5


def test_normalization_requires_specific_fitted_bounds(tmp_path, monkeypatch):
    import pytest
    monkeypatch.setattr(settings, "MODELS_DIR", tmp_path)
    calc = UtilizationScoreCalculator()
    calc._bounds_path().write_text('{"RB|snap_share_pct":[0,80]}')
    series = pd.Series([10., 20., 40.])
    with pytest.raises(ValueError, match="bounds"):
        calc._percentile_normalize(series, "RB", "snap_share_pct")
    calc.position_percentiles = {("RB", "snap_share_pct"): (0., 80.)}
    with pytest.raises(ValueError, match="bounds"):
        calc._percentile_normalize(series, "WR", "snap_share_pct")
    for x in (series, series.iloc[1:2]):
        assert calc._percentile_normalize(x, "RB", "snap_share_pct").loc[1] == 25


def test_real_ppr_both_horizons_config_and_normalized_alias(monkeypatch):
    import pytest
    rng = np.random.default_rng(45)
    a, b, decoy = rng.uniform(0, 100, (3, 400))
    monkeypatch.setitem(settings.UTILIZATION_WEIGHTS["WR"], "added", .01)
    df = pd.DataFrame({
        "position": "WR", "season": np.repeat(range(2018, 2022), 100),
        "air_yards_norm": a, "added_norm": b, "target_share_norm": decoy,
        "air_yards_share_pct": decoy, "target_share_pct": a,
        "target_1w": a / 5 - 2, "target_4w": 4 * b / 5, "target_util_1w": decoy,
    })
    weights = fitting.fit_utilization_weights(df, target_col="target_util_1w")["WR"]
    assert weights["added"] > .35 and weights["air_yards_share"] > .35
    assert weights["target_share"] < .1 and weights["high_value_touch"] == 0
    assert sum(weights.values()) == pytest.approx(1.)
    with pytest.raises(ValueError, match="PPR"):
        fitting.fit_utilization_weights(df.drop(columns=["target_1w", "target_4w"]))
    with pytest.raises(ValueError, match="normalized"):
        fitting.fit_utilization_weights(df.drop(columns=df.filter(regex="_norm$").columns))


def test_cv_only_trains_on_earlier_seasons(monkeypatch):
    sizes = []
    fit = fitting._fit

    def record(x, y, floor, alpha):
        sizes.append((len(x), y.max()))
        return fit(x, y, floor, alpha)

    monkeypatch.setattr(fitting, "_fit", record)
    x = np.arange(400.)
    df = pd.DataFrame({"position": "RB", "season": np.repeat(range(2018, 2022), 100),
                       "snap_share_norm": x / 4, "rush_share_norm": x % 91, "target_1w": x})
    fitting.fit_utilization_weights(df.sample(frac=1, random_state=0))
    assert set(sizes[:-1]) == {(100, 99), (200, 199), (300, 299)}
    assert sizes[-1] == (400, 399)


def test_calibration_and_tiers_are_fitted_per_position():
    import pytest
    x = np.arange(100.)
    tables = {pos: fitting._calibrate(x, x * slope) for pos, slope in [("RB", .25), ("TE", .1)]}
    model = json.loads(json.dumps({"__calibration__": tables}))
    calc = UtilizationScoreCalculator(weights=model)
    assert calc.get_utilization_tier(40, "RB") == "Below Average"
    assert calc.get_utilization_tier(100, "TE") == "Elite"
    rb = calc.get_expected_ppg_range(100, "RB")
    te = calc.get_expected_ppg_range(100, "TE")
    assert rb["min"] < rb["avg"] < rb["max"]
    assert rb["avg"] == pytest.approx(94.5 * .25)
    assert te["avg"] == pytest.approx(94.5 * .10)
    with pytest.raises(ValueError, match="calibration"):
        calc.get_expected_ppg_range(50, "WR")


def test_filtered_sql_shares_and_lag(tmp_path, monkeypatch):
    path = tmp_path / "weekly.db"
    monkeypatch.setattr(settings, "DB_PATH", path)
    rows = pd.DataFrame({
        "player_id": ["a", "b"] * 3, "team": "A", "season": 2024,
        "week": [1, 1, 2, 2, 3, 3], "targets": [2, 8, 6, 4, 0, 0],
        "rushing_attempts": [3, 9, 8, 2, 0, 0], "air_yards": [5, 15, 50, -5, -1, 0],
        "rushing_yards": 0, "receiving_yards": 0, "receptions": 0,
        "rush_inside_5": [1, 1, 0, 0, 0, 0], "redzone_targets": [1, 4, 0, 0, 0, 0],
    }, index=[11, 8, 6, 3, 2, 1])
    with closing(sqlite3.connect(path)) as conn:
        rows.to_sql("player_weekly_stats", conn, index=False)
        pd.DataFrame({"player_id": ["a", "b"], "position": ["RB", "WR"]}).to_sql(
            "players", conn, index=False
        )
    rows["position"] = ["RB", "WR"] * 3
    fe = features.FeatureEngineer()
    full = fe._create_base_features(rows)
    subset = fe._create_base_features(rows.iloc[::2])
    names = ["target_share_pct", "rush_share_pct", "air_yards_share_pct",
             "redzone_target_share_pct", "goal_line_carry_share_pct", "team_wr_target_share"]
    pd.testing.assert_frame_equal(full.loc[subset.index, names], subset[names])
    np.testing.assert_allclose(subset.loc[11, names].astype(float), [20, 25, 25, 20, 50, 80])
    assert full[names].ge(0).all().all() and full[names].le(100).all().all()
    np.testing.assert_allclose(full.groupby("week").target_share_pct.sum(), [100, 100, 0])
    assert not any(c.startswith("sameweek_") for c in subset)
    for roll in (fe._create_causal_rolling_features, fe._create_rolling_features):
        rolled = roll(subset.copy())
        np.testing.assert_allclose(rolled.target_share_pct_roll3_mean, [np.nan, 20, 40])
        np.testing.assert_allclose(rolled.air_yards_share_pct_roll3_mean, [np.nan, 25, 62.5])


def test_holdout_freezes_model_and_matches_serving(tmp_path, monkeypatch, capsys):
    """Exercise the SQLite -> model -> JSON -> live feature path end to end."""
    import pytest
    path = tmp_path / "panel.db"
    monkeypatch.setattr(settings, "DB_PATH", path)
    monkeypatch.setattr(settings, "MODELS_DIR", tmp_path)
    records = []
    players = []
    for pos in BENCHMARKS:
        for n in range(6):
            player = f"{pos}{n}"
            players.append((player, pos))
            for season in range(2018, 2026):
                for week in range(1, 13):
                    volume = 2 * n + week % 3
                    records.append(dict(
                        player_id=player, team="A", season=season, week=week,
                        targets=volume, rushing_attempts=n, air_yards=volume * 10,
                        receptions=n, receiving_yards=n * 10, receiving_tds=0,
                        rushing_yards=n * 4, rushing_tds=0, redzone_targets=n % 2,
                        snap_count=volume * 4, team_snaps=60, fantasy_points=volume * 1.5,
                    ))
    with closing(sqlite3.connect(path)) as conn:
        pd.DataFrame(players, columns=["player_id", "position"]).to_sql("players", conn, index=False)
        pd.DataFrame(records).to_sql("player_weekly_stats", conn, index=False)
    weekly = load_weekly(path)
    original = evaluate(weekly)
    assert original["__train_seasons__"] == list(TRAIN)
    assert "2022-25" in capsys.readouterr().out
    weekly.loc[weekly.season.isin(TEST), "fantasy_points"] *= 100
    assert evaluate(weekly) == original

    artifact = tmp_path / "utilization_weights.json"
    artifact.write_text(json.dumps(original, allow_nan=False))
    model = json.loads(artifact.read_text())
    test = weekly[weekly.season == 2024]
    expected = fitting.score_utilization(test, model)
    assert expected.utilization_score.between(0, 100).all()
    normalized = UtilizationScoreCalculator(weights=model).calculate_all_scores(test, pd.DataFrame())
    live = features.FeatureEngineer()._create_base_features(normalized)
    np.testing.assert_allclose(live.utilization_score, expected.utilization_score)
    assert not np.allclose(live.utilization_score, normalized.utilization_score)
    with pytest.raises(ValueError, match="full-roster"):
        fitting.score_utilization(test.drop(columns=["sameweek_team_targets"]), model)
    with pytest.raises(ValueError, match="does not match"):
        features.FeatureEngineer()._create_base_features(normalized.assign(utilization_score=12.))


if __name__ == "__main__":
    main()
