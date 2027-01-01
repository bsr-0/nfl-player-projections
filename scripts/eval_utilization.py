"""Utilization score plan and evaluation guide

Goal
    Measure how well opportunity predicts future PPR for RB, WR and TE.
    Start from fix/utilization-denominators (5d9825e6), which corrected air
    yards, rushing and stored target shares. The util/fitting branch owns this
    harness, the optimizer, live features and the normalization and lookup
    methods in utilization_score.py. The parallel util/components branch owns
    component formulas. Keep these workstreams separate pending review.

Original plan
    1. Fit on regular seasons 2018–21 only. Freeze the model for 2022–25.
       Compare 2024 before and after on identical player-weeks and data sources.
       Report the position-level metrics below alongside Fantasy Life's published
       benchmarks. Keep the holdout out of tuning and calibration.
    2. Fit nonnegative weights on the same configured 0–100 normalized columns
       used at scoring. Optimize next-week PPR and next-four-game PPG using
       expanding season folds. Never use future utilization as the fit target.
    3. For each position, map the composite to expected PPG with isotonic
       regression, then scale to 0–100. Fit tiers and PPG ranges on training
       data. Pass the same fitted bundle to scoring and tier lookups.
    4. Require explicit fitted bounds or the bundle. Fail on missing bounds.
       Never rank within a scoring batch or load an unrelated bounds file.
    5. Join same-week SQL totals across the full player_weekly_stats roster
       before calculating shares. Keep each share in [0, 100] and check team
       targets sum to about 100% on full rosters with targets. Shift one game
       before rolling. Check filtered and full-roster features agree.

Primary test with real game data
    python scripts/eval_utilization.py --nflverse-dir PATH

    Supply the eight official stats_player_week_{year}.parquet files for
    2018–25 from https://github.com/nflverse/nflverse-data/releases/tag/stats_player
    and install a pandas Parquet reader such as pyarrow. The reconstruction
    scores the player-weeks in data/cached_features.parquet using their raw
    stats and PPR labels, including the repo's snap-verified zero games.
    An nflverse player-week absent from the cache contributes to team totals
    only. The cache covers fewer players in earlier seasons, which can bias
    the comparison. Label results "reconstructed holdout" and record the
    cache revision and nflverse download date. Verify input provenance before
    reporting. Source tags and schedule coverage cannot prove authenticity.

Evaluation with the original SQLite database
    python scripts/eval_utilization.py --db data/nfl_data.db

    Both modes accept --save-model PATH for a new evaluation artifact.
    Keep holdout artifacts separate from production models.

Integration checklist
    Results on util/fitting cover the component definitions on this branch.
    Read docs/utilization_components.md on util/components before combining
    the work. Use its UTILIZATION_COMPONENTS mapping, preserve the weighted
    mean over available components, and skip QB when scoring is disabled.
    Extend the SQL and reconstruction inputs for the new red-zone, goal-line,
    inside-10 and deep-target counts. Refit bounds and calibration, then
    rerun the holdout. Keep weekly summaries lagged for model features.

    In src/models/feature_preparation.py the legacy training path scores
    before fitting bounds. Use fit_utilization_model on train only and
    score_utilization with that bundle for each split before retraining.
    Update legacy tests that assume dummy bounds or fixed tier cutoffs.

Reporting rules
    Record the source, revision, seasons and pair counts with any results.
    Synthetic fixtures test code behavior only. Never publish performance
    metrics from fixtures, guessed outcomes or missing/unverified inputs.
    If the real inputs are unavailable, report "not evaluated" and name the
    missing input. Never substitute benchmark values for observed results.

    Use squared Pearson correlation for week-to-week stability, score vs
    next calendar week's PPR, and the last four games' mean score vs PPG in
    the following four games. Keep all windows within a player-season. The
    extra forecast columns use R² on frozen PPG predictions directly.

Offline regression checks
    python -m pytest scripts/eval_utilization.py

    Add a regression test for each change and confirm it fails on the old
    code. Report any skipped checks separately from model performance.
"""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory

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


PLAYER_WEEK = ["player_id", "season", "week"]
TEAM_STATS = ["team", "season", "week", "targets", "receptions", "air_yards",
              "rushing_attempts", "passing_attempts"]


def _check_sources(rows):
    # The repo adds zero lines for players whose participation is confirmed
    # by offensive snaps (scripts/build_complete_player_game_panel.py).
    allowed = {"nflverse_stats", "inferred_snap_verified_zero"}
    if "data_source" not in rows or not rows.data_source.isin(allowed).all():
        raise ValueError("Missing or unrecognized player-week data source")
    if rows.duplicated(PLAYER_WEEK).any():
        raise ValueError("Duplicate player-weeks")
    if rows[["player_id", *TEAM_STATS, "fantasy_points"]].isna().any().any():
        raise ValueError("Missing player, team statistics or PPR outcome")
    zero = rows.data_source.eq("inferred_snap_verified_zero")
    if rows.loc[zero, "fantasy_points"].ne(0).any():
        raise ValueError("Inconsistent snap-verified zero game")


def _check_team_coverage(rows):
    """Check that every regular-season team-game is represented."""
    games = rows[["season", "week", "team"]].drop_duplicates()
    for year in range(TRAIN.start, TEST.stop):
        season = games[games.season == year]
        weeks = settings.regular_season_max_week(year)
        # The 2022 BUF–CIN cancellation removed two team-weeks.
        expected = 32 * (weeks - 1) - (2 if year == 2022 else 0)
        if (season.team.nunique() != 32 or len(season) != expected
                or set(season.week) != set(range(1, weeks + 1))):
            raise ValueError(f"Incomplete regular-season team coverage for {year}")


def _join_totals(data, path):
    totals = features.sameweek_team_totals(data, path).filter(regex="^sameweek_team_")
    if totals.isna().any().any():
        raise ValueError("Missing full-roster team totals")
    return data.join(totals)


def load_weekly(path):
    """Check the source of every denominator row before selecting positions."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing SQLite database {path}")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        data = pd.read_sql_query(f"""
            SELECT w.*, p.position
            FROM player_weekly_stats w LEFT JOIN players p ON p.player_id = w.player_id
            WHERE w.season BETWEEN 2018 AND 2025 AND w.week >= 1
              AND {settings.regular_season_week_sql("w.week", "w.season")}
        """, db)
    _check_sources(data)
    _check_team_coverage(data)
    return _join_totals(data[data.position.isin(settings.POSITIONS)], path)


def load_reconstructed(directory):
    """Use the cache for scoring and complete the roster for SQL aggregation."""
    files = [directory / f"stats_player_week_{year}.parquet"
             for year in range(TRAIN.start, TEST.stop)]
    cache = settings.DATA_DIR / "cached_features.parquet"
    for path in [cache, *files]:
        if not path.is_file():
            raise FileNotFoundError(f"Missing evaluation input {path}")

    # Never import previously computed shares, scores or model features.
    columns = TEAM_STATS + ["player_id", "position", "data_source", "fantasy_points",
                            "snap_count", "team_snaps", "rushing_tds", "receiving_tds",
                            "passing_tds", "redzone_targets", "targets_15_plus", "rush_inside_10"]
    data = pd.read_parquet(cache, columns=columns)
    data = data[data.season.between(TRAIN.start, TEST.stop - 1)]
    data = data[data.week.between(1, data.season.map(settings.regular_season_max_week))]
    _check_sources(data)

    aliases = {"carries": "rushing_attempts", "attempts": "passing_attempts",
               "receiving_air_yards": "air_yards"}
    fields = ["player_id", "team", "season", "week", "season_type",
              "targets", "receptions", *aliases]
    roster = pd.concat([pd.read_parquet(path, columns=fields) for path in files])
    roster = roster[roster.season_type == "REG"].rename(columns=aliases)
    _check_team_coverage(roster)
    if roster.isna().any().any():
        raise ValueError("Missing nflverse player-week statistics")
    return _complete_roster(data, roster)


def _complete_roster(data, roster):
    """Count each player-week once and keep the original scoring cohort."""
    extra = roster.merge(data[PLAYER_WEEK], on=PLAYER_WEEK, how="left",
                         validate="one_to_one", indicator=True)
    extra = extra[extra._merge == "left_only"]
    totals_input = pd.concat([data[TEAM_STATS], extra[TEAM_STATS]], ignore_index=True)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "roster.db"
        with closing(sqlite3.connect(path)) as db:
            totals_input.to_sql("player_weekly_stats", db, index=False)
        return _join_totals(data, path)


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


def _fit_holdout(data):
    train = data[data.season.isin(TRAIN)]
    test = data[data.season.isin(TEST)]
    model = fitting.fit_utilization_model(train)
    scored = fitting.score_utilization(test, model)
    return model, scored


def evaluate(data, source):
    """Only report complete results, with their source attached."""
    _check_sources(data)
    for pos in BENCHMARKS:
        weeks = data.loc[data.position == pos].groupby("season").week.nunique()
        for year in range(TRAIN.start, TEST.stop):
            if weeks.get(year, 0) != settings.regular_season_max_week(year):
                raise ValueError(f"Incomplete weekly coverage for {pos} in {year}")
    model, scored = _fit_holdout(data)
    lines = [
        f"Source | {source}",
        "Fit 2018-21 | regular season | R² shown as observed/Fantasy Life",
        "Test       Pos   WoW stability   Next-week PPR   Four-game PPG   PPG forecast R²    Pairs",
        "                                                                  week    four    week / four",
    ]
    for period, subset in (("2022-25", scored), ("2024", scored[scored.season == 2024])):
        for pos, bench in BENCHMARKS.items():
            m = metrics(subset[subset.position == pos], model["__calibration__"][pos]["ceiling"])
            if not np.isfinite(list(m.values())).all():
                raise ValueError(f"Undefined metrics for {pos} in {period}")
            values = "     ".join(f"{m[k]:.3f}/{b:.2f}" for k, b in zip(("stability", "week", "four"), bench))
            lines.append(f"{period:<10} {pos:<5} {values}       {m['pred_week']:6.3f}  {m['pred_four']:6.3f}"
                         f"    {m['n_week']:4d} / {m['n_four']:4d}")
    print("\n".join(lines))
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--db", type=Path, default=settings.DB_PATH, help="Full SQLite database")
    inputs.add_argument("--nflverse-dir", type=Path, help="Directory of official weekly Parquet files")
    parser.add_argument("--save-model", type=Path, help="New JSON file for this split only")
    args = parser.parse_args()
    try:
        if args.nflverse_dir:
            data = load_reconstructed(args.nflverse_dir)
            source = "Reconstructed holdout | cached player-weeks, nflverse additions for team totals only"
        else:
            data = load_weekly(args.db)
            source = f"SQLite | {args.db}"
        model = evaluate(data, source)
    except (OSError, ImportError, ValueError, KeyError, sqlite3.Error, pd.errors.DatabaseError) as exc:
        parser.error(f"Not evaluated. {exc}")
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


def test_ppr_both_horizons_config_and_normalized_alias(monkeypatch):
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
    # A synthetic fixture can test the pipeline but cannot generate a report.
    with pytest.raises(ValueError, match="data source"):
        load_weekly(path)
    weekly = _join_totals(pd.DataFrame(records), path)
    weekly["position"] = weekly.player_id.map(dict(players))
    with pytest.raises(ValueError, match="data source"):
        evaluate(weekly.assign(data_source="synthetic"), "fixture")
    with pytest.raises(ValueError, match="coverage"):
        _check_team_coverage(weekly)
    original, _ = _fit_holdout(weekly)
    assert original["__train_seasons__"] == list(TRAIN)
    weekly.loc[weekly.season.isin(TEST), "fantasy_points"] *= 100
    assert _fit_holdout(weekly)[0] == original
    assert not capsys.readouterr().out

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


def test_reconstruction_only_adds_missing_teammates_to_totals():
    import pytest
    roster = pd.DataFrame({
        "team": "A", "season": 2024, "week": 1, "player_id": ["a", "b"],
        "targets": [2, 6], "rushing_attempts": [4, 1], "receptions": [2, 5],
        "air_yards": [10, 70], "passing_attempts": [0, 0],
    })
    cache = roster.iloc[:1].assign(fantasy_points=7.)
    result = _complete_roster(cache, roster)
    pd.testing.assert_frame_equal(result[cache.columns], cache)
    assert result.sameweek_team_targets.tolist() == [8]
    assert result.sameweek_team_rush_attempts.tolist() == [5]
    assert result.sameweek_team_air_yards.tolist() == [80]
    with pytest.raises(pd.errors.MergeError):
        _complete_roster(cache, pd.concat([roster, roster]))


def test_reporting_policy_and_missing_sources(tmp_path, capsys, monkeypatch):
    import pytest
    monkeypatch.setattr(sys, "argv", ["eval_utilization.py", "--help"])
    with pytest.raises(SystemExit) as status:
        main()
    assert status.value.code == 0
    guide = capsys.readouterr().out
    assert "Primary test with real game data" in guide
    assert "Synthetic fixtures test code behavior only" in guide
    for flag in ("--db", "--nflverse-dir"):
        model = tmp_path / "model.json"
        monkeypatch.setattr(sys, "argv", ["eval_utilization.py", flag, str(tmp_path / "missing"),
                                         "--save-model", str(model)])
        with pytest.raises(SystemExit) as status:
            main()
        result = capsys.readouterr()
        assert status.value.code != 0 and "Not evaluated" in result.err
        assert not result.out and not model.exists()


if __name__ == "__main__":
    main()
