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
    Run the tests, launch the evaluation and read the new report. Replace
    PATH with the directory containing the official nflverse files.

    python -m pytest -q scripts/eval_utilization.py
    python scripts/eval_utilization.py --nflverse-dir PATH --audit-report reconstructed.json
    python -m json.tool reconstructed.json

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

    With the util/components registry, also supply play_by_play_{year}.parquet
    from https://github.com/nflverse/nflverse-data/releases/tag/pbp in PATH
    for each year. The harness derives both player and team red-zone, goal-line,
    inside-10 and deep-target counts from these plays. It uses the repo's
    data/raw/pbp_participation_{year}.parquet for pass-play participation.
    Participation data can be incomplete (especially 2021 week 15) and can
    include blocking. Disclose this limitation when interpreting route weights.

Evaluation with the original SQLite database
    Run these commands from the repo root. Use a fresh report path for
    every run. Tests alone never count as a completed evaluation.

    python -m pytest -q scripts/eval_utilization.py
    python scripts/eval_utilization.py --db data/nfl_data.db --audit-report utilization-db.json
    python -m json.tool utilization-db.json

    Check the evaluation exit code before reading the new file. Require
    database_checks.status to be "passed" for a full-database result.
    The audit reads SQLite in read-only mode and reloads evaluation weights
    in a temporary directory. It checks full-roster target sums, share bounds,
    filtered views, both rolling paths, training seasons and scoring parity.
    A reconstructed run skips the full-database checks. Always identify which
    command ran. Both modes accept --save-model PATH for a new artifact.
    Keep holdout artifacts separate from production models.

Reading the first table
    Lead with utilization_score_roll4. Average the last four calibrated game
    scores through t and convert to PPG using the fitted position ceiling.
    Compare with that player's season-to-date PPG through t. Require four
    observed games even for next week here. Report paired MAE differences
    and predictive R² for the same rows. Resample players with replacement
    10,000 times (seed 42), keeping all their games across seasons together.
    Report 95% percentile intervals for the differences. A negative MAE delta
    favors the score, a positive R² delta favors it. The separate decision
    below keeps its original comparison cohort, baselines and thresholds.

Definition of improvement
    Evaluate RB, WR and TE on identical observed player-weeks. Keep zeros and
    negative PPR. A missing next calendar week (including a bye) excludes the
    weekly pair. Four-game pairs require four past games through t and four
    future appearances within the season. Results are conditional on playing.
    No dropping a forecast to improve the comparison.

    Compare fitted weights to config.settings.UTILIZATION_WEIGHTS plus any
    registry defaults, with the same train-only bounds. Calibrate each to future four-game
    PPG on 2018–21. Use that PPG forecast for next week and its last-four
    mean for the next four games. The reference is the configured score,
    distinct from the legacy optimizer and the production projection model.

    BOTH horizons must pass separately on pooled player-week MAE. For each,
    require a reduction of at least 0.10 PPR points per game vs config and a
    paired 95% interval entirely below zero for fitted MAE minus config MAE.
    Require lower MAE than recent PPR as well (last three games or fewer if
    needed for weekly, last four for four-game, both through t). A position
    whose MAE delta interval lies entirely above zero blocks a win.
    An inconclusive result on either horizon means improvement is unproven.

    We borrow the minimum effect and two-way player × season-week bootstrap
    from src/evaluation/selection_gates.py (10,000 draws, seed 42). Intervals
    are conditional on fitted models. Overlapping windows can still share
    shocks across weeks. Position intervals are exploratory. Inspect signed
    bias (forecast minus actual), RMSE, stability, tier calibration and season
    splits for tradeoffs. Fantasy Life comparisons are descriptive.

    These seasons have already been inspected. This retrospective rule
    cannot authorize deployment. Freeze changes and confirm them on unseen
    games before claiming forward improvement. The production selection
    procedure in docs/PRODUCTION_SELECTION_RULE.md remains separate.

Integration checklist
    Results on util/fitting cover the component definitions on this branch.
    Read docs/utilization_components.md on util/components. After integration,
    rerun the commands above and verify component_schema in the new JSON
    matches component_schema_hash(). A "legacy" report covers the denominator
    branch alone. Check the full database includes pbp_pass_participation.
    The fitter uses UTILIZATION_COMPONENTS, excludes seasons before 2016,
    renormalizes over measured components and skips disabled QB scoring.
    Always shift same-week outputs before using them as model features.

    In src/models/feature_preparation.py the legacy training path scores
    before fitting bounds. Use fit_utilization_model on train only and
    score_utilization with that bundle for each split before retraining.
    For a production refit, stage_utilization_model(model, fresh_directory)
    writes matching utilization_weights.json and utilization_percentile_bounds.json.
    Replace both old files together only after review. Never deploy an evaluation
    bundle. Update legacy test fixtures that supply dummy bounds, empty bounds
    before a fit or fixed tier cutoffs. Leave strict serving checks enabled.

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
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import settings
from src.features import utilization_score as score_api
from src.features import feature_engineering as features
from src.features.utilization_score import UtilizationScoreCalculator
from src.features import utilization_weight_optimizer as fitting
from src.evaluation.selection_gates import MIN_EFFECT, _weight_batches
from src.utils.models_dir import redirect_models_dir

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
        participation = ""
        extra = ""
        if hasattr(score_api, "UTILIZATION_COMPONENTS"):
            extra = ", ppp.sameweek_player_pass_plays, ppp.sameweek_team_pass_plays"
            participation = """
                LEFT JOIN (
                    SELECT player_id, season, week,
                           SUM(player_pass_plays) AS sameweek_player_pass_plays,
                           MAX(team_pass_plays) AS sameweek_team_pass_plays
                    FROM pbp_pass_participation GROUP BY player_id, season, week
                ) ppp ON ppp.player_id=w.player_id AND ppp.season=w.season AND ppp.week=w.week
            """
        data = pd.read_sql_query(f"""
            SELECT w.*, p.position {extra}
            FROM player_weekly_stats w LEFT JOIN players p ON p.player_id = w.player_id
            {participation}
            WHERE w.season BETWEEN 2018 AND 2025 AND w.week >= 1
              AND {settings.regular_season_week_sql("w.week", "w.season")}
        """, db)
    _check_sources(data)
    _check_team_coverage(data)
    if hasattr(score_api, "UTILIZATION_COMPONENTS") and not set(fitting.OPPORTUNITIES) <= set(data):
        raise ValueError("Missing play-by-play opportunity counts in player_weekly_stats")
    return _join_totals(data, path)  # Include all positions in the roster audit.


def _play_opportunities(plays):
    """Replicate pbp_stats_aggregator's situational counts, including all positions."""
    plays = plays[plays.season_type.eq("REG") & plays.two_point_attempt.fillna(0).ne(1)]
    passes = plays.play_type.eq("pass") & plays.receiver_player_id.notna()
    runs = plays.play_type.eq("run") & plays.rusher_player_id.notna()
    plays = plays.loc[passes | runs].copy()
    passes = passes.loc[plays.index]
    plays["team"] = plays.posteam
    plays["player_id"] = plays.receiver_player_id.where(passes, plays.rusher_player_id)
    plays["redzone_targets"] = passes & plays.yardline_100.le(settings.RED_ZONE_YARDLINE)
    plays["rush_inside_10"] = ~passes & plays.yardline_100.le(10)
    plays["goal_line_touches"] = plays.yardline_100.le(settings.GOAL_LINE_YARDLINE)
    plays["targets_15_plus"] = passes & plays.air_yards.ge(15)
    return plays.groupby([*PLAYER_WEEK, "team"], as_index=False)[list(fitting.OPPORTUNITIES)].sum()


def _reconstruct_components(data, directory):
    """Obtain both sides of every new share from the same real play source."""
    columns = ["season", "week", "season_type", "posteam", "play_type", "two_point_attempt",
               "yardline_100", "receiver_player_id", "rusher_player_id", "air_yards"]
    counts, participation = [], []
    for year in range(TRAIN.start, TEST.stop):
        path = directory / f"play_by_play_{year}.parquet"
        plays = pd.read_parquet(path, columns=columns)
        counts.append(_play_opportunities(plays))
        part = pd.read_parquet(settings.RAW_DATA_DIR / f"pbp_participation_{year}.parquet",
                               columns=[*PLAYER_WEEK, "player_pass_plays", "team_pass_plays"])
        participation.append(part)
    counts = pd.concat(counts, ignore_index=True)
    _check_team_coverage(counts)
    # Match the training query, including duplicate player-week handling.
    rates = pd.concat(participation).groupby(PLAYER_WEEK).agg(
        sameweek_player_pass_plays=("player_pass_plays", "sum"),
        sameweek_team_pass_plays=("team_pass_plays", "max"))
    data = data.drop(columns=list(fitting.OPPORTUNITIES), errors="ignore")
    data = data.join(rates, on=PLAYER_WEEK, validate="many_to_one")
    keys = [*PLAYER_WEEK, "team"]
    data = data.join(counts.set_index(keys), on=keys, validate="one_to_one")
    # A player without any run or target has zero such events.
    data[list(fitting.OPPORTUNITIES)] = data[list(fitting.OPPORTUNITIES)].fillna(0)
    return data, counts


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
    counts = None
    if hasattr(score_api, "UTILIZATION_COMPONENTS"):
        data, counts = _reconstruct_components(data, directory)
    return _complete_roster(data, roster, counts)


def _complete_roster(data, roster, counts=None):
    """Count each player-week once and keep the original scoring cohort."""
    extra = roster.merge(data[PLAYER_WEEK], on=PLAYER_WEEK, how="left",
                         validate="one_to_one", indicator=True)
    extra = extra[extra._merge == "left_only"]
    columns = [*TEAM_STATS, "player_id"]
    totals_input = pd.concat([data[columns], extra[columns]], ignore_index=True)
    if counts is not None:
        # Keep opportunities attributed to players absent even from weekly stats.
        totals_input = totals_input.merge(counts, on=[*PLAYER_WEEK, "team"], how="outer",
                                          validate="one_to_one").fillna(0)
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
                  four=trailing.corr(future) ** 2, n_week=int(weekly.sum()), n_four=int(four.sum()))
    if ceiling is not None:
        result["pred_week"] = r2_score(df.target_1w[weekly], score[weekly] * ceiling / 100)
        result["pred_four"] = r2_score(future[four], trailing[four] * ceiling / 100)
    return result


def _fit_holdout(data):
    data = data[data.position.isin(settings.POSITIONS)]
    train = data[data.season.isin(TRAIN)]
    test = data[data.season.isin(TEST)]
    model = fitting.fit_utilization_model(train)
    scored = fitting.score_utilization(test, model)
    if "utilization_score_roll4" not in scored:
        scored = fitting.with_rolling_score(scored)
    return model, scored


SHARES = ["target_share_pct", "rush_share_pct", "air_yards_share_pct"]


def _check_lags(engineer, full):
    """Use the preceding three observations as an independent rolling oracle."""
    frame = full[PLAYER_WEEK + SHARES].sort_values(PLAYER_WEEK)
    grouped = frame.groupby("player_id")
    expected = pd.DataFrame({
        col: pd.concat([grouped[col].shift(n) for n in (1, 2, 3)], axis=1).mean(axis=1)
        for col in SHARES
    })
    for roll in (engineer._create_causal_rolling_features, engineer._create_rolling_features):
        result = roll(frame.copy())
        for col in SHARES:
            if not np.allclose(result[f"{col}_roll3_mean"], expected[col], equal_nan=True):
                raise ValueError(f"{roll.__name__} lag mismatch for {col}")


def _audit_database(path, data, model, scored):
    """Replay production feature code against only the supplied DB and a throwaway bundle."""
    if model["__train_seasons__"] != list(TRAIN):
        raise ValueError("Unexpected training seasons")
    engineer = features.FeatureEngineer()
    with TemporaryDirectory() as tmp, redirect_models_dir(tmp), patch.object(settings, "DB_PATH", path):
        full = engineer._create_base_features(data)
        if not (full[SHARES].ge(0) & full[SHARES].le(100)).all().all():
            raise ValueError("Share outside [0, 100] or missing")
        teams = full.groupby(["season", "week", "team"])[["targets", "target_share_pct"]].sum()
        if not np.allclose(teams.target_share_pct, np.where(teams.targets > 0, 100., 0.)):
            raise ValueError("Full-roster target shares do not sum to 100% on team-weeks with targets")
        _check_lags(engineer, full)

        artifact = fitting.stage_utilization_model(model, Path(tmp))
        calc = UtilizationScoreCalculator(weights=json.loads(artifact.read_text()))
        holdout = data[data.season.isin(TEST) & data.position.isin(BENCHMARKS)]
        reference = full.set_index(PLAYER_WEEK)[SHARES]
        expected = scored[scored.position.isin(BENCHMARKS)].set_index(PLAYER_WEEK)
        if not expected.utilization_score.between(0, 100).all():
            raise ValueError("Invalid utilization score")
        # Simulate position-filtered serving with frozen weights and bounds.
        for pos, rows in holdout.groupby("position"):
            normalized = calc.calculate_all_scores(rows, pd.DataFrame())
            live = engineer._create_base_features(normalized).set_index(PLAYER_WEEK).sort_index()
            target = expected[expected.position == pos].sort_index()
            if not live.index.equals(target.index):
                raise ValueError(f"{pos} player-weeks differ in serving")
            if not np.allclose(live[SHARES], reference.loc[live.index]):
                raise ValueError(f"{pos} filtered shares differ from full roster")
            if not np.allclose(live.utilization_score, target.utilization_score):
                raise ValueError(f"{pos} score differs after serving reload")
            if "utilization_score_roll4" in live:
                for col in ("utilization_score_roll4", "redzone_target_share_pct"):
                    if not np.allclose(live[col], target[col], equal_nan=True):
                        raise ValueError(f"{pos} {col} differs after serving reload")
    return {"status": "passed", "team_weeks": len(teams), "scored_player_weeks": len(holdout),
            "checks": ["share_bounds", "target_sums", "filtered_shares", "both_roll3_lags",
                       "fit_seasons", "reloaded_score_parity"]}


def _tier_comparison(rows, calc):
    """One score at t vs realized PPG over the next four appearances."""
    valid = fitting.with_ppr_targets(rows).dropna(subset=["target_4w"])
    pos = rows.position.iloc[0]
    tiers = valid.utilization_score.map(lambda score: calc.get_utilization_tier(score, pos))
    return {
        tier: {"pairs": len(group),
               "expected_ppg": calc.get_expected_ppg_range(group.utilization_score.iloc[0], pos)["avg"],
               "observed_ppg": float(group.target_4w.mean() / 4)}
        for tier, group in valid.groupby(tiers)
    }


def _config_forecasts(data, model):
    """Hold the components and train-only bounds fixed, calibrate config weights separately."""
    calc = UtilizationScoreCalculator(weights={**model, **fitting._get_default_weights()})
    train = calc.calculate_all_scores(data[data.season.isin(TRAIN)], pd.DataFrame())
    test = calc.calculate_all_scores(data[data.season.isin(TEST)], pd.DataFrame())
    forecasts = []
    for pos, rows in fitting.with_ppr_targets(train).groupby("position"):
        table = fitting._calibrate(rows.utilization_score, rows.target_4w / 4)
        group = test[test.position == pos].set_index(PLAYER_WEEK)
        ppg = np.interp(group.utilization_score, table["composite"], table["ppg"])
        forecasts.append(pd.Series(ppg.clip(0), index=group.index))
    return pd.concat(forecasts)


def _roll4_pairs(test, scored, model):
    """Use complete four-game histories for both sides of the headline comparison."""
    rows = fitting.with_ppr_targets(test).set_index(PLAYER_WEEK)
    predictions = scored.set_index(PLAYER_WEEK)
    if not predictions.index.is_unique or not predictions.index.sort_values().equals(rows.index):
        raise ValueError("Rolling forecast keys do not match the holdout")
    ceiling = {pos: table["ceiling"] for pos, table in model["__calibration__"].items()}
    rows["candidate"] = predictions.utilization_score_roll4 * predictions.position.map(ceiling) / 100
    rows["games"] = predictions.utilization_score_roll4_games
    rows = rows.reset_index()
    player = rows.groupby(["player_id", "season"], sort=False)
    n = player.cumcount() + 1
    rows["season_ppg"] = player.fantasy_points.cumsum() / n
    eligible = n.ge(4)
    if not (rows.games[eligible].eq(4) & np.isfinite(rows.candidate[eligible])).all():
        raise ValueError("Missing four-game utilization forecasts")
    return {"week": rows.assign(actual=rows.target_1w)[eligible & rows.target_1w.notna()],
            "four": rows.assign(actual=rows.target_4w / 4)[eligible & rows.target_4w.notna()]}


def _player_intervals(rows, draws=10_000):
    """Paired percentile CIs. A player's seasons and overlapping windows stay together."""
    forecasts = rows[["candidate", "season_ppg"]]
    errors = forecasts.sub(rows.actual, axis=0)
    if rows.empty or not np.isfinite(errors).all().all() or rows.actual.nunique() < 2:
        raise ValueError("Incomplete or constant rolling comparison")
    delta = errors.candidate.abs() - errors.season_ppg.abs()
    # Draw players with replacement and weight by the number of observed
    # pairs, exactly as if we'd concatenated each sampled player's rows.
    contributions = pd.DataFrame({
        "n": 1, "mae_delta": delta, "y": rows.actual, "y2": rows.actual ** 2,
        "sse_gain": errors.season_ppg ** 2 - errors.candidate ** 2,
    })
    totals = contributions.groupby(rows.player_id).sum().to_numpy()
    if len(totals) < 2:
        raise ValueError("Need at least two players for clustered intervals")
    rng = np.random.default_rng(42)
    samples = []
    for start in range(0, draws, 100):
        idx = rng.integers(len(totals), size=(min(draws - start, 100), len(totals)))
        n, loss, y, y2, gain = totals[idx].sum(axis=1).T
        # Both R² values use the same resampled outcomes and denominator.
        sst = y2 - y ** 2 / n
        if (sst <= 0).any():
            raise ValueError("Undefined R² in a player bootstrap sample")
        samples.append(np.column_stack([loss / n, gain / sst]))
    mae_ci, r2_ci = np.quantile(np.vstack(samples), [.025, .975], axis=0).T
    r2 = {name: float(r2_score(rows.actual, forecasts[name])) for name in forecasts}
    return {"pairs": len(rows), "players": len(totals),
            "mae": errors.abs().mean().to_dict(), "r2": r2,
            "mae_delta": float(delta.mean()), "mae_delta_ci95": mae_ci.tolist(),
            "r2_delta": r2["candidate"] - r2["season_ppg"], "r2_delta_ci95": r2_ci.tolist()}


def _rolling_comparison(data, scored, model):
    cohort = data[data.position.isin(BENCHMARKS) & data.season.isin(TEST)]
    pairs = _roll4_pairs(cohort, scored[scored.position.isin(BENCHMARKS)], model)
    return {key: {"pooled": _player_intervals(rows),
                  "by_position": {pos: _player_intervals(rows[rows.position == pos])
                                  for pos in BENCHMARKS}}
            for key, rows in pairs.items()}


def _pair_forecasts(test, scored, model, config):
    """Define eligibility from observed outcomes alone. Reject incomplete predictions."""
    ceilings = {pos: t["ceiling"] for pos, t in model["__calibration__"].items()}
    candidate = scored.set_index(PLAYER_WEEK)
    pp = candidate.utilization_score * candidate.position.map(ceilings) / 100
    rows = fitting.with_ppr_targets(test).set_index(PLAYER_WEEK)
    for name, forecast in (("candidate", pp), ("config", config)):
        if not forecast.index.is_unique or not rows.index.equals(forecast.sort_index().index):
            raise ValueError(f"{name} forecast keys do not match the holdout")
        if not np.isfinite(forecast).all():
            raise ValueError(f"Nonfinite {name} forecast")
        rows[name] = forecast
    rows = rows.reset_index()
    player = rows.groupby(["player_id", "season"], sort=False)
    weekly = rows.assign(actual=rows.target_1w, recent=player.fantasy_points.transform(
        lambda x: x.rolling(3, min_periods=1).mean()))
    four = rows.assign(actual=rows.target_4w / 4)
    for dest, src in (("recent", "fantasy_points"), ("candidate", "candidate"), ("config", "config")):
        four[dest] = player[src].transform(lambda x: x.rolling(4).mean())
    return {"week": weekly[weekly.actual.notna()],
            "four": four[four.actual.notna() & four.recent.notna()]}


def _compare_errors(rows, draws=10_000):
    """Resample players and season-weeks jointly using the repo's selection machinery."""
    def summarize(group, interval=True):
        errors = group[["candidate", "config", "recent"]].sub(group.actual, axis=0)
        if group.empty or not np.isfinite(errors.to_numpy()).all():
            raise ValueError("Missing paired PPR outcomes or predictions")
        delta = (errors.candidate.abs() - errors.config.abs()).to_numpy()
        result = {"pairs": len(group), "mae": errors.abs().mean().to_dict(),
                  "rmse": np.sqrt((errors ** 2).mean()).to_dict(), "bias": errors.mean().to_dict(),
                  "mae_delta": float(delta.mean())}
        if interval:
            batches = _weight_batches((100 * group.season + group.week).to_numpy(),
                                      group.player_id.to_numpy(), draws, seed=42, batch=100)
            samples = np.concatenate([np.einsum("ij,j->i", w, delta) / w.sum(axis=1) for w in batches])
            if not np.isfinite(samples).all():
                raise ValueError("Insufficient player-week coverage for uncertainty estimates")
            result["mae_delta_ci95"] = np.quantile(samples, [.025, .975]).tolist()
        return result

    return {"pooled": summarize(rows),
            "by_position": {pos: summarize(rows[rows.position == pos]) for pos in BENCHMARKS},
            "by_season": {str(year): summarize(group, False) for year, group in rows.groupby("season")}}


def _verdict(comparisons):
    """A win on one horizon cannot offset a loss or uncertainty on the other."""
    if len(comparisons) != 2:
        raise ValueError("Both horizons are required")
    failures = []
    for label, comparison in zip(("week", "four"), comparisons):
        pooled = comparison["pooled"]
        if pooled["mae_delta"] > -MIN_EFFECT:
            failures.append(f"{label}: gain below {MIN_EFFECT:.2f} points")
        if pooled["mae_delta_ci95"][1] >= 0:
            failures.append(f"{label}: paired interval does not establish a gain")
        if pooled["mae"]["candidate"] >= pooled["mae"]["recent"]:
            failures.append(f"{label}: did not beat recent PPR")
        for pos, stats in comparison["by_position"].items():
            if stats["mae_delta_ci95"][0] > 0:
                failures.append(f"{label}: {pos} MAE regression")
    return {"both_improved": not failures, "failures": failures}


def _audit(data, scored, model, db_path, source):
    checks = (_audit_database(db_path, data, model, scored) if db_path else
              {"status": "not evaluated", "reason": "reconstructed holdout lacks the full database"})
    cohort = data[data.position.isin(BENCHMARKS)]
    targets = cohort[cohort.season.isin(TEST)]
    predictions = scored[scored.position.isin(BENCHMARKS)]
    config = _config_forecasts(cohort, model)
    pairs = _pair_forecasts(targets, predictions, model, config)
    before = targets[targets.season.eq(2024)].set_index(PLAYER_WEEK).copy()
    before["utilization_score"] = config
    # Config forecasts are already expressed in PPG. A ceiling of 100
    # leaves them unchanged in metrics(), including for direct forecast R².
    config_2024 = {pos: metrics(group, ceiling=100.) for pos, group in
                   before.reset_index().groupby("position")}
    comparisons = {key: _compare_errors(rows) for key, rows in pairs.items()}
    calc = UtilizationScoreCalculator(weights=model)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=settings.PROJECT_ROOT,
                              text=True, capture_output=True).stdout.strip()
    changes = subprocess.run(["git", "status", "--porcelain", "--", "scripts/eval_utilization.py",
                              "config/settings.py", "src/features"], cwd=settings.PROJECT_ROOT,
                             text=True, capture_output=True).stdout.splitlines()
    return {
        "source": source, "git_head": revision or "unknown", "local_changes": changes,
        "scope": "Retrospective utilization comparison only. No production selection.",
        "train_seasons": model["__train_seasons__"], "test_seasons": list(TEST),
        "player_weeks": cohort.groupby(["season", "position"]).size().unstack().to_dict("index"),
        "database_checks": checks,
        "calibrated_config_2024": config_2024,
        "method": {"delta": "fitted minus separately calibrated config MAE, lower is better",
                   "rule": "Both horizons must clear the minimum gain and CI upper < 0, beat recent MAE, "
                           "and have no position with CI lower > 0.",
                   "bias": "forecast minus actual",
                   "scope": "Observed games only. Position intervals exploratory. Four-game windows overlap.",
                   "recent": "last 1-3 PPR for week, last 4 PPR for four, including current game",
                   "interval": "two-way player and season-week bootstrap, 10000 draws, seed 42",
                   "minimum_gain_each": MIN_EFFECT, "config_weights": {p: fitting._get_default_weights()[p] for p in BENCHMARKS},
                   "fitted_weights": {p: model[p] for p in BENCHMARKS}},
        "horizons": comparisons, "decision": _verdict([comparisons["week"], comparisons["four"]]),
        "holdout_tiers": {pos: _tier_comparison(rows, calc) for pos, rows in predictions.groupby("position")},
    }


def evaluate(data, source, *, audit_report=None, db_path=None):
    """Only report complete results, with their source attached."""
    _check_sources(data)
    for pos in BENCHMARKS:
        weeks = data.loc[data.position == pos].groupby("season").week.nunique()
        for year in range(TRAIN.start, TEST.stop):
            if weeks.get(year, 0) != settings.regular_season_max_week(year):
                raise ValueError(f"Incomplete weekly coverage for {pos} in {year}")
    model, scored = _fit_holdout(data)
    rolling = _rolling_comparison(data, scored, model)
    results = {}
    lines = [
        f"Source | {source}",
        "2022-25 | utilization_score_roll4 vs season-to-date PPG | four completed games required",
        "Horizon  Pos     MAE roll4 / season    R² roll4 / season    MAE delta [95% player bootstrap]    Pairs",
    ]
    for horizon, summary in rolling.items():
        for pos, stats in [("ALL", summary["pooled"]), *summary["by_position"].items()]:
            mae, r2 = stats["mae"], stats["r2"]
            lo, hi = stats["mae_delta_ci95"]
            lines.append(f"{horizon:<9}{pos:<8}{mae['candidate']:.3f} / {mae['season_ppg']:.3f}"
                         f"       {r2['candidate']:6.3f} / {r2['season_ppg']:6.3f}"
                         f"         {stats['mae_delta']:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                         f"              {stats['pairs']}")
    lines.extend([
        "Fit 2018-21 | regular season | R² shown as observed/Fantasy Life",
        "Test       Pos   WoW stability   Next-week PPR   Four-game PPG   PPG forecast R²    Pairs",
        "                                                                  week    four    week / four",
    ])
    for period, subset in (("2022-25", scored), ("2024", scored[scored.season == 2024])):
        for pos, bench in BENCHMARKS.items():
            m = metrics(subset[subset.position == pos], model["__calibration__"][pos]["ceiling"])
            if not np.isfinite(list(m.values())).all():
                raise ValueError(f"Undefined metrics for {pos} in {period}")
            results.setdefault(period, {})[pos] = m
            values = "     ".join(f"{m[k]:.3f}/{b:.2f}" for k, b in zip(("stability", "week", "four"), bench))
            lines.append(f"{period:<10} {pos:<5} {values}       {m['pred_week']:6.3f}  {m['pred_four']:6.3f}"
                         f"    {m['n_week']:4d} / {m['n_four']:4d}")
    if audit_report:
        report = _audit(data, scored, model, db_path, source)
        report["component_schema"] = model.get("__component_schema__", "legacy")
        report["utilization_score_roll4"] = rolling
        report["method"]["rolling_comparison"] = (
            "Four complete games through t vs season-to-date PPG through t. "
            "Forecast R² and MAE, delta = roll4 minus season. Paired player-clustered "
            "percentile intervals on MAE and R² deltas, 10000 draws, seed 42. Separate from decision."
        )
        report["score_metrics"] = results
        report["fantasy_life_reference"] = {
            pos: dict(zip(("stability", "week", "four"), values)) for pos, values in BENCHMARKS.items()
        }
        text = json.dumps(report, indent=2, allow_nan=False)
        with audit_report.open("x") as f:
            f.write(text + "\n")
        lines.append("2024 | calibrated config → fitted | stability, weekly and four-game squared correlations")
        for pos, before in report["calibrated_config_2024"].items():
            after = results["2024"][pos]
            lines.append(pos + "   " + "    ".join(
                f"{before[key]:.3f} → {after[key]:.3f}" for key in ("stability", "week", "four")))
        lines.append("Paired MAE | fitted minus calibrated config | negative favors fitted")
        for key, comparison in report["horizons"].items():
            stats = comparison["pooled"]
            lo, hi = stats["mae_delta_ci95"]
            lines.append(f"{key}  {stats['mae_delta']:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  n={stats['pairs']}")
        decision = report["decision"]
        lines.append("Retrospective improvement on both horizons " +
                     ("supported" if decision["both_improved"] else "not established"))
        lines.extend(decision["failures"])
        lines.append(f"Database checks {report['database_checks']['status']} | report {audit_report}")
    else:
        lines.append("Descriptive results only. Use --audit-report PATH for paired improvement checks.")
    print("\n".join(lines))
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--db", type=Path, default=settings.DB_PATH, help="Full SQLite database")
    inputs.add_argument("--nflverse-dir", type=Path, help="Directory of official weekly Parquet files")
    parser.add_argument("--audit-report", type=Path, help="Write a new JSON report with paired comparisons")
    parser.add_argument("--save-model", type=Path, help="New JSON file for this split only")
    args = parser.parse_args()
    try:
        if args.audit_report and args.audit_report.exists():
            raise ValueError(f"Choose a new report path. {args.audit_report} already exists")
        if args.nflverse_dir:
            data = load_reconstructed(args.nflverse_dir)
            source = "Reconstructed holdout | cached player-weeks, nflverse weekly additions for team totals only"
            if hasattr(score_api, "UTILIZATION_COMPONENTS"):
                source += " | nflverse play-by-play opportunities and repo pass participation"
        else:
            data = load_weekly(args.db)
            source = f"SQLite | {args.db}"
        model = evaluate(data, source, audit_report=args.audit_report,
                         db_path=None if args.nflverse_dir else args.db)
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
    if hasattr(score_api, "UTILIZATION_COMPONENTS"):
        monkeypatch.setitem(score_api.UTILIZATION_COMPONENTS, "WR",
                            (*score_api.UTILIZATION_COMPONENTS["WR"], ("added", "added_pct", "added_norm")))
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
    assert subset.loc[6:, "redzone_target_share_pct"].isna().all()
    assert full[names].stack().between(0, 100).all()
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
                        rush_inside_10=n % 3, goal_line_touches=n % 2, targets_15_plus=n % 4,
                        passing_attempts=0, snap_count=volume * 4, team_snaps=60, fantasy_points=volume * 1.5,
                    ))
    with closing(sqlite3.connect(path)) as conn:
        pd.DataFrame(players, columns=["player_id", "position"]).to_sql("players", conn, index=False)
        raw = pd.DataFrame(records)
        raw.to_sql("player_weekly_stats", conn, index=False)
        raw[PLAYER_WEEK].assign(player_pass_plays=raw.targets * 2, team_pass_plays=30).to_sql(
            "pbp_pass_participation", conn, index=False)
    # A synthetic fixture can test the pipeline but cannot generate a report.
    with pytest.raises(ValueError, match="data source"):
        load_weekly(path)
    # Exercise the exact training joins in isolation. Do not call the
    # reporting entrypoint with these input checks disabled.
    with patch(__name__ + "._check_sources"), patch(__name__ + "._check_team_coverage"):
        weekly = load_weekly(path)
    if hasattr(score_api, "UTILIZATION_COMPONENTS"):
        assert weekly.sameweek_team_pass_plays.eq(30).all()
        assert weekly.sameweek_player_pass_plays.eq(weekly.targets * 2).all()
        assert weekly.sameweek_team_rush_inside_10.eq(18).all()
        assert weekly.sameweek_team_goal_line_touches.eq(9).all()
    with pytest.raises(ValueError, match="data source"):
        evaluate(weekly.assign(data_source="synthetic"), "fixture")
    with pytest.raises(ValueError, match="coverage"):
        _check_team_coverage(weekly)
    original, scored = _fit_holdout(weekly)
    assert original["__train_seasons__"] == list(TRAIN)
    staged = tmp_path / "review"
    weights = fitting.stage_utilization_model(original, staged)
    assert json.loads(weights.read_text()) == original
    with pytest.raises(FileExistsError):
        fitting.stage_utilization_model(original, staged)
    if hasattr(score_api, "UTILIZATION_COMPONENTS"):
        assert original["__component_schema__"] == score_api.component_schema_hash()
        assert "inline_rate" not in original["TE"]
        assert "TE|route_participation_pct" in original["__bounds__"]
        assert "QB" not in original["__calibration__"]
        qb = weekly.iloc[:1].assign(position="QB")
        assert fitting.score_utilization(qb, original).utilization_score.isna().all()
    # Test the checks directly. The fixture cannot publish an audit report.
    monkeypatch.setattr(settings, "DB_PATH", tmp_path / "wrong.db")
    before = path.read_bytes()
    checks = _audit_database(path, weekly, original, scored)
    assert checks["scored_player_weeks"] == len(scored)
    assert path.read_bytes() == before and not settings.DB_PATH.exists()
    assert not (tmp_path / "utilization_weights.json").exists()
    with pytest.raises(ValueError, match="score"):
        _audit_database(path, weekly, original, scored.assign(utilization_score=-1))
    with pytest.raises(ValueError, match="target shares"):
        _audit_database(path, weekly.iloc[1:], original, scored)
    monkeypatch.setattr(settings, "DB_PATH", path)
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
    if "utilization_score_roll4" in live:
        np.testing.assert_allclose(live.utilization_score_roll4, expected.utilization_score_roll4)
        np.testing.assert_allclose(live.redzone_target_share_pct, expected.redzone_target_share_pct,
                                   equal_nan=True)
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
    assert "utilization_score_roll4" in guide and "season-to-date" in guide
    assert "play_by_play_{year}.parquet" in guide and "python -m json.tool" in guide
    assert "--audit-report" in guide
    for flag in ("--db", "--nflverse-dir"):
        model = tmp_path / "model.json"
        monkeypatch.setattr(sys, "argv", ["eval_utilization.py", flag, str(tmp_path / "missing"),
                                         "--save-model", str(model)])
        with pytest.raises(SystemExit) as status:
            main()
        result = capsys.readouterr()
        assert status.value.code != 0 and "Not evaluated" in result.err
        assert not result.out and not model.exists()


def test_database_audit_requires_full_input(tmp_path, monkeypatch, capsys):
    import pytest
    report = tmp_path / "audit.json"
    for flag in ("--db", "--nflverse-dir"):
        monkeypatch.setattr(sys, "argv", ["eval_utilization.py", flag, str(tmp_path / "absent"),
                                         "--audit-report", str(report)])
        with pytest.raises(SystemExit) as status:
            main()
        result = capsys.readouterr()
        assert status.value.code != 0 and not result.out and not report.exists()
        assert "Not evaluated" in result.err


def test_holdout_tier_comparison_uses_only_complete_future_games():
    calc = UtilizationScoreCalculator(weights={"__calibration__": {"WR": {
        "tiers": [{"lower": 0., "tier": "Low", "min": 1., "avg": 4., "max": 8.},
                  {"lower": 75., "tier": "Elite", "min": 10., "avg": 15., "max": 25.}]}}})
    rows = pd.DataFrame({"player_id": "a", "season": 2024, "position": "WR",
                         "week": range(1, 7), "utilization_score": [0, 75, 75, 75, 75, 75],
                         "fantasy_points": [99, 2, 4, 6, 8, 10]})
    tiers = _tier_comparison(rows, calc)
    assert tiers["Low"] == {"pairs": 1, "expected_ppg": 4., "observed_ppg": 5.}
    assert tiers["Elite"] == {"pairs": 1, "expected_ppg": 15., "observed_ppg": 7.}


def test_improvement_requires_both_horizons_and_checks_regressions():
    sample = pd.DataFrame({"season": 2024, "week": np.tile(range(1, 11), 30),
                           "player_id": np.repeat(range(30), 10),
                           "position": np.repeat(list(BENCHMARKS), 100),
                           "actual": 10., "candidate": 10., "config": 11., "recent": 12.})
    good = _compare_errors(sample, draws=200)
    assert good["pooled"]["mae_delta_ci95"] == [-1., -1.]
    assert _verdict([good, good])["both_improved"]
    uncertain = {**good, "pooled": {**good["pooled"], "mae_delta_ci95": [-2., .01]}}
    assert not _verdict([good, uncertain])["both_improved"]
    for changed in (sample.assign(config=10.05), sample.assign(recent=10.),
                    sample.assign(config=10.), sample.assign(candidate=12.),
                    sample.assign(candidate=np.where(sample.position == "TE", 11.5, 10.))):
        other = _compare_errors(changed, draws=200)
        assert not _verdict([good, other])["both_improved"]
        assert not _verdict([other, good])["both_improved"]


def test_pairing_rejects_missing_forecasts_and_matches_trailing_windows():
    import pytest
    inputs = pd.DataFrame({"season": 2024, "week": range(1, 10), "player_id": "x",
                           "position": "TE", "fantasy_points": np.arange(9.), "team": "A"})
    candidate = inputs.assign(utilization_score=np.arange(9.) * 10)
    model = {"__calibration__": {"TE": {"ceiling": 20.}}}
    config = inputs.set_index(PLAYER_WEEK).fantasy_points
    for missing in (config.drop(config.index[0]), config * np.nan):
        with pytest.raises(ValueError, match="forecast"):
            _pair_forecasts(inputs, candidate, model, missing)
    pairs = _pair_forecasts(inputs, candidate.iloc[::-1], model, config)
    assert len(pairs["week"]) == 8 and len(pairs["four"]) == 2
    np.testing.assert_allclose(pairs["four"].candidate, [3., 5.])
    np.testing.assert_allclose(pairs["four"].actual, [5.5, 6.5])
    np.testing.assert_allclose(pairs["week"].recent, [0, .5, 1, 2, 3, 4, 5, 6])



def test_disabled_qb_has_no_tier_or_range():
    calc = UtilizationScoreCalculator()
    assert calc.get_utilization_tier(np.nan, "QB") == "N/A"
    assert calc.get_expected_ppg_range(np.nan, "QB") is None


def test_component_registry_and_season_cutoff(monkeypatch):
    for pos, triples in getattr(score_api, "UTILIZATION_COMPONENTS", {}).items():
        assert fitting.UTIL_COMPONENTS[pos] == score_api.component_columns(pos)
        assert fitting.KEY_MAP[pos] == {raw: key for key, raw, _ in triples}
    registry = {"TE": (("role", "new_count", "role_normalized"),
                       ("route_participation", "route_participation_pct", "route_part_norm"))}
    monkeypatch.setattr(score_api, "UTILIZATION_COMPONENTS", registry, raising=False)
    monkeypatch.setattr(score_api, "COMPONENT_FIRST_SEASON", {"route_participation_pct": 2016}, raising=False)
    x = np.arange(400.) % 99
    rows = pd.DataFrame({"position": "TE", "season": np.repeat([2015, 2016], 200),
                         "role_normalized": x, "route_part_norm": 100 - x,
                         "target_1w": np.where(np.arange(400) < 200, -x * 10, x)})
    weights = fitting.fit_utilization_weights(rows)["TE"]
    assert weights == {"role": 1., "route_participation": 0.}
    assert fitting.fit_utilization_weights(rows.iloc[200:])["TE"] == weights
    frame = pd.DataFrame({"a": [80., 80., np.nan], "b": [np.nan, 0., np.nan]})
    np.testing.assert_allclose(fitting._composite(frame, {"a": "a", "b": "b"},
                                                  {"a": .75, "b": .25}), [80., 60., np.nan])


def test_schema_validation(tmp_path, monkeypatch):
    import pytest
    class Stale(ValueError):
        pass

    monkeypatch.setattr(score_api, "component_schema_hash", lambda: "version2", raising=False)
    monkeypatch.setattr(score_api, "StaleUtilizationBoundsError", Stale, raising=False)
    for schema in (None, "old"):
        model = {"__bounds__": {"WR|volume": [1, 4]}, "__component_schema__": schema}
        with pytest.raises(Stale):
            UtilizationScoreCalculator(weights=model)._ensure_bounds_loaded()
    model["__component_schema__"] = "version2"
    calc = UtilizationScoreCalculator(weights=model)
    calc._ensure_bounds_loaded()
    assert calc.position_percentiles[("WR", "volume")] == (1, 4)
    monkeypatch.setattr(settings, "MODELS_DIR", tmp_path)
    calc._bounds_path().write_text("{}")
    def refuse(path):
        raise Stale("test stale artifact")
    monkeypatch.setattr(score_api, "load_percentile_bounds", refuse)
    with pytest.raises(Stale, match="test stale artifact"):
        UtilizationScoreCalculator()._ensure_bounds_loaded()


def test_score_features_use_only_prior_games():
    engineer = features.FeatureEngineer()
    df = pd.DataFrame({"player_id": ["x", "y"] * 8, "season": 2024,
                       "week": np.repeat(range(1, 9), 2), "position": "TE",
                       "utilization_score": [10., 20.] * 8})
    changed = df.copy()
    changed.loc[14, "utilization_score"] = 100.
    for transform, columns in (
        (engineer._create_rolling_features, ["utilization_score_roll3_mean", "util_deviation_from_pos_mean"]),
        (engineer._flag_outliers, ["is_statistical_outlier"]),
    ):
        pd.testing.assert_frame_equal(transform(df.copy())[columns], transform(changed.copy())[columns])
    if hasattr(score_api, "score_output_cols"):
        from src.utils.leakage import is_leakage_feature
        assert all(is_leakage_feature(c) for c in score_api.score_output_cols())


def test_roll4_and_season_to_date_intervals():
    inputs = pd.DataFrame({"season": np.repeat([2023, 2024], 10), "week": list(range(1, 11)) * 2,
                           "player_id": "x", "position": "TE", "fantasy_points": np.arange(20.)})
    scored = fitting.with_rolling_score(inputs.assign(utilization_score=inputs.fantasy_points * 2))
    assert scored.loc[10, "utilization_score_roll4"] == 20.
    assert scored.loc[10, "utilization_score_roll4_games"] == 1
    pairs = _roll4_pairs(inputs, scored, {"__calibration__": {"TE": {"ceiling": 50.}}})
    assert len(pairs["week"]) == 12 and len(pairs["four"]) == 6
    np.testing.assert_allclose(pairs["four"].season_ppg, [1.5, 2., 2.5, 11.5, 12., 12.5])
    np.testing.assert_allclose(pairs["four"].candidate, [1.5, 2.5, 3.5, 11.5, 12.5, 13.5])
    # Each player's rows must travel together, including across seasons.
    group = pairs["four"]
    sample = pd.concat([group, group.assign(player_id="y")])
    stats = _player_intervals(sample, draws=100)
    assert stats["players"] == 2
    np.testing.assert_allclose(stats["mae_delta_ci95"], [-.5, -.5])
    assert stats["mae_delta"] == -.5
    assert stats["r2"]["candidate"] == r2_score(sample.actual, sample.candidate)
    np.testing.assert_allclose(stats["r2_delta_ci95"], [stats["r2_delta"]] * 2)


def test_opportunities_share_the_full_play_roster():
    plays = pd.DataFrame({
        "season": 2024, "week": 1, "season_type": "REG", "posteam": "A",
        "two_point_attempt": [0, 0, 0, 1], "play_type": ["pass", "pass", "run", "pass"],
        "receiver_player_id": ["a", "b", None, "a"], "rusher_player_id": [None, None, "c", None],
        "yardline_100": [15., 2., 8., 2.], "air_yards": [15., 2., np.nan, 2.],
    })
    counts = _play_opportunities(plays)
    assert counts.redzone_targets.sum() == 2 and counts.goal_line_touches.sum() == 1
    roster = pd.DataFrame({
        "team": "A", "season": 2024, "week": 1, "player_id": ["a", "b"],
        "targets": [1, 1], "rushing_attempts": [0, 0], "receptions": [1, 1],
        "air_yards": [15, 2], "passing_attempts": [0, 0]})
    result = _complete_roster(roster.iloc[:1], roster, counts)
    assert result.sameweek_team_redzone_targets.tolist() == [2]
    assert result.sameweek_team_targets_15_plus.tolist() == [1]
    assert result.sameweek_team_goal_line_touches.tolist() == [1]
    assert result.sameweek_team_rush_inside_10.tolist() == [1]


if __name__ == "__main__":
    main()
