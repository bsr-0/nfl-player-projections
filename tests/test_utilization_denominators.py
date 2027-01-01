"""Share denominators in the utilization score must be same-week team totals.

Three defects, each pinned by a test below that fails on the old code:

1. Air yards share had no team total: `team_air_yards` was never built, so the
   formula fell back to `air_yards / air_yards` and 98% of 2024 WR rows read
   exactly 100%.
2. RB rush share and QB dropback rate divided by `team_rush_attempts` /
   `team_plays`, which get_all_players_for_training joins from the PRIOR week
   (`ts.week = pws.week - 1`). Shares exceeded 100% and were 0 for every
   week-1 and post-bye row, where that join is NULL.
3. Passing a real team_stats frame (the path nfl_data_loader and
   scripts/repopulate_utilization.py use to populate the stored
   utilization_scores table) skipped the player-derived team totals, so
   target share was `targets / targets` = 100% for anyone with a target.
"""
import sqlite3

import numpy as np
import pandas as pd
import pytest

from src.features.utilization_score import UtilizationScoreCalculator
from src.utils.leakage import is_leakage_feature

# These tests only check the raw *_pct components.
def _open_bounds():
    """Fixed bounds for every registry component. Scoring now refuses to run
    without fitted bounds (no rank-within-batch fallback), so tests that only
    check raw components supply these instead of fitting."""
    from src.features.utilization_score import UTILIZATION_COMPONENTS
    out = {}
    for pos, comps in UTILIZATION_COMPONENTS.items():
        for _, pct, _ in comps:
            out[(pos, pct)] = (0.0, 30.0) if pct in ("target_volume", "carry_volume", "fantasy_points_term") else (0.0, 100.0)
    return out


_BOUNDS = _open_bounds()


def _calc():
    return UtilizationScoreCalculator(weights=None, position_percentiles=_BOUNDS)


def _row(player_id, position, week=2, team="KC", **stats):
    base = {
        "player_id": player_id, "position": position, "team": team,
        "season": 2024, "week": week,
        "targets": 0, "receptions": 0, "rushing_attempts": 0, "air_yards": 0.0,
        "receiving_yards": 0, "receiving_tds": 0, "rushing_tds": 0,
        "passing_attempts": 0, "passing_tds": 0,
        "snap_count": 40, "team_snaps": 65,
    }
    base.update(stats)
    return base


def _by_player(out):
    return out.set_index("player_id")


# --------------------------------------------------------------------------
# 1. Air yards share
# --------------------------------------------------------------------------

def test_air_yards_share_is_a_share_of_team_air_yards():
    df = pd.DataFrame([
        _row("wr1", "WR", targets=8, air_yards=120.0),
        _row("wr2", "WR", targets=4, air_yards=60.0),
        _row("te1", "TE", targets=3, air_yards=20.0),
    ])
    out = _by_player(_calc().calculate_all_scores(df, pd.DataFrame()))
    assert out.loc["wr1", "air_yards_share_pct"] == pytest.approx(60.0)
    assert out.loc["wr2", "air_yards_share_pct"] == pytest.approx(30.0)
    assert out.loc["te1", "air_yards_share_pct"] == pytest.approx(10.0)


def test_air_yards_share_stays_in_bounds_with_negative_air_yards():
    df = pd.DataFrame([
        _row("wr1", "WR", targets=5, air_yards=50.0),
        _row("rb1", "RB", targets=4, air_yards=-15.0),  # screens behind the line
        _row("te1", "TE", targets=2, air_yards=-40.0),  # team total goes negative
        _row("wr9", "WR", team="BUF", targets=3, air_yards=-5.0),
    ])
    out = _calc().calculate_all_scores(df, pd.DataFrame())
    s = out["air_yards_share_pct"].dropna()
    assert ((s >= 0) & (s <= 100)).all()
    # BUF's team total is non-positive: no share, not 100%.
    assert _by_player(out).loc["wr9", "air_yards_share_pct"] == 0.0


# --------------------------------------------------------------------------
# 2. Same-week, not prior-week, team totals
# --------------------------------------------------------------------------

def test_rb_rush_share_ignores_prior_week_team_rush_attempts():
    # team_rush_attempts = 12 is LAST week's team total, as the SQL join gives.
    df = pd.DataFrame([
        _row("rb1", "RB", rushing_attempts=20, team_rush_attempts=12),
        _row("rb2", "RB", rushing_attempts=8, team_rush_attempts=12),
        _row("qb1", "QB", rushing_attempts=2, passing_attempts=30, team_rush_attempts=12),
    ])
    out = _by_player(_calc().calculate_all_scores(df, pd.DataFrame()))
    assert out.loc["rb1", "rush_share_pct"] == pytest.approx(20 / 30 * 100)
    assert out.loc["rb2", "rush_share_pct"] == pytest.approx(8 / 30 * 100)
    # The prior-week column itself is left alone for the features that use it.
    assert out.loc["rb1", "team_rush_attempts"] == 12


def test_week_one_rush_share_is_not_zeroed_by_missing_prior_week():
    df = pd.DataFrame([
        _row("rb1", "RB", week=1, rushing_attempts=15, team_rush_attempts=np.nan),
        _row("rb2", "RB", week=1, rushing_attempts=10, team_rush_attempts=np.nan),
    ])
    out = _by_player(_calc().calculate_all_scores(df, pd.DataFrame()))
    assert out.loc["rb1", "rush_share_pct"] == pytest.approx(60.0)
    assert out.loc["rb2", "rush_share_pct"] == pytest.approx(40.0)


def test_qb_dropback_rate_uses_same_week_plays():
    # team_plays = 20 is the prior week's; this week the team ran 40 + 20.
    df = pd.DataFrame([
        _row("qb1", "QB", passing_attempts=40, rushing_attempts=4, team_plays=20),
        _row("rb1", "RB", rushing_attempts=16, team_plays=20),
    ])
    # The QB score is off by default (QB_UTILIZATION_ENABLED); opt in to
    # check its dropback denominator.
    calc = UtilizationScoreCalculator(weights=None, position_percentiles=_BOUNDS, include_qb=True)
    out = _by_player(calc.calculate_all_scores(df, pd.DataFrame()))
    assert out.loc["qb1", "dropback_rate_pct"] == pytest.approx(40 / 60 * 100)


def test_sql_sameweek_totals_win_over_a_filtered_frame():
    # Only one WR survived upstream filtering, but SQL says the team had 40
    # targets that week. The share must be 25%, not 100%.
    df = pd.DataFrame([
        _row("wr1", "WR", targets=10, air_yards=100.0,
             sameweek_team_targets=40, sameweek_team_air_yards=250.0),
    ])
    out = _by_player(_calc().calculate_all_scores(df, pd.DataFrame()))
    assert out.loc["wr1", "target_share_pct"] == pytest.approx(25.0)
    assert out.loc["wr1", "air_yards_share_pct"] == pytest.approx(40.0)


def test_all_shares_bounded_on_a_realistic_frame():
    rng = np.random.default_rng(0)
    rows = []
    for team in ("KC", "BUF", "DET"):
        for week in (1, 2, 3):
            for i, pos in enumerate(["QB", "RB", "RB", "WR", "WR", "WR", "TE"]):
                rows.append(_row(
                    f"{team}{i}", pos, week=week, team=team,
                    targets=int(rng.integers(0, 12)),
                    receptions=int(rng.integers(0, 8)),
                    rushing_attempts=int(rng.integers(0, 20)) if pos in ("RB", "QB") else 0,
                    passing_attempts=int(rng.integers(25, 45)) if pos == "QB" else 0,
                    air_yards=float(rng.integers(-10, 150)),
                    team_rush_attempts=np.nan if week == 1 else 9,  # prior week
                    team_plays=np.nan if week == 1 else 30,
                ))
    out = _calc().calculate_all_scores(pd.DataFrame(rows), pd.DataFrame())
    for col in ("target_share_pct", "rush_share_pct", "air_yards_share_pct",
                "touch_share_pct", "dropback_rate_pct"):
        if col in out.columns:
            s = out[col].dropna()
            assert ((s >= 0) & (s <= 100 + 1e-9)).all(), col
    # Target shares across a team-week add up to 100%.
    receivers = out[out["position"].isin(["RB", "WR", "TE"])]
    team_sum = (
        out.groupby(["team", "season", "week"])["targets"].sum()
    )
    assert (team_sum > 0).all()
    shares = receivers.groupby(["team", "season", "week"])["target_share_pct"].sum()
    qb_targets = out[out["position"] == "QB"].groupby(["team", "season", "week"])["targets"].sum()
    expected = 100 * (1 - qb_targets / team_sum)
    np.testing.assert_allclose(shares.sort_index(), expected.sort_index(), rtol=1e-9)


# --------------------------------------------------------------------------
# 3. team_stats frame passed (stored utilization_scores table path)
# --------------------------------------------------------------------------

def test_team_stats_merge_path_still_builds_target_share():
    players = pd.DataFrame([
        _row("wr1", "WR", targets=9, air_yards=90.0),
        _row("wr2", "WR", targets=6, air_yards=60.0),
        _row("te1", "TE", targets=5, air_yards=30.0),
    ])
    team_stats = pd.DataFrame([{
        "team": "KC", "season": 2024, "week": 2,
        "pass_attempts": 35, "rush_attempts": 25, "total_plays": 60,
        "redzone_attempts": 4,
    }])
    out = _by_player(_calc().calculate_all_scores(players, team_stats))
    assert out.loc["wr1", "target_share_pct"] == pytest.approx(45.0)
    assert out.loc["te1", "target_share_pct"] == pytest.approx(25.0)
    assert out.loc["wr1", "air_yards_share_pct"] == pytest.approx(50.0)


def test_calculate_all_scores_is_idempotent():
    df = pd.DataFrame([
        _row("wr1", "WR", targets=9, air_yards=90.0),
        _row("rb1", "RB", targets=2, rushing_attempts=18, team_rush_attempts=10),
    ])
    calc = _calc()
    once = calc.calculate_all_scores(df, pd.DataFrame())
    twice = calc.calculate_all_scores(once, pd.DataFrame())
    for col in ("target_share_pct", "rush_share_pct", "air_yards_share_pct"):
        pd.testing.assert_series_equal(once[col], twice[col], check_names=False)


# --------------------------------------------------------------------------
# SQL source and leakage fence
# --------------------------------------------------------------------------

def test_training_query_emits_sameweek_totals_over_the_whole_table(tmp_path):
    from src.utils.database import DatabaseManager

    db = DatabaseManager(tmp_path / "t.db")
    weekly = []
    for week in (1, 2, 3, 4):
        weekly += [
            dict(player_id="p_wr", season=2024, week=week, team="KC", targets=8,
                 receptions=5, air_yards=90.0, rushing_attempts=0, passing_attempts=0),
            dict(player_id="p_rb", season=2024, week=week, team="KC", targets=2,
                 receptions=2, air_yards=-4.0, rushing_attempts=15, passing_attempts=0),
        ]
    # A one-game player: dropped by min_games=4, but still in the team totals.
    weekly.append(dict(player_id="p_fb", season=2024, week=2, team="KC", targets=4,
                       receptions=1, air_yards=10.0, rushing_attempts=5, passing_attempts=0))
    with sqlite3.connect(db.db_path) as conn:
        pd.DataFrame([
            dict(player_id="p_wr", name="W R", position="WR"),
            dict(player_id="p_rb", name="R B", position="RB"),
            dict(player_id="p_fb", name="F B", position="RB"),
        ]).to_sql("players", conn, if_exists="append", index=False)
        pd.DataFrame(weekly).to_sql("player_weekly_stats", conn, if_exists="append", index=False)
        # The score refuses a season with WR rows but an empty participation
        # table; give the WR its dropbacks.
        pd.DataFrame([dict(player_id="p_wr", team="KC", season=2024, week=w,
                           team_pass_plays=30, player_pass_plays=27,
                           pass_play_participation_pct=0.9) for w in (1, 2, 3, 4)]
                     ).to_sql("pbp_pass_participation", conn, if_exists="append", index=False)

    out = db.get_all_players_for_training(min_games=4)
    assert set(out["player_id"]) == {"p_wr", "p_rb"}
    wk2 = out[(out["week"] == 2)].iloc[0]
    assert wk2["sameweek_team_targets"] == 14
    assert wk2["sameweek_team_rush_attempts"] == 20
    assert wk2["sameweek_team_air_yards"] == pytest.approx(96.0)
    assert wk2["sameweek_team_plays"] == 20

    scored = _calc().calculate_all_scores(out, pd.DataFrame())
    rb_wk2 = scored[(scored["player_id"] == "p_rb") & (scored["week"] == 2)].iloc[0]
    assert rb_wk2["rush_share_pct"] == pytest.approx(75.0)


@pytest.mark.parametrize("col", [
    "sameweek_team_targets", "sameweek_team_receptions",
    "sameweek_team_rush_attempts", "sameweek_team_air_yards", "sameweek_team_plays",
])
def test_sameweek_totals_are_blocked_as_model_inputs(col):
    assert is_leakage_feature(col)
