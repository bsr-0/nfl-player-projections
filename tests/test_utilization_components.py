"""Utilization score components (roadmap Half A, audit findings 5, 8-11, 13).

Each test pins one change and fails on the pre-change code:

- red zone involvement is a share of team red zone opportunity, not a
  touchdown count (finding 5);
- route participation comes from dropback participation, and the TE
  "inline rate" is gone (finding 8);
- high-value touches are a share of the team's, not a per-touch rate
  (finding 9);
- raw volume, a fantasy points term and a rolling 4-game score exist
  (finding 10);
- the QB score is off unless asked for (finding 11);
- missing components stay missing, rolling steps by season/week, and early
  exits are flagged (finding 13).
"""
import numpy as np
import pandas as pd
import pytest

from src.features import utilization_score as us
from src.features.utilization_score import (
    UtilizationScoreCalculator,
    recalculate_utilization_with_weights,
)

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


def _calc(**kw):
    return UtilizationScoreCalculator(weights=None, position_percentiles=_BOUNDS, **kw)


def _row(player_id, position, week=2, team="KC", season=2024, **stats):
    base = {
        "player_id": player_id, "position": position, "team": team,
        "season": season, "week": week,
        "targets": 0, "receptions": 0, "rushing_attempts": 0, "air_yards": 0.0,
        "receiving_yards": 0, "receiving_tds": 0, "rushing_tds": 0,
        "passing_attempts": 0, "passing_tds": 0,
        "snap_count": 40, "team_snaps": 60,
    }
    base.update(stats)
    return base


def _score(rows, **kw):
    out = _calc(**kw).calculate_all_scores(pd.DataFrame(rows), pd.DataFrame())
    return out


def _by_player(out, week=None):
    if week is not None:
        out = out[out["week"] == week]
    return out.set_index("player_id")


# --- finding 5: red zone -------------------------------------------------

def test_rb_red_zone_share_counts_opportunities_not_touchdowns():
    # rb1: 3 of the team's 4 carries inside the 10 and 1 of its 2 red zone
    # targets, no TDs. rb2: 2 rushing TDs (long runs), no red zone work.
    out = _by_player(_score([
        _row("rb1", "RB", rushing_attempts=15, targets=3, rush_inside_10=3, redzone_targets=1),
        _row("rb2", "RB", rushing_attempts=5, rushing_tds=2, rush_inside_10=1),
        _row("wr1", "WR", targets=6, redzone_targets=1),
    ]))
    assert out.loc["rb1", "redzone_share_pct"] == pytest.approx((3 + 1) / (4 + 2) * 100)
    assert out.loc["rb2", "redzone_share_pct"] == pytest.approx(1 / 6 * 100)


def test_wr_red_zone_targets_are_a_share_of_team_red_zone_targets():
    out = _by_player(_score([
        _row("wr1", "WR", targets=8, redzone_targets=2),
        _row("wr2", "WR", targets=6, redzone_targets=4),
        _row("te1", "TE", targets=4, redzone_targets=2),
    ]))
    # Old code: redzone_targets / 3 capped, so 2 RZ targets read 66.7.
    assert out.loc["wr1", "redzone_targets_pct"] == pytest.approx(25.0)
    assert out.loc["wr2", "redzone_targets_pct"] == pytest.approx(50.0)
    assert out.loc["te1", "redzone_targets_pct"] == pytest.approx(25.0)
    assert out["redzone_target_share_pct"].sum() == pytest.approx(100.0)


def test_red_zone_never_falls_back_to_touchdowns():
    # No red zone columns at all: the component is unmeasured (NaN), not
    # receiving TDs x 15.
    out = _by_player(_score([
        _row("wr1", "WR", targets=8, receiving_tds=2, air_yards=80.0),
        _row("wr2", "WR", targets=4, air_yards=40.0),
    ]))
    assert out["redzone_targets_pct"].isna().all()
    assert out["utilization_score"].notna().all()


# --- finding 8: routes --------------------------------------------------

def test_te_route_participation_replaces_inline_rate():
    out = _by_player(_score([
        _row("te1", "TE", targets=5, player_pass_plays=30, team_pass_plays=40),
        _row("wr1", "WR", targets=9, player_pass_plays=38, team_pass_plays=40),
    ]))
    assert "inline_rate_pct" not in out.columns
    assert out.loc["te1", "route_participation_pct"] == pytest.approx(75.0)
    assert out.loc["wr1", "route_participation_pct"] == pytest.approx(95.0)


def test_route_participation_is_not_invented_from_snap_share():
    # Old code fell back to snap share x 0.8 (so WR values topped out at 80).
    out = _by_player(_score([_row("wr1", "WR", targets=9, snap_count=60, team_snaps=60)]))
    assert np.isnan(out.loc["wr1", "route_participation_pct"])


def test_route_participation_read_from_participation_cache(tmp_path):
    pytest.importorskip("pyarrow")
    pd.DataFrame({
        "player_id": ["wr1"], "team": ["KC"], "season": [2024], "week": [2],
        "player_pass_plays": [33], "team_pass_plays": [44],
        "pass_play_participation_pct": [0.75],
    }).to_parquet(tmp_path / "pbp_participation_2024.parquet")
    df = us.attach_pass_play_participation(pd.DataFrame([_row("wr1", "WR", targets=9)]),
                                           raw_dir=tmp_path)
    out = _by_player(_calc().calculate_all_scores(df, pd.DataFrame()))
    assert out.loc["wr1", "route_participation_pct"] == pytest.approx(75.0)


# --- finding 9: high-value touches --------------------------------------

def test_rb_high_value_touches_are_a_team_share():
    # rb2 had one carry, inside the 10: the old per-touch rate read 100.
    out = _by_player(_score([
        _row("rb1", "RB", rushing_attempts=18, targets=4, rush_inside_10=3),
        _row("rb2", "RB", rushing_attempts=1, rush_inside_10=1),
        _row("wr1", "WR", targets=12),
    ]))
    team_hvt = (4 + 0 + 12) + (3 + 1)
    assert out.loc["rb1", "high_value_touch_share_pct"] == pytest.approx((4 + 3) / team_hvt * 100)
    assert out.loc["rb2", "high_value_touch_share_pct"] == pytest.approx(1 / team_hvt * 100)


def test_receiver_high_value_touches_are_red_zone_and_deep_targets():
    out = _by_player(_score([
        _row("wr1", "WR", targets=10, redzone_targets=1, targets_15_plus=3),
        _row("wr2", "WR", targets=6, redzone_targets=1, targets_15_plus=1),
        _row("rb1", "RB", targets=3, rushing_attempts=12),
    ]))
    assert out.loc["wr1", "high_value_touch_share_pct"] == pytest.approx(4 / 6 * 100)
    assert out.loc["wr2", "high_value_touch_share_pct"] == pytest.approx(2 / 6 * 100)


# --- finding 10: raw volume, PPG term, rolling 4-game score --------------

def test_raw_volume_and_fantasy_points_term_are_components():
    out = _by_player(_score([
        _row("rb1", "RB", rushing_attempts=20, targets=4, fantasy_points=18.5),
        _row("wr1", "WR", targets=9, fantasy_points=12.0),
    ]))
    assert out.loc["rb1", "carry_volume"] == 20
    assert out.loc["rb1", "target_volume"] == 4
    assert out.loc["wr1", "fantasy_points_term"] == 12.0
    assert "carry_volume" in us.component_columns("RB")
    assert "fantasy_points_term" in us.component_columns("WR")


def test_rolling_four_game_score_stays_in_season_and_counts_games():
    rows = []
    for season, weeks in ((2023, (15, 16, 17, 18)), (2024, (1, 2, 4))):
        for w in weeks:
            rows.append(_row("wr1", "WR", week=w, season=season, targets=5 + w % 3))
            rows.append(_row("wr2", "WR", week=w, season=season, targets=4))
    out = _score(rows)
    wr1 = out[out["player_id"] == "wr1"].set_index(["season", "week"]).sort_index()
    # Week 1 of 2024 starts fresh: it does not reach back into 2023.
    assert wr1.loc[(2024, 1), "utilization_score_roll4_games"] == 1
    assert wr1.loc[(2024, 1), "utilization_score_roll4"] == pytest.approx(
        wr1.loc[(2024, 1), "utilization_score"])
    # Week 4 follows week 2 (bye in week 3): three games, not a gap.
    assert wr1.loc[(2024, 4), "utilization_score_roll4_games"] == 3
    assert wr1.loc[(2024, 4), "utilization_score_roll4"] == pytest.approx(
        wr1.loc[2024, "utilization_score"].mean())


# --- finding 11: QB -----------------------------------------------------

def test_qb_score_is_off_by_default_but_rows_are_kept():
    rows = [
        _row("qb1", "QB", passing_attempts=35, rushing_attempts=3, passing_tds=2),
        _row("wr1", "WR", targets=9),
    ]
    out = _by_player(_score(rows))
    assert "qb1" in out.index
    assert np.isnan(out.loc["qb1", "utilization_score"])
    on = _by_player(_score(rows, include_qb=True))
    assert on.loc["qb1", "utilization_score"] == on.loc["qb1", "utilization_score"]  # not NaN


# --- finding 13: smaller fixes ------------------------------------------

def test_missing_components_stay_missing_and_drop_out_of_the_score():
    # The team ran no red zone plays: red zone share is unmeasured, and the
    # score is the weighted mean of the components that were measured.
    rows = [
        _row("wr1", "WR", targets=10, air_yards=100.0, redzone_targets=0),
        _row("wr2", "WR", targets=5, air_yards=50.0, redzone_targets=0),
    ]
    out = _by_player(_score(rows))
    assert out["redzone_targets_pct"].isna().all()
    assert out["redzone_targets_norm"].isna().all()
    weights = us.UtilizationScoreCalculator(weights=None)._resolve_weights("WR")
    num = den = 0.0
    for key, _, norm in us.UTILIZATION_COMPONENTS["WR"]:
        v = out.loc["wr1", norm]
        if weights.get(key, 0) > 0 and v == v:
            num += v * weights[key]
            den += weights[key]
    assert out.loc["wr1", "utilization_score"] == pytest.approx(num / den)


def test_early_exit_is_flagged_against_the_players_own_recent_snaps():
    rows = []
    for w, snaps in ((1, 55), (2, 58), (3, 56), (4, 12)):
        rows.append(_row("wr1", "WR", week=w, targets=6, snap_count=snaps, team_snaps=60))
        rows.append(_row("wr2", "WR", week=w, targets=3, snap_count=20, team_snaps=60))
    out = _score(rows).set_index(["player_id", "week"])
    assert out.loc[("wr1", 4), "early_exit_flag"] == 1
    assert out.loc[("wr1", 3), "early_exit_flag"] == 0
    # A part-time player is not flagged for a part-time week.
    assert out.xs("wr2")["early_exit_flag"].sum() == 0


def test_recalculate_with_weights_matches_the_calculator():
    rows = [
        _row("rb1", "RB", rushing_attempts=18, targets=4, rush_inside_10=3, redzone_targets=1,
             fantasy_points=15.0),
        _row("rb2", "RB", rushing_attempts=6, targets=2, rush_inside_10=1, fantasy_points=5.0),
        _row("wr1", "WR", targets=10, air_yards=120.0, redzone_targets=2, targets_15_plus=3,
             fantasy_points=14.0, player_pass_plays=35, team_pass_plays=38),
        _row("wr2", "WR", targets=6, air_yards=40.0, redzone_targets=1, targets_15_plus=1,
             fantasy_points=7.0, player_pass_plays=30, team_pass_plays=38),
    ]
    out = _score(rows)
    from config.settings import UTILIZATION_WEIGHTS
    again = recalculate_utilization_with_weights(out, UTILIZATION_WEIGHTS)
    pd.testing.assert_series_equal(out["utilization_score"], again["utilization_score"],
                                   check_names=False)


def test_every_share_is_bounded_on_a_realistic_frame():
    rng = np.random.default_rng(1)
    rows = []
    for team in ("KC", "BUF", "DET"):
        for week in (1, 2, 3):
            pass_plays = int(rng.integers(28, 45))
            for i, pos in enumerate(["RB", "RB", "WR", "WR", "WR", "TE", "TE"]):
                rows.append(_row(
                    f"{team}{i}", pos, week=week, team=team,
                    targets=int(rng.integers(0, 11)), rushing_attempts=int(rng.integers(0, 20)) if pos == "RB" else 0,
                    receptions=int(rng.integers(0, 6)), air_yards=float(rng.integers(-5, 120)),
                    redzone_targets=int(rng.integers(0, 3)), rush_inside_10=int(rng.integers(0, 3)) if pos == "RB" else 0,
                    goal_line_touches=int(rng.integers(0, 2)), targets_15_plus=int(rng.integers(0, 3)),
                    player_pass_plays=int(rng.integers(5, pass_plays + 1)), team_pass_plays=pass_plays,
                    fantasy_points=float(rng.uniform(0, 25)),
                ))
    out = _score(rows)
    share_cols = [c for c in out.columns if c.endswith("_pct")]
    for c in share_cols:
        s = out[c].dropna()
        assert ((s >= 0) & (s <= 100)).all(), c
    for c in ("target_share_pct", "redzone_target_share_pct", "inside10_carry_share_pct",
              "goal_line_share_pct"):
        sums = out.groupby(["team", "week"])[c].sum(min_count=1).dropna()
        assert np.allclose(sums, 100.0), c
    assert out["utilization_score"].between(0, 100).all()


def test_participation_cache_merge_logic(tmp_path, monkeypatch):
    # Same as above without a parquet engine: stub the reader.
    (tmp_path / "pbp_participation_2024.parquet").write_bytes(b"")
    cache = pd.DataFrame({"player_id": ["wr1", "te1"], "season": [2024, 2024], "week": [2, 2],
                          "player_pass_plays": [33, 20], "team_pass_plays": [44, 44]})
    monkeypatch.setattr(us.pd, "read_parquet", lambda path, columns=None: cache[columns])
    df = pd.DataFrame([_row("wr1", "WR", targets=9), _row("te1", "TE", targets=3),
                       _row("wr9", "WR", targets=1)])
    out = _by_player(_calc().calculate_all_scores(
        us.attach_pass_play_participation(df, raw_dir=tmp_path), pd.DataFrame()))
    assert out.loc["wr1", "route_participation_pct"] == pytest.approx(75.0)
    assert out.loc["te1", "route_participation_pct"] == pytest.approx(20 / 44 * 100)
    assert np.isnan(out.loc["wr9", "route_participation_pct"])
    assert len(out) == 3


# --- review fixes ---------------------------------------------------------

def _seed_db(tmp_path, participation=True):
    import sqlite3
    from src.utils.database import DatabaseManager

    db = DatabaseManager(tmp_path / "t.db")
    weekly = []
    for week in (1, 2, 3, 4):
        weekly += [
            dict(player_id="p_wr", season=2024, week=week, team="KC", targets=8, receptions=5,
                 air_yards=90.0, rushing_attempts=0, passing_attempts=0, redzone_targets=2,
                 rush_inside_10=0, goal_line_touches=1, targets_15_plus=2),
            dict(player_id="p_rb", season=2024, week=week, team="KC", targets=2, receptions=2,
                 air_yards=-4.0, rushing_attempts=15, passing_attempts=0, redzone_targets=1,
                 rush_inside_10=3, goal_line_touches=2, targets_15_plus=0),
        ]
    # A one-game player: dropped by min_games=4, but his red zone work
    # still belongs in the team totals.
    weekly.append(dict(player_id="p_fb", season=2024, week=2, team="KC", targets=1, receptions=1,
                       air_yards=2.0, rushing_attempts=3, passing_attempts=0, redzone_targets=1,
                       rush_inside_10=1, goal_line_touches=1, targets_15_plus=1))
    with sqlite3.connect(db.db_path) as conn:
        pd.DataFrame([dict(player_id="p_wr", name="W R", position="WR"),
                      dict(player_id="p_rb", name="R B", position="RB"),
                      dict(player_id="p_fb", name="F B", position="RB")]
                     ).to_sql("players", conn, if_exists="append", index=False)
        pd.DataFrame(weekly).to_sql("player_weekly_stats", conn, if_exists="append", index=False)
        if participation:
            pd.DataFrame([dict(player_id="p_wr", team="KC", season=2024, week=w,
                               team_pass_plays=32, player_pass_plays=24,
                               pass_play_participation_pct=0.75) for w in (1, 2, 3, 4)]
                         ).to_sql("pbp_pass_participation", conn, if_exists="append", index=False)
    return db


def test_training_query_emits_full_roster_red_zone_totals_and_participation(tmp_path):
    db = _seed_db(tmp_path)
    out = db.get_all_players_for_training(min_games=4)
    assert set(out["player_id"]) == {"p_wr", "p_rb"}
    wk2 = out[out["week"] == 2].iloc[0]
    # The one-game fullback is in the SQL totals though not in the frame.
    assert wk2["sameweek_team_redzone_targets"] == 4
    assert wk2["sameweek_team_rush_inside_10"] == 4
    assert wk2["sameweek_team_goal_line_touches"] == 4
    assert wk2["sameweek_team_targets_15_plus"] == 3

    scored = _calc().calculate_all_scores(out, pd.DataFrame()).set_index(["player_id", "week"])
    # Against the full roster, not the filtered frame's own sum (which would
    # read 2 of 3 = 66.7% in week 2).
    assert scored.loc[("p_wr", 2), "redzone_targets_pct"] == pytest.approx(50.0)
    assert scored.loc[("p_rb", 2), "redzone_share_pct"] == pytest.approx((3 + 1) / (4 + 4) * 100)
    assert scored.loc[("p_wr", 2), "route_participation_pct"] == pytest.approx(75.0)


def test_season_with_empty_participation_table_is_refused(tmp_path):
    out = _seed_db(tmp_path, participation=False).get_all_players_for_training(min_games=4)
    with pytest.raises(ValueError, match="participation"):
        _calc().calculate_all_scores(out, pd.DataFrame())
    # Explicit opt-out scores without the route term.
    scored = _calc(require_participation=False).calculate_all_scores(out, pd.DataFrame())
    wr = scored[scored["player_id"] == "p_wr"]
    assert wr["route_participation_pct"].isna().all()
    assert (wr["utilization_component_coverage"] < 1).all()


def test_calculator_does_not_read_parquet_by_default(monkeypatch):
    # Whether a parquet engine is installed must not change a score. (A
    # raising stub would be swallowed by the old reader's try/except, so
    # count calls instead.)
    calls = []
    monkeypatch.setattr(us.pd, "read_parquet", lambda *a, **k: calls.append(a) or pd.DataFrame())
    UtilizationScoreCalculator(weights=None, position_percentiles=_BOUNDS).calculate_all_scores(
        pd.DataFrame([_row("wr1", "WR", targets=9), _row("wr2", "WR", targets=4)]), pd.DataFrame())
    assert calls == []


@pytest.mark.parametrize("col", [
    "fantasy_points_term", "fantasy_points_norm", "utilization_score_roll4",
    "utilization_score_roll4_games", "early_exit_flag", "target_volume", "carry_volume",
    "redzone_target_share_pct", "route_participation_pct", "high_value_touch_share_pct",
    "utilization_component_coverage", "sameweek_team_redzone_targets",
    "sameweek_player_pass_plays", "sameweek_team_pass_plays",
])
def test_score_outputs_are_blocked_as_model_inputs(col):
    from src.utils.leakage import filter_feature_columns, is_leakage_feature
    assert is_leakage_feature(col)
    assert filter_feature_columns([col, "targets_roll3_mean"]) == ["targets_roll3_mean"]


def test_every_score_output_is_blocked_as_a_model_input():
    from src.utils.leakage import is_leakage_feature
    leaks = [c for c in us.score_output_cols() if c != "utilization_score" and not is_leakage_feature(c)]
    assert leaks == []
    # Shifted rollings built from them stay usable.
    assert not is_leakage_feature("target_share_pct_roll3_mean")


def test_stale_bounds_file_is_refused(tmp_path):
    path = tmp_path / "bounds.json"
    import json
    # Same column names as today, fit on the old definitions, no schema hash.
    json.dump({"RB|redzone_share_pct": [0.0, 20.0],
               "__meta__": {"train_seasons": [2023]}}, open(path, "w"))
    with pytest.raises(us.StaleUtilizationBoundsError):
        us.load_percentile_bounds(path)
    assert not us.validate_percentile_bounds_meta({"train_seasons": [2023]}, [2023])
    # A file written now carries the hash and loads.
    us.save_percentile_bounds({("RB", "redzone_share_pct"): (0.0, 75.0)}, path,
                              metadata={"train_seasons": [2023]})
    bounds, meta = us.load_percentile_bounds(path, return_meta=True)
    assert bounds[("RB", "redzone_share_pct")] == (0.0, 75.0)
    assert us.validate_percentile_bounds_meta(meta, [2023])


def test_score_with_fitted_bounds():
    # Fit bounds on a training frame, then score another week with them: the
    # path training and serving use, never exercised by a dummy-bounds test.
    rng = np.random.default_rng(3)

    def frame(week):
        rows = []
        for i in range(12):
            rows.append(_row(f"wr{i}", "WR", week=week, targets=int(rng.integers(1, 12)),
                             air_yards=float(rng.integers(10, 150)), redzone_targets=int(rng.integers(0, 3)),
                             targets_15_plus=int(rng.integers(0, 3)), snap_count=int(rng.integers(20, 60)),
                             player_pass_plays=int(rng.integers(10, 40)), team_pass_plays=40,
                             fantasy_points=float(rng.uniform(0, 25))))
        return rows

    # Raw components don't depend on bounds: score once with open bounds,
    # fit on that training frame, then score the next week with the fit.
    train = _calc().calculate_all_scores(pd.DataFrame(frame(1)), pd.DataFrame())
    calc = UtilizationScoreCalculator(weights=None, position_percentiles={})
    calc.fit_percentile_bounds(train, "WR", us.component_columns("WR"))
    assert ("WR", "route_participation_pct") in calc.position_percentiles
    test = calc.calculate_all_scores(pd.DataFrame(frame(2)), pd.DataFrame())
    lo, hi = calc.position_percentiles[("WR", "target_share_pct")]
    expect = ((test["target_share_pct"] - lo) / (hi - lo) * 100).clip(0, 100)
    pd.testing.assert_series_equal(test["target_share_norm"], expect, check_names=False)
    assert test["utilization_score"].between(0, 100).all()


def test_route_bounds_ignore_seasons_before_participation_exists():
    calc = UtilizationScoreCalculator(weights=None, position_percentiles={})
    rows = [dict(position="WR", season=2012, route_participation_pct=0.0) for _ in range(30)]
    rows += [dict(position="WR", season=2020, route_participation_pct=float(v))
             for v in np.linspace(40, 100, 30)]
    calc.fit_percentile_bounds(pd.DataFrame(rows), "WR", ["route_participation_pct"])
    lo, _ = calc.position_percentiles[("WR", "route_participation_pct")]
    assert lo >= 40


def test_utilization_label_excludes_points_and_raw_counts():
    df = pd.DataFrame([
        dict(position="RB", snap_share_pct=60.0, rush_share_pct=50.0, target_share_pct=10.0,
             redzone_share_pct=40.0, touch_share_pct=45.0, carry_volume=20, target_volume=4,
             fantasy_points_term=30.0),
        dict(position="RB", snap_share_pct=60.0, rush_share_pct=50.0, target_share_pct=10.0,
             redzone_share_pct=40.0, touch_share_pct=45.0, carry_volume=20, target_volume=4,
             fantasy_points_term=2.0),
    ])
    raw = us.compute_raw_utilization_score(df)["utilization_score_raw"]
    # Same usage, very different points: same utilization label.
    assert raw.iloc[0] == pytest.approx(raw.iloc[1])


def test_high_value_touch_carries_no_default_weight():
    from config.settings import UTILIZATION_WEIGHTS
    for pos in ("RB", "WR", "TE"):
        w = UtilizationScoreCalculator(weights=UTILIZATION_WEIGHTS)._resolve_weights(pos)
        assert w["high_value_touch"] == 0


def test_qb_rolling_game_count_is_missing_not_zero():
    out = _by_player(_score([_row("qb1", "QB", passing_attempts=30), _row("wr1", "WR", targets=5)]))
    assert np.isnan(out.loc["qb1", "utilization_score_roll4_games"])
    assert out.loc["wr1", "utilization_score_roll4_games"] == 1
