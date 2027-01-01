"""
Centralized leakage defenses for training/evaluation pipelines.

This module provides:
- Feature column filtering to block target/model-output leakage
- Schedule sanitization to remove final scores from feature inputs
- Explicit allowlist for schedule-derived features that are safe during training
  (backward-looking or rate-based, despite containing "_next" in names)
"""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import Iterable, List, Optional, Sequence, Tuple
import re

import pandas as pd

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Feature leakage guards
# -----------------------------------------------------------------------------

# Only match true ML targets (avoid collisions like target_share).
_TARGET_COL_RE = re.compile(r"^target(_util)?_\d+w$|^target$")


def is_label_column(col: str) -> bool:
    """True if `col` is a training LABEL rather than a feature.

    Exposed because imputation code also needs this distinction, not just
    feature filtering. The naming is a trap: `target_1w` is a label while
    `target_share_rolling_3` is a legitimate feature, so a `startswith
    ("target_")` test silently destroys the target-share family. Match on the
    same compiled pattern the leakage filter uses so the two can never drift.
    """
    return bool(_TARGET_COL_RE.match(col)) or col == "actual_for_backtest"

# Model-output columns that should never be used as features.
_MODEL_OUTPUT_PREFIXES: Tuple[str, ...] = (
    "predicted_",
    "projection_",
)

# Backtest artifacts that must never be features.
_BACKTEST_PREFIXES: Tuple[str, ...] = (
    "baseline_",
    "actual_for_backtest",
)

# Generic forward-looking naming patterns to avoid.
_FORWARD_SUBSTRINGS: Tuple[str, ...] = (
    "_future",
    "_next",
    "_forward",
    "_upcoming",
)

# Identifier / row-index columns that must never be features (memorization risk).
_IDENTIFIER_COLUMNS: Tuple[str, ...] = (
    "id",
    "player_id",
    "player_name",
    "name",
    "gsis_id",
    "espn_id",
    "yahoo_id",
)

# Schedule-derived feature prefixes that contain "_next" but are safe during
# training because multiweek_features.py computes them backward-looking
# (rolling mean of past opponents) or from rate-based projections.
# These are explicitly allowed through the forward-looking filter.
SAFE_SCHEDULE_PREFIXES: Tuple[str, ...] = (
    "sos_next_",
    "sos_rank_next_",
    "favorable_matchups_next_",
    "expected_games_next_",
    "injury_prob_next_",
    "injury_risk_score_",
    "expected_missed_games_",
)


def _is_safe_schedule_feature(col: str) -> bool:
    """Return True if column is a known-safe schedule-derived feature."""
    col_l = col.lower()
    return any(col_l.startswith(p) for p in SAFE_SCHEDULE_PREFIXES)


_UTILIZATION_EXTRA_OUTPUTS = frozenset({
    "utilization_score_roll4", "utilization_score_roll4_games", "early_exit_flag",
    "utilization_component_coverage",
})


@lru_cache(maxsize=1)
def _utilization_output_cols() -> frozenset:
    """Same-week columns written by UtilizationScoreCalculator, lower-cased.

    `utilization_score` itself is left to the ban_utilization_score switch.
    Imported lazily so this module stays import-light.
    """
    try:
        from src.features.utilization_score import score_output_cols
        cols = set(score_output_cols())
    except Exception:  # pragma: no cover - keeps the guard usable on its own
        logger.warning("Could not import utilization score outputs; "
                       "blocking only the fixed list.")
        cols = set()
    cols |= _UTILIZATION_EXTRA_OUTPUTS
    cols.discard("utilization_score")
    return frozenset(c.lower() for c in cols)


def is_leakage_feature(col: str, *, ban_utilization_score: bool = True) -> bool:
    """Return True if a column name indicates leakage risk.

    Checks (in order):
    1. Identifier columns (id, player_id, etc.) — memorization risk
    2. Utilization score (when ban_utilization_score=True) — target leakage
    3. Target columns (target_1w, target_util_4w, etc.)
    4. Model-output prefixes (predicted_*, projection_*)
    5. Backtest artifact prefixes (baseline_*, actual_for_backtest)
    6. Forward-looking substrings (_future, _forward) — BUT allows
       known-safe schedule-derived features (sos_next_*, etc.)
    """
    if not col:
        return False
    col_l = col.lower()

    # Identifier columns must never be features.
    if col_l in _IDENTIFIER_COLUMNS:
        return True

    if ban_utilization_score and col_l == "utilization_score":
        return True

    # Raw utilization score is only used for target derivation, never as a feature.
    if col_l == "utilization_score_raw":
        return True

    # The utilization score's own same-week outputs: every component (shares,
    # raw volume, the fantasy points term -- a straight copy of this week's
    # fantasy_points), their _norm columns, the rolling 4-game score (which
    # includes this week) and the early-exit flag. Model features must use
    # them shifted (e.g. *_roll3_mean built with shift(1)), never raw.
    if col_l in _utilization_output_cols():
        return True

    # Same-week team totals (sameweek_team_targets, ...): denominators for the
    # same-week utilization shares only. They include the player's own
    # current-week stat line, so as a raw input they leak the target.
    if col_l.startswith("sameweek_"):
        return True

    if _TARGET_COL_RE.match(col_l):
        return True

    if any(col_l.startswith(p) for p in _MODEL_OUTPUT_PREFIXES):
        return True

    if any(col_l.startswith(p) for p in _BACKTEST_PREFIXES):
        return True

    # Forward-looking check: block _future/_forward, but allow safe schedule
    # features that use backward-looking computation during training.
    if any(s in col_l for s in _FORWARD_SUBSTRINGS):
        if not _is_safe_schedule_feature(col):
            return True

    return False


def find_leakage_columns(
    columns: Iterable[str],
    *,
    ban_utilization_score: bool = True,
) -> List[str]:
    """Return list of columns that look like leakage features."""
    return [c for c in columns if is_leakage_feature(c, ban_utilization_score=ban_utilization_score)]


def filter_feature_columns(
    feature_cols: Iterable[str],
    *,
    allow: Optional[Sequence[str]] = None,
    ban_utilization_score: bool = True,
) -> List[str]:
    """Filter out leakage-prone feature columns.

    Args:
        feature_cols: Candidate feature column names.
        allow: Optional explicit allow-list (bypasses leakage checks).
        ban_utilization_score: If True, remove utilization_score as a feature.
    """
    allow_set = set(allow or [])
    out: List[str] = []
    for col in feature_cols:
        if col in allow_set:
            out.append(col)
            continue
        if is_leakage_feature(col, ban_utilization_score=ban_utilization_score):
            continue
        out.append(col)
    return out


def drop_leakage_columns(
    df: pd.DataFrame,
    *,
    allow: Optional[Sequence[str]] = None,
    ban_utilization_score: bool = True,
) -> pd.DataFrame:
    """Return DataFrame with leakage columns removed."""
    if df.empty:
        return df
    to_drop = find_leakage_columns(df.columns, ban_utilization_score=ban_utilization_score)
    if allow:
        to_drop = [c for c in to_drop if c not in set(allow)]
    if not to_drop:
        return df
    return df.drop(columns=to_drop, errors="ignore")


def assert_no_leakage_columns(
    feature_cols: Iterable[str],
    *,
    ban_utilization_score: bool = True,
    context: str = "features",
) -> None:
    """Raise ValueError if leakage columns are present."""
    leaked = find_leakage_columns(feature_cols, ban_utilization_score=ban_utilization_score)
    if leaked:
        leaked_sorted = ", ".join(sorted(leaked)[:10])
        raise ValueError(f"Leakage columns detected in {context}: {leaked_sorted}")


# -----------------------------------------------------------------------------
# Schedule sanitization
# -----------------------------------------------------------------------------

_SCHEDULE_SCORE_COLUMNS: Tuple[str, ...] = (
    "home_score",
    "away_score",
    "home_team_score",
    "away_team_score",
    "home_points",
    "away_points",
    "home_pts",
    "away_pts",
    "points_home",
    "points_away",
)


def sanitize_schedule_df(df: pd.DataFrame) -> pd.DataFrame:
    """Drop any final-score columns from schedule data used as features."""
    if df is None or df.empty:
        return df
    cols_to_drop = [c for c in df.columns if c in _SCHEDULE_SCORE_COLUMNS]
    if not cols_to_drop:
        return df
    return df.drop(columns=cols_to_drop, errors="ignore")


# -----------------------------------------------------------------------------
# Feature availability registry
# -----------------------------------------------------------------------------
#
# Formalizes, per feature family, when that family's data is actually known
# relative to the week being predicted. This is the single source of truth
# for "available_timestamp <= prediction_timestamp" — it classifies column
# *identity*, not row-level nulls (a missing value is not leakage; a column
# whose value could only be known after kickoff is).
#
# Each entry: (prefix_or_substring_match, human-readable availability rule).
# Order matters only in that the first match wins, most-specific first.
FEATURE_AVAILABILITY: Tuple[Tuple[str, str], ...] = (
    # Model outputs / targets / backtest artifacts are never inputs at all —
    # already hard-blocked by is_leakage_feature(), listed here for completeness.
    ("predicted_", "MODEL OUTPUT — never a valid input feature"),
    ("projection_", "MODEL OUTPUT — never a valid input feature"),
    ("target_", "TARGET — never a valid input feature"),
    ("baseline_", "BACKTEST ARTIFACT — never a valid input feature"),
    # Opponent / own-team box-score aggregates: joined from week - 1 in
    # get_all_players_for_training (src/utils/database.py), enforced by a
    # runtime ValueError assertion on opp_defense_week / own_team_stats_week.
    ("opp_fpts_allowed", "week - 1 (runtime-asserted in database.py)"),
    ("fantasy_points_allowed_", "week - 1 (runtime-asserted in database.py)"),
    ("team_points", "week - 1 (runtime-asserted in database.py)"),
    ("team_yards", "week - 1 (runtime-asserted in database.py)"),
    ("team_pass_attempts", "week - 1 (runtime-asserted in database.py)"),
    ("team_rush_attempts", "week - 1 (runtime-asserted in database.py)"),
    ("team_redzone_attempts", "week - 1 (runtime-asserted in database.py)"),
    ("team_plays", "week - 1 (runtime-asserted in database.py)"),
    ("team_neutral_", "week - 1 (runtime-asserted in database.py)"),
    ("team_drive_", "week - 1 (runtime-asserted in database.py)"),
    ("team_avg_drive_epa", "week - 1 (runtime-asserted in database.py)"),
    ("team_points_per_drive", "week - 1 (runtime-asserted in database.py)"),
    ("team_pace_sec_per_play", "week - 1 (runtime-asserted in database.py)"),
    # Player rolling / season-to-date aggregates: shift(1) applied before
    # .rolling()/.expanding() throughout feature_engineering.py, database.py,
    # season_long_features.py, qb_features.py, evaluation/baselines.py.
    ("_roll3", "week - 1 and earlier (shift(1) before .rolling())"),
    ("_roll5", "week - 1 and earlier (shift(1) before .rolling())"),
    ("_rolling_", "week - 1 and earlier (shift(1) before .rolling())"),
    ("_s2d_lag1", "week - 1 and earlier (shift(1) before .expanding())"),
    # Team-allocation model (src/models/team_allocation/, Plan A -- see
    # docs/TEAM_LEVEL_ALLOCATION_MODELS.md): share_of_team_*_s2d columns from
    # scripts/build_team_week_player_shares.py, same shift(1)-before-
    # .expanding() discipline as _s2d_lag1 above, just without that suffix.
    # Deliberately bare "_s2d" rather than a "share_of_team_" prefix: the
    # RAW (unsuffixed) share_of_team_* columns are LABELS -- current-week
    # values -- and must never match a FEATURE_AVAILABILITY pattern here;
    # they are excluded explicitly by name in
    # src/models/team_allocation/features.py's feature_columns(), the same
    # way home_win/home_margin/game_total are excluded in
    # src/models/game_outcome/features.py rather than relying on this
    # registry to keep them out.
    ("_s2d", "week - 1 and earlier (shift(1) before .expanding())"),
    ("prev_season_", "prior season (fully known pre-kickoff)"),
    ("_season_prior", "prior season (fully known pre-kickoff)"),
    ("career_year_flag", "prior season and earlier (fully known pre-kickoff)"),
    ("bayesian_prior_ppg", "prior data only, expanding mean (shift(1) applied)"),
    # Schedule / market / environment: legitimately known before kickoff of
    # the predicted week (Vegas lines close pre-game, schedule is fixed,
    # weather forecasts are pre-game estimates).
    ("implied_team_total", "known pre-kickoff (Vegas line)"),
    ("spread", "known pre-kickoff (Vegas line)"),
    ("sos_next_", "prediction week (schedule is fixed in advance)"),
    ("sos_rank_next_", "prediction week (schedule is fixed in advance)"),
    ("favorable_matchups_next_", "prediction week (schedule is fixed in advance)"),
    ("expected_games_next_", "prediction week (derived from prior injury history)"),
    # NOTE (2026-09-18): "pre-kickoff forecast" below is a misnomer carried
    # over from an earlier assumption -- game_weather is actually populated
    # by src/scrapers/weather_scraper.py's Open-Meteo HISTORICAL ARCHIVE API
    # (archive-api.open-meteo.com), i.e. observed weather fetched after the
    # game, not a pre-game forecast. This is still leakage-safe for training/
    # backtesting (weather is exogenous -- it isn't caused by the score), but
    # it means these columns will be NaN/imputed for a not-yet-played game in
    # any live serving path, since observed weather can't exist yet for a
    # game that hasn't happened. See the same note on the game-outcome
    # model's wind_mph/temp_f/precip_mm entries below.
    ("wind_speed_mph", "pre-kickoff (observed, from historical archive -- see NOTE above)"),
    ("is_dome", "static stadium attribute"),
    ("precipitation_flag", "pre-kickoff (observed, from historical archive -- see NOTE above)"),
    ("temperature_bucket", "pre-kickoff (observed, from historical archive -- see NOTE above)"),
    # Draft capital / combine / identity: fixed at draft time, static per player.
    ("is_rookie", "static player attribute"),
    ("rookie_draft_value", "fixed at draft time"),
    ("combine_score", "fixed at combine, static per player"),
    ("depth_chart_rank", "most recent depth chart snapshot, prior to prediction week"),
    # Plan B (src/models/team_hierarchical/, team_week_roster_slots): slot_rank
    # is derived entirely from depth_chart_rank (above) plus a lagged
    # snap_share tie-break (scripts/build_team_week_roster_slots.py) --
    # pregame-known by construction. A bare "slot" prefix is intentionally
    # NOT listed here: it would also match unrelated current-week columns
    # like slot_pct/slot_snaps (actual snap-alignment counts, not derived
    # from depth chart) as a substring. The exact column name "slot" is
    # handled separately via _EXACT_FEATURE_AVAILABILITY below.
    ("slot_rank", "derived from depth_chart_rank + lagged snap_share, pregame-known (see build_team_week_roster_slots.py)"),
    # Injury/status: enforced pre-kickoff via nfl_data_py's date_modified
    # timestamp vs. schedule kickoff time (InjuryDataLoader._load_kickoff_times
    # in src/data/external_data.py); post-kickoff reports are dropped before
    # feature construction. See GAPS.md §7.6.
    ("injury_score", "pre-kickoff (runtime-filtered in external_data.py)"),
    ("injury_prob_next_", "pre-kickoff (runtime-filtered in external_data.py)"),
    ("injury_risk_score_", "pre-kickoff (runtime-filtered in external_data.py)"),
    ("expected_missed_games_", "assumed week - 1 report (UNVERIFIED — see GAPS.md)"),
    ("availability_3yr", "prior seasons (fully known pre-kickoff)"),
    # Game-outcome model (src/models/game_outcome/): home-minus-away team-form
    # differences, joined at week - 1 and earlier with a runtime assertion in
    # features.py (mirrors the week - 1 discipline above, applied to a
    # game-level rather than player-level panel).
    ("home_minus_away_", "week - 1 and earlier (runtime-asserted in game_outcome/features.py)"),
    ("is_cold_start", "week - 1 and earlier (derived from prior-games-played count)"),
    ("game_week", "prediction week (schedule is fixed in advance)"),
    ("prior_season_win_pct", "prior season (fully known pre-kickoff)"),
    ("spread_line", "known pre-kickoff (Vegas line)"),
    ("rest_days", "prediction week (schedule is fixed in advance, no lag needed)"),
    ("total_line", "known pre-kickoff (Vegas line)"),
    # Multi-bookmaker market-odds features (2026-09-19, opt-in only -- see
    # src/models/game_outcome/market_odds.py): closing lines are the last
    # fetch strictly BEFORE each game's commence_time (in-game/postgame
    # fetches are dropped entirely before aggregation), so these are
    # pre-kickoff-known by construction, same availability class as
    # spread_line/total_line above. 2020+ only (game_odds table coverage).
    ("market_spread_", "pre-kickoff (game_odds closing line, strictly before commence_time, 2020+ only)"),
    ("market_total_", "pre-kickoff (game_odds closing line, strictly before commence_time, 2020+ only)"),
    ("market_moneyline_", "pre-kickoff (game_odds closing line, strictly before commence_time, 2020+ only)"),
    ("market_n_books_", "pre-kickoff (game_odds closing line, strictly before commence_time, 2020+ only)"),
    ("wind_mph", "pre-kickoff (observed, from historical archive -- see NOTE above)"),
    ("temp_f", "pre-kickoff (observed, from historical archive -- see NOTE above)"),
    ("precip_mm", "pre-kickoff (observed, from historical archive -- see NOTE above)"),
)

# Columns that must match exactly (not as a substring) to be classified.
# "slot" itself is pregame-known (see slot_rank note above), but must not be
# expressed as a FEATURE_AVAILABILITY substring pattern -- that would also
# match unrelated columns such as slot_pct/slot_snaps.
_EXACT_FEATURE_AVAILABILITY: dict[str, str] = {
    "slot": "derived from depth_chart_rank + lagged snap_share, pregame-known (see build_team_week_roster_slots.py)",
}


def audit_feature_availability(columns: Iterable[str]) -> List[str]:
    """Return columns not covered by is_leakage_feature() or FEATURE_AVAILABILITY.

    Existing feature columns should either be blocked outright (is_leakage_feature)
    or have a documented availability rule (FEATURE_AVAILABILITY). Anything left
    over is unclassified and should be reviewed before use as a model input —
    this does NOT mean it is leaking, only that its availability timing hasn't
    been audited yet.
    """
    unclassified: List[str] = []
    for col in columns:
        if not col:
            continue
        col_l = col.lower()
        if is_leakage_feature(col):
            continue
        if col_l in _EXACT_FEATURE_AVAILABILITY:
            continue
        if any(pattern in col_l for pattern, _rule in FEATURE_AVAILABILITY):
            continue
        unclassified.append(col)
    return unclassified
