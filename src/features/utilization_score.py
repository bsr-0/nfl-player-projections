"""
Utilization Score Calculator for NFL Fantasy Football.

The Utilization Score ranges from 0-100 and measures player opportunity/usage.
Higher scores correlate with better fantasy production.

Components follow Fantasy Life's method where the data allows: snap share,
rush share, route participation (dropback participation as a proxy), target
and air yards share, shares of team red zone and high-value opportunity, raw
carries and targets next to the shares, and a small fantasy points term. The
full list per position is UTILIZATION_COMPONENTS; docs/utilization_components.md
describes every column. The score is a weighted mean of the components that
are measured for a row, and utilization_score_roll4 is its rolling 4-game
mean. QB scoring is off by default (QB_UTILIZATION_ENABLED).

The 0-100 scale is not yet calibrated to expected PPG (audit finding 7), so
the PPG bands in get_expected_ppg_range are placeholders.
"""
import logging
import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple
from pathlib import Path
import json

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.settings import UTILIZATION_WEIGHTS
from src.utils.helpers import safe_divide

# "preserve" keeps an unknown snap share as NaN so the persisted imputation
# below can fill it and snap_share_pct_roll3_known can flag it. "zero" is the
# pre-2026-08-19 behaviour, retained for A/B and ablation reruns: it routes
# through safe_divide, which collapses unknown to 0.0 -- telling the model
# the player took 0% of snaps.
#
# DEFAULT IS "zero" because the pre-registered A/B REJECTED the alternative.
# With "preserve" plus position x era median imputation, the 1,518 rows with
# incomplete snap history got WORSE (+0.036 MAE, p=6.9e-04) while the 20,279
# complete rows improved -- the inverse of a genuine mechanism fix. Unknown-
# snap players are 55-65% of a known player's usage, so a median overstates
# them; the fabricated zero is wrong in principle but a closer predictive
# proxy for this particular missingness. See GAPS.md 2026-08-19.
#
# "preserve" is retained as working, tested infrastructure, not as a
# deprecated branch. Flip via set_snap_missingness_mode().
SNAP_MISSINGNESS_MODE = "zero"

# First season with any snap data at all: `snap_counts` starts here, and
# player_weekly_stats carries NULL (previously a fabricated 0.0) before it.
#
# This boundary is deliberately NOT governed by SNAP_MISSINGNESS_MODE, because
# the two kinds of missingness are different populations and the A/B above only
# settles one of them. For 2013+, a missing snap row is INFORMATIVE -- the
# player is a low-usage player, 55-65% of a known player's usage -- which is
# why the fabricated zero beat median imputation and why the mode stays "zero".
# Before 2013 the sensor simply did not exist, so missingness is STRUCTURAL and
# carries no signal about the player: zero understates every starter in seven
# seasons and a median invents a measurement for an era that has none. Those
# rows are held as NaN for LightGBM's missing-aware splits regardless of mode.
SNAP_DATA_START_SEASON = 2013


def set_snap_missingness_mode(mode: str) -> None:
    global SNAP_MISSINGNESS_MODE
    if mode not in ("zero", "preserve"):
        raise ValueError(f"mode must be 'zero' or 'preserve', got {mode!r}")
    SNAP_MISSINGNESS_MODE = mode


def snap_share_pct(snap_count, team_snaps):
    """Percentage of team snaps, honouring SNAP_MISSINGNESS_MODE.

    `safe_divide` returns its default (0.0) when either operand is NaN, which
    is the single upstream source of every fabricated zero in
    snap_share_pct_roll3_mean and snap_share_accel.
    """
    if SNAP_MISSINGNESS_MODE == "zero":
        return safe_divide(snap_count, team_snaps) * 100
    numerator = pd.to_numeric(snap_count, errors="coerce")
    denominator = pd.to_numeric(team_snaps, errors="coerce")
    return (numerator / denominator * 100).where(denominator > 0)

logger = logging.getLogger(__name__)


def _bounds_key_to_str(key: Tuple[str, str]) -> str:
    """Serialize (position, component) for JSON."""
    return f"{key[0]}|{key[1]}"


def _bounds_str_to_key(s: str) -> Tuple[str, str]:
    """Deserialize JSON key to (position, component)."""
    a, b = s.split("|", 1)
    return (a, b)


# --------------------------------------------------------------------------
# Snap-share imputation: a learned, train-only feature transformation.
#
# Deliberately mirrors the percentile-bounds lifecycle below (fit on train ->
# persist with train_seasons -> validate on load -> apply unchanged) rather
# than living inside ComponentPredictor. It is feature semantics, not model
# preprocessing: an inference path that bypasses the estimator must still get
# the same transformation.
#
# Kept as a SIBLING artifact (snap_imputation.json) rather than a section of
# the bounds file -- same contract, unrelated transformation, and it cannot
# invalidate the bounds artifact's own metadata check.
# --------------------------------------------------------------------------

SNAP_ROLL3_COL = "snap_share_pct_roll3_mean"
SNAP_KNOWN_COL = "snap_share_pct_roll3_known"
SNAP_IMPUTATION_FILENAME = "snap_imputation.json"

# Columns whose NaN means "unknown" rather than "zero", and which must
# therefore survive blanket fills. A zero here is a factual claim -- that the
# player took no snaps, or that his team ran no plays -- and both are
# distinguishable from missing data in the source table.
MISSINGNESS_PRESERVED_COLS = frozenset({
    "snap_count", "team_snaps", "snap_share", "snap_share_pct",
})

# Same argument, applied to team personnel usage: a NaN in team_pct_12_personnel
# means the personnel table has no row for that team-week, NOT that the team
# lined up in 12 personnel on 0% of snaps. Filling it zero is a factual claim
# the data does not support, and it propagates: the model-facing features are
# the roll3 means derived FROM these columns
# (team_pct_{11,12,21}_personnel_roll3_mean), so the fabricated zeros are
# averaged into two live features per position.
#
# Held behind PRESERVE_PERSONNEL_MISSINGNESS (default OFF) rather than switched
# on directly. Every prior result -- Phase 2 architecture selection, Phase 3
# windows, FINAL_CONFIG, the 11-fold walk-forward -- was produced with these
# filled, and flipping the default silently would invalidate all of it while
# blending the effect into the pending v34/v35 re-baseline. Turning it on is a
# config change, so it can run as its own attributable arm.
PERSONNEL_MISSINGNESS_COLS = frozenset({
    "team_pct_11_personnel", "team_pct_12_personnel",
    "team_pct_13_personnel", "team_pct_21_personnel",
})

# Columns joined from the PRIOR week, which therefore cannot exist in week 1.
#
# get_all_players_for_training joins team and opponent stats on
# `ts.week = pws.week - 1` to avoid leaking the current week's outcome. There is
# no week 0, so week 1 always yields NULL -- and the blanket fill below turned
# that into a measured zero for 100% of week-1 rows.
#
# Measured 2026-08-29: `opp_fpts_allowed` is a DIRECT causal feature for all
# four positions with a mid-season median of 21.6, and it read 0.0 for every
# week-1 row. That states the opponent allows zero fantasy points -- the best
# defence possible, identical for all 32 teams -- in precisely the week where
# form data is weakest and matchup should carry the most weight.
#
# The zero also propagates: it sits inside the 3-game rolling means for weeks
# 2-4, where 25-33% of team_pace_sec_per_play_roll3_mean rows came out below
# 20 s/play against a true p1 of 24.75.
#
# DEFAULT ON, unlike PERSONNEL_MISSINGNESS_COLS above. That set is gated off to
# stay comparable with earlier results, and 0% personnel usage is at least an
# arguable reading. Neither applies here: "allows 0.0 fantasy points" is a join
# miss with no defensible reading, and the results it would stay comparable with
# were already superseded by the label, horizon and backfill fixes of the same
# day. Set PRESERVE_PRIOR_WEEK_MISSINGNESS=0 to restore the old behaviour.
PRIOR_WEEK_JOIN_COLS = frozenset({
    "opp_fpts_allowed",
    "team_pace_sec_per_play",
    "team_neutral_pass_rate",
    "team_neutral_pass_rate_oe",
    "team_plays",
    # The SOURCE columns behind opp_fpts_allowed. It is assembled in
    # feature_engineering (`df.loc[mask, "opp_fpts_allowed"] = ...` per
    # position) from these four, so exempting only the assembled name left the
    # inputs to be zero-filled and the output was still 0 on 100% of week-1
    # rows. Verified: straight out of SQL these are 100% NaN at week 1, so the
    # zeros were entirely the blanket fill's doing.
    #
    # This is the scoping trap in this codebase: a column can feed a causal
    # feature under a DIFFERENT NAME, so checking CAUSAL_FEATURES membership by
    # name (or by `<name>_*` prefix) misses it. Same shape as the
    # team_pct_12_personnel -> ..._roll3_mean case already recorded above.
    "fantasy_points_allowed_qb",
    "fantasy_points_allowed_rb",
    "fantasy_points_allowed_wr",
    "fantasy_points_allowed_te",
})


def missingness_preserved_cols() -> frozenset:
    """Columns exempt from the blanket numeric fill, resolved at CALL time.

    Read live rather than captured at import: GAPS.md 7.7/7.8 records that
    monkeypatching module-level constants in this codebase is unreliable, so a
    module-level union would make the toggle untestable and easy to mis-set.
    """
    from config.settings import (
        PRESERVE_PERSONNEL_MISSINGNESS,
        PRESERVE_PRIOR_WEEK_MISSINGNESS,
    )

    out = MISSINGNESS_PRESERVED_COLS
    if PRESERVE_PERSONNEL_MISSINGNESS:
        out = out | PERSONNEL_MISSINGNESS_COLS
    if PRESERVE_PRIOR_WEEK_MISSINGNESS:
        out = out | PRIOR_WEEK_JOIN_COLS
    return out

# Fallback keys, used when a fold's training data has no rows for a given
# position/era combination.
_ALL_ERAS = "all"
_GLOBAL = "__global__"


def snap_era(seasons) -> "pd.Series":
    """The snap-data regime boundary, not arbitrary year buckets.

    Pre-2018 is the era whose snap coverage was reconstructed from the PFR
    feed and therefore carries most of the residual missingness.
    """
    return pd.Series(
        np.where(pd.to_numeric(seasons, errors="coerce") < 2018, "pre2018", "post2018"),
        index=getattr(seasons, "index", None),
    )


def fit_snap_imputation(train_df: pd.DataFrame) -> Dict[Tuple[str, str], float]:
    """Position x era medians of the rolling snap feature, from TRAIN rows only.

    Also stores per-position and global fallbacks so a fold whose training
    data lacks an era still resolves to a real number rather than silently
    reintroducing a zero.
    """
    values: Dict[Tuple[str, str], float] = {}
    if train_df.empty or SNAP_ROLL3_COL not in train_df.columns:
        return values

    df = train_df[[c for c in ("position", "season", SNAP_ROLL3_COL)
                   if c in train_df.columns]].copy()
    df["_v"] = pd.to_numeric(df[SNAP_ROLL3_COL], errors="coerce")
    df = df.dropna(subset=["_v"])
    if df.empty:
        return values

    if "season" in df.columns:
        df["_era"] = snap_era(df["season"]).values
    else:
        df["_era"] = _ALL_ERAS

    if "position" in df.columns:
        for (pos, era), grp in df.groupby(["position", "_era"]):
            values[(str(pos), str(era))] = float(grp["_v"].median())
        for pos, grp in df.groupby("position"):
            values[(str(pos), _ALL_ERAS)] = float(grp["_v"].median())

    # Global-per-era as well as global-overall, so era granularity survives
    # even on a frame carrying no position column.
    for era, grp in df.groupby("_era"):
        values[(_GLOBAL, str(era))] = float(grp["_v"].median())
    values[(_GLOBAL, _ALL_ERAS)] = float(df["_v"].median())
    return values


def save_snap_imputation(values: Dict[Tuple[str, str], float], path: Path,
                         metadata: Optional[Dict] = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = {_bounds_key_to_str(k): float(v) for k, v in values.items()}
    if metadata:
        out["__meta__"] = metadata
    with open(path, "w") as f:
        json.dump(out, f, indent=2)


def load_snap_imputation(path: Path, return_meta: bool = False):
    path = Path(path)
    if not path.exists():
        return ({}, {}) if return_meta else {}
    with open(path) as f:
        raw = json.load(f)
    meta = raw.get("__meta__", {}) if isinstance(raw, dict) else {}
    values = {_bounds_str_to_key(k): float(v)
              for k, v in raw.items() if k != "__meta__"}
    return (values, meta) if return_meta else values


def validate_snap_imputation_meta(metadata: Dict,
                                  expected_train_seasons: Optional[list]) -> bool:
    """Same contract as validate_percentile_bounds_meta: an artifact fitted on
    different seasons than the current training set must be refused."""
    if not expected_train_seasons:
        return True
    if not metadata:
        return False
    seasons = metadata.get("train_seasons")
    if not isinstance(seasons, list) or not seasons:
        return False
    return set(seasons) == set(expected_train_seasons)


def apply_snap_imputation(df: pd.DataFrame,
                          values: Dict[Tuple[str, str], float]) -> pd.DataFrame:
    """Fill unknown rolling snap shares from PERSISTED values.

    Never computes a statistic from `df` -- that is the whole point. Passing
    an empty mapping leaves the frame untouched, so a missing artifact fails
    visibly upstream instead of quietly imputing from the inference
    population.
    """
    if df.empty or not values or SNAP_ROLL3_COL not in df.columns:
        return df

    df = df.copy()
    current = pd.to_numeric(df[SNAP_ROLL3_COL], errors="coerce")
    if current.notna().all():
        return df

    # Pre-2013 rows are exempt: there is no snap measurement for that era, so
    # filling them from a position x era median invents one -- and `snap_era`
    # splits at 2018, so the "pre2018" bucket would blend real 2013-2017
    # behaviour into seasons that have none. Left NaN for the model to split on.
    if "season" in df.columns:
        pre_snap_era = pd.to_numeric(df["season"], errors="coerce") < SNAP_DATA_START_SEASON
    else:
        pre_snap_era = pd.Series(False, index=df.index)

    era = (snap_era(df["season"]) if "season" in df.columns
           else pd.Series(_ALL_ERAS, index=df.index))
    era.index = df.index
    position = (df["position"].astype(str) if "position" in df.columns
                else pd.Series(_GLOBAL, index=df.index))

    # Fallback chain, most specific first: position+era -> position -> era ->
    # global. Each step widens the population rather than jumping straight to
    # a single number.
    global_default = values.get((_GLOBAL, _ALL_ERAS))
    fill = [
        values.get(
            (p, e),
            values.get(
                (p, _ALL_ERAS),
                values.get((_GLOBAL, e), global_default),
            ),
        )
        for p, e in zip(position, era)
    ]
    filled = current.fillna(pd.Series(fill, index=df.index))
    df[SNAP_ROLL3_COL] = filled.where(~pre_snap_era, current)
    return df


class StaleUtilizationBoundsError(ValueError):
    """Persisted bounds were fit on a different component definition."""


def save_percentile_bounds(
    position_percentiles: Dict[Tuple[str, str], Tuple[float, float]],
    path: Path,
    metadata: Optional[Dict] = None,
) -> None:
    """Persist percentile bounds (train-only) for use at test/serve.

    Keys (position, col) -> (lo, hi). Optional metadata (e.g., train seasons)
    is stored under "__meta__" for leakage auditing. The current
    component_schema_hash() is always written there too, so a later change to
    what a component column means invalidates the file instead of silently
    rescaling the new values with the old ranges.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = {_bounds_key_to_str(k): list(v) for k, v in position_percentiles.items()}
    meta = dict(metadata or {})
    meta["component_schema"] = component_schema_hash()
    out["__meta__"] = meta
    with open(path, "w") as f:
        json.dump(out, f, indent=2)


def load_percentile_bounds(path: Path, return_meta: bool = False,
                           require_current_schema: bool = True):
    """Load percentile bounds from file.

    Returns dict (position, col) -> (lo, hi). If return_meta=True, returns
    (bounds, metadata).

    Raises StaleUtilizationBoundsError when the file's component_schema is
    missing or differs from component_schema_hash(): the column names can be
    the same while their meaning changed (RB redzone_share_pct used to be
    touchdowns x 10, bounded [0, 20]; the opportunity share reaches 100), and
    validate_percentile_bounds_meta only ever compared seasons. Retrain to
    refit. require_current_schema=False reads the file anyway, for audits.
    """
    path = Path(path)
    if not path.exists():
        return ({}, {}) if return_meta else {}
    with open(path) as f:
        raw = json.load(f)
    meta = raw.get("__meta__", {}) if isinstance(raw, dict) else {}
    if require_current_schema and meta.get("component_schema") != component_schema_hash():
        raise StaleUtilizationBoundsError(
            f"{path} was fit on utilization component schema "
            f"{meta.get('component_schema')!r}, current is {component_schema_hash()!r}. "
            "The component definitions changed; retrain to refit the bounds "
            "before scoring with them."
        )
    bounds = {
        _bounds_str_to_key(k): (float(v[0]), float(v[1]))
        for k, v in raw.items()
        if k != "__meta__"
    }
    return (bounds, meta) if return_meta else bounds


def validate_percentile_bounds_meta(metadata: Dict, expected_train_seasons: Optional[list]) -> bool:
    """Validate bounds metadata against expected training seasons and the
    current component schema."""
    if metadata and metadata.get("component_schema") not in (None, component_schema_hash()):
        return False
    if not expected_train_seasons:
        return True
    if not metadata:
        return False
    if metadata.get("component_schema") != component_schema_hash():
        return False
    seasons = metadata.get("train_seasons")
    if not isinstance(seasons, list) or not seasons:
        return False
    return set(seasons) == set(expected_train_seasons)


# ---------------------------------------------------------------------------
# Score components
# ---------------------------------------------------------------------------
# One registry drives the calculator, compute_raw_utilization_score and
# recalculate_utilization_with_weights, and is what the weight optimizer
# should read (docs/utilization_components.md lists every column).
#
# Each entry: (weight key, raw component column, normalized column).
# Raw columns are shares in [0, 100] unless the name says volume/term.
UTILIZATION_COMPONENTS = {
    "RB": (
        ("snap_share", "snap_share_pct", "snap_share_norm"),
        ("rush_share", "rush_share_pct", "rush_share_norm"),
        ("target_share", "target_share_pct", "target_share_norm"),
        ("redzone_share", "redzone_share_pct", "redzone_share_norm"),
        ("touch_share", "touch_share_pct", "touch_share_norm"),
        ("high_value_touch", "high_value_touch_share_pct", "high_value_touch_norm"),
        ("goal_line_share", "goal_line_share_pct", "goal_line_share_norm"),
        ("carry_volume", "carry_volume", "carry_volume_norm"),
        ("target_volume", "target_volume", "target_volume_norm"),
        ("fantasy_points", "fantasy_points_term", "fantasy_points_norm"),
    ),
    "WR": (
        ("target_share", "target_share_pct", "target_share_norm"),
        ("air_yards_share", "air_yards_share_pct", "air_yards_norm"),
        ("snap_share", "snap_share_pct", "snap_share_norm"),
        ("redzone_targets", "redzone_targets_pct", "redzone_targets_norm"),
        ("route_participation", "route_participation_pct", "route_part_norm"),
        ("high_value_touch", "high_value_touch_share_pct", "high_value_touch_norm"),
        ("target_volume", "target_volume", "target_volume_norm"),
        ("fantasy_points", "fantasy_points_term", "fantasy_points_norm"),
    ),
    "TE": (
        ("target_share", "target_share_pct", "target_share_norm"),
        ("snap_share", "snap_share_pct", "snap_share_norm"),
        ("redzone_targets", "redzone_targets_pct", "redzone_targets_norm"),
        ("air_yards_share", "air_yards_share_pct", "air_yards_norm"),
        ("route_participation", "route_participation_pct", "route_part_norm"),
        ("high_value_touch", "high_value_touch_share_pct", "high_value_touch_norm"),
        ("target_volume", "target_volume", "target_volume_norm"),
        ("fantasy_points", "fantasy_points_term", "fantasy_points_norm"),
    ),
    # Legacy QB score, computed only when QB_UTILIZATION_ENABLED (see there).
    "QB": (
        ("dropback_rate", "dropback_rate_pct", "dropback_norm"),
        ("rush_attempt_share", "rush_share_pct", "rush_share_norm"),
        ("redzone_opportunity", "redzone_opp_pct", "redzone_opp_norm"),
        ("play_volume", "play_volume_pct", "play_volume_norm"),
    ),
}

# Weights for components that config.settings.UTILIZATION_WEIGHTS (and the
# fitted data/models/utilization_weights.json) predate. A key present in the
# supplied weights always wins. Fantasy Life blends raw volume with the shares
# and gives fantasy PPG "some weight" without publishing numbers, so these are
# small placeholders for the optimizer to refit, not fitted values.
# goal_line_share is exposed for fitting but carries no default weight: the RB
# red zone share already counts inside-10 carries.
#
# high_value_touch defaults to 0: on 2024 and 2023 player-weeks it lowered
# stability and next-week fit at every position, and for RBs it is mostly
# target share again (correlation 0.89). The column is still produced for the
# optimizer to pick up if a fit wants it.
DEFAULT_COMPONENT_WEIGHTS = {
    "RB": {"goal_line_share": 0.0, "carry_volume": 0.05, "target_volume": 0.05,
           "fantasy_points": 0.05, "high_value_touch": 0.0},
    "WR": {"route_participation": 0.05, "target_volume": 0.05, "fantasy_points": 0.05,
           "high_value_touch": 0.0},
    "TE": {"route_participation": 0.05, "target_volume": 0.05, "fantasy_points": 0.05,
           "high_value_touch": 0.0},
    "QB": {},
}

# Raw components on a 0-100 share scale. compute_raw_utilization_score (the
# source of the target_util_* labels) uses only these: raw counts and the
# week's fantasy points are on other scales, and points in the label would
# make the "utilization" target partly a points target.
SHARE_COMPONENT_KEYS = frozenset({
    "snap_share", "rush_share", "target_share", "redzone_share", "touch_share",
    "high_value_touch", "goal_line_share", "air_yards_share", "redzone_targets",
    "route_participation", "dropback_rate", "rush_attempt_share",
    "redzone_opportunity", "play_volume",
})

# First season a component's input exists. Play-by-play offense_players (the
# route proxy's source) starts in 2016, so earlier rows score without a route
# term; fit_percentile_bounds ignores them for that column, and
# utilization_component_coverage shows how much weight a row was scored on.
COMPONENT_FIRST_SEASON = {"route_participation_pct": 2016}

# Bump when a component's DEFINITION changes without its column name
# changing (this is what the persisted bounds are checked against).
COMPONENT_SCHEMA_VERSION = "2027-01-01-components-v2"


def component_schema_hash() -> str:
    """Short hash of the component registry and its definition version."""
    import hashlib
    payload = json.dumps({"version": COMPONENT_SCHEMA_VERSION,
                          "components": {p: [list(c) for c in comps]
                                         for p, comps in sorted(UTILIZATION_COMPONENTS.items())}},
                         sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]

# Fantasy Life publishes no QB score: nothing it tested beat fantasy PPG.
# The legacy QB score here (rushes / (rushes + 5), plays / 50, TDs x 12) has
# no better basis. On 2024 player-weeks it edged PPG for next-week points
# (R^2 0.145 vs 0.127) and lost to it over four games (0.067 vs 0.083), so it
# is off by default. QB rows are still returned, with a NaN score. A
# dropbacks + designed-rush-share replacement needs scramble flags, which no
# cached player-week file carries.
QB_UTILIZATION_ENABLED = False


def component_columns(position: str) -> list:
    """Raw component columns for a position, in registry order."""
    return [pct for _, pct, _ in UTILIZATION_COMPONENTS.get(position, ())]


def _team_share_pct(player: pd.Series, team: pd.Series) -> pd.Series:
    """player / team * 100 in [0, 100]; NaN where the team total is missing
    or zero (a team with no red zone trips has no red zone share to measure,
    which is different from a player who measured 0%)."""
    player = pd.to_numeric(player, errors="coerce")
    team = pd.to_numeric(team, errors="coerce")
    return (player / team.where(team > 0) * 100).clip(0, 100)


_PARTICIPATION_READ_WARNED: set = set()
_NO_PARTICIPATION_WARNED = False


def attach_pass_play_participation(df: pd.DataFrame, raw_dir: Optional[Path] = None) -> pd.DataFrame:
    """Attach same-week `player_pass_plays` / `team_pass_plays` from the
    cached data/raw/pbp_participation_{season}.parquet files.

    Those files are built by pbp_stats_aggregator.get_pass_play_participation_from_pbp
    from play-by-play `offense_players` on dropback plays. Only the cache is
    read here: a missing or unreadable file leaves the columns NaN and the
    route component drops out of the score for those rows. No-op when the
    columns are already present or the frame has no player/season/week keys.
    """
    keys = ["player_id", "season", "week"]
    if ("player_pass_plays" in df.columns and "team_pass_plays" in df.columns) \
            or any(k not in df.columns for k in keys) or df.empty:
        return df
    if raw_dir is None:
        try:
            from config.settings import RAW_DATA_DIR as raw_dir
        except Exception:
            return df
    parts = []
    for season in pd.unique(df["season"].dropna()):
        path = Path(raw_dir) / f"pbp_participation_{int(season)}.parquet"
        if not path.exists():
            continue
        try:
            part = pd.read_parquet(path, columns=keys + ["player_pass_plays", "team_pass_plays"])
        except Exception as e:  # pyarrow missing, corrupt cache, ...
            if str(path) not in _PARTICIPATION_READ_WARNED:
                _PARTICIPATION_READ_WARNED.add(str(path))
                logger.warning("Route proxy: could not read %s (%s); route "
                               "participation is NaN for that season.", path, e)
            continue
        parts.append(part)
    if not parts:
        return df
    part = pd.concat(parts, ignore_index=True)
    # A player traded mid-week never appears twice, but a duplicate key would
    # fan out the merge; collapse defensively.
    part = part.groupby(keys, as_index=False)[["player_pass_plays", "team_pass_plays"]].sum()
    part["player_id"] = part["player_id"].astype(str)
    out = df.copy()
    out["_pid_str"] = out["player_id"].astype(str)
    out = out.merge(part.rename(columns={"player_id": "_pid_str"}),
                    on=["_pid_str", "season", "week"], how="left")
    return out.drop(columns="_pid_str")


class UtilizationScoreCalculator:
    """Calculate Utilization Scores for NFL players by position."""

    def __init__(self, weights: Optional[Dict] = None,
                 position_percentiles: Optional[Dict[Tuple[str, str], Tuple[float, float]]] = None,
                 include_qb: Optional[bool] = None,
                 attach_participation: bool = False,
                 require_participation: bool = True):
        """
        attach_participation: read data/raw/pbp_participation_* inside the
            calculator (attach_pass_play_participation). Off by default:
            whether a parquet engine is installed should not change a score,
            so participation comes from the caller's frame
            (get_all_players_for_training joins it as
            sameweek_player_pass_plays / sameweek_team_pass_plays).
        require_participation: raise when the frame has participation
            columns but a whole season from 2016 on has no value for any
            WR/TE row (see _check_participation).
        """
        self.weights = weights if weights is not None else UTILIZATION_WEIGHTS
        self.position_percentiles = dict(position_percentiles) if position_percentiles is not None else {}
        self.include_qb = QB_UTILIZATION_ENABLED if include_qb is None else bool(include_qb)
        self.attach_participation = attach_participation
        self.require_participation = require_participation

    def calculate_all_scores(self, player_df: pd.DataFrame,
                             team_df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate utilization scores for all players.

        Args:
            player_df: DataFrame with player weekly stats
            team_df: DataFrame with team weekly stats

        Returns:
            DataFrame with utilization scores added
        """
        # Handle empty DataFrame
        if player_df.empty or "position" not in player_df.columns:
            return player_df

        if self.attach_participation:
            player_df = attach_pass_play_participation(player_df)

        # Merge player and team data
        merged = self._merge_player_team_data(player_df, team_df)

        # Team-share inputs used by several positions (red zone, high-value
        # touches, routes, raw volume).
        merged = self._add_opportunity_shares(merged)
        if self.require_participation:
            self._check_participation(merged)

        # Calculate position-specific utilization scores
        result_dfs = []

        for position in ["QB", "RB", "WR", "TE"]:
            pos_df = merged[merged["position"] == position].copy()
            if len(pos_df) == 0:
                continue

            if position == "RB":
                pos_df = self._calculate_rb_utilization(pos_df)
            elif position == "WR":
                pos_df = self._calculate_wr_utilization(pos_df)
            elif position == "TE":
                pos_df = self._calculate_te_utilization(pos_df)
            elif position == "QB":
                if self.include_qb:
                    pos_df = self._calculate_qb_utilization(pos_df)
                else:
                    pos_df["utilization_score"] = np.nan

            result_dfs.append(pos_df)

        if not result_dfs:
            return player_df

        # Filter out empty DataFrames and ensure consistent dtypes before concat
        result_dfs = [df for df in result_dfs if not df.empty and len(df) > 0]

        if not result_dfs:
            return player_df

        # Concatenate with explicit handling to avoid FutureWarning
        result = pd.concat(result_dfs, ignore_index=True, sort=False)

        result = self._add_rolling_score_and_flags(result)

        # Add _missing indicators for rolling/lag columns before filling
        rolling_lag_cols = [c for c in result.columns
                            if ('_rolling_' in c or '_lag_' in c
                                or c in ('rolling_volatility', 'rolling_consistency'))
                            and result[c].dtype.kind in 'fc']
        for col in rolling_lag_cols:
            result[f'{col}_missing'] = result[col].isna().astype(np.int8)

        # Fill remaining NaN in numeric columns, EXCEPT those whose NaN
        # carries meaning:
        # - missingness_preserved_cols(): this method runs before feature
        #   engineering builds snap_share_pct_roll3_mean, so zeroing
        #   snap_share_pct here would erase the missingness before the
        #   rolling feature and its `known` indicator are derived from it
        #   (tests/test_snap_missingness_end_to_end.py).
        # - the score's own components and the score: a share with no team
        #   denominator, a route rate with no participation data or a QB with
        #   the QB score off is unmeasured, not 0%. Zero-filling them turned
        #   missing data into a measured zero (audit finding 13).
        preserved = missingness_preserved_cols() | score_output_cols()
        numeric_cols = [c for c in result.select_dtypes(include=[np.number]).columns
                        if c not in preserved]
        result[numeric_cols] = result[numeric_cols].fillna(0)

        return result

    def _add_opportunity_shares(self, df: pd.DataFrame) -> pd.DataFrame:
        """Shares of same-week team opportunity, in [0, 100], plus raw volume.

        Replaces the touchdown-based red zone proxies (TDs x 10 / 12 / 15 / 20
        and redzone_targets / 3) and the per-touch high_value_touch_rate
        (audit findings 5, 9, 10):

        - redzone_target_share_pct: red zone targets / team red zone targets
        - inside10_carry_share_pct: carries inside the 10 / team's
        - goal_line_share_pct: goal-line touches / team goal-line touches
        - high_value_touch_share_pct: share of team high-value touches.
          RB: targets + inside-10 carries. WR/TE: red zone targets + targets
          of 15+ air yards.
        - route_participation_pct: see _route_participation_pct.
        - target_volume / carry_volume: raw weekly counts, normalized like the
          other components (Fantasy Life blends raw volume with shares).
        - fantasy_points_term: the week's fantasy points, Fantasy Life's small
          "offensive environment" term.

        A share is NaN, not 0, when its inputs or its team total are missing.
        """
        if df.empty:
            return df
        df = df.copy()
        nan = pd.Series(np.nan, index=df.index)

        def col(name, fill=True):
            # A count column that exists but is NaN for a row means the
            # player had none of it that week (the team totals already skip
            # NaN); a column that does not exist at all stays NaN, so its
            # share is unmeasured rather than 0.
            if name not in df.columns:
                return nan
            v = pd.to_numeric(df[name], errors="coerce")
            return v.fillna(0.0) if fill else v

        rzt, i10, glt, t15 = (col("redzone_targets"), col("rush_inside_10"),
                              col("goal_line_touches"), col("targets_15_plus"))
        tm_rzt = col("sameweek_team_redzone_targets", fill=False)
        tm_i10 = col("sameweek_team_rush_inside_10", fill=False)
        tm_glt = col("sameweek_team_goal_line_touches", fill=False)
        tm_t15 = col("sameweek_team_targets_15_plus", fill=False)
        targets, tm_targets = col("targets"), col("sameweek_team_targets", fill=False)

        df["redzone_target_share_pct"] = _team_share_pct(rzt, tm_rzt)
        df["inside10_carry_share_pct"] = _team_share_pct(i10, tm_i10)
        df["goal_line_share_pct"] = _team_share_pct(glt, tm_glt)

        pos = df["position"] if "position" in df.columns else pd.Series("", index=df.index)
        rb_hvt = _team_share_pct(targets + i10, tm_targets + tm_i10)
        rec_hvt = _team_share_pct(rzt + t15, tm_rzt + tm_t15)
        df["high_value_touch_share_pct"] = np.where(pos == "RB", rb_hvt, rec_hvt)
        df.loc[~pos.isin(["RB", "WR", "TE"]), "high_value_touch_share_pct"] = np.nan

        df["route_participation_pct"] = self._route_participation_pct(df)

        df["target_volume"] = targets
        df["carry_volume"] = col("rushing_attempts")
        df["fantasy_points_term"] = col("fantasy_points", fill=False)
        return df

    _ROUTE_SOURCE_COLS = ("routes_run", "sameweek_player_pass_plays", "player_pass_plays",
                          "pass_play_participation_pct", "pbp_pass_play_participation_pct")

    @classmethod
    def _check_participation(cls, df: pd.DataFrame) -> None:
        """Refuse a season that should have route data but has none.

        When the frame carries a participation column (the training/serving
        query always does), a whole season of WR/TE rows from 2016 on with no
        value means the pbp_pass_participation table is missing that season.
        Scoring anyway would quietly drop the route term and rebalance the
        weights, so the same player-week would score differently once the
        table is refreshed: raise instead. A single player missing from the
        table is fine (his route term is NaN).

        A frame with no participation column at all (ad-hoc frames, unit
        tests) is scored without the route term, with one warning per process
        and utilization_component_coverage below 1 on those rows.
        """
        if "season" not in df.columns or "position" not in df.columns:
            return
        first = COMPONENT_FIRST_SEASON["route_participation_pct"]
        rec = df[df["position"].isin(["WR", "TE"])
                 & (pd.to_numeric(df["season"], errors="coerce") >= first)]
        if rec.empty:
            return
        if not any(c in df.columns for c in cls._ROUTE_SOURCE_COLS):
            global _NO_PARTICIPATION_WARNED
            if not _NO_PARTICIPATION_WARNED:
                _NO_PARTICIPATION_WARNED = True
                logger.warning(
                    "Utilization score: frame has no pass-play participation columns; "
                    "WR/TE rows from %d on are scored without route participation "
                    "(get_all_players_for_training supplies them).", first)
            return
        have = rec["route_participation_pct"].notna().groupby(rec["season"]).any()
        missing = sorted(int(x) for x in have.index[~have])
        if missing:
            raise ValueError(
                f"No pass-play participation for any WR/TE row in season(s) {missing}. "
                "The pbp_pass_participation table is probably missing those seasons; "
                "refresh it with scripts/refresh_participation.py, or build the "
                "calculator with require_participation=False to score without a "
                "route term."
            )

    @staticmethod
    def _route_participation_pct(df: pd.DataFrame) -> pd.Series:
        """Route participation proxy, in [0, 100], for the same week.

        Preference order:
          1. routes_run / team_routes (true routes; no loader fills these yet)
          2. sameweek_player_pass_plays / sameweek_team_pass_plays (joined by
             get_all_players_for_training from pbp_pass_participation), or
             player_pass_plays / team_pass_plays (attach_pass_play_participation):
             dropbacks the player was on the field for. Play-by-play cannot separate a
             route from a pass-block on plays without a target, so for TEs
             this is an upper bound on routes.
          3. pass_play_participation_pct / pbp_pass_play_participation_pct
             (the same rate as a 0-1 fraction).
        Otherwise NaN. The old fallback, snap share x 0.8, invented a route
        rate that topped out at exactly 80 (audit finding 8); the old use of
        the prior-three-week roll mixed earlier weeks into a same-week score.
        """
        nan = pd.Series(np.nan, index=df.index)
        out = nan.copy()
        if "routes_run" in df.columns and "team_routes" in df.columns:
            out = _team_share_pct(df["routes_run"], df["team_routes"])
        for p_col, t_col in (("sameweek_player_pass_plays", "sameweek_team_pass_plays"),
                             ("player_pass_plays", "team_pass_plays")):
            if p_col in df.columns and t_col in df.columns:
                out = out.fillna(_team_share_pct(df[p_col], df[t_col]))
        for frac_col in ("pass_play_participation_pct", "pbp_pass_play_participation_pct"):
            if frac_col in df.columns:
                out = out.fillna((pd.to_numeric(df[frac_col], errors="coerce") * 100).clip(0, 100))
        return out

    def _merge_player_team_data(self, player_df: pd.DataFrame,
                                 team_df: pd.DataFrame) -> pd.DataFrame:
        """Merge player stats with team totals for share calculations."""
        # Ensure we have the necessary team columns
        team_cols = ["team", "season", "week", "pass_attempts", "rush_attempts",
                     "total_plays", "redzone_attempts"]

        available_cols = [c for c in team_cols if c in team_df.columns]

        if len(available_cols) < 3:
            # If team data is minimal, calculate from player data
            return self._calculate_team_totals_from_players(player_df)

        merged = player_df.merge(
            team_df[available_cols],
            on=["team", "season", "week"],
            how="left",
            suffixes=("", "_team")
        )

        # team_stats carries no targets, receptions or air yards, so the share
        # denominators must still be built here. Returning straight after the
        # merge (the old behaviour) left team_targets absent, and every share
        # formula's `df.get("team_targets", targets)` fallback then divided each
        # player's count by their own: target share was exactly 100% for every player
        # with a target in the stored utilization_scores table, which
        # nfl_data_loader and scripts/repopulate_utilization.py populate
        # through this path and preseason_features.py reads.
        return self._calculate_team_totals_from_players(merged)

    # Same-week team denominators for the share components. Each entry:
    # (player column, output column, aggregation used when the SQL column is
    # absent).
    #
    # Named `sameweek_` on purpose. These are THIS-WEEK team outcomes: right
    # for describing the week the score describes (every model feature built
    # from the score applies shift(1) first), but a leak if one ever reached a
    # model as a raw input. The prefix is hard-blocked in
    # src/utils/leakage.is_leakage_feature, and it deliberately does NOT start
    # with `team_rush_attempts` / `team_plays`, which FEATURE_AVAILABILITY
    # classifies as week - 1.
    #
    # get_all_players_for_training emits all eight (plus sameweek_team_plays)
    # as sums over the whole player_weekly_stats team-week; the frame sum is
    # only the fallback for frames built elsewhere, and under-counts when the
    # frame is filtered.
    SAMEWEEK_TEAM_TOTALS = (
        ("targets", "sameweek_team_targets", "sum"),
        ("receptions", "sameweek_team_receptions", "sum"),
        ("rushing_attempts", "sameweek_team_rush_attempts", "sum"),
        ("air_yards", "sameweek_team_air_yards", "sum"),
        ("redzone_targets", "sameweek_team_redzone_targets", "sum"),
        ("rush_inside_10", "sameweek_team_rush_inside_10", "sum"),
        ("goal_line_touches", "sameweek_team_goal_line_touches", "sum"),
        ("targets_15_plus", "sameweek_team_targets_15_plus", "sum"),
    )

    def _calculate_team_totals_from_players(self, df: pd.DataFrame) -> pd.DataFrame:
        """Attach same-week team totals used as share denominators.

        Preference order for each total:
          1. the `sameweek_team_*` column already on `df` -- emitted by
             DatabaseManager.get_all_players_for_training() as a sum over ALL
             of player_weekly_stats for that team-week, so it is immune to
             whatever filtering (min_games, eligibility, position scoping) the
             frame went through;
          2. otherwise a groupby-sum over the rows in `df` (correct when `df`
             is the full roster, an under-count when it is a filtered subset).
        Where the SQL value is NULL for a row, the frame sum fills it.

        Why not `team_rush_attempts` / `team_plays`: those come from the
        `ts.week = pws.week - 1` team_stats join -- the PRIOR week's team
        totals, which is right for model features and wrong for a same-week
        share. Dividing this week's carries by last week's team carries put
        RB rush share above 100% (cached data reached 385%) and at exactly 0
        for every week-1 and post-bye row, where the prior-week join is NULL.
        They are left untouched for the features that use them.

        team_snaps is still preserved when present and otherwise rebuilt with
        max() rather than sum(): a snap is one play shared by ~11 players, so
        summing snap_count would N-count it (GAPS.md, 2026-08-08).

        `team_targets` / `team_receptions` are kept as aliases of the
        same-week totals for existing consumers (utilization.py WOPR, the
        dashboard script). `sameweek_team_plays` = team pass attempts + team
        rush attempts for the same week, the QB dropback-rate denominator.
        """
        group_cols = [c for c in ["team", "season", "week"] if c in df.columns]
        df = df.copy()

        if not group_cols:
            # No grouping possible -- leave the denominators NaN so that
            # downstream share calculations produce NaN rather than the
            # misleading 100% share that results from team == individual.
            import warnings
            warnings.warn(
                "Cannot compute team totals: missing team/season/week columns. "
                "Share-based utilization components will be NaN."
            )
            for _, out_col, _ in self.SAMEWEEK_TEAM_TOTALS:
                if out_col not in df.columns:
                    df[out_col] = np.nan
            for col in ["team_targets", "team_receptions", "sameweek_team_plays", "team_snaps"]:
                if col not in df.columns:
                    df[col] = np.nan
            return df

        grouped = df.groupby(group_cols, sort=False)
        for src_col, out_col, agg in self.SAMEWEEK_TEAM_TOTALS:
            if src_col not in df.columns:
                if out_col not in df.columns:
                    df[out_col] = np.nan
                continue
            frame_total = grouped[src_col].transform(agg)
            if out_col in df.columns:
                df[out_col] = pd.to_numeric(df[out_col], errors="coerce").fillna(frame_total)
            else:
                df[out_col] = frame_total

        df["team_targets"] = df["sameweek_team_targets"]
        df["team_receptions"] = df["sameweek_team_receptions"]

        if "sameweek_team_plays" in df.columns:
            sql_plays = pd.to_numeric(df["sameweek_team_plays"], errors="coerce")
        else:
            sql_plays = pd.Series(np.nan, index=df.index)
        if "passing_attempts" in df.columns:
            frame_pass = grouped["passing_attempts"].transform("sum")
        else:
            frame_pass = pd.Series(0.0, index=df.index)
        df["sameweek_team_plays"] = sql_plays.fillna(
            frame_pass + df["sameweek_team_rush_attempts"].fillna(0)
        )

        # team_snaps: preserve the true team-level value when present.
        if "team_snaps" not in df.columns and "snap_count" in df.columns:
            df["team_snaps"] = grouped["snap_count"].transform("max")

        return df

    @staticmethod
    def _air_yards_share_pct(df: pd.DataFrame) -> pd.Series:
        """Player air yards as a % of same-week team air yards, in [0, 100].

        There used to be no team air yards column at all, so the formula fell
        back to `air_yards / air_yards`: 98% of 2024 WR rows read exactly 100%.
        Negative air yards (screens behind the line) can push a raw share
        outside [0, 100] or make the team total non-positive; those rows are
        clipped, and a non-positive team total yields 0.
        """
        player = pd.to_numeric(df["air_yards"], errors="coerce")
        team = pd.to_numeric(
            df.get("sameweek_team_air_yards", pd.Series(np.nan, index=df.index)),
            errors="coerce",
        )
        share = (player / team.where(team > 0) * 100).clip(0, 100)
        return share.fillna(0.0)

    def _resolve_weights(self, position: str) -> Dict[str, float]:
        """Supplied weights, with DEFAULT_COMPONENT_WEIGHTS for keys they lack."""
        supplied = dict(self.weights.get(position, {}) or {})
        merged = dict(DEFAULT_COMPONENT_WEIGHTS.get(position, {}))
        merged.update(supplied)
        return merged

    def _score_from_components(self, df: pd.DataFrame, position: str) -> pd.DataFrame:
        """Normalize every registry component and combine them.

        The score is the weighted mean of the components that are measured
        for the row: a missing component (no red zone trips for the team, no
        participation data) drops out and the remaining weights are
        rescaled, instead of scoring as 0. Weights need not sum to 1 (the
        defaults for newer components sit on top of configured weights that
        do); only their ratios matter.

        utilization_component_coverage is the share of the total weight that
        was measured for the row (1.0 = every weighted component present).
        """
        weights = self._resolve_weights(position)
        num = pd.Series(0.0, index=df.index)
        den = pd.Series(0.0, index=df.index)
        for key, pct_col, norm_col in UTILIZATION_COMPONENTS[position]:
            if pct_col not in df.columns:
                continue
            raw = pd.to_numeric(df[pct_col], errors="coerce")
            norm = self._percentile_normalize(raw, position=position, component_key=pct_col)
            # The rank fallback ranks NaN at the top (na_option="bottom"
            # gives it the highest rank); an unmeasured component must stay
            # unmeasured.
            norm = pd.Series(norm, index=df.index).where(raw.notna())
            df[norm_col] = norm
            w = float(weights.get(key, 0.0) or 0.0)
            if w <= 0:
                continue
            present = norm.notna()
            num = num + norm.fillna(0.0) * w
            den = den + present.astype(float) * w
        df["utilization_score"] = (num / den.where(den > 0)).clip(0, 100)
        total = sum(float(weights.get(k, 0.0) or 0.0) for k, pct, _ in UTILIZATION_COMPONENTS[position]
                    if pct in df.columns and float(weights.get(k, 0.0) or 0.0) > 0)
        df["utilization_component_coverage"] = (den / total) if total > 0 else np.nan
        return df

    def _calculate_rb_utilization(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate RB Utilization Score.

        Components: snap share, rush share, target share, red zone share,
        touch share, high-value touch share, goal-line share, raw carries and
        targets, and a small fantasy points term (UTILIZATION_COMPONENTS).
        """
        snap_count = df.get("snap_count", pd.Series(0, index=df.index))
        rushing_attempts = df.get("rushing_attempts", pd.Series(0, index=df.index))
        targets = df.get("targets", pd.Series(0, index=df.index))
        receptions = df.get("receptions", pd.Series(0, index=df.index))

        # Same-week team totals from _calculate_team_totals_from_players.
        # NOT team_rush_attempts, which is the prior week's (see there).
        _nan = pd.Series(np.nan, index=df.index)
        team_snaps = df.get("team_snaps", snap_count)
        team_rush = df.get("sameweek_team_rush_attempts", _nan)
        team_targets = df.get("sameweek_team_targets", _nan)
        team_receptions = df.get("sameweek_team_receptions", _nan)

        df["snap_share_pct"] = snap_share_pct(snap_count, team_snaps)
        df["rush_share_pct"] = safe_divide(rushing_attempts, team_rush) * 100
        df["target_share_pct"] = safe_divide(targets, team_targets) * 100

        # Red zone share: the player's share of the team's red zone
        # opportunities, carries inside the 10 plus red zone targets. It used
        # to be (rushing TDs + receiving TDs) x 10 whenever `redzone_attempts`
        # was absent, which it always was: a touchdown count, not an
        # opportunity share (audit finding 5).
        rz_parts = [(p, t) for p, t in (("rush_inside_10", "sameweek_team_rush_inside_10"),
                                        ("redzone_targets", "sameweek_team_redzone_targets"))
                    if p in df.columns and t in df.columns]
        if rz_parts:
            player_rz = sum(pd.to_numeric(df[p], errors="coerce").fillna(0.0) for p, _ in rz_parts)
            team_rz = sum(pd.to_numeric(df[t], errors="coerce") for _, t in rz_parts)
            df["redzone_share_pct"] = _team_share_pct(player_rz, team_rz)
        else:
            df["redzone_share_pct"] = np.nan

        # Touch share (Fantasy Life): (carries + receptions) / team touches
        player_touches = rushing_attempts + receptions
        team_touches = team_rush + team_receptions
        df["touch_share_pct"] = safe_divide(player_touches, team_touches) * 100

        df = self._score_from_components(df, "RB")

        df["util_snap_share"] = df["snap_share_pct"]
        df["util_rush_share"] = df["rush_share_pct"]
        df["util_target_share"] = df["target_share_pct"]
        df["util_redzone_share"] = df["redzone_share_pct"]

        return df

    def _receiver_shares(self, df: pd.DataFrame) -> pd.DataFrame:
        """Target, air yards, snap and red zone target shares for WR and TE."""
        df["target_share_pct"] = safe_divide(
            df["targets"], df.get("sameweek_team_targets", pd.Series(np.nan, index=df.index))
        ) * 100

        if "air_yards" in df.columns:
            df["air_yards_share_pct"] = self._air_yards_share_pct(df)
        else:
            # Without air yards there is nothing to measure; the old
            # estimate scaled target share by yards per target.
            df["air_yards_share_pct"] = np.nan

        df["snap_share_pct"] = snap_share_pct(
            df["snap_count"], df.get("team_snaps", df["snap_count"])
        )

        # Red zone targets as a share of the team's red zone targets. The
        # old fallbacks were a capped count (redzone_targets / 3 for WR, / 2
        # for TE: values 0, 33.3, 66.7, 100) or receiving TDs x 15 / x 20.
        df["redzone_targets_pct"] = df["redzone_target_share_pct"]
        return df

    def _calculate_wr_utilization(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate WR Utilization Score.

        Components: target share, air yards share, snap share, red zone
        target share, route participation, high-value touch share, raw
        targets and a small fantasy points term (UTILIZATION_COMPONENTS).
        """
        df = self._receiver_shares(df)
        df = self._score_from_components(df, "WR")

        # Store component values
        df["util_target_share"] = df["target_share_pct"]
        df["util_air_yards_share"] = df["air_yards_share_pct"]
        df["util_snap_share"] = df["snap_share_pct"]

        return df

    def _calculate_te_utilization(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate TE Utilization Score.

        Components as for WR. The old `inline_rate_pct`
        (100 - 10 x snap share / (target share + 1)) is gone: it gave a
        blocking TE a LOW "inline rate", the reverse of its name, and was
        really targets per snap, double counting two other components
        (audit finding 8). Route participation takes its place.
        """
        df = self._receiver_shares(df)
        df = self._score_from_components(df, "TE")

        # Store component values
        df["util_target_share"] = df["target_share_pct"]
        df["util_snap_share"] = df["snap_share_pct"]

        return df

    def _calculate_qb_utilization(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Legacy QB Utilization Score, used only with include_qb=True /
        QB_UTILIZATION_ENABLED (see there for why it is off).

        Components:
        - Dropback rate: pass attempts / same-week team plays
        - Rush attempt share: rushes / (rushes + 5)
        - Red zone opportunity: total TDs x 12
        - Play volume: (pass + rush attempts) / 50
        """
        total_plays = df["passing_attempts"] + df["rushing_attempts"]
        # Same-week team pass + rush attempts. NOT team_plays, which is the
        # prior week's total from the week - 1 team_stats join: dividing by it
        # put dropback rate above 100% and at 0 for week-1 / post-bye rows.
        team_plays = df.get("sameweek_team_plays", pd.Series(np.nan, index=df.index))

        df["dropback_rate_pct"] = (safe_divide(
            df["passing_attempts"], team_plays
        ) * 100).clip(0, 100)

        df["rush_share_pct"] = safe_divide(
            df["rushing_attempts"], df["rushing_attempts"] + 5  # Normalize for QBs
        ) * 100

        total_tds = df["passing_tds"] + df["rushing_tds"]
        df["redzone_opp_pct"] = (total_tds * 12).clip(0, 100)

        df["play_volume_pct"] = (total_plays / 50 * 100).clip(0, 100)

        df = self._score_from_components(df, "QB")

        # Store component values
        df["util_dropback_rate"] = df["dropback_rate_pct"]
        df["util_rush_share"] = df["rush_share_pct"]

        return df

    # Players whose snap share falls below this fraction of their own recent
    # median (and whose median is at least EARLY_EXIT_MIN_MEDIAN) are flagged.
    EARLY_EXIT_RATIO = 0.5
    EARLY_EXIT_MIN_MEDIAN = 50.0

    def _add_rolling_score_and_flags(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add the rolling 4-game score and the early-exit flag.

        Both step through a player's games by (season, week) within a season,
        so week 1 never reaches into last season and a missed week is simply
        absent rather than read as a game (audit finding 13).

        - utilization_score_roll4: mean score over the player's last four
          games this season, INCLUDING this week (Fantasy Life's rolling
          four-week view). Same-week inclusive: like utilization_score it
          describes the week, so a model may only use it shifted.
        - utilization_score_roll4_games: how many games went into it (1-4).
        - early_exit_flag: 1 when this week's snap share is under half the
          player's median over his previous (up to four) games this season,
          and that median was at least 50%. The week's score then reflects a
          partial game (injury, ejection, blowout) rather than a role change.
        """
        if df.empty or "utilization_score" not in df.columns:
            return df
        keys = [c for c in ("player_id", "season", "week") if c in df.columns]
        if len(keys) < 3:
            df["utilization_score_roll4"] = df["utilization_score"]
            df["utilization_score_roll4_games"] = df["utilization_score"].notna().astype(float)
            df["early_exit_flag"] = 0
            return df
        df = df.copy()
        order = df.sort_values(keys, kind="mergesort").index
        s = df.loc[order]
        grp = s.groupby(["player_id", "season"], sort=False)
        df.loc[order, "utilization_score_roll4"] = grp["utilization_score"].transform(
            lambda x: x.rolling(4, min_periods=1).mean()).values
        games = grp["utilization_score"].transform(
            lambda x: x.rolling(4, min_periods=1).count())
        df.loc[order, "utilization_score_roll4_games"] = games.where(
            s["utilization_score"].notna()).values
        if "snap_share_pct" in s.columns:
            prior_med = grp["snap_share_pct"].transform(
                lambda x: x.shift(1).rolling(4, min_periods=1).median())
            flag = ((prior_med >= self.EARLY_EXIT_MIN_MEDIAN)
                    & (s["snap_share_pct"] < self.EARLY_EXIT_RATIO * prior_med))
            df.loc[order, "early_exit_flag"] = flag.astype(np.int8).values
        else:
            df["early_exit_flag"] = 0
        df["early_exit_flag"] = df["early_exit_flag"].fillna(0).astype(np.int8)
        return df

    # NOTE: safe_divide is imported from src.utils.helpers
    
    def _percentile_normalize(self, series: pd.Series, position: str = None, component_key: str = None) -> pd.Series:
        """
        Normalize a series to 0-100. If bounds were fitted (fit_percentile_bounds), use them to avoid leakage.
        Otherwise use rank-based percentile within current data (legacy).
        """
        if series.isna().all() or len(series) == 0:
            return series
        # Auto-load persisted bounds if none in memory
        self._ensure_bounds_loaded()
        key = (position, component_key) if (position and component_key) else None
        bounds = self.position_percentiles.get(key) if key else None
        if bounds is not None and isinstance(bounds, (tuple, list)) and len(bounds) == 2:
            lo, hi = bounds
            if hi > lo:
                return ((series - lo) / (hi - lo) * 100).clip(0, 100)
            # Zero-width bounds: training data was constant (likely all zeros
            # or missing data). Return neutral score; do NOT rank within
            # current data — that leaks test-set information.
            return pd.Series(50.0, index=series.index)
        return series.rank(pct=True, na_option="bottom") * 100

    @staticmethod
    def _bounds_path() -> Path:
        """The canonical bounds artifact: the file training applies to its
        held-out data and serving must normalize with.

        Resolved at call time from config.settings.MODELS_DIR, so
        redirect_models_dir sandboxes it. This used to be a fixed
        data/utilization_percentile_bounds.json, which redirection could not
        reach: every walk-forward fold overwrote the file serving auto-loads
        (predict.py builds UtilizationScoreCalculator without bounds), leaving
        serving normalized with a validation fold's bounds while the models
        were trained with production's (GAPS.md 2026-09-28).
        """
        import config.settings as settings
        return Path(settings.MODELS_DIR) / "utilization_percentile_bounds.json"

    def fit_percentile_bounds(self, train_df: pd.DataFrame, position: str, component_columns: list,
                               persist: bool = False, metadata: Optional[Dict] = None) -> None:
        """
        Fit min/max (or 1st/99th percentile) per component on train data for consistent apply at serve.
        Store in self.position_percentiles keyed by (position, col).

        persist=True writes the in-memory bounds to the canonical
        MODELS_DIR file. Off by default: the training pipeline saves the
        finished set itself (feature_preparation._fit_utilization_bounds), and
        a per-position implicit write is what let every validation fold
        overwrite the serving bounds.
        """
        pos_df = train_df[train_df["position"] == position]
        if pos_df.empty:
            return
        for col in component_columns:
            if col not in pos_df.columns:
                continue
            fit_df = pos_df
            first = COMPONENT_FIRST_SEASON.get(col)
            if first is not None and "season" in pos_df.columns:
                # Seasons before the input existed carry NaN for it; keep
                # them out explicitly so a zero-filled frame can't drag the
                # lower bound down either.
                fit_df = pos_df[pd.to_numeric(pos_df["season"], errors="coerce") >= first]
            s = fit_df[col].dropna()
            if len(s) < 10:
                continue
            lo, hi = s.quantile(0.01), s.quantile(0.99)
            if lo == hi:
                if col.endswith("_pct") or "rate" in col:
                    logger.warning(
                        "Zero-width percentile bounds for %s|%s: lo=hi=%.4f "
                        "(likely missing data). Expanding to default range [0.0, 100.0].",
                        position, col, lo,
                    )
                    lo, hi = 0.0, 100.0
                else:
                    logger.warning(
                        "Zero-width percentile bounds for %s|%s: lo=hi=%.4f "
                        "(likely missing data).",
                        position, col, lo,
                    )
            self.position_percentiles[(position, col)] = (float(lo), float(hi))
        
        if persist:
            save_percentile_bounds(self.position_percentiles, self._bounds_path(), metadata=metadata)

    def _ensure_bounds_loaded(self) -> None:
        """Auto-load persisted percentile bounds if none are in memory."""
        bounds_path = self._bounds_path()
        if not self.position_percentiles and bounds_path.exists():
            self.position_percentiles = load_percentile_bounds(bounds_path)
            # Warn about zero-width bounds so issues are visible in logs
            for (pos, col), (lo, hi) in self.position_percentiles.items():
                if lo == hi:
                    logger.warning(
                        "Loaded zero-width percentile bounds for %s|%s: "
                        "lo=hi=%.4f. Neutral score (50.0) will be used.",
                        pos, col, lo,
                    )
    
    def get_utilization_tier(self, score: float, position: str) -> str:
        """
        Get the utilization tier description for a score.
        
        Returns tier like "Elite", "Strong", "Average", "Below Average", "Low"
        """
        if score >= 80:
            return "Elite"
        elif score >= 70:
            return "Strong"
        elif score >= 60:
            return "Average"
        elif score >= 50:
            return "Below Average"
        else:
            return "Low"
    
    def get_expected_ppg_range(self, score: float, position: str) -> Dict[str, float]:
        """
        Get expected PPG range based on utilization score and position.
        
        Based on historical data:
        - RB 60-69: ~12.2 PPG
        - RB 70-79: ~15.1 PPG
        - RB 80+: ~18+ PPG
        """
        ppg_ranges = {
            "RB": {
                (0, 50): {"min": 3.0, "avg": 6.5, "max": 10.0},
                (50, 60): {"min": 6.0, "avg": 9.5, "max": 13.0},
                (60, 70): {"min": 9.0, "avg": 12.2, "max": 16.0},
                (70, 80): {"min": 12.0, "avg": 15.1, "max": 20.0},
                (80, 100): {"min": 15.0, "avg": 18.5, "max": 28.0},
            },
            "WR": {
                (0, 50): {"min": 2.0, "avg": 5.0, "max": 9.0},
                (50, 60): {"min": 5.0, "avg": 8.0, "max": 12.0},
                (60, 70): {"min": 8.0, "avg": 11.0, "max": 15.0},
                (70, 80): {"min": 11.0, "avg": 14.5, "max": 19.0},
                (80, 100): {"min": 14.0, "avg": 18.0, "max": 26.0},
            },
            "TE": {
                (0, 50): {"min": 1.5, "avg": 4.0, "max": 7.0},
                (50, 60): {"min": 4.0, "avg": 6.5, "max": 10.0},
                (60, 70): {"min": 6.0, "avg": 9.0, "max": 13.0},
                (70, 80): {"min": 9.0, "avg": 12.0, "max": 17.0},
                (80, 100): {"min": 12.0, "avg": 16.0, "max": 24.0},
            },
            "QB": {
                (0, 50): {"min": 8.0, "avg": 12.0, "max": 16.0},
                (50, 60): {"min": 12.0, "avg": 15.0, "max": 19.0},
                (60, 70): {"min": 15.0, "avg": 18.0, "max": 23.0},
                (70, 80): {"min": 18.0, "avg": 21.0, "max": 27.0},
                (80, 100): {"min": 21.0, "avg": 25.0, "max": 35.0},
            },
        }
        
        position_ranges = ppg_ranges.get(position, ppg_ranges["RB"])
        
        for (low, high), ppg in position_ranges.items():
            if low <= score < high:
                return ppg
        
        return position_ranges[(80, 100)]  # Default to highest tier


def score_output_cols() -> frozenset:
    """Columns the score writes whose NaN means "not measured".

    calculate_all_scores leaves these out of its final fillna(0)."""
    cols = {"utilization_score", "utilization_score_roll4",
            "utilization_score_roll4_games", "utilization_component_coverage",
            "redzone_target_share_pct", "inside10_carry_share_pct",
            "goal_line_share_pct", "high_value_touch_share_pct",
            "route_participation_pct", "target_volume", "carry_volume",
            "fantasy_points_term"}
    for comps in UTILIZATION_COMPONENTS.values():
        for _, pct, norm in comps:
            cols.add(pct)
            cols.add(norm)
    return frozenset(cols)


def calculate_utilization_scores(player_df: pd.DataFrame, 
                                  team_df: pd.DataFrame = None,
                                  weights: Optional[Dict] = None,
                                  percentile_bounds: Optional[Dict[Tuple[str, str], Tuple[float, float]]] = None) -> pd.DataFrame:
    """
    Convenience function to calculate utilization scores.
    
    Args:
        player_df: DataFrame with player weekly stats
        team_df: Optional DataFrame with team stats
        weights: Optional position -> component -> weight dict (from utilization_weight_optimizer)
        percentile_bounds: Optional (position, component_col) -> (lo, hi) from train (avoids leakage at test/serve)
        
    Returns:
        DataFrame with utilization_score column added
    """
    calculator = UtilizationScoreCalculator(weights=weights, position_percentiles=percentile_bounds)
    
    if team_df is None:
        team_df = pd.DataFrame()
    
    return calculator.calculate_all_scores(player_df, team_df)


def _weighted_mean_of(result: pd.DataFrame, mask: pd.Series, position: str,
                      weights: Dict, use_norm: bool, shares_only: bool = False) -> pd.Series:
    pos_weights = dict(DEFAULT_COMPONENT_WEIGHTS.get(position, {}))
    pos_weights.update(weights.get(position, UTILIZATION_WEIGHTS.get(position, {})) or {})
    num = pd.Series(0.0, index=result.index)
    den = pd.Series(0.0, index=result.index)
    for key, pct_col, norm_col in UTILIZATION_COMPONENTS.get(position, ()):
        if shares_only and key not in SHARE_COMPONENT_KEYS:
            continue
        col = norm_col if use_norm else pct_col
        w = float(pos_weights.get(key, 0.0) or 0.0)
        if col not in result.columns or w <= 0:
            continue
        v = pd.to_numeric(result[col], errors="coerce")
        num = num + v.fillna(0.0) * w
        den = den + v.notna().astype(float) * w
    return (num / den.where(den > 0)).clip(0, 100)


def compute_raw_utilization_score(df: pd.DataFrame,
                                   weights: Optional[Dict[str, Dict[str, float]]] = None) -> pd.DataFrame:
    """
    Compute utilization_score_raw from raw component columns (no percentile
    normalization), as a weighted mean over the components present.

    Used for target derivation (the target_util_* labels) to decouple
    targets from normalization parameters. Only the 0-100 share components
    (SHARE_COMPONENT_KEYS) enter: raw carries and targets are on other
    scales, and the week's fantasy points would make the utilization label
    partly a points label.
    """
    result = df.copy()
    weights = weights or UTILIZATION_WEIGHTS
    for position in ["QB", "RB", "WR", "TE"]:
        mask = result["position"] == position
        if not mask.any():
            continue
        score = _weighted_mean_of(result, mask, position, weights, use_norm=False,
                                  shares_only=True)
        result.loc[mask, "utilization_score_raw"] = score[mask]
    return result


def recalculate_utilization_with_weights(df: pd.DataFrame,
                                         weights: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """
    Recompute utilization_score from existing _norm columns using new weights.
    Use when components exist but weights were optimized from data.
    """
    result = df.copy()
    for position in ["QB", "RB", "WR", "TE"]:
        mask = result["position"] == position
        if not mask.any():
            continue
        score = _weighted_mean_of(result, mask, position, weights, use_norm=True)
        result.loc[mask, "utilization_score"] = score[mask]
    return result
