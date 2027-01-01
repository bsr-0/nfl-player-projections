"""Train-only utilization fitting.

fit_utilization_model takes training weeks with full-roster SQL totals.
Use score_utilization on subsequent weeks and pass the same JSON bundle as
calculator weights for tier and PPG-range lookups. The lower-level
fit_utilization_weights API still returns only position -> weights.
"""
import json
from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.isotonic import IsotonicRegression

from config.settings import UTILIZATION_WEIGHTS
from src.features.utilization_score import UtilizationScoreCalculator


# Config supplies membership and order. Only historical spelling exceptions
# belong here. New keys default to <key>_pct and <key>_norm.
_RAW = {"high_value_touch": "high_value_touch_rate", "rush_attempt_share": "rush_share_pct",
        "redzone_opportunity": "redzone_opp_pct"}
_NORM = {"air_yards_share": "air_yards_norm", "route_participation": "route_part_norm",
         "rush_attempt_share": "rush_share_norm", "redzone_opportunity": "redzone_opp_norm",
         "dropback_rate": "dropback_norm"}
# Public raw columns used by feature_preparation._fit_utilization_bounds.
UTIL_COMPONENTS = {
    pos: [_RAW.get(key, key + "_pct") for key in weights]
    for pos, weights in UTILIZATION_WEIGHTS.items()
}

CORE_COMPONENT_KEYS = {
    "RB": ("snap_share", "rush_share", "target_share", "redzone_share"),
    "WR": ("target_share", "air_yards_share", "snap_share", "redzone_targets"),
    "TE": ("target_share", "snap_share", "redzone_targets", "air_yards_share"),
    "QB": ("dropback_rate", "rush_attempt_share", "redzone_opportunity", "play_volume"),
}
MIN_CORE_WEIGHT = 0.03


def _get_default_weights() -> Dict:
    return {pos: weights.copy() for pos, weights in UTILIZATION_WEIGHTS.items()}


def normalized_components(df, position):
    """Weight key -> actual column. Never substitute a raw percentage."""
    columns = {}
    for key in UTILIZATION_WEIGHTS[position]:
        for col in (key + "_norm", _NORM.get(key)):
            if col in df and df[col].notna().any():
                columns[key] = col
                break
    return columns


def with_ppr_targets(df):
    """One calendar week ahead and the next four appearances, within season."""
    out = df.sort_values(["player_id", "season", "week"]).copy()
    groups = out.groupby(["player_id", "season"], sort=False)
    out["target_1w"] = groups.fantasy_points.shift(-1).where(
        groups.week.shift(-1).eq(out.week + 1)
    )
    # Require all four games. The repo's target_4w is a SUM and sometimes
    # includes only three games at season end.
    out["target_4w"] = sum(groups.fantasy_points.shift(-i) for i in range(1, 5))
    return out


def _ppr_labels(df, target_col):
    # feature_preparation and weight_optimizer still request target_util_1w.
    # Accept the old spelling, but never read that circular label.
    if target_col not in ("target_util_1w", "target_1w", "target_4w"):
        raise ValueError(f"Expected a PPR target, got {target_col!r}")
    if {"player_id", "season", "week", "fantasy_points"} <= set(df):
        df = with_ppr_targets(df)
    labels = {}
    if "target_1w" in df and target_col != "target_4w":
        labels["week"] = df["target_1w"]
    if "target_4w" in df:
        labels["four"] = df["target_4w"] / 4
    if not labels:
        raise ValueError("Utilization fitting requires future PPR labels or weekly fantasy_points")
    return df, pd.DataFrame(labels).replace([np.inf, -np.inf], np.nan)


def _fit(x, y, floor, alpha):
    """Equal horizon weight. Center for a free intercept (negative PPR is valid)."""
    blocks, targets = [], []
    for label in y.T:
        valid = np.isfinite(label)
        if valid.sum() < 2:
            continue
        features, points = x[valid], label[valid]
        scale = np.sqrt(len(points))
        blocks.append((features - features.mean(axis=0)) / scale)
        targets.append((points - points.mean()) / scale)
    if not blocks:
        return None
    # Ridge via augmented design, not NNLS on the normal equations.
    coef, _ = nnls(np.vstack([*blocks, np.sqrt(alpha) * np.eye(x.shape[1])]),
                   np.concatenate([*targets, np.zeros(x.shape[1])]))
    if not coef.sum():
        return None
    weights = coef / coef.sum()
    excess = np.maximum(weights - floor, 0)
    return floor + excess * ((1 - floor.sum()) / excess.sum())


def _choose_alpha(x, y, seasons, floor, default, folds=None):
    """Expanding-season CV. Compare predictions in PPR units, never score vs PPR."""
    errors = {a: [] for a in (0.1, default, 10., 100.)}
    if folds is None:
        folds = ((season, x) for season in np.unique(seasons)[1:])
    for season, design in folds:
        train, valid = seasons < season, seasons == season
        for alpha in errors:
            w = _fit(design[train], y[train], floor, alpha)
            if w is None:
                continue
            score = design @ w
            for label in y.T:
                a, b = train & np.isfinite(label), valid & np.isfinite(label)
                if a.sum() < 2 or not b.any() or np.ptp(score[a]) == 0:
                    continue
                slope, intercept = np.polyfit(score[a], label[a], 1)
                residual = slope * score[b] + intercept - label[b]
                errors[alpha].append(np.mean(residual ** 2))
    return min((a for a, e in errors.items() if e),
               key=lambda a: np.mean(errors[a]), default=default)


def _design(df, columns):
    return df[list(columns.values())].fillna(0).clip(0, 100).to_numpy(dtype=float)


def _fold_designs(df, pos, columns):
    """Refit the normalizer inside each split when fitting from weekly stats."""
    for season in sorted(df.season.unique())[1:]:
        calc = UtilizationScoreCalculator()
        raw = [_RAW.get(k, k + "_pct") for k in columns]
        calc.fit_percentile_bounds(df[df.season < season], pos, raw)
        yield season, np.column_stack([
            calc._percentile_normalize(df[col], pos, col).fillna(0) for col in raw
        ])


def fit_utilization_weights(
    train_data: pd.DataFrame,
    target_col: str = "target_1w",
    min_samples: int = 200,
    alpha: float = 1.0,
    tune_alpha_cv: bool = True,
    *, refit_fold_bounds: bool = False,
) -> Dict[str, Dict[str, float]]:
    """Fit one nonnegative unit-sum composite per position on training seasons.

    Use both available PPR horizons by default. Inputs without weekly rows
    must supply season-bounded target_1w and/or complete target_4w sums.
    """
    result = _get_default_weights()
    train, labels = _ppr_labels(train_data.reset_index(drop=True), target_col)
    for pos, defaults in result.items():
        frame = train[train.position == pos]
        columns = normalized_components(frame, pos)
        y = labels.loc[frame.index].to_numpy(dtype=float)
        if np.isfinite(y).any(axis=1).sum() < min_samples:
            continue
        if not columns:
            raise ValueError(f"Missing normalized utilization components for {pos}")
        x = _design(frame, columns)
        floor = np.array([MIN_CORE_WEIGHT if k in CORE_COMPONENT_KEYS.get(pos, ()) else 0.
                          for k in columns])
        selected = alpha
        if tune_alpha_cv and "season" in frame:
            folds = _fold_designs(frame, pos, columns) if refit_fold_bounds else None
            selected = _choose_alpha(x, y, frame.season.to_numpy(), floor, alpha, folds)
        weights = _fit(x, y, floor, selected)
        if weights is not None:
            # E.g. high_value_touch_rate currently has no stored _norm column
            # in recalculate_utilization_with_weights. Don't spend mass on it.
            result[pos] = dict.fromkeys(defaults, 0.)
            result[pos].update(zip(columns, weights.tolist()))
    return result


def get_utilization_weights(train_data: Optional[pd.DataFrame] = None,
                            use_data_driven: bool = True, target_col: str = "target_1w"):
    if use_data_driven and train_data is not None:
        return fit_utilization_weights(train_data, target_col=target_col)
    return _get_default_weights()


class _TrainingCalculator(UtilizationScoreCalculator):
    """Explicit training pass. Fit each component when the calculator emits it."""

    def _percentile_normalize(self, series, position=None, component_key=None):
        self.fit_percentile_bounds(
            pd.DataFrame({"position": position, component_key: series}), position, [component_key]
        )
        return super()._percentile_normalize(series, position, component_key)


def _calibrate(composite, ppg):
    """Smooth noisy extremes by fitting isotonic regression to 20 equal-count bins."""
    sample = pd.DataFrame({"score": composite, "ppg": ppg}).dropna()
    if len(sample) < 20 or sample.score.nunique() < 2:
        raise ValueError("Insufficient training scores for utilization calibration")
    bins = sample.groupby(pd.qcut(sample.score, 20, duplicates="drop"), observed=True)
    means = bins.mean()
    iso = IsotonicRegression(out_of_bounds="clip").fit(means.score, means.ppg, bins.size())
    ceiling = float(iso.y_thresholds_[-1])
    if ceiling <= 0 or np.ptp(iso.y_thresholds_) == 0:
        raise ValueError("No positive PPR signal for utilization calibration")
    scores = (iso.predict(sample.score) * 100 / ceiling).clip(0, 100)
    # Percentile cutoffs are position-specific. Coalesce tied isotonic levels.
    names = ("Low", "Below Average", "Average", "Strong", "Elite")
    cuts = np.quantile(scores, [0, .20, .50, .75, .90])
    group = np.searchsorted(cuts, scores, side="right") - 1
    tiers = []
    for i in np.unique(group):
        points = sample.ppg[group == i]
        avg = float(points.mean())
        tiers.append(dict(lower=float(cuts[i]) if tiers else 0., tier=names[i],
                          min=min(avg, float(points.quantile(.10))), avg=avg,
                          max=max(avg, float(points.quantile(.90)))))
    return dict(composite=iso.X_thresholds_.tolist(), ppg=iso.y_thresholds_.tolist(),
                ceiling=ceiling, tiers=tiers)


def tier_for_score(weights, score, position):
    table = weights.get("__calibration__", {}).get(position)
    if not table:
        raise ValueError(f"Missing fitted utilization calibration for {position}")
    if not np.isfinite(score) or not 0 <= score <= 100:
        raise ValueError("Expected a utilization score in [0, 100]")
    return next(row for row in reversed(table["tiers"]) if score >= row["lower"])


def _composite(frame, columns, weights):
    return _design(frame, columns) @ np.array([weights[k] for k in columns])


def _require_team_totals(frame):
    # The upstream calculator has a legacy roster fallback. Never let a
    # filtered training or scoring slice reach it without its SQL sums.
    required = ["sameweek_team_targets", "sameweek_team_air_yards",
                "sameweek_team_rush_attempts", "sameweek_team_receptions"]
    if frame.position.eq("QB").any():
        required.append("sameweek_team_plays")
    if not set(required) <= set(frame) or frame[required].isna().any().any():
        raise ValueError("Join full-roster SQL totals with sameweek_team_totals before scoring")


def fit_utilization_model(train):
    """Return a JSON-safe bundle for this split only. Never write serving files."""
    _require_team_totals(train)
    calc = _TrainingCalculator()
    frame = calc.calculate_all_scores(train, pd.DataFrame())
    model = fit_utilization_weights(frame, refit_fold_bounds=True)
    frame = with_ppr_targets(frame)
    model["__train_seasons__"] = sorted(map(int, frame.season.unique()))
    model["__bounds__"] = {"|".join(key): list(pair)
                           for key, pair in calc.position_percentiles.items()}
    model["__calibration__"] = {}
    for pos, rows in frame.groupby("position"):
        columns = normalized_components(rows, pos)
        raw = _composite(rows, columns, model[pos])
        table = _calibrate(raw, rows.target_4w / 4)
        model["__calibration__"][pos] = dict(table, columns=columns)
    return model


def _calibrated_scores(frame, model, verify_composite=False):
    """Map normalized components to training-fitted expected PPG, then to 0–100."""
    result = pd.Series(np.nan, index=frame.index)
    for pos, rows in frame.groupby("position"):
        table = model["__calibration__"][pos]
        raw = _composite(rows, table["columns"], model[pos])
        ppg = np.interp(raw, table["composite"], table["ppg"])
        scores = np.clip(ppg * 100 / table["ceiling"], 0, 100)
        if verify_composite:
            existing = rows.utilization_score.to_numpy()
            if not (np.allclose(existing, raw) or np.allclose(existing, scores)):
                raise ValueError(f"Published utilization model does not match {pos} input scores")
        result.loc[frame.position == pos] = scores
    return result


def published_scores(frame, path):
    """Only calibrated weight bundles participate. Never load standalone bounds."""
    if not path.is_file():
        return None
    with path.open() as f:
        model = json.load(f)
    if "__calibration__" not in model:
        return None
    return _calibrated_scores(frame, model, verify_composite=True)


def score_utilization(weekly, model):
    """Use one fitted bundle for both normalization and calibrated scoring."""
    _require_team_totals(weekly)
    calc = UtilizationScoreCalculator(weights=model)
    normalized = calc.calculate_all_scores(weekly, pd.DataFrame())
    normalized["utilization_score"] = _calibrated_scores(normalized, model)
    return normalized
