# Utilization score components

What `src/features/utilization_score.py` produces after the component rebuild
(branch `util/components`, roadmap Half A). The fitting and calibration work
(Half B) should fit on the columns listed here. The code's single source of
truth is `UTILIZATION_COMPONENTS`; `component_columns(position)` returns the
raw columns in order.

## How the score is built

1. Same-week team totals are attached (`sameweek_team_*`, see below).
2. Each raw component is normalized to 0-100 by `_percentile_normalize`
   with the fitted bounds keyed `(position, raw column)`.
3. `utilization_score` is the **weighted mean of the components measured
   for that row**. A component that is NaN (the team ran no red zone plays,
   the player is missing from the participation table) drops out and the
   other weights are rescaled. Only weight ratios matter.
   `utilization_component_coverage` is the share of the total weight that
   was measured (1.0 = all of it).
4. `utilization_score_roll4` is the mean score over the player's last four
   games in the same season, including the current week.

Weights come from the supplied weights (config `UTILIZATION_WEIGHTS` or the
fitted `data/models/utilization_weights.json`). Keys those files don't have
fall back to `DEFAULT_COMPONENT_WEIGHTS` (small placeholders, not fitted).
A weight of 0 still produces the raw and normalized columns.

## Components by position

Raw columns ending in `_pct` are shares in [0, 100]. `*_volume` columns are
weekly counts and `fantasy_points_term` is the week's fantasy points.

### RB

| Weight key | Raw column | Normalized column | Definition |
|---|---|---|---|
| `snap_share` | `snap_share_pct` | `snap_share_norm` | snaps / team offensive snaps |
| `rush_share` | `rush_share_pct` | `rush_share_norm` | carries / team carries |
| `target_share` | `target_share_pct` | `target_share_norm` | targets / team targets |
| `redzone_share` | `redzone_share_pct` | `redzone_share_norm` | (inside-10 carries + red zone targets) / team's |
| `touch_share` | `touch_share_pct` | `touch_share_norm` | (carries + receptions) / team's |
| `high_value_touch` | `high_value_touch_share_pct` | `high_value_touch_norm` | (targets + inside-10 carries) / team's (weight 0) |
| `goal_line_share` | `goal_line_share_pct` | `goal_line_share_norm` | goal-line touches / team's (default weight 0) |
| `carry_volume` | `carry_volume` | `carry_volume_norm` | carries |
| `target_volume` | `target_volume` | `target_volume_norm` | targets |
| `fantasy_points` | `fantasy_points_term` | `fantasy_points_norm` | the week's fantasy points |

### WR and TE

| Weight key | Raw column | Normalized column | Definition |
|---|---|---|---|
| `target_share` | `target_share_pct` | `target_share_norm` | targets / team targets |
| `air_yards_share` | `air_yards_share_pct` | `air_yards_norm` | air yards / team air yards |
| `snap_share` | `snap_share_pct` | `snap_share_norm` | snaps / team offensive snaps |
| `redzone_targets` | `redzone_targets_pct` | `redzone_targets_norm` | red zone targets / team red zone targets |
| `route_participation` | `route_participation_pct` | `route_part_norm` | dropbacks on the field / team dropbacks |
| `high_value_touch` | `high_value_touch_share_pct` | `high_value_touch_norm` | (red zone targets + 15+ air yard targets) / team's (weight 0) |
| `target_volume` | `target_volume` | `target_volume_norm` | targets |
| `fantasy_points` | `fantasy_points_term` | `fantasy_points_norm` | the week's fantasy points |

TE `inline_rate_pct` / `inline_rate_norm` no longer exist.

### QB

No score by default (`QB_UTILIZATION_ENABLED = False`): QB rows are returned
with `utilization_score` NaN and no components. `include_qb=True` restores the
legacy score (`dropback_rate_pct`, `rush_share_pct`, `redzone_opp_pct`,
`play_volume_pct`). On 2024 player-weeks the legacy score edged fantasy PPG
for next-week points (R² 0.145 vs 0.127) and lost to it over four games
(0.067 vs 0.083), and Fantasy Life publishes no QB score for the same reason.

## Other columns the score writes

| Column | Meaning |
|---|---|
| `redzone_target_share_pct` | red zone targets / team's (all positions) |
| `inside10_carry_share_pct` | carries inside the 10 / team's |
| `goal_line_share_pct` | goal-line touches / team's |
| `utilization_score_roll4` | rolling 4-game mean score, same season, includes this week |
| `utilization_score_roll4_games` | games in that mean (1-4); NaN where the score is NaN (QBs) |
| `utilization_component_coverage` | share of the total weight measured for the row |
| `early_exit_flag` | 1 when snap share < half the player's median over his previous (up to 4) games this season and that median was at least 50% |
| `sameweek_team_redzone_targets`, `sameweek_team_rush_inside_10`, `sameweek_team_goal_line_touches`, `sameweek_team_targets_15_plus` | new same-week team denominators |

These, the component columns and `utilization_score` are **not** zero-filled
any more: NaN means "not measured".

## Inputs and where they come from

| Input column | Source |
|---|---|
| `redzone_targets`, `rush_inside_10`, `goal_line_touches`, `targets_15_plus` | `player_weekly_stats` (play-by-play aggregator) |
| `sameweek_player_pass_plays`, `sameweek_team_pass_plays` | `get_all_players_for_training` joins them from the `pbp_pass_participation` table (2016 on). `player_pass_plays` / `team_pass_plays` or `pass_play_participation_pct` (0-1) are also accepted. The calculator no longer reads parquet itself (`attach_participation=False`); `attach_pass_play_participation` is there for ad-hoc frames. If a frame has participation columns but a whole season from 2016 on has none for any WR/TE row, the calculator raises (`require_participation`). A frame with no participation columns at all is scored without the route term, with one warning. |
| `sameweek_team_redzone_targets`, `sameweek_team_rush_inside_10`, `sameweek_team_goal_line_touches`, `sameweek_team_targets_15_plus` | `get_all_players_for_training`, summed over the whole `player_weekly_stats` team-week. A frame without them falls back to its own sum. |
| `fantasy_points` | the player's weekly fantasy points |

## Guards

- **Leakage.** `leakage.is_leakage_feature` blocks every column in
  `score_output_cols()` (components, `_norm` columns, the fantasy points
  term, raw volume), `utilization_score_roll4*`, `early_exit_flag` and
  `utilization_component_coverage`, plus the `sameweek_*` inputs. Models use
  them only through shifted features.
- **Bounds versioning.** `save_percentile_bounds` writes
  `component_schema_hash()` (the registry plus `COMPONENT_SCHEMA_VERSION`)
  into `__meta__`. `load_percentile_bounds` raises
  `StaleUtilizationBoundsError` when the hash is missing or different, and
  `validate_percentile_bounds_meta` checks it. Bump
  `COMPONENT_SCHEMA_VERSION` whenever a column keeps its name but changes
  meaning. The committed `data/models/utilization_percentile_bounds.json`
  predates this and is refused until the next training run refits it.
- **Seasons without a component.** `fit_percentile_bounds` fits
  `route_participation_pct` on 2016 on only (`COMPONENT_FIRST_SEASON`).
- **Utilization label.** `compute_raw_utilization_score` (source of
  `target_util_*`) uses only the 0-100 share components, never raw counts or
  fantasy points.

## Tried and not adopted

Measured on 2023 and 2024 (bounds fit on the prior season):

- RB red zone as goal-line touches only, or as inside-10 carries only (one
  consistent zone instead of inside-10 carries plus inside-20 targets): no
  gain that held in both seasons.
- A TE (and WR) targets-per-pass-play term: lowered stability at every weight
  tried (0.05 to 0.20) and did not raise next-week fit.
- Leaving early-exit games out of the 4-game score lowered next-week fit, so
  `early_exit_flag` is descriptive only.
- Catchable targets and catchable air yards need charting data no connected
  source has.

## Open items for the fitting work (Half B)

- **Optimizer component lists.** `utilization_weight_optimizer.UTIL_COMPONENTS`
  and `KEY_MAP` still name `high_value_touch_rate` and TE `inline_rate_pct`.
  They should read `UTILIZATION_COMPONENTS`, and the weight fit should use
  only seasons with every component (2016 on).
- **Weights file.** `data/models/utilization_weights.json` was fit on the old
  definitions (it still carries `inline_rate` and a non-zero
  `high_value_touch`); the next fit replaces it.
- **QB tiers.** `get_utilization_tier(NaN)` returns "Low"; with the QB score
  off it should return something like "N/A".
- **Evaluation.** Compare against season-to-date points per game and lead
  with the rolling 4-game score, with player-clustered intervals.
- **Live features.** `feature_engineering` recomputes
  `redzone_target_share_pct` with its own zero-filled frame sum, so the column
  has two definitions.
- **Route proxy for TEs** counts every dropback the player was on the field
  for, blocking included, so it overstates routes for blocking TEs.
