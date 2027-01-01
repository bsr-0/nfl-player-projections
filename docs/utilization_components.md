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
   no participation data for the week) drops out and the other weights are
   rescaled. With every component present this equals the old weighted sum.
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
| `high_value_touch` | `high_value_touch_share_pct` | `high_value_touch_norm` | (targets + inside-10 carries) / team's |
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
| `high_value_touch` | `high_value_touch_share_pct` | `high_value_touch_norm` | (red zone targets + 15+ air yard targets) / team's |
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
| `utilization_score_roll4_games` | games in that mean (1-4) |
| `early_exit_flag` | 1 when snap share < half the player's median over his previous (up to 4) games this season and that median was at least 50% |
| `sameweek_team_redzone_targets`, `sameweek_team_rush_inside_10`, `sameweek_team_goal_line_touches`, `sameweek_team_targets_15_plus` | new same-week team denominators |

These, the component columns and `utilization_score` are **not** zero-filled
any more: NaN means "not measured".

## Inputs and where they come from

| Input column | Source |
|---|---|
| `redzone_targets`, `rush_inside_10`, `goal_line_touches`, `targets_15_plus` | `player_weekly_stats` (play-by-play aggregator) |
| `player_pass_plays`, `team_pass_plays` | `data/raw/pbp_participation_{season}.parquet`, attached by `attach_pass_play_participation` when absent (needs a parquet engine; otherwise the route component is NaN). `pass_play_participation_pct` (0-1) is also accepted. |
| `fantasy_points` | the player's weekly fantasy points |

## Caveats for fitting (Half B) and for Ben

- **Bounds must be refit.** The production bounds file has no entries for
  the new raw columns, so until the next training run they hit the
  rank-within-batch fallback (finding 12).
- **Optimizer component lists.** `utilization_weight_optimizer.UTIL_COMPONENTS`
  and `KEY_MAP` still name `high_value_touch_rate` and TE `inline_rate_pct`.
  They should read `UTILIZATION_COMPONENTS` instead.
- **QB tiers.** `get_utilization_tier(NaN)` returns "Low"; with the QB score
  off it should return something like "N/A".
- **Same-week descriptors.** `utilization_score_roll4` includes the current
  week, and the new shares are same-week outcomes like the existing ones.
  `leakage.is_leakage_feature` bans `utilization_score` and `sameweek_*` but
  not `utilization_score_roll4`; a model may only use them shifted.
- **SQL totals for the new denominators.** `get_all_players_for_training`
  emits same-week SQL totals for targets, receptions, carries, air yards and
  plays only. The four new totals come from the frame sum, which under-counts
  when the frame is filtered (on 2024 training-shaped data the 4-game filter
  kept 98% of team red zone targets; serving filters more). Adding
  `SUM(redzone_targets)`, `SUM(rush_inside_10)`, `SUM(goal_line_touches)` and
  `SUM(targets_15_plus)` to the `sameweek_*` subquery in `src/utils/database.py`
  would fix it; the calculator already prefers those columns when present.
- **Route proxy for TEs** counts every dropback the player was on the field
  for, blocking included, so it overstates routes for blocking TEs.
- **Config weights.** `config.settings.UTILIZATION_WEIGHTS["TE"]` still has
  `inline_rate` (ignored now) and no `route_participation` (the default 0.05
  applies).
