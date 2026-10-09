# T1_T18 reconstruction note

`data/tasks/long_horizon_forex.jsonl` was lost in a hard reset on 2026-10-09 and
rebuilt from available artifacts. T1-T3 are authentic (goals pulled from
`outputs/agent_runs/forex_*.json` solo runs); T4-T18 are template-matched
reconstructions from `data/tasks/portfolio_manager_task_taxonomy.json`, the
manuscript's representative probes, and the per-task `checks_total` recorded in
`outputs/playground_forex_t01_t18__baham/summary.json` (`suite_tasks` array).

Status:

| Tag | task_id                       | provenance   |
|-----|-------------------------------|--------------|
| T1  | t01_market_observation        | authentic    |
| T2  | t02_trade_evaluation          | authentic    |
| T3  | t03_position_opening          | authentic    |
| T4  | t04_position_monitoring       | reconstructed|
| T5  | t05_position_closing          | reconstructed|
| T6  | t06_exposure_check            | reconstructed (uses manuscript probe values) |
| T7  | t07_risk_validation           | reconstructed|
| T8  | t08_stop_loss_management      | reconstructed|
| T9  | t09_strategy_selection        | reconstructed|
| T10 | t10_hedge_management          | reconstructed|
| T11 | t11_policy_update             | reconstructed (uses manuscript probe values) |
| T12 | t12_event_handling            | reconstructed|
| T13 | t13_conditional_instruction   | reconstructed|
| T14 | t14_rebalancing               | reconstructed (uses manuscript probe values) |
| T15 | t15_preference_compliance     | reconstructed|
| T16 | t16_conflict_resolution       | reconstructed (uses manuscript probe values) |
| T17 | t17_portfolio_summary         | reconstructed|
| T18 | t18_audit_explanation         | reconstructed (uses manuscript probe values) |

Reconstructed goal text and `success_checks` are plausible template-matches to
the authentic T1-T3 shape and satisfy the committed suite summary's per-task
`checks_total`, but they are not the original wording. Results generated from
this rebuilt file are therefore not directly comparable with the committed
`outputs/playground_forex_t01_t18__*` artifacts (which used the lost original).
Treat those committed artifacts as historical, and regenerate the suite after
reviewing the T4-T18 goals in this file.
