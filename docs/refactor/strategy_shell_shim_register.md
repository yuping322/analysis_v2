# Strategy Shell Shim Register

> This file is parsed by `tests/strategies/_shim_register_parser.py` and
> enforced by `tests/strategies/test_strategy_shell_rules.py` (rules 5-8).
> Status values: **PENDING** / **IN_PROGRESS** / **DONE** / **REJECTED**.
> Do not modify the table format without updating the parser.

This register tracks every `BaseStrategy` subclass that is a candidate for
declarative shell-ification. It is the single source of truth for which
strategies must be migrated, which are in progress, which are complete,
and which are explicitly rejected.

See `docs/refactor/improvements_06_shim_register_reconcile.md` for the
state machine and bidirectional consistency rules.

## Shell Targets Table

<!-- BEGIN SHIM TABLE -->
| file | class | status | version | commit | note |
|---|---|---|---|---|---|
| analysis_v2/strategies/fscore_quality.py | FScoreQualityStrategy | PENDING | - | - | P0-c1 candidate (algorithm of composite_fscore_quality factor) |
| analysis_v2/strategies/curated_combo.py | CuratedComboStrategy | PENDING | - | - | P0-c6 candidate; signal-build portion only; IC/LS/MaxDD eval to FactorEval |
| analysis_v2/strategies/rfscore7_pb10_strategy.py | RFScore7PB10Strategy | REJECTED | - | - | PB bucket + Piotroski rank; algorithm-only, not declarative |
| analysis_v2/strategies/second_board_strategy.py | SecondBoardStrategy | REJECTED | - | - | Cross-day limit-up + volume confirmation + sentiment gate; algorithm-only |
| analysis_v2/strategies/etf_rotation_rsrs_strategy.py | ETFRotationRSRSStrategy | PENDING | - | - | RSRS resistance; depends on factor RSRS |
| analysis_v2/strategies/etf_momentum_gated.py | ETFMomentumGatedStrategy | PENDING | - | - | Momentum + gate |
| analysis_v2/strategies/etf_kalman_rotation.py | ETFKalmanRotationStrategy | PENDING | - | - | Kalman state model; algorithm-only candidate |
| analysis_v2/strategies/etf_alpha_two_layer.py | ETFAlphaTwoLayer | PENDING | - | - | Two-layer rotation |
| analysis_v2/strategies/legacy/strat_01_etf_premium.py | Strat01_ETF_Premium | PENDING | - | - | Legacy 19; M0a survey required |
| analysis_v2/strategies/legacy/strat_02_etf_momentum_epo.py | Strat02_ETF_Momentum_EPO | PENDING | - | - | Legacy 19; M0a survey required |
| analysis_v2/strategies/legacy/strat_03_rsrs_timing.py | Strat03_RSRS_Timing | PENDING | - | - | RSRS resistance; algorithm-only likely |
| analysis_v2/strategies/legacy/strat_04_fscore_rsrs.py | Strat04_FScore_RSRS | PENDING | - | - | Composite F-Score + RSRS |
| analysis_v2/strategies/legacy/strat_05_consistency_risk.py | Strat05_Consistency_Risk | PENDING | - | - | Consistency + risk overlay |
| analysis_v2/strategies/legacy/strat_06_multifactor_quantile.py | Strat06_MultiFactor_Quantile | PENDING | - | - | Multifactor quantile |
| analysis_v2/strategies/legacy/strat_07_peg_growth_rsrs.py | Strat07_PEG_Growth_RSRS | PENDING | - | - | PEG + growth + RSRS |
| analysis_v2/strategies/legacy/strat_08_pb_poe_ma.py | Strat08_PB_POE_MA | PENDING | - | - | PB + POE + MA |
| analysis_v2/strategies/legacy/strat_09_high_growth_peg.py | Strat09_HighGrowth_PEG | PENDING | - | - | High growth + PEG |
| analysis_v2/strategies/legacy/strat_10_three_round_screen.py | Strat10_ThreeRound_Screen | PENDING | - | - | Three-round screening; path-dependent, algorithm-only likely |
| analysis_v2/strategies/legacy/strat_11_pb_value_dual_stop.py | Strat11_PBValue_DualStop | PENDING | - | - | Dual stop-loss; path-dependent |
| analysis_v2/strategies/legacy/strat_12_breadth_gated_position.py | Strat12_BreadthGatedPosition | PENDING | - | - | Breadth path-dependent; may need REJECTED |
| analysis_v2/strategies/legacy/strat_13_dividend_stability_screen.py | Strat13_DividendStability | PENDING | - | - | Dividend stability screen |
| analysis_v2/strategies/legacy/strat_14_smallcap_v2.py | Strat14_SmallCapV2 | PENDING | - | - | Small-cap V2 |
| analysis_v2/strategies/legacy/strat_15_low_pb_baseline.py | Strat15_LowPBBaseline | PENDING | - | - | Low PB baseline |
| analysis_v2/strategies/legacy/strat_16_freeze_stop.py | Strat16_FreezeStop | PENDING | - | - | Freeze stop-loss; path-dependent |
| analysis_v2/strategies/legacy/strat_17_normal_only.py | Strat17_NormalOnly | PENDING | - | - | Normal-only filter |
| analysis_v2/strategies/legacy/strat_18_reduce_position.py | Strat18_ReducePosition | PENDING | - | - | Reduce position; path-dependent |
| analysis_v2/strategies/legacy/strat_19_quality_defense.py | Strat19_QualityDefense | PENDING | - | - | Quality + defense |
<!-- END SHIM TABLE -->

## Refs

(No DONE/IN_PROGRESS entries yet — register is empty-state skeleton.)

## Status State Machine

```
        PENDING  ── PR (start work) ──>  IN_PROGRESS
                                            │
                              ┌─────────────┴─────────────┐
                              ▼                           ▼
                            DONE                  REJECTED
                       (SHIM marker in code)    (decision: keep code)
```

State transitions are committed in P-x PRs. Each transition updates
`version` and `commit` columns in the table above and adds an entry to
the Refs section.
