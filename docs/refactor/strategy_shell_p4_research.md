# Strategy Shell P4 Research — M0a output (skeleton)

> This file is the **skeleton** for the M0a (doc gate) output. It is
> required by ``tests/strategies/test_p4_research_in_place.py``. Real
> research entries are filled in **after** P0-c1 (which freezes the P0
> field set), per improvement I4 §v2 修订 ("M0a 在 P0-c1 之后启动").

## Per-strategy research (template)

Each of the 26 strategies below gets one entry. Template:

```
策略名: strat_NN_xxx
原文件: analysis_v2/strategies/legacy/strat_NN_xxx.py:line_start-line_end (LOC)
继承: BaseStrategy / Strategy protocol
依赖因子: [...]

[分类]
[ ] 纯因子壳化   (静态 directional_weights 即可)
[ ] 因子+择时阀门 (P2 universe_filter / regime_cash_gate 能壳)
[ ] 因子+止损     (需要新 stop_loss_chains 字段？)
[ ] 多段筛选     (需要新 pipeline 字段？)
[ ] 必留代码     (路径依赖，类不删)

[P0-P3 字段是否足够]
[ ] 完全够         → 标 P4-immediate
[ ] 够，但需新字段  → 列出字段名 + 用法
[ ] 不够           → 进 P4 必留代码清单，类不删

[壳化建议]
[bash 命令] 当 P4 启动时，第一步用此 metadata 替换源文件。
```

## Strategy list (TODO: research entries below)

### legacy 19 (PENDING M0a research)

- strat_01_etf_premium (Strat01_ETF_Premium)
- strat_02_etf_momentum_epo (Strat02_ETF_Momentum_EPO)
- strat_03_rsrs_timing (Strat03_RSRS_Timing)
- strat_04_fscore_rsrs (Strat04_FScore_RSRS)
- strat_05_consistency_risk (Strat05_Consistency_Risk)
- strat_06_multifactor_quantile (Strat06_MultiFactor_Quantile)
- strat_07_peg_growth_rsrs (Strat07_PEG_Growth_RSRS)
- strat_08_pb_poe_ma (Strat08_PB_POE_MA)
- strat_09_high_growth_peg (Strat09_HighGrowth_PEG)
- strat_10_three_round_screen (Strat10_ThreeRound_Screen)
- strat_11_pb_value_dual_stop (Strat11_PBValue_DualStop)
- strat_12_breadth_gated_position (Strat12_BreadthGatedPosition)
- strat_13_dividend_stability_screen (Strat13_DividendStability)
- strat_14_smallcap_v2 (Strat14_SmallCapV2)
- strat_15_low_pb_baseline (Strat15_LowPBBaseline)
- strat_16_freeze_stop (Strat16_FreezeStop)
- strat_17_normal_only (Strat17_NormalOnly)
- strat_18_reduce_position (Strat18_ReducePosition)
- strat_19_quality_defense (Strat19_QualityDefense)

### ETF 7 (PENDING M0a research)

- etf_rotation (ETFRotation_Beta / ETFRotation_BetaAlpha)
- etf_rotation_rsrs_strategy (ETFRotationRSRSStrategy)
- etf_momentum_gated (ETFMomentumGatedStrategy)
- etf_kalman_rotation (ETFKalmanRotationStrategy)
- etf_alpha_two_layer (ETFAlphaTwoLayer)
- industry_rotation (IndustryRotationV1)
- hybrid_rotation (HybridStrategy)

## New-field candidates (initially empty)

(Filled by M0a after P0-c1 lands.)

| candidate field | strategies needing it | ROI | risk |
|---|---|---|---|
| (none yet) | — | — | — |

## M5 budget (filled by M0a)

| M | commit | Δ lines |
|---|---|---|
| M5 (P4) | TBD | TBD |

(Currently 0/0 — M0a not started.)

## Status

- 2026-07-15: skeleton committed at M0-c1 (M0a doc gate). Research entries
  to be filled after P0-c1 freezes the P0 field set.
