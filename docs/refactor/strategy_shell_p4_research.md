# Strategy Shell P4 Research — M0a output

> This file is the M0a (doc gate) research output, required by
> ``tests/strategies/test_p4_research_in_place.py``.
> Research entries were filled after P0-c1 (FScoreQuality) landed,
> per improvement I4 §v2 修订 ("M0a 在 P0-c1 之后启动").

## Per-strategy research

Each entry covers: classification, field sufficiency (P0-P3), shellability
assessment, and ROI estimate for migration.

### legacy 19 — Individual Research

#### strat_01_etf_premium (Strat01_ETF_Premium)

- 分类: **[x] 必留代码** — ETF premium/discount scanning is event-based; scans all ETFs daily, computes `premium = price / NAV - 1`, adaptive least_premium threshold. Not expressible as static factor weights.
- P0-P3 字段是否足够: **不够** — needs real-time NAV pricing + adaptive threshold logic
- 壳化建议: **REJECTED** — algorithm-only, keep code. May wrap with metadata for discoverability but no declarative shell.
- ROI: N/A

#### strat_02_etf_momentum_epo (Strat02_ETF_Momentum_EPO)

- 分类: **[x] 必留代码** — EPO (Expected-Prescient Optimization) portfolio optimization with covariance shrinkage. Math-heavy custom allocator.
- P0-P3 字段是否足够: **不够** — needs EPO solver, covariance estimation, shrinkage parameters
- 壳化建议: **REJECTED** — algorithm-only, keep code. The momentum score computation could be extracted as a factor, but allocation is algorithm-driven.
- ROI: N/A

#### strat_03_rsrs_timing (Strat03_RSRS_Timing)

- 分类: **[x] 必留代码** — RSRS (Rescaled Range Slope) resistance + state machine hysteresis + dynamic stop-loss. Complex timing model.
- P0-P3 字段是否足够: **不够** — RSRS computation, hysteresis state machine, dynamic stop thresholds
- 壳化建议: **REJECTED** — algorithm-only. RSRS signal can be a factor, but the timing gate + stop logic is path-dependent.
- ROI: N/A

#### strat_04_fscore_rsrs (Strat04_FScore_RSRS)

- 分类: **[ ] 因子+择时阀门** — F-Score 9-signal screening + RSRS timing gate + industry exclusion. The F-Score portion IS factor-based; RSRS gate is an overlay candidate.
- P0-P3 字段是否足够: **半够** — F-Score screen → `directional_weights` OK. RSRS gate needs regime overlay (already implemented). Industry exclusion needs `universe_filter` overlay (M5 prerequisite).
- 壳化建议: **P4-deferred** — factor portion shellable now; RSRS + industry portions deferred to overlays (M4 calendar/regime + M5 universe). Wait for M4+M5 before shelling.
- 新字段需求: 无（已有 overlay 覆盖）
- ROI: 中（~200 lines saved if M4+M5 both pass）

#### strat_05_consistency_risk (Strat05_Consistency_Risk)

- 分类: **[x] 必留代码** — Micro-cap selection + consistency ratio (Bollinger band on return dispersion) + bull/bear MA gate + earnings season filter. Multiple path-dependent gates.
- P0-P3 字段是否足够: **不够** — consistency ratio is a custom metric computed over rolling windows; Bollinger band gate; earnings season filter
- 壳化建议: **REJECTED** — algorithm-only. Consistency metric could be a factor, but the multi-gate logic + earnings filter is path-dependent.
- ROI: N/A

#### strat_06_multifactor_quantile (Strat06_MultiFactor_Quantile)

- 分类: **[ ] 多段筛选** — Quantile-based chain: profit_growth top 10% → EBIT top 40% → sort by market_cap ascending → EPS > 0 filter. Multi-stage screening with different quantile thresholds.
- P0-P3 字段是否足够: **不够** — needs `pipeline` field (multi-stage sequential screening with different quantile thresholds per stage)
- 新字段需求: `pipeline: list[dict]` (sequential screening stages)
- 壳化建议: **P4-deferred** — needs I7 new field `pipeline`. ROI questionable (1 strategy). If N≥2 strategies need pipeline, add field; otherwise REJECTED.
- ROI: 低（~150 lines, but new field cost high）

#### strat_07_peg_growth_rsrs (Strat07_PEG_Growth_RSRS)

- 分类: **[x] 因子+止损** — PEG + growth composite screen + RSRS timing. Multi-step screen (growth → PEG → market_cap sort) + RSRS gate.
- P0-P3 字段是否足够: **不够** — multi-step screen not expressible as single rank composite; RSRS gate is path-dependent
- 壳化建议: **REJECTED** — similar to strat_04 but more screen-heavy. Keep as code.
- ROI: N/A

#### strat_08_pb_poe_ma (Strat08_PB_POE_MA)

- 分类: **[ ] 因子+择时阀门** — `score = ROE - PB` composite + dual MA buy signal (price > MA60 AND MA10 > MA60).
- P0-P3 字段是否足够: **够** — `directional_weights={roe_ttm: 1, pb_ratio: -1}` + `weight_compose=equal` + MA signal via `breadth_gate` overlay (MA crossover as breadth metric). OR: regime overlay for MA crossover.
- 壳化建议: **P4-immediate** — dual MA buy signal can be a regime overlay (or breadth_gate). Factor portion is trivially shellable.
- 新字段需求: 无（`breadth_gate` dict or `regime_cash_gate` already exist）
- ROI: 高（~100 lines saved）

#### strat_09_high_growth_peg (Strat09_HighGrowth_PEG)

- 分类: **[ ] 多段筛选** — Revenue YoY ≥ 15% → non-recurring profit growth > 0 → PEG ≤ 1 → PE in (0, 30] → non-recurring profit > 0 → sort by market_cap ascending. Sequential boolean filter chain.
- P0-P3 字段是否足够: **不够** — needs `pipeline` field (sequential AND-filter chain, not rank composite). Alternatively, encode each condition as a 0/1 factor and use `min_factors_required` with threshold.
- 新字段需求: `pipeline` or threshold-per-factor encoding
- 壳化建议: **P4-deferred** — wait for pipeline field decision (N≥2 threshold). Could alternatively express as `directional_weights` with per-factor threshold via `config` dict.
- ROI: 低-中

#### strat_10_three_round_screen (Strat10_ThreeRound_Screen)

- 分类: **[x] 必留代码** — Three sequential screening rounds with different conditions each. Path-dependent: round 2 depends on round 1 survivors. Each round has different factor sets and thresholds.
- P0-P3 字段是否足够: **不够** — sequential dependency between rounds + different factor sets per round
- 新字段需求: `pipeline` (with inter-round dependency)
- 壳化建议: **REJECTED** — path-dependent, keep code.
- ROI: N/A

#### strat_11_pb_value_dual_stop (Strat11_PBValue_DualStop)

- 分类: **[x] 因子+止损** — PB value composite + dual stop-loss (trailing stop + time-based stop). The PB selection is factor-based; dual stop is path-dependent.
- P0-P3 字段是否足够: **不够** — needs `stop_loss_chains` field (sequence of stop conditions with carry-forward state)
- 新字段需求: `stop_loss_chains: list[dict[str, Any]]`
- 壳化建议: **P4-deferred** — factor portion shellable now, stop-loss portion needs new field. Wait for I7 field governance decision.
- ROI: 中（~100 lines if stop-loss field materializes）

#### strat_12_breadth_gated_position (Strat12_BreadthGatedPosition)

- 分类: **[x] 必留代码** — 4-tier breadth gate (zt_count based) that determines position size (0% / 25% / 50% / 100%). Multi-tier position scaling is path-dependent and depends on real-time breadth state.
- P0-P3 字段是否足够: **不够** — 4-tier scaling not expressible; `breadth_gate` only supports single threshold + cash_pct
- 壳化建议: **REJECTED** — keep code. Multi-tier breadth gating is too complex for declarative form.
- ROI: N/A

#### strat_13_dividend_stability_screen (Strat13_DividendStability)

- 分类: **[x] 纯因子壳化** — Small-cap filter + dividend_stability > 0 + dividend_yield > 2% + PB < 1.5. Multi-condition AND screen but no sequential dependency; could be expressed as factor composite.
- P0-P3 字段是否足够: **够** — each condition → z-score/rank → directional_weights. OR: 0/1 "pass" factors with `min_factors_required=N`.
- 壳化建议: **P4-immediate** — pure factor composite with threshold encoding via config.
- 新字段需求: 无
- ROI: 高（~100 lines saved）

#### strat_14_smallcap_v2 (Strat14_SmallCapV2)

- 分类: **[x] 纯因子壳化** — ROE > 6 / PB < 2.5 / PE < 30 → hold top-8 by market_cap ascending. Simple multi-condition AND filter, all conditions are fundamental ratios.
- P0-P3 字段是否足够: **够** — encode criteria as 0/1 pass factors → directional_weights → top_k=8. Or z-score composite of ROE/PB/PE with sign-based direction.
- 壳化建议: **P4-immediate** — trivially shellable.
- 新字段需求: 无
- ROI: 高（~80 lines saved）

#### strat_15_low_pb_baseline (Strat15_LowPBBaseline)

- 分类: **[x] 纯因子壳化** — PB < 1.5 / PE < 20 → hold top-15 by market_cap ascending. Simplest strategy in the set.
- P0-P3 字段是否足够: **够** — `directional_weights={pb_ratio: -1, pe_ratio: -1}` with `top_k=15` + `standardize=rank_pct`.
- 壳化建议: **P4-immediate** — trivially shellable.
- 新字段需求: 无
- ROI: 高（~70 lines saved）

#### strat_16_freeze_stop (Strat16_FreezeStop)

- 分类: **[x] 必留代码** — zt_count < 30 → halt trading entirely (freeze). Stateful stop mechanism, not expressible as declarative weight manipulation.
- P0-P3 字段是否足够: **不够** — stateful stop condition
- 壳化建议: **REJECTED** — keep code. Freeze stop is a trading halt, not a weight overlay.
- ROI: N/A

#### strat_17_normal_only (Strat17_NormalOnly)

- 分类: **[x] 必留代码** — zt_count < 50 → halt. Same as freeze_stop with different threshold.
- P0-P3 字段是否足够: **不够** — same as strat_16
- 壳化建议: **REJECTED** — keep code.
- ROI: N/A

#### strat_18_reduce_position (Strat18_ReducePosition)

- 分类: **[x] 必留代码** — zt_count 30-50 → 50% position. Multi-tier position scaling.
- P0-P3 字段是否足够: **不够** — same as strat_12
- 壳化建议: **REJECTED** — keep code.
- ROI: N/A

#### strat_19_quality_defense (Strat19_QualityDefense)

- 分类: **[x] 纯因子壳化** — ROE > 8 / debt_ratio < 0.6 / cash_quality > 0.8. Triple-condition AND filter, all are fundamental metrics.
- P0-P3 字段是否足够: **够** — `directional_weights={roe_ttm: 1, debt_ratio: -1, cash_quality: 1}` + threshold encoding.
- 壳化建议: **P4-immediate** — trivially shellable as factor composite.
- 新字段需求: 无
- ROI: 高（~80 lines saved）

### ETF 7 — Individual Research

#### etf_rotation (ETFRotation_Beta / ETFRotation_BetaAlpha)

- 分类: **[x] 必留代码** — ETF rotation with beta/alpha decomposition. Uses Strategy protocol, not BaseStrategy. Complex rotation algorithm with beta rank + alpha overlay + correlation-based allocation.
- P0-P3 字段是否足够: **不够** — custom rotation algorithm
- 壳化建议: **REJECTED** — keep as Strategy protocol. No BaseStrategy subclass to migrate.
- ROI: N/A

#### etf_rotation_rsrs_strategy (ETFRotationRSRSStrategy)

- 分类: **[x] 必留代码** — RSRS resistance-based ETF rotation. Signal computation is the core IP (RSRS resistance slope).
- P0-P3 字段是否足够: **不够** — RSRS computation not factorized
- 壳化建议: **REJECTED** — algorithm-only (similar to strat_03). RSRS could be a factor, then rotation shell.
- ROI: N/A

#### etf_momentum_gated (ETFMomentumGatedStrategy)

- 分类: **[ ] 因子壳化** — Pure momentum ranking across 27 ETFs + timing gate. The momentum scoring is factor-based; gate is regime-style.
- P0-P3 字段是否足够: **够** — `directional_weights` with momentum factor + `regime_cash_gate` for timing gate.
- 壳化建议: **P4-immediate** — momentum factor + regime gate = shellable.
- 新字段需求: 无（但需要 momentum factor 已计算并缓存）
- ROI: 中（~150 lines saved）

#### etf_kalman_rotation (ETFKalmanRotationStrategy)

- 分类: **[x] 必留代码** — Kalman filter state model estimation per ETF. The Kalman filter is the core algorithm; cannot be declaratively expressed.
- P0-P3 字段是否足够: **不够** — Kalman state estimation
- 壳化建议: **REJECTED** — algorithm-only. Kalman output could be a factor, but the filter itself is code.
- ROI: N/A

#### etf_alpha_two_layer (ETFAlphaTwoLayer)

- 分类: **[x] 必留代码** — Two-layer: ETF rotation → sector → stock selection. Multi-layer pipeline with different factor sets at each layer.
- P0-P3 字段是否足够: **不够** — multi-layer architecture
- 新字段需求: `two_layer_rotation` or `layered_strategy` spec
- 壳化建议: **REJECTED** — keep code. Multi-layer architecture is too complex for declarative form.
- ROI: N/A

#### industry_rotation (IndustryRotationV1)

- 分类: **[x] 必留代码** — Industry-level rotation strategy. Implements Strategy protocol, not BaseStrategy. Already in whitelist as Strategy protocol.
- P0-P3 字段是否足够: N/A (different protocol)
- 壳化建议: **REJECTED** — Strategy protocol, keep as is.
- ROI: N/A

#### hybrid_rotation (HybridStrategy)

- 分类: **[x] 必留代码** — Hybrid asset-class rotation. Strategy protocol, not BaseStrategy. Already in whitelist.
- P0-P3 字段是否足够: N/A (different protocol)
- 壳化建议: **REJECTED** — Strategy protocol, keep as is.
- ROI: N/A

## Summary Statistics

| Category | Count | Strategies |
|---|---|---|
| **P4-immediate** (shellable now) | 7 | strat_08, strat_13, strat_14, strat_15, strat_19, curated_combo (P0-c6), etf_momentum_gated |
| **P4-deferred** (wait for fields) | 5 | strat_04 (M4+M5), strat_06 (pipeline), strat_09 (pipeline), strat_11 (stop_loss_chains), fscore_quality (DONE) |
| **REJECTED** (keep code) | 15 | strat_01-03, strat_05, strat_07, strat_10, strat_12, strat_16-18, etf_rotation, etf_rotation_rsrs, etf_kalman_rotation, etf_alpha_two_layer, industry_rotation, hybrid_rotation |

## New-field candidates

| candidate field | strategies needing it | ROI | risk |
|---|---|---|---|
| `pipeline` (sequential screening stages) | strat_06, strat_09, strat_10 | Low — 3 strategies but different stage semantics | High complexity; each pipeline stage has different factor set + threshold + operator; hard to unify |
| `stop_loss_chains` (multi-stop sequence) | strat_11, strat_16 | Medium — 2 strategies | Overlap with existing `stop_loss_config`; needs semantic disambiguation |

## M5 budget

| M | commit | Δ lines |
|---|---|---|
| M5 (P4) | ~5 | ~-500 (7 immediate) + ~-300 (5 deferred if fields materialize) |

## Assumptions

1. **P4-immediate strategies** can be shelled with existing P0 fields (no new StrategyMeta fields needed).
2. **pipeline field** is deferred until N≥2 strategies demonstrably need identical pipeline semantics — ROI uncertain.
3. **stop_loss_chains** may be subsumed by upgrading `stop_loss_config` to support multi-step; needs separate I7 field governance review.
4. ETF rotation (Strategy protocol) strategies are intentionally excluded — they represent a different execution model.
5. RSRS-based strategies (strat_03, strat_04, etf_rotation_rsrs) could become shellable IF RSRS is factorized as a standalone factor. This is a separate project (factor engineering, not strategy shell migration).

## Status

- 2026-07-15: Research completed (M0a doc gate). 7 strategies marked P4-immediate, 5 P4-deferred, 15 REJECTED.
