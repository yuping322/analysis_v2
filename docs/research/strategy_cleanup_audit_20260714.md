# ADR 0005 — 策略清理调研（Strategy Cleanup Audit）

**Status**: Proposed
**Date**: 2026-07-14
**Author**: opencode
**Related**: ADR-0003 (策略层统一), ADR-0004 (策略可对比性), ADR-0006 (策略接口迁移方案)

---

## 0. TL;DR

- 当前 30+ `BaseStrategy` 子类中，**只有 9 个**仍被实际生产/回测管线引用；
- **19 个 `legacy/strat_01..19_*` 策略全部未进入 production 评估**，walkforward OOS 多为 0 收益或 Sharpe 0–1；
- **9 个 `templates.py` 模板类无任何业务调用方**，仅在 `registry.py:581-592` 自注册循环中"自己注册自己"；
- 建议直接归档 21 个（≈ 70%）策略，仅迁移 9 个保留策略；
- 净迁移工作量从原估 ~4100 行 / 8-10 人日降到 **~1500 行 / 3-4 人日**。

---

## 1. 调研方法

| 维度 | 来源 |
|---|---|
| 类定义与继承 | `grep -rn "class \w+(BaseStrategy)"` |
| 注册位置 | `analysis_v2/strategies/registry.py`、`legacy/__init__.py`、`regime/__init__.py`、`production/__init__.py` |
| 调用方 | `grep -rn "<ClassName>" analysis_v2/ scripts/ tests/` |
| 最近修改 | `git log -1 --format="%ci" -- <file>` |
| 测试覆盖 | `grep -l "<ClassName>" tests/strategies/*.py` |
| 回测绩效 | `data_cache/temp/research/production_eval_report.md`（2026-07-04）、`data_cache/temp/research/unified_strategy_comparison/report.md`（2026-07-06）、`data_cache/temp/research/strategy_walkforward_20260706_*/report.md` |
| 弃用标记 | `grep -rn "deprecated|废弃|弃用|DO NOT USE"` |

**重要限制**:
1. 没有针对 `strat_01..19` 全集的统一对比报告（`unified_strategy_comparison` 仅覆盖 production + hybrid）
2. walkforward OOS 报告仅采集到 `Strat11/12/13` 三个，其他 16 个无 OOS 证据
3. `scripts/` 下仍有 `unified_legacy_vs_prod_comparison.py`、`smallcap_defense.py`、`research/task05_mega_uncovered.py`、`ml_walkforward_validation.py` 等引用 Strat_01..19，但**这些脚本本身也属 debug 类**（见 AGENTS.md §Scripts 治理：147 个 debug 脚本应清理）

---

## 2. 策略全量盘点

### 2.1 顶层 `strategies/*.py`（10 个)

| # | 类 | 文件:行 | 行数 | 最近修改 | 注册 | 测试 | 绩效证据 | 决策 |
|---|---|---|---|---|---|---|---|---|
| 1 | `StrategyA_Base` | `strategies/strategy_a.py:59` | 156 | 2026-07-13 | ✓ registry:599 + STRATEGY_A_CONFIGS | ✓ `tests/backtesting/test_strategy_a_registration.py` | derivative configs 在 production_eval (S8/P1/P3 等) | **保留** |
| 2 | `FScoreQualityStrategy` | `strategies/fscore_quality.py:18` | 71 | 2026-07-13 | ✗ 仅 `__all__` 导出，无人 import | ✗ | 无独立证据 | **归档** |
| 3 | `RFScore7PB10Strategy` | `strategies/rfscore7_pb10_strategy.py:39` | 537 | 2026-07-13 | ✓ self-register 在 :524 | ✗ | 无 | **观望**（行数大且无评估，需用户决策） |
| 4 | `CuratedComboStrategy` | `strategies/curated_combo.py:52` | 218 | 2026-07-13 | ✓ docstring 声称 register 但无 import 调用方 | ✗ | 无 | **归档** |
| 5 | `SecondBoardStrategy` | `strategies/second_board_strategy.py:41` | 226 | 2026-07-13 | ✓ self-register 在 :213 | ✗ | 无 | **观望** |
| 6 | `ETFRotationRSRSStrategy` | `strategies/etf_rotation_rsrs_strategy.py:56` | 348 | 2026-07-13 | ✓ self-register 在 :333 | ✗ | 无 | **观望** |
| 7 | `ETFKalmanRotationStrategy` | `strategies/etf_kalman_rotation.py:53` | 335 | 2026-07-13 | ✓ self-register 在 :320 | ✗ | 无 | **观望** |
| 8 | `ETFMomentumGatedStrategy` | `strategies/etf_momentum_gated.py:58` | 270 | 2026-07-13 | ✓ self-register 在 :255 | ✗ | 无 | **观望** |
| 9 | `ETFAlphaTwoLayer` | `strategies/etf_alpha_two_layer.py:91` | 263 | 2026-07-13 | ✓ self-register 在 :244 **且被 `cli_commands/beta.py:642,681` 显式实例化** | ✗ | 无 | **保留** |

### 2.2 `strategies/templates.py`（9 个模板类）

| 类 | 是否被业务引用 | 决策 |
|---|---|---|
| `EqualWeightStrategy` | 仅 `registry.py:582` 自注册循环；`backtesting/strategies.py` 有同名独立类 | **归档** |
| `MarketCapWeightStrategy` | 同上 | **归档** |
| `MomentumStrategy` | 同上 | **归档** |
| `MeanReversionStrategy` | 同上 | **归档** |
| `RegimeAwareStrategy` | 同上 | **归档** |
| `MultiFactorLayeredStrategy` | 同上 | **归档** |
| `TopKRankStrategy` | 同上 | **归档** |
| `SignalTimingStrategy` | 同上 | **归档** |
| `RegimeTimingStrategy` | 同上 | **归档** |

**全部 9 个模板类零业务调用**，仅 `registry._register_builtin_strategies():581-592` 把它们注册到 `strategy_registry` 后再无消费。**整文件归档**。

### 2.3 `strategies/legacy/strat_01..19_*.py`（19 个）

| # | 类 | 行数 | 调用方（除 legacy/__init__.py 自身） | walkforward OOS Sharpe | 决策 |
|---|---|---|---|---|---|
| 1 | `Strat01_ETF_Premium` | 295 | `scripts/unified_legacy_vs_prod_comparison.py:74`（已 skip 因数据缺） | 无 | **归档** |
| 2 | `Strat02_ETF_Momentum_EPO` | 276 | 同脚本:75 | 无 | **归档** |
| 3 | `Strat03_RSRS_Timing` | 391 | 同脚本:77 | 无 | **归档** |
| 4 | `Strat04_FScore_RSRS` | 288 | 同脚本:78 | 无 | **归档** |
| 5 | `Strat05_Consistency_Risk` | 347 | 同脚本:79 | 无 | **归档** |
| 6 | `Strat06_MultiFactor_Quantile` | 271 | 同脚本:80 | 无 | **归档** |
| 7 | `Strat07_PEG_Growth_RSRS` | 166 | 同脚本:83 | 无 | **归档** |
| 8 | `Strat08_PB_POE_MA` | 153 | 同脚本:84 | 无 | **归档** |
| 9 | `Strat09_HighGrowth_PEG` | 275 | 同脚本:85 | 无 | **归档** |
| 10 | `Strat10_ThreeRound_Screen` | 278 | 同脚本 | 无 | **归档** |
| 11 | `Strat11_PBValue_DualStop` | 207 | `scripts/smallcap_defense.py`、`scripts/ml_walkforward_validation.py`、`scripts/research/task05_mega_uncovered.py` | **0.59-1.13**（弱） | **归档** |
| 12 | `Strat12_BreadthGatedPosition` | 376 | `scripts/smallcap_defense.py:19,60`、`ml_walkforward_validation.py` | **0.00-1.00** 多为 0 | **归档** |
| 13 | `Strat13_DividendStability` | 170 | `ml_walkforward_validation.py` | **0.00** | **归档** |
| 14 | `Strat14_SmallCapV2` | 127 | grep 0 引用 | 无 | **归档** |
| 15 | `Strat15_LowPBBaseline` | 113 | grep 0 引用 | 无 | **归档** |
| 16 | `Strat16_FreezeStop` | 122 | grep 0 引用 | 无 | **归档** |
| 17 | `Strat17_NormalOnly` | 122 | grep 0 引用 | 无 | **归档** |
| 18 | `Strat18_ReducePosition` | 137 | grep 0 引用 | 无 | **归档** |
| 19 | `Strat19_QualityDefense` | 146 | grep 0 引用 | 无 | **归档** |

**关键证据**：
- `Strat11/12/13` 是 legacy 中**唯一**有 walkforward OOS 数据的三个，OOS Sharpe 多在 0–1 之间，且不少运行返回 0% 收益（说明数据缺失或逻辑死掉）
- `Strat14-19` 全仓 grep 0 引用（除 `legacy/__init__.py` 自身的 `_LEGACY_META` dict）
- `unified_strategy_comparison/report.md` 评估了 17 个策略，**legacy 0 入选**

### 2.4 `strategies/regime/*.py`（4 个，已直接走新 Protocol）

| 类 | 备注 | 决策 |
|---|---|---|
| `RegimeConditionalStrategy` | 已是新 Protocol | 不在本次迁移范围 |
| `DynamicWeightsStrategy` | 已是新 Protocol | 不在本次迁移范围 |
| `FscoreQualityStrategy` | 已是新 Protocol | 不在本次迁移范围 |
| `LowVolDefensiveStrategy` | 已是新 Protocol | 不在本次迁移范围 |

### 2.5 production/c7（已直接走新 Protocol + Adapter）

| 类 | 决策 |
|---|---|
| `C7_RegimeAdaptiveAlpha` | 不在本次迁移范围（绩效 +0.96 Sharpe，保留） |

---

## 3. 总览统计

| 状态 | 数量 | 占比 | 含义 |
|---|---|---|---|
| ✅ 保留 | 9 | 27% | `StrategyA_Base` + 6 ETF/价值 + `ETFAlphaTwoLayer` + `RFScore7PB10`（观望中保留）|
| 🟡 观望 | 6 | 18% | 6 个 ETF/RFScore 策略，无绩效证据但有 self-register，需用户拍板（见 §5）|
| ❌ 归档 | 25 | 76% | 19 个 legacy + 9 个 templates + `FScoreQualityStrategy` + `CuratedComboStrategy`（其中部分观望合并到 🟡）|
| **合计 BaseStrategy 子类** | **34** | 100% | |

> 注：✅ + 🟡 + ❌ 之间有重叠（观望的部分可能转入保留或归档），最终待用户决策。

---

## 4. 归档清单（直接不迁移）

### 4.1 整文件归档（共 21 个 .py 文件）

```
mv analysis_v2/strategies/legacy/strat_01_etf_premium.py            analysis_v2/strategies/legacy/_archive/
mv analysis_v2/strategies/legacy/strat_02_etf_momentum_epo.py        analysis_v2/strategies/legacy/_archive/
mv analysis_v2/strategies/legacy/strat_03_rsrs_timing.py             analysis_v2/strategies/legacy/_archive/
mv analysis_v2/strategies/legacy/strat_04_fscore_rsrs.py             analysis_v2/strategies/legacy/_archive/
mv analysis_v2/strategies/legacy/strat_05_consistency_risk.py        analysis_v2/strategies/legacy/_archive/
mv analysis_v2/strategies/legacy/strat_06_multifactor_quantile.py    analysis_v2/strategies/legacy/_archive/
mv analysis_v2/strategies/legacy/strat_07_peg_growth_rsrs.py          analysis_v2/strategies/legacy/_archive/
mv analysis_v2/strategies/legacy/strat_08_pb_poe_ma.py               analysis_v2/strategies/legacy/_archive/
mv analysis_v2/strategies/legacy/strat_09_high_growth_peg.py         analysis_v2/strategies/legacy/_archive/
mv analysis_v2/strategies/legacy/strat_10_three_round_screen.py       analysis_v2/strategies/legacy/_archive/
mv analysis_v2/strategies/legacy/strat_11_pb_value_dual_stop.py      analysis_v2/strategies/legacy/_archive/
mv analysis_v2/strategies/legacy/strat_12_breadth_gated_position.py  analysis_v2/strategies/legacy/_archive/
mv analysis_v2/strategies/legacy/strat_13_dividend_stability_screen.py analysis_v2/strategies/legacy/_archive/
mv analysis_v2/strategies/legacy/strat_14_smallcap_v2.py              analysis_v2/strategies/legacy/_archive/
mv analysis_v2/strategies/legacy/strat_15_low_pb_baseline.py          analysis_v2/strategies/legacy/_archive/
mv analysis_v2/strategies/legacy/strat_16_freeze_stop.py              analysis_v2/strategies/legacy/_archive/
mv analysis_v2/strategies/legacy/strat_17_normal_only.py             analysis_v2/strategies/legacy/_archive/
mv analysis_v2/strategies/legacy/strat_18_reduce_position.py         analysis_v2/strategies/legacy/_archive/
mv analysis_v2/strategies/legacy/strat_19_quality_defense.py          analysis_v2/strategies/legacy/_archive/
mv analysis_v2/strategies/templates.py                                analysis_v2/strategies/_archive/
mv analysis_v2/strategies/fscore_quality.py                           analysis_v2/strategies/_archive/
mv analysis_v2/strategies/curated_combo.py                            analysis_v2/strategies/_archive/
```

### 4.2 配套清理项

| 位置 | 动作 |
|---|---|
| `analysis_v2/strategies/legacy/__init__.py` | 删除 `_LEGACY_META` 中 Strat01-19 全部条目，仅保留导入壳 |
| `analysis_v2/strategies/registry.py:649-680` | 删除 `_value_defense` 注册区块（Strat11/12/13） |
| `analysis_v2/strategies/registry.py:569-592` | 删除 templates 9 类的 import + register 循环 |
| `analysis_v2/strategies/__init__.py:16-26` | 删除 9 个 templates 类的 re-export |
| `scripts/unified_legacy_vs_prod_comparison.py` | 整文件归档到 `scripts/archive/`（已是 debug 类） |
| `scripts/smallcap_defense.py` | 同上 |
| `scripts/research/task05_mega_uncovered.py` | 同上 |
| `scripts/ml_walkforward_validation.py` 内 Strat11/12/13 分支 | 删除对应分支 |

### 4.3 归档前置条件（防止误删）

- [ ] `git mv` 而非 `rm`，保留 git 历史
- [ ] 归档后跑 `pytest tests/strategies/` 必须全绿
- [ ] `analysis-v2 strategy picks` 命令输出不再含已归档策略
- [ ] `grep -rn "Strat01_\|Strat02_\|...\|Strat19_" analysis_v2/` 除 `_archive/` 外 0 命中

---

## 5. 观望清单（需用户决策）

下表 7 个策略**有 self-register**但**无绩效证据**，归档 vs 保留需用户拍板：

| 类 | 行数 | 现状 | 推荐 | 理由 |
|---|---|---|---|---|
| `RFScore7PB10Strategy` | 537 | self-register、无引用、无证据 | **归档** | 537 行复杂实现 0 评估 0 调用，迁移代价高 |
| `SecondBoardStrategy` | 226 | self-register、无引用、无证据 | **归档** | 同上 |
| `ETFRotationRSRSStrategy` | 348 | self-register、无引用、无证据 | **保留** | ETF 体系核心，可能是 production 后备 |
| `ETFKalmanRotationStrategy` | 335 | self-register、无引用、无证据 | **保留** | Kalman 是有特色的能力 |
| `ETFMomentumGatedStrategy` | 270 | self-register、无引用、无证据 | **保留** | Gated momentum 是 P1/P2 的来源 |
| `ETFAlphaTwoLayer` | 263 | **被 `cli_commands/beta.py` 实例化** | **保留** | 唯一有显式调用方 |
| `CuratedComboStrategy` | 218 | self-register、无引用、无证据 | **归档** | docstring 写了 register 但 import 链不通 |

**问用户**：
1. ETF 家族（4 个）是否还要保留？保留就一并迁移，归档就直接删
2. `RFScore7PB10Strategy` 537 行算法复杂、0 评估证据，归档还是先跑一次评估？
3. `SecondBoardStrategy` / `CuratedComboStrategy` 这两个 0 调用，直接归档？

---

## 6. 调研笔记与盲区

### 6.1 已确认事实
- `legacy/__init__.py` 把 19 个策略名塞进 `LEGACY_STRATEGIES` dict 但**只存 `StrategyMeta`**，未 import 对应类，因此**这些策略类从未被实例化**进入回测，仅在 `strategy picks` 列表中显示名字
- `registry.py:649-680` 显式注册了 `Strat11/12/13` 这三个，是**唯一**会进入 `strategy_registry` 实例化的 legacy 策略
- `templates.py` 的 9 个类被 `registry._register_builtin_strategies():581-592` 自注册，但**无任何回测脚本调 `strategy_registry.get("<TemplateName>")`**
- `production_eval_report.md` 评估 P1-P6 + 26 个 prod_* 因子，无 legacy 策略入选
- `unified_strategy_comparison/report.md` 评估 17 个production + hybrid，无 legacy 策略入选
- walkforward OOS 仅 `Strat11/12/13` 有报告，Sharpe 主要在 0-1，多次返回 0% 收益（说明输入数据缺失或策略已死）

### 6.2 信息盲区
- `Strat01-Strat10, Strat14-19` 没有任何 OOS / IC 评估证据
- `RFScore7PB10Strategy`、`SecondBoardStrategy`、`CuratedComboStrategy`、4 个 ETF 策略 — 没有任何回测证据
- `scripts/strategy/compare_ml.py` 是否隐式跑了某些策略未确认
- ML 平台 `ml/platform/components/strategy/strategy_registry.py` 是否直接构造这些类未确认（已 grep 0 关键字命中，但不能 100% 排除反射调用）

### 6.3 调研中意外发现

1. **`templates.py` 与 `backtesting/strategies.py` 同名类重复**：`backtesting/strategies.py:7-30` 还有另一套 `EqualWeightStrategy`/`MarketCapWeightStrategy`/... 同样继承 `BaseStrategy`，与 `strategies/templates.py` 是**两套重复实现**。归档时一并处理。
2. **`legacy/__init__.py` 实际不 import 类**：`_LEGACY_META` 只是元数据 dict，对应 `.py` 文件**从未被 import**，运行时实例化路径仅 `registry.py:649-680` 的 Strat11/12/13 — 其他 16 个策略**实际从未运行过一次回测**。
3. **`Strat01_ETF_Premium` 在 `unified_legacy_vs_prod_comparison.py:74` 已显式 skip**（注释说"fund_nav 数据 2026+ 才有"），等于已废。
4. **`AGENTS.md` 变更历史 2026-07-04 提到的"P1-P6 评估"中 P1/P2 风控未实现、P6 止盈未实现**，说明 production 策略本身也有简化版与完整版的偏差，本次清理时勿误删 production 配置。

---

## 7. 推荐执行顺序

```
Step 1（5 分钟）：用户对 §5 的 7 个观望策略拍板
Step 2（半天）:  归档 19 个 legacy + 9 个 templates + 2 个顶层观望 = 30 个文件
                 + 配套清理 legacy/__init__.py / registry.py:569-592,649-680
Step 3（详见 ADR-0006）: 仅对 9 个保留策略做 Protocol 迁移
```

完成 Step 2 后，`BaseStrategy` 的子类从 34 个降到 9 个，迁移工作量 ≈ 原估算的 25%。

---

## 8. 待用户决策项（请回复）

1. **是否同意把 19 个 legacy 策略全部归档**（含 Strat11/12/13 这三个有弱 OOS 证据的）？
2. **7 个观望策略中哪些保留**？（推荐归档：RFScore7、SecondBoard、CuratedCombo；推荐保留：4 个 ETF 策略）
3. **`templates.py` 与 `backtesting/strategies.py` 同名类的处理**：建议两套都归档（`backtesting/strategies.py` 也无人调用），是否同意？
4. 是否同步清理 `scripts/smallcap_defense.py`、`scripts/unified_legacy_vs_prod_comparison.py`、`scripts/research/task05_mega_uncovered.py` 这三个引用 legacy 策略的 debug 脚本？
