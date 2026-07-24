# Analysis V2 → Short-Alpha Admission 策略贡献清单

> 目的：列出 analysis_v2（~172 个策略）中哪些可以贡献给 short-alpha-admission（~100 个策略）做每日线上 paper 运行，排除重复和不适合的。
>
> 日期：2026-07-24（2026-07-24 事实核对修订）
> 现状：short-alpha 现有 104 个注册策略（`forward_paper_candidates_v2.yaml`），其中 ~63 个 `build_*` 函数（40 个模块）+ 42 个 E5c YAML 变体 + 26 个 import_package（其中 6 个来自 analysis_v2）。家族覆盖：E5c、Industry Heat、LHB、Moneyflow、Small-cap、GDHS/zhihu、涨停生态、行业轮动、C7/Cascade/Regime、反弹、CGO、PEAD/SUE、PV 短周期、滚动 IC、MA 突破、趋势动量、MAX 彩票、微盘、S5、F7/F15。
>
> ⚠ **重要前置说明**（详见文末「事实核对修订」一节）：
> 1. short-alpha **不共享** analysis_v2 的运行时 FactorCache，只读本地 `data/factor_cache/e5c_embedded_v2/` parquet（默认由 embedded 公式自产）。接 S1-S6 等含有 analysis_v2 独有因子的策略，需先建立因子生产管线或新增 `ExistingE5CFactorSource` 类型的外部 artifact，**不仅是写 build 函数**。
> 2. **QVIX 数据缺口**：`xa_qvix500_mom10_amt_corr` 在 short-alpha 没有数据源。analysis_v2 的 C7 移植版即因缺 QVIX 而用 `close.pct_change(20)` 替代（`c7_regime_adaptive.py:20-28`）。S3_XaRisk / S6_Full / C5 依赖此因子，需先解决数据源。
> 3. 下文所有「回测数据」均以 analysis_v2 仓库自带结果文件为唯一来源（修正了 v1 文档中无据可查或与实仓回测矛盾的数字）。

---

## 判断标准

| 维度 | 要求 |
|------|------|
| 排除重复 | short-alpha 已导入或概念相同的策略不列 |
| 日频 | rebalance ≤ 5d，能每日出信号 |
| 池 | CSI1000 或全A |
| 持有期 | ≤ 20d，short-alpha 偏好 D5/D10 |
| 个股级 | 非 ETF 级策略 |

---

## 一、全新策略：short-alpha 完全无覆盖（28 个）

这组因子方向（价量稳定、跨资产动量、LLR 低位压缩、动态IC融合、成交量过滤择时、基本面增长质量、分红低波）在 short-alpha 没有对标。

### 1.1 new_factor 族（6 个）

| ID | 名称 | 因子配方 | 持有期 | 适合 short-alpha |
|----|------|---------|--------|-------------------|
| S1_CorrCore | 价量稳定核心 | corr_c10_amt20 | 5d/10d | ✅ 全新因子方向 |
| S2_ValStable | 价值稳定 | val_pb_amt_corr | 5d/10d | ✅ |
| S3_XaRisk | 跨资产风险调制 | xa_qvix500_mom10_amt_corr | 5d/10d | ✅ |
| S4_Composite | 综合多因子 | Corr40%+Val35%+Xa20%+LLR5% | 5d/10d | ✅ |
| S5_Quick | 简配价量价值 | Corr50%+ValPbCorr50% | 5d/10d | ✅ |
| S6_Full | 全因子综合 | Corr40%+Val30%+Xa20%+V34a10% | 5d/10d | ✅ |

**说明**：corr_c10_amt20（价格-成交额 10d 滚动相关系数稳定性）和 xa_qvix500_mom10_amt_corr（跨资产 vix 动量）在 short-alpha 没有任何对应因子。LLR（低位压缩）也完全正交。zero 与 `llr` 在 short-alpha 端零匹配。

**实现方式**：直接通过 analysis_v2 的 `FactorCache`（`analysis_v2/core/factor_cache.py:32`，存储在 `<repo>/data_cache/factors/<year>/<date>/factors_*.parquet`）读取因子面板，short-alpha 端按 weight z-score → top-N 输出信号。⚠ short-alpha 当前未挂载该因子数据源，需新增因子生产 artifact 或导入外部 parquet（参见「事实核对修订」）。

**回测数据**（来源：`scripts/strategy_a/results/master_comparison.md` 与 `scripts/strategy_b/results/comparison_report.md`，CSI1000 5d/10d 全周期）：

| 策略 | 5d 平均 Sharpe | 10d 平均 Sharpe | 年化收益(5d) | MDD(5d) | 备注 |
|------|---------------|-----------------|-------------|---------|------|
| S1_CorrCore | 0.70 | 0.79 | +14.2% | -18.9% | 修正前 v1 文档写的 1.26 无来源，实际 0.59-0.83 |
| S2_ValStable | 0.65 | 0.70 | +11.5% | -20.1% | 修正前 1.18 无来源，实际 0.65-0.78 |
| S3_XaRisk | 1.14 | 1.01 | +22.1% | -19.2% | QVIX bug 修复后；CSI1000 上最强新因子 |
| S4_Composite | 0.81 | 0.97 | +23.4% | -21.7% | 修正前 1.45 实为 S8_GrowthDefense 的数字 |
| S8_GrowthDefense（基线对照） | 1.45 | 1.28 | +26.7% | -28.1% | 老系统，signature Sharpe=1.45/1.28 |

> v1 清单中 S1-S4 的「Rank IC + LS Sharpe」数字属于未经核实的外部声明，已统一替换为 analysis_v2 自带回测结果。下一节及优先级相应调整。

### 1.2 fusion 族（4 个）

| ID | 名称 | 方法 | 持有期 |
|----|------|------|--------|
| F1_ICWeighted | IC 加权融合 | 8 因子 × 全期 IC 均值权重 | 5d/10d |
| F2_IRWeighted | IR 加权融合 | 8 因子 × IC/IC_std 权重 | 5d/10d |
| F3_RiskParity | 风险平价融合 | 8 因子等风险贡献 | 10d/20d |
| F4_RollingIC | 滚动 IC 加权 | 8 因子 × 最近 60d IC 动态权重 | 5d/10d |

**说明**：short-alpha 的 E5c 是 gate 门控 + alpha 等权（固定权重），但 short-alpha **已有** `rolling_ic_fusion.py`（F1/F2/F3 滚动 IC 加权融合）和 C7 中复用的 `_ic_to_weights`（70% 滚动 IC 加权）。因此：
- F1_ICWeighted（全期 IC 均值权重）确实是 short-alpha 未覆盖的方法，但**方法不算全新**，仅是已有动态加权法的另一种变体。
- F4_RollingIC 与 short-alpha 的 `rolling_ic_fusion` 概念高度重合，**应视为重复**而非全新——v1 文档 §三已把 `rolling_ic_fusion_v4` 标为重复，自相矛盾。建议把 F4 移到「重复」。

### 1.3 成交量过滤族（3 个）

| ID | 名称 | 逻辑 | 持有期 |
|----|------|------|--------|
| C1_VolumeFilter | 成交量过滤择时 | 按成交量百分位过滤，无因子排序 | 20d |
| C2_EnhancedRegime | 增强成交量过滤 | 双窗口区制检测 + 自适应成交量阈值 | 20d |
| C3_VFFactor | 成交量过滤+因子排序 | Volume filter 去劣 + S4_Composite 排序 | 5d/20d |

**说明**：short-alpha 的 gate 全是因子 z-score 门控，没有任何基于成交量的过滤择时策略。最推荐 C3_VFFactor（5d 持有 + 因子排序两层结构）。

### 1.4 基本面/分红族（4 个）

| ID | 名称 | 逻辑 | 持有期 |
|----|------|------|--------|
| P12_GrowthDefenseOpt | 增长+质量防御 | yoy_eps_q 60% + dim_quality 40% | 5d/10d/20d |
| P13_GrowthQualityLowVol | 成长质量低波 | yoy+dim+prod_amt_std+prod_pv_anomaly+prod_vwap | 5d/10d/20d |
| P11_DividendLowVol | 分红低波正交 alpha | f_score+cfp+bps+tata+gs_ret_std_20+beta_raw+liquidity | 20d |
| P10_QualityValue | 质量+价值 | F_SCORE 十分位 + PB 十分位 | 20d |

**说明**：这是 short-alpha 第一个基本面细分方向。⚠ P11_DividendLowVol此前在 short-alpha 的 `SOURCING_CLOSURE_20260720.md:17` 已被显式拒绝（"2018-2025 Sharpe 仅 0.267，太弱"），如无新证据**应从候选中剔除**或重新做 OOS 验证。P12 回测（2024-2026, 5d top-20, 0.3% cost）：+26.2% ann, Sharpe=0.97, MDD=-22.3%（来源：`analysis_v2/strategies/production/weights.py:385` 描述串）——但需注意 P12 信号 2025 年已显著退化（Sharpe 0.51 vs 2024 年的 0.97），见 `weights.py:386` 局限说明。

### 1.5 独立概念策略（3 个）

| ID | 名称 | 逻辑 | 持有期 |
|----|------|------|--------|
| P6_SecondSalaryV1 | 第二工资 | 4 稳定因子 + 2% 止盈 | 20d |
| P7_SizePremium | 市值 + 日历 | -circ_mv + 1月/4月空仓 | 5d |
| P4_BestV5 | 最佳 V5 | 21 因子混合权重 | 5d/20d |
| P5_CleanV1 | 精简 V1 | 10 因子去冗余等权 | 5d/10d/20d |

**说明**：P7 的日历效应（1月/4月空仓）在 short-alpha 没有。P4/P5 的 10-21 因子规模远超 short-alpha 的 3-8 因子。

### 1.6 single 单因子基线（5 个）

| ID | 名称 | 因子 |
|----|------|------|
| F1_CorrOnly | 价量稳定 | corr_c10_only |
| F2_CorrVol60 | 价量+成交量稳定 | corr_c10_vol60 |
| F3_ValPbCorr | 价值备选 | val_pb_corr_only |
| F4_LlrLow | 低位压缩观察 | llr_low_corr_amt |
| F5_V34a | 低位压缩苏醒 | v34a_simple |

**说明**：只有 short-alpha 上线了 new_factor 族的复合策略后，这些单因子才有参考意义。建议先不做，留作 baseline 后用。

### 1.7 独特 JQ 5d 组合（5 个）

| ID | 因子配方 | 可移植性 |
|----|---------|---------|
| month_end_effect | reversal + small_cap + low_amount | ✅ 独特的月末日历效应，`reb=5d` |
| wq_three_factors | vwap + volmom + debt | ✅ 独特的 WQ 三因子配方 |
| fusion_s5_v8_lhb | lhb_sentiment + lhb_buy_margin + flow + small_cap | ✅ LHB+量价 跨界融合，`reb=5d` |
| b_group_fundamental | profit + value + growth + analyst | ⚠ 因子组独特，但 `reb=None`（未标注），需先在 analysis_v2 端指定 rebalance 频率确认是否日频可用 |
| fusion_event_v8_sw6 | low_vol + flow + reversal + pv_corr | ⚠ 事件融合，`reb=None`（未标注），同上 |

---

## 二、概念独立策略：因子方向有参考但方法不同（23 个）

这些策略在 short-alpha 没有完全一致的实现，但属于同一大类。

### 2.1 C7 逐日变体（2 个）

| ID | 与 short-alpha 已有 c7 关系 |
|----|---------------------------|
| C7_Adaptive | short-alpha 已导入 C7_RegimeAdaptiveAlpha（20d version），但 Adaptive 是逐日版（reb=1d, hold=5d/10d）—— 不同持有期就有不同信号行为 |
| C7_Adaptive_IC | 同上 + AlphaForge 动态 IC 加权（70% IC + 30% regime prior） |

**推荐**：优先接 C7_Adaptive，5d 持有更适合短周期。

### 2.2 集中短波组合（3 个）

| ID | 因子 | 说明 |
|----|------|------|
| P1_ConcentratedV1 | prod_pv_anomaly_std + prod_vol_mean_decline + prod_close_rank_std + prod_amp_vol_std | 4 因子等权 |
| P2_ConcentratedV2 | 同上 + 风控 | 与 V1 因子相同但加止损 |
| P3_ConcentratedV3 | V1 的 4 因子 + prod_reversal_5d + prod_low_turnover_20d | 6 因子，含 2 个非波动率因子 |

**说明**：与 E5c 的 lowvol 概念部分重叠，但配方不同（E5c 是 mom_ic + mtrend_lowvol + sharpe alpha）。P1-P3 用的是完全不同的 prod_* 因子家族。

**回测**：v1 文档写 P1_ConcentratedV1 "OOS IC=0.043, LS Sharpe=1.92" 是 `weights.py:179` 描述串里的外部声明。analysis_v2 自带 `scripts/fast_unified_bt.py:102` 与 `scripts/unified_backtest_20260706.py:103` 的实际回测结果为 **年化 19.4%, Sharpe 0.847**。接入前需用最新样本重跑确认。

### 2.3 区制策略（5 个）

| ID | 逻辑 | 与 short-alpha 已有区制策略对比 |
|----|------|--------------------------------|
| S1_RegimeConditional | 按 bull/bear/sideways 切换因子 | cascade/c7 因子不同 |
| S2_DynamicWeights | 滚动 60d IR 调整权重 | c7 有 AlphaForge 类似但因子不同 |
| S3_FscoreQuality | F-Score + 质量 + 价值 | 独特的 F-Score 方向 |
| S4_LowVolDefensive | 低波/反转/动量防御 | short-alpha 无纯防守区制版 |
| C4_RegimeFactor | 4 状态区制因子选择 | 独立方法 |

### 2.4 三核集成（3 个）

| ID | 逻辑 | 持有期 |
|----|------|--------|
| P14_IntGrowthV1 | P6低波(1/3) + YoyOnly(1/3) + GrowthDefense(1/3) 等权 | 20d |
| P14a_IntGrowthV1_LowFreq | 同上，40d 调仓 | 40d |
| P14b_IntGrowthV1_Trend | 同上 + HS300 MA60 趋势过滤 | 20d |

**说明**：P14 是 analysis_v2 三个已验证策略的融合版，概念独特但与 short-alpha 已有策略无重叠。

### 2.5 其他独特 JQ/H 策略（10 个）

| ID | 说明 |
|----|------|
| JQ2_QualityValue | dim_quality(40%)+meta_value(30%)+defense(30%) — 质量价值复合，配方不同 |
| JQ3_MultiAlpha | meta_value(30%)+neg_amount_ratio(25%)+52w_high(25%)+flow_20(20%) — 多元 alpha |
| C5_RegimeAlphaForge | 5 因子(yoy+corr+val+xa+dim) + AlphaForge — 全新因子族 |
| C6_CompositeAlpha | 5 因子等权（同上因子） |
| jq_best9f_csi1000_k10 | 9 因子最优组合 on CSI1000 |
| jq_temporal_factor_backtest | 时间序列因子 + 5d rebalance |
| jq_v9_hs300_backtest | HS300 变体 + 5d rebalance |
| m6_positive_alpha | JQ 正 alpha 因子组合 |
| hs300_orthogonal_factors | HS300 正交因子 |
| fusion_regime_router | 区制路由因子组合 |

---

## 三、重复策略：short-alpha 已有相同或高度近似版本（13 个）

**不需要再移植**：

| analysis_v2 策略 | short-alpha 对应策略 |
|-----------------|---------------------|
| C7_RegimeAdaptiveAlpha | c7_regime_adaptive_v1（已导入 import_package；注意 v1 是 short-alpha 原生重实现，QVIX/xa 因子已用 `close.pct_change(20)` 替代） |
| industry_composite_rotation / IR1_IndustryRotation | industry_composite_rotation_v1（已导入） |
| industry_reversal | industry_reversal_v1（已导入） |
| cgo_disposition | cgo_disposition_v1（已导入） |
| cascade_regime / cascade_sleeve | cascade_regime_v1（已导入） |
| f7_f15_resonance | f7_f15_resonance（已导入） |
| second_board | limit_up_continuation / broken_board_reversal（概念重复） |
| rolling_ic_fusion_v4 | rolling_ic_fusion（短α已有，`rolling_ic_fusion.py` 的 F1/F2/F3 滚动 IC 加权融合） |
| **F4_RollingIC** | **与 rolling_ic_fusion 同一方法**，从 v1 的"全新"移入此节（滚动 IC 加权 60d 窗口；short-alpha 端的 `rolling_ic_fusion_v5_clean.yaml` 已是同形态） |
| f15_moneyflow / pure_moneyflow_csi500 | moneyflow 家族（短α已有） |
| f7_52w_high / pure_52w_high_csi500 | E5c 含 factor_high_pct_52w |
| QuantGPT_Peak_V19 | 月频不适用 |
| rfscore7_pb10 | 与 P10_QualityValue 重复 |

---

## 四、不适用策略：不适合 daily paper 的（~140 个）

| 分组 | 原因 | 数量 |
|------|------|------|
| legacy 组（Strat01-19） | ETF 套利/RSRS 择时/长线选股 | 19 |
| etf 组 / etf_rotation 组 | ETF 层面，非个股层面 | 7 |
| baseline 组（S1-S12） | 纯单因子，short-alpha 自己就能算 | 10 |
| jq_csi1000 / jq_csi500 / jq_hs300 | 大多月频 rebal（`monthly` / `monthly_day1` 实际占比：csi1000≈77%, csi500=100%, hs300≈71%；总数 40 个） | 40 |
| jq generic | 仅 13 个 `reb=5d` 显式标注为日频可用，其余未标注 | 31 |
| quantgpt 系列 | 注册表里**只有 1 个**（QuantGPT_Peak_V19），v1 文档写的"~20"有误 | 1 |
| executable 组 | 模板框架，非策略 | 9 |

> 注：v1 文档列出的"screeners 组 5 个"在 `ALL_STRATEGIES` 注册表中不存在（仓库里只有 `strategies/screeners.py` 模块文件，无对应策略注册），已移除该行。

---

## 五、优先接入顺序

### P0 — 先接全新核心（修正后 7 个，1-2 天工作量）

理由调整：以下策略在 short-alpha 完全无对标的因子方向，且 analysis_v2 端已验证可计算。但接入前需先解决「前置说明」中的因子数据生产与 QVIX 数据源问题。

```
第1批: S4_Composite + F1_ICWeighted      (新因子方向 + 全期 IC 加权，与短α滚动IC不同)
第2批: C3_VFFactor                       (成交量过滤，short-alpha 无)
第3批: P12_GrowthDefenseOpt              (基本面增长，short-alpha 无；注意2025信号退化)
```

**降级与剔除**：
- v1 文档把 S3_XaRisk 列为 P0 主力（旧表写 Sharpe 1.32），事实核对后 S3 实际 Sharpe 1.14（5d，修复 QVIX bug 后），仍为新因子第一，**可保留 P0**，但前提是先解决 QVIX 数据源。
- S1/S2 实际 Sharpe ~0.65-0.79，比 v1 写的 1.18-1.26 低一半，**移入 P2**，先观察 S4 复合后是否仍能稳定输出。
- F4_RollingIC 移入「重复」节，不入候选。

### P1 — 概念独立策略（修正后 8 个，2-3 天）

```
第4批: C7_Adaptive + C7_Adaptive_IC (C7 逐日版, 5d 持有)
第5批: P1_ConcentratedV1 + P3_ConcentratedV3 (短波因子；先用最新样本重跑确认 Sharpe，因 1.92 的描述串与实仓 0.847 矛盾)
第6批: S1_RegimeConditional + S4_LowVolDefensive (区制因子)
第7批: month_end_effect + wq_three_factors (JQ 独特; b_group_fundamental 因 reb=None 待定)
```

### P2 — 批量补全（可分批做）

```
剩余 new_factor: S3_XaRisk (待 QVIX 数据源) / S5_Quick / S6_Full (待 QVIX) / S1/S2 (实际 Sharpe 偏低,观察)
剩余 fusion: F2_IRWeighted / F3_RiskParity (F4 已移入重复)
基本面: P13_GrowthQualityLowVol / P6_SecondSalaryV1 / P7_SizePremium / P14
⚠ P11_DividendLowVol: short-alpha 在 SOURCING_CLOSURE_20260720.md 已显式拒绝(Sharpe 0.267), 无新证据前不入候选
剩余 JQ: fusion_s5_v8_lhb / fusion_event_v8_sw6 (后者 reb=None 待定)
剩余 regime: S2_DynamicWeights / S3_FscoreQuality
```

---

## 六、附录：两个仓库策略数量对照

```
analysis_v2:           172  🏭 (精确核对：len(ALL_STRATEGIES) == 172)
  ├─ 适合 daily:        ~28 (全新)
  ├─ 概念独立:          ~19
  ├─ 与 short-alpha 重复: ~13 (含 F4_RollingIC)
  └─ 不适用:           ~112 (月频/ETF/基线/过时/模板)

short-alpha 现有:      104 (forward_paper_candidates_v2.yaml 实际注册数)
  ├─ build_* 函数:      63 个 / 40 个模块  (v1 文档写"49"有误)
  ├─ E5c YAML 变体:     42 个              (v1 文档写"44"有误)
  └─ import_package:    26 个 (其中 6 个来自 analysis_v2；均为证据 manifest,代码原生重实现)

贡献后 short-alpha 预期: ~130 (104 + 28 全新 + 部分 P0/P1 概念独立)
```

---

## 七、事实核对修订日志（2026-07-24）

本节记录 v1 清单的事实核对结果与修订理由，供后续审阅者复核。

### 修订项

1. **回测数字统一更正到 analysis_v2 自带回测**：v1 表格中 S1-S4 的 Rank IC / LS Sharpe 在仓库结果文件中无来源，且与 `master_comparison.md` / `comparison_report.md` 矛盾。
   - S1_CorrCore：v1 Sharpe=1.26 → 实际 0.59-0.83（5d 平均 0.70）
   - S2_ValStable：v1 1.18 → 实际 0.65-0.78
   - S4_Composite：v1 1.45 → 实际 0.64-0.79；**v1 的 1.45 实为 S8_GrowthDefense 的数字**（comparison_report.md:38, :102）
   - S3_XaRisk：v1 1.32 → 实际 5d 平均 1.14（QVIX bug 修复后）
   - P1_ConcentratedV1：v1 LS Sharpe=1.92（来源：weights.py:179 描述串）→ 实仓 `fast_unified_bt.py:102` 显示年化 19.4% / Sharpe 0.847

2. **FactorCache "现成因子、只需写 build 函数"措辞修正**：short-alpha 运行时不挂载 analysis_v2 FactorCache，只读本地 `data/factor_cache/e5c_embedded_v2/` parquet。接入新因子需建立生产 artifact 或外部因子导入路径。

3. **QVIX 数据缺口**：`xa_qvix500_mom10_amt_corr` 在 short-alpha 无数据源（c7_regime_adaptive.py:20-28 文档明确）。S3/S6/C5 接入前需先解决。

4. **F4_RollingIC 移入「重复」**：与 short-alpha 已有的 `rolling_ic_fusion.py`（F1/F2/F3 滚动 IC 加权）同形态；v1 文档 §一列为全新、§三又把 rolling_ic_fusion_v4 列为重复，自相矛盾。

5. **P11_DividendLowVol 已被否决**：`SOURCING_CLOSURE_20260720.md:17` 已显式拒绝（2018-2025 Sharpe=0.267）。需新证据才能重新入候选，否则剔除。

6. **基数修正**：
   - short-alpha build 函数：v1 "49" → 实际 63 个 `def build_*`（40 个模块）
   - E5c YAML 变体：v1 "44" → 实际 42 个（`strategy_cards/` 目录 + `e5c.py` `VARIANTS` 42 键）
   - 注册策略：v1 "~100" → 实际 104
   - §四 jq_csi1000/500/300 总数：v1 "~71" → 实际 40（jq generic 31 单列）；quantgpt "20" → 实际注册表只有 1 个；screeners 组不存在于注册表，已移除该行。

7. **JQ 5d 组合中 `reb` 标注修正**：`b_group_fundamental` 与 `fusion_event_v8_sw6` 在 jq/original.py 中 `reb=None`，不能确认是 5d，已从 ✅ 改 ⚠。

8. **未变动的判断**（v1 准确）：
   - 全部 38 个 claimed 策略 ID 在 analysis_v2 注册表中找到（registry.py / production/weights.py / production/__init__.py / jq/original.py / jq/migrated.py / regime/__init__.py）。
   - 172 总数精确无误。
   - import_package 已导入的 6 个候选（c7_regime_adaptive / industry_composite_rotation / industry_reversal / cgo_disposition / cascade_regime / f7_f15_resonance）准确。
   - llr/低位压缩、成交量过滤择时、yoy_eps_q 在 short-alpha 零匹配，综合判断方向可保留 P0。
