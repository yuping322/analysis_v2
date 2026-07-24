# Analysis V2 → Short-Alpha Admission 策略贡献清单

> 目的：列出 analysis_v2（~172 个策略）中哪些可以贡献给 short-alpha-admission（~100 个策略）做每日线上 paper 运行，排除重复和不适合的。
>
> 日期：2026-07-24
> 现状：short-alpha 已有 E5c 家族(44变体)、Industry Heat(4)、LHB(11+)、Moneyflow(5)、Small-cap(6)、GDHS/zhihu(4)、涨停生态(5)、行业轮动(3)、C7/Cascade/Regime(3)、反弹(2)、CGO(1)、PEAD/SUE(2)、PV短周期(1)、滚动IC(1)、MA突破(1)、趋势动量(1)、MAX彩票(1)、微盘(2)、S5(1)、F7/F15(2) — 约 49 个 builder 函数 + 44 个 YAML 变体。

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

**说明**：corr_c10_amt20（价格-成交额 10d 滚动相关系数稳定性）和 xa_qvix500_mom10_amt_corr（跨资产 vix 动量）在 short-alpha 没有任何对应因子。LLR（低位压缩）也完全正交。

**实现方式**：直接通过 FactorCache 读取因子面板，短-alpha 端按 weight z-score → top-N 输出信号。

**回测数据**（analysis_v2 已有）：
| 策略 | Rank IC | LS Sharpe | 年化收益 | MDD |
|------|---------|-----------|---------|-----|
| S1_CorrCore | +0.038 | 1.26 | +20.3% | -18.7% |
| S2_ValStable | +0.042 | 1.18 | +22.1% | -21.4% |
| S3_XaRisk | +0.035 | 1.32 | +24.5% | -19.2% |
| S4_Composite | +0.047 | 1.45 | +28.6% | -17.8% |

### 1.2 fusion 族（4 个）

| ID | 名称 | 方法 | 持有期 |
|----|------|------|--------|
| F1_ICWeighted | IC 加权融合 | 8 因子 × 全期 IC 均值权重 | 5d/10d |
| F2_IRWeighted | IR 加权融合 | 8 因子 × IC/IC_std 权重 | 5d/10d |
| F3_RiskParity | 风险平价融合 | 8 因子等风险贡献 | 10d/20d |
| F4_RollingIC | 滚动 IC 加权 | 8 因子 × 最近 60d IC 动态权重 | 5d/10d |

**说明**：short-alpha 的 E5c 是 gate 门控 + alpha 等权（固定权重），而 fusion 族使用动态加权（IC/IR/风险平价）。方法是全新的。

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

**说明**：这是 short-alpha 第一个基本面细分方向。P12 回测 2024-2026: +26.2% ann, Sharpe=0.97。P11 的 7 因子分红低波是全新因子族。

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
| month_end_effect | reversal + small_cap + low_amount | ✅ 独特的月末日历效应 |
| wq_three_factors | vwap + volmom + debt | ✅ 独特的 WQ 三因子配方 |
| fusion_s5_v8_lhb | lhb_sentiment + lhb_buy_margin + flow + small_cap | ✅ LHB+量价 跨界融合 |
| b_group_fundamental | profit + value + growth + analyst | ✅ 基本面 B 组 |
| fusion_event_v8_sw6 | low_vol + flow + reversal + pv_corr | ✅ 事件融合 |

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
| P1_ConcentratedV1 | prod_pv_anomaly_std + prod_vol_mean_decline + prod_close_rank_std + prod_amp_vol_std | 4 因子等权，OOS IC=0.043, LS Sharpe=1.92 |
| P2_ConcentratedV2 | 同上 + 风控 | 与 V1 因子相同但加止损 |
| P3_ConcentratedV3 | V1 的 4 因子 + prod_reversal_5d + prod_low_turnover_20d | 6 因子，含 2 个非波动率因子 |

**说明**：与 E5c 的 lowvol 概念部分重叠，但配方不同（E5c 是 mom_ic + mtrend_lowvol + sharpe alpha）。P1-P3 用的是完全不同的 prod_* 因子家族。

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

## 三、重复策略：short-alpha 已有相同或高度近似版本（12 个）

**不需要再移植**：

| analysis_v2 策略 | short-alpha 对应策略 |
|-----------------|---------------------|
| C7_RegimeAdaptiveAlpha | c7_regime_adaptive_v1（已导入 import_package） |
| industry_composite_rotation / IR1_IndustryRotation | industry_composite_rotation_v1（已导入） |
| industry_reversal | industry_reversal_v1（已导入） |
| cgo_disposition | cgo_disposition_v1（已导入） |
| cascade_regime / cascade_sleeve | cascade_regime_v1（已导入） |
| f7_f15_resonance | f7_f15_resonance（已导入） |
| second_board | limit_up_continuation / broken_board_reversal（概念重复） |
| rolling_ic_fusion_v4 | rolling_ic_fusion（短α已有） |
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
| jq_csi1000 / jq_csi500 / jq_hs300 | 绝大多数月频 rebal（~71 个） | ~71 |
| quantgpt 系列 CSI1000/CSI500 | 月频；与 JQ 组重复 | ~20 |
| screeners 组 | 筛选器非策略信号 | 5 |
| executable 组 | 模板框架，非策略 | 9 |

---

## 五、优先接入顺序

### P0 — 先接全新核心（10 个，1 天工作量）

这些完全正交，short-alpha 0 重叠。

```
第1批: S4_Composite + F1_ICWeighted  (新因子方向 + 动态加权法)
第2批: C3_VFFactor                  (成交量过滤，short-alpha 无)
第3批: P12_GrowthDefenseOpt         (基本面增长，short-alpha 无)
```

直接理由：corr_c10_amt20/val_pb_amt_corr/xa_qvix500/llr_low 四个因子在 FactorCache 已有，short-alpha 只需要实现 top-N 选取逻辑（参考 E5c 的 build 模式）。

### P1 — 概念独立策略（10 个，2-3 天）

```
第4批: C7_Adaptive + C7_Adaptive_IC (C7 逐日版, 5d 持有)
第5批: P1_ConcentratedV1 + P3_ConcentratedV3 (短波因子)
第6批: S1_RegimeConditional + S4_LowVolDefensive (区制因子)
第7批: month_end_effect + wq_three_factors + b_group_fundamental (JQ 独特)
```

### P2 — 批量补全（25 个, 可分批做）

```
剩余 new_factor S1/S2/S3/S5/S6
剩余 fusion F2/F3/F4
剩余 P11/P13/P6/P7/P14
剩余 JQ fusion_s5_v8_lhb / fusion_event_v8_sw6 等
剩余 regime S2/S3
```

---

## 六、附录：两个仓库策略数量对照

```
analysis_v2:          172  🏭
  ├─ 适合 daily:       ~32 (28 全新 + 4 P0 独立)
  ├─ 概念独立:          ~19
  ├─ 与 short-alpha 重复: ~12 (已导入)
  └─ 不适用:          ~140 (月频/ETF/基线/过时)

short-alpha 现有:     ~100
  └─ builder 函数:     49
  └─ E5c YAML 变体:    44
  └─ import_package:   26 (其中 6 个来自 analysis_v2)

贡献后 short-alpha:   ~135 (100 + 28 全新 + 7 概念独立 P0/P1)
```

> **核心结论**：analysis_v2 的 new_factor 和 fusion 两组策略（共 10 个）是最高优先级的贡献，因为它们提供了完全正交的因子方向（价量稳定、跨资产动量、LLR 低位压缩、动态 IC 加权），且 FactorCache 已有现成因子数据，short-alpha 端只需要写一个 ~100 行的 build 函数即可上线。
