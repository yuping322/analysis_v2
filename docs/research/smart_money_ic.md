# 聪明钱因子 (smart_money_20d) -- Walk-Forward IC 评估报告

> 生成日期: 2026-07-19
> 评估框架: analysis_v2 IC evaluation pipeline

## 因子概述

### 聪明钱因子 (smart_money_20d)

基于天风证券《聪明钱因子 2.0 -- 基于高频数据的机构订单流识别》(2019) 日频近似版。

核心逻辑：
1. 计算聪明度 S = |日收益率| / ln(日成交额)
2. 滚动 20 日窗口，按 S 降序取 top 20% 成交量对应的交易日
3. Q = 聪明钱 VWAP / 全部 VWAP
4. Q > 1 表示聪明钱推高价格（买入信号），Q < 1 表示压低价格

符号约定：因子值越大越好，正向选股。

## 评估方法

- **IC 类型**: 日频截面 Rank IC (Spearman)
- **IS 区间**: 2023-01-01 ~ 2025-12-31
- **OOS 区间**: 2026-01-01 ~ 2026-07-19
- **样本池**: hs300 / csi500 / csi1000
- **前瞻窗口**: 5d / 20d / 60d
- **Walk-Forward**: IS 内 6 个月训练 / 3 个月测试滚动窗口

## 汇总表

| 因子 | 样本池 | 窗口 | IS IC | IS IR | OOS IC | OOS IR | IC 衰减 | 稳定性 |
|------|--------|------|-------|-------|--------|--------|---------|--------|
| smart_money_20d_5d | csi1000 | 5d | -0.0217 | -0.23 | -0.0192 | -0.26 | -11.72% | WEAK |
| smart_money_20d_20d | csi1000 | 20d | -0.0128 | -0.16 | -0.0163 | -0.27 | 27.53% | WEAK |
| smart_money_20d_60d | csi1000 | 60d | -0.0205 | -0.32 | -0.0354 | -0.60 | 72.44% | OK |
| smart_money_20d_5d | csi500 | 5d | -0.0133 | -0.13 | -0.0188 | -0.25 | 41.96% | WEAK |
| smart_money_20d_20d | csi500 | 20d | -0.0093 | -0.10 | -0.0050 | -0.08 | -45.94% | BAD |
| smart_money_20d_60d | csi500 | 60d | -0.0151 | -0.19 | -0.0427 | -0.83 | 183.05% | OK |
| smart_money_20d_5d | hs300 | 5d | -0.0224 | -0.20 | -0.0391 | -0.47 | 74.62% | OK |
| smart_money_20d_20d | hs300 | 20d | -0.0269 | -0.24 | -0.0377 | -0.48 | 40.12% | OK |
| smart_money_20d_60d | hs300 | 60d | -0.0200 | -0.21 | +0.0024 | +0.03 | -111.93% | BAD |

> IS IC = IS 期间日均 Rank IC 均值; 衰减 = (IS - OOS) / |IS|; OK=OOS IC>0.02且方向一致

## 详细结果

### smart_money_20d_5d -- csi1000

- **平均样本数**: 932

**IS 期间**:
  - IC Mean: -0.0217
  - IC IR: -0.23
  - IC Std: 0.0931
  - Win Rate: 40.0%
  - 有效天数: 705

**OOS 期间**:
  - IC Mean: -0.0192
  - IC IR: -0.26
  - IC Std: 0.0739
  - Win Rate: 42.9%
  - 有效天数: 119

**Walk-Forward (IS 内滚动)**:
  - 拆分次数: 9
  - 训练 IC 均值: -0.0211
  - 测试 IC 均值: -0.0224
  - 测试 IC Std: 0.0157

### smart_money_20d_20d -- csi1000

- **平均样本数**: 932

**IS 期间**:
  - IC Mean: -0.0128
  - IC IR: -0.16
  - IC Std: 0.0781
  - Win Rate: 41.4%
  - 有效天数: 705

**OOS 期间**:
  - IC Mean: -0.0163
  - IC IR: -0.27
  - IC Std: 0.0608
  - Win Rate: 42.9%
  - 有效天数: 105

**Walk-Forward (IS 内滚动)**:
  - 拆分次数: 9
  - 训练 IC 均值: -0.0125
  - 测试 IC 均值: -0.0141
  - 测试 IC Std: 0.0253

### smart_money_20d_60d -- csi1000

- **平均样本数**: 932

**IS 期间**:
  - IC Mean: -0.0205
  - IC IR: -0.32
  - IC Std: 0.0636
  - Win Rate: 36.9%
  - 有效天数: 705

**OOS 期间**:
  - IC Mean: -0.0354
  - IC IR: -0.60
  - IC Std: 0.0587
  - Win Rate: 30.8%
  - 有效天数: 65

**Walk-Forward (IS 内滚动)**:
  - 拆分次数: 9
  - 训练 IC 均值: -0.0209
  - 测试 IC 均值: -0.0220
  - 测试 IC Std: 0.0159

### smart_money_20d_5d -- csi500

- **平均样本数**: 473

**IS 期间**:
  - IC Mean: -0.0133
  - IC IR: -0.13
  - IC Std: 0.1046
  - Win Rate: 44.8%
  - 有效天数: 705

**OOS 期间**:
  - IC Mean: -0.0188
  - IC IR: -0.25
  - IC Std: 0.0757
  - Win Rate: 40.3%
  - 有效天数: 119

**Walk-Forward (IS 内滚动)**:
  - 拆分次数: 9
  - 训练 IC 均值: -0.0109
  - 测试 IC 均值: -0.0154
  - 测试 IC Std: 0.0236

### smart_money_20d_20d -- csi500

- **平均样本数**: 473

**IS 期间**:
  - IC Mean: -0.0093
  - IC IR: -0.10
  - IC Std: 0.0954
  - Win Rate: 49.5%
  - 有效天数: 705

**OOS 期间**:
  - IC Mean: -0.0050
  - IC IR: -0.08
  - IC Std: 0.0668
  - Win Rate: 49.5%
  - 有效天数: 105

**Walk-Forward (IS 内滚动)**:
  - 拆分次数: 9
  - 训练 IC 均值: -0.0099
  - 测试 IC 均值: -0.0043
  - 测试 IC Std: 0.0369

### smart_money_20d_60d -- csi500

- **平均样本数**: 473

**IS 期间**:
  - IC Mean: -0.0151
  - IC IR: -0.19
  - IC Std: 0.0794
  - Win Rate: 43.8%
  - 有效天数: 705

**OOS 期间**:
  - IC Mean: -0.0427
  - IC IR: -0.83
  - IC Std: 0.0516
  - Win Rate: 16.9%
  - 有效天数: 65

**Walk-Forward (IS 内滚动)**:
  - 拆分次数: 9
  - 训练 IC 均值: -0.0197
  - 测试 IC 均值: -0.0046
  - 测试 IC Std: 0.0216

### smart_money_20d_5d -- hs300

- **平均样本数**: 288

**IS 期间**:
  - IC Mean: -0.0224
  - IC IR: -0.20
  - IC Std: 0.1140
  - Win Rate: 42.3%
  - 有效天数: 705

**OOS 期间**:
  - IC Mean: -0.0391
  - IC IR: -0.47
  - IC Std: 0.0840
  - Win Rate: 37.0%
  - 有效天数: 119

**Walk-Forward (IS 内滚动)**:
  - 拆分次数: 9
  - 训练 IC 均值: -0.0227
  - 测试 IC 均值: -0.0264
  - 测试 IC Std: 0.0171

### smart_money_20d_20d -- hs300

- **平均样本数**: 288

**IS 期间**:
  - IC Mean: -0.0269
  - IC IR: -0.24
  - IC Std: 0.1098
  - Win Rate: 38.7%
  - 有效天数: 705

**OOS 期间**:
  - IC Mean: -0.0377
  - IC IR: -0.48
  - IC Std: 0.0783
  - Win Rate: 25.7%
  - 有效天数: 105

**Walk-Forward (IS 内滚动)**:
  - 拆分次数: 9
  - 训练 IC 均值: -0.0265
  - 测试 IC 均值: -0.0213
  - 测试 IC Std: 0.0368

### smart_money_20d_60d -- hs300

- **平均样本数**: 288

**IS 期间**:
  - IC Mean: -0.0200
  - IC IR: -0.21
  - IC Std: 0.0953
  - Win Rate: 41.0%
  - 有效天数: 705

**OOS 期间**:
  - IC Mean: +0.0024
  - IC IR: +0.03
  - IC Std: 0.0916
  - Win Rate: 56.9%
  - 有效天数: 65

**Walk-Forward (IS 内滚动)**:
  - 拆分次数: 9
  - 训练 IC 均值: -0.0287
  - 测试 IC 均值: -0.0128
  - 测试 IC Std: 0.0354

## 发布建议

### 建议发布

- **smart_money_20d_5d** (hs300, 5d): OOS IC=-0.0391, IR=-0.47. 建议挂到 P* 策略下做卫星因子。
- **smart_money_20d_20d** (hs300, 20d): OOS IC=-0.0377, IR=-0.48. 建议挂到 P* 策略下做卫星因子。
- **smart_money_20d_60d** (csi500, 60d): OOS IC=-0.0427, IR=-0.83. 建议挂到 P* 策略下做卫星因子。
- **smart_money_20d_60d** (csi1000, 60d): OOS IC=-0.0354, IR=-0.60. 建议挂到 P* 策略下做卫星因子。

### 条件发布

- **smart_money_20d_5d** (csi500, 5d): OOS IC=-0.0188 方向正确但较弱，建议进一步观察或降低权重使用。
- **smart_money_20d_5d** (csi1000, 5d): OOS IC=-0.0192 方向正确但较弱，建议进一步观察或降低权重使用。
- **smart_money_20d_20d** (csi1000, 20d): OOS IC=-0.0163 方向正确但较弱，建议进一步观察或降低权重使用。

### 不建议发布

- **smart_money_20d_60d** (hs300, 60d): IC 接近零。
- **smart_money_20d_20d** (csi500, 20d): IC 接近零。

## 综合建议

- 最佳组合: **smart_money_20d_60d** (hs300, 60d), OOS IC=+0.0024
- **smart_money_20d**: 跨池/跨窗口平均 OOS IC = -0.0235 +/- 0.0151