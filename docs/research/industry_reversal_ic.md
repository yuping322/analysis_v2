# 行业反转因子 (industry_reversal) -- Walk-Forward IC 评估报告

> 生成日期: 2026-07-19
> 评估框架: analysis_v2 IC evaluation pipeline

## 因子概述

### 行业反转因子 (industry_reversal)

基于申万一级行业超额收益的反转效应因子。

核心逻辑：
1. 获取个股申万一级行业分类
2. 计算行业过去 N 日累计收益（等权聚合）
3. 因子值 = -行业收益（跌幅越大的行业，反转得分越高）

注：本评估使用等权行业收益替代行业指数，为行业反转 IC 的保守估计。
经典文献指出 A 股行业反转在 20-60d 区间最强。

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
| industry_reversal_5d | csi1000 | 5d | +0.0043 | +0.02 | +0.0284 | +0.18 | -560.80% | OK |
| industry_reversal_20d | csi1000 | 20d | +0.0383 | +0.23 | +0.0550 | +0.49 | -43.53% | OK |
| industry_reversal_60d | csi1000 | 60d | +0.0353 | +0.21 | +0.1317 | +1.05 | -272.57% | OK |
| industry_reversal_5d | csi500 | 5d | -0.0027 | -0.02 | +0.0081 | +0.05 | -404.49% | BAD |
| industry_reversal_20d | csi500 | 20d | +0.0245 | +0.14 | +0.0334 | +0.29 | -36.43% | OK |
| industry_reversal_60d | csi500 | 60d | +0.0159 | +0.10 | +0.0731 | +1.32 | -359.73% | OK |
| industry_reversal_5d | hs300 | 5d | -0.0120 | -0.06 | -0.0129 | -0.06 | 6.69% | BAD |
| industry_reversal_20d | hs300 | 20d | +0.0006 | +0.00 | +0.0673 | +0.40 | -11757.08% | OK |
| industry_reversal_60d | hs300 | 60d | -0.0005 | -0.00 | -0.0183 | -0.44 | 3870.50% | WEAK |

> IS IC = IS 期间日均 Rank IC 均值; 衰减 = (IS - OOS) / |IS|; OK=OOS IC>0.02且方向一致

## 详细结果

### industry_reversal_5d -- csi1000

- **平均样本数**: 582

**IS 期间**:
  - IC Mean: +0.0043
  - IC IR: +0.02
  - IC Std: 0.1806
  - Win Rate: 48.5%
  - 有效天数: 723

**OOS 期间**:
  - IC Mean: +0.0284
  - IC IR: +0.18
  - IC Std: 0.1615
  - Win Rate: 56.3%
  - 有效天数: 119

**Walk-Forward (IS 内滚动)**:
  - 拆分次数: 9
  - 训练 IC 均值: +0.0059
  - 测试 IC 均值: +0.0136
  - 测试 IC Std: 0.0352

### industry_reversal_20d -- csi1000

- **平均样本数**: 582

**IS 期间**:
  - IC Mean: +0.0383
  - IC IR: +0.23
  - IC Std: 0.1704
  - Win Rate: 57.7%
  - 有效天数: 716

**OOS 期间**:
  - IC Mean: +0.0550
  - IC IR: +0.49
  - IC Std: 0.1132
  - Win Rate: 68.6%
  - 有效天数: 105

**Walk-Forward (IS 内滚动)**:
  - 拆分次数: 9
  - 训练 IC 均值: +0.0566
  - 测试 IC 均值: +0.0480
  - 测试 IC Std: 0.0693

### industry_reversal_60d -- csi1000

- **平均样本数**: 582

**IS 期间**:
  - IC Mean: +0.0353
  - IC IR: +0.21
  - IC Std: 0.1697
  - Win Rate: 59.8%
  - 有效天数: 696

**OOS 期间**:
  - IC Mean: +0.1317
  - IC IR: +1.05
  - IC Std: 0.1250
  - Win Rate: 76.9%
  - 有效天数: 65

**Walk-Forward (IS 内滚动)**:
  - 拆分次数: 9
  - 训练 IC 均值: +0.0604
  - 测试 IC 均值: +0.0312
  - 测试 IC Std: 0.1229

### industry_reversal_5d -- csi500

- **平均样本数**: 500

**IS 期间**:
  - IC Mean: -0.0027
  - IC IR: -0.02
  - IC Std: 0.1771
  - Win Rate: 47.6%
  - 有效天数: 723

**OOS 期间**:
  - IC Mean: +0.0081
  - IC IR: +0.05
  - IC Std: 0.1804
  - Win Rate: 52.1%
  - 有效天数: 119

**Walk-Forward (IS 内滚动)**:
  - 拆分次数: 9
  - 训练 IC 均值: -0.0043
  - 测试 IC 均值: +0.0044
  - 测试 IC Std: 0.0268

### industry_reversal_20d -- csi500

- **平均样本数**: 500

**IS 期间**:
  - IC Mean: +0.0245
  - IC IR: +0.14
  - IC Std: 0.1707
  - Win Rate: 54.6%
  - 有效天数: 716

**OOS 期间**:
  - IC Mean: +0.0334
  - IC IR: +0.29
  - IC Std: 0.1146
  - Win Rate: 62.9%
  - 有效天数: 105

**Walk-Forward (IS 内滚动)**:
  - 拆分次数: 9
  - 训练 IC 均值: +0.0390
  - 测试 IC 均值: +0.0309
  - 测试 IC Std: 0.0757

### industry_reversal_60d -- csi500

- **平均样本数**: 500

**IS 期间**:
  - IC Mean: +0.0159
  - IC IR: +0.10
  - IC Std: 0.1624
  - Win Rate: 55.6%
  - 有效天数: 696

**OOS 期间**:
  - IC Mean: +0.0731
  - IC IR: +1.32
  - IC Std: 0.0553
  - Win Rate: 90.8%
  - 有效天数: 65

**Walk-Forward (IS 内滚动)**:
  - 拆分次数: 9
  - 训练 IC 均值: +0.0455
  - 测试 IC 均值: +0.0071
  - 测试 IC Std: 0.1082

### industry_reversal_5d -- hs300

- **平均样本数**: 300

**IS 期间**:
  - IC Mean: -0.0120
  - IC IR: -0.06
  - IC Std: 0.2116
  - Win Rate: 47.2%
  - 有效天数: 723

**OOS 期间**:
  - IC Mean: -0.0129
  - IC IR: -0.06
  - IC Std: 0.2031
  - Win Rate: 47.1%
  - 有效天数: 119

**Walk-Forward (IS 内滚动)**:
  - 拆分次数: 9
  - 训练 IC 均值: -0.0085
  - 测试 IC 均值: -0.0045
  - 测试 IC Std: 0.0351

### industry_reversal_20d -- hs300

- **平均样本数**: 300

**IS 期间**:
  - IC Mean: +0.0006
  - IC IR: +0.00
  - IC Std: 0.2114
  - Win Rate: 48.7%
  - 有效天数: 716

**OOS 期间**:
  - IC Mean: +0.0673
  - IC IR: +0.40
  - IC Std: 0.1697
  - Win Rate: 59.0%
  - 有效天数: 105

**Walk-Forward (IS 内滚动)**:
  - 拆分次数: 9
  - 训练 IC 均值: +0.0209
  - 测试 IC 均值: -0.0047
  - 测试 IC Std: 0.0919

### industry_reversal_60d -- hs300

- **平均样本数**: 300

**IS 期间**:
  - IC Mean: -0.0005
  - IC IR: -0.00
  - IC Std: 0.1908
  - Win Rate: 54.7%
  - 有效天数: 696

**OOS 期间**:
  - IC Mean: -0.0183
  - IC IR: -0.44
  - IC Std: 0.0412
  - Win Rate: 20.0%
  - 有效天数: 65

**Walk-Forward (IS 内滚动)**:
  - 拆分次数: 9
  - 训练 IC 均值: +0.0411
  - 测试 IC 均值: -0.0088
  - 测试 IC Std: 0.1468

## 发布建议

### 建议发布

- **industry_reversal_20d** (hs300, 20d): OOS IC=+0.0673, IR=+0.40. 建议挂到 P* 策略下做卫星因子。
- **industry_reversal_20d** (csi500, 20d): OOS IC=+0.0334, IR=+0.29. 建议挂到 P* 策略下做卫星因子。
- **industry_reversal_60d** (csi500, 60d): OOS IC=+0.0731, IR=+1.32. 建议挂到 P* 策略下做卫星因子。
- **industry_reversal_5d** (csi1000, 5d): OOS IC=+0.0284, IR=+0.18. 建议挂到 P* 策略下做卫星因子。
- **industry_reversal_20d** (csi1000, 20d): OOS IC=+0.0550, IR=+0.49. 建议挂到 P* 策略下做卫星因子。
- **industry_reversal_60d** (csi1000, 60d): OOS IC=+0.1317, IR=+1.05. 建议挂到 P* 策略下做卫星因子。

### 条件发布

- **industry_reversal_60d** (hs300, 60d): OOS IC=-0.0183 方向正确但较弱，建议进一步观察或降低权重使用。

### 不建议发布

- **industry_reversal_5d** (hs300, 5d): IC 接近零。
- **industry_reversal_5d** (csi500, 5d): IC 接近零。

## 综合建议

- 最佳组合: **industry_reversal_60d** (csi1000, 60d), OOS IC=+0.1317
- **industry_reversal**: 跨池/跨窗口平均 OOS IC = +0.0407 +/- 0.0445