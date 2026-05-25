# 因子随机抽样验证报告

**生成时间**: 2026-05-25 22:11:05
**随机种子**: 42
**执行环境**: 沙箱环境（静态分析模式）

---

## 执行摘要

| 指标 | 值 |
|------|-----|
| 总因子注册数 | 768 |
| 抽样数量 | 20 |
| 测试标的 | 000001.XSHE |
| 测试日期 | 2024-12-27, 2024-12-26, 2024-12-25 |

> ⚠️ **沙箱限制**: 由于环境缺少 pydantic、pyarrow、duckdb 等依赖，本报告基于 **代码静态分析**。
> 如需运行时验证，请在具备完整依赖的环境中执行 `python validate_factors.py`。

---

## 类别分布

| 类别 | 因子数 | 占比 | 本次抽样 |
|------|--------|------|----------|
| events | 23 | 3.0% | 1 |
| financial | 142 | 18.5% | 3 |
| intraday | 22 | 2.9% | 1 |
| macro | 6 | 0.8% | 0 |
| momentum | 32 | 4.2% | 1 |
| other | 27 | 3.5% | 1 |
| qlib | 292 | 38.0% | 7 |
| quality | 5 | 0.7% | 1 |
| risk | 36 | 4.7% | 1 |
| signals | 4 | 0.5% | 0 |
| style | 83 | 10.8% | 2 |
| technical | 59 | 7.7% | 1 |
| volume | 37 | 4.8% | 1 |

---

## 抽样因子分析

### 结果统计

| 状态 | 数量 | 说明 |
|------|------|------|
| PASS | 19 | 通过（结构正常） |
| P0 | 0 | 崩溃风险（缺少关键方法） |
| P1 | 0 | 数值/类型问题 |
| P2 | 1 | 边界条件警告 |

### 详细结果

| # | 因子 | 状态 | 文件 | 说明 |
|---|------|------|------|------|
| 1 | `intraday_reversal` | PASS | intraday_pattern.py | IntradayReversalFactor |
| 2 | `aroon_up_25` | PASS | momentum.py | AroonUp25Factor |
| 3 | `pb_ratio` | PASS | style_value.py | PBRatioFactor |
| 4 | `equity_ratio` | PASS | style_quality.py | EquityToAssetRatioFactor |
| 5 | `average_turnover_60d` | PASS | sentiment.py | AverageTurnover60dFactor |
| 6 | `OperateNetIncome` | PASS | financials.py | OperateNetIncomeFactor |
| 7 | `current_liab_ratio` | PASS | guosheng.py | _CurrentLiabRatioFactor |
| 8 | `yoy_or_q` | PASS | guosheng.py | _YoYorQFactor |
| 9 | `factor_momentum` | P2 | custom.py | FactorMomentumFactor |
| 10 | `shareholder_count_change` | PASS | events.py | ShareholderCountChangeFactor |
| 11 | `vema_12` | PASS | volume.py | VEMA12Factor |
| 12 | `ma_20` | PASS | technical.py | MA20Factor |
| 13 | `alpha101_016` | PASS | qlib_alpha.py | Alpha101_016 |
| 14 | `alpha101_048` | PASS | qlib_alpha.py | Alpha101_048 |
| 15 | `alpha191_011` | PASS | qlib_alpha.py | Alpha191_011 |
| 16 | `alpha191_019` | PASS | qlib_alpha.py | Alpha191_019 |
| 17 | `alpha191_158` | PASS | qlib_alpha.py | Alpha191_158 |
| 18 | `alpha101_014` | PASS | qlib_alpha.py | Alpha101_014 |
| 19 | `alpha191_187` | PASS | qlib_alpha.py | Alpha191_187 |
| 20 | `growth` | PASS | barra.py | GrowthFactor |

### P2 问题（轻微/待确认）

| 因子 | 说明 |
|------|------|
| `factor_momentum` | 不使用 data_source（可能是简单计算因子） |

---

## 覆盖率分析

| 类别 | 因子数 | 覆盖率 | 抽样覆盖 |
|------|--------|--------|----------|
| events | 23 | 3.0% | 1/23 (4%) |
| financial | 142 | 18.5% | 3/142 (2%) |
| intraday | 22 | 2.9% | 1/22 (5%) |
| macro | 6 | 0.8% | 0/6 (0%) |
| momentum | 32 | 4.2% | 1/32 (3%) |
| other | 27 | 3.5% | 1/27 (4%) |
| qlib | 292 | 38.0% | 7/292 (2%) |
| quality | 5 | 0.7% | 1/5 (20%) |
| risk | 36 | 4.7% | 1/36 (3%) |
| signals | 4 | 0.5% | 0/4 (0%) |
| style | 83 | 10.8% | 2/83 (2%) |
| technical | 59 | 7.7% | 1/59 (2%) |
| volume | 37 | 4.8% | 1/37 (3%) |

---

## 后续行动

### 立即行动
1. 在本地环境安装依赖：`uv sync --all-extras`
2. 运行完整验证：`python validate_factors.py`
3. 检查生成的 CSV 报告中的具体问题

### 长期改进
1. 考虑添加因子注册前的静态检查（如 `compute` 方法存在性）
2. 建立 CI 流程，每次 PR 自动运行因子抽样验证
3. 监控低覆盖率类别（如 macro、signals）的因子质量

---

*报告自动生成于 2026-05-25 22:11:05*
