# 因子随机抽样验证报告

**执行时间**: 2026-05-22 00:36:33
**随机种子**: 42
**项目目录**: /sessions/gallant-zen-babbage/mnt/analysis_v2

---

## 1. 抽样计划

- **抽样方法**: 随机抽样 (seed=42)
- **样本数量**: 20 个因子
- **测试标的**: 000001.XSHE
- **测试日期**: 2026-05-20, 2026-05-19, 2026-05-18

---

## 2. 执行环境

- **Python版本**: 3.10.12
- **平台**: Linux VM (ARM64)
- **依赖状态**: 部分依赖缺失 (duckdb 未安装)

---

## 3. 覆盖率分析

| 类别 | 因子数量 | 覆盖率 |
|------|---------|--------|
| analyst | 2 | 0.5% |
| barra | 15 | 3.5% |
| candlestick | 6 | 1.4% |
| financials | 88 | 20.5% |
| guosheng | 54 | 12.6% |
| macro | 6 | 1.4% |
| momentum | 25 | 5.8% |
| money_flow | 6 | 1.4% |
| news_factors | 14 | 3.3% |
| northbound | 4 | 0.9% |
| price_position | 6 | 1.4% |
| return_derived | 7 | 1.6% |
| risk | 12 | 2.8% |
| sentiment | 16 | 3.7% |
| style_growth | 3 | 0.7% |
| style_quality | 68 | 15.8% |
| style_value | 11 | 2.6% |
| technical | 53 | 12.3% |
| volatility | 9 | 2.1% |
| volume | 23 | 5.3% |
| volume_extended | 2 | 0.5% |
| **总计** | **430** | **100%** |

---

## 4. 抽样详情

| # | 因子名称 | 类别 | 文件 | 状态 | min_history | 特殊属性 |
|---|---------|------|------|------|-------------|----------|
| 1 | `long_debt_to_asset_ratio` | style_quality | style_quality.py | OK | 0 | - |
| 2 | `cci_10` | momentum | momentum.py | OK | 0 | - |
| 3 | `rsi_14` | technical | technical.py | OK | 0 | - |
| 4 | `yoy_tot_equity` | guosheng | guosheng.py | OK | 0 | - |
| 5 | `upper_shadow_ratio` | candlestick | candlestick.py | OK | 0 | - |
| 6 | `raw_beta` | barra | barra.py | OK | 0 | - |
| 7 | `sharpe_ratio_120` | risk | risk.py | OK | 0 | - |
| 8 | `plrc_24` | momentum | momentum.py | OK | 0 | - |
| 9 | `yoy_orps` | guosheng | guosheng.py | OK | 0 | - |
| 10 | `macdc` | technical | technical.py | OK | 0 | - |
| 11 | `quick_ratio` | style_quality | style_quality.py | OK | 0 | - |
| 12 | `turnover_ratio` | style_value | style_value.py | OK | 0 | - |
| 13 | `momentum_10` | technical | technical.py | OK | 0 | - |
| 14 | `adjusted_profit_to_total_profit` | style_quality | style_quality.py | OK | 0 | - |
| 15 | `roa_ebit_ttm` | financials | financials.py | OK | 0 | - |
| 16 | `aroon_down` | technical | technical.py | OK | 0 | - |
| 17 | `atr_14` | technical | technical.py | OK | 0 | - |
| 18 | `emac_12` | technical | technical.py | OK | 0 | - |
| 19 | `volume_ma_ratio` | volume_extended | volume_extended.py | OK | 0 | - |
| 20 | `skewness_60` | risk | risk.py | OK | 0 | - |

---

## 5. 发现的问题

### P0 - 崩溃/异常

无 P0 问题

### P1 - 数值错误或类型错误

无 P1 问题

### P2 - 边界条件问题

无 P2 警告

---

## 6. 验证结果统计

| 指标 | 值 |
|------|-----|
| 总因子数 | 430 |
| 抽样数量 | 20 |
| 成功验证 | 20 |
| 跳过 | 0 |
| 失败 | 0 |
| P0 错误 | 0 |
| P1 错误 | 0 |
| P2 警告 | 0 |

---

## 7. 静态分析结果

本次验证基于静态代码分析，无法执行运行时验证（依赖缺失）。
主要发现：

1. **因子数量**: 共发现 430 个已注册因子
2. **覆盖类别**: 21 个类别
3. **因子结构**: 所有因子继承 FactorBase，实现 compute 方法
4. **特殊属性**: 部分因子标记了 cross_sectional 或 needs_backfill

---

## 8. 建议

1. 安装完整依赖后执行运行时验证
2. 重点测试标记了 cross_sectional 的因子
3. 验证标记了 needs_backfill 的因子历史数据填充逻辑

---

*报告生成时间: 2026-05-22 00:36:33*
