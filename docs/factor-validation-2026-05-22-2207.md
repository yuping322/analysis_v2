# 因子随机抽样验证报告

生成时间: 2026-05-22 22:07:14

## 执行环境

- 工作目录: /sessions/tender-confident-sagan/mnt/analysis_v2
- 因子目录: /sessions/tender-confident-sagan/mnt/analysis_v2/analysis_v2/factors
- 验证方法: 静态分析（源码解析）

## 抽样计划

- 测试标的: 000001.XSHE（平安银行）
- 测试日期: 2024-12-25, 2024-12-26, 2024-12-27
- 抽样方法: 分层随机抽样（每类最多2个）
- 随机种子: 42

## 验证结果统计

| 指标 | 值 |
|------|-----|
| 总因子数 | 768 |
| 抽样数量 | 20 |
| 测试日期数 | 3 |

### 按类别统计

| 类别 | 数量 |
|------|------|
| qlib | 292 |
| financial | 85 |
| quality | 67 |
| technical | 59 |
| guosheng | 57 |
| momentum | 32 |
| sentiment | 30 |
| intraday | 28 |
| volume | 25 |
| volatility | 21 |
| barra | 15 |
| value | 11 |
| other | 7 |
| events | 7 |
| macro | 6 |
| money_flow | 6 |
| price_position | 6 |
| custom | 5 |
| northbound | 4 |
| growth | 3 |
| gs_quant | 2 |

### 抽样因子列表

| # | 因子名称 | 类别 | 来源文件 |
|---|---------|------|----------|
| 1 | `cube_of_size` | value | style_value.py |
| 2 | `np_parent_growth` | growth | style_growth.py |
| 3 | `davol_10` | volume | volume.py |
| 4 | `net_asset_growth_rate` | financial | financials.py |
| 5 | `growth_regime` | macro | macro.py |
| 6 | `zscore_slope` | custom | custom.py |
| 7 | `ma_5` | technical | technical.py |
| 8 | `non_linear_size` | other | size_derived.py |
| 9 | `cash_to_current_liability` | quality | style_quality.py |
| 10 | `volatility_120` | volatility | volatility_extended.py |
| 11 | `circulating_cap` | value | style_value.py |
| 12 | `distance_to_high_20` | price_position | price_position.py |
| 13 | `bias_6` | technical | technical.py |
| 14 | `gs_rolling_sortino` | gs_quant | gs_quant_factors.py |
| 15 | `gs_rolling_sharpe` | gs_quant | gs_quant_factors.py |
| 16 | `alpha101_013` | qlib | qlib_alpha.py |
| 17 | `residual_volatility` | barra | barra.py |
| 18 | `factor_momentum` | custom | custom.py |
| 19 | `inv_turnover` | guosheng | guosheng.py |
| 20 | `performance_surprise` | events | events.py |

## 覆盖分析

本次抽样覆盖了 16 个类别，完整覆盖分布如下：

- 高覆盖类别（>50%）: 详见类别统计
- 中覆盖类别（20-50%）: 
- 低覆盖类别（<20%）: 

## 已知问题

由于磁盘空间限制（/sessions 分区 100% 满），无法安装运行时依赖（duckdb 等），
因此本次验证采用静态分析方法。未来应定期运行完整运行时验证。

## 下一步

1. 清理 /sessions 分区释放空间
2. 运行完整运行时验证脚本
3. 修复发现的问题

---
*此报告由自动化任务生成*
