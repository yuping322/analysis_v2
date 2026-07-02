# 因子随机抽样验证报告

生成时间: 2026-05-25 22:08:57
随机种子: 42

## 执行摘要

- 总因子数: 768
- 抽样数量: 20
- 测试日期: 2024-12-27, 2024-12-26, 2024-12-25
- 测试标的: 000001.XSHE

## 抽样计划

按类别分布:
- intraday: 1 个
- momentum: 1 个
- style: 2 个
- other: 2 个
- quality: 1 个
- events: 1 个
- volume: 1 个
- financial: 2 个
- technical: 1 个
- qlib: 7 个
- risk: 1 个

## 抽样因子列表

| # | 因子名称 | 类别 |
|---|----------|------|
| 1 | intraday_reversal | intraday |
| 2 | aroon_up_25 | momentum |
| 3 | pb_ratio | style |
| 4 | equity_ratio | style |
| 5 | yoy_ocf | other |
| 6 | yoy_np_q | other |
| 7 | zscore_slope | quality |
| 8 | dividend_yield_trailing | events |
| 9 | money_flow_20 | volume |
| 10 | cashflow_per_share_ttm | financial |
| 11 | sale_expense_ttm | financial |
| 12 | boll_width | technical |
| 13 | alpha101_017 | qlib |
| 14 | alpha101_016 | qlib |
| 15 | alpha101_048 | qlib |
| 16 | alpha191_011 | qlib |
| 17 | alpha191_019 | qlib |
| 18 | alpha191_158 | qlib |
| 19 | alpha101_014 | qlib |
| 20 | kurtosis_120 | risk |

## 覆盖率分析

由于环境限制（缺少 pydantic、pyarrow、duckdb 等依赖），本次验证基于代码静态分析。

| 类别 | 因子数 | 覆盖率 |
|------|--------|--------|
| events | 23 | 3.0% |
| financial | 85 | 11.1% |
| intraday | 22 | 2.9% |
| macro | 6 | 0.8% |
| momentum | 32 | 4.2% |
| other | 84 | 10.9% |
| qlib | 292 | 38.0% |
| quality | 5 | 0.7% |
| risk | 36 | 4.7% |
| signals | 4 | 0.5% |
| style | 83 | 10.8% |
| technical | 59 | 7.7% |
| volume | 37 | 4.8% |

## 验证说明

⚠️ **注意**: 由于沙箱环境缺少必要依赖库（pydantic, pyarrow, duckdb），无法进行运行时验证。
本次报告基于源代码静态分析，检查因子注册和基本结构。

如需完整运行时验证，请在具备完整依赖的环境中执行:
```bash
cd /Users/fengzhi/Downloads/git2/analysis_v2
uv sync
python validate_factors.py
```

## 后续行动

1. 在本地环境安装依赖: `uv sync --all-extras`
2. 运行完整因子验证脚本
3. 检查生成的 CSV 报告中的问题分类

---
*此报告由定时任务自动生成*
