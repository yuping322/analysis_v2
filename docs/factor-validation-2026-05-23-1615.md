# 因子随机抽样验证报告

**生成时间**: 2026-05-23 16:15:16
**工作目录**: /sessions/confident-adoring-newton/mnt/analysis_v2

## 1. 抽样计划

- **随机种子**: 42
- **抽样数量**: 17 个因子
- **测试日期**: 2024-06-15, 2024-09-15, 2024-12-15
- **测试标的**: 000001.XSHE

## 2. 验证结果统计

| 状态 | 数量 | 占比 |
|------|------|------|
| 正常 | 0 | 0% |
| 异常 | 17 | 100% |

## 3. 详细结果

| 因子 | 状态 | 说明 |
|------|------|------|
| boll | import_error | No module named 'duckdb' |
| ma_5 | import_error | No module named 'duckdb' |
| rsi_14 | import_error | No module named 'duckdb' |
| reverse_1m | import_error | No module named 'duckdb' |
| mom_1y | import_error | No module named 'duckdb' |
| momentum_10 | import_error | No module named 'duckdb' |
| vol_20 | import_error | No module named 'duckdb' |
| realized_volatility | import_error | No module named 'duckdb' |
| vol_60 | import_error | No module named 'duckdb' |
| vwma_20 | import_error | No module named 'duckdb' |
| turnover_ratio | import_error | No module named 'duckdb' |
| vol_ratio | import_error | No module named 'duckdb' |
| pe_ratio | import_error | No module named 'duckdb' |
| eps | import_error | No module named 'duckdb' |
| roa | import_error | No module named 'duckdb' |
| yoy_np | import_error | No module named 'duckdb' |
| yoy_or | import_error | No module named 'duckdb' |

## 4. 问题因子

- **boll** (import_error): No module named 'duckdb'
- **ma_5** (import_error): No module named 'duckdb'
- **rsi_14** (import_error): No module named 'duckdb'
- **reverse_1m** (import_error): No module named 'duckdb'
- **mom_1y** (import_error): No module named 'duckdb'
- **momentum_10** (import_error): No module named 'duckdb'
- **vol_20** (import_error): No module named 'duckdb'
- **realized_volatility** (import_error): No module named 'duckdb'
- **vol_60** (import_error): No module named 'duckdb'
- **vwma_20** (import_error): No module named 'duckdb'
- **turnover_ratio** (import_error): No module named 'duckdb'
- **vol_ratio** (import_error): No module named 'duckdb'
- **pe_ratio** (import_error): No module named 'duckdb'
- **eps** (import_error): No module named 'duckdb'
- **roa** (import_error): No module named 'duckdb'
- **yoy_np** (import_error): No module named 'duckdb'
- **yoy_or** (import_error): No module named 'duckdb'

---

**验证方法**: 调用 factor.compute() 方法
