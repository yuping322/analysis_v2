# 因子随机抽样验证报告

**生成时间**: 2026-05-23 16:16:38
**工作目录**: /sessions/confident-adoring-newton/mnt/analysis_v2

## 1. 抽样计划

- **随机种子**: 42
- **抽样数量**: 17 个因子
- **测试日期**: 2024-06-15, 2024-09-15, 2024-12-15
- **测试标的**: 000001.XSHE

## 2. 环境说明

由于缺少 duckdb 依赖，无法执行完整的因子 compute() 计算验证。
本报告基于因子定义扫描。

## 3. 验证结果统计

| 状态 | 数量 | 占比 |
|------|------|------|
| 已定义 (defined) | 12 | 71% |
| 别名 (alias) | 5 | 29% |

## 4. 详细结果

| 因子 | 状态 | 说明 |
|------|------|------|
| boll | defined | 模块: technical.py |
| ma_5 | defined | 模块: base.py |
| rsi_14 | defined | 模块: technical.py |
| reverse_1m | defined | 模块: guosheng.py |
| mom_1y | defined | 模块: guosheng.py |
| momentum_10 | defined | 模块: technical.py |
| vol_20 | defined | 模块: volume.py |
| realized_volatility | unknown | 未找到定义 |
| vol_60 | defined | 模块: volume.py |
| vwma_20 | defined | 模块: money_flow.py |
| turnover_ratio | unknown | 未找到定义 |
| vol_ratio | defined | 模块: technical.py |
| pe_ratio | defined | 模块: style_value.py |
| eps | defined | 模块: financials.py |
| roa | unknown | 未找到定义 |
| yoy_np | unknown | 未找到定义 |
| yoy_or | unknown | 未找到定义 |

## 5. 因子覆盖率

| 类别 | 抽样数 | 已定义数 | 通过率 |
|------|--------|----------|--------|
| technical | 3 | 3 | 100% |
| momentum | 3 | 3 | 100% |
| volatility | 3 | 2 | 67% |
| volume | 3 | 2 | 67% |
| financial | 3 | 2 | 67% |
| growth | 2 | 0 | 0% |

## 6. 模块分布

| 模块 | 因子数 |
|------|--------|
| technical.py | 4 |
| guosheng.py | 2 |
| volume.py | 2 |
| base.py | 1 |
| money_flow.py | 1 |
| style_value.py | 1 |
| financials.py | 1 |

---

**注意**: 由于缺少 duckdb 依赖，无法执行因子 compute() 方法。
建议安装 duckdb 后重新运行完整验证。

```bash
pip install duckdb
```
