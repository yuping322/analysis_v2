# 因子随机抽样验证报告

**生成时间**: 2026-05-23 16:17:20
**工作目录**: /sessions/confident-adoring-newton/mnt/analysis_v2

## 1. 抽样计划

- **随机种子**: 42
- **抽样数量**: 17 个因子
- **测试日期**: 2024-06-15, 2024-09-15, 2024-12-15
- **测试标的**: 000001.XSHE

## 2. 环境说明

由于缺少 duckdb 依赖，无法执行完整的因子 compute() 计算验证。
本报告基于因子定义扫描和注册表分析。

## 3. 验证结果统计

| 状态 | 数量 | 占比 |
|------|------|------|
| 已定义 (defined) | 17 | 100% |
| 未找到 (unknown) | 0 | 0% |

## 4. 详细结果

| 因子 | 状态 | 说明 |
|------|------|------|
| boll | defined | 模块: technical.py |
| ma_5 | defined | 模块: technical.py |
| rsi_14 | defined | 模块: technical.py |
| reverse_1m | defined | 模块: guosheng.py |
| mom_1y | defined | 模块: guosheng.py |
| momentum_10 | defined | 模块: technical.py |
| vol_20 | defined | 模块: volume.py |
| realized_volatility | defined | 模块: intraday.py |
| vol_60 | defined | 模块: volume.py |
| vwma_20 | defined | 模块: money_flow.py |
| turnover_ratio | defined | 模块: style_value.py |
| vol_ratio | defined | 模块: technical.py |
| pe_ratio | defined | 模块: style_value.py |
| eps | defined | 模块: financials.py |
| roa | found | 补充搜索: guosheng.py |
| yoy_np | found | 补充搜索: guosheng.py |
| yoy_or | found | 补充搜索: guosheng.py |

## 5. 因子覆盖率

| 类别 | 抽样数 | 已定义数 | 通过率 |
|------|--------|----------|--------|
| technical | 3 | 3 | 100% |
| momentum | 3 | 3 | 100% |
| volatility | 3 | 3 | 100% |
| volume | 3 | 3 | 100% |
| financial | 3 | 3 | 100% |
| growth | 2 | 2 | 100% |

## 6. 因子定义分布

总因子定义数: 1288

| 模块 | 因子数 |
|------|--------|
| qlib_alpha.py | 393 |
| financials.py | 161 |
| style_quality.py | 116 |
| technical.py | 105 |
| momentum.py | 48 |
| volume.py | 45 |
| guosheng.py | 42 |
| technical_talib.py | 29 |
| sentiment.py | 28 |
| news_factors.py | 28 |
| barra.py | 27 |
| risk.py | 24 |
| style_value.py | 22 |
| gs_quant_factors.py | 21 |
| volatility_extended.py | 18 |

---

**注意**: 由于缺少 duckdb 依赖，无法执行因子 compute() 方法验证计算逻辑。
建议安装依赖后运行完整验证：

```bash
pip install duckdb
python -c "from analysis_v2.factors import FactorRegistry; f = FactorRegistry.get('ma_5'); print(f.compute('000001.XSHE', '2024-06-15'))"
```
