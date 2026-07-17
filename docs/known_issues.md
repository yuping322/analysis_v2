# 已知问题

> 本文档原是 `CONTEXT.md` 的一节，因违反 glossary 与实现分离原则于 2026-07-16 迁出。

## 数据适配层

1. `get_stock_hot_rank` (AKShare): 硬编码 `symbol="SZ000665"`（湖北广电），疑似 bug
2. `get_policy_news` (AKShare): stub，仅 Tushare 有实现
3. `get_performance_forecast` (AKShare): 忽略 start_date/end_date 参数

## 平台

- `dv_ratio` / `dv_ttm` 缺失（Bug 23）：`stock_valuation` 表中 tushare_backfill 来源的 7.3M 行缺少 `dv_ratio` 和 `dv_ttm` 列。需通过 `data sync bulk` 重新拉取补齐，或使用 `scripts/data/fix_stock_valuation*.py` 中的 backfill 逻辑计算（`dv_ratio = 现金分红 / 总市值`，`dv_ttm = 12 个月滚动分红 TTM / 总市值`）。
- ML v3 rolling_ic_series 路径问题（Bug 26）：`data_cache/temp/ml/v3/rolling_backtest/rolling_ic_series.csv` 为无日期后缀的遗留路径；实际输出文件带日期（如 `rolling_ic_series_20260703.csv`）。读取时优先按日期匹配，找不到再 fallback 到无后缀版本。
- Rank 变换单调性（Bug 27）：对横截面 long/short 策略，任何单调变换（rank、zscore、`abs(rank)`）产生相同的回测指标。这是预期行为，不是 bug。如需有意义地比较变换效果，应使用非 rank-based 策略或对比 directional exposure。详见 `analysis_v2/ml/__init__.py`。
