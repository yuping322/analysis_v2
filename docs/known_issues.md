# 已知问题

> 本文档原是 `CONTEXT.md` 的一节，因违反 glossary 与实现分离原则于 2026-07-16 迁出。
>
> 下表更新于 2026-07-19。所有历史 issue 都已在 2026-07-02 ~ 2026-07-19 的提交中修复，
> 本节保留以备审计。新发现 issue 请按表 4 字段补充并在 AGENTS.md 变更历史中登记一笔。

## 数据适配层

| ID | 问题 | 状态 | 证据 |
|----|------|------|------|
| 1 | `get_stock_hot_rank` (AKShare): 硬编码 `symbol="SZ000665"`（湖北广电） | ✅ 已修复 (commit `e4b0fee2b`) | `analysis_v2/data/akshare_adapter.py:4604` 现在调用 `ak.stock_hot_rank_em()`，无 symbol 参数 |
| 2 | `get_policy_news` (AKShare): stub，仅 Tushare 有实现 | ✅ 已修复 | `akshare_adapter.py:4728` 现在使用 `_fetch_policy_news_fallback` 取财新 `stock_news_main_cx` 数据，按 tag 过滤 + 从 URL 解析 `pub_date` 后再按 `start_date`/`end_date` 过滤 |
| 3 | `get_performance_forecast` (AKShare): 忽略 `start_date`/`end_date` 参数 | ✅ 已修复 | `akshare_adapter.py:3121-3124` 现在按 `announce_date` 过滤 `start_date` ≤ 公告日 ≤ `end_date` |

> 隐藏 bug（修复同类项 Issue 2 时附带发现）：`AKShareDataSource._fetch_policy_news_fallback`
> 在 2026-07-19 之前仍带 `@staticmethod` 装饰器，调用 `self._fetch_policy_news_fallback(...)`
> 会把 `start_date` 字符串错误绑定到 `self` 形参，导致 fallback 永不着陆。已移除装饰器。

## 平台

- **dv_ratio / dv_ttm 缺失（Bug 23）**：✅ 已修复
  `stock_valuation` 表中 `tushare_backfill` 来源的历史分区现已含 `dv_ratio` 和 `dv_ttm` 列
  （采样 2020-04 / 2020-06 / 2022-03 等日期，列均已存在且非空率正常）。
  补齐脚本：`scripts/fix_data/p1_backfill_peg_ps_pcf_turnover.py`、`scripts/fix_data/backfill_valuation_derived.py`。

- **ML v3 rolling_ic_series 路径问题（Bug 26）**：✅ 已修复（代码层面已不在）
  现阶段 `analysis_v2/ml/platform/components/backtest/rolling_backtest.py` 的
  `RollingBacktestComponent` 把 `ic_series` 作为 ctx panel 存档，**不再写 `rolling_ic_series.csv`**。
  `data_cache/temp/ml/v3/rolling_backtest/rolling_ic_series_20260511_223731.csv` 系历史输出，
  无当前 reader，可保留作历史档。新写入路径均带日期后缀。

- **Rank 变换单调性（Bug 27）**：保留为预期行为说明（非 bug）
  对横截面 long/short 策略，任何单调变换（rank、zscore、`abs(rank)`）产生相同的回测指标。
  如需有意义地比较变换效果，应使用非 rank-based 策略或对比 directional exposure。
  说明见 `analysis_v2/ml/__init__.py:14`。
