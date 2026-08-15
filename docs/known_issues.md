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

  对横截面 long/short 策略，任何单调变换（rank、zscore、`abs(rank)`）产生相同的回测指标。
  如需有意义地比较变换效果，应使用非 rank-based 策略或对比 directional exposure。
  说明见 `analysis_v2/ml/__init__.py:14`。

- **读侧 `compat_after_read` 全部不传 `schema` 参数（Bug 29）**：✅ 已修复
  8 个 call site（`core/cache/store.py:394/655/699/725/820`、
  `core/store/duckdb.py:187/231/629`）从未向 `compat_after_read(schema=...)` 传 schema，
  导致 plan §2.4 方案 2-A 的"读侧 schema 防御"100% 静默失效——缺失列不会 NaN 补回、
  DuckDB 返回的 int 列不会还原成 Int64、列顺序不会按 schema 重排。受影响表：
  `analyst_report`（259/960 分区缺 `pub_date`）/ `financial_*` / `limit_up_pool` /
  `commodity_futures_daily` 等 23 张 schema-drift 表。修复：每个 call site 显式
  传 `schema=`（`FactorStore` 传 `FACTOR_BASE_SCHEMA`，DuckDB 走新增 helper
  `_resolve_table_schema` / `_infer_schema_from_path` 从 `TABLES` 查注册 schema）。
  详见 `docs/bug_summary_20260728.md` BUG-29。

- **`_order_columns` 在 `schema is not None` 时丢弃非 schema 列（Bug 30）**：✅ 已修复
  与 plan §2.4 第 4 步的设计意图相反（"保留，不做删除"——兼容适配器升级期字段共存）。
  与 BUG-29 必须同次修：schema 接通后 FactorStore 的因子列（`factor_a` / `factor_b` 等
  不在 `FACTOR_BASE_SCHEMA` 中）会被全部裁掉。修复：`compat_after_read` 与
  `_order_columns` 新增 `preserve_extra=True`（默认）参数，schema 列在前、extras
  按字母序追加在末尾；显式传 `preserve_extra=False` 仍可丢弃。详见
  `docs/bug_summary_20260728.md` BUG-30。

> 共同回归：`tests/core/test_schema_consistency.py` 18 测试全过；
> `tests/core/` + `tests/data_download/` + `tests/factor_batch/` 437 测试全过，0 回归。

- **`UnifiedEvaluator._load_close` 未处理三复权行（Bug 34）**：🚧 已记录，未修复
  与 2026-07-25 在 `core/factor_cache.py:634-646` 修过的 P0 数据腐败同源复现：
  `evaluation/reporting/unified.py:484-557` 绕过 FactorCache 直接手扫 `stock_daily`
  parquet，只用 `keep="last"` 去重、不读 `adjust` 列 → 2026-05-28 ~ 07-20 约 40 个
  三复权 partition 下 `evaluate()`/`evaluate_batch()` 的 close 面板可能选中 hfq 变体
  （实测 2026-07-08 median close 8.20 vs 正确 13.90），污染 returns → spread/score/backtest。
  同源附带问题：`universe` 参数实际未过滤、只读 `data*.parquet` 首文件、绕过 data 层。
  详见 `docs/bug_summary_20260806.md` BUG-34。
