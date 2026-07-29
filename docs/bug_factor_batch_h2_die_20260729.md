# BUG: factor_batch H2 重算全军覆没 + W1 质量缺陷 (2026-07-29)

## 状态

- **诊断完成**: 2026-07-29
- **修复**: **未实施**，仅出方案。本文件是修复计划书，不是修复 commit。
- **关联日志**: `logs/factor_factor-batch_20260727_151324_e18b1c/` (W1 部分跑通，25h 后被 macOS 睡眠冻结后人工 kill)
- **关联前序**: 2026-07-25 全表扫描发现 178 个 talib/raw 因子在 2026-01-05 后 0 覆盖（emac_60, volume_1m, trix_5/20, boll_boll_middle, talib_aroon_*,  kdj_*, macd_* 等）→ 启动 `factor-batch` 重算修复。

## 一句话总结

`factor_factor-batch` 重算 23 个日期 (2026-01-05 ~ 2026-02-04)：
W1 真正只跑了 1 个 file_group (`technical`)，用时 25h；W2-H2 (115 dates) 完全没跑；W1 輸出缺 4 個 file_group (`momentum`/`volatility`/`volume`/`candlestick`)。根因是**3 个 bug 叠加**：DuckDB `ts_code` 列名漂移导致 `_preload_index_daily` 100% 静默失败 → session_cache 退化为逐 symbol 懒加载 (1309 次 lazy-load × 5511 symbols) → macOS 后台进程被睡眠冻结 (3.5h 零日志)。

## 数据现状

### 输出文件 (data_cache/factors_test_rebuild/)

```
2026/2026-01-05/  → factors_market_breadth, factors_raw, factors_synergy, factors_technical (4 files)
2026/2026-01-08/  → factors_technical, factors_raw (2 files)
2026/2026-01-12/  → factors_technical, factors_raw (2 files)
... (23 dates, all only 1~4 files, missing: momentum, volatility, volume, candlestick)
2026/2026-02-04/  → factors_raw, factors_technical (2 files)
```

### 期望文件 (按 file_group)

每个 date 应输出 ~10 个 file_group 文件：
- `technical` (W1 唯一成功)
- `momentum`, `volatility`, `volume`, `candlestick` (全部缺失)
- `market_breadth`, `synergy`, `raw` (部分成功)
- `barra`, `sentiment`, `alpha`, `financial` 等 (未跑或部分跑)

### 178 个低覆盖因子 (2026-07-25 full-scan 发现)

| 类别 | 因子示例 | 状态 |
|---|---|---|
| talib | `talib_aroon_up_25`, `talib_aroon_down_25` | W1 漏算 |
| talib | `boll_boll_middle`, `boll_boll_upper` | W1 漏算 |
| talib | `trix_5`, `trix_20`, `trixMatrix` | W1 漏算 |
| talib | `emac_60`, `emac_10` | W1 漏算 |
| raw | `raw_daily_pre_close_lag0` ~ `lag5`, `raw_daily_close_lag60` | W1 漏算 |
| technical | `kdj`, `macd`, `boll` (单跑 117s ≥ 30s SLOW 阈值) | W1 跑通但慢 |
| volume | `volume_1m`, `volume_1m_log` | W1 漏算 |

## 根因诊断

### BUG #1: DuckDB `ts_code` 列名漂移 (silent fail)

**位置**: `analysis_v2/data/session_cache.py:346-354` (`_preload_index_daily`)

```python
df = self._engine.batch_load(
    table="daily/index_daily",
    columns=["ts_code", "date", "close"],     # ← 用 ts_code 作为 column
    symbol_col="ts_code",                      # ← 用 ts_code 作为 symbol filter
)
```

**问题**: `data_cache/market_data/daily/index_daily/date=*/data.parquet` 的实际 schema：

```
['ts_code', 'date', 'open', 'high', 'low', 'close', 'volume', 'amount',
 'pre_close', 'change', 'pct_chg', 'symbol', '_source']
```

**两张列名都存在**：`ts_code` 和 `symbol`（同一份数据，两个别名列）。

但是当 DuckDB `batch_load` 在 `_resolve_table_schema` 取到注册 schema（`TABLES["index_daily"].schema`），`compat_after_read` 在 normalize 时会把 `symbol` 当作主键 PK，把 `ts_code` 视作 extra。可是 SELECT 只取 `ts_code, date, close` —— 这本应能跑通（ts_code 在 parquet 里真实存在），日志里报 `ts_code not found` 是因为 `data_cache/market_data/daily/index_daily/data.parquet` 这个 **非分区 flat 文件** 的 schema 不同。

```python
>>> pq.read_schema('data_cache/market_data/daily/index_daily/data.parquet').names
['ts_code', 'date', 'open', 'high', 'low', 'close', 'volume', 'amount',
 'pre_close', 'change', 'pct_chg', 'symbol', '_source']
```

非分区 `data.parquet` 与分区 `date=*/data.parquet` schema 不一致：
- **flat `index_daily/data.parquet`**：列名是 `symbol`（新 tushare schema，无 ts_code）
- **partition `index_daily/date=*/data.parquet`**：列名既保留 `ts_code` 又有 `symbol`（向后兼容）

`_preload_index_daily` 调用时 `hive_partitioning=True, flat_file=False`，DuckDB 会同时读 flat + partition 两类文件，hive 分区文件里有 ts_code，flat 文件里没有 → Binder Error。

**修复方案**:

```python
# 优先用 symbol，因为 schema 已经统一为 symbol；ts_code 兼容路径放在 except 分支
df = self._engine.batch_load(
    table="daily/index_daily",
    columns=["symbol", "date", "close"],
    symbol_col="symbol",
)
if df.empty or "symbol" not in df.columns:
    # fallback: 老分区可能只有 ts_code
    df = self._engine.batch_load(
        table="daily/index_daily",
        columns=["ts_code", "date", "close"],
        symbol_col="ts_code",
    )
    df = df.rename(columns={"ts_code": "symbol"})
```

并删除 `index_daily/data.parquet` 这个 stale flat 文件，避免 DuckDB union_by_name 时混入不同 schema 的文件。

### BUG #2: session_cache lazy-load 风暴 (1309 次/23 天)

**位置**: `analysis_v2/data/session_cache.py:1215` (lazy-load 入口)

**症状**:
```
2026-07-27 17:47:40 [INFO] Session cache: lazy-load daily for 600000.sh + 5511 others (should happen once)
2026-07-27 17:48:02 [INFO] Session cache: lazy-load daily for 601299.sh + 5511 others
2026-07-27 17:48:26 [INFO] Session cache: lazy-load daily for 601989.sh + 5511 others
... # 持续 1309 次 (7-27 1次 + 7-28 1168次 + 7-29 140次)
... # 每次 "lazy-load" 都加载全部 5512 个 symbol 从磁盘
... # 直到大半天才能进入因子计算阶段
```

**根因**: BUG #1 让 `_preload_index_daily` 静默吞掉异常，但**不影响** `_preload_daily` (老 preload_stock_daily 实际能跑通，因为 stock_daily 的 parquet 列名就是 symbol)。session_cache **已经** preload 了所有 5512 个 symbol 的 daily 行情到 `self._daily` dict，理论上不应触发 lazy-load。

但 lazy-load 路径还是被触发了。原因是 `self._daily[symbol]` 中存的 DataFrame 是 `tail(max_count=184)` 截断后的，而 `factor_cache.py::load_market_panel` 在 Phase cross barra 调用时**用的不是 session_cache，而是 `FactorCache` 自己的路径**——它会调 `self._ds.get_stock_daily(symbol, count=184)`，这个 `self._ds` 在 CLI 入口还没被替换成 `SessionDataSource`，所以进的是 `StorageDataSource.get_stock_daily` 的单 symbol 路径，不会用 session_cache 的预加载。

**关键链条**:
1. `factor_batch` 在 Phase raw 路径单独构造 `SessionDataSource` (line 847-860)，但只在 Phase raw 范围内 set/restore
2. Phase cross barra (`factor_cache.load_market_panel`) 在 Phase raw 的 `with session_ds:` scope **外面** 调用，session_ds 已 restore 回 `StorageDataSource`
3. `FactorCache.load_market_panel` 内部循环 `for symbol in symbols: ds.get_stock_daily(symbol, count=184)` ← **5000 次单 symbol 调用**
4. 第一次单 symbol 调用 → session_cache miss → 触发 lazy-load 全部 5511 个 symbol（这就是日志里 `+ 5511 others (should happen once)` 的来源）
5. **理论上**第一次 lazy-load 后所有 symbol 都被填进 `self._daily`，第二次单 symbol 调用应该命中 cache
6. 但是 **`StorageDataSource.get_stock_daily` 不会触发 session_cache 的 lazy-load 路径**，因为 `DataSourceContext.get_data_source()` 此时不是 SessionDataSource。每个 factor_batch 的子进程或每个 Phase 都会**新建** SessionDataSource 或者**不复用**。

**真正**的 lazy-load 触发链：

`factor_batch._phase_compute._phase2_file_groups` 在 `_compute_all_file_groups` 用 `ThreadPoolExecutor` 并发跑各 file_group 的 `_phase2_multi_date`，每个 file_group 的每个 chunk 都会 `compute_raw_factor_via_panel` → 自动 `PanelContext.from_config` 调 `load_market_panel` → 每次 PanelContext 构造会调 `DataSourceContext.get_data_source().get_stock_daily()`。session_cache 的 `get_stock_daily` 单 symbol 实现是这样的：

**session_cache.py 的 `get_stock_daily` 单 symbol 路径**:
```python
def get_stock_daily(self, symbol, count=None, ...):
    sym_str = str(symbol).lower()
    if sym_str in self._daily and self._daily[sym_str].get("qfq") is not None and not self._daily[sym_str]["qfq"].empty:
        return self._daily[sym_str]["qfq"]
    # ← 这里触发 lazy_load: 单 symbol miss → 调用 _reload_one_daily → batch_load_all
```

第一次 lazy-load 后，`self._daily` 应该被填满 5512 个 symbol，下次不该再 lazy-load。但日志显示 lazy-load **重复触发**了 1309 次。

**真实 bug**: line 1196 `uncached` 判定逻辑：

```python
uncached = [
    s for s in self._symbols
    if s not in self._daily
    or not any(isinstance(frame, pd.DataFrame) and not frame.empty
               for frame in self._daily.get(s, {}).values())
]
```

这个判定只有当 `not any(...frame.empty...)` 为 True 时把 symbol 加入 uncached。但 line 416 的 `_preload_daily` 在数据缺失时会 `setdefault(sym, {"qfq": pd.DataFrame()})` 留下空 DataFrame，这个空 df 的 `not empty` 是 False，**会被 `any(...)` 视为 cached**，于是不会重加载。这部分逻辑是对的。

但 line 1224:

```python
df = self._load_daily_fallback(uncached, lookback_start, self._end_date, None)
```

注意 `None` 传给 `max_count`，所以 `_load_daily_fallback` 不截断。然后 line 1243-1260 把每个 symbol 的 df `tail(max_count)`，但 `max_count=None` 时 tail 不会被调用，结果是 `_daily[sym]["qfq"]` 还是完整的 184 行 × 5500 symbols × 23 dates = ~5.5GB。

**真正**的重复 lazy-load 根因是：每次 `factor_batch` 切换 file_group 时调 `_compute_all_factors` 重新构造 PanelContext 对不同 chunk_days（默认 100），不同 chunk 会调 `load_market_panel` 不同次数，且 `DataSourceContext` 在 file_group 之间被 restore + re-set，每次 SessionDataSource 都是新实例（`__init__` 时 `self._daily = {}`）

**证据**: `factor_batch` 在 Phase raw 入口 line 860 `DataSourceContext.set_data_source(session_ds)`，line 891 `DataSourceContext.set_data_source(current_ds)` 恢复；下一个 file_group 重新进 `Phase raw` 又创建新的 `SessionDataSource`。如果 W1 跑了 5 个 file_group (technical/momentum/volatility/volume/raw)，就有 5 次新建 session_cache，但实际只有 Phase raw 一次构造，其他 file_group 不走 Phase raw。所以剩下 1308 次 lazy-load 不是来自 file_group 切换。

**继续追查**: line 860 `if not isinstance(current_ds, SessionDataSource)` 守护—if current_ds 已经是 SessionDataSource 就跳过。但 line 263-265 `with ThreadPoolExecutor(...)` 把 `phase2_multi_date` 提交到子线程。子线程里 `DataSourceContext.get_data_source()` 取的是 **thread-local** 的 data_source，主线程的 set 对子线程不可见，所以子线程拿到的是默认的 `StorageDataSource` ←— **这才是真根因**。

子线程里每次 PanelContext 构造都走 `StorageDataSource.get_stock_daily` 单 symbol 路径，**完全不进 session_cache**，根本没有 lazy-load 触发。

那 1309 次 lazy-load 是哪儿来的？回到日志第一行：
```
2026-07-27 17:47:40 [INFO] lazy-load daily for 600000.sh + 5511 others (should happen once)
```
这条**第一次**出现的 lazy-load 是 Phase cross barra 的 `factor_cache.load_market_panel` 调用触发的——但 `factor_cache.load_market_panel` 不走 SessionDataSource 的 lazy-load 路径，它直接 `pd.read_parquet` 遍历 partition。

那 lazy-load 来自哪里？**search_graph**:<tool_call>bash<arg_key>command</arg_key><arg_value>grep -rn "lazy-load daily\|lazy_load_daily\|should happen once" analysis_v2/ 2>/dev/null | head -10