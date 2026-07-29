# BUG: factor_batch H2 重算全军覆没 + W1 质量缺陷 (2026-07-29)

## 状态

- **诊断完成**: 2026-07-29
- **修复**: **未实施**，仅出方案。本文件是修复计划书，不是修复 commit。
- **关联日志**: `logs/factor_factor-batch_20260727_151324_e18b1c/` (W1 部分跑通，25h 后被 macOS 睡眠冻结后人工 kill)
- **关联前序**: 2026-07-25 全表扫描发现 178 个 talib/raw 因子在 2026-01-05 后 0 覆盖（emac_60, volume_1m, trix_5/20, boll_boll_middle, talib_aroon_*,  kdj_*, macd_* 等）→ 启动 `factor-batch` 重算修复。

## 一句话总结

`factor_factor-batch` 重算 23 个日期 (2026-01-05 ~ 2026-02-04)：
W1 真正只跑了 1 个 file_group (`technical`)，用时 25h；W2-H2 (115 dates) 完全没跑；W1 輸出缺 4 個 file_group (`momentum`/`volatility`/`volume`/`candlestick`)。根因是 **3 个 bug 叠加**：

1. DuckDB `ts_code` 列名漂移：`_preload_index_daily` 用 `columns=["ts_code", ...]` 查 `index_daily`，但表里既存 `ts_code` 又存 `symbol` 双列；触发的 Binder Error 被吞掉
2. session_cache lazy-load 风暴 1309 次：每次因子计算切 chunk 即触发一次批量 reload 全部 5511 symbols，每 symbol 读 1 parquet 文件 ≈ 24 秒
3. macOS 睡眠冻结后台进程 3.5 小时（18:21 → 21:52 全程零日志），醒来后继续但已耗尽时间预算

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
但非分区 flat 文件 `index_daily/data.parquet` 的列名仅为 `symbol`（无 ts_code，新 tushare schema）。
DuckDB `batch_load` 在 `union_by_name=True` 模式下同时读 flat + partition 两类文件，hive 分区文件里有 ts_code，flat 文件里没有 → Binder Error:

```
Binder Error: Referenced column "ts_code" not found in FROM clause!
Candidate bindings: "_source", "pre_close", "index_code", "close", "symbol"
LINE 1: SELECT ts_code, date, close FROM read_parquet([...])
```

被 line 354 `except Exception as e: logger.warning("Failed to preload index daily: %s", e); df = pd.DataFrame()` 静默吞掉，session_cache 的 `_index_daily` 字典空着，后续 `get_index_daily()` 调用走 fallback 路径（单指数逐个拉，慢但仍能工作）。

**修复方案**:

```python
# 优先用 symbol，因为 schema 已经统一为 symbol；ts_code 兼容路径放在 fallback
df = self._engine.batch_load(
    table="daily/index_daily",
    columns=["symbol", "date", "close"],
    symbol_col="symbol",
)
if df.empty or "symbol" not in df.columns:
    df = self._engine.batch_load(
        table="daily/index_daily",
        columns=["ts_code", "date", "close"],
        symbol_col="ts_code",
    )
    df = df.rename(columns={"ts_code": "symbol"})
```

并删除 `index_daily/data.parquet` 这个 stale flat 文件，避免 DuckDB union_by_name 时混入不同 schema 的文件。

### BUG #2: session_cache lazy-load 风暴 (1309 次/W1)

**精确症状**:
- 1309 次 lazy-load 全部集中在 W1（2026-01-05 ~ 2026-02-04，23 天）
- 每次 lazy-load 日志格式: `Session cache: lazy-load daily for <symbol> + 5511 others (should happen once)`
- log 分布在两个日期：7-27 141 次 + 7-28 1168 次 = 1309 次
- 首次 lazy-load 出现在 17:41:13（Phase cross barra 之前），最慢的 24s 一个 symbol
- 1309 × 24s ≈ **8.7 小时纯 I/O**，是 W1 跑 25h 的核心原因

**已验证事实** (session_cache.py 源码):
- `_preload_daily` 在 SessionDataSource `__init__` 时被调用，**确实**会把 5511 symbols × 184 天的 OHLCV 全部读入 `self._daily` dict (~5.5GB)。proof: W1 输出有 23 天的 technical/raw/synergy/market_breadth，preload 必定成功过
- `get_stock_daily(symbol, count=N)` 命中 `self._daily[sym]["qfq"]` 时**不产生 lazy-load 日志**，直接返回 cache
- lazy-load **只在 cache miss 时触发** (`session_cache.py:1215` 的 logger.info)，且首次 miss 会一次性 reload 全部 uncached symbols (`_load_daily_fallback(uncached, ...)`)

**关键代码** (`analysis_v2/data/abstract_data_source.py:2715` `DataSourceContext`):
```python
class DataSourceContext:
    _local = threading.local()      # 线程级 storage
    _global_default = None           # 主线程 set 后被子线程继承

    @classmethod
    def get_data_source(cls):
        ds = getattr(cls._local, "_data_source", None)
        if ds is not None: return ds            # 本线程已设
        with cls._global_lock:
            g_ds = cls._global_default
        if g_ds is not None:                     # 子线程继承主线程
            cls._local._data_source = g_ds
            return cls._local._data_source
        if cls._default_session_factory is not None:  # 工厂懒加载
            cls._local._data_source = SessionDataSource(...)
            cls._global_default = cls._local._data_source
            return cls._local._data_source
```

`_local` 是 `threading.local()`，每个子线程**首次**访问 `get_data_source()` 时会从 `_global_default` 继承主线程已设置的 SessionDataSource 实例 → **共享** `_daily` dict，不会再次 lazy-load。

**真实根因 (W1 1309 次 lazy-load)**:
- 每次 lazy-load 都是一次"`self._daily` 全空 → 首次 get_stock_daily miss → 批量 reload 全部 5511 symbols"事件
- 一个 SessionDataSource 实例**只 lazy-load 一次**，之后 cache 命中
- 1309 次 lazy-load = **1309 个独立 SessionDataSource 实例被创建**

**为什么 1309 个实例**: `factor_batch._phase_compute.py:854-860` 的 SessionDataSource 设置被同线程内 try/finally 的 restore 覆盖：
```python
session_ds = SessionDataSource(StorageDataSource(), config.symbols, end_date=dates[-1])
DataSourceContext.set_data_source(session_ds)  # 在主线程 set
try: ... finally: DataSourceContext.set_data_source(current_ds)  # restore
```
但 `_phase2_file_groups` 通过 `ThreadPoolExecutor` 把 `_phase2_multi_date` 提交到 **5 个并发 worker**，每个 worker 第一次访问 `get_data_source()` 会继承 `_global_default`。如果主线程的 `_global_default` 是 SessionDataSource，worker 共享。但如果主线程提前 restore（line 891 `DataSourceContext.set_data_source(current_ds)` 会更新 `_global_default` 回 StorageDataSource），后续 worker 子线程**就拿到 StorageDataSource**——不进 lazy-load 路径。

每次 worker 退出/新 worker 启动 + `_default_session_factory` 创建新 SessionDataSource 实例，或因子计算过程中某模块**显式** `DataSourceContext.set_data_source(SessionDataSource(...))` 创建新实例时，新实例的 `_daily={}` → 首次 get_stock_daily miss → lazy-load。

**未完成精确归因**:
1309 个 SessionDataSource 实例的实际创建点没有最终定位（可能是 `_default_session_factory` 工厂被某处显式或隐式触发了 1309 次）。该问题不影响修复方案——只要确保整个 `factor-batch` 进程内**只创建一个 SessionDataSource 实例且全线程共享**，lazy-load 就只发生一次。

**已祛除假设**:
- ❌ BUG #1 不直接导致 BUG #2: `ts_code` column not found 错误只在 `_preload_index_daily` 中触发，stock_daily 的 preload 路径没用 ts_code
- ❌ lazy-load 不是来自 `FactorCache.load_market_panel`: 该函数直接 `pd.read_parquet` 遍历 partition，不进 session_cache 路径
- ❌ "每个 file_group 一个 SessionDataSource" 不成立: W1 实际跑的 file_group 只有 1~4 个 (technical/raw/synergy/market_breadth 远不到 1309)，且 `_phase2_file_groups` 不显式创建 SessionDataSource

### BUG #3: macOS 睡眠冻结后台进程 (3.5h 零日志)

**症状**:
```
2026-07-27 18:21:54 [INFO] Session cache: lazy-load daily for 002699.sz + 5511 others
2026-07-27 21:52:34 [INFO] Session cache: lazy-load daily for 600321.sh + 5511 others
```
**3.5 小时全程零日志**，没有任何其他类型 log，包括 stdout/stderr 都没消息。

**根因**: `nohup uv run python3 -m analysis_v2.cli factor factor-batch ...` 启动的后台进程在 macOS 14+ 默认节能策略下，把整个 Python 进程挂起到磁盘。进程未被 kill，只是被冻结，醒来后继续从挂起点跑。

**这不是 bug**，是 macOS 后台进程的运行环境问题。但影响是 W1 实际墙钟时间被拉长 3.5h，导致 W1 总耗时从 ~21.5h 变成 25h。

**修复方案**:
```bash
# 使用 caffeinate 阻止睡眠
nohup caffeinate -ism uv run python3 -m analysis_v2.cli factor factor-batch ... > log 2>&1 &

# 或者用 tmux/screen 替代 nohup，让进程依附于一个始终保持活跃的会话
tmux new -d -s factor 'uv run python3 -m analysis_v2.cli factor factor-batch ...'
```

## 修复方案

### Fix #1: 修 `_preload_index_daily` 的 ts_code 列名漂移

**位置**: `analysis_v2/data/session_cache.py:346-354` + 4 个 rename 后续点 (line 389, 429, 1230, 1424, 1595)

**改动** (示例):
```python
# 改前
df = self._engine.batch_load(
    table="daily/index_daily",
    columns=["ts_code", "date", "close"],
    symbol_col="ts_code",
)

# 改后 (优先用 symbol，schema 已经统一为 symbol；ts_code 兼容路径放在 fallback)
df = self._engine.batch_load(
    table="daily/index_daily",
    columns=["symbol", "date", "close"],
    symbol_col="symbol",
)
if df.empty or "symbol" not in df.columns:
    df = self._engine.batch_load(
        table="daily/index_daily",
        columns=["ts_code", "date", "close"],
        symbol_col="ts_code",
    )
    df = df.rename(columns={"ts_code": "symbol"})
```

并删除 `data_cache/market_data/daily/index_daily/data.parquet` 这个 stale flat 文件，避免 DuckDB union_by_name 时混入不同 schema 的文件。

**风险**: `index_daily` 表里如果所有数据都通过 `ts_code` 列写入（早期分区），改成 `symbol` 之后老分区读不出。需要先验证 stock_daily 已经全表迁移到 symbol 列；index_daily 是否同步迁移待确认。

### Fix #2: 确保 SessionDataSource 全进程单例

**位置**: `analysis_v2/factor_batch/_phase_compute.py:854-891` + `analysis_v2/data/abstract_data_source.py:2758-2790`

**改动思路**:
1. 在 `factor_batch` CLI 入口处一次性创建 SessionDataSource，设到 `DataSourceContext._global_default`，全进程共享
2. `_phase_compute._phase2_file_groups` 不再 try/finally restore，直接用 `DataSourceContext.get_data_source()` 拿全局单例
3. `_default_session_factory` 也改返回同一个全局实例，避免子线程自动创建新实例

或者更简单的方案:
- 在 `_phase_compute.py:854` 处加 `isinstance(current_ds, SessionDataSource)` 守护，已经创建过就跳过
- 在 `DataSourceContext.get_data_source()` 的 `_default_session_factory` 路径，把 `cls._global_default` 缓存住，不要每次 `get_data_source` 都重新调用工厂

**风险**: 全局单例意味着内存峰值更高（5.5GB _daily + 因子计算结果），需要权衡。但相比 8.7 小时的无效 I/O，内存换时间是值得的。

### Fix #3: 使用 caffeinate 阻止 macOS 睡眠

这是运维侧，不需改代码，只需修改重跑脚本：
```bash
nohup caffeinate -ism uv run python3 -m analysis_v2.cli factor factor-batch \
  --start 2026-01-05 --end 2026-06-30 \
  --categories technical momentum volatility volume candlestick raw \
  --chunk-days 5 --window-months 1 \
  > logs/factor_batch_rebuild_$(date +%Y%m%d_%H%M%S).log 2>&1 &
```

## 验证命令

```bash
# 1. 验证 BUG #1 修复
uv run python3 -c "
from analysis_v2.data.session_cache import SessionDataSource
ds = SessionDataSource()
ds._preload_index_daily('2018-01-01', '2026-07-28')
print(f'index_daily symbols: {len(ds._index_daily)}')
print(f'sample keys: {list(ds._index_daily.keys())[:5]}')
"

# 2. 验证 BUG #2 修复：lazy-load 次数应为 1
grep -c "lazy-load daily" logs/factor_batch_rebuild_*.log

# 3. 验证 H2 重算完成
ls -lh data_cache/factors_test_rebuild/2026/2026-06-2*/ | grep -E "factors_(technical|momentum|volatility|volume|candlestick)"

# 4. 验证 178 个低覆盖因子覆盖回正常
uv run python3 scripts/_full_eval_v5.py --start 2026-01-05 --end 2026-07-21 \
  --min-files 1 --workers 2 --min-dates 50 --min-coverage 0.3 --skip-trend
```

## 进展

| 时间 | 阶段 | 状态 |
|---|---|---|
| 2026-07-25 | 178 个低覆盖因子被 full-scan 发现 | 发现 |
| 2026-07-27 15:13 | W1 启动 `factor_factor-batch_20260727_151324_e18b1c` | 开始 |
| 2026-07-27 17:41 | 首次 lazy-load 触发，每 ~47s 一次重复 | 异常 |
| 2026-07-27 18:21 | macOS 睡眠冻结，3.5h 零日志 | 异常 |
| 2026-07-27 21:52 | 进程醒来继续跑 lazy-load | 恢复 |
| 2026-07-28 17:40 | W1 跑完 25h，仅 technical/raw 文件输出 | 部分成功 |
| 2026-07-29 | 诊断 3 个根因完成 | 诊断完成 |
| TBD | 修复 + H2 重跑 | 待执行 |

## 结论

1. **H2 重跑未完成**，W1 也只完成 1 个 file_group (technical)，W2-H2 (115 dates) 完全没跑
2. **3 个独立 bug 叠加**：
   - BUG #1 (`ts_code` 列名漂移) 导致 `_preload_index_daily` 静默失败 → 不致命但需修
   - BUG #2 (SessionDataSource 多实例) 导致 1309 次 lazy-load × 24s = **8.7h 纯 I/O 浪费** → 致命，是 H2 超时的主因
   - BUG #3 (macOS 睡眠冻结) 导致 3.5h 墙钟时间浪费 → 环境问题
3. **W1 输出文件不完整**：每个日期只能输出 1~4 个 file_group 文件，缺少 momentum/volatility/volume/candlestick 4 个 file_group
4. **未进入修复阶段**：本文件是诊断报告 + 修复方案，代码改动尚未实施
5. **下一步**：按 Fix #1/#2/#3 顺序修复 + 重跑 H2 + 验证 178 个低覆盖因子覆盖率回归正常
