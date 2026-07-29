# 多数据源治理 — BUG vs 功能增强分类

> 范围：新增因子引入新数据源写回主表导致的互相影响（schema 漂移、列覆盖、分区写踩、类型冲突、网络限流、重复拉取）。
> 触发：用户反馈"新增因子一直往代码库中加数据源，导致互相影响"。
> 关联：`docs/bug_summary_20260728.md`（BUG-29/30）、`docs/known_issues.md`（Bug 23/26 + BUG-31~38）、`docs/data_source_bug_fix_20260725.md`。

---

## 状态标记说明

| 标记 | 含义 |
|---|---|
| **✅ 已修复** | 代码已修复，测试通过 |
| **🔥 仍存在** | 代码中仍有此问题，尚未修复 |
| **📋 待执行** | 不是代码 bug，是治理规则/流程需要落地 |

---

## 一、BUG（代码中实际存在的问题）

### BUG-29: 读侧 `compat_after_read` 全部不传 `schema` — 读路径 schema 防御完全休眠

**状态**：✅ 已修复（2026-07-28，commit `f1bb98fd`）

**文件**（共 8 处 call site）：
- `analysis_v2/core/cache/store.py:394, 655, 699, 725, 820`
- `analysis_v2/core/store/duckdb.py:187, 231, 629`

**现象**：

`compat_after_read(df, schema=None)` 的签名支持 `schema=` 参数，但全部 8 个 call site 都不传，导致：
1. 缺失列不会自动补 NaN
2. DuckDB 返回的 int 列因 NaN 被静默升为 float64，不会被还原
3. 列顺序不会按 schema 重排

**触发条件**（23 张 schema-drift 表）：

`analyst_report`（259/960 分区缺 `pub_date`）→ 跨分区 `pd.concat` 抛 `KeyError`；`financial_balance`/`income`/`cashflow`；`limit_up_pool`（旧分区多 6 列 → 列错位）；`commodity_futures_daily` 等。

**根因**：

`compat_after_read` 在 `bebc2ed1`（2026-07-15）完成"读侧兼容"封装，但调用方照搬旧签名不传 `schema`。写路径（`normalize_for_storage`）早已接好 schema，读路径全部遗漏。

**修复**：

8 个 call site 全部补 `schema=` 参数。`FactorStore` 传 `FACTOR_BASE_SCHEMA = {symbol, date}`；`DuckDBEngine` 新增 `_resolve_table_schema` / `_infer_table_name_from_path` 两个 helper 从 `TABLES` 注册表中查 schema。

---

### BUG-30: `_order_columns` 在 `schema is not None` 时丢弃全部非 schema 列

**状态**：✅ 已修复（2026-07-28，与 BUG-29 同次提交）

**文件**：
- `analysis_v2/core/store/normalize.py:862`

**现象**：

修 BUG-29 时测试出现反直觉结果：`FactorStore.read` 返回的 DataFrame 缺 `factor_a` 列。

定位到根因：
```python
# 修改前
def _order_columns(df, schema, pk_cols):
    if schema is not None:
        schema_cols = list(schema.keys())
        present = [c for c in schema_cols if c in df.columns]
        return df[present]  # ← 只保留 schema 列，其余全部丢弃
```

但与 `data_quality_remediation_plan.md`§2.4 第 4 步设计意图相反（"保留，不做删除"——兼容适配器升级期字段共存）。

**根因**：

`_align_to_schema`（写路径）有 `preserve_extra` 旋钮，默认 False。但 `_order_columns`（读路径）**没有这个旋钮**，永远丢弃。两者组合使得读路径对动态扩张列（如 FactorStore 的因子列）默认行为就违反 plan。

**修复**：

新增 `preserve_extra=True` 参数，schema 列在前、extras 按字母序追加在末尾；显式传 `preserve_extra=False` 仍可丢弃（旧行为不退化）。默认 True 对齐 plan 意图。

---

### Bug 23: `dv_ratio` / `dv_ttm` 缺失

**状态**：✅ 已修复（2026-07-24，`scripts/data/backfill_dv_from_daily_basic.py`）

**文件**：`data_cache/market_data/daily/stock_valuation/`（3289 个 partition）

**现象**：

`stock_valuation` 表 3289 个 partition 中，早期 `tushare_backfill` 写入失败（部分 partition 仅 1 行占位），`dv_ratio` 非空 cell 仅 867K（占比 12.5% NaN）。

**根因**：

早期 backfill 写入时部分 partition 写入失败，仅留占位行（1 行）；且 `daily_basic` 表很多 partition 的 `date` 字段全 None（写入 bug），导致 merge 时一侧全 NaN → 行爆炸。

**修复**：

新脚本 `backfill_dv_from_daily_basic.py`：并行 IO（8 workers）+ outer merge（union 行，不只是 fillna）+ 以 dv_ratio/dv_ttm 填充，其他字段保留 NaN 留给后续 `data sync bulk` 重拉。

| 指标 | before | after |
|---|---|---|
| stock_valuation 总行数 | 991K | 9.5M (+860%) |
| dv_ratio 非空 cells | 867K | 8.59M (+890%) |
| dv_ratio NaN 比例 | 12.5% | 9.8% |

**已知遗留**：新增的 8.5M 行仅有 dv_ratio/dv_ttm/symbol/date 四列非空，pe/pb/market_cap 等仍 NaN → 留给 `data sync daily` / `data sync bulk --re-download` 重拉补全。

---

### Bug 26: ML v3 `rolling_ic_series` 路径问题

**状态**：✅ 已修复（代码层面不再写遗留路径）

**文件**：`analysis_v2/ml/platform/components/backtest/rolling_backtest.py`

**现象**：

`data_cache/temp/ml/v3/rolling_backtest/rolling_ic_series.csv` 是无日期后缀的遗留路径；实际输出文件带日期（如 `rolling_ic_series_20260703.csv`）。

**修复**：

`RollingBacktestComponent` 把 `ic_series` 作为 ctx panel 存档，不再写 `rolling_ic_series.csv`。读取时优先按日期匹配，找不到再 fallback 到无后缀版本。

---

### BUG-31: `get_stock_daily_sina` / `get_stock_daily_tx` 列表参数传参与字符串类型冲突

**状态**：🔥 仍存在

**文件**：`analysis_v2/data/akshare_adapter.py`（第 5905、6037 行）

**现象**：

```
[ERROR] get_stock_daily_sina (falling back to tx)
  for ['000001.SZ', '000002.SZ', ...] failed:
  'list' object has no attribute 'startswith'
```

当 `symbol` 传入列表时代码递归调用「单 symbol 逻辑」，但在 `code = symbol.split(".", maxsplit=1)[0]` 调用 `.split()` 时 `symbol` 仍然是列表。

**根因**：

递归逻辑与单条逻辑混在同一个函数体，递归分支有 `isinstance(symbol, list)` 检测，但递归调用使用**同函数名**而非分发到不同实现——递归完成后返回 result dict，但 caller 的 trace 中仍然就地执行单 symbol 逻辑 `.split()`。

**影响**：批处理模式下批量获取 3000+ 股票行情数据时约 30% 的 symbol 列表因 `.split()` 失败而全部回退到 tx/sina fallback → 空 DataFrame → 数据缺失。

**修复建议**：拆分 batch/single 逻辑为两个独立函数，或加 `if isinstance(symbol, list): return result; code = symbol.split(...)`。

---

### BUG-32: efinance 库 API 结构性变更

**状态**：🔥 仍存在

**文件**：`analysis_v2/data/efinance_adapter.py`（第 80 行）

**现象**：

```
[ERROR] get_stock_daily for 000001.SZ:
  module 'efinance' has no attribute 'stock'
```

代码调用 `self._efinance.stock.get_quote_history(ak_symbol, ...)`，但 efinance 库升级后 `.stock` 子模块已不存在/重命名。

**影响**：efinance 数据源对股票日线获取完全失效。2026-07-28 单次 `data sync daily` 即出现 142 次。

**修复建议**：查阅 efinance 新版 API 文档，替换为新路径。

---

### BUG-33: gs_* 因子系列 `compute_batch` 传递 `_ctx` 但底层 indicator 无此形参

**状态**：🔥 仍存在

**文件**：`analysis_v2/indicators/gs_quant.py`（无 `_ctx` 形参） / `analysis_v2/factors/gs_quant_factors.py`（传递 `_ctx`）

**现象**：

```
[ERROR] factor 'gs_calmar_ratio' FAILED:
  gs_calmar_ratio() got an unexpected keyword argument '_ctx'
```

**受影响因子**（19 个）：`gs_calmar_ratio`、`gs_sharpe_ratio`、`gs_sortino_ratio`、`gs_var_historical`、`gs_cagr`、`gs_max_drawdown`、`gs_omega_ratio`、`gs_downside_deviation`、`gs_es_historical`、`gs_volatility`、`gs_drawdown_duration`、`gs_drawdown_series`、`gs_average_recovery_time`、`gs_average_drawdown`、`gs_skewness`、`gs_kurtosis`、`gs_autocorrelation`、`gs_excess_kurtosis`、`gs_partial_autocorrelation`

**根因**：`gs_quant_factors.py` 中 `compute_batch` 方法签名包含 `_ctx: object | None = None` 并传递 `ctx.close`、`ctx.gl` 等到底层函数，但 `gs_quant.py` 的 indicator 函数只接收 `pd.Series` / `window` 等传统参数，不接受 `_ctx`。`FactorBase.compute_batch` 通过 `**kwargs` 传入 `_ctx` 落到 indicator 函数处报错。

**影响**：所有 gs_* 风险因子在批处理模式下完全无法计算。单独的 `compute`（逐 symbol）调用不受影响。

**修复建议**：`gs_quant.py` indicator 函数加 `_ctx=None` 形参，或移除 `_ctx` 透传链路。

---

### BUG-34: qlib 版本兼容性 — `qlib.init()` / `auto_init()` 不可用

**状态**：🔥 仍存在

**文件**：`analysis_v2/indicators/qlib.py`（第 191-195 行）

**现象**：

```
AttributeError: module 'qlib' has no attribute 'init'
```

代码做了 `getattr(qlib, "init", None) or getattr(qlib, "auto_init", None)` 双版本兼容，但当前安装的 pyqlib 版本两者均不存在。

**影响**：qlib 因子完全不可用。

**修复建议**：确认当前 pyqlib 版本是否支持 `qlib.init`，不支持则加版本判断 + 安装指引。

---

### BUG-35: EastMoney 熔断器阈值过低、恢复时间过长

**状态**：🔥 仍存在

**文件**：`analysis_v2/data/eastmoney_adapter.py`（circuit breaker 逻辑，第 334、422 行）

**现象**：

```
[ERROR] circuit breaker OPEN for 300s after 5 consecutive failures
```

熔断器在仅 5 次连续失败后开启，且保持 300 秒不可用。在网络波动或上游限流场景下极易触发。

**影响**：东财熔断后大量请求回退到 tushare/efinance/sina → 后者也容易因并发压力失败 → 级联故障。

**修复建议**：阈值 5→20，超时 300s→60s。

---

### BUG-36: 废弃 pandas `fillna(method=...)` 用法

**状态**：🔥 仍存在

**文件**：`analysis_v2/factors/cb_factors.py`（第 94、96 行）

**现象**：

```
FutureWarning: Series.fillna with 'method' is deprecated
  and will raise in a future version.
  Use obj.ffill() or obj.bfill() instead.
```

**影响**：pandas 3.0 发布后这类调用会直接 raise TypeError。

**修复建议**：替换为 `ffill()`/`bfill()`。

---

### Bug 37: Duplicate `(date, symbol)` 行在上游产生

**状态**：🔥 仍存在

**文件**：`analysis_v2/evaluation/statistics/composite/builder.py`

**现象**：

```
[WARNING] Dropping 111119 duplicate (date, symbol) rows
```

单次统计就产生 111,119 条重复 `(date, symbol)` 行，由下游 `drop_duplicates()` 兜底清理。

**影响**：数据质量隐患。虽不直接导致计算错误，但 111K 重复行说明上游存储或合并逻辑存在问题。

**修复建议**：调查上游 `date×symbol` 重复产生原因。

---

### Bug 38: factor_batch 高比例 all-NaN 因子列

**状态**：🔥 仍存在

**文件**：`analysis_v2/factor_batch/pipeline.py`

**现象**：

```
[WARNING] 360 all-NaN columns detected across dates
[WARNING] 140 all-NaN columns remain after compute
  ['BBIC', 'DEGM', 'DEGM_8y', 'EBIT', 'EBITDA', ...]
```

多次运行中 140~277 个因子列 computed 后仍全 NaN。

**影响**：因子面板中大量列无数据价值，白白消耗计算资源。

**可能根因**：数据源缺失、因子公式依赖的输入列不存在、或 compute 函数内部吞错异常返回 NaN。

**修复建议**：逐因子排查 NaN 根因，或在 pipeline 中加 NaN 比例告警阈值。

---

### [隐含 BUG] 多数据源写回同一主表导致 schema 漂移

**状态**：🔥 是上述 BUG-29/30 的底层根因

**现象**：

新增 adapter 往 `stock_daily` / `stock_valuation` 等表写入时：
- 同表不同 adapter 产出的列名不一致（如 Tushare 返回 `ts_code` vs AKShare 返回 `code`）
- 三复权行（adjust=none/hfq/qfq）写入同一分区 → `load_market_panel` 读到不同版本的价格（价格 ×1e4 尖刺）
- 多个进程同时写同一分区 → 落盘撕裂 / 丢列

**根因**：

N 个 adapter 各自独立写入同一张表的同一分区，没有统一的 merge/coalesce 治理：
1. Tushare adapter 写 `(symbol, date, adjust=none)` 一行
2. AKShare adapter 写 `(symbol, date, adjust=hfq)` 一行 → 同一 symbol+date PK 冲突
3. 加上 `DataNormalizer.normalize` 如果绕过了，列名映射也各异 → 跨分区合并后列数不一致

**现状子问题**：
- **三复权行**（stock_daily）：写入侧现状是每股 3 行（none/hfq/qfq），`pivot_table(aggfunc="first")` 靠行序碰运气 → 07-08/07-15 两天为 ~920 只股票选到 hfq（价格 ×1e4）→ close 面板 1000x 尖刺 → mean |ret| 6.4~8.8%
- **列覆盖冲突**：`fund_portfolio` adapter 的列名 (`mkv`/`amount`/`stk_mkv_ratio`) 未映射到 schema 标准名 (`market_value`/`shares`/`weight`) → 写入后表评分 65 WARN（PR #20 Fix 4 已修）
- **分区写踩**：`AtomicWriter` 用 pid+uuid tmp 文件名（commit `21b5f3c9`）缓解并发写踩，但 `_cleanup_stale_files` 仍未实现

---

## 二、功能增强（不是 bug，是需要添加的能力/规则）

### 📋 E1: 新 adapter 强制走 DataNormalizer（流程治理）

**现状**：项目已有 `DataNormalizer.normalize()` + `FIELD_ALIASES` 唯一映射表 + `CHINESE_TO_ENGLISH` 列名映射，但**没有强制机制**阻止 adapter 裸写。`doctor` 命令可以检测但只是建议，不是阻断。

**增强目标**：

新增 adapter 接入时，写入路径必须经过 `normalizer.normalize(table_name, df)`：
- 列名自动对齐 schema（中文→英文、adapter 别名→标准名）
- 类型自动对齐 schema
- `_source` 字段自动填充
- 多余列 warn 但保留（`preserve_extra=True`）

**落地方式**：
1. `doctor` 命令升级：裸写 parquet / 跳过 Normalizer 从 medium → high severity
2. `StoreManager.upsert_write` 增加 optional check：检测传入 DataFrame 是否经过 Normalizer 处理（通过 `_source` 标记或 metadata flag）
3. 新增 adapter 模板强制包含 `DataNormalizer` 调用

---

### 📋 E2: 新字段不直接塞进已有 schema——必须建新表（架构治理）

**现状**：`stock_daily` schema 锁了 15 列。如果新增"融资余额"字段， temptation 是直接往 `stock_daily` schema 字典加列。这样所有旧下游因子立刻受影响。

**增强目标**：

新字段 = 新表。`stock_daily` 永远不变：
- 融资余额 → `stock_margin`（schema: `symbol, date, margin_balance, ...`）
- 大宗交易明细 → `stock_block_trade`
- 龙虎榜 → `dragon_tiger`

因子计算时通过 `FactorCache` 加载两张表再 join：

```python
ohlcv = cache.load_market_panel(start, end)  # stock_daily
margin = cache.get("stock_margin", start, end)  # 新表
# join on symbol/date 在因子层做，不侵入 stock_daily
```

**落地方式**：
1. `docs/plans/data_source_bug_fix_20260725.md` 方案 2-C 的"新字段 = 新表"规则写入架构决策记录（ADR）
2. `doctor` 检测：修改已有 schema 注册表 → 报错
3. 新 adapter 清单中标注"归属表名"，归属表不存在的告警引导建新表

---

### 📋 E3: 多因子同源数据只拉一次——fetch_event / event_live（性能/限流）

**现状**：多个因子可能依赖同一份原始数据（如龙虎榜、大宗交易）。如果每个因子各自拉一次：
- API 重复调用 → 限流/超时
- 数据不一致（同一日多次拉取可能拿到不同版本）

**已有设施**：`fetch_event()` / `EventLive` 已实现，但**没有在因子计算层自动复用**。

**增强目标**：

同一份原始数据在同一个 process 内只拉一次：
- `fetch_event("dragon_tiger", date)` 第一调用 → 拉 API + 写缓存（默认 `write_cache=False`，内存返回）
- 同一 process 内第二次调用同一参数 → 返回缓存（无需再拉 API）
- 跨 process → 加 `write_cache=True` 落 parquet，后续读文件

**落地方式**：
1. `EventLive` 内部加进程内缓存（`lru_cache` / dict keyed by `(table, date, symbol, ...)`）
2. 因子层调用 event 数据时统一走 `fetch_event` 而非各自 adapter

---

### 📋 E4: `_source` 字段结构化（数据血缘）

**现状**：`_source` 字段是模糊字符串（如 `"tushare_backfill"`、`"akshare"`），无法精确区分：
- 同一 adapter 多次拉取的数据源版本（tushare pro API vs tushare backfill API）
- 同一张表不同 adapter 的贡献比例
- 数据的新鲜度（今天拉 vs 3 个月前拉）

**增强目标**：

`_source` 改为结构化字段：
```python
{
    "adapter": "tushare",        # 数据源名称
    "api": "daily",              # 具体 API 路径
    "version": "v1",             # adapter 版本
    "fetched_at": "2026-07-28",  # 拉取时间
}
```

或简化为枚举值：`"tushare.daily"`, `"akshare.margin"`, `"efinance.daily"`。

**落地方式**：
1. `_source` 从 `string` 改为 `string`（保持兼容，但值改为结构化字符串）
2. `DataNormalizer.normalize` 自动填充 `_source`
3. `QualityGate` 新增血缘校验：无 `_source` 或 `_source` 不合法 → WARN

---

### 📋 E5: 多源 merge 逻辑集中化（data_writer.py）

**现状**：同一张表需要多源合并时（如 `stock_daily` 同时有 Tushare + AKShare），各 adapter 各自写同一分区，没有显式 merge logic。`upsert_write` 的 `column_coalesce` 是通用 merge，但不是"按来源优先级保留特定 adapter 数据"的策略。

**增强目标**：

对于需要多源的行（如 Tushare 缺某 symbol，AKShare 有），在 `data_writer.py` 里做显式 merge：
- Tushare 有 data 的行 → Tushare 优先
- Tushare 无 data 的行 → AKShare 补充
- 同一行两源都有 → `column_coalesce` 按字段优先级（如 Tushare 的 close 优先于 AKShare 的 close）

**落地方式**：

在 `DataFetcher._fetch_and_store` 中，同一批次多源合并时统一走 `write_aligned`（已有 `data_writer.py:44`），而非各自独立调用 `upsert_write`。

---

### 📋 E6: CI audit gate（质量门禁）

**现状**：pre-commit 中无 `data quality scan` / schema drift 检查。每次 PR 合入时不知道是否引入了新 schema 漂移或新 bug。

**增强目标**：

PR 合入前自动跑 data quality scan：
- schema drift 检测（新增表/列是否已注册）
- quality gate 回归
- `doctor` 检查无 high severity 反模式

**落地方式**：

在 `.github/workflows/ci.yml` 或 pre-commit 配置中加 `analysis-v2 doctor` + `data quality scan` 步骤。

---

### 📋 E7: 表级版本化（schema 演进过渡）

**现状**：schema 一旦注册就不能改列集。如果需要 schema 演进（如 stock_daily 从 15 列到 20 列），所有下游必须同时升级——不现实。

**增强目标**：

对需要 schema 演进的表，用分区命名区分版本：
```
data_cache/market_data/daily/stock_daily_v1/date=.../
data_cache/market_data/daily/stock_daily_v2/date=.../
```

- 旧下游继续读 `v1`（列集不变）
- 新下游读 `v2`（列集已演进）
- 过渡期结束后废弃 v1

**落地方式**：

`CacheTable` 注册时加 `version` 参数，`StoreManager.read` 自动路由到对应版本。

---

## 三、修复优先级矩阵

| ID | 分类 | 名称 | 状态 | 修复复杂度 | 建议动作 |
|---|---|---|---|---|---|
| BUG-29 | BUG | compat_after_read 不传 schema | ✅ 已修复 | — | 保持回归测试 |
| BUG-30 | BUG | _order_columns 丢弃 extras | ✅ 已修复 | — | 保持回归测试 |
| Bug 23 | BUG | dv_ratio/dv_ttm 缺失 | ✅ 已修复 | — | 保持 backfill 脚本 |
| Bug 26 | BUG | rolling_ic_series 路径 | ✅ 已修复 | — | 无 |
| **BUG-31** | **BUG** | **sina/tx list→string 冲突** | 🔥 仍存在 | **低** | 拆分 batch/single 逻辑 |
| **BUG-33** | **BUG** | **gs_* _ctx 形参不匹配** | 🔥 仍存在 | **低** | indicator 加 `_ctx=None` |
| **BUG-32** | **BUG** | **efinance API 变更** | 🔥 仍存在 | **中** | 查新版 API + 替换 |
| **BUG-34** | **BUG** | **qlib init 不可用** | 🔥 仍存在 | **低** | 版本判断 + 安装指引 |
| **BUG-35** | **BUG** | **EastMoney 熔断器阈值** | 🔥 仍存在 | **低** | 5→20, 300s→60s |
| **BUG-36** | BUG | pandas fillna(method) 废弃 | 🔥 仍存在 | 低 | ffill/bfill |
| Bug 37 | BUG | duplicate(date, symbol) 行 | 🔥 仍存在 | 中 | 调查上游原因 |
| Bug 38 | BUG | factor_batch all-NaN 列 | 🔥 仍存在 | 中 | 逐因子排查 + NaN 阈值 |
| **[隐含]** | **BUG** | **多数据源写回主表互相影响** | 🔥 仍存在 | **高** | E1+E2+E5 落地后根治 |
| **📋 E1** | **功能增强** | **Normalizer 强制走写入** | 📋 待执行 | 低 | doctor severity 升级 + 阻断 |
| **📋 E2** | **功能增强** | **新字段只建新表** | 📋 待执行 | 中 | ADR + doctor 检测 |
| **📋 E3** | **功能增强** | **同源数据只拉一次** | 📋 待执行 | 低 | EventLive 加进程内缓存 |
| **📋 E4** | **功能增强** | **_source 结构化/枚举** | 📋 待执行 | 低 | 枚举值 + QualityGate 校验 |
| **📋 E5** | **功能增强** | **多源 merge 集中化** | 📋 待执行 | 中 | write_aligned 统一 merge |
| **📋 E6** | **功能增强** | **CI audit gate** | 📋 待执行 | 低 | CI + pre-commit |
| **📋 E7** | **功能增强** | **表级版本化** | 📋 待执行 | 高 | CacheTable version 参数 |

---

## 四、关键结论

1. **已有的 7 道防线**已经覆盖了大半问题（schema 注册、Normalizer、column_coalesce、FileLock、QualityGate、compat_after_read、preserve_extra）
2. **BUG-29/30 已修复**（2026-07-28），但**三复权行 / 列覆盖 / 分区写踩**等隐含问题仍是多数据源写回主表的根因
3. **最紧迫的 3 个 BUG**：BUG-31（sina/tx list 冲突）、BUG-33（gs_* _ctx）、BUG-32（efinance API）——都是低复杂度 P0
4. **根治互相影响的核心**：E1（Normalizer 强制）+ E2（新字段新表）+ E5（merge 集中化）三件套
5. **6 个功能增强**都是过程治理 / DX 增强，不是代码 bug，但缺少它们会导致新因子持续往代码库加数据源时互相影响
