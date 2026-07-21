# Parquet 读取路径收敛方案

> **状态**: 提案 | **类别**: 基础设施工整 | **更新**: 2026-07-20

> 关联：`factor-storage-layers.md`（因子写侧分层）、ADR-0005（执行核心合并）
> 本方案解决「一份数据多种读法」：同一批 Parquet 数据存在三套互不知情的读取体系。

## 1. 背景与现状核查

### 1.1 三套并存的读取体系（已逐文件验证）

| 体系 | 位置 | 引擎 | 现状 |
|---|---|---|---|
| A. 旧缓存层 | `core/cache/store.py:FactorStore` + `core/cache/manager.py:FactorCacheManager` | 自封装 DuckDB（每实例自管连接池/线程/内存） | `factor_batch/store.py:get_factor_store()` 仍在用，担纲因子写侧 |
| B. 新存储层 | `core/store/duckdb.py:DuckDBEngine` + `core/store/manager.py:StoreManager` | 线程局部连接 + 共享 ThreadPoolExecutor 超时控制 + quality gate + 读侧 schema 对齐 | `data/storage.py:StorageDataSource` 重度读侧使用（20+ 处 `.read()`），`data_download/` 写侧使用 |
| C. 因子门面 | `core/factor_cache.py:FactorCache` | **完全不用 DuckDB**，纯 `pd.read_parquet` 逐文件遍历 | AGENTS.md 主推的「统一读取入口」，**62 个文件** import |

三者互不调用：`FactorCache` 不委托 `DuckDBEngine`，`StoreManager` 不调 `FactorStore`，`FactorCacheManager` 不调 `StoreManager`。

### 1.2 直 `import duckdb` 散落（24 个文件，已核验）

```
cli_commands/theme.py              ×6（同文件 6 处局部 import，最高频）
cli_commands/{beta,etf,research}.py
cli_commands/market/{index_analysis,sentiment}.py
cli_commands/sentiment_debug/{s2_seal_quality,tushare}.py
attribution/{matrix,signal_ledger,judgment_log,backtest}.py
evaluation/statistics/{data_quality/scan,cap_stratification}.py
factor_batch/{data_normalize,duckdb_parquet}.py     ← duckdb_parquet 属白名单
data_download/compute_derived_columns.py
data/{panel_loader,etf_pool}.py
api/industry_signal.py
core/{symbols,utils}.py
core/{store/duckdb,cache/store}.py                   ← 封装层本身，属白名单
```

### 1.3 同文件混用（已核验）

| 文件 | 现象 |
|---|---|
| `data/panel_loader.py` | `:85` `pd.read_parquet` 逐文件循环；`:250` 裸 `duckdb.connect()` 自写 SQL |
| `core/cache/store.py` | 3 处 `pd.read_parquet` + 8 处 DuckDB SQL 混用 |
| `cli_commands/data.py` | `:1305/:1324/:1818` pd、`:1529` FactorCache、`:1851` StoreManager，三种写法同一文件 |
| `evaluation/reporting/market_assessment/factor_loader.py` | `:556/:829` 直 `pd.read_parquet`（带 allowlist 注释），`:1160/:1393/:1781` 走 FactorCache |

### 1.4 唯一正确性风险：`FactorCache.daily_returns`

`core/factor_cache.py:214-229`：

```python
for pdir in sorted(base.glob("date=*")):
    ...
    for fp in pdir.glob("*.parquet"):
        try:
            df = pd.read_parquet(fp, columns=["symbol", "change_pct"])
            ...
            records.append(df[["date", "symbol", "change_pct"]])
            break  # 每个分区一个 parquet   ← 硬假设
        except Exception:
            continue
```

- `break` 假设每分区单文件：**分区含多 parquet 时静默丢数据**
- 500+ 个 DataFrame 逐文件 `pd.read_parquet` → Python 层 `concat` + `pivot`，把本可由 DuckDB 下推的列投影/WHERE 拉到内存做
- `load_market_panel`（:379-454）同构问题
- 注：已核验有 `columns=` 列裁剪，非全列加载；风险集中在 `break` 与逐文件循环开销

### 1.5 已被团队部分意识到的缺口

多处 `# allowlisted:` 注释说明逃逸是**有意为之**的补丁：

- `factor_loader.py:556`：「FactorCache.get_many 不覆盖此容错合并逻辑，参见 handoff_20260702」
- `factor_loader.py:829`：「meta-analysis，FactorCache 不暴露此接口」
- `market_state.py:43/:122`、`data_audit.py:203`：单文件产物读取 / 修复路径，属正当用法

**结论**：问题不是没人知道该统一，而是统一入口（FactorCache）覆盖不全，逼出逃逸口。整改 = 修正确性风险 + 补 FactorCache 缺口 + 收敛裸 duckdb + 归档体系 A，四件事都要做。

## 2. 目标态

```
写侧  StoreManager（quality gate + schema + 锁 + upsert）      ← 已是现状，不动
读侧  FactorCache        —— 因子/行情面板（date × symbol）      ← 补缺口 + 委托 DuckDBEngine
      StorageDataSource  —— 表级读取（market_data 各表）        ← 已是现状，不动
底层  DuckDBEngine       —— 唯一 DuckDB 封装
        └ 新增公开 execute_sql(sql) 逃生口（复杂 SQL 的合法落点）
归档  core/cache/        —— factor_batch 迁出后删除
闸口  doctor             —— 拦截新增 `import duckdb` / 分区遍历反模式
```

**非目标**：不改写侧（StoreManager 已健康）、不动 StorageDataSource、不改 Parquet 磁盘布局。

## 3. 实施计划

总工作量约 **11 人日**，5 个 Phase，每 Phase 独立 commit、独立可回滚。全程在 `main` 上进行（AGENTS.md 第九条）。

```
Phase 0 (0.5d) ─┬─ Phase 1 (2d, 正确性) ── Phase 3 (2d) ─┐
                └─ Phase 2 (3d, 收敛)   ──────────────────┴─ Phase 4 (3d) ── Phase 5 (0.5d)
```

- Phase 1 与 Phase 2 无文件交集，可并行
- Phase 2 开头先加 `DuckDBEngine.execute_sql` 逃生口（后续批次依赖）
- Phase 4 必须等 2+3 完成，避免迁移期间新增绕行

---

### Phase 0 — 防扩散闸口（0.5 天）

先堵新增，再谈清理。

**改动**：

1. `cli_commands/doctor.py` 新增两条规则：
   - `R-duckdb`：`import duckdb` 出现在 `analysis_v2/` 且文件不在白名单 → **error**
     - 白名单：`core/store/duckdb.py`、`core/cache/store.py`（Phase 4 后移除）、`factor_batch/duckdb_parquet.py`
   - `R-readparquet-iter`：函数体内 `glob("*.parquet")` 循环中含 `pd.read_parquet` 且无 `# allowlisted:` 注释 → **warning**
   - 白名单复用现有 `# allowlisted:` 注释识别机制
2. 生成存量 baseline：`analysis-v2 doctor analysis_v2/ --json > /tmp/doctor_baseline.json`，CI 先只拦增量（新文件 / baseline 之外的新增命中）
3. `AGENTS.md`「统一数据入口」节追加：
   > 新增读取逻辑禁止 `pd.read_parquet` 遍历分区；FactorCache 不覆盖的场景先提需求进 FactorCache，不在调用方绕行（`# allowlisted:` 仅限单文件产物读取与修复路径）。

**验证**：
- `analysis-v2 doctor analysis_v2/cli_commands/theme.py` → 报 6 处 `R-duckdb`
- `analysis-v2 doctor analysis_v2/cli_commands/market_state.py` → 干净（allowlist 生效）
- `pytest tests/ -k doctor` 通过

---

### Phase 1 — 正确性修复：FactorCache 委托 DuckDBEngine（2 天，最高优先级）

#### 1.1 `daily_returns`（factor_cache.py:197-265）

```python
def daily_returns(self, start: str, end: str) -> pd.DataFrame:
    cache_key = f"returns|{start}|{end}"
    if cache_key in self._returns_cache:
        return self._returns_cache[cache_key]

    from analysis_v2.core.store.duckdb import DuckDBEngine

    engine = DuckDBEngine(self._cache_dir / "market_data" / "daily")
    df = engine.batch_load(
        "stock_daily",
        symbols=[],                 # 空 = 不过滤 symbol
        date_col="date",
        date_start=start,
        date_end=end,
        columns=["date", "symbol", "change_pct"],
        hive_partitioning=True,
    )
    if df.empty:
        return pd.DataFrame()
    df["symbol"] = df["symbol"].str.lower()
    df["date"] = pd.to_datetime(df["date"])
    # —— 以下 pivot / 低质量日期过滤 / ÷100.0 逻辑原样保留 ——
```

要点：
- `batch_load._discover_files` 按 hive 分区裁剪路径；`read_parquet(..., hive_partitioning=true)` 由 DuckDB 一次完成列投影 + 过滤，替代 500+ 次单文件读取
- **顺带修复** `break` 丢数据：DuckDB 收分区下全部 parquet
- 外层签名、返回格式、缓存行为不变 → 62 个调用方零改动

#### 1.2 `load_market_panel`（factor_cache.py:379-454）

同 1.1 模式：`columns=["date", "symbol"] + columns`，pivot / min_symbols 过滤逻辑保留。

#### 1.3 `_load_panels` / `_load_date_parquet`（factor_cache.py:554-695）

因子目录是 `factors/YYYY/YYYY-MM-DD/factors_*.parquet`，**非 hive 分区**，`batch_load` 不适用。

- 给 `DuckDBEngine` 加公开方法：
  ```python
  def query_paths(
      self, paths: list[Path], columns: list[str] | None = None,
      where: dict | None = None,
  ) -> pd.DataFrame:
      """公开版 query_by_paths：路径收集由调用方控制，查询/超时/重试由引擎负责。"""
      return self.query_by_paths(paths, where=where, columns=columns)
  ```
- 路径收集（`_scan_date_dirs` + `factors_*.parquet` glob + 按因子列过滤文件）保留在 FactorCache，查询改为**单日单条 SQL**：
  - 各源文件列冲突（现 Python `drop(overlap)`）改在 SQL 层：每文件只 SELECT 自己的列，`FULL OUTER JOIN USING (date, symbol)`
- **降级预案**：若 join 语义对拍不过（与现 `merge(how="outer") + drop(overlap)` 有差异），只把 `_load_date_parquet` 的逐文件 `pd.read_parquet` 换成 `query_paths` 单查询，保留 Python 合并——仍消除 schema 探测往返，语义零风险

#### 1.4 对拍测试（必须）

新增 `tests/core/test_factor_cache_parity.py`：

- 旧实现复制为测试 fixture（`_daily_returns_legacy` 等，**不进主代码**）
- 三个区间 × 三个方法（daily_returns / load_market_panel / get_many）：
  - 正常周（5 个交易日）
  - 跨月区间（覆盖分区目录切换）
  - 含低质量日期区间（触发 500-symbol / MIN_UNIQUE 过滤）
  - 同日多源文件（factors_financial + sentiment 并存，覆盖 1.3 的 join 语义）
- 断言：`pd.testing.assert_frame_equal(new, old, check_dtype=False)`
- 性能基准：`daily_returns("2025-01-01","2026-07-01")` 目标 ≥3× 提速，记录到 commit message

**Phase 1 完成标准**：
- `grep -n "pd.read_parquet" analysis_v2/core/factor_cache.py` 仅剩 `load_meta_panel`（Phase 3 处理）
- `pytest tests/core/test_factor_cache_parity.py -v` 全绿
- `ruff check analysis_v2/core/factor_cache.py` 通过

---

### Phase 2 — 收敛直 `import duckdb`（3 天）

**前置动作**（本 Phase 第一件事）：`DuckDBEngine` 加逃生口

```python
def execute_sql(self, sql: str, timeout: int = 300) -> pd.DataFrame:
    """复杂 SQL（join/窗口/聚合）的合法落点。复用超时/重试/连接管理。"""
    return self._execute_with_retry(sql, max_retries=1, timeout=timeout)
```

没有逃生口，复杂 SQL 场景无落点，团队会继续裸连——这是收敛的前提。

| 批次 | 文件 | 改法 | 预估 |
|---|---|---|---|
| 2a | `cli_commands/theme.py`（6 处） | 模块级 `_engine = DuckDBEngine(THEME_CACHE_DIR)`；6 处 `read_parquet(glob)` 改为收集路径后 `query_by_paths`；同文件 6 个局部 import 删除 | 1d |
| 2b | `attribution/{matrix,signal_ledger,judgment_log,backtest}.py` | 新增 `attribution/_store.py`：持一个 `DuckDBEngine`，封装 4 个 ledger 的查询；4 个文件改为调它 | 0.5d |
| 2c | `cli_commands/{beta,etf,research,market/index_analysis,market/sentiment,sentiment_debug/*}.py` | 简单查询 → `DuckDBEngine.query_by_paths`；含 join/窗口的计算型 SQL → `execute_sql` | 1d |
| 2d | `core/symbols.py:12`、`core/utils.py:615` | 查 market_data 表 → 改 `StorageDataSource`；查独立产物 → `execute_sql` | 0.25d |
| 2e | `evaluation/statistics/{data_quality/scan,cap_stratification}.py`、`api/industry_signal.py`、`data/etf_pool.py`、`factor_batch/data_normalize.py:345`、`data_download/compute_derived_columns.py` | 同 2c | 0.75d |

**验证**（每批次）：
- 对应 CLI 命令冒烟：`analysis-v2 theme ...`、`analysis-v2 beta ...` 等
- `pytest` 相关目录通过
- Phase 2 结束：`grep -rc "import duckdb" analysis_v2/ | grep -v ":0"` 仅剩 3 个白名单文件

---

### Phase 3 — 补 FactorCache 缺口，消除 allowlist 逃逸（2 天）

#### 3.1 容错多源合并（堵 factor_loader.py:556）

```python
# FactorCache 新增
def get_many_tolerant(
    self, names: list[str], start: str, end: str,
) -> dict[str, pd.DataFrame]:
    """跨源 schema 不一致时跳过坏文件、列级补齐。

    用于 factors_financial/sentiment/volume/technical 各源 schema 漂移场景。
    与 market_assessment/factor_loader.py 现有容错行为对拍一致后，
    factor_loader 改调本方法并删除 allowlist。
    """
```

#### 3.2 meta-scan 接口（堵 factor_loader.py:829）

```python
# FactorCache 新增（诊断专用）
def scan_source_parquets(
    self, start: str, end: str, sources: list[str],
) -> Iterator[tuple[str, Path, pd.DataFrame]]:
    """按源文件扫描原始 parquet（扁平日检测等 meta-analysis 专用）。

    返回 (date_str, file_path, df)，不做面板化、不做质量过滤。
    """
```

改完把 factor_loader.py 两处 allowlist 替换为新 API，**删除 allowlist 注释**。

#### 3.3 `load_meta_panel`（factor_cache.py:458-550）

委托 `DuckDBEngine.query_by_paths`，消除最后一批 `pd.read_parquet`。

**验证**：
- `analysis-v2 assess-run`（4d/8d/15d 各一次）与 baseline 输出 diff 为空
- `pytest tests/evaluation/` 通过

---

### Phase 4 — factor_batch 从体系 A 迁到 B，归档 `core/cache/`（3 天）

风险最大，放最后。

1. `factor_batch/store.py` 改为薄适配器：
   ```python
   class _FactorStoreAdapter:
       """FactorStore 兼容壳，内部委托 StoreManager。

       put_temp/merge 的子进程临时文件合并语义在本类内保留
       （StoreManager 无直接对应），仅读写引擎切换到 StoreManager。
       """
   ```
   - 方法签名对齐 `FactorStore.put/merge/write_temp/read`
   - `FACTOR_BASE_SCHEMA` 注册进 table_registry
2. 迁移 `core/cache/` 的存量消费方：
   - `evaluation/statistics/factor_comparison/full_compare.py:16`
   - `evaluation/statistics/audit/audit.py:10`
   - `evaluation/statistics/factor_quality/basic.py:58`
   - `evaluation/statistics/ic/ic_stability.py:340`
   - `cli_commands/_shared.py:146/:158/:187`
3. `core/cache/` 加模块级 `DeprecationWarning`；观察一个发版周期无引用后删除目录，doctor 白名单同步移除
4. **迁移对拍**：
   - `analysis-v2 factor factor-batch --categories valuation --start 2026-06-01 --end 2026-06-30`
   - 迁移前后产物 parquet：schema 对比（`pq.read_schema` 逐列类型）+ 行数对拍 + 抽样 1000 行值对拍

**回滚预案**：适配器层保留 `USE_LEGACY_FACTOR_STORE=1` 环境变量开关，一键退回体系 A；开关在确认稳定后删除。

---

### Phase 5 — 收尾治理（0.5 天）

1. `AGENTS.md`「统一数据入口」节重写为最终态：
   > - 写侧：`StoreManager`
   > - 读侧：`FactorCache`（因子/行情面板）、`StorageDataSource`（表级）
   > - 复杂 SQL：`DuckDBEngine.execute_sql`（唯一逃生口）
   > - 禁止：`import duckdb`（doctor 拦截）、`pd.read_parquet` 遍历分区
2. 删除 `FactorCacheManager` 相关文档描述
3. 新增 `docs/adr/0010-parquet-read-consolidation.md`：记录三体系收敛决策、逃生口边界、白名单机制
4. doctor 白名单收紧为仅 `core/store/duckdb.py`；CI 从「拦增量」升级为「全量拦截」
5. `AGENTS.md` 变更历史按既有格式追加一条

## 4. 风险登记

| # | 风险 | 缓解 |
|---|---|---|
| R1 | 1.3 的 SQL join 与 Python merge 语义不一致（同日多源列冲突） | 对拍测试覆盖；不过则走降级预案（仅换引擎不换合并逻辑） |
| R2 | DuckDB `hive_partitioning=true` 对非标准分区目录的行为差异 | 1.1/1.2 只用于 `market_data/daily/stock_daily`（标准 `date=` 分区）；因子目录走 `query_paths`（显式路径，不依赖 hive 探测） |
| R3 | Phase 4 迁移期间 factor_batch 产物 schema 漂移 | parquet 字节级 schema 对拍 + `USE_LEGACY_FACTOR_STORE` 回滚开关 |
| R4 | 62 个 FactorCache 调用方存在未测路径 | Phase 1 只改内部实现不改签名；`pytest tests/ -m "not slow"` 全量 + `assess-run` 冒烟 |
| R5 | doctor 拦增量期间新增绕行 | Phase 0 当天先上闸；PR review 检查清单加一条「是否新增 allowlist 注释」 |

## 5. 附录 A — 核验方法存档

本方案 §1 全部结论的核验命令（可复跑）：

```bash
# 三套体系互不调用
grep -n "duckdb\|DuckDBEngine\|StoreManager" analysis_v2/core/factor_cache.py   # 0 命中
grep -rn "from analysis_v2.core.store" analysis_v2/ | grep -v "core/store/"     # 使用方清单
grep -rln "from analysis_v2.core import FactorCache" analysis_v2/ | wc -l       # 62

# 直 duckdb 清单
grep -rc "import duckdb" analysis_v2/ | grep -v ":0" | sort -t: -k2 -rn         # 24 文件

# 混用证据
grep -n "read_parquet" analysis_v2/data/panel_loader.py                         # :85 pd / :250 duckdb
grep -c "pd.read_parquet" analysis_v2/core/cache/store.py                       # 3

# FactorCacheManager.get() deprecated
sed -n '70,74p' analysis_v2/core/cache/manager.py
```

## 6. 附录 B — 每 Phase 的 DoD（Definition of Done）

| Phase | DoD |
|---|---|
| 0 | doctor 新规则生效；baseline 落盘；AGENTS.md 追加段落 |
| 1 | parity 测试全绿；factor_cache.py 无 `pd.read_parquet`（meta 除外）；性能 ≥3× |
| 2 | 直 `import duckdb` 仅剩 3 白名单文件；相关 CLI 冒烟通过 |
| 3 | factor_loader.py 两处 allowlist 删除；assess-run 输出 diff 为空 |
| 4 | factor_batch 产物对拍通过；core/cache/ 标 deprecated；回滚开关就位 |
| 5 | ADR 落盘；AGENTS.md 更新；doctor 全量拦截；变更历史追加 |
