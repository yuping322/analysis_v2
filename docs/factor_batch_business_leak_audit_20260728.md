# factor_batch 业务逻辑泄漏审计

**日期**: 2026-07-28
**范围**: `analysis_v2/factor_batch/` 全目录（19 文件 / 7,262 行）
**结论**: 批量计算调度层（Layer 2）应做"按文件组分发 + 内存管理 + 写合并"，目前**强混入大量因子领域知识、A 股市场约定、数据源 API 调用逻辑**，违反分层原则。

---

## 0. 评审依据

按 AGENTS.md 架构约定：

```
Layer 3 应用层     cli_commands, ml, mining, visualization, scoring
Layer 2 执行层     backtesting, timing_engine, signals, factor_batch    ← 本项目
Layer 1 计算层     factors, evaluation, indicators
Layer 0 基础层     core, data, data_download
```

`factor_batch` 的合理职责：
- 按文件组分发计算任务
- 内存监控与峰值限制
- 并发调度与结果合并（overwrite/merge）
- 纯调度基础设施（文件锁、原子写、审计日志）

**不应该包含**：
- 因子分类策略（哪些 category 走 batch 路径）
- 慢变回填判断（哪些因子需要 ffill）
- 具体数据源 API 调用（get_stock_daily, get_valuation 等）
- A 股数据格式约定（列名映射、单位换算、复权类型）

---

## 1. 严重违规：核心调度逻辑中混入了因子领域知识

### 1.1 config.py — 因子分类硬编码了业务规则

| 问题 | 位置 | 说明 |
|------|------|------|
| `_LEGACY_MAP` | L118-139 | 将 `valuation→financial`, `signal→sentiment`, `news→sentiment` 等映射硬编码在调度器里。这是因子域的归组策略，不属于调度职责。 |
| `BATCH_CATEGORIES` | L96-106 | 决定哪些 category 可以走向量化批算（technical, momentum, news 等）。这是因子域的计算方式决策。 |
| `BACKFILL_CATEGORIES` | L109-116 | 决定 financial, quality, growth, cgo 等需要慢变量回填。这是因子域的数据特征判断。 |
| `classify_factors()` | L14-61 | 读 FactorRegistry metadata 并按 category 分发到文件组。这是因子路由策略。 |
| `DEFAULT_EXCLUDE_CATEGORIES` | L75-80 | 默认排除 ai_gen, champion, intraday。这是因子域的业务策略。 |
| `is_vectorizable_factor()` | L142-152 | 判定因子能否向量化，依赖 BATCH_CATEGORIES 集合。 |

**调度器不应做任何"因子分类"决策**。这些规则应由 `factors/` 模块通过注册表自描述，调度器只执行。

### 1.2 _phase_compute.py — 因子域计算特征判断渗入调度

| 问题 | 位置 | 说明 |
|------|------|------|
| `_should_skip_panel_ctx()` | L42-75 | 检查 financial 组中是否全是 valuation 类因子并跳过 PanelContext。判断了 valuation 有 fast path — 这是因子域的实现细节，调度器不该知道。 |
| `_is_backfill_category()` | L703-712 | 判断因子是否属于慢变回填分类。 |
| `_phase_cross_sectional()` | L909-1083 | 发现 CrossSectionalFactor 实例并按日期执行 cs_transform()。调度器需要"知道哪些因子是横截面变换类型并走不同执行路径"。 |
| `_phase_cross_sectional_barra()` | L1085-1169 | 处理 non-CrossSectionalFactor 的 cross_sectional 因子（如 cube_of_size, non_linear_size）。调度器又知道了具体哪些因子属于这个子类。 |
| backfill lookback 扩展 | L386-393 | backfill 模式下用 lookback_days × 2 扩展计算窗口。调度器知道慢因子需要更多历史数据。 |

**核心问题**：调度器通过 isinstance 检查直接了解因子类型体系（`CrossSectionalFactor`），这是由因子域强耦合的。调度源码直接嵌入实现细节，导致因子新增类型时必须同步修改调度器。

### 1.3 raw_formatter.py (447行) — 纯业务逻辑，完全不该在这里

这是整个目录里最大的业务逻辑泄露，整张文件都是领域知识：

| 问题 | 说明 |
|------|------|
| `_LAZY_LOAD_TABLES` | 定义 money_flow 和 north_holdings 需要 lazy load — 数据源业务知识 |
| `_single_names` / `_method_map` | 硬编码了 finance_indicators, shareholder, analyst_forecast, financial_income/balance/cashflow 等具体财务/数据表名称和对应的 DataSource 方法 |
| `_extract_daily()` | 知道 `_daily` 缓存结构、qfq 复权类型、具体字段名 |
| `_extract_valuation()` | 知道估值表结构 |
| `_extract_table_lagged()` | 知道 money_flow 需要多期 lag |
| `_extract_table_single()` | 知道哪些表只需要最新一期数据 |
| `_fix_turnover_rate()` | turnover_rate → turnover → volume/outstanding_share × 100 — 中国 A 股换手率链的金融领域知识 |
| `_expand_via_methods()` | 逐 symbol 调用 ds.get_stock_daily(), ds.get_valuation() 等 — 数据源 API 调用逻辑 |
| `FLATTEN_CONFIG` | 依赖核心层定义的提取配置，但执行层面的 flatten 实现完全是业务 |

---

## 2. 中等问题：数据规范化/文件管理中含有领域知识

### 2.1 data_normalize.py — A 股数据格式转换含领域知识

| 问题 | 位置 | 说明 |
|------|------|------|
| `normalize_ohlcv()` | L67-113 | 列名转换 (vol→volume, pct_chg→change_pct, ts_code→symbol, trade_date→date) — 中股行情/财务数据源的原始列名知识 |
| `volume_scale = 100` | L69, L63 | "手→股"的单位转换 — 中国 A 股市场单位约定 |
| `_normalize_adjust()` | L116-122 | 处理 none/"" → qfq — A 股复权类型的业务约定 |
| `_fix_turnover_rate()` | L125-150 | 换手率链填充 (turnover_rate → turnover → volume/outstanding_share×100) — A 股换手率计算业务知识 |
| `normalize_factors_cross_sectional()` | L231-302 | zscore/rank 按日期截面的归一化。虽为标准统计操作，但应用在因子格式上算边界违规 |

### 2.2 _phase_write.py — 数据质量策略是业务决策

| 问题 | 位置 | 说明 |
|------|------|------|
| `_THIN_OVERWRITE_RATIO = 0.5` | L46 | 新列数 < 旧列数 50% 时重定向到 _partial_ 路径。这是数据完整性/业务恢复策略，不是调度逻辑。 |
| `min_new_file_rows = 1000` | L465 | 新文件 < 1000 行时视为小宇宙护栏。行数阈值是业务质量门限。 |
| 别名去重 | L179-193 | `c.lower().replace("_", "")` 去重因子列名。因子名变体归一化是领域约定。 |
| `_resolve_guarded_write_path()` | L67-87 | 瘦身覆盖保护 — 数据治理策略。 |

### 2.3 backfill.py (152行) — 纯业务逻辑

| 问题 | 说明 |
|------|------|
| `_ffill_bfill_file_group()` | `groupby(symbol).ffill()` 跨日期传播。知道哪些因子是慢变的（季报/年报驱动）是业务知识。 |
| 只做 ffill，不做 bfill | 注释说 "避免用未来财报值回填历史空白" — 这是量化的因果性/前视偏差警告，不是调度逻辑。 |
| `_BACKFILL_CATEGORIES` | 在 _phase_write.py 被 import — 调度器依赖业务分类集合。 |

---

## 3. 次要问题

### 3.1 cli.py — 含 A 股市场特定参数

| 问题 | 说明 |
|------|------|
| `--pool` | 硬编码值 HS300/ZZ500/ZZ800/CYBZ/ZXBZ/A/AA/SMALL/SMALL_25 — A 股指数代码集 |
| `_resolve_symbols() → get_stock_pool()` | 调度器调用了股票池解析，属于数据/业务层 |
| `--adjust` | choices none/qfq/hfq — A 股复权类型 |
| `_load_default_symbols()` | L257-264 硬编码 fallback `["000001.SZ", "002415.SZ", "002594.SZ"]` — 具体股票代码而非纯粹的默认值 |

### 3.2 _pipeline_helpers.py (266行) — 大规模重复代码 + 混合逻辑

这个模块是从单体 pipeline.py 拆分时的残留，包含大量与其他子模块重复的函数：

| 重复函数 | 原位置 | 说明 |
|-----------|--------|------|
| `detect_nan_columns()` | `_audit._detect_nan_columns()` | 完全重复 |
| `get_existing_cols()` | `_audit._get_existing_cols()` | 完全重复 |
| `filter_existing_factors()` | `_phase_write._filter_existing_factors()` | 完全重复 |
| `validate_config()` | pipeline._validate_config | 完全重复 |
| `resolve_trading_day()` | pipeline._resolve_trading_day | 完全重复 |
| `resolve_factors()` | pipeline._resolve_factors` | 完全重复 |
| `get_peak_memory_mb()` | `_audit._get_peak_memory_mb()` | 完全重复 |
| `write_audit_log()` | `_audit._write_audit_log()` | 完全重复 |
| `filter_valid_symbols()` | 唯一实现在此 (L55-88) | 包含复杂的 DuckDB 回退逻辑和百分比阈值判断（`session_cached × 10 >= len(symbols)`, `filtered >= symbols × 0.5`），是数据质量策略。 |

### 3.3 duckdb_parquet.py — 数据访问层混入调度模块

| 问题 | 说明 |
|------|------|
| `query_long_ohlcv()` | 构造特定 OHLCV 查询 SQL — 知道具体要查什么字段 |
| `query_distinct_symbols()` | 查 symbol 存在性的 SQL — 数据检索策略 |
| 模块级共享 DuckDB 连接 | 内存管理和连接生命周期管理 |

### 3.4 consolidation/merge.py (217行) — 数据重组工具

| 问题 | 说明 |
|------|------|
| 整张文件 | 将日期分组 parquet 合并为 consolidated 格式 — 这是数据迁移/ETL 工具 |
| `_ensure_key_dtype()` | 知道 symbol/instrument, trade_date 的列名变体 — 数据格式知识 |
| `load_factor_panel()` | 读 parquet 并合并 — 直接 pd.read_parquet 遍历文件 |
| `write_consolidated()` | 写 consolidated parquet — 输出格式约定 |
| `main(argv)` | CLI 独立入口 — 这不是调度 |

### 3.5 types.py — 配置数据类含业务参数

| 问题 | 说明 |
|------|------|
| `normalize_method` | "none"/"zscore"/"rank" — 因子归一化方法是业务决策 |
| `postprocess` | `{"winsorize": True, "neutralize": True}` — 后处理策略 |
| `backfill` 参数缺失 | BatchConfig 没有显式的 backfill 字段，但 pipeline 内部通过 slow_groups 隐式判断 |

---

## 4. 汇总

### 必须迁出（纯业务逻辑，size 大）

| 文件 | 行数 | 去向 |
|------|------|------|
| `raw_formatter.py` | 447 行 | 应移到 `data/` 或 `factors/expression/` |
| `backfill.py` | 152 行 | 应移到 `factors/` 或 `data/` |
| `consolidation/` 子包 | 217 行 | 应移到 `core/` 或 `data/` |

### 必须清洗（调度中嵌入了领域决策）

| 问题 | 去向 |
|------|------|
| `config.py` 中的 `_LEGACY_MAP`, `BATCH_CATEGORIES`, `BACKFILL_CATEGORIES` | 应作为外部注册表传入，而非硬编码 |
| `_phase_compute.py` 中的 `_should_skip_panel_ctx()`, `_is_backfill_category()`, cross_sectional 因子发现逻辑 | 应通过注册表/策略模式分发 |
| `_phase_write.py` 中的瘦身护栏和别名去重 | 应抽到策略层 |

### 建议迁移（领域知识应下沉）

| 问题 | 去向 |
|------|------|
| `data_normalize.py` 中 normalize_ohlcv 的字段名映射和 turnover_rate 链 | `data/` 的适配器层已有类似逻辑 |
| `_pipeline_helpers.py` 全部重复函数 | 应删除（已存在 `_audit/_phase_write` 中） |
| `duckdb_parquet.py` | `data/storage.py` 合并 |
| `cli.py` 的 stock pool 名称和 adjust 类型 | `core/config.py` |

---

## 5. 统计

| 指标 | 值 |
|------|---|
| 审计文件总数 | 19 |
| 审计代码总行数 | 7,262 |
| 严重违规行数（嵌入领域知识） | ~1,200 |
| 纯业务逻辑文件（应迁出） | 3 文件 / 816 行 |
| 重复代码行数（_pipeline_helpers） | ~150 |
| 硬编码 A 股约定处 | 15+ |
