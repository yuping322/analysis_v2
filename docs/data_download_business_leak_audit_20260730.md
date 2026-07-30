# data_download 业务逻辑泄漏审计

**日期**: 2026-07-30
**范围**: `analysis_v2/data_download/` 全目录（13 文件 / 6570 行）
**结论**: 数据下载层（Layer 0 基础层）应只做"调度 + 执行"，目前**强混入大量计算/派生/聚合业务逻辑**，违反分层原则。

---

## 0. 评审依据

按 AGENTS.md 架构约定：

```
Layer 0  基础层    core, data, data_download
Layer 1  计算层    factors, evaluation, indicators
Layer 2  执行层    backtesting, timing_engine, signals, factor_batch
Layer 3  应用层    cli_commands, ml, mining, visualization, scoring
```

`data_download` 的合理职责：
- 调度：根据 `plans.py` 安排下载顺序、并发度、日期范围
- 执行：调用 `data/` 层 adapter 拉原始数据 → 调用 `core/store` 落盘
- 绕过业务层（factors / evaluation / signals）的纯 IO 操作

**不应**包含：业务字段计算、跨表派生、估值聚合、涨跌停判定、schema 修复等。

---

## 1. 严重违规清单（按严重度排序）

### 🔴 P0 — `compute_derived_columns.py`（整文件 283 行全是业务）

**问题**：post-sync hook 用 DuckDB 跑 200+ 行 SQL，跨 4 张表（stock_valuation / daily_basic / financial_income / financial_cashflow / dividend）派生 6 个业务字段：

| 派生字段 | 业务逻辑 | 跨表数 |
|---|---|---|
| `ps_ratio` | `COALESCE(val.ps_ratio, daily_basic.ps_ttm)` | 2 |
| `pcf_ratio` | 三级回退：valuation → daily_basic.pcf_ttm → market_cap / SUM(operating_cf TTM) | 3 |
| `peg_ratio` | `pe_ratio / ABS(net_profit_yoy LAG(4))` | 2 |
| `dv_ratio` / `dv_ttm` | Bug 23 自算股息率：`SUM(cash_dividend) OVER 365d × total_shares / market_cap × 100` | 2 |
| `turnover_ratio` / `turnover_rate` | `COALESCE(val, daily_basic)` | 2 |

**违反点**：
- `pe_ratio / peg_ratio` 的"PEG 公式"是业务规则，属于 factors 层职责
- "trailing 4 quarter CF TTM"、"365d 滚动分红"、"P1~P99 trim" 都是**业务计算口径**
- 文件头注释自承："**tushare daily_basic 在新股、亏损股、未股息股票上 dv_ratio 大量返回 NaN**" → 这是对 tushare 接口缺陷的业务补丁，不是 IO 调度
- 还涉及 `shutil.rmtree` / 分区 swap / `data.parquet` 重命名等非调度操作

**应迁移到**：`factors/valuation_derived.py` 或 `factor_batch/post_processors.py`

### 🔴 P0 — `compute_index_valuation.py`（整文件 395 行全是业务）

**问题**：从成分股聚合计算指数 PE/PB/股息率，含完整业务算法：

- L167-203：**harmonic mean 加权 PE/PB**（`Total MCap / Total Earnings`），含 P1~P99 分位 trim、负 PE 排除、`market_cap` 优先 / `circulating_market_cap` fallback 的**业务口径选择**
- L105-233：从 `stock_valuation + index_components` 跨 2 表聚合
- L239-303：`validate()` 把计算结果与 AKShare 直接估值做 MAE/MAPE 对比 — 评估逻辑，不是下载
- 文件头列出的"Tushare index_dailybasic 优先 + 成分股聚合 fallback"是**业务路由策略**

**违反点**：
- "harmonic mean + 1%/99% trim + 正 PE 过滤 + 总市值加权" 是指数估值算法，属 factors/evaluation 交叉领域
- `validate()` 是数据质量评估，属 evaluation 层

**应迁移到**：`factors/index_valuation.py` + `evaluation/validators/index_valuation.py`

### 🟠 P1 — `fetcher.py` 涨跌停自算（L1507-1816，~310 行）

**问题**：当 tushare `get_limit_list` 失败时，从 `stock_daily` 派生涨停池：

```python
# fetcher.py:1507-1523 — 业务规则硬编码
def _limit_ratio(symbol: str) -> float:
    """根据股票代码判断涨跌停幅度:
       沪市主板 10% / 深市主板 10% / 创业板 20% / 科创板 20% / 北交所 30%"""
    if s.endswith(".BJ"): return 0.30
    if s.startswith(("300", "301")) and s.endswith(".SZ"): return 0.20
    ...
```

```python
# fetcher.py:1525-1532 — ST 识别 → 5% 涨跌停
def _is_st(self, symbol: str) -> bool:
    return str(symbol).upper() in self._get_st_set()

def _limit_ratio_with_st(self, symbol: str) -> float:
    """ST/*ST 股 5%,否则按代码判断。"""
    if self._is_st(symbol): return 0.05
    return self._limit_ratio(symbol)
```

`_compute_limit_data_single` / `_compute_limit_up_pool_single` / `_compute_limit_down_pool_single` 三个方法**完整复制**了 limit_data / limit_up_pool / limit_down_pool 三张表的全部业务内容：
- pre_close × (1 ± ratio) 触达判断
- `close >= high_limit - 0.005` 容差（业务口径）
- L1620-1641 `_prev_close_map`：跨日取前一日 close 作为 fallback
- `_source: "computed:stock_daily"` 标记

**违反点**：
- "BJ 30% / 创业板 20% / ST 5%" 是 A 股交易规则，硬编码在 Layer 0
- 涨跌停判定算法（含 0.005 容差）是业务规则
- ST 集合识别 + st_history fallback 也是业务判断

**应迁移到**：`signals/limit_pool.py` 或 `factors/limit_pool.py`，fetcher 仅做"调数据源拿不到 → 留空分区"

### 🟠 P1 — `fetcher.py` ST 集合加载（L133-172）

```python
self._st_set_cache: set[str] | None = None

def _get_st_set(self) -> set[str]:
    """优先级:
       1. ds.get_st_stocks (Lixinger)
       2. st_history 表当日 is_st 标志
       3. 空集（按 10% 计算）"""
```

**问题**：ST 标记是业务状态，下载器仅为支持涨跌停自算才加载，反过来证明涨跌停自算不该在这层。

### 🟠 P1 — `data_writer.py` schema 修复功能（L288-449，~160 行）

```python
def detect_schema_drift(table_name) -> dict[str, str]:
    """检测 date 列类型一致性，记录为 canonical 类型的差异（date32[day] 为标准）"""

def fix_partition_schema(table_name, partition_value, dry_run=True):
    """读分区 → normalize_for_storage() → write_aligned() 重写"""

def fix_all_schema_drift(tables=None, dry_run=True):
    """扫描所有日频表，修复 date 列类型漂移"""

def repair_partition_date_types(table_name, dry_run=True):
    """修复 date 列类型为 date32[day]"""
```

**问题**：数据治理 / schema 修复是独立运维任务，与"下载"语义无关。
- `detect_schema_drift` 是数据质量评估（evaluation 域）
- `fix_partition_schema` 是数据迁移（migrate 域）
- 4 个修复入口堆在 `data_writer.py` 里，让"写入网关"膨胀到 460 行

**应迁移到**：`core/store/maintain.py` 或新模块 `data_governance/schema_drift.py`，与下载解耦

### 🟡 P2 — `normalizers.py` 业务字段映射（L131-220，~90 行）

```python
# L131-138 — concept_list 计算 stock_count
if table_name == "concept_list" and "上涨家数" in result.columns and "下跌家数" in result.columns:
    up = result["上涨家数"].fillna(0).astype("int64")
    down = result["下跌家数"].fillna(0).astype("int64")
    result["stock_count"] = up + down  # 业务派生字段
```

```python
# L141-159 — performance_forecast 业务字段补全
if table_name == "performance_forecast":
    if result["net_profit_upper"].isna().all():
        result["net_profit_upper"] = result["net_profit_lower"]  # 业务规则：单值复制到上下界
    if result["change_ratio_upper"].isna().all():
        result["change_ratio_upper"] = result["change_ratio_lower"]
```

```python
# L246-265 — 财务表 report_type 业务枚举映射
if table_name.startswith("financial_") and "类型" in result.columns:
    result["report_type"] = result["类型"].map({
        "合并期末": "quarterly", "合并期初": "quarterly", "合并本期": "quarterly",
        "母公司期末": "annual", "母公司期初": "annual", "母公司本期": "annual",
    }).fillna("quarterly")
```

```python
# L269-279 — institution_holdings 默认值业务规则
if table_name == "institution_holdings":
    institution_code = "TOTAL"
    institution_name = "机构汇总"  # 业务术语硬编码
    change = 0.0
```

**问题**：normalizer 本应只做"列名映射 + 类型对齐"，但混入了：
- 派生字段计算（`stock_count = up + down`）
- 业务默认值填充（"机构汇总"中文常量）
- 业务枚举映射（合并期末 → quarterly）

**应迁移到**：派生字段 → factors 层；业务映射 → 各 adapter 内 `post_process()` 钩子

### 🟡 P2 — `consensus_snapshot.py` 全文件（147 行）

**问题**：分析师一致预期快照按 symbol 并行拉取 + 取最新 year + 写 Hive 分区。本身是下载，但：
- L91-100：`forecast.sort_values("year", ascending=False).iloc[0]` — 取最新年份是**业务筛选**
- 整个指标集（`eps_mean / eps_min / eps_max / num_analysts`）是分析师预期字段，按业务约定选取

**应迁移到**：业务筛选移到 `factors/analyst_consensus.py`，下载器只负责"全量拉、原样存"

### 🟡 P2 — `fetcher.py` `_fetch_index_valuation` / `_fetch_industry_daily` 等聚合 handler

```python
# fetcher.py:2485-2511
@register_handler("index_valuation")
def _fetch_index_valuation(self, ctx):
    """直接调 ds.get_index_valuation 拉指数估值"""
```

handler 本身是下载，但 `downloader.py:249-263` 在 daily plan 跑完后**强制调用** `compute_index_valuation` 重新聚合一遍 — 下载器Overload成了"下载 + 后处理计算"管道。

### 🟢 P3 — `downloader.py` post-sync 计算编排（L249-269）

```python
if plan.name == "daily":
    logger.info("Post-processing: computing index valuation...")
    compute_index_valuation(...)  # 调业务计算

    logger.info("Post-processing: computing derived columns...")
    compute_derived_columns()  # 调业务派生
```

**问题**：下载器在执行完成后**自动触发业务计算**，让 `data sync daily` 隐式跑了因子计算层。用户期望 sync 只下载，计算是显式步骤。

**应改成**：post-sync hook 注册机制（如 `core/hooks.py`），由应用层注册哪些计算在 sync 后跑。

### 🟢 P3 — `fetcher.py` `clean()` / `migrate()` 运维方法（L3328-3560，~230 行）

```python
def clean(self, dry_run=False) -> dict:
    """清理 part_*.parquet 残留 / 错位目录 / 过期锁 / 孤立文件"""

def migrate(self, dry_run=False) -> dict:
    """迁移旧 flat 格式 → 分区格式（finance_indicators / dividend / concept_list 等 14 表）"""
```

**问题**：数据治理方法挂在下载器上。`clean` / `migrate` 是独立运维操作，不属于"下载"。

**应迁移到**：`core/store/maintain.py` 或 `data_governance/`，CLI 入口独立

---

## 2. 按文件归类违规

| 文件 | 行数 | 违规类型 | 严重度 |
|---|---|---|---|
| `compute_derived_columns.py` | 283 | 整文件业务计算（PEG/PCF/股息率自算） | P0 |
| `compute_index_valuation.py` | 395 | 整文件业务聚合（harmonic mean 指数估值） | P0 |
| `fetcher.py` (L1507-1816) | ~310 | 涨跌停自算 + ST 识别 + 交易规则硬编码 | P1 |
| `fetcher.py` (L133-172) | ~40 | ST 集合加载 | P1 |
| `data_writer.py` (L288-449) | ~160 | schema drift 检测/修复 | P1 |
| `normalizers.py` (L131-279) | ~150 | 派生字段 + 业务枚举映射 + 业务默认值 | P2 |
| `consensus_snapshot.py` (L91-100) | ~10 | 业务筛选最新年份 | P2 |
| `downloader.py` (L249-269) | ~20 | post-sync 自动跑业务计算 | P3 |
| `fetcher.py` (L3328-3560) | ~230 | clean/migrate 运维方法 | P3 |

**占比估算**：6570 行中约 **1260 行**（19%）是业务逻辑或运维逻辑，不应出现在 data_download 层。

---

## 3. 修复建议（按依赖顺序）

### 第 1 步：把"后处理"从 sync 中解耦
- `downloader.py` 删除 L249-269 的 post-sync 强制调用
- `data sync daily` 只下载，不计算
- 业务计算（PEG / 指数估值 / 涨跌停池自算）应在 `factor_batch` 调度中显式触发
- 暴露 hook：`core/hooks.py::register_post_sync_hook(name, fn)`，由应用层注册

### 第 2 步：把整文件业务模块移走
- `compute_derived_columns.py` → `factor_batch/post_processors/valuation_derived.py`
- `compute_index_valuation.py` → `factors/index_valuation.py` + `evaluation/validators/`
- `consensus_snapshot.py` 业务筛选移到 `factors/analyst_consensus.py`，下载器只存原始

### 第 3 步：拆分 fetcher.py
- 业务 handler（`limit_data / limit_up_pool / limit_down_pool` 自算路径）拆到 `signals/limit_pool.py`
- `clean() / migrate()` 拆到 `core/store/maintain.py`
- fetcher.py 仅保留纯下载调度 + 调用 adapter + 写存储

### 第 4 步：normalizer 收敛
- 派生字段计算（`stock_count = up + down`、`net_profit_upper = lower`）移到 factors
- 业务枚举映射（"合并期末 → quarterly"）移到各 adapter 的 `post_process`
- normalizer 仅做：列名映射、类型对齐、PK 去重

### 第 5 步：data_writer 收敛
- 4 个 schema 修复函数移到 `core/store/schema_drift.py`
- `write_aligned` / `write_batch` 保留作为统一写入网关

---

## 4. 不算违规的边界情况（已排除）

为避免误判，下面这些**保留在 data_download 是合理的**：

- `plans.py` — 下载计划是调度配置，本身是 data_download 的合理职责
- `config.py` — 下载相关常量（workers / backfill_years / industry_level）属 sched 配置
- `fetcher.py` L1-125 的 `_rate_limit / FetchContext / register_handler` — 调度基础设施
- `fetcher.py` 大多数 `_fetch_xxx` handler — 纯 IO 调用 adapter + 写存储
- `normalizers.py` L1-130 的列名映射 + 类型对齐 — 标准存储规范化
- `data_writer.py` `write_aligned / write_batch` — 写入网关
- `cli.py` — CLI 入口

---

## 5. 验证清单

修复后跑下面检查：

- [ ] `data sync daily` 完成后，`data_cache/factors/` 不应自动生成 `peg_ratio_*/ps_ratio_*` 等派生因子
- [ ] 不调 tushare `get_limit_list` 时，`limit_data/limit_up_pool` 应为空分区，而非从 stock_daily 派生
- [ ] `data_writer.py` 不再含 `detect_schema_drift` 等修复函数
- [ ] `fetcher.py` 不含 `BJ 30% / 创业板 20%` 等交易规则硬编码
- [ ] `normalizers.py` 不含 `stock_count = up + down` 等派生计算
- [ ] `downloader.py` `download()` 末尾不调用 `compute_*` 业务函数
- [ ] `compute_derived_columns.py` / `compute_index_valuation.py` 移出 data_download 目录

---

## 6. 关联文档

- `AGENTS.md` — 架构分层原则
- `docs/data_quality_remediation_plan.md` — 数据质量修复
- `docs/bug_summary_20260728.md` — Bug 29/30 schema 一致性
- `docs/known_issues.md` Bug 23 — dv_ratio 自算回填的来源
