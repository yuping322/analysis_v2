# 安全、类型安全、可观测性与部署准备度审计

本文档从**安全漏洞、类型安全（type safety）、可观测性（observability）、部署准备度（deployment readiness）**的角度对 analysis_v2 代码库进行审查。这个角度关注的是：**代码在生产环境中是否安全可靠、类型注解是否完整且一致、日志是否足以支持线上问题排查、以及系统是否具备服务化部署的基本能力**。

---

## 1. SQL 拼接注入 — `FactorStore.merge()` 中的文件路径

**文件：** `analysis_v2/core/cache/store.py:205-216`

```python
def merge(self, date: str, category: str, pids: list[int] | None = None) -> Path:
    # ...
    paths_str = ", ".join(f"'{f}'" for f in done_files)
    # ...
    sql = f"""
        COPY (
            SELECT * FROM read_parquet([{paths_str}], union_by_name=true)
            ORDER BY "{index_name}"
        ) TO '{target_path}' (FORMAT PARQUET, COMPRESSION 'snappy')
    """
    conn.execute(sql)
```

以及 `read()` 和 `read_range()` 中同样的模式：

```python
def read(self, date, category, symbols=None, factors=None):
    # ...
    sym_str = ", ".join(f"'{s}'" for s in symbols)
    sql += f' WHERE "{index_col}" IN ({sym_str})'
```

### 问题

| 维度 | 具体风险 |
|------|---------|
| **路径注入** | `done_files` 来自 `date_dir.glob(tmp_pattern)`，`target_path` 来自 `date_dir / f"{category}.parquet"`。如果 `date` 或 `category` 参数包含单引号 `'`，SQL 语法会被破坏。例如 `category = "factors'"` 会生成 `TO '.../factors''.parquet'`。 |
| **symbol 注入** | `symbols` 直接拼入 SQL。如果调用链中某个 symbol 被污染（如来自外部 API 响应），可能构造恶意的 SQL 片段。 |
| **与 `read()` 不同** | `concurrency_resource_audit.md` 已经提到 `read()` 中的 SQL 注入，但 `merge()` 中的文件路径注入是**另一个独立的注入点**，同样需要修复。 |

### 影响

- 虽然实际攻击路径较深（需要控制 `date` 或 `category` 参数），但 `merge()` 中的文件路径注入不同于 `read()` 中的 symbol 注入，是多了一个独立的攻击面
- 恶意构造的路径可能导致 SQL 执行失败或数据泄露

### 修复方向

使用 DuckDB 的参数化查询或至少转义单引号：

```python
# 方案 A: 参数化
placeholders = ", ".join("?" for _ in done_files)
sql = f"SELECT * FROM read_parquet([{placeholders}], union_by_name=true)"
conn.execute(sql, [str(f) for f in done_files])

# 方案 B: 转义
def escape_sql_string(s: str) -> str:
    return str(s).replace("'", "''")

paths_str = ", ".join(f"'{escape_sql_string(f)}'" for f in done_files)
```

---

## 2. `industry.py` 缺少类型导入 — `Dict`, `List`, `Type` 未定义

**文件：** `analysis_v2/factors/industry.py:1-16`

```python
from __future__ import annotations

from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
```

但文件中多处使用了 `Dict`, `List`, `Type`：

```python
SHENWAN_L1_INDUSTRIES: Dict[str, str] = { ... }          # Dict 未导入
def get_industry_factor_names() -> List[str]: ...         # List 未导入
def _make_industry_class(...) -> Type[IndustryDummyFactor]: ...  # Type 未导入
```

### 问题

- `from __future__ import annotations` 使得类型注解作为字符串延迟求值，在**运行时**不会立即报错
- 但在以下场景会失败：
  - 使用 `typing.get_type_hints()` 获取类型提示时
  - 使用 mypy、pyright 等静态类型检查器时
  - 运行时代码直接引用这些类型（如 `isinstance(x, Dict)`）
- 这是一个静默 bug：代码能正常运行，但类型检查会报 `NameError: name 'Dict' is not defined`

### 影响

- IDE 的类型推断不准确
- CI 中如果配置了类型检查（如 mypy），构建会失败
- 开发者无法信任类型提示

### 修复方向

```python
from typing import Optional, Dict, List, Type
```

---

## 3. `pyproject.toml` 中 Python 版本要求与实际语法不兼容

**文件：** `pyproject.toml:9`

```toml
requires-python = ">=3.8"
```

但代码库中多处使用了 **Python 3.9+** 的语法：

```python
# industry.py:223, 226, 229 — PEP 585 内置泛型
NEUTRALIZE_ENABLED_FACTORS: set[str] = set()
NEUTRALIZE_SKIP_FACTORS: set[str] = {"size", "non_linear_size"}
SKIP_NEUTRALIZE_FACTORS: set[str] = NEUTRALIZE_SKIP_FACTORS | INDUSTRY_FACTORS

# store.py — PEP 604 联合类型
def _date_dir(self, date: str) -> Path:
    ...

def write_temp(self, date: str, category: str, data: pd.DataFrame, pid: int | None = None) -> Path:
    # int | None 是 Python 3.10+ 语法
```

### 问题

| 语法 | 最低版本 | 出现位置 |
|------|---------|---------|
| `set[str]` | Python 3.9 | `industry.py:223, 226, 229` |
| `dict[str, str]` | Python 3.9 | 多处 |
| `int \| None` | Python 3.10 | `store.py` 多处 |
| `list[str]` | Python 3.9 | `store.py:159, 313, 342` 等 |

### 影响

- 在 Python 3.8 环境下安装会成功（`requires-python` 只检查版本，不检查语法）
- 但在 `import` 时就会抛 `SyntaxError` 或 `TypeError`
- 实际可运行的最低版本应该是 **Python 3.10**（因为 `X \| Y` 联合类型）

### 修复方向

将 `requires-python` 更新为实际最低版本：

```toml
requires-python = ">=3.10"
```

---

## 4. `DataLoader` 中 `get_stock_daily` 忽略 `adjust` 参数

**文件：** `analysis_v2/daily_job/data_loader.py:188-202`

```python
def get_stock_daily(
    self,
    symbol: str,
    start_date=None,
    end_date=None,
    count=None,
    adjust="qfq",   # ← 签名中有 adjust 参数
) -> pd.DataFrame:
    df = self._daily_by_symbol.get(symbol)  # ← 但从未使用 adjust
    if df is None or df.empty:
        return pd.DataFrame()
    if count is not None and count > 0:
        df = df.tail(count)
    return df  # ← 总是返回预加载的数据，忽略 adjust
```

以及 `_load_daily` 中也没有传 `adjust`：

```python
def _load_daily(self, symbols: List[str]) -> pd.DataFrame:
    result = get_stock_daily_batch(symbols, count=LOOKBACK_DAYS)
    # 没有传 adjust，使用默认值 qfq
```

### 问题

- 签名中有 `adjust="qfq"` 参数，但实现中完全忽略
- 如果某个因子通过 `data_source.get_stock_daily(symbol, adjust="hfq")` 请求后复权数据，**实际拿到的仍是前复权**
- 这是一种"参数存在但行为缺失"的静默错误——不会抛异常，不会记 warning，但结果是错的

### 影响

- 依赖后复权的因子（如某些长期动量因子、收益率计算）会产生偏差
- 无法通过接口签名或类型检查发现这个问题

### 修复方向

选项 A：在 `DataLoader` 中加载多份复权数据（内存开销大，不推荐）

选项 B：在方法签名中移除 `adjust` 参数，文档中明确 DataLoader 缓存数据固定使用前复权

选项 C（推荐）：在方法开头检查 `adjust != "qfq"` 时记录 warning：

```python
def get_stock_daily(self, symbol, ..., adjust="qfq"):
    if adjust != "qfq":
        logger.warning("DataLoader ignores adjust=%s, always returns qfq data", adjust)
    # ...
```

---

## 5. `_load_financial` 的 O(n×m) 串行 API 调用

**文件：** `analysis_v2/daily_job/data_loader.py:615-634`

```python
def _load_financial(self, symbols: List[str]) -> pd.DataFrame:
    tables = ["income", "balance", "cashflow"]
    for symbol in symbols:
        for table in tables:
            try:
                df = get_financial(symbol, table=table, period="quarterly")
                # ...
            except Exception as e:
                logger.debug("Failed to load financial %s for %s: %s", table, symbol, e)
```

### 问题

| 维度 | 具体影响 |
|------|---------|
| **串行调用次数** | 50 只股票 × 3 张表 = 150 次串行 API 调用 |
| **无并发** | 如果每次 API 调用耗时 1 秒，150 次 = 150 秒 ≈ 2.5 分钟 |
| **与其他加载方法模式不一致** | `_load_daily` 使用 `get_stock_daily_batch`（批量），但财务数据逐只调用 |
| **无速率限制** | 连续 150 次请求可能触发东方财富 API 限流 |

### 影响

- 日批处理启动时间长
- 大股票池场景下可能因 API 限流导致部分数据获取失败

### 修复方向

如果 akshare 支持批量获取，使用批量接口；否则使用 `ThreadPoolExecutor` 控制并发：

```python
from concurrent.futures import ThreadPoolExecutor, as_completed

def _load_financial(self, symbols: List[str]) -> pd.DataFrame:
    tables = ["income", "balance", "cashflow"]
    rows = []
    max_workers = min(5, len(symbols) * len(tables))

    def fetch(symbol, table):
        df = get_financial(symbol, table=table, period="quarterly")
        return symbol, table, df

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(fetch, s, t): (s, t)
            for s in symbols for t in tables
        }
        for future in as_completed(futures, timeout=300):
            symbol, table, df = future.result()
            # ...
```

---

## 6. `has_data` 属性只检查日线数据 — 忽略其他数据源

**文件：** `analysis_v2/daily_job/data_loader.py:47-50`

```python
@property
def has_data(self) -> bool:
    """是否已加载数据"""
    return bool(self._daily_by_symbol)
```

而 `load_all()` 加载了 **15 种数据源**：

```python
self._data["daily"] = self._load_daily(symbols)
self._data["valuation"] = self._load_valuation(date, symbols)
self._data["index_daily"] = self._load_index_daily()
self._data["index_components"] = self._load_index_components(date)
self._data["money_flow"] = self._load_money_flow(symbols)
self._data["north_money"] = self._load_north_money()
self._data["north_holdings"] = self._load_north_holdings(symbols)
self._data["industry"] = self._load_industry(symbols)
self._data["financial"] = self._load_financial(symbols)
self._data["finance_indicators"] = self._load_finance_indicators(symbols)
self._data["dividend"] = self._load_dividend(symbols)
self._data["stock_info"] = self._load_stock_info(symbols)
self._data["bond_yield"] = self._load_bond_yield()
self._data["trading_calendar"] = self._load_trading_calendar()
self._data["shareholder"] = self._load_shareholder_data(symbols)
self._data["analyst_forecast"] = self._load_analyst_forecast(symbols)
```

### 问题

- `has_data` 只检查日线数据是否加载，不检查估值、行业、财务等数据
- 在 `runner.py:63-64` 中：
  ```python
  if not loader.has_data:
      logger.error("No daily data loaded, aborting")
      return {"status": "error", "reason": "no_daily_data"}
  ```
- 即使估值、行业、财务数据全部加载失败（返回空 DataFrame），`has_data` 仍然为 `True`，流程继续执行
- 下游因子计算可能使用空数据进行中性化、标准化，产生全 NaN 结果

### 影响

- 日批流程在部分数据源失败时不会快速失败
- 最终产出的因子文件可能包含大量 NaN，但不会有任何错误提示

### 修复方向

```python
@property
def has_data(self) -> bool:
    """是否已加载核心数据（日线 + 估值 + 行业）"""
    if not self._daily_by_symbol:
        return False
    valuation = self._data.get("valuation")
    if valuation is None or valuation.empty:
        logger.warning("Valuation data is empty")
    industry = self._data.get("industry")
    if industry is None or industry.empty:
        logger.warning("Industry data is empty")
    return True  # 至少日线有数据
```

---

## 7. 缺少 `.gitignore` 保护敏感配置

**检查：** 项目根目录下没有 `.gitignore` 文件。

### 问题

项目中存在以下可能被意外提交到 git 的敏感文件：

| 文件/目录 | 风险 |
|-----------|------|
| `data_cache/` | 包含因子计算结果（可能涉及商业数据） |
| `logs/` | 日志文件可能包含 API 密钥、错误堆栈 |
| `.env` | 如果开发者创建了此文件，会包含 `ANALYSIS_JK2BT_API_KEY` 等密钥 |
| `tmp/` | 临时文件 |
| `.venv312/` | 虚拟环境目录（已存在于仓库中，体积巨大） |
| `__pycache__/` | Python 字节码缓存 |

### 影响

- 敏感数据可能意外进入版本控制
- 仓库体积因 `.venv312/` 和 `data_cache/` 膨胀
- CI/CD 部署时可能携带缓存数据导致不一致

### 修复方向

创建 `.gitignore`：

```gitignore
# 敏感数据和缓存
data_cache/
logs/
tmp/

# 虚拟环境
.venv*/
venv*/

# Python
__pycache__/
*.pyc
*.egg-info/

# 环境配置
.env
.env.*

# IDE
.vscode/
.idea/
```

---

## 8. 日志格式不包含异常类型 — 线上排查困难

**文件：** `analysis_v2/core/config.py:156`

```python
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
```

### 问题

- 缺少 `%(exc_info)s` 或 `%(exception)s` ——当使用 `logger.exception()` 时，traceback 会追加到 message 后，但格式中没有明确标识
- 缺少 `%(filename)s` 和 `%(lineno)d` ——无法直接从日志定位到具体文件和行号
- 缺少 `%(threadName)s` ——在多线程批量计算场景中无法区分是哪个线程产生的日志
- 无 request ID 或 trace ID ——无法追踪单个请求的完整调用链

### 影响

- 线上问题排查时，看到 `Query failed: ...` 的日志但不知道是哪个文件哪一行抛出的
- 多线程因子计算出错时，无法区分错误来自哪个计算线程
- 开发者需要 grep 代码才能定位问题，效率低下

### 修复方向

```python
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s (%(filename)s:%(lineno)d) [%(threadName)s]: %(message)s"
```

---

## 9. `DataLoader` 中大量方法返回空 DataFrame 而非抛出 `NotImplementedError`

**文件：** `analysis_v2/daily_job/data_loader.py` 中多个方法

```python
def get_stock_minute(self, symbol, date, freq="5min") -> pd.DataFrame:
    """分时数据未加载"""
    return pd.DataFrame()

def get_call_auction(self, symbol, date) -> pd.DataFrame:
    """集合竞价数据未加载"""
    return pd.DataFrame()

def get_market_spot(self, date: str) -> pd.DataFrame:
    """全市场行情快照未加载"""
    return pd.DataFrame()

def get_macro_indicator(self, indicator_type, start_date=None, end_date=None) -> pd.DataFrame:
    """宏观指标数据未加载"""
    return pd.DataFrame()

def get_index_valuation(self, index_symbol, start_date=None, end_date=None) -> pd.DataFrame:
    """指数估值未加载"""
    return pd.DataFrame()

def get_industry_daily(self, industry_name, start_date=None, end_date=None) -> pd.DataFrame:
    """行业日线未加载"""
    return pd.DataFrame()

def get_industry_list(self, level="sw_l1") -> List[str]:
    """行业列表未加载"""
    return []

def get_margin_trading(self, symbol, start_date=None, end_date=None) -> pd.DataFrame:
    """融资融券数据未加载"""
    return pd.DataFrame()
```

### 问题

- `DataLoader` 实现了 `AbstractDataSource` 的所有抽象方法，但约 8 个方法直接返回空容器
- 返回空容器与"数据确实为空"无法区分
- 如果某个因子依赖这些方法（如 intraday 因子需要 `get_stock_minute`），计算会产生全 NaN 结果但不会有任何警告
- `AbstractDataSource` 定义这些方法为抽象方法，暗示所有实现都应该提供有效数据

### 影响

- 静默错误：intraday 因子在 DataLoader 模式下计算时返回全 NaN，但不会报错
- 开发者无法知道 DataLoader 不支持哪些功能，只能通过阅读代码发现
- 违反接口契约精神

### 修复方向

定义统一的异常类型：

```python
class DataSourceMethodNotSupported(Exception):
    pass

def get_stock_minute(self, symbol, date, freq="5min") -> pd.DataFrame:
    raise DataSourceMethodNotSupported(
        "DataLoader does not cache minute-level data. Use AKShareDataSource directly."
    )
```

---

## 10. `pyproject.toml` 中 TA-Lib 为必需依赖但 akshare 不是

**文件：** `pyproject.toml:12-17`

```toml
dependencies = [
    "pandas>=1.5.0",
    "numpy>=1.23.0",
    "scipy>=1.9.0",
    "TA-Lib>=0.4.24",
]

[project.optional-dependencies]
data = [
    "jk2bt>=0.1.0",
]
```

### 问题

| 依赖 | 当前状态 | 实际使用情况 |
|------|---------|-------------|
| TA-Lib | **必需** | 仅 `technical_talib.py` 和 `indicators/talib_wrapper.py` 使用 |
| akshare | **未声明** | `akshare_adapter.py` 的核心依赖，所有数据获取都靠它 |
| duckdb | **未声明** | `FactorStore` 的核心依赖 |
| pyarrow | **未声明** | `to_parquet` / `read_parquet` 的引擎依赖 |
| jk2bt | 可选 | 备用数据源 |

### 影响

- `pip install analysis_v2` 后安装 TA-Lib 但没有 akshare 和 duckdb，系统无法运行
- TA-Lib 是 C 扩展库，在某些平台安装困难，但它只是可选依赖
- 用户需要手动 `pip install akshare duckdb pyarrow` 才能使用系统

### 修复方向

```toml
dependencies = [
    "pandas>=1.5.0",
    "numpy>=1.23.0",
    "scipy>=1.9.0",
    "akshare>=1.10.0",
    "duckdb>=0.9.0",
    "pyarrow>=12.0.0",
]

[project.optional-dependencies]
talib = ["TA-Lib>=0.4.24"]
qlib = ["pyqlib; python_version < '3.13'"]
jk2bt = ["jk2bt>=0.1.0"]
dev = ["pytest>=7.0.0", "mypy>=1.0.0"]
```

---

## 11. `ExpressionFactor` 沙箱可通过 `pd.read_csv` 和 `np.load` 访问文件系统

**文件：** `analysis_v2/factors/base.py:400-416`

```python
def _build_context(self, df: pd.DataFrame) -> Dict[str, Any]:
    context = {
        "df": df,
        "open": df["open"],
        # ...
        "np": np,  # 完整 numpy 模块
        "pd": pd,  # 完整 pandas 模块
        "int": int,
        "float": float,
        # ...
    }
```

### 问题

- 虽然 AST 验证禁止了 `import` 和私有属性访问，但 `np` 和 `pd` 模块的完整暴露意味着：
  - `pd.read_csv('/etc/passwd')` 可以读取任意文件
  - `np.load('/tmp/malicious.npy')` 可以加载恶意序列化数据
  - `np.random.seed(42)` 可以引入非确定性行为
- 如果表达式来自用户输入（如通过 API 注册自定义因子），这构成**代码注入**风险
- AST 验证只能阻止直接的 `import` 语句，但无法阻止通过已暴露模块间接访问的危险操作

### 影响

- 在多租户环境或服务化部署中存在安全风险
- 恶意表达式可以读写文件系统、引入非确定性

### 修复方向

不暴露完整的 `np` 和 `pd`，只提供安全的函数子集：

```python
context = {
    "np_log": np.log,
    "np_sqrt": np.sqrt,
    "np_abs": np.abs,
    "np_power": np.power,
    "np_maximum": np.maximum,
    "np_minimum": np.minimum,
    # ... 只暴露数学函数
}
```

---

## 12. `FactorStore.read()` 中查询异常被静默吞没

**文件：** `analysis_v2/core/cache/store.py:331-335`

```python
try:
    return conn.execute(sql).fetchdf()
except Exception as e:
    logger.error("Query failed: %s", e)
    return pd.DataFrame()
```

以及 `read_range()` 中的同样模式（第 376-380 行）。

### 问题

- 查询失败时返回空 DataFrame，不会向上传播异常
- 调用方无法区分"查询结果为空"和"查询执行失败"
- 因子计算使用空 DataFrame 会继续执行，产生全 NaN 结果
- 与 `data_integrity_calculation_correctness.md` 中提到的"静默数据错位"属于同一类问题，但这里是查询层的静默失败

### 影响

- 查询错误被掩盖，用户不知道因子计算使用了错误的数据
- 调试时需要查看日志才能发现问题

### 修复方向

```python
try:
    return conn.execute(sql).fetchdf()
except Exception as e:
    logger.error("Query failed for date=%s category=%s: %s", date, category, e)
    raise FactorStoreQueryError(f"Failed to read factors for {date}/{category}") from e
```

---

## 13. `runner.py` CLI 入口缺少日期格式校验

**文件：** `analysis_v2/daily_job/runner.py:127`

```python
date = args.date or datetime.now().strftime("%Y-%m-%d")
result = run_daily(date=date, force_refresh=args.force)
```

### 问题

- CLI 接受任意字符串作为 `--date` 参数，没有格式校验
- 传入 `"2026/04/26"` 或 `"20260426"` 会导致：
  - `store.exists()` 中的路径构造不一致（如 `data_cache/factors/2026/2026/04/26/` vs `data_cache/factors/2026/2026-04-26/`）
  - 缓存无法匹配
  - 错误可能在流程中段才暴露
- 没有 `--verbose` 标志的实际效果：代码中解析了 `--verbose` 但从未使用 `args.verbose`

### 影响

- 缓存匹配失败导致重复计算
- `--verbose` 标志给用户"可以使用"的假象

### 修复方向

```python
import re
date = args.date or datetime.now().strftime("%Y-%m-%d")
if not re.match(r"^\d{4}-\d{2}-\d{2}$", date):
    parser.error(f"Invalid date format: {date!r}, expected YYYY-MM-DD")

# 或者使用 --verbose
if args.verbose:
    logging.getLogger("analysis_v2").setLevel(logging.DEBUG)
```

---

## 14. `FactorComputer._merge_results` 中多列因子的列名解析依赖隐式假设

**文件：** `analysis_v2/daily_job/factor_computer.py:182-206`

```python
def _detect_multi_column(self, columns: List[str], symbol_set: set) -> bool:
    for col in columns:
        parts = col.rsplit("_", 1)
        if len(parts) == 2 and parts[1] in symbol_set:
            return True
    return False

def _parse_multi_column(self, col: str, symbol_set: set):
    parts = col.rsplit("_", 1)
    if len(parts) == 2 and parts[1] in symbol_set:
        return parts[0], parts[1]
    return col, None
```

### 问题

- 列名解析规则依赖"股票代码不包含下划线"的隐含假设
- 但部分数据源返回的代码包含下划线格式（如 `000001_SZ`）
- 如果股票代码包含下划线，`rsplit("_", 1)` 会将代码的一部分误认为是子列名
- 例如 `macd_dif_000001_SZ` 会被解析为 `("macd_dif_000001", "SZ")`，`"SZ"` 不在 symbol_set 中，导致解析失败

### 影响

- 当股票代码使用 `_SZ` / `_SH` 后缀格式时，多列因子（MACD、KDJ、Boll 等）的合并会静默失败
- 结果中缺少这些因子的列，但不会产生任何错误

### 修复方向

使用不会与股票代码冲突的分隔符，或在 `_parse_multi_column` 中增加容错：

```python
def _parse_multi_column(self, col: str, symbol_set: set):
    for symbol in symbol_set:
        if col.endswith(f"_{symbol}"):
            return col[:-(len(symbol)+1)], symbol
    return col, None
```

---

## 15. 无健康检查端点 — 无法判断服务是否就绪

**现状：** 项目没有健康检查机制。

### 问题

如果将 analysis_v2 部署为服务（如通过 FastAPI 暴露因子计算 API），缺少：

- **健康检查端点** (`/health`)：无法判断进程是否存活
- **就绪检查端点** (`/ready`)：无法判断数据源是否可用、缓存是否可访问
- **存活探针** (liveness probe)：无法判断是否死锁
- **版本端点** (`/version`)：无法确认部署版本

当前系统的就绪状态取决于：

1. 数据源是否可用（`DataSourceContext` 是否已初始化）
2. 缓存目录是否可写
3. 因子注册表是否有因子注册

但这些状态没有集中暴露。

### 修复方向

提供简单的健康检查函数：

```python
def check_system_health() -> dict:
    """检查系统健康状态"""
    status = {"overall": "healthy", "checks": {}}

    # 数据源检查
    try:
        from .data.abstract_data_source import DataSourceContext
        ds = DataSourceContext.get_data_source()
        status["checks"]["data_source"] = ds.is_available()
    except Exception as e:
        status["checks"]["data_source"] = False
        status["overall"] = "unhealthy"

    # 缓存检查
    from .core.config import FACTOR_CACHE_DIR
    status["checks"]["cache_writable"] = os.access(FACTOR_CACHE_DIR, os.W_OK)

    # 因子注册检查
    from .factors.base import FactorRegistry
    status["checks"]["factor_count"] = len(FactorRegistry.list_factors())

    return status
```

---

## 总结

| # | 问题 | 严重程度 | 影响范围 |
|---|------|---------|---------|
| 1 | SQL 拼接注入 (`merge()`) | **高** | 数据安全风险 |
| 2 | `industry.py` 缺少类型导入 | **中** | 类型检查失败 |
| 3 | Python 版本声明与实际语法不兼容 | **中** | Python 3.8/3.9 安装失败 |
| 4 | `DataLoader.get_stock_daily` 忽略 `adjust` | **高** | 复权数据静默错误 |
| 5 | `_load_financial` O(n×m) 串行调用 | **中** | 日批处理启动慢 |
| 6 | `has_data` 只检查日线数据 | **中** | 部分数据失败时不会快速失败 |
| 7 | 缺少 `.gitignore` 保护 | **中** | 敏感数据可能泄露 |
| 8 | 日志格式不包含异常类型和位置 | **低** | 线上排查困难 |
| 9 | `DataLoader` 返回空而非抛异常 | **中** | 静默错误 |
| 10 | 依赖声明不完整（缺 akshare/duckdb） | **高** | `pip install` 后无法运行 |
| 11 | `ExpressionFactor` 沙箱可访问文件系统 | **高** | 代码注入风险 |
| 12 | `FactorStore.read()` 静默吞没查询异常 | **中** | 查询失败无感知 |
| 13 | CLI 日期格式无校验 + `--verbose` 无效 | **低** | 缓存匹配失败 |
| 14 | 多列因子列名解析依赖无下划线假设 | **中** | `_SZ` 格式代码合并失败 |
| 15 | 无健康检查端点 | **低** | 服务化部署困难 |

建议优先处理：**问题 4**（adjust 参数静默错误，影响数据正确性）、**问题 10**（依赖声明不完整，导致安装后无法使用）和**问题 11**（ExpressionFactor 沙箱可访问文件系统，存在安全风险）。
