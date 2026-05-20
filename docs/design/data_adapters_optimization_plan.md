# 数据层适配器优化方案

> Status: living

> 文档状态: `2026-05-15` | 基于 `data/` 目录全量分析 (14 适配器, ~40,200 行)

## 现状评估

### 文件规模

| 文件 | 行数 | 占比 |
|------|------|------|
| `lixinger_adapter.py` | 7,684 | 19% |
| `akshare_adapter.py` | 5,375 | 13% |
| `eastmoney_adapter.py` | 3,350 | 8% |
| `mock_adapter.py` | 3,396 | 8% |
| `tushare_adapter.py` | 2,802 | 7% |
| 其余 9 个文件 | ~17,600 | 44% |
| **合计** | **~40,200** | |

### 核心问题

**1. 基础工具方法重复定义（9/14 文件）**

| 模式 | 出现文件数 | 逻辑一致性 |
|------|-----------|-----------|
| `_normalize_symbol` | 9 | 几乎完全一致 |
| `_set_datetime_index` | 5+ | 完全一致（仅 lixinger 多 utc 处理） |
| `_to_numeric_cols` | 5+ | 完全一致 |
| `_normalize_date` | 3 | 完全一致 |
| `_normalize_df_columns` | 2 | 完全一致 |
| `is_available` / `_require_available` | 8+ | 完全一致（5 行样板） |

**2. 错误处理基础设施重复（2 个最大文件间）**

akshare 与 eastmoney 各自独立维护一份：
- `RETRYABLE_EXCEPTIONS` 元组
- `_classify_error(e)` 函数
- `_log_api_error(action, e, level)` 函数
- `_call_ak_with_timeout` / `_call_ak_em_timeout`（签名逻辑完全相同）

**3. JS CLI 适配器架构克隆（3 个文件）**

`bigquant_data_adapter.py`（801 行）、`ricequant_adapter.py`（823 行）、
`joinquant_cli_adapter.py`（848 行）共享完全相同的骨架：

```
模块级 _get_cli_path() → 模块级 _run_cli() → 类 _check_available() → 类 is_available() → _require_available()
```

差异仅在于 JS 参数格式和 env var 名称，架构一致率 >80%。

**4. try/except 模板代码膨胀（akshare + eastmoney）**

每个方法中反复出现（累计 300+ 次）：

```python
try:
    df = ak.some_api(...)
    if df is None or df.empty:
        return pd.DataFrame()
    df = self._set_datetime_index(df)
    df = self._to_numeric_cols(df, [...])
    return df
except Exception as e:
    _log_api_error("get_xxx", e)
    return pd.DataFrame()
```

**5. `_ensure_pro()` 无谓重负**

`tushare_adapter.py` 中 `self._ensure_pro()` 被调用 **100+ 次**（每个方法开头一行）。
每次调用是 `if self._pro is not None: return` 的 O(1) 检查，不影响性能，但造成视觉噪音。

**6. 接口过于庞大**

`AbstractDataSource` 定义了约 **60+ 个抽象方法**，所有适配器被迫全部实现，即使多数只做 `return pd.DataFrame()` 或 `raise NotImplementedError`。

---

## 优化方案

### P0 — 基础工具方法上提至 AbstractDataSource

**目标**: 把每个适配器各自实现但逻辑完全一致的 helper 函数统一迁移到基类。

**涉及改动**:

在 `AbstractDataSource` 中添加 6 个默认方法，各适配器删除自己的副本。

```python
# abstract_data_source.py

def _normalize_symbol(self, symbol: str) -> str:
    if symbol is None:
        return symbol
    if "." in symbol:
        return symbol.split(".", maxsplit=1)[0]
    return symbol

def _normalize_date(self, date: str | None) -> str | None:
    if date is None:
        return None
    return date.replace("-", "")

def _set_datetime_index(
    self, df: pd.DataFrame, date_col: str = "date"
) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.copy()
    if date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col], utc=True).dt.tz_localize(None)
        df = df.set_index(date_col)
    df.index = pd.DatetimeIndex(df.index)
    return df.sort_index()

def _to_numeric_cols(self, df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for col in cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

def _normalize_df_columns(
    self, df: pd.DataFrame, col_map: dict[str, str]
) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    return df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

def _empty_df(self) -> pd.DataFrame:
    return pd.DataFrame()

def is_available(self) -> bool:
    return getattr(self, "_available", False)

def _require_available(self):
    if not self.is_available():
        raise RuntimeError(f"{type(self).__name__} 数据源不可用")
```

**受影响适配器及删除的行数**:

| 适配器 | 可删除的方法 | 估计行数 |
|--------|------------|---------|
| eastmoney | `_normalize_symbol`, `_normalize_date`, `_set_datetime_index`, `_to_numeric_cols`, `_normalize_df_columns` | ~50 |
| akshare | `_normalize_symbol`, `_normalize_date`, `_set_datetime_index`, `_to_numeric_cols` | ~40 |
| lixinger | `_normalize_symbol`, `_set_datetime_index`, `_to_numeric_cols` | ~25 |
| tickflow | `_normalize_symbol`, `_set_datetime_index`, `_to_numeric_cols` | ~45 |
| efinance | `_normalize_symbol`, `_set_datetime_index`, `_to_numeric_cols` | ~30 |
| baostock | `_normalize_symbol`, `_set_datetime_index` | ~15 |
| tushare | `_normalize_date` 可删, `_normalize_symbol` 逻辑不同保留 | ~5 |
| mootdx | 模块级 `_normalize_symbol` 函数 | ~5 |
| mock | `_normalize_symbol` | ~5 |
| bigquant | `is_available`, `_require_available`（通过 JsCliMixin） | ~10 |
| ricequant | `is_available`, `_require_available`（通过 JsCliMixin） | ~10 |
| joinquant | `is_available`, `_require_available` | ~5 |
| jk2bt | `is_available`, `_require_available` | ~5 |
| **合计** | | **~250** |

**需要注意的例外**:
- `tushare._normalize_symbol` 有特殊转换逻辑（`000001.XSHE`→`000001.SZ`），保留
- `baostock._normalize_symbol` 加了交易所前缀（`sh.600000`），保留
- `eastmoney._normalize_df_columns` 有 `copy()` 已在基类中照顾
- `lixinger._set_datetime_index` 有 `utc=True + .dt.tz_localize(None)`，基类采用此更健壮的做法
- `baostock._set_datetime_index` 检查 `index_col` 参数

**风险**: 极低。纯添加默认方法到基类，子类方法会覆盖。删除子类先前重复的实现后，行为不变。

---

### P1 — 错误处理基础设施统一

**目标**: 把 akshare 和 eastmoney 各自维护的重复错误处理函数提取到共享模块。

**涉及改动**:

新建 `data/_error.py`:

```python
"""Shared error handling utilities for data adapters."""

import logging
from concurrent.futures import TimeoutError as FutureTimeoutError
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)

RETRYABLE_EXCEPTIONS = (
    ConnectionError,
    TimeoutError,
    OSError,
)

def classify_error(e: Exception) -> str:
    if isinstance(e, RETRYABLE_EXCEPTIONS):
        return "retryable"
    if isinstance(e, (KeyError, ValueError, TypeError, IndexError)):
        return "api_error"
    return "unknown"

def log_api_error(action: str, e: Exception, level: str = "error") -> None:
    log_fn = getattr(logger, level)
    msg = str(e)
    if "429" in msg:
        log_fn("%s failed (rate limit): %s", action, e)
    elif "timeout" in msg.lower() or "timed out" in msg.lower():
        log_fn("%s failed (timeout): %s", action, e)
    else:
        log_fn("%s failed (unknown, %s): %s", action, type(e).__name__, e)

def call_with_timeout(fn, timeout: float = 30.0, *args, **kwargs):
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(fn, *args, **kwargs)
        try:
            return future.result(timeout=timeout)
        except FutureTimeoutError:
            logger.warning(
                "%s timed out after %.0fs",
                getattr(fn, "__name__", "unknown"),
                timeout,
            )
            return None
```

**在 `akshare_adapter.py` 和 `eastmoney_adapter.py` 中**:

替换:
```python
from ._error import RETRYABLE_EXCEPTIONS, classify_error, log_api_error, call_with_timeout
```

然后删除文件中原有的 `RETRYABLE_EXCEPTIONS` / `_classify_error` / `_log_api_error`/ `_call_ak_*_timeout` 定义。内部引用从 `_log_api_error(...)` 改为 `log_api_error(...)`。

**注意**: eastmoney 独有的 `_network_timeout` 上下文管理器和 akshare 独有的 `_EM_SESSION` 补丁保留不动。

**风险**: 低。纯函数替换，行为不变。引用从模块级函数名改为 import 名，需全局搜索替换。

---

### P1 — JS CLI 适配器基类提取

**目标**: bigquant / ricequant / joinquant_cli 共享 CLI 调用骨架，提取为 `JsCliAdapterMixin`。

**涉及改动**:

新建 `data/_js_cli_mixin.py`:

```python
"""Mixin for Node.js CLI-based data adapters."""

import json
import logging
import os
import subprocess
from abc import abstractmethod
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


class JsCliAdapterMixin:
    """Mixin for adapters that call a Node.js CLI for data.

    Subclasses define _ENV_PREFIX for env var conventions.
    """

    @property
    @abstractmethod
    def _CLI_ENV_VAR(self) -> str:
        """Env var name for CLI path, e.g. ANALYSIS_BIGQUANT_CLI_PATH."""
        ...

    @property
    @abstractmethod
    def _CLI_DEFAULT_SUBDIR(self) -> str:
        """Default subdirectory under webcli/data_source/, e.g. bigquant."""
        ...

    @property
    @abstractmethod
    def _CLI_FILENAME(self) -> str:
        """JS filename, e.g. bigquant_data_cli.js."""
        ...

    def _get_cli_path(self) -> Path:
        cli_path = os.getenv(self._CLI_ENV_VAR, "")
        if cli_path and os.path.exists(cli_path):
            return Path(cli_path)
        skill_dir = os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        )
        default = os.path.join(
            skill_dir,
            "webcli",
            "data_source",
            self._CLI_DEFAULT_SUBDIR,
            self._CLI_FILENAME,
        )
        if os.path.exists(default):
            return Path(default)
        raise FileNotFoundError(
            f"CLI script not found. Set {self._CLI_ENV_VAR} "
            f"or ensure webcli/data_source/{self._CLI_DEFAULT_SUBDIR}/"
            f"{self._CLI_FILENAME} exists."
        )

    def _build_cmd(self, cli_path: Path, function_name: str,
                   kwargs: dict) -> list[str]:
        """Build subprocess command. Override for different arg formats."""
        return ["node", str(cli_path), function_name,
                json.dumps(kwargs, ensure_ascii=False)]

    def _inject_env(self, env: dict) -> None:
        """Override to inject session file / notebook URL env vars."""

    def _run_cli(self, function_name: str, kwargs: dict | None = None,
                 timeout: int = 180) -> dict:
        cli_path = self._get_cli_path()
        cmd = self._build_cmd(cli_path, function_name, kwargs or {})
        env = os.environ.copy()
        self._inject_env(env)
        try:
            result = subprocess.run(
                cmd, check=False, capture_output=True, text=True,
                timeout=timeout, env=env,
            )
            if result.returncode != 0:
                logger.error("CLI error: %s", result.stderr[:500])
                return {"error": result.stderr.strip(), "function": function_name}
            output = result.stdout.strip()
            if not output:
                return {"error": "No output from CLI", "function": function_name}
            return json.loads(output)
        except subprocess.TimeoutExpired:
            return {"error": f"CLI timeout ({timeout}s)", "function": function_name}
        except Exception as e:
            return {"error": str(e), "function": function_name}

    def _parse_result(self, result: dict, index_col: str = "date") -> pd.DataFrame:
        if "error" in result:
            logger.warning("CLI failed: %s", result["error"])
            return pd.DataFrame()
        data = result.get("data", [])
        if not data:
            return pd.DataFrame()
        df = pd.DataFrame(data)
        columns = result.get("columns", [])
        if columns and len(columns) == len(df.columns):
            df.columns = columns
        if index_col and index_col in df.columns:
            df[index_col] = pd.to_datetime(df[index_col])
            df = df.set_index(index_col)
        return df.sort_index()

    def _check_cli_available(self) -> bool:
        try:
            return self._get_cli_path().exists()
        except Exception:
            return False

    def is_available(self) -> bool:
        return getattr(self, "_available", False)

    def _require_available(self):
        if not self.is_available():
            raise RuntimeError(
                f"{type(self).__name__} 数据源未初始化。"
                f"请配置 {self._CLI_ENV_VAR} 环境变量。"
            )
```

**三个适配器改为**:

```python
class BigQuantDataSource(JsCliAdapterMixin, AbstractDataSource):
    _CLI_ENV_VAR = "ANALYSIS_BIGQUANT_CLI_PATH"
    _CLI_DEFAULT_SUBDIR = "bigquant"
    _CLI_FILENAME = "bigquant_data_cli.js"

    def __init__(self):
        self._available = self._check_cli_available()
        self.available_sources = {}  # 特有逻辑保留

    def _inject_env(self, env):
        session = os.getenv("ANALYSIS_BIGQUANT_SESSION_FILE")
        if session:
            env["BIGQUANT_SESSION_FILE"] = session

    # 之后只保留 get_* 方法
    # 删掉 _get_cli_path / _run_cli / _parse_result /
    #       _check_available / is_available / _require_available
```

**每文件节省**: ~150-200 行，合计 ~500-600 行。

**风险**: 中。需注意三个子类的 `_build_cmd` 构建参数格式不同，需要各自覆盖：
- bigquant: `["node", path, fn, json.dumps(kwargs)]`
- ricequant: 同上，但在 `_run_cli` 中有额外 `clean_args` 过滤 None 逻辑（合入基类？）
- joinquant_cli: `["node", path, "--function", fn, "--params", json.dumps(params)]`

对于 `_run_cli` 的细微差异（如 ricequant 的反向扫描 JSON 输出、joinquant 不同参数格式），通过子类覆盖方法解决。

---

### P2 — `_safe_call` Helper 简化 try/except 模板

**目标**: 消除 akshare + eastmoney 中每个方法反复出现的 try/except/return/`_log_api_error` 模板。

**涉及改动**:

在 `AbstractDataSource` 中添加（或直接放在 `_error.py` 中）：

```python
def _safe_call(self, action: str, fn, *args, default=None, **kwargs):
    """执行 API 调用并用统一方式处理错误。"""
    try:
        result = fn(*args, **kwargs)
        if result is None:
            return default if default is not None else pd.DataFrame()
        if isinstance(result, pd.DataFrame) and result.empty:
            return result
        return result
    except Exception as e:
        log_api_error(action, e)
        return default if default is not None else pd.DataFrame()
```

**迁移示例（之前 → 之后）**:

```python
# 之前
def get_stock_daily(self, symbol, ...):
    try:
        df = ak.stock_zh_a_hist(symbol, ...)
        if df is None or df.empty:
            return pd.DataFrame()
        df = self._set_datetime_index(df)
        return self._to_numeric_cols(df, [...])
    except Exception as e:
        _log_api_error("get_stock_daily", e)
        return pd.DataFrame()

# 之后
def get_stock_daily(self, symbol, ...):
    df = self._safe_call("get_stock_daily", ak.stock_zh_a_hist, symbol, ...)
    if df.empty:
        return df
    return self._to_numeric_cols(self._set_datetime_index(df), [...])
```

**迁移策略**: 分批进行
1. 先在基类添加 `_safe_call`（纯添加，零影响）
2. 从调用最频繁的方法开始（`get_stock_daily`, `get_index_daily`, `get_valuation`）
3. 逐步扩展到所有方法

**风险**: 中。需逐个检查每个 try/except 是否有特殊逻辑：
- 某些方法在 `except` 中有特殊处理（rate limit 休眠、回退请求等）
- 某些方法不适用 `_safe_call`（返回值不是 DataFrame 的）

**节约**: ~300-500 行。

---

### P2 — `is_available` / `_require_available` 基类化

**目标**: 8 个适配器各自实现这 5 行样板，提到基类。

直接在 P0 中一次性完成（与 `_empty_df` 等一起添加）。

```python
# AbstractDataSource 添加
def is_available(self) -> bool:
    return getattr(self, "_available", False)

def _require_available(self):
    if not self.is_available():
        raise RuntimeError(
            f"{type(self).__name__} 数据源未初始化。"
        )
```

然后各适配器删除自己的副本（~~10 行/文件 × 8 文件 = ~80 行~~ 实际每文件约 5 行）。

**例外**: 适配器如果有不同的可用性逻辑：
- `baostock` 的 `is_available` 返回 `self._connected`（不是 `_available`），保留
- `tushare` 检查 token + import，保留

---

## 实施顺序

```
P0 (基类助手, ~2h)
  │ 添加 6 个默认方法 → 逐个适配器清理副本 → ruff check + pytest
  │
  └→ P1_1 (错误共享, ~1h)
  │   新建 _error.py → akshare + eastmoney 改 import → 删除本地副本
  │
  └→ P1_2 (JS CLI 基类, ~2-3h)
  │   新建 _js_cli_mixin.py → bigquant + ricequant + joinquant_cli 适配
  │
  └→ P2_1 (is_available 基类化, ~0.5h)
  │   在 P0 中一并完成
  │
  └→ P2_2 (_safe_call 迁移, ~4-6h)
       先添加方法 → 评估 1-2 个试点方法 → 逐步扩到全部
```

每步完成后运行:
```bash
ruff check analysis_v2/data/ && pytest -v -x -q
```

## 不纳入本次优化

| 项目 | 原因 |
|------|------|
| P3 文件分割 | 已确认跳过 |
| 适配器接口精简（去掉未实现的抽象方法） | 违反依赖契约，影响 router 调用方 |
| mock_adapter 裁剪（3,396 行） | 属于功能扩展，非重复代码 |
| `_ensure_pro()` 调用点 100+ 消除 | 纯粹美学问题，O(1) 无性能影响 |

---

## 总结

| 优化 | 代码减少 | 风险 | 估时 |
|------|---------|------|------|
| P0: 基类助手 | ~250 行 | 极低 | 2h |
| P1: 错误共享 | ~50 行 | 低 | 1h |
| P1: JS CLI 基类 | ~600 行 | 中 | 2-3h |
| P2: `_safe_call` | ~300-500 行 | 中 | 4-6h |
| P2: `is_available` 基类化 | ~40 行 | 极低 | 在 P0 中 |
| **合计** | **~1,200-1,400 行** | | **总计 ~10h** |
