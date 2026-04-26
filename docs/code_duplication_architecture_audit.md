# 代码重复、架构债务与维护风险审计

本文档从**代码重复、架构债务、可维护性风险**的角度对 analysis_v2 代码库进行审查。这个角度关注的是：**相同逻辑是否在多处重复实现、模块间依赖是否健康、以及长期维护成本是否被有效控制**。

---

## 1. 预处理函数双重实现 — `preprocess.py` 与 `cached.py`

**文件：**
- `analysis_v2/factors/preprocess.py`（主预处理模块，约 397 行）
- `analysis_v2/factors/api/cached.py`（缓存查询模块，约 565 行）

`cached.py` 内部重新实现了完整的 winsorize 和 standardize 逻辑：

```python
# cached.py:101-109
def _winsorize_series(s: pd.Series, scale: float = 3.0) -> pd.Series:
    median = s.median()
    mad = (s - median).abs().median()
    if mad == 0 or pd.isna(mad):
        return s
    upper = median + scale * 1.4826 * mad
    lower = median - scale * 1.4826 * mad
    return s.clip(lower, upper)

# cached.py:112-126
def _standardize_series(s: pd.Series, method: str = "zscore") -> pd.Series:
    if method == "zscore":
        mean = s.mean()
        std = s.std()
        if std and std != 0:
            return (s - mean) / std
        return s - mean
    elif method == "minmax":
        min_val = s.min()
        max_val = s.max()
        if max_val > min_val:
            return (s - min_val) / (max_val - min_val)
        return s
    return s
```

而 `preprocess.py` 中已有完全相同功能的 `winsorize_series` 和 `standardize_series`。

### 问题

| 维度 | 具体风险 |
|------|---------|
| **逻辑漂移** | 两处实现细节不同：`preprocess.py` 的 winsorize 使用 `replace([np.inf, -np.inf], np.nan)` 预处理，`cached.py` 没有。当一处修复 bug 时另一处不会自动同步。 |
| **MAD 常数不一致** | `preprocess.py` 的 `_mad_stats` 在 MAD 为 0 时会 fallback 到 `std / 1.4826`，`cached.py` 直接返回原始值。同一数据经过两条路径会产生不同结果。 |
| **维护成本翻倍** | 未来如果要添加新的标准化方法（如 robust scale），需要在两处同时实现。 |
| **测试覆盖分散** | `preprocess.py` 的测试不会覆盖 `cached.py` 中的副本，`cached.py` 的副本可能从未被单独测试。 |

### 影响

- 缓存查询和实时计算的预处理结果可能不一致
- 用户在 `CachedFactorAPI` 和 `FactorAPI` 上使用相同的 `winsorize()` 参数，却得到不同结果

### 修复方向

`cached.py` 应该从 `preprocess.py` 导入，而非重新实现：

```python
from ..preprocess import winsorize_series, standardize_series
```

---

## 2. 行业分类列推断 — 三处重复的宽松假设

**文件：**
- `analysis_v2/factors/industry.py:84-89`
- `analysis_v2/factors/industry.py:163-169`
- `analysis_v2/factors/pipeline.py:268-272`

三处都包含了以下模式：

```python
if "symbol" not in df.columns or "industry" not in df.columns:
    if len(df.columns) >= 2:
        df = df.iloc[:, :2].copy()
        df.columns = ["symbol", "industry"]
    else:
        df = pd.DataFrame({"symbol": symbols, "industry": "Unknown"})
```

### 问题

- 前两处在同一个文件中（`compute_industry_factors` 和 `IndustryDummyFactor.compute_batch`），是同一逻辑在批量计算和单只计算中的重复
- 第三处 `pipeline.py` 中是行业分类的列推断，但逻辑相同
- 每处都假设"前两列就是 symbol 和 industry"——如果数据源返回的列顺序变化（如 `["industry_code", "industry", "symbol"]`），会生成完全错误的映射
- 之前的 `error_handling_audit.md` 已经提到 `factors/industry.py` 列名推断过于宽松，但这里从重复角度补充——**同一份宽松推断被复制了三次**

### 修复方向

提取为 `core/utils.py` 中的独立函数：

```python
def resolve_industry_columns(df: pd.DataFrame, fallback_symbols: List[str]) -> pd.DataFrame:
    if "symbol" in df.columns and "industry" in df.columns:
        return df
    if len(df.columns) >= 2:
        df = df.iloc[:, :2].copy()
        df.columns = ["symbol", "industry"]
        return df
    return pd.DataFrame({"symbol": fallback_symbols, "industry": "Unknown"})
```

---

## 3. 深层相对导入 — 包结构脆弱

**文件：** 多处使用三级及以上的相对导入

```python
# factors/api/core.py
from ...data.abstract_data_source import DataSourceContext    # 3级

# factors/api/cached.py
from ...core.cache import FactorStore                         # 3级
from ...core.config import FACTOR_CACHE_DIR                   # 3级 (延迟)
from ...data.abstract_data_source import DataSourceContext    # 3级 (延迟)

# factors/base.py (在 compute_factors_batch 中)
from ..data.abstract_data_source import DataSourceContext     # 2级

# cli.py
from analysis_v2.core.config import LOG_LEVEL, LOG_FORMAT     # 绝对导入
from analysis_v2.factors.api.core import FactorAPI            # 绝对导入
```

### 问题

| 维度 | 具体风险 |
|------|---------|
| **包结构锁定** | 3 级相对导入意味着文件位置不能移动。如果 `api/core.py` 被移动到 `factors/core.py`，所有 `...` 导入都要修改。 |
| **混合导入风格** | 同一个项目中混用绝对导入（`cli.py`）和深层相对导入（`api/core.py`），增加了理解成本。 |
| **循环导入风险** | `factors/api/core.py` 通过 `from ..base import FactorRegistry` 导入因子注册表，又在方法内部通过 `from ...data.abstract_data_source import DataSourceContext` 延迟导入数据源。当 `FactorRegistry` 中某个因子的 `compute` 方法又调用了 API 层时，可能触发循环导入。 |
| **`cached.py` 中的 4 处三级相对导入** | 是项目中最深的相对导入层级，包嵌套最深 |

### 影响

- 重构文件位置时需要追踪修改大量导入语句
- 深层相对导入使 IDE 的"跳转到定义"功能在某些编辑器中不可靠

### 修复方向

统一使用绝对导入：

```python
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.core.cache import FactorStore
from analysis_v2.core.config import FACTOR_CACHE_DIR
```

---

## 4. 模块级副作用 — 行业因子注册在 import 时执行

**文件：** `analysis_v2/factors/industry.py:210`

```python
_register_industry_factors()
del _register_industry_factors
```

### 问题

- 只要 `import factors.industry`，就会向 `FactorRegistry` 注册 28 个行业因子
- 如果测试只想验证注册表的基本功能，不需要加载 28 个行业因子，但导入即执行
- `del _register_industry_factors` 只是删除了函数名引用，但注册已经发生了
- 类似的模块级副作用还有：
  - `factors/base.py` 中的 `FactorRegistry` 装饰器在模块加载时执行
  - 多个因子文件在 import 时批量注册

### 影响

- `import analysis_v2.factors` 的实际副作用远大于表面看起来的（注册 200+ 因子）
- 测试启动时间被隐式延长（所有因子模块在首次 import 时执行注册）
- 无法按需加载某个子集的因子

### 修复方向

引入延迟注册机制：

```python
# 方案 A: 显式注册入口
def register_all_industry_factors():
    for industry_name, industry_key in SHENWAN_L1_INDUSTRIES.items():
        cls = _make_industry_class(industry_name, industry_key)
        FactorRegistry.register(industry_key, cls, aliases=[industry_name])

# 调用方在 __init__.py 或启动时显式调用
# register_all_industry_factors()

# 方案 B: 使用 entry_points 或配置文件驱动注册
```

---

## 5. API 超时配置未实际使用

**文件：**
- `analysis_v2/core/config.py:115-127`（定义了超时配置）
- `analysis_v2/data/akshare_adapter.py`（实际 HTTP 调用处）

`core/config.py` 定义了完善的 API 超时和重试配置：

```python
API_CONNECT_TIMEOUT = int(get_env("API_CONNECT_TIMEOUT", "10"))
API_READ_TIMEOUT = int(get_env("API_READ_TIMEOUT", "30"))
API_REQUEST_TIMEOUT = int(get_env("API_REQUEST_TIMEOUT", "15"))
API_RETRY_MAX_ATTEMPTS = int(get_env("API_RETRY_MAX_ATTEMPTS", "3"))
API_RETRY_DELAY = float(get_env("API_RETRY_DELAY", "1.0"))
API_RATE_LIMIT_DELAY = float(get_env("API_RATE_LIMIT_DELAY", "0.1"))
API_BATCH_SIZE = int(get_env("API_BATCH_SIZE", "50"))
```

但在 `akshare_adapter.py` 中，所有对 akshare 的调用都是直接调用，没有使用这些配置：

```python
# akshare_adapter.py 中大量直接调用：
import akshare as ak
df = ak.stock_zh_a_hist_tx(symbol=symbol, period="daily", adjust=adjust)
# 没有使用 API_CONNECT_TIMEOUT、API_RETRY_MAX_ATTEMPTS 等
```

### 问题

- 配置存在但未被消费 — 是"死配置"
- akshare 库内部的 HTTP 超时使用其默认值，不受项目配置控制
- 如果 akshare 库的默认超时很长（如 60 秒），单个慢请求会阻塞整个因子计算流程
- `get_valuation_batch` 中无上限线程池（之前的并发审计已提到）配合无超时配置，崩溃风险被放大

### 修复方向

在 akshare_adapter 中包装请求，使用配置的超时和重试：

```python
import httpx
import tenacity  # 或使用自定义重试

@tenacity.retry(
    stop=tenacity.stop_after_attempt(config.API_RETRY_MAX_ATTEMPTS),
    wait=tenacity.wait_fixed(config.API_RETRY_DELAY),
)
def _fetch_with_retry(url, params):
    with httpx.Client(timeout=config.API_REQUEST_TIMEOUT) as client:
        return client.get(url, params=params)
```

---

## 6. `IndicatorFactor` 中 talib 检测的脆弱字符串匹配

**文件：** `analysis_v2/factors/factory.py:94`

```python
# 检测 talib 包装器: 其签名为 wrapper(data, **kwargs)，需要传入完整 DataFrame
# 注意: wraps 使用 functools.wraps 会复制原始函数签名，所以检查函数名是否以 talib_ 开头
if self._func.__name__.startswith('talib_'):
    result = self._func(df, **params)
else:
    args = [_COLS[c](df) for c in self._inputs]
    result = self._func(*args, **params)
```

### 问题

- 使用函数名字符串前缀 `talib_` 来决定调用方式，这是一种脆弱的约定
- 如果某个自定义函数碰巧以 `talib_` 开头但不是 talib 函数，会被错误地传入完整 DataFrame
- `functools.wraps` 复制原始函数名，但如果开发者手动设置了 `__name__` 属性，这个检测会失效
- 没有类型注解或协议来区分"接收 DataFrame 的函数"和"接收 Series 的函数"

### 修复方向

使用标记协议或类型注解：

```python
# 方案 A: 使用自定义属性标记
def talib_RSI(data, **kwargs): ...
talib_RSI._expects_dataframe = True  # 显式标记

if getattr(self._func, '_expects_dataframe', False):
    result = self._func(df, **params)
else:
    args = [_COLS[c](df) for c in self._inputs]
    result = self._func(*args, **params)

# 方案 B: 在 IndicatorFactor 中增加一个 expects_dataframe 参数
```

---

## 7. `config.py` 中 `JK2BT_USE_FALLBACK` 定义但从未被读取

**文件：** `analysis_v2/core/config.py:180`

```python
# NOTE: JK2BT_USE_FALLBACK removed - was defined but never read anywhere in codebase
```

虽然代码注释提到已被移除，但同样的模式可能存在其他配置项：

```python
# 以下配置在项目中被搜索到但未找到读取位置:
# - LOG_TO_FILE (定义了但大多数模块直接使用 console logging)
# - LOG_MAX_BYTES / LOG_BACKUP_COUNT (定义了但 logging 配置中没有使用 RotatingFileHandler)
# - JK2BT_DATA_LICENSE (定义了但未找到读取位置)
# - DUCKDB_DATABASE_MODE (定义了但未找到读取位置，store.py 总是使用 :memory:)
```

### 问题

| 配置项 | 定义位置 | 使用情况 |
|--------|---------|---------|
| `LOG_TO_FILE` | config.py:159 | 定义但 logging 初始化未根据此值创建文件 handler |
| `LOG_MAX_BYTES` | config.py:160 | 定义但无 RotatingFileHandler 使用 |
| `LOG_BACKUP_COUNT` | config.py:161 | 定义但无 RotatingFileHandler 使用 |
| `DUCKDB_DATABASE_MODE` | config.py:135 | 定义但 store.py 总是硬编码 `:memory:` |
| `JK2BT_DATA_LICENSE` | config.py:179 | 定义但未在 jk2bt_data_adapter.py 中使用 |

### 影响

- 配置项给人"功能已实现"的错误印象
- 运维人员可能修改了配置项但发现没有效果
- 增加配置理解的认知负担

### 修复方向

要么实现这些配置项的使用，要么删除它们并在文档中标注"预留"。

---

## 8. `daily_job/config.py` 中重复定义 `LOOKBACK_DAYS` 和 `MAX_WORKERS`

**文件：** `analysis_v2/daily_job/config.py:17-19`

```python
from ..core.config import (
    INDICES,
    LOOKBACK_DAYS, MAX_WORKERS,
)

LOOKBACK_DAYS = LOOKBACK_DAYS   # ← 无意义的重新赋值
MAX_WORKERS = MAX_WORKERS       # ← 无意义的重新赋值
```

### 问题

- 从 `core.config` 导入后立即赋给同名变量，完全等价于 `x = x`
- 这可能是迁移过程中的遗留代码——原本可能是 `LOOKBACK_DAYS = 250` 这样的覆盖赋值，后来改为从 core.config 导入但忘了删除本地定义
- 增加阅读者的困惑：需要确认这不是有意的"导出别名"

### 修复方向

删除无意义的重新赋值：

```python
from ..core.config import INDICES, LOOKBACK_DAYS, MAX_WORKERS

# 如果需要在 daily_job 模块中导出：
__all__ = ["INDICES", "LOOKBACK_DAYS", "MAX_WORKERS"]
```

---

## 9. `_COLS` 硬编码列映射 — 扩展性受限

**文件：** `analysis_v2/factors/factory.py:38-45`

```python
_COLS: Dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    "close":  lambda df: df["close"],
    "open":   lambda df: df["open"],
    "high":   lambda df: df["high"],
    "low":    lambda df: df["low"],
    "volume": lambda df: df["volume"],
    "amount": lambda df: df["amount"],
}
```

### 问题

- 缺少 `turnover_rate` 列映射——但 `daily_job/config.py` 中的 `TECHNICAL_FACTORS` 包含了 `share_turnover_monthly` 和 `average_share_turnover_annual` 等需要换手率的因子
- 如果某个因子需要 `turnover_rate` 作为输入，通过 `factory.py` 的 `IndicatorFactor` 注册时会因为 `_COLS` 中没有映射而失败
- 每次新增数据列都需要修改这个字典——违反了开闭原则

### 修复方向

使用 getattr 或默认回退：

```python
def _get_col(df: pd.DataFrame, col: str) -> pd.Series:
    if col in df.columns:
        return df[col]
    raise KeyError(f"Column '{col}' not in DataFrame. Available: {list(df.columns)}")

_COLS = {
    "close":  lambda df: _get_col(df, "close"),
    # ...
    "turnover_rate": lambda df: _get_col(df, "turnover_rate"),
}
```

---

## 10. `FactorResult.to_long()` 的 O(n*m*k) 三重循环

**文件：** `analysis_v2/factors/api/result.py:102-120`

```python
def to_long(self) -> pd.DataFrame:
    records = []
    for factor in self.factors:                          # O(f)
        df = self.data.get(factor)
        if df is None or df.empty:
            continue
        for date in df.index:                            # O(d)
            for security in df.columns:                  # O(s)
                value = df.loc[date, security]           # O(1) 但有 loc 开销
                records.append({
                    "date": date,
                    "security": security,
                    "factor": factor,
                    "value": value,
                })
    result = pd.DataFrame(records)
```

### 问题

- 三重循环（因子 × 日期 × 证券）在大场景下非常慢
- 如果 10 个因子 × 250 天 × 100 只股票 = 250,000 次 `df.loc[date, security]` 调用
- `df.loc[date, security]` 每次都有索引查找开销
- 可以使用 pandas 内置的 `stack()` 或 `melt()` 一行完成

### 影响

- 大数据量下 `to_long()` 成为性能瓶颈
- 用户在使用看板或 API 导出时感受到明显延迟

### 修复方向

```python
def to_long(self) -> pd.DataFrame:
    frames = []
    for factor in self.factors:
        df = self.data.get(factor)
        if df is None or df.empty:
            continue
        long = df.stack(dropna=False).reset_index()
        long.columns = ["date", "security", "value"]
        long["factor"] = factor
        frames.append(long)
    if not frames:
        return pd.DataFrame()
    result = pd.concat(frames, ignore_index=True)
    result["date"] = pd.to_datetime(result["date"])
    return result
```

---

## 11. `FactorResult.summary()` 中使用 `.values.flatten()` 忽略 NaN 统计

**文件：** `analysis_v2/factors/api/result.py:159-182`

```python
def summary(self) -> pd.DataFrame:
    records = []
    for factor in self.factors:
        df = self.data.get(factor)
        if df is None or df.empty:
            continue

        values = df.values.flatten()      # ← 展平所有日期 × 所有证券
        series = pd.Series(values)

        records.append({
            "factor": factor,
            "count": series.notna().sum(),
            "mean": series.mean(),
            # ...
            "null_count": series.isna().sum(),
            "null_pct": series.isna().mean(),  # ← 在所有值中的 NaN 比例
        })
```

### 问题

- `df.values.flatten()` 将多只股票、多个日期的值全部混在一起
- `null_pct` 是"所有值中 NaN 的比例"，但这个数字对于量化分析意义不大——用户更关心的是"每只股票的 NaN 天数比例"或"每个日期的 NaN 股票比例"
- 将不同股票、不同日期的值取 `mean()` 和 `std()` 在统计上可能没有意义（不同股票因子值量级差异巨大）

### 影响

- summary 统计可能误导用户（如将 PE=10 和 PE=1000 的股票取均值）

---

## 12. `cli.py` 中的模块级导入和日志初始化顺序

**文件：** `analysis_v2/cli.py:64-70`

```python
from analysis_v2.core.config import LOG_LEVEL, LOG_FORMAT

logging.basicConfig(
    level=logging.DEBUG if LOG_LEVEL == "DEBUG" else logging.INFO,
    format=LOG_FORMAT,
)
logger = logging.getLogger("cli")

from analysis_v2.core.config import PROJECT_ROOT, FACTOR_CACHE_DIR
```

### 问题

- `logging.basicConfig` 在模块导入时执行，这意味着任何 `import analysis_v2.cli` 的地方都会立即配置 logging
- 如果调用方已经配置了 logging（如 `daily_job/runner.py`），`basicConfig` 会被忽略（`basicConfig` 只在 root logger 没有 handler 时生效），但 `LOG_LEVEL` 的判断可能导致日志级别不一致
- `cli.py` 第 64 行和第 72 行分两次从同一个模块导入，应该合并

### 修复方向

将 logging 配置延迟到 `main()` 函数中：

```python
def main() -> int:
    from analysis_v2.core.config import LOG_LEVEL, LOG_FORMAT
    logging.basicConfig(
        level=logging.DEBUG if LOG_LEVEL == "DEBUG" else logging.INFO,
        format=LOG_FORMAT,
    )
    # ...
```

---

## 13. `get_factor_stats` 中硬编码指数和分位数

**文件：** `analysis_v2/factors/api/core.py:279-332`

```python
stocks = data_source.get_index_components("000300.SH", date=date)  # ← 硬编码沪深300
# ...
q_size = n // 5  # ← 硬编码 5 分位
for i in range(5):
    start_idx = i * q_size
    end_idx = start_idx + q_size if i < 4 else n
```

### 问题

- 指数代码 `"000300.SH"` 硬编码在函数内部，不支持配置
- 分位数数量 `5` 也是硬编码的
- 函数名 `get_factor_stats` 暗示通用统计能力，但实际实现强依赖沪深300
- 如果用户的股票池不是沪深300成分股，这个函数的结果将不准确

### 修复方向

```python
def get_factor_stats(
    self,
    factor: str,
    date: Optional[str] = None,
    count: int = 20,
    periods: Optional[List[int]] = None,
    universe: str = "000300.SH",  # 可配置的指数
    n_quintiles: int = 5,         # 可配置的分位数
) -> pd.DataFrame:
```

---

## 14. `NEUTRALIZE_ENABLED_FACTORS` 空集合的默认行为

**文件：** `analysis_v2/factors/industry.py:223`

```python
# 中性化白名单 — 只有在此集合中的因子才会被中性化
# 空集合 = 所有因子都中性化（默认行为）
NEUTRALIZE_ENABLED_FACTORS: set[str] = set()
```

注释说"空集合 = 所有因子都中性化"，但在 `pipeline.py` 中的逻辑：

```python
def _should_neutralize(self, factor_name: str) -> bool:
    if factor_name in NEUTRALIZE_SKIP_FACTORS:
        return False
    if not NEUTRALIZE_ENABLED_FACTORS:  # 空集合 → True
        return True
    return factor_name in NEUTRALIZE_ENABLED_FACTORS
```

### 问题

- 默认行为是"对所有因子做中性化"（包括 PE、PB、RSI 等所有因子）
- 但 `NEUTRALIZE_SKIP_FACTORS` 只包含了 `{"size", "non_linear_size"}`
- 这意味着行业因子也会被中性化——这通常不是期望行为（行业因子本身就是中性化的自变量）
- 之前的 `SKIP_NEUTRALIZE_FACTORS` 集合（`NEUTRALIZE_SKIP_FACTORS | INDUSTRY_FACTORS`）定义了应该跳过的所有因子，但 `_should_neutralize` 没有使用它

### 修复方向

```python
def _should_neutralize(self, factor_name: str) -> bool:
    if factor_name in SKIP_NEUTRALIZE_FACTORS:  # 使用完整的跳过集合
        return False
    if not NEUTRALIZE_ENABLED_FACTORS:
        return True
    return factor_name in NEUTRALIZE_ENABLED_FACTORS
```

或者将 `NEUTRALIZE_ENABLED_FACTORS` 初始化为有意义的白名单。

---

## 15. 因子类别命名不一致 — `category_intro_map` 与实际类别不匹配

**文件：** `analysis_v2/factors/api/core.py:156-168`

```python
category_intro_map = {
    "technical": "技术因子",
    "valuation": "估值因子",
    "fundamental": "基本面因子",
    "financial": "财务因子",
    "growth": "成长因子",
    "quality": "质量因子",
    "barra": "Barra风险因子",
    "risk": "风险因子",
    "momentum": "动量因子",
    "volume": "量价因子",
    "advanced": "高级因子",
}
```

### 问题

- 映射表中定义了 11 个类别的中文名称，但 `get_all_factors` 使用 `category_intro_map.get(..., factor_instance.category)` — 如果因子的类别不在映射表中，会直接使用英文类别名作为中文描述
- 实际存在的类别（从代码库中搜索）包括：`"industry"`, `"sentiment"`, `"money_flow"`, `"northbound"`, `"macro"`, `"intraday"`, `"analyst"`, `"qlib"`, `"talib"`, `"custom"`, `"candlestick"` 等，但映射表中没有这些
- `fundamental` 和 `quality` 在映射表中有中文但代码库中可能没有使用这些类别的因子

### 影响

- 用户调用 `get_all_factors()` 时，部分因子的 `category_intro` 会是英文（如 `"industry"` 而非 `"行业因子"`）

---

## 总结

| # | 问题 | 严重程度 | 影响范围 |
|---|------|---------|---------|
| 1 | 预处理函数双重实现 (`preprocess.py` vs `cached.py`) | **高** | 结果一致性、维护成本 |
| 2 | 行业列推断三处重复 | **中** | 数据源变化时三处都需修改 |
| 3 | 深层相对导入 (3+ 级) | **中** | 重构脆弱性 |
| 4 | 模块级副作用 (行业因子注册) | **低** | 测试启动时间、按需加载 |
| 5 | API 超时配置未实际使用 | **高** | 慢请求阻塞整个流程 |
| 6 | talib 检测脆弱字符串匹配 | **低** | 自定义因子误判 |
| 7 | 死配置项 (LOG_TO_FILE 等) | **低** | 运维困惑 |
| 8 | `daily_job/config.py` 无意义重新赋值 | **低** | 代码混淆 |
| 9 | `_COLS` 缺少 `turnover_rate` | **中** | 扩展性受限 |
| 10 | `to_long()` O(n*m*k) 三重循环 | **中** | 大数据量性能 |
| 11 | `summary()` 统计混合不同股票 | **低** | 统计误导性 |
| 12 | `cli.py` 模块级日志初始化 | **低** | 日志级别不一致 |
| 13 | `get_factor_stats` 硬编码沪深300 | **中** | 非沪深300股票池结果错误 |
| 14 | `NEUTRALIZE_ENABLED_FACTORS` 默认行为 | **中** | 行业因子被错误中性化 |
| 15 | `category_intro_map` 不完整 | **低** | 部分因子类别显示英文 |

建议优先处理：**问题 1**（预处理双重实现，影响结果一致性）和**问题 5**（超时配置死代码，影响系统稳定性）。这两个问题最容易导致运行时错误且难以排查。
