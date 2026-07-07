# analysis_v2 API Reference

> 统一 API 层。从代码访问框架功能时优先用这些函数而非 CLI 子进程。
> 所有函数都从 `analysis_v2.api` 导出。

```python
from analysis_v2.api import do          # 统一入口
from analysis_v2.api import *            # 或逐个导入
```

---

## 统一入口: `do()`

`do(task, **kwargs)` — 唯一入口函数。Agent 只需记住这一个函数名。

```python
from analysis_v2.api import do

do("factor_availability", start="2026-06-01")
do("assess_market", preset="4d", start="2026-06-01")
do("eval_ic", factors=["pb_ratio"], start="2026-06-01")
do("eval_ic_decay", factor_panel=..., close_panel=...)
do("list_presets")
```

### 路由表

Source: `analysis_v2/api.py:537`

| task | 调用 | 返回 | 描述 |
|------|------|------|------|
| `factor_availability` | `factor_availability(start, end)` | `dict[str, dict]` | 轻量列名扫描，每维度可用性 |
| `assess_market` | `run_assessment(preset, start, end, mode)` | `dict` | 市场评估（等同 CLI `assess-run`） |
| `eval_ic` | `quick_eval(factors, start, end, ...)` | `DataFrame` | 快速 IC 评估 |
| `eval_ic_decay` | `eval_ic_decay(factor_panel, close_panel, ...)` | `DataFrame` | IC 衰减分析 |
| `evaluate_factors` | `evaluate_factors(factor_panels, close, ...)` | `dict` | 全面因子评估 |
| `load_factors` | `load_factors(dims, start, end)` | `dict[str, dict]` | 加载缓存因子面板 |
| `load_market_data` | `load_market_data(start, end)` | `dict[str, DataFrame]` | 加载 OHLCV 原始数据 |
| `compute_factors` | `compute_factors(symbols, start, end, ...)` | `dict[str, Any]` | 因子批量计算 |
| `list_presets` | `list_presets()` | `dict[str, list[str]]` | 可用预设及维度 |
| `list_dimensions` | `list_dimensions()` | `list[str]` | 所有注册维度名 |
| `custom_factor` | `custom_factor(formula, name, start, end, ...)` | `DataFrame` | 自定义因子表达式 |
| `neutralize` | `neutralize(factor, by, start, end)` | `DataFrame` | 行业中性化 |
| `walkforward` | `walkforward(factor, train_start, ...)` | `dict` | walkforward 评估 |
| `data_quality` | `data_quality(start, end, factors, ...)` | `dict` | 数据完整性检查 |
| `group_returns` | `group_returns(factor, returns, ...)` | `DataFrame` | 分组收益分析 |

> 注：`eval_ic` 路由到 `quick_eval` 函数；没有 `do("quick_eval")` 入口，请用 `do("eval_ic")`。

---

## 数据加载

### `load_factors(dims, start, end)`

加载缓存因子面板。返回 `{dim_name: {factor_name: DataFrame(date x symbol)}}`。

Source: `analysis_v2/api.py:179`

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `dims` | `list[str] \| None` | `None` | 维度筛选；`None` 返回所有因子原始面板 |
| `start` | `str` | `"2026-01-01"` | YYYY-MM-DD |
| `end` | `str` | `"2026-07-01"` | YYYY-MM-DD |

```python
panels = load_factors(dims=["Alpha", "Defense"], start="2026-01-01", end="2026-07-01")
# panels["Alpha"]["ma5"] -> DataFrame(date x symbol)
```

---

### `load_market_data(start, end, columns)`

加载 OHLCV 行情面板。

Source: `analysis_v2/api.py:343`

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `start` | `str` | `"2026-01-01"` | |
| `end` | `str` | `"2026-07-01"` | |
| `columns` | `list[str] \| None` | `None` | 筛选列；默认：open, high, low, close, volume, amount, change_pct, pre_close |

```python
market = load_market_data(start="2026-06-01", end="2026-07-01")
close = market["close"]   # DataFrame(date x symbol)
```

---

### `factor_availability(start, end, dims)`

每因子的可用性检查 — 轻量列名扫描，不加载数据。

Source: `analysis_v2/api.py:303`

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `start` | `str` | `"2026-01-01"` | |
| `end` | `str` | `"2026-07-01"` | |
| `dims` | `list[str] \| None` | `None` | 默认：4D (Defense, Alpha, SMB, Theme) |

```python
avail = factor_availability(start="2026-06-01", end="2026-07-01")
# {"Defense": {"matched": 12, "wanted": 15, "matched_factors": [...], "missing_factors": [...]}}
```

---

## 因子计算

### `compute_factors(symbols, start, end, categories)`

使用 factor_batch 管道批量计算因子。

Source: `analysis_v2/api.py:414`

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `symbols` | `list[str] \| None` | `None` | 股票列表；`None` 表示全部 |
| `start` | `str` | `"2026-01-01"` | |
| `end` | `str` | `"2026-07-01"` | |
| `categories` | `list[str] \| None` | `None` | 因子类别筛选 |

```python
result = compute_factors(start="2026-06-01", end="2026-07-01", categories=["volatility"])
# {"status": "completed", "dates_processed": 22, "dates_total": 22, "factors_total": 85}
```

---

### `custom_factor(formula, name, start, end, overwrite)` ⬥ NEW

计算并缓存自定义因子表达式。

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `formula` | `str` | — | 表达式，如 `"(high - low) / close"` |
| `name` | `str` | — | 因子名，写入 `data_cache/factors/custom/<name>/` |
| `start` | `str` | — | YYYY-MM-DD |
| `end` | `str` | — | YYYY-MM-DD |
| `overwrite` | `bool` | `False` | 已存在时是否重算 |

```python
my_factor = custom_factor(
    formula="(high - low) / close",
    name="my_range",
    start="2024-01-01",
    end="2025-12-31",
)
# DataFrame(date x symbol)
```

**路由**: `do("custom_factor", formula="(high - low) / close", name="my_range", ...)`

---

### `neutralize(factor, by, start, end)` ⬥ NEW

行业中性化 — 按 meta 列分组减均值。

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `factor` | `str \| pd.DataFrame` | — | 因子名或 panel |
| `by` | `str` | `"industry"` | 分组依据：`"industry"` / `"sector"` |
| `start` | `str \| None` | `None` | `factor` 为 str 时取数用 |
| `end` | `str \| None` | `None` | `factor` 为 str 时取数用 |

```python
neut = neutralize("my_range", by="industry", start="2024-01-01", end="2025-12-31")
# DataFrame(date x symbol) — industry-mean subtracted
```

**路由**: `do("neutralize", factor="my_range", by="industry")`

---

## 因子评估

### `quick_eval(factors, start, end, min_dates)`

快速因子 IC 评估。默认 `min_dates=10`，短区间自动放松。

Source: `analysis_v2/api.py:225`

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `factors` | `list[str] \| dict \| None` | `None` | 因子名列表、预加载 panel dict、或 `None`（全部） |
| `start` | `str` | `"2026-06-01"` | |
| `end` | `str` | `"2026-07-01"` | |
| `min_dates` | `int` | `10` | IC 计算最小时间截面数 |

```python
ic = quick_eval(factors=["pb_ratio", "pe_ratio"], start="2026-06-01", end="2026-07-01")
# DataFrame: factor, ic_mean, ic_std, ic_ir, win_rate ...
```

---

### `evaluate_factors(factor_panels, close_panel, top_n, min_dates, skip_deep)`

全面因子评估：IC、分组收益、相关性、深度分析。

Source: `analysis_v2/api.py:444`

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `factor_panels` | `dict[str, DataFrame]` | — | `{name: panel(date x symbol)}` |
| `close_panel` | `DataFrame \| None` | `None` | close 面板，用于计算 forward returns |
| `top_n` | `int` | `20` | 深度分析 top N |
| `min_dates` | `int` | `10` | 最小时间截面数 |
| `skip_deep` | `bool` | `True` | 跳过耗时的深度分析 |

```python
panels = {"pb": pb_panel, "pe": pe_panel}
report = evaluate_factors(panels, close_panel=close, top_n=10)
# {"enhanced_metrics": DataFrame, "factor_returns": dict, "correlation": DataFrame}
```

---

### `eval_ic_decay(factor_panel, close_panel, max_lag, min_stocks)`

IC 衰减分析 — 各滞后期的 forward IC。

Source: `analysis_v2/api.py:488`

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `factor_panel` | `DataFrame` | — | `date x symbol` |
| `close_panel` | `DataFrame` | — | close 面板 |
| `max_lag` | `int` | `5` | 最大向前 lag 天数 |
| `min_stocks` | `int` | `5` | 每截面最少股票数 |

```python
decay = eval_ic_decay(factor_panel, close_panel, max_lag=10)
# DataFrame(index=1..10, columns=[ic_mean, ic_std, ic_pos_pct, n_days])
```

---

### `group_returns(factor, returns, start, end, n_groups)` ⬥ NEW

分组收益分析 — 直通 `FactorEval.group_returns`。

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `factor` | `str \| pd.DataFrame` | — | 因子名或 panel |
| `returns` | `pd.DataFrame \| None` | `None` | 收益面板；`None` 时内部加载 |
| `start` | `str \| None` | `None` | |
| `end` | `str \| None` | `None` | |
| `n_groups` | `int` | `5` | 分组数 |

```python
grp = group_returns("pb_ratio", n_groups=5)
# DataFrame(group x date) — each group's average forward return
```

**路由**: `do("group_returns", factor="pb_ratio", n_groups=5)`

---

### `walkforward(factor, train_start, train_end, test_start, test_end, periods)` ⬥ NEW

单因子 walkforward 评估。

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `factor` | `str` | — | 因子名 |
| `train_start` | `str` | — | 训练期起点 |
| `train_end` | `str` | — | 训练期终点 |
| `test_start` | `str` | — | 测试期起点 |
| `test_end` | `str` | — | 测试期终点 |
| `periods` | `tuple[int, ...]` | `(1, 5, 20)` | 预测期 |

```python
wf = walkforward("pb_ratio", "2024-01-01", "2024-12-31", "2025-01-01", "2025-12-31")
# {"train": ic_summary, "test": ic_summary, "test_daily_ic": Series}
```

**路由**: `do("walkforward", factor="pb_ratio", train_start="...", test_start="...")`

---

### `data_quality(start, end, factors, check_missing, check_nan, check_outliers)` ⬥ NEW

因子/数据完整性检查。

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `start` | `str` | — | |
| `end` | `str` | — | |
| `factors` | `list[str] \| None` | `None` | 待检查因子；`None` 检查所有 |
| `check_missing` | `bool` | `True` | 缺失率检查 |
| `check_nan` | `bool` | `True` | NaN 比例检查 |
| `check_outliers` | `bool` | `True` | 异常值检查 |

```python
dq = data_quality("2024-01-01", "2025-12-31", factors=["pb_ratio", "pe_ratio"])
# {"pb_ratio": {"coverage": 0.98, "nan_ratio": 0.02, "n_symbols": 4500, "n_dates": 243, ...}}
```

**路由**: `do("data_quality", start="2024-01-01", end="2025-12-31", factors=["pb_ratio"])`

---

## 市场评估

### `run_assessment(preset, start, end, mode)`

运行市场评估（等同 CLI `analysis-v2 assess-run`）。

Source: `analysis_v2/api.py:205`

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `preset` | `str` | `"4d"` | `"4d"` / `"8d"` / `"15d"` |
| `start` | `str` | `"2026-05-01"` | |
| `end` | `str` | `"2026-07-01"` | |
| `mode` | `str` | `"assess"` | `"assess"` (全面评估) / `"avail"` (可用性) |

```python
report = run_assessment(preset="4d", start="2026-06-01", end="2026-07-01")
# {"dim_alpha": {...}, "significance": {...}, "availability": {...}}
```

---

### `list_presets()`

列出所有可用预设及维度。

Source: `analysis_v2/api.py:518`

```python
presets = list_presets()
# {"4d": ["Defense", "Alpha", "SMB", "Theme"], "8d": [...], "15d": [...]}
```

### `list_dimensions()`

列出所有注册维度名。

Source: `analysis_v2/api.py:510`

```python
dims = list_dimensions()
# ["Alpha", "Defense", "SMB", "Theme", ...]
```

---

## 完整示例

```python
from analysis_v2.api import (
    do, load_factors, quick_eval,
    custom_factor, neutralize, walkforward, group_returns, data_quality,
)

# 1. 算一个自定义因子
my_factor = custom_factor(
    formula="(high - low) / close",
    name="my_range",
    start="2024-01-01",
    end="2025-12-31",
)

# 2. 行业中性化
my_factor_neut = neutralize(my_factor, by="industry")

# 3. walkforward 评估
wf = walkforward(
    "my_range",
    "2024-01-01", "2024-12-31",
    "2025-01-01", "2025-12-31",
)

# 4. 分组收益
grp = group_returns("my_range", n_groups=5)

# 5. 数据完整性
dq = data_quality("2024-01-01", "2025-12-31", factors=["my_range"])
```

## 注意事项

- API 函数会缓存导入结果，多次调用不会重复加载
- 数据加载类函数（`load_factors`, `load_market_data`, `quick_eval`）需读 Parquet，首次调用可能较慢
- 轻量级函数（`list_presets`, `factor_availability`）响应时间 < 1s
- `evaluate_factors()` 的 `close_panel` 参数传入 close 价格面板（非收益率），内部计算 forward returns
