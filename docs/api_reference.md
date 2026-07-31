# analysis_v2 API Reference

> **本文档对齐审计**：[docs/api-contract-alignment-20260730.md](api-contract-alignment-20260730.md)（2026-07-30 完成，含 P0/P1/P2 完整发现与修复）

> 统一 API 层。从代码访问框架功能时优先用这些函数而非 CLI 子进程。
> 所有函数都从 `analysis_v2.api` 导出（`__all__` 锁了 36 个公开符号）。
> **稳定契约**：API facade v1（7 个 task）签名由 [tests/api/test_api_contract.py](/Users/fengzhi/Downloads/git2/analysis_v2/tests/api/test_api_contract.py) 锁，外部消费方（如 qsearch 项目）请只依赖这一面，详见 ADR-0006。

```python
from analysis_v2.api import do          # 统一入口（推荐）
from analysis_v2.api import *            # 36 个公开符号都拿得到
```

`__api_version__ = "1.0.0"` — 任何对 facade v1 七个 task 的破坏性变更须同步 bump major。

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
do("ml_train", spec={...})
do("ml_predict", name="lgb_alpha_5d", version="champion")
```

未知 task 抛 `ValueError`，错误信息会列出全部 30 个 task。

### 路由表（30 个 task，按 task_map 顺序）

Source: [analysis_v2/api/__init__.py:799-832](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:799)

| task | 调用 | 返回 | 描述 |
|------|------|------|------|
| `factor_availability` | `factor_availability(start, end, dims)` | `dict[str, dict]` | 轻量列名扫描，每维度可用性 |
| `assess_market` | `run_assessment(preset, start, end, mode)` | `dict` | 市场评估（等同 CLI `assess-run`） |
| `eval_ic` | `quick_eval(factors, start, end, min_dates)` | `DataFrame` | 快速 IC 评估 |
| `eval_ic_decay` | `eval_ic_decay(factor_panel, close_panel, max_lag, min_stocks)` | `DataFrame` | IC 衰减分析 |
| `evaluate_factors` | `evaluate_factors(factor_panels, close_panel, top_n, min_dates, skip_deep)` | `dict` | 全面因子评估 |
| `conditional_ic` | `conditional_ic(factors, start, end, reference, fdr_alpha, return_csv)` | `DataFrame` | Beta+Alpha 行业条件 IC 全库扫描（FDR 校正） |
| `load_factors` | `load_factors(start, end, cache_dir, dims)` | `dict[str, dict]` | 加载缓存因子面板 |
| `load_market_data` | `load_market_data(start, end, cache_dir, columns)` | `dict[str, DataFrame]` | 加载 OHLCV 原始数据 |
| `compute_factors` | `compute_factors(symbols, start, end, categories)` | `dict[str, Any]` | 因子批量计算（factor_batch 管道） |
| `ml_train` | `ml_train(spec)` | `dict` | 因果 Purged Walk-Forward 训练与 OOF |
| `ml_predict` | `ml_predict(name, version, start, end)` | `DataFrame` | 已注册模型预测因子 |
| `ml_publish_score` | `ml_publish_score(panel, name, version)` | `str` | 发布版本化 ML score 面板 |
| `ml_promote` | `ml_promote(name, version)` | `dict` | candidate 晋升 champion |
| `list_dimensions` | `list_dimensions()` | `list[str]` | 所有注册维度名 |
| `list_presets` | `list_presets()` | `dict[str, list[str]]` | 可用预设（4d/8d/15d）及维度 |
| `custom_factor` | `custom_factor(formula, name, start, end, overwrite)` | `DataFrame` | 自定义因子表达式（计算并缓存） |
| `neutralize` | `neutralize(factor, by, start, end)` | `DataFrame` | 行业中性化（industry/sector） |
| `walkforward` | `walkforward(factor, train_start, train_end, test_start, test_end, periods)` | `dict` | 单因子 walkforward 评估（按名字走 IC/回测） |
| `data_quality` | `data_quality(start, end, factors, check_missing, check_nan, check_outliers)` | `dict` | 因子/数据完整性检查 |
| `group_returns` | `group_returns(factor, returns, start, end, n_groups)` | `DataFrame` | 分组收益分析（直通 `FactorEval.group_returns`） |
| `fetch_event` | `fetch_event(table, *, date, write_cache)` | `DataFrame` | 事件数据按需实时拉（12 张表，参考 AGENTS.md） |
| `list_event_tables` | `list_event_tables()` | `list[str]` | `fetch_event` 当前支持的表 |
| `factor_pipeline` | `factor_pipeline(factor, start, end, formula, baseline, thresholds, save_report)` | `dict` | 「生成→评测→合成」一条链跑完 |
| `factor_ingest` | `_api_factor_ingest(name, *, start, end, champions_dir)` | — | 因子晋升到 champions（生命周期 hook） |
| `factor_graduate` | `_api_factor_graduate(...)` | — | 因子正式入库（生命周期 hook） |
| `strategy_certify` | `_api_strategy_certify(name, *, start, end, cert_dir)` | — | 策略发证（生命周期 hook） |
| `strategy_decay` | `_api_strategy_decay(name, *, current_oos_sharpe, cert_dir, state_dir)` | — | 策略衰减检查（生命周期 hook） |
| `screen_factors` ⭐ | `screen_factors(factors, returns, *, min_dates, min_stocks, top_k, min_abs_ic_ir)` | `DataFrame` | 批量快评初筛（**facade v1**） |
| `walk_forward_ic` ⭐ | `run_walk_forward_ic(factor, returns, *, n_splits, train_days, test_days, embargo_days, gates)` | `dict` | IC 级 walk-forward（**facade v1**） |
| `fdr_select` ⭐ | `fdr_select(results, *, alpha, pvalue_col)` | `DataFrame` | BH 多重检验校正（**facade v1**） |
| `certify_factor` ⭐ | `certify_factor(factor, close, *, horizon, gates)` | `dict` | OOS 发证（**facade v1**） |
| `backtest_weights` ⭐ | `backtest_weights(weights, returns, *, costs, execution_lag)` | `dict` | 回测真值唯一入口（ADR-0005，**facade v1**） |
| `eval_expression` ⭐ | `eval_expression(expression, panel, *, raw_columns)` | `Series` | 表达式求值（**facade v1**） |
| `factor_manifest` ⭐ | `factor_manifest(start, end)` | `dict` | 因子清单（schema-only scan，**facade v1**） |

> ⭐ = API facade v1 的 7 个 task（ADR-0006 锁签名）。
>
> 注：`eval_ic` 路由到 `quick_eval`，**没有** `do("quick_eval")` 入口；`walkforward`（按名字）与 `walk_forward_ic`（按面板）语义不同，详见 §评估。

---

## 数据加载

### `load_factors(start, end, cache_dir, dims)`

加载缓存因子面板。返回 `{dim_name: {factor_name: DataFrame(date x symbol)}}`。

Source: [analysis_v2/api/__init__.py:203](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:203)

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `start` | `str` | `"2026-01-01"` | YYYY-MM-DD |
| `end` | `str` | `"2026-07-01"` | YYYY-MM-DD |
| `cache_dir` | `str` | `"data_cache"` | 缓存根目录 |
| `dims` | `list[str] \| None` | `None` | 维度筛选；`None` 返回所有因子原始面板（键名 `"raw"`） |

```python
panels = load_factors(dims=["Alpha", "Defense"], start="2026-01-01", end="2026-07-01")
# panels["Alpha"]["ma5"] -> DataFrame(date x symbol)
```

---

### `load_market_data(start, end, cache_dir, columns)`

加载 OHLCV 行情面板。

Source: [analysis_v2/api/__init__.py:377](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:377)

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `start` | `str` | `"2026-01-01"` | |
| `end` | `str` | `"2026-07-01"` | |
| `cache_dir` | `str` | `"data_cache"` | 缓存根目录 |
| `columns` | `list[str] \| None` | `None` | 筛选列；默认：symbol, open, high, low, close, volume, amount, change_pct, pre_close |

```python
market = load_market_data(start="2026-06-01", end="2026-07-01")
close = market["close"]   # DataFrame(date x symbol)
```

---

### `factor_availability(start, end, dims)`

每因子的可用性检查 — 轻量列名扫描，不加载数据。

Source: [analysis_v2/api/__init__.py:337](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:337)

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

Source: [analysis_v2/api/__init__.py:465](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:465)

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `symbols` | `list[str] \| None` | `None` | 股票列表；`None` 表示全部 |
| `start` | `str` | `"2026-01-01"` | |
| `end` | `str` | `"2026-07-01"` | |
| `categories` | `list[str] \| None` | `None` | 因子类别筛选 |

```python
result = compute_factors(start="2026-06-01", end="2026-07-01", categories=["volatility"])
# {"status": "completed",
#  "dates_processed": 22, "dates_total": 22,
#  "factors_total": 85,
#  "elapsed_seconds": 12.3}
```

---

### `custom_factor(formula, name, start, end, overwrite)` ⬥ NEW

Source: [analysis_v2/api/__init__.py:843](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:843)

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

Source: [analysis_v2/api/__init__.py:911](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:911)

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

Source: [analysis_v2/api/__init__.py:256](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:256)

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

Source: [analysis_v2/api/__init__.py:495](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:495)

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

Source: [analysis_v2/api/__init__.py:616](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:616)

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

Source: [analysis_v2/api/__init__.py:1188](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:1188)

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
# DataFrame(group × metrics) with columns:
#   mean, std, sharpe, n_dates, cum_return, monotonicity
```

**路由**: `do("group_returns", factor="pb_ratio", n_groups=5)`

---

### `walkforward(factor, train_start, train_end, test_start, test_end, periods)` ⬥ NEW

Source: [analysis_v2/api/__init__.py:977](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:977)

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
# {"periods": {"period_1d": {"train": ic_summary, "test": ic_summary},
#              "period_5d": {...}, "period_20d": {...}},
#  "train_ic_daily": {1: Series, 5: Series, 20: Series},
#  "test_ic_daily":  {1: Series, 5: Series, 20: Series}}
```

**路由**: `do("walkforward", factor="pb_ratio", train_start="...", test_start="...")`

---

### `data_quality(start, end, factors, check_missing, check_nan, check_outliers)` ⬥ NEW

Source: [analysis_v2/api/__init__.py:1037](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:1037)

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
# {"pb_ratio": {
#    "availability": {"matched_dates": 240, ...},   # cache.availability() 的输出
#    "quality":      {"coverage": 0.98, "nan_ratio": 0.02, ...},
#  },
#  "pe_ratio": {...}}
```

**路由**: `do("data_quality", start="2024-01-01", end="2025-12-31", factors=["pb_ratio"])`

---

## 市场评估

### `run_assessment(preset, start, end, mode)`

运行市场评估（等同 CLI `analysis-v2 assess-run`）。

Source: [analysis_v2/api/__init__.py:235](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:235)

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

Source: [analysis_v2/api/__init__.py:676](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:676)

```python
presets = list_presets()
# {"4d": ["Defense", "Alpha", "SMB", "Theme"], "8d": [...], "15d": [...]}
```

### `list_dimensions()`

列出所有注册维度名。

Source: [analysis_v2/api/__init__.py:641](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:641)

```python
dims = list_dimensions()
# ["Alpha", "Defense", "SMB", "Theme", ...]
```

---

---

## 事件数据按需拉取（12 张表）

12 类事件型数据默认不每日同步到本地缓存，按需实时拉取。详见 AGENTS.md "事件驱动数据按需实时拉" 节。

### `fetch_event(table, *, date, write_cache)`

Source: [analysis_v2/api/__init__.py:650](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:650)

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `table` | `str` | — | 12 张表之一（`list_event_tables()` 看完整列表） |
| `date` | `str \| None` | `None` | YYYY-MM-DD；不传则按表语义拉最新 |
| `write_cache` | `bool` | `False` | 是否落 `data_cache/market_data/daily/<table>/date=<date>/` |

```python
df = fetch_event("dragon_tiger", date="2026-07-08")
df = fetch_event("limit_up_pool", date="2026-07-08", write_cache=True)
```

### `list_event_tables() -> list[str]`

Source: [analysis_v2/api/__init__.py:671](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:671)

返回 `fetch_event()` 当前支持的 12 张表名。

---

## 因子生命周期 hooks

下列 task 通过 `_api_*` 私有函数实现，对应 ADR-0006 之外的策略生命周期管理。它们走 `do()` 路由但**未在 facade v1 锁定**，签名可演进。

| task | 用途 |
|------|------|
| `factor_ingest` | 把候选因子晋升到 `champions_dir/`（带元数据 + 基准 IC） |
| `factor_graduate` | 因子从 champion 正式入库（写 `data_cache/factors/` 索引） |
| `strategy_certify` | 策略发证（落 `cert_dir/`，带 OOS 评估快照） |
| `strategy_decay` | 策略衰减检查（对比当前 OOS Sharpe 与历史证书） |

> 详细参数建议读 [analysis_v2/api/__init__.py:686-790](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:686) 的函数签名，或直接 `do("factor_ingest", ...)` 试错（未知 kwarg 会立即抛 `TypeError`）。

---

## API facade v1（ADR-0006 稳定契约）

这 7 个 task 是 ADR-0006 对外承诺的稳定面，签名由 [tests/api/test_api_contract.py](/Users/fengzhi/Downloads/git2/analysis_v2/tests/api/test_api_contract.py) **锁住**（参数名 + 必填/可选分类）。外部消费方（qsearch 项目等）请只依赖这一面。

**契约约束**：
- 参数名和必填/可选冻结；新增可选 kwarg 允许（同步更新 `EXPECTED_PARAMS`），删除或重命名 = breaking change，须同步 bump `__api_version__` major
- 非法输入必须抛 `ValueError`，不返 sentinel（None / 空 DataFrame）
- 公开面是「参数 in，dict/Series out」，**不**隐式读写 `data_cache`（调用方传入已加载的 panel）

### `screen_factors(factors, returns, *, min_dates, min_stocks, top_k, min_abs_ic_ir)`

Source: [analysis_v2/api/__init__.py:1251](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:1251)

批量 IC 初筛：评估成百上千个候选因子面板，**纯内存无磁盘 IO**。qsearch 等外部检索用它做漏斗第一层。

```python
result = screen_factors(
    factors={f"f{i:04d}": panel for i, panel in enumerate(panels)},
    returns=returns_panel,
    min_dates=20, min_stocks=50,
    top_k=100, min_abs_ic_ir=0.5,
)
# DataFrame: factor, ic_mean, ic_ir, ic_pvalue, ic_decay,
#            spread_return, turnover, score
```

### `run_walk_forward_ic(factor, returns, *, n_splits, train_days, test_days, embargo_days, gates)`

Source: [analysis_v2/api/__init__.py:1302](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:1302)

IC 级 walk-forward 验证（因子筛选级别）。**与 `walkforward` 不同**：本函数接受 in-memory panel（qsearch 检索后已经持有），不需要再去缓存读因子。

### `fdr_select(results, *, alpha, pvalue_col)`

Source: [analysis_v2/api/__init__.py:1358](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:1358)

Benjamini-Hochberg 多重检验校正，应跑在 `screen_factors` 输出之后、`certify_factor` 之前。

### `certify_factor(factor, close, *, horizon, gates)`

Source: [analysis_v2/api/__init__.py:1398](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:1398)

OOS 发证（purged walk-forward 回测 + 4 项 gate），是 `screen_factors` 的慢速权威对照。

### `backtest_weights(weights, returns, *, costs, execution_lag)`

Source: [analysis_v2/api/__init__.py:1453](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:1453)

回测真值**唯一入口**，委托 [analysis_v2/backtesting/strategy_runner.py::execute_weights](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/backtesting/strategy_runner.py)（ADR-0005 合并后的低层执行核心）。任何外部调用方需要的回测数字都必须从这里出，不要重新实现。

```python
result = backtest_weights(weights_panel, returns_panel, execution_lag=1)
# {"gross_returns": {date: value, ...},
#  "net_returns":   {date: value, ...},
#  "cost":          {date: value, ...},
#  "turnover":      {date: value, ...},
#  "executed_weights": {date: {symbol: value, ...}},
#  "metrics":       {"ann_return": 0.18, "sharpe": 1.4, "max_dd": -0.12, "turnover_ann": 6.5}}
```

### `eval_expression(expression, panel, *, raw_columns)`

Source: [analysis_v2/api/__init__.py:1538](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:1538)

因子表达式求值，委托 [factors/expression/evaluator.py](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/factors/expression/evaluator.py)。**不安全的表达式直接抛 `ValueError`**（白名单检查），不会静默返空。

### `factor_manifest(start, end)`

Source: [analysis_v2/api/__init__.py:1576](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:1576)

因子清单：按 schema 列名扫一遍 `data_cache/factors/`，**不读 parquet 数据**，只返 `{factor_name: {first_date, last_date, n_dates}}`。是 CLI `analysis-v2 data manifest` 的内存版本。

> ⚠️ **`walkforward` vs `walk_forward_ic` 不要混**：
> - `walkforward(factor_name, ...)` — 按名字走 legacy 单因子评估（加载缓存面板 + 算 IC summary）
> - `walk_forward_ic(factor_panel, ...)` — 按面板走 IC 级 walk-forward（facade v1，输入是 in-memory DataFrame）
> 两者签名、返回结构、gates 都不一样。

---

## W6-MVP 拓展

下列模块独立实现，从 `analysis_v2.api` 重新导出。详细 API 见各自源文件：

- **行业信号** ([analysis_v2/api/industry_signal.py](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/industry_signal.py))：`IndustrySignal`, `generate_industry_signals`, `export_signals_csv`（= `export_industry_signals` 别名）
- **人工选股混合组合** ([analysis_v2/api/human_picks.py](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/human_picks.py))：`HumanPick`, `HybridPortfolio`, `PickValidation`, `load_human_picks`, `validate_picks`, `build_hybrid_portfolio`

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
- **稳定契约**：`analysis_v2.api.__api_version__` 是当前 semver（v1.0.0）。API facade v1（§API facade v1）的 7 个 task 签名冻结，破坏性变更须同步 bump major 并更新 `tests/api/test_api_contract.py::EXPECTED_PARAMS`
- **签名锁定测试**：`pytest tests/api/test_api_contract.py` 会同时验证 (a) `__all__` 暴露、(b) `do()` 路由可达、(c) CLI `analysis-v2 api` 描述齐全 —— 改 API 必须三处同步
- **`from analysis_v2.api import *` 现在拿到 36 个公开符号**：`__all__` 已补全（修复前只有 9 个，`do` / `load_factors` / `quick_eval` 等都拿不到）
