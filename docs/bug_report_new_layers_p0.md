# 新模块 P0 BUG 报告（第1轮 — 10子Agent并发审查）

**检查时间**: 2026-05-14  
**审查范围**: core/ + data/ + factors/ + backtesting/ + evaluation/ + factor_compute/ + signals/ + indicators/ + mining/ + ml/ + timing_engine/ + visualization/ + data_download/  
**子 Agent 数**: 10 并发  
**发现 P0 BUG**: 44 个

**注意**: 本报告与 `docs/bug_report_cli_layer.md`（CLI命令层+Pipeline层，49个BUG）**无重复**。两报告合计 93 个 BUG。

---

## core/ — 4 个 P0

### BUG-NEW-1: `multi_period_ic` 忽略 `period` 参数，所有周期计算相同 IC
**文件**: `core/ic_core.py:269-273`  
**类型**: 数据损坏

```python
for period in periods:
    ic_series = cross_sectional_ic(
        factor_panel, returns_panel, min_stocks=min_stocks
    )
```

**问题**: `period` 循环变量从未传递给 `cross_sectional_ic`，`returns_panel` 每次迭代相同。`periods=[1, 5, 10, 20]` 时 dict 结果中 4 个键均包含相同 IC 均值。所有多周期分析结论错误。

**修复**: 按持有期对收益移位：
```python
for period in periods:
    shifted_returns = returns_panel.shift(-period)
    ic_series = cross_sectional_ic(factor_panel, shifted_returns, min_stocks=min_stocks)
```

---

### BUG-NEW-2: `cross_sectional_ic` 时区修正只改局部变量——DataFrame 索引未更新
**文件**: `core/ic_core.py:25-43`  
**类型**: 数据损坏 / 运行时崩溃

```python
if fp_index.tz is not None and rp_index.tz is None:
    rp_index = rp_index.tz_localize(fp_index.tz)      # ← 只改局部变量
elif fp_index.tz is None and rp_index.tz is not None:
    fp_index = fp_index.tz_localize(rp_index.tz)      # ← 只改局部变量

common_dates = fp_index.intersection(rp_index)          # 局部变量对齐了
factor_aligned = factor_panel.loc[common_dates, ...]    # ← 但 factor_panel.index 未更新！
```

**问题**: 时区修正写入局部变量 `fp_index`/`rp_index`，但 `factor_panel.index` 和 `returns_panel.index` 未被修改。`.loc[common_dates]` 在原始时区无关索引上查询时区感知标签，pandas 无法匹配，静默返回空 DataFrame。

**修复**: 将修正后的索引赋值回 DataFrame。

---

### BUG-NEW-3: `merge_on_date` 缺少 `suffixes`，列重叠时静默创建 `_x`/`_y` 列
**文件**: `core/utils.py:683`  
**类型**: 数据损坏

```python
result = pd.merge(result, df, on=date_col, how=how)
```

**问题**: 未指定 `suffixes`，pandas 使用默认 `("_x", "_y")`。重叠列名（如 `close`、`volume`）变成 `close_x`/`close_y`。下游代码 `df["close"]` 抛 KeyError。同样问题存在于 685 行和 687 行。

**修复**: 显式指定 `suffixes=("", "_drop")` 并清理。

---

### BUG-NEW-4: `FactorStore.read()` 默认 `raise_on_error=False`，异常静默返回空 DataFrame
**文件**: `core/cache/store.py:578-591`  
**类型**: 数据损坏 / 静默失效

```python
try:
    ...
    return conn.execute(sql).fetchdf()
except Exception as e:
    logger.error(...)
    if raise_on_error:
        raise
    return pd.DataFrame()
```

**问题**: `raise_on_error` 默认 `False`。parquet 损坏、DuckDB 查询失败时静默返回空 DataFrame。调用方无法区分"无数据"和"读取失败"。

**修复**: 默认值改为 `True`，或精确捕获已知异常。

---

## data/ — 4 个 P0

### BUG-NEW-5: `SessionDataSource.__getattr__` 对未缓存方法静默返回空 DataFrame
**文件**: `data/session_cache.py:543-546`  
**类型**: 功能静默失效

```python
def _empty(*args, **kwargs):
    return pd.DataFrame()
return _empty
```

**问题**: 不在 `_raw_method_map` 中的方法（如 `get_trading_calendar`、`get_stock_info`、`get_market_spot`、`get_index_components`、`get_st_stocks`、`get_industry_list`）返回空 DataFrame 而非委托到真实数据源。`get_trading_calendar` 返回 `pd.DataFrame()` 而非 `pd.DatetimeIndex`，导致交易日退避判定永远失败。

**修复**: 将 `_empty` 替换为委托到底层 DataSource 的转发。

---

### BUG-NEW-6: `get_stock_daily` fallback 后缺失 symbol 列触发 KeyError 使全量数据丢失
**文件**: `data/storage.py:248-258`  
**类型**: 运行时崩溃

```python
except (ValueError, KeyError, Exception):
    try:
        seg = pd.read_parquet(pf)       # fallback: 全列读取
    except Exception:
        continue
m = seg[sym_col].isin(valid_syms)         # sym_col 不在列中时 KeyError
```

**问题**: `pd.read_parquet(pf, columns=required_cols)` 失败 fallback 到全列读取后，`sym_col`（"symbol"）可能仍然不在 `seg.columns` 中。`seg[sym_col]` 抛出 `KeyError`，外层 `_read_partition_frames` 未捕获此异常。

**修复**: 增加 `if sym_col in seg.columns` 防御性检查。

---

### BUG-NEW-7: TTM `rolling(4).sum()` 对所有数值列求和，资产负债表存量科目错误
**文件**: `data/session_cache.py:500-503`  
**类型**: 数据损坏

```python
if period == "ttm":
    df = cached.copy()
    df[:] = df.rolling(4, min_periods=4).sum()
    return df
```

**问题**: 对 DataFrame 中**所有数值列**执行滚动求和。利润表/现金流量表（流量型科目如 revenue、net_profit）上正确，但资产负债表（存量型科目如 total_assets、total_equity）的 TTM 不应求和而应取最新值。非财务数值列如 `fiscal_year`（int64）也被错误求和。

**修复**: 只对流量型科目执行滚动求和，存量型取最新值。

---

### BUG-NEW-8: `is_available()` 在所有源不可用时仍返回 True
**文件**: `data/router.py:566-575`  
**类型**: 功能静默失效

```python
def is_available(self) -> bool:
    return (
        any(src.is_available() for src in self._sources.values() if hasattr(src, "is_available"))
        or len(self._sources) > 0
    )
```

**问题**: `or len(self._sources) > 0` 短路：至少一个源被注册（即使所有源均返回 `is_available()=False`）时结果仍为 True。调用方误以为系统健康，所有 `get_*` 静默返回空数据。

**修复**: 移除 `or len(self._sources) > 0`。

---

## factors/ — 10 个 P0

### BUG-NEW-9: `_get_money_series` 返回成交量数据冒充成交额
**文件**: `factors/volume.py:13-17`  
**类型**: 数据损坏

```python
col = "money" if "money" in df.columns else resolve_volume_or_amount(df)
return df[col].astype(float)
```

**问题**: 当没有 `money` 列时，`resolve_volume_or_amount()` 返回 `"volume"`（成交量/股数）而非 `"amount"`（成交额/元）。成交额 = 价格 × 成交量，量纲完全不同。影响 `tvma_6`、`tvma_20`、`tvstd_6`、`tvstd_20`、`money_flow_20` 共 5 个成交额因子。

**修复**: `col = "money" if "money" in df.columns else "amount"`

---

### BUG-NEW-10: `Rank1mFactor` 截面排名方向反转——高动量得低因子值
**文件**: `factors/momentum.py:216`  
**类型**: 数据损坏

```python
target["_rank"] = target["_ret_20d"].rank(pct=True, ascending=False)
```

**问题**: `ascending=False` 导致高动量股票获得低因子值。文档说"百分位值越高表示动量越强"，实际输出的是反转因子。使用此因子的策略多空信号错误。

**修复**: 改为 `ascending=True`（或删除 `ascending=False`，默认即 True）。

---

### BUG-NEW-11: `FiftyTwoWeekCloseRankFactor` 价格位置排名方向反转
**文件**: `factors/momentum.py:553-558`  
**类型**: 数据损坏

```python
return (past >= current).sum() / len(past) * 100
```

**问题**: 计算"过去价格中 ≥ 当前价格的占比"。当前价格为 250 日最高价时 → 因子值 = 0%（应为最高）。当前价格为最低价时 → 因子值 = 100%。文档"值越高表示价格处于历史相对高位"与实现相反。

**修复**: `past >= current` 改为 `past <= current`。

---

### BUG-NEW-12: `LiquidityBetaFactor` 读取金价代替 Shibor
**文件**: `factors/macro_beta.py:261-278`  
**类型**: 数据损坏

```python
df = self.data_source.get_gold_price()       # ← 应调用 get_shibor_rate()
series = _read_col(df, "gold_change_pct")    # ← 应读取 shibor_overnight
```

**问题**: `_get_macro_series()` 复制粘贴错误：读取黄金价格而非 Shibor 隔夜利率。此代码行 285-372 的重复定义注入的一部分（四个宏因子各注册两次），该段代码虽未被实际注册，但表明文件级严重的复制粘贴风险。

**修复**: 删除死代码或修正为正确数据源调用。

---

### BUG-NEW-13: `commercial_bridge.py` CMF 表达式数学错误
**文件**: `factors/commercial_bridge.py:582`  
**类型**: 数据损坏

```python
"expr": "ts_mean((close - low) - (high - close) * volume, 20)"
```

**问题**: 正确 CMF 公式 = Σ[((Close-Low)-(High-Close))/(High-Low) × Volume] / Σ[Volume]。该表达式：(1) 缺少 `(High-Low)` 除法，(2) 缺少分母成交量求和，(3) 运算优先级错误：`(close-low) - ((high-close) * volume)`。因子值完全无意义。

**修复**: 修正为正确 CMF 公式。

---

### BUG-NEW-14: `filter_nan` NaN 比例分母跨因子求和，阈值判定错误
**文件**: `factors/pipeline.py:247-249`  
**类型**: 数据损坏

```python
total_rows = sum(len(df) for df in results.values())
nan_ratio = sum(df[col].isna().sum() for df in results.values()) / (total_rows if total_rows > 0 else 1)
```

**问题**: 分母 = 所有因子行数总和。若因子 A 100 行、因子 B 50 行，分母 = 150。每列 NaN 统计应按自身的 DataFrame 行数计算，而非跨因子求和。阈值判定错误，可能错误剔除有效列或保留无效列。

**修复**: 按每个 DataFrame 独立计算 NaN 比例。

---

### BUG-NEW-15: 多标的表达式计算丢失 symbol 标识
**文件**: `factors/expression/compute.py:46`  
**类型**: 数据损坏

```python
return pd.concat(results)  # axis=0 by default
```

**问题**: 当 `compute_formula` 处理 MultiIndex (date, symbol) DataFrame 且 symbol > 1 时，`pd.concat` 按 axis=0 拼接各 symbol 的 Series。结果是一个平铺 Series，索引为重复的日期，**完全丢失 symbol 标识**。调用方无法区分值属于哪个标的。

**修复**: `pd.concat(results, axis=1)` 或保留 MultiIndex。

---

### BUG-NEW-16: `qlib_factors.py` `except Exception: pass` 静默吞异常
**文件**: `factors/qlib_factors.py:177`  
**类型**: 数据丢失

```python
except Exception:
    pass
```

**问题**: 批量计算路径中，异常被 `pass` 捕获，失败 symbol 的因子值静默丢失。`_QLIB_FACTOR_CACHE` 中无该 symbol 条目，最终结果 DataFrame **缺少整列**而非包含 NaN 列。

**修复**: 至少记录日志，并将缺失 symbol 置为 NaN。

---

### BUG-NEW-17: 衍生因子创建重复类（复制粘贴缺陷）
**文件**: `factors/macro.py:416-441`  
**类型**: 功能异常

```python
cls = type(_camel_name(name), (MacroFactorBase,), {...})  # 第一个
cls = type(_camel_name(name), (MacroFactorBase,), {...})  # 第二个，覆盖
FactorRegistry.register(name, cls, aliases=aliases)
```

**问题**: 循环中 `cls` 被连续创建两次（参数相同），第一个类对象被丢弃。虽运行时无错误，但暗示存在未修复的复制粘贴缺陷。

**修复**: 删除重复行。

---

### BUG-NEW-18: `ProfitabilityFactor` 重复获取财务数据
**文件**: `factors/barra.py:811-882`  
**类型**: 潜在数据错误

**问题**: `total_equity` 和 `operating_profit` 各被获取两次。第一次获取 + 过滤后，第二次调用覆盖第一次结果。若数据源状态在两次调用间变化，会导致静默返回空 Series。

**修复**: 复用第一次的变量，去除重复调用。

---

## backtesting/ — 3 个 P0

### BUG-NEW-19: 行业约束优化缺少 0.5 换手率系数
**文件**: `backtesting/optimization.py:114`  
**类型**: 回测结果错误

```python
"fun": lambda w: (
    constraints.turnover_limit - np.sum(np.abs(w - prev_weights))
),
```

**问题**: 行业约束版 `_solve_with_industry_constraints` 缺少 `0.5` 系数。换手率定义为 `0.5 × ∑|w - w_prev|`。约束检查了 `limit - sum(abs(diff))`，正确应为 `limit - 0.5 × sum(abs(diff))`。实际换手率是允许上限的 2 倍。`_mvo_solve` (L208) 和 `risk_parity_optimization` (L338) 均正确使用 `0.5`，仅行业约束版遗漏。

**修复**: 添加 `0.5` 系数：
```python
"fun": lambda w: (constraints.turnover_limit - 0.5 * np.sum(np.abs(w - prev_weights))),
```

---

### BUG-NEW-20: `_compute_trade_analysis` 重复计算佣金
**文件**: `backtesting/engine.py:399-401`  
**类型**: 指标污染

```python
total_commission = (
    sum(float(t.get("value", 0)) for t in trade_log_dicts) * commission
)
return analyze_trades(..., total_commission=float(total_commission), ...)
```

**问题**: vectorbt Portfolio 已在 `_build_portfolio` (fees=commission) 中从组合收益中扣除佣金。`_compute_trade_analysis` 在原始交易价值上再次计算 `trade_value × commission`，使得 `commission_to_return_ratio` 分子包含已扣除过的佣金，该比率完全不可信。

**修复**: `total_commission = 0.0`（vectorbt 已包含佣金）。

---

### BUG-NEW-21: `estimate_market_impact` 错误识别年化/日波动率
**文件**: `backtesting/market_impact.py:14-18`  
**类型**: 数值偏差 16×

```python
daily_vol = (
    annualized_volatility / np.sqrt(252)
    if annualized_volatility > 1
    else annualized_volatility
)
```

**问题**: 阈值 `> 1` 判断年化/日频。年化波动率 0.8（80%，典型中小盘）被误识别为日波动率 80%/天，冲击成本放大约 16 倍。A 股高波股票合理年化波动率 0.3-0.6，均被误识别。

**修复**: 要求调用方明确传入年化波动率，删除自动推断逻辑。

---

## evaluation/ + factor_compute/ — 4 个 P0

### BUG-NEW-22: `purged_kfold_cv` 中 `int > Timestamp` 运行时崩溃
**文件**: `evaluation/overfitting.py:521-524, 533-536`  
**类型**: 运行时崩溃

```python
if isinstance(returns_panel, pd.DataFrame) and len(returns_panel) > train_idx[-1]:
```

**问题**: `train_idx[-1]` 是 Timestamp，`len(returns_panel)` 返回 int。Python 3 不允许 `int > Timestamp`，抛出 `TypeError`。

**修复**: `len(returns_panel.index) > len(train_idx)` 或 `returns_panel.index[-1] >= train_idx[-1]`。

---

### BUG-NEW-23: OOS t-stat 仅用 2 个样本点——显著性判断完全不可信
**文件**: `evaluation/fdr.py:309-314`  
**类型**: 评估结果错误

```python
oos_t_stat = (
    oos_ic / (np.std([is_ic, oos_ic]) / np.sqrt(2))
    if np.std([is_ic, oos_ic]) > 0
    else 0
)
is_significant = abs(oos_t_stat) > 2.0
```

**问题**: `is_ic` 和 `oos_ic` 是两个标量，`np.std([is_ic, oos_ic])` 只有 2 个观测值。标准误 = `|is_ic - oos_ic|/2`，t 统计量 = `2 × oos_ic / |is_ic - oos_ic|`。自由度 = 1，完全不服从 t 分布。所有通过此路径的显著性判断全是垃圾数据。

**修复**: 使用滚动窗口 Bootstrap 或 paired t-test 替代。

---

### BUG-NEW-24: HFQ ATR 未去重导致值错位
**文件**: `factor_compute/computer.py:1031-1067`  
**类型**: 数据损坏

```python
hfq_daily = raw_hfq  # 未调用 drop_duplicates！
hfq_atr = hfq_daily.groupby("symbol", ...).apply(...)
hfq_aligned = hfq_atr.reindex(result.index)  # 错位！
```

**问题**: `daily`（QFQ）在行 883-892 做了 `drop_duplicates`，但 `hfq_daily` 没有。HFQ 数据有重复行时，`day` 和 `hfq_daily` 行数不一致。`hfq_atr.reindex(result.index)` 使用 RangeIndex 位置对齐，重复行造成后续所有 symbol 的 ATR 值错位。影响 `ATR14_raw` 和 `ATR6_raw`。

**修复**: 在 `hfq_daily` 上添加 `drop_duplicates(subset=["symbol", "date"], keep="last")`。

---

### BUG-NEW-25: IC 预测收益公式错误
**文件**: `evaluation/evaluation_backtest_bridge.py:67-68`  
**类型**: 评估结果错误

```python
predicted = ic_mean * ic_ir * np.sqrt(annual_scaling)
```

**问题**: 公式对 IC_mean 平方（`IC_mean × IC_mean/IC_std × √252`）。正确应为 `IC_mean × √252` 或 `IC_IR × IC_std × √252`。低 IR 因子预测收益被压低，高 IR 被抬高，`realization_rate` 对比完全不可信。

**修复**: `predicted = ic_ir * ic_std * np.sqrt(annual_scaling)`

---

## indicators/ — 3 个 P0

### BUG-NEW-26: `ema()` 使用 `adjust=True`，全部 EMA 派生指标系统性错误
**文件**: `indicators/indicators.py:53`  
**类型**: 数据损坏（系统性）

```python
def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=True).mean()
```

**问题**: 标准金融 EMA 必须使用 `adjust=False`。`adjust=True` 使用不同的归一化权重，所有 EMA 值在初始段系统性偏离标准值。影响路径：
- `macd()`: DIF、DEA 全部错误 → MACDSignal、MACDDivergenceSignal、MTFMACDSignal
- `kdj()`: K、D 平滑错误 → KDJSignal
- `atr()`: Wilder 平滑错误 → SuperTrendSignal、RVOLSignal
- `adx()`: DM 平滑错误 → ADXTrendSignal、DMICrossSignal
- `TRIXSignal`: 三重 EMA 全部错误
- `McClellanOscSignal`: 快慢 EMA 错误

**修复**: `adjust=False`

---

### BUG-NEW-27: ATR 首值不是 SMA，误差递归传播
**文件**: `indicators/indicators.py:343`  
**类型**: 数据损坏

```python
atr_val = tr.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
```

**问题**: Wilder 原始 ATR 定义：首值 = 前 `window` 个 TR 的 SMA，之后递归 `ATR = (prior × (n-1) + current_TR) / n`。此处直接用 `ewm(alpha=1/window)` 递归，起始值 = 第一个 TR（应为均值）。初始 window 个值全错，误差递归传播。影响 SuperTrendSignal、RVOLSignal、DonchianChannelSignal、VolatilityBreakoutSignal。

**修复**: 先计算 SMA 作为起始值，再接 EMA。

---

### BUG-NEW-28: SAR 翻转检查在 min/max 约束后执行，突破无法检测
**文件**: `indicators/indicators.py:188-211`  
**类型**: 信号计算错误

```python
sar.iloc[i] = sar.iloc[i - 1] + af * (ep - sar.iloc[i - 1])

if trend == 1:
    sar.iloc[i] = min(sar.iloc[i], low_ffill.iloc[i - 1], low_ffill.iloc[i])
    if low_ffill.iloc[i] < sar.iloc[i]:  # sar[i] 已被 min 约束
```

**问题**: `low[i] < sar[i]` 检查在 `sar[i]` 被 `min()` 约束之后。若 `low[i]` 是三者中最小值，则 `sar[i] = low[i]`，`low[i] < low[i]` 永为 False，翻转永不触发。后续所有 SAR 值和趋势方向连续错误。

**修复**: 翻转检查应针对裸 SAR 值（约束前）。

---

## signals/ — 4 个 P0

### BUG-NEW-29: PairsCointegrationSignal 前瞻偏差
**文件**: `signals/hedging.py:57`  
**类型**: 前瞻偏差

```python
x = merged["p2"].values[-self.window :]
y = merged["p1"].values[-self.window :]
slope, intercept, _, _, _ = linregress(x, y)
hedge_ratio = slope
spread = merged["p1"] - hedge_ratio * merged["p2"]  # 全量数据！
```

**问题**: `hedge_ratio` 只由最近 `window` 个数据点回归得到，但 `spread` 的计算应用于整个 `merged` 时间序列（含最早数据点）。历史价差使用了未来的 β 值。`spread.rolling().mean()` 和 `.std()` 继续使用含未来数据的 spread，全部 z-score 包含未来信息。

**修复**: 只对最近窗口计算 spread 和 z-score。

---

### BUG-NEW-30: `_find_local_extrema` 使用未来数据确认极值点
**文件**: `signals/divergence.py:41,45`（同模式在 `volume_signals.py:24,28`）  
**类型**: 前瞻偏差

```python
local_high = (
    (series == rolling_max)
    & (series > series.shift(1))
    & (series >= series.shift(-1))  # 需未来数据！
)
```

**问题**: `shift(-1)` 引用下一期数据。截至当天收盘无法知道明日数据，当前 bar 永远不会被标记为极值点（`shift(-1)` 返回 NaN），确认延迟一期。影响 RSIDivergenceSignal、MACDDivergenceSignal、OBVDivergenceSignal、VolumePriceTrendSignal、AccumDistSignal。

**修复**: 移除 `shift(-1)` 依赖，只使用历史数据。

---

### BUG-NEW-31: `TurnoverAnomalySignal` 缺少 "open" 列校验
**文件**: `signals/volume_signals.py:754-756`  
**类型**: 运行时崩溃

```python
needed = ["close", "volume"]  # 未包含 "open"！
open_p = df["open"]           # KeyError！
```

**问题**: `needed` 只校验了 `"close"` 和 `"volume"`，但后续使用 `df["open"]`。数据源返回不含 "open" 列的日线时（许多数据源只有 close/volume），直接 KeyError，传播到上层导致整个信号检测链路中断。

**修复**: 将 `"open"` 加入 `needed`。

---

### BUG-NEW-32: `HaramiSignal` 过滤阴线导致 Bearish Harami 永远无法检出
**文件**: `signals/candlestick.py:518`  
**类型**: 信号计算错误

```python
if curr_close <= curr_open:  # 跳过所有阴线
    continue
```

**问题**: Bearish Harami 定义为 Day1 大阳线 + Day2 小阴线被包含。由于 `curr_close <= curr_open: continue` 排除了所有第 2 天收阴的形态，Bearish Harami **永远无法被检测**。当 Day2 是阳线时，代码反而错误标记为 "bearish_harami"，产生虚假卖出信号。

**修复**: 移除/修正阴线过滤逻辑。

---

## mining/ — 3 个 P0

### BUG-NEW-33: dedup 步骤类型不匹配导致去重完全失效
**文件**: `mining/orchestrator.py:176` + `mining/discovery.py:34-35`  
**类型**: 功能静默失效

```python
# orchestrator.py: 传 pd.DataFrame
fv = compute_factor_values(expr, data)

# discovery.py: 需要 dict[str, pd.DataFrame]！
def compute_factor_values(expression: str, stock_data: dict[str, pd.DataFrame]) -> dict[str, pd.Series]:
    for symbol, df in stock_data.items():  # DataFrame.items() = 列名！
```

**问题**: `data` 是 `pd.DataFrame`，但函数需要 `dict[str, pd.DataFrame]`。`DataFrame.items()` 遍历列名而非股票，传给 `_eval_expression` 的是 `pd.Series` 而非 `pd.DataFrame`，AttributeError。异常被 `orchestrator.py:181` 的 `except Exception: logger.debug(...)` 静默捕获，IC 序列全为空。`dedup_by_correlation` 收到空 `ic_series_map`，每个因子都无需去重即放行。

**修复**: 将 `data` 转换为 `{symbol: DataFrame}` 格式后传入。

---

### BUG-NEW-34: 变异操作符 break 位置错误——大部分变异失效
**文件**: `mining/genetic.py:515-535`  
**类型**: GA 算法失效

```python
for uop in UNARY_OPS:             # ["log","sqrt","abs","rank","zscore","sign","neg","inv"]
    if uop in expr and random.random() < indpb:
        ...
        break                      # break 在 if 外面！
```

**问题**: `break` 与 `if` 同级缩进，在第一次循环迭代后无条件退出。仅检查 `"log"`，7 个一元操作从不被变异。同样问题存在于滚动运算（L522，仅检查 `"sma"`，12 个被忽略）、窗口选项（L529，仅检查 `3`，且 `"3"` 错误匹配 `"30"`）、二元运算（L538，仅检查 `"+"`，`"-"`/`"*"`/`"/"` 被忽略）。GA 变异机制名存实亡。

**修复**: 将 `break` 移到 `if` 块内。

---

### BUG-NEW-35: `robust_miner.py` Crossover 完全退化（仅为交换）
**文件**: `mining/robust_miner.py:321-326`  
**类型**: GA 退化

```python
def _crossover(self, ind1, ind2):
    expr1, expr2 = ind1[0], ind2[0]
    if random.random() < 0.7:
        return creator.Individual([expr2]), creator.Individual([expr1])
    return creator.Individual([expr1]), creator.Individual([expr2])
```

**问题**: "crossover" 仅为整个表达式交换（70%）或返回原样（30%）。无子树交叉，不能从父代各部分重组产生新表达式。与之对比 `GeneticMiner._crossover`（`genetic.py:495-508`）实现了正确的子树交叉。`RobustGeneticMiner` 的有性繁殖完全退化，种群探索严重受限。

**修复**: 实现子树交叉，识别子表达式进行有意义重组。

---

## ml/ — 1 个 P0

### BUG-NEW-36: `train_lightgbm.py` Walk-Forward CV 时间序列数据泄漏
**文件**: `ml/train_lightgbm.py:238-263`  
**类型**: 数据泄漏 / CV 指标虚高

```python
tscv = TimeSeriesSplit(n_splits=5)
for fold, (train_idx, val_idx) in enumerate(tscv.split(X_full)):
    X_tr = X_full[feature_cols].values[train_idx]
    y_tr = y_full.values[train_idx]
    X_va = X_full[feature_cols].values[val_idx]
    y_va = y_full.values[val_idx]
```

**问题**: `X_full` 是 `df.reset_index()`（多行/天，各股票一行）。`TimeSeriesSplit` 按**行索引**分割，而非按**日期**。某一天的部分股票进入训练集、同日其他股票进入验证集时，模型学到了当日截面模式并应用于同日验证集股票。CV IC 指标严重虚高。

**修复**: 按日期拆分：
```python
dates = df.index.get_level_values("date").unique().sort_values()
tscv = TimeSeriesSplit(n_splits=5)
for train_idx, val_idx in tscv.split(dates):
    train_dates = dates[train_idx]
    val_dates = dates[val_idx]
    X_tr = df[df.index.get_level_values("date").isin(train_dates)]
```

---

## timing_engine/ — 4 个 P0

### BUG-NEW-37: 回测前瞻偏差——信号 bar T 的 close 价入场
**文件**: `timing_engine/trading_simulator.py:98-114`  
**类型**: 前瞻偏差

```python
entry_price = bars[entry_idx]["close"]  # 信号 bar 的价格！
```

**问题**: 信号在 bar T 触发，但持仓在 bar T 的 close 入场（`bars[entry_idx]["close"]`）而非 T+1 的 open。经典前瞻偏差——实际交易中信号触发后才能下单，最快也是 T 日收盘价（T+0 尾盘），但回测假设在信号 bar 内已知最终 close 价。虚高夏普和胜率。

**修复**: 入场价应为 `bars[min(entry_idx + 1, len(bars) - 1)]["open"]`。

---

### BUG-NEW-38: K 线聚合午休边界 `start_time` 与 `bar_key` 解耦
**文件**: `timing_engine/bar_builder.py:128-153`  
**类型**: 数据损坏

```python
bar_start = _round_to_bar(mod, freq_min)   # 午休感知
bar_key = bar_start                         # 正确：13:00

current["start_time"] = tick.timestamp.replace(
    minute=(tick.timestamp.minute // freq_min) * freq_min,  # 简单取整，不含午休！
)
```

**问题**: `bar_key` 通过 `_round_to_bar` 正确处理午休（11:30-13:00 tick 归入 13:00 bar），但 `start_time` 直接对 tick 时间做简单取整。11:30:00 的 tick：`bar_key = 780 (13:00)`，`start_time = 11:30:00`。信号系统会认为该 K 线是上午数据，导致信号与 K 线错配。

**修复**: `start_time` 应从 `bar_key` 还原，而非对 tick.timestamp 取整。

---

### BUG-NEW-39: `pre_market` 扫描中 None 决策崩溃 OutputBus Handler
**文件**: `timing_engine/runner.py:521-533`  
**类型**: 运行时崩溃

```python
self._output.emit(OutputEvent(type="summary", extra={
    "decisions": {
        sym: sr.daily_decision  # ← 可能是 None！
        for sym, sr in results.items()
    },
}))
```

**问题**: `ScanResult.daily_decision` 可能为 None（当 daily_signals 为空时，`engine.py:316-318` 只在 `if signals:` 时设置）。`PrintHandler.__call__` 直接 `dec.direction` — `None.direction` → AttributeError。OutputBus 捕获但不提示，全量扫描结果静默丢失。

**修复**: emit 前过滤 None 或设默认 TradingDecision。

---

### BUG-NEW-40: `SignalAccumulator.feed` 锁定范围过窄，跨 symbol 状态不隔离
**文件**: `timing_engine/signal_accumulator.py:61-107`  
**类型**: 功能失效 / 内存泄漏

```python
def feed(self, symbol: str, new_signals: list[SignalResult]) -> list[SignalResult]:
    with self._lock:
        for key in list(self._ages.keys()):
            if key[0] == symbol:
                self._ages[key] += 1  # 只 ageing 当前 symbol
```

**问题**: `_ages` 和 `_signals` 是全局 dict（所有 symbol 共享）。`feed("A", ...)` 时只 ageing symbol A，symbol B 的信号永不过期，长期运行造成内存泄漏。

**修复**: 改为按 symbol 分割的 accumulator：`dict[str, dict]`。

---

## visualization/ — 1 个 P0

### BUG-NEW-41: `charts.py` 未设置 Agg 后端，无头环境崩溃
**文件**: `visualization/charts.py:5`  
**类型**: 运行时崩溃

```python
import matplotlib.pyplot as plt
```

**问题**: 整个 `visualization/` 模块从未调用 `matplotlib.use("Agg")`。在 Docker/CI/无头服务器上，matplotlib 默认使用交互式后端，抛出 `tkinter.TclError: no display name and no $DISPLAY environment variable`。所有图表生成函数均不可用。

**修复**: 在 `__init__.py` 或 `charts.py` 开头添加 `matplotlib.use("Agg")`。

---

## data_download/ — 2 个 P0

### BUG-NEW-42: `_rate_limit` 全局变量非线程安全
**文件**: `data_download/fetcher.py:63-76`  
**类型**: 功能失效

```python
_rate_lock = threading.Lock()
_rate_last: float = 0.0

def _rate_limit():
    global _rate_last
    with _rate_lock:
        now = time.time()
        wait = _RATE_INTERVAL - (now - _rate_last)
        _rate_last = now + max(wait, 0)  # 读-改-写 race！
    if wait > 0:
        time.sleep(wait)  # sleep 在锁外！
```

**问题**: `_rate_last` 的写入在锁内但 `time.sleep(wait)` 在锁外。两个线程可能同时测量不到对方的休眠。且 `_fetch_and_store_concurrent` 中每个 symbol 子线程和主线程 table-level 的 `ThreadPoolExecutor` 同时调用 `_rate_limit`，跨表频率限制互相干扰。

**修复**: 改为 per-worker 本地时间戳或 token bucket 算法。

### BUG-NEW-43: `_should_skip` 范围模式只检查最新分区，中间缺失日期永远不补
**文件**: `data_download/fetcher.py:160-163`  
**类型**: 数据丢失

```python
latest = self._manager.latest_partition_value(table_name)
if latest is not None and latest >= ctx.end_date_str:
    return True   # 错误！
return False
```

**问题**: 已有分区 `[2026-04-25, 2026-04-26, 2026-04-28]`，请求 `2026-04-20 ~ 2026-04-28`，`latest = "2026-04-28" >= "2026-04-28"` → skip → `2026-04-20 ~ 2026-04-24` 的数据永远缺失。影响 `_fetch_stock_daily`、`_fetch_stock_valuation`、`_fetch_index_daily` 等所有使用 `_should_skip` 的 handler。

**修复**: 检查范围内每个日期分区是否都存在。

---

## 汇总表

| 编号 | 严重 | 类型 | 文件 | 行号 |
|------|------|------|------|------|
| NEW-1 | **P0** | 数据损坏 | `core/ic_core.py` | 269-273 |
| NEW-2 | **P0** | 数据损坏 | `core/ic_core.py` | 25-43 |
| NEW-3 | **P0** | 数据损坏 | `core/utils.py` | 683 |
| NEW-4 | **P0** | 数据损坏 | `core/cache/store.py` | 578-591 |
| NEW-5 | **P0** | 功能失效 | `data/session_cache.py` | 543-546 |
| NEW-6 | **P0** | 运行时崩溃 | `data/storage.py` | 248-258 |
| NEW-7 | **P0** | 数据损坏 | `data/session_cache.py` | 500-503 |
| NEW-8 | **P0** | 功能失效 | `data/router.py` | 566-575 |
| NEW-9 | **P0** | 数据损坏 | `factors/volume.py` | 13-17 |
| NEW-10 | **P0** | 数据损坏 | `factors/momentum.py` | 216 |
| NEW-11 | **P0** | 数据损坏 | `factors/momentum.py` | 553-558 |
| NEW-12 | **P0** | 数据损坏 | `factors/macro_beta.py` | 261-278 |
| NEW-13 | **P0** | 数据损坏 | `factors/commercial_bridge.py` | 582 |
| NEW-14 | **P0** | 数据损坏 | `factors/pipeline.py` | 247-249 |
| NEW-15 | **P0** | 数据损坏 | `factors/expression/compute.py` | 46 |
| NEW-16 | **P0** | 数据丢失 | `factors/qlib_factors.py` | 177 |
| NEW-17 | **P0** | 功能异常 | `factors/macro.py` | 416-441 |
| NEW-18 | **P0** | 潜在错误 | `factors/barra.py` | 811-882 |
| NEW-19 | **P0** | 结果错误 | `backtesting/optimization.py` | 114 |
| NEW-20 | **P0** | 指标污染 | `backtesting/engine.py` | 399-401 |
| NEW-21 | **P0** | 数值偏差16× | `backtesting/market_impact.py` | 14-18 |
| NEW-22 | **P0** | 运行时崩溃 | `evaluation/overfitting.py` | 521-536 |
| NEW-23 | **P0** | 结果错误 | `evaluation/fdr.py` | 309-314 |
| NEW-24 | **P0** | 数据损坏 | `factor_compute/computer.py` | 1031-1067 |
| NEW-25 | **P0** | 结果错误 | `evaluation/evaluation_backtest_bridge.py` | 67-68 |
| NEW-26 | **P0** | 系统性损坏 | `indicators/indicators.py` | 53 |
| NEW-27 | **P0** | 数据损坏 | `indicators/indicators.py` | 343 |
| NEW-28 | **P0** | 信号错误 | `indicators/indicators.py` | 188-211 |
| NEW-29 | **P0** | 前瞻偏差 | `signals/hedging.py` | 57 |
| NEW-30 | **P0** | 前瞻偏差 | `signals/divergence.py` | 41,45 |
| NEW-31 | **P0** | 运行时崩溃 | `signals/volume_signals.py` | 754-756 |
| NEW-32 | **P0** | 信号错误 | `signals/candlestick.py` | 518 |
| NEW-33 | **P0** | 功能失效 | `mining/orchestrator.py` | 176 |
| NEW-34 | **P0** | GA 失效 | `mining/genetic.py` | 515-535 |
| NEW-35 | **P0** | GA 退化 | `mining/robust_miner.py` | 321-326 |
| NEW-36 | **P0** | 数据泄漏 | `ml/train_lightgbm.py` | 238-263 |
| NEW-37 | **P0** | 前瞻偏差 | `timing_engine/trading_simulator.py` | 98-114 |
| NEW-38 | **P0** | 数据损坏 | `timing_engine/bar_builder.py` | 128-153 |
| NEW-39 | **P0** | 运行时崩溃 | `timing_engine/runner.py` | 521-533 |
| NEW-40 | **P0** | 功能失效 | `timing_engine/signal_accumulator.py` | 61-107 |
| NEW-41 | **P0** | 运行时崩溃 | `visualization/charts.py` | 5 |
| NEW-42 | **P0** | 功能失效 | `data_download/fetcher.py` | 63-76 |
| NEW-43 | **P0** | 数据丢失 | `data_download/fetcher.py` | 160-163 |

**总计**: 43 个新 P0 BUG

---

## 按模块分布

| 模块 | P0 数 | 最严重的 Bug |
|------|-------|-------------|
| `core/` | 4 | multi_period_ic 忽略 period |
| `data/` | 4 | TTM 求和覆盖所有列 |
| `factors/` | 10 | 因子语义反转 × 3 + 成交量冒充成交额 |
| `backtesting/` | 3 | 换手率系数缺失 2× |
| `evaluation/` | 3 | OOS t-stat 仅2样本点 |
| `factor_compute/` | 1 | HFQ ATR 未去重错位 |
| `indicators/` | 3 | EMA adjust=True 系统性错误 |
| `signals/` | 4 | 前瞻偏差 × 2 |
| `mining/` | 3 | 变异 break 位置错误 |
| `ml/` | 1 | CV 时间序列泄漏 |
| `timing_engine/` | 4 | 回测前瞻偏差 |
| `visualization/` | 1 | 无 Agg 后端 |
| `data_download/` | 2 | 范围模式中央日期不补 |

---

## 优先修复建议

### 第1优先（影响范围最大）

| 优先级 | Bug | 原因 |
|--------|-----|------|
| **P0-1** | NEW-26: `ema(adjust=True)` | 影响 MACD/KDJ/ATR/ADX/TRIX 等全部技术指标，全库级别系统性错误 |
| **P0-2** | NEW-10/11: 因子排名方向反转 | 2 个排名因子语义完全反转，策略信号错误 |
| **P0-3** | NEW-9: 成交量冒充成交额 | 5 个成交额因子数据错误 |
| **P0-4** | NEW-37: 回测前瞻偏差 | 虚高夏普和胜率，误导策略评估 |
| **P0-5** | NEW-36: ML CV 数据泄漏 | 模型评估指标虚高，选出的模型实际无效 |

### 第2优先（数据正确性）

| 优先级 | Bug | 原因 |
|--------|-----|------|
| **P0-6** | NEW-1/2: IC 计算错误 | 多周期IC和时区对齐错误影响因子评估 |
| **P0-7** | NEW-23: OOS t-stat | FDR 显著性判断完全不可信 |
| **P0-8** | NEW-19/20/21: 回测结果错误 | 换手率/佣金/冲击成本影响回测准确性 |
| **P0-9** | NEW-43: 数据下载中间日期不补 | 数据永久缺失 |

### 第3优先（崩溃阻断）

| 优先级 | Bug | 原因 |
|--------|-----|------|
| **P0-10** | NEW-22/31/39: 运行时崩溃 | 某些输入条件直接崩溃 |
| **P0-11** | NEW-41: 无头环境崩溃 | 所有服务器端图表不可用 |
| **P0-12** | NEW-33/34/35: GA 算法失效 | 因子挖掘功能严重退化 |

---

## 第2轮：跨维度系统性审查（10个子Agent × 10个维度）

**审查时间**: 2026-05-14  
**审查维度**: 安全 + 类型 + 并发 + 适配器深度 + 时区/编码/精度 + 序列化 + 跨模块契约 + 测试质量  
**子 Agent 数**: 10 并发  
**新增 P0 BUG**: 50 个  
**三报告合计**: 49 (CLI层) + 43 (模块第1轮) + 50 (维度第2轮) = **142 个 BUG**

---

## 安全审计 — 5 个 P0（任意代码执行）

### BUG-SEC-1: `_eval_expr` eval() 沙箱逃逸 → 任意代码执行
**文件**: `cli_commands/research.py:730-758`  
**类型**: RCE（严重）

```python
r = eval(e, {"__builtins__": {}}, local)
```

**问题**: `eval()` 仅设 `{"__builtins__": {}}`，无 AST 白名单。已验证 `().__class__.__bases__[0].__subclasses__()[120].load_module('os').system('cmd')` 成功逃逸。入口：`analysis-v2 research champions-backtest` 从 JSON 读表达式。

**修复**: 添加 AST 白名单（禁止 ast.Attribute/ast.Call）。

---

### BUG-SEC-2: `_eval_expression` eval() 沙箱逃逸 → 任意代码执行
**文件**: `mining/discovery.py:57-75`  
**类型**: RCE（严重）

```python
return eval(expr, {"__builtins__": {}}, safe_builtins)  # noqa: S307
```

**问题**: 同 SEC-1。`# noqa: S307` 掩盖告警。

**修复**: 添加 AST 白名单。

---

### BUG-SEC-3: `_compute_expr` eval() 沙箱逃逸 → 任意代码执行
**文件**: `mining/genetic.py:263-297`  
**类型**: RCE（严重）

**问题**: GA 表达式求值器无 AST 验证。

**修复**: 添加 AST 白名单。

---

### BUG-SEC-4: `_compute_expr` eval() 沙箱逃逸 → 任意代码执行
**文件**: `mining/robust_miner.py:194-209`  
**类型**: RCE（严重）

**问题**: Robust Miner 表达式求值器无 AST 验证。

**修复**: 添加 AST 白名单。

---

### BUG-SEC-5: `pickle.load` 反序列化 RCE
**文件**: `ml/factor_combo.py:34-45`  
**类型**: 反序列化 RCE

```python
data = pickle.load(open(data_path, "rb"))
```

**问题**: 路径验证可被绕过（`/tmp/fake_composite_data.pkl` 含 "composite_data" 字符串即通过）。提供恶意 pickle 文件即可 RCE。

**修复**: `pathlib.Path(data_path).resolve()` 限制项目目录内。

---

## 类型安全审计 — 3 个 P0

### BUG-TYP-1: `FactorResult.__post_init__` 对 `data=None` 无防御
**文件**: `factors/api/result.py:39`  
**类型**: 运行时崩溃

```python
for factor_name, factor_data in self.data.items():  # data=None → crash
```

**问题**: `data=None` 传入 dataclass 时 `self.data.items()` AttributeError。

**修复**: `self.data = self.data or {}`。

---

### BUG-TYP-2: `QuantileSignalGenerator.generate` 声明 2-tuple 返回 4-tuple
**文件**: `backtesting/types.py:90-115`  
**类型**: 协议违反

```python
def generate(self) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    return long_entries, long_exits, short_entries, short_exits  # 4个
```

**问题**: SignalGenerator Protocol 要求 4-tuple，实现声明 2-tuple。新实现会信任错误标注。

**修复**: 返回类型与 Protocol 一致。

---

### BUG-TYP-3: 返回 `-> dict` 但实际返回 `None`
**文件**: `ml/v2/research/stable_strategy_search.py:256,266,285`  
**类型**: 潜在 TypeError

```python
def test_strategy_by_period(...) -> dict:
    ...
    return None  # 异常路径
```

**问题**: 调用者不做 None 检查直接 `result["period"]` → TypeError。

**修复**: 返回类型改为 `dict | None`。

---

## 并发安全审计 — 3 个 P0

### BUG-CON-1: `ChampionRegistry` 并发读写 → RuntimeError 进程崩溃
**文件**: `mining/champion_registry.py:140-147`  
**类型**: 并发崩溃

```python
def list_all(self) -> list[ChampionFactor]:
    return list(self._champions.values())  # 不持有 _lock！
```

**问题**: 读方法未持有锁，并发 register() 插入新 key → `RuntimeError: dictionary changed size during iteration`。**确定必现**。

**修复**: 读方法也需持有 `_lock`。

---

### BUG-CON-2: `router.py` health counter 无锁并发 → RuntimeError
**文件**: `data/router.py:499-526`  
**类型**: 并发崩溃

**问题**: `_PRIMARY_SUCCESS_COUNTS` 从多线程写入无锁，`_trim_primary_health_counters` 遍历 dict 时并发插入 → RuntimeError。

**修复**: 添加模块级锁。

---

### BUG-CON-3: 信号处理函数非 async-signal-safe → 死锁
**文件**: `data_download/cli.py:99-104`  
**类型**: 死锁

```python
def _shutdown(signum, frame):
    logging.warning("Received signal %d", signum)  # 获取 logging 锁！
```

**问题**: SIGTERM 在 main 线程持有 logging 锁时到达 → 死锁，进程无法关闭。

**修复**: 信号 handler 只设标志 + `os.write()` 到自管道。

---

## 数据适配器深度审查 — 14 个 P0

### BUG-ADP-1: TuShare `amount` 单位翻倍（pro_bar 路径）
**文件**: `data/tushare_adapter.py:183-184`  
**类型**: 数据损坏

```python
df["amount"] = df["amount"] * 1000
```

**问题**: `pro_bar()` amount 单位已是**元**，`daily()` 才是千元。两路汇聚到同一代码强制 `*1000`，导致 pro_bar 路径成交额膨胀 1000 倍。

**修复**: 区分路径，只对 daily 做 `*1000`。

---

### BUG-ADP-2: TuShare `XSHG` 前缀错误映射到 `.SZ`
**文件**: `data/tushare_adapter.py:62-86`  
**类型**: 数据损坏

```python
code = parts[1] if parts[1].isdigit() else parts[0]
if code.startswith("0") or code.startswith("3"):
    return f"{code}.SZ"  # 000300.XSHG → 000300.SZ 错误！
```

**问题**: `"000300.XSHG"` → `code="000300"` → `".SZ"`。**所有 XSHG 前缀指数和股票都被映射到深市**。

**修复**: else 分支判断 `suffix == "XSHG"` 返回 `.SH`。

---

### BUG-ADP-3: AKShare volume 单位错误（手而非股）
**文件**: `data/akshare_adapter.py:424-441`  
**类型**: 数据损坏

```python
df = df.rename(columns={"amount": "volume"})  # 腾讯API的"amount"=volume(手)
```

**问题**: volume 列保持为**手**（1手=100股），未被转为股。影响所有用到 volume 的下游因子。

**修复**: `df["volume"] = df["volume"] * 100`。

---

### BUG-ADP-4: EastMoney 缓存键缺失 start_date 和 adjust
**文件**: `data/eastmoney_adapter.py:347-349`  
**类型**: 数据损坏

```python
cache_key = f"{symbol}:{end_date}:{count}"
```

**问题**: 缓存键不包含 start_date 和 adjust。不同日期范围或复权类型的请求返回错误缓存数据。

**修复**: 缓存键改为 `f"{symbol}:{start_date}:{end_date}:{count}:{adjust}"`。

---

### BUG-ADP-5: EFinance 复权参数名错误，adjust 完全无效
**文件**: `data/efinance_adapter.py:97`  
**类型**: 功能失效

```python
df = efinance.stock.get_quote_history(ak_symbol, klt_type=int(qfq_map.get(adjust, "1")))
```

**问题**: 复权参数名是 `fqt` 而非 `klt_type`。adjust 参数完全无效，始终返回不复权数据。

**修复**: 改为 `fqt=int(qfq_map.get(adjust, "1"))`。

---

### BUG-ADP-6: JoinQuantCLI batch 永远返回空
**文件**: `data/joinquant_cli_adapter.py:222-228`  
**类型**: 功能失效

```python
outputs = {}
for s in symbol:
    outputs[s] = pd.DataFrame()  # 忽略 result！
```

**问题**: 即使 CLI 成功，也忽略实际数据，返回全空 DataFrame。

**修复**: 解析 result 实际数据。

---

### BUG-ADP-7: jk2bt `adjust="none"` 静默改为 qfq
**文件**: `data/jk2bt_data_adapter.py:89-91`  
**类型**: 数据损坏

```python
if adjust == "none":
    effective_adjust = "qfq"
```

**问题**: 不复权请求被静默改为前复权。

**修复**: 删除此覆盖逻辑。

---

### BUG-ADP-8: TickFlow `get_valuation` 返回财务指标
**文件**: `data/tickflow_adapter.py:496-537`  
**类型**: 数据损坏

**问题**: 调用 `financials.metrics()` 返回 ROE/EPS 等财务指标。契约要求 `pe_ratio`, `pb_ratio`, `market_cap`。下游取值全是 NaN。

**修复**: 调用正确的估值接口。

---

### BUG-ADP-9: Lixinger `get_financial_batch` 硬编码 `date: "latest"`
**文件**: `data/lixinger_adapter.py:711`  
**类型**: 数据损坏

```python
params = {"date": "latest"}
```

**问题**: 忽略 `period` 参数，始终返回最新一期。**无法获取历史财务报表**。

**修复**: 根据 period 生成 startDate/endDate。

---

### BUG-ADP-10: Lixinger UTC 时区移位导致日期回拨 8 小时
**文件**: `data/lixinger_adapter.py:279`  
**类型**: 数据损坏

```python
df[date_col] = pd.to_datetime(df[date_col], utc=True).dt.tz_localize(None)
```

**问题**: 先转 UTC（+0）再剥时区，中国日期（UTC+8）回拨 8 小时变为前一天。

**修复**: 去掉 `utc=True`。

---

### BUG-ADP-11: BaoStock `get_trading_calendar` 返回错误类型
**文件**: `data/baostock_adapter.py:825`  
**类型**: 运行时崩溃

```python
def get_trading_calendar(...) -> pd.DatetimeIndex:
    if not self._ensure_connected():
        return pd.DataFrame()  # 错误类型！
```

**问题**: 标注返回 DatetimeIndex 但返回 DataFrame。

**修复**: `return pd.DatetimeIndex([])`。

---

### BUG-ADP-12: THSQuant list 分支返回空字典
**文件**: `data/thsquant_adapter.py:333-334`  
**类型**: 运行时崩溃

```python
if isinstance(symbol, list):
    return {}  # 应为 dict[str, pd.DataFrame]
```

**问题**: 调用方 `result["600001"]` KeyError。

**修复**: `return {s: pd.DataFrame() for s in symbol}`。

---

### BUG-ADP-13: Baostock `get_valuation` 使用行情接口
**文件**: `data/baostock_adapter.py:253-260`  
**类型**: 数据损坏

**问题**: 调用 `query_history_k_data_plus`（日线行情接口）获取 PE/PS，字段不匹配导致列名错乱。

**修复**: 使用专门的估值 API。

---

### BUG-ADP-14: JoinQuant `adjust="none"` 传入无效参数
**文件**: `data/joinquant_adapter.py:198,280`  
**类型**: 运行时崩溃

```python
return {"qfq": "pre", "hfq": "post", "none": "none"}.get(adjust, "pre")
# fq="none" API 不支持！
```

**问题**: JoinQuant 不支持 `fq="none"`，合法值只有 "pre"/"post"/None。

**修复**: `"none": None` 并跳过 fq 参数。

---

## 时区/编码/精度审计 — 4 个 P0

### BUG-TZC-1: PIT `_normalize_timezone` 假设裸时间戳为 UTC
**文件**: `evaluation/pit.py:115`  
**类型**: 时区错误

```python
df[col] = df[col].dt.tz_localize("UTC")  # A股应为 Asia/Shanghai
```

**问题**: 上海时间被注册为 UTC，数据比实际早 8 小时。对着眼时数据管道的防止未来函数逻辑产生破坏性影响。

**修复**: `tz_localize("Asia/Shanghai")`。

---

### BUG-TZC-2: evaluation 数据对齐器使用美股日历 (XNYS)
**文件**: `evaluation/alignment.py:126,452-492`  
**类型**: 时区错误

```python
DEFAULT_FREQUENCY_CONFIGS = {
    "equity_prices": FrequencyConfig(calendar="XNYS", timezone="America/New_York"),
```

**问题**: A 股数据根据美国节假日（感恩节、圣诞节）对齐，而非中国节假日（春节、国庆）。日期移位导致数据缺失/错误。

**修复**: A 股数据源改为 `calendar="XSHG"`, `timezone="Asia/Shanghai"`。

---

### BUG-TZC-3: `core/symbols.py` 打开文件未指定 UTF-8
**文件**: `core/symbols.py:33,92`  
**类型**: 编码崩溃

```python
with open(sym_file) as f:  # 无 encoding
```

**问题**: `all_symbols.txt` 含中文股票名称。Windows 系统默认 GBK 编码会 UnicodeDecodeError。

**修复**: `encoding="utf-8"`。

---

### BUG-TZC-4: `ALL_SYMBOLS_FILE` 多处读取未指定编码
**文件**: 以下文件中的 `open()`/`.read_text()` 均未指定 `encoding="utf-8"`：

| 文件 | 行号 |
|------|------|
| `factor_compute/complete_financial.py` | 458, 749 |
| `cli_commands/data.py` | 777, 929 |
| `data_download/downloader.py` | 32 |
| `data_download/fetcher.py` | 174, 2177, 2679, 2692 |
| `factor_compute/cli/_meta_cmds.py` | 521 |
| `evaluation/cap_stratification.py` | 375, 391 |

**问题**: 涉及中文股票代码的文件在非 UTF-8 系统上崩溃。

**修复**: 统一添加 `encoding="utf-8"`。

---

### BUG-TZC-5: Qlib 导出使用 float32 导致成交额精度严重下降
**文件**: `indicators/qlib.py:126`  
**类型**: 精度丢失

```python
arr = g[field].to_numpy(dtype="float32")
```

**问题**: Float32 约 7 位有效数字。成交额可达 100 亿，float32 在 1e10 处精度 ~1024，即 100亿与100,000,01024 无法区分。影响所有基于成交额的因子。

**修复**: amount/volume 字段改为 `float64`。

---

### BUG-TZC-6: ST 股票涨跌幅限制未处理（固定 10%）
**文件**: `backtesting/execution.py:14,17-27`  
**类型**: 回测结果错误

```python
def identify_stock_type(codes):
    ...
    return DEFAULT_PRICE_LIMIT_PCT  # 10%，ST 也得到 10%（应为 5%）
```

**问题**: ST/*ST 股票涨跌幅 ±5% 但代码赋予 ±10%。`ST_PRICE_LIMIT_PCT = 0.05` 已定义但从未使用。ST 股票涨停不会被检测到，导致虚假成交。

**修复**: 添加 ST/*ST 检测逻辑。

---

### BUG-TZC-7: 20+ 文件 `open()` 未指定 UTF-8（Windows 兼容性）
**文件**: 包括但不限于：

| 文件 | 行号 |
|------|------|
| `evaluation/full_compare.py` | 395 |
| `evaluation/cli/reporter.py` | 134, 285 |
| `ml/v2/live/predictor.py` | 62 |
| `ml/v3/*` 多处 | 多处 |
| `ml/v4/*` 多处 | 多处 |
| `timing_engine/engine.py` | 98 |
| `timing_engine/golden_config.py` | 42, 142 |
| `core/cache/store.py` | 431, 492, 763, 773 |

**问题**: 这些文件操作含中文的 JSON/HTML/MD 文件。Windows 默认 GBK 编码导致 UnicodeDecodeError。

**修复**: 统一添加 `encoding="utf-8"`。

---

## 序列化审计 — 6 个 P0

### BUG-SER-1: `BacktestResult.save()` `json.dumps` 缺少 `default=str`
**文件**: `core/types.py:797`  
**类型**: 数据丢失

```python
json.dumps(self.to_dict(), indent=2, ensure_ascii=False)
```

**问题**: 回测结果含 numpy 标量（np.float64/int64），`json.dumps` 默认无法序列化。整个保存操作静默失败，结果永久丢失。

**修复**: 添加 `default=str`。

---

### BUG-SER-2: `cli_commands/backtest.py` 中 7 处 `json.dumps` 缺少 `default=str`
**文件**: `cli_commands/backtest.py:203, 317, 645, 691, 820, 841, 865`  
**类型**: 数据丢失

**问题**: 与 SER-1 相同模式。CLI 打印 JSON 输出时因 numpy 标量崩溃。

**修复**: 全部添加 `default=str`。

---

### BUG-SER-3: pipeline 任务 spec 序列化缺少 `default=str`
**文件**: `pipeline/_store.py:105`  
**类型**: 流水线崩溃

```python
json.dumps(spec, ensure_ascii=False, indent=2)
```

**问题**: 任务 spec 含非 JSON 原生类型（datetime/numpy）时崩溃，任务处于"已提交但未运行"状态。

**修复**: 添加 `default=str`。

---

### BUG-SER-4: 验证报告持久化缺少 `default=str`
**文件**: `evaluation/data_quality/verify.py:312`  
**类型**: 数据丢失

**问题**: `json.dump(result, ...)` 含 np.float64 时整个文件写入失败。

**修复**: 添加 `default=str`。

---

### BUG-SER-5: DuckDB `union_by_name=true` 静默强制类型转换
**文件**: `core/cache/store.py:719`  
**类型**: 数据损坏

```python
sql = f"SELECT * FROM read_parquet([{paths_str}], union_by_name=true)"
```

**问题**: 跨日期因子类型不一致时（如 `INT64` → `FLOAT64` 因 NaN），DuckDB 静默将所有行强制转换为 `FLOAT64`。下游消费者预期 int64 却收到 float64。

**修复**: 写入时记录 schema + 读取时类型检查。

---

### BUG-SER-6: `merge_and_write` merge 导致 int64 → float64 提升
**文件**: `core/cache/store.py:342`  
**类型**: 数据损坏

```python
merged = old_df.merge(new_data, on=on, how="outer")
```

**问题**: outer merge 引入 NaN 行，int64 列提升为 float64。写入 parquet 后永久存储为 float64。

**修复**: merge 后显式还原预期 int 列类型。

---

## 跨模块数据契约审计 — 4 个 P0

### BUG-CTR-1: 多输出因子在 `FactorResult` 输出格式中被静默丢弃
**文件**: `factors/api/cached.py:509-527` → `factors/api/result.py:79-141`  
**类型**: 数据丢失

**问题**: CachedFactorAPI 对多输出因子（macd/kdj/boll/adx）以子列名（`macd_dif`）为 key 存入 data dict，但 `FactorResult.factors` 保留父级名（`macd`）。`to_wide()`, `to_long()`, `to_panel()` 用父级名去 data dict 中 get → 全部返回 None。所有多输出因子在三类输出中**被静默丢弃**。

**示例**: `api.get_factors(factors=["macd"]).to_long()` → 空 DataFrame。

**修复**: 将子列名注册到 `FactorResult.factors`，或在输出方法中增加子列检测。

---

### BUG-CTR-2: `FactorBase.compute_batch` 对多输出因子返回错误列名
**文件**: `factors/base.py:258-274` → `factors/pipeline.py:161-167`  
**类型**: 列名损坏

```python
df.columns = [f"{col_name}_{c}" for c in df.columns]
# macd_dif + 000001.SZ → "macd_dif_000001.SZ"（应为 "000001.SZ"）
```

**问题**: 多输出因子（如 MACDFactor）的 `compute()` 返回多列 DataFrame，`compute_batch()` 默认添加前缀后拼接成 `"macd_dif_000001.SZ"`。下游期望列名是 symbol。回测无法对齐。

**修复**: 多输出因子应返回 MultiIndex 列名或拆分为 dict。

---

### BUG-CTR-3: `store.read(date, "factors")` 遗漏分流文件中的因子
**文件**: `core/cache/store.py:551-592` ↔ `factor_compute/runner.py:386-420`  
**类型**: 数据丢失

**问题**: `FACTOR_CATEGORY_FILE_MAP` 将因子写入多个 parquet 文件（factors.parquet / qlib.parquet / other.parquet），但所有 evaluation 模块都用 `store.read(date, "factors")` 只读 `factors.parquet`。分流文件中的因子完全不可见。

**影响**: `factor_quality.py`, `ic_stability.py`, `full_compare.py`, `audit.py` 评估报告遗漏数据。

**修复**: evaluation 层使用 `store.read_multi(date)` 读取所有分流文件。

---

### BUG-CTR-4: `ic_stability.py` 读取不存在的 `returns` 列
**文件**: `evaluation/ic_stability.py:455-459`  
**类型**: 功能失效

```python
if "returns" in df.columns:  # 此列从未写入！
    rets = df["returns"].dropna()  # KeyError，被 except 静默吞掉
```

**问题**: `ic_stability.py` 期望因子 parquet 中有 `"returns"` 列，但 `runner.py` 写入的数据不含此列。所有 IC 稳定性检查都因 KeyError 被 `except Exception` 静默吞掉。

**修复**: 在 factor parquet 中添加 returns 列，或让 ic_stability 从行情自行计算。

---

## 测试代码审计 — 5 个 P0

### BUG-TST-1: `test_factor_compute_logic.py` 全部 10 个测试无断言，始终通过
**文件**: `tests/test_factor_compute_logic.py:27-418`  
**类型**: 虚假通过

```python
def test_batch_factor_coverage():
    ...
    if missing:
        logger.warning(f"检测到 {len(missing)} 个缺失")  # 只打日志！
    return {"status": "ok" if len(missing) == 0 else "warning"}
```

**问题**: 10 个 `def test_*` 均使用 `return {"status": "warning"}` 而非 `assert`/`pytest.fail()`。Pytest 只检查异常，不检查返回值。即使检测到缺失因子/硬编码日期等真实 BUG，pytest 仍判为通过。

**修复**: 所有警告替换为 `pytest.fail(reason)`。

---

### BUG-TST-2: `test_raw_formatter(ds)` — fixture `ds` 未定义，pytest 收集崩溃
**文件**: `tests/test_factor_compute_full.py:77`  
**类型**: 运行时崩溃

```python
def test_raw_formatter(ds):  # ds 未在任何 conftest 定义！
```

**问题**: 参数 `ds` 未定义 fixture。`pytest test_factor_compute_full.py` → `fixture 'ds' not found`。仅能通过 `run_all_tests(ds)` 手动调用运行。

**修复**: 移除 `ds` 参数（函数体内未使用）。

---

### BUG-TST-3: `MagicMock()` 无 `autospec`，掩盖 6 个信号方向一致性测试
**文件**: `tests/test_signals_direction_consistency.py:49,88,119,148,174,207`  
**类型**: 虚假通过

```python
mock_ds = MagicMock()
mock_ds.get_stock_daily.return_value = df
```

**问题**: `MagicMock()` 无 `autospec=True`，任意属性/方法拼写错误都会静默返回 MagicMock 而非 AttributeError。若信号代码中调用了 `get_stock_dailey()`（拼写错误），mock 不会报错。同时 mock 返回随机 OHLCV 数据，测试验证的是"随机数据下信号 A 和 B 一致"而非真实行为。

**修复**: 使用 `MagicMock(spec=AbstractDataSource)`。

---

### BUG-TST-4: 并发测试始终通过，无法检测竞态条件
**文件**: `tests/test_concurrency_issues.py:64-93`  
**类型**: 虚假通过

```python
def access_cache(symbol_num):
    ...
    if cache_key in _QLIB_FACTOR_CACHE:
        _ = _QLIB_FACTOR_CACHE[cache_key]
    else:
        _QLIB_FACTOR_CACHE[cache_key] = ...
except (KeyError, RuntimeError, ValueError) as e:
    errors.append(str(e))

assert len(errors) == 0  # 始终通过！
```

**问题**: 测试使用"检查后执行"模式，但 CPython 中 `dict[key]=value` 覆盖已有键**不抛异常**。测试仅捕获 KeyError/RuntimeError/ValueError，不在覆盖写入期间抛出。因此 `assert len(errors) == 0` **始终通过**。测试声称验证竞态条件但实际只验证"不抛异常"。

**修复**: 使用共享计数器检测覆盖写入，或使用 `threading.Barrier` 同步。

---

### BUG-TST-5: `assertEquals(0, val)` 无法区分 int 0 和 bool False
**文件**: `tests/test_indicators.py:279`  
**类型**: 虚假通过

```python
assert result.iloc[2] == False   # False == 0 is True！
assert result.iloc[3] == True    # True == 1 is True！
```

**问题**: Python 中 `False == 0` 为 True。若 `cross_up()` 因 BUG 返回 `int(0)` 而非 `bool(False)`，断言静默通过。无法区分 int 0/1 和 bool False/True。

**修复**: 使用 `assert result.iloc[2] is False`（身份比较）。

---

## 第2轮汇总表

| 编号 | 严重 | 类型 | 文件 | 行号 |
|------|------|------|------|------|
| SEC-1 | **P0** | RCE | `cli_commands/research.py` | 730-758 |
| SEC-2 | **P0** | RCE | `mining/discovery.py` | 57-75 |
| SEC-3 | **P0** | RCE | `mining/genetic.py` | 263-297 |
| SEC-4 | **P0** | RCE | `mining/robust_miner.py` | 194-209 |
| SEC-5 | **P0** | RCE | `ml/factor_combo.py` | 34-45 |
| TYP-1 | **P0** | 运行时崩溃 | `factors/api/result.py` | 39 |
| TYP-2 | **P0** | 协议违反 | `backtesting/types.py` | 90-115 |
| TYP-3 | **P0** | 潜在崩溃 | `ml/v2/research/stable_strategy_search.py` | 256,266,285 |
| CON-1 | **P0** | 并发崩溃 | `mining/champion_registry.py` | 140-147 |
| CON-2 | **P0** | 并发崩溃 | `data/router.py` | 499-526 |
| CON-3 | **P0** | 死锁 | `data_download/cli.py` | 99-104 |
| ADP-1 | **P0** | 数据损坏 | `data/tushare_adapter.py` | 183-184 |
| ADP-2 | **P0** | 数据损坏 | `data/tushare_adapter.py` | 62-86 |
| ADP-3 | **P0** | 数据损坏 | `data/akshare_adapter.py` | 424-441 |
| ADP-4 | **P0** | 数据损坏 | `data/eastmoney_adapter.py` | 347-349 |
| ADP-5 | **P0** | 功能失效 | `data/efinance_adapter.py` | 97 |
| ADP-6 | **P0** | 功能失效 | `data/joinquant_cli_adapter.py` | 222-228 |
| ADP-7 | **P0** | 数据损坏 | `data/jk2bt_data_adapter.py` | 89-91 |
| ADP-8 | **P0** | 数据损坏 | `data/tickflow_adapter.py` | 496-537 |
| ADP-9 | **P0** | 数据损坏 | `data/lixinger_adapter.py` | 711 |
| ADP-10 | **P0** | 数据损坏 | `data/lixinger_adapter.py` | 279 |
| ADP-11 | **P0** | 运行时崩溃 | `data/baostock_adapter.py` | 825 |
| ADP-12 | **P0** | 运行时崩溃 | `data/thsquant_adapter.py` | 333-334 |
| ADP-13 | **P0** | 数据损坏 | `data/baostock_adapter.py` | 253-260 |
| ADP-14 | **P0** | 运行时崩溃 | `data/joinquant_adapter.py` | 198,280 |
| TZC-1 | **P0** | 时区错误 | `evaluation/pit.py` | 115 |
| TZC-2 | **P0** | 时区错误 | `evaluation/alignment.py` | 126,452-492 |
| TZC-3 | **P0** | 编码崩溃 | `core/symbols.py` | 33,92 |
| TZC-4 | **P0** | 编码崩溃 | 多处 | 多处 |
| TZC-5 | **P0** | 精度丢失 | `indicators/qlib.py` | 126 |
| TZC-6 | **P0** | 结果错误 | `backtesting/execution.py` | 14,17-27 |
| TZC-7 | **P0** | 编码崩溃 | 20+ 文件 | 多处 |
| SER-1 | **P0** | 数据丢失 | `core/types.py` | 797 |
| SER-2 | **P0** | 数据丢失 | `cli_commands/backtest.py` | 7 处 |
| SER-3 | **P0** | 流水线崩溃 | `pipeline/_store.py` | 105 |
| SER-4 | **P0** | 数据丢失 | `evaluation/data_quality/verify.py` | 312 |
| SER-5 | **P0** | 数据损坏 | `core/cache/store.py` | 719 |
| SER-6 | **P0** | 数据损坏 | `core/cache/store.py` | 342 |
| CTR-1 | **P0** | 数据丢失 | `cached.py` ↔ `result.py` | 509-527 ↔ 79-141 |
| CTR-2 | **P0** | 列名损坏 | `base.py` ↔ `pipeline.py` | 258-274 ↔ 161-167 |
| CTR-3 | **P0** | 数据丢失 | `store.py` ↔ `runner.py` | 551-592 ↔ 386-420 |
| CTR-4 | **P0** | 功能失效 | `evaluation/ic_stability.py` | 455-459 |
| TST-1 | **P0** | 虚假通过 | `tests/test_factor_compute_logic.py` | 27-418 |
| TST-2 | **P0** | 运行时崩溃 | `tests/test_factor_compute_full.py` | 77 |
| TST-3 | **P0** | 虚假通过 | `tests/test_signals_direction_consistency.py` | 6 处 |
| TST-4 | **P0** | 虚假通过 | `tests/test_concurrency_issues.py` | 64-93 |
| TST-5 | **P0** | 虚假通过 | `tests/test_indicators.py` | 279 |

**第2轮总计**: 50 个新 P0 BUG

---

## 按维度分布

| 维度 | P0 数 | 最严重的 Bug |
|------|-------|-------------|
| 安全 | 5 | 4 处 eval() RCE + pickle RCE |
| 类型 | 3 | data=None 运行时崩溃 |
| 并发 | 3 | 2 处 RuntimeError 必崩 + 信号死锁 |
| 适配器 | 14 | amount 膨胀 1000x / XSHG→SZ |
| 时区/编码 | 7 | 美股日历对齐 A 股 / ST 涨跌停 |
| 序列化 | 6 | json 无 default=str 导致数据丢失 |
| 跨模块 | 4 | 多输出因子静默丢弃 |
| 测试 | 5 | 10 个测试始终通过（检测不到任何 BUG） |

---

## 三报告合并统计

| 报告 | 适用范围 | P0 |
|------|---------|----|
| bug_report_cli_layer.md | cli_commands/ + pipeline/ | 3 |
| bug_report_new_layers_p0.md | 13 个模块第1轮 | 43 |
| bug_report_new_layers_p0_round2.md | 10 个跨维度第2轮 | 50 |
| **合计** | 全代码库 | **96** |
