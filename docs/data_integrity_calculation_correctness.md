# 数据完整性与计算正确性审计报告

本文档从**数据完整性、因子计算正确性、未来信息偏差（Look-ahead Bias）、数值稳定性、边界条件**的角度对 analysis_v2 代码库进行审查。这个角度关注的是：**计算结果是否在数学上是正确的、是否引入了回测中不存在的未来信息、以及是否在边界条件下产生静默错误**。

---

## 1. 未来信息偏差 — `_find_local_extrema` 中的 `center=True` 和 `shift(-1)`

**文件：** `analysis_v2/signals/divergence.py:14-36`

```python
def _find_local_extrema(series: pd.Series, window: int = 5) -> Tuple[pd.Series, pd.Series]:
    rolling_max = series.rolling(window=window, min_periods=window, center=True).max()
    rolling_min = series.rolling(window=window, min_periods=window, center=True).min()
    
    local_high = (series == rolling_max) & (series >= series.shift(1)) & (series >= series.shift(-1))
    local_low = (series == rolling_min) & (series <= series.shift(1)) & (series <= series.shift(-1))
    
    local_high.iloc[:window] = False
    local_high.iloc[-window:] = False
    local_low.iloc[:window] = False
    local_low.iloc[-window:] = False
    
    return local_high, local_low
```

### 问题

| 维度 | 具体风险 |
|------|---------|
| **`center=True` 引入未来信息** | `rolling(window=5, center=True)` 在计算位置 T 的滚动最大值时，会使用 `T-2, T-1, T, T+1, T+2` 这 5 个数据点。也就是说，判断 T 时刻是否为局部极值时，**使用了 T+1 和 T+2 的未来数据**。 |
| **`shift(-1)` 引入未来信息** | `series >= series.shift(-1)` 将当前值与下一个时间点比较，这同样需要知道未来数据。 |
| **回测结果被严重高估** | 在回测中使用此函数检测背离信号时，系统会在实际还不知道未来数据的时候就"提前"判断出极值点。这会导致回测胜率虚高，实盘表现大幅低于回测。 |
| **`iloc[-window:]` 移除最近信号** | 最右侧 `window` 个数据点被强制设为 `False`，意味着**最近 5 天（默认窗口）的局部极值永远不会被检测到**。信号检测的核心目的是发现最新信号，但最新数据被人为屏蔽。 |

### 影响

- 所有使用 `_find_local_extrema` 的背离信号（`RSIDivergenceSignal`、`MACDDivergenceSignal`）在回测中表现会显著优于实盘
- 最近 5 天的信号永远不会被触发，导致信号延迟
- 这是量化交易中最严重的错误类型之一——未来信息偏差

### 修复方向

```python
def _find_local_extrema(series: pd.Series, window: int = 5) -> Tuple[pd.Series, pd.Series]:
    # 使用向后看窗口，只使用历史数据
    rolling_max = series.rolling(window=window, min_periods=window).max()
    rolling_min = series.rolling(window=window, min_periods=window).min()
    
    # 只与历史数据比较
    local_high = (series == rolling_max) & (series >= series.shift(1))
    local_low = (series == rolling_min) & (series <= series.shift(1))
    
    # 前 window 个数据点无法判断
    local_high.iloc[:window] = False
    local_low.iloc[:window] = False
    
    return local_high, local_low
```

---

## 2. RSI 在零波动时静默返回 100 — 掩盖极端情况

**文件：** `analysis_v2/indicators/indicators.py:181-200`

```python
def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    with np.errstate(divide='ignore', invalid='ignore'):
        rs = gain / loss
        rsi_value = 100 - (100 / (1 + rs))
        rsi_value = rsi_value.fillna(100)
        rsi_value = rsi_value.clip(0, 100)
    return rsi_value
```

### 问题

当股票在 `window` 天内**完全没有波动**（即 `close` 不变，所有 delta 都为 0）时：
- `gain` = 0，`loss` = 0
- `rs = 0 / 0` → NaN
- `rsi_value = 100 - (100 / (1 + NaN))` → NaN
- `fillna(100)` → 将 RSI 设为 **100**

**RSI = 100 表示极端超买**，但零波动股票的实际含义是"市场没有交易意愿"，完全不同于超买。将零波动映射为 RSI=100 会导致：

- 停牌股票恢复交易后被误判为"极端超买"
- 使用 RSI 进行筛选的因子会错误地将这些股票排除
- 下游的超买超卖信号（`RSISignal`）会发出虚假的卖出信号

### 影响

- 停牌股、新股上市初期、交易量极低的股票会产生错误 RSI 值
- 因子计算链路中无警告地将错误值传播到下游

### 修复方向

```python
def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    
    # 当 gain 和 loss 都为 0 时（零波动），返回 50（中性值）
    rs = np.where(loss == 0, 
                  np.where(gain == 0, 1.0, np.inf),  # gain>0, loss=0 → RSI=100
                  gain / loss)
    rsi_value = 100 - (100 / (1 + rs))
    rsi_value = rsi_value.clip(0, 100)
    return pd.Series(rsi_value, index=close.index)
```

---

## 3. `RSRSSIndexSignal.detect` 中的重复数据获取 — 冗余且逻辑混乱

**文件：** `analysis_v2/signals/rsrs.py:171-183`

```python
def detect(self, symbol: str, end_date: Optional[str] = None) -> pd.DataFrame:
    need_count = self.window * 2 + 30
    df = get_index_daily(symbol, end_date=end_date)
    
    if df.empty or len(df) < need_count:
        df = get_index_daily(symbol, end_date=end_date)  # ← 重复调用，结果相同
    
    if df.empty or len(df) < self.window:
        return pd.DataFrame()
```

### 问题

- 当数据量不足时，**用完全相同的参数重新调用** `get_index_daily`，第二次调用的结果与第一次完全相同
- 这可能是之前重构的遗留代码——原本意图可能是获取更多数据（如更大的 count），但重构后参数未变
- 造成不必要的网络请求和数据获取延迟

### 修复方向

要么删除重复调用，要么第二次调用时使用更大的数据量。

---

## 4. OBV 初始方向偏差 — 第一天的方向被硬编码为 1

**文件：** `analysis_v2/indicators/indicators.py:331-344`

```python
def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    direction = np.sign(close.diff())
    direction.iloc[0] = 1  # ← 硬编码为 1
    return (volume * direction).cumsum()
```

### 问题

- `close.diff()` 在第一天产生 NaN，`np.sign(NaN)` = 0
- `direction.iloc[0] = 1` 将第一天的方向硬编码为"上涨"
- 这意味着 OBV 的初始值总是 `+volume[0]`，无论股票实际是涨是跌
- 如果数据从下跌日开始（如跳空低开），OBV 的初始值就带方向偏差
- 虽然 OBV 是累积值，长期来看影响不大，但在短期分析或 OBV 与其他指标的交叉判断中可能产生错误信号

### 影响

- 短期 OBV 值（前几个交易日）可能偏差 `2 * volume[0]`（如果第一天实际应该是 -volume）
- `VMACDCrossSignal` 等依赖 OBV 或其变体的信号可能产生错误交叉信号

### 修复方向

```python
def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    direction = np.sign(close.diff())
    # 第一天没有参考点，方向设为 0（不贡献）
    direction.iloc[0] = 0
    return (volume * direction).cumsum()
```

---

## 5. 批量计算中 `.values` 静默数据错位

**文件：** `analysis_v2/factors/batch_compute.py` 中的多个函数

```python
# compute_macd
macd_df = _apply_per_symbol(grouped, _macd_group)
result["macd_dif"] = macd_df["macd_dif"].values
result["macd_dea"] = macd_df["macd_dea"].values
result["macd_hist"] = macd_df["macd_hist"].values

# compute_boll
result["boll_up"] = boll_df["boll_up"].values
# ... 等等

# compute_kdj
result["kdj_k"] = kdj_df["kdj_k"].values
# ... 等等

# compute_adx
result[f"adx_{window}"] = adx_df[f"adx_{window}"].values
# ... 等等
```

### 问题

- `.values` 返回纯 numpy 数组，丢弃所有索引信息
- 这假设 `macd_df` 的行序与 `result`（= `df[["date", "symbol"]]`）**完全一致**
- `_apply_per_symbol` 内部使用 `pd.concat(parts).reindex(grouped.obj.index)` 尝试对齐，但在以下场景仍然可能出问题：
  - 空分组（某只股票没有数据）
  - NaN 索引
  - `pd.concat` 在单元素列表时可能返回 `DataFrame` 而非 `Series`（尽管 `_apply_per_symbol` 已部分处理）
- 一旦行序不一致，值会被静默对齐到错误的行——**股票代码或日期错位**

### 影响

- 静默数据错位，不会产生任何错误或警告
- 因子值被分配到错误的股票或日期上
- 在因子回测中表现为不可解释的 alpha 衰减或噪声

### 修复方向

使用基于索引的赋值：

```python
result = result.join(macd_df[["macd_dif", "macd_dea", "macd_hist"]])
```

或确保 `_apply_per_symbol` 返回的 DataFrame 的索引与 `result` 一致后，使用 `.loc` 赋值。

---

## 6. `compute_all_technical` 中的冗余 DataFrame 创建和 `.values` 合并

**文件：** `analysis_v2/factors/batch_compute.py:350-448`

```python
def compute_all_technical(df, target_date=None):
    # 每个 compute_* 都创建 df[["date", "symbol"]].copy()
    all_results.append(compute_ma(df, w))     # 创建 [date, symbol, ma_5]
    all_results.append(compute_ema(df, w))    # 创建 [date, symbol, ema_5]
    # ... 10+ 次

    # 合并时
    merged = all_results[0]
    for result_df in all_results[1:]:
        for col in cols_to_add:
            merged[col] = result_df[col].values  # ← 隐式行序假设
```

### 问题

- 每个 `compute_*` 函数都创建独立的 `df[["date", "symbol"]].copy()`，在 15+ 个指标计算中创建了 15+ 个中间 DataFrame
- 每个中间 DataFrame 复制了完整的 `[date, symbol]` 列
- 内存使用量 = 原始数据 × (1 + 指标数量)
- 最后的 `.values` 合并与第 5 节相同的错位风险

### 影响

- 全量技术指标计算时内存峰值是原始数据的 15-20 倍
- 大股票池场景下容易触发 OOM

### 修复方向

使用单次分组内计算所有指标，或在 `result` 上直接添加列而非创建中间 DataFrame。

---

## 7. 信号强度计算公式的边界错误 — strength 可能超过 1.0 或为负数

**文件：** 多个 signal 文件

### 7.1 `WRSignal` — 负 strength

`analysis_v2/signals/extreme.py:233`

```python
'strength': (wr_val - self.overbought) / (-100 - self.overbought),
```

当 `overbought = -20` 时，分母为 `-100 - (-20) = -80`。如果 `wr_val = -10`（超过超买线），分子为 `10`，结果为 `10 / -80 = -0.125`。**strength 为负值**，但预期应该在 `[0, 1]` 范围内。

### 7.2 `RegimeVolatilitySignal` — strength 可能超过 1.0

`analysis_v2/signals/regime.py:67`

```python
'strength': min((vol_ratio.iloc[i] - self.threshold) / (self.threshold - 1), 1.0),
```

当 `threshold = 1.2` 时，分母为 `0.2`。如果 `vol_ratio = 2.0`，strength = `(2.0 - 1.2) / 0.2 = 4.0`，`min(4.0, 1.0) = 1.0`。这里上限正确，但如果 `threshold` 配置不当（如 `threshold <= 1.0`），分母会为 0 或负数，导致除零错误或负值。

### 7.3 `RSIDivergenceSignal` / `MACDDivergenceSignal` — 固定 strength

`analysis_v2/signals/divergence.py:90`

```python
'strength': 0.8,  # 所有背离信号固定为 0.8
```

背离信号没有根据背离程度（价格创新高幅度与指标背离幅度）动态调整强度，所有信号强度相同。这降低了信号的区分度。

### 修复方向

- 所有 strength 计算应使用 `np.clip(strength, 0.0, 1.0)` 确保范围
- 添加参数校验（如 `threshold > 1.0` 的检查）
- 背离信号应基于价格和指标的相对变化量计算动态强度

---

## 8. `ExpressionFactor` 沙箱限制不足 — 可通过 `pd` 和 `np` 执行任意计算

**文件：** `analysis_v2/factors/base.py:390-436`

```python
def _build_context(self, df: pd.DataFrame) -> Dict[str, Any]:
    context = {
        "df": df,
        "open": df["open"],
        # ...
        "np": np,  # ← 完整 numpy 模块
        "pd": pd,  # ← 完整 pandas 模块
        # ...
    }
```

### 问题

- 虽然 AST 验证禁止了 `import` 和私有属性访问，但 `np` 和 `pd` 模块的完整暴露意味着：
  - 可以通过 `np.load`、`np.savetxt` 读写文件系统
  - 可以通过 `pd.read_csv` 读取任意文件
  - 可以通过 `np.random` 引入非确定性
  - 可以通过 `pd.merge` 等操作构造复杂的数据操作
- 如果表达式来自用户输入（如通过 API 注册自定义因子），这构成了**代码注入**风险
- AST 验证只能阻止直接的 `import` 语句，但无法阻止通过已暴露模块间接访问的危险操作

### 影响

- 恶意表达式可以读写文件系统
- 可以引入非确定性行为（破坏因子计算的可复现性）
- 在多租户环境或服务化部署中存在安全风险

### 修复方向

- 不暴露完整的 `np` 和 `pd`，只提供安全的函数子集
- 或使用 `numexpr` 等安全的表达式引擎替代
- 或添加白名单机制，只允许特定的安全函数

---

## 9. `ATR` 实现中 `window=1` 的 TR 计算可能不等价于真实 TR

**文件：** `analysis_v2/indicators/indicators.py:534`

```python
def adx(high, low, close, window=14):
    # ...
    tr_val = atr(high, low, close, 1) * 1  # TR = ATR with window=1
```

### 问题

- `atr(high, low, close, 1)` 返回的是 TR 的 1 日移动平均，等同于 TR 本身
- 但 `atr` 内部使用 `ma(tr, window)`，当 `window=1` 时确实是 TR
- 然而 `atr` 计算 TR 时使用 `close.shift(1)` 来获取前一天的收盘价，如果数据不连续（如跳过非交易日、停牌日），`shift(1)` 可能指向错误的"前一天"
- 在 A 股中，停牌日的数据通常不在行情中出现，此时 `shift(1)` 指向的是最后一个交易日，而非真正的"前一天"

### 影响

- 停牌恢复后的 TR 计算可能不准确（使用了错误的前收盘价）
- 进而影响 ATR、ADX 等依赖 TR 的指标

### 修复方向

在数据获取层确保日期连续性（填充停牌日），或在 TR 计算中使用日期索引而非 `shift(1)`。

---

## 10. `normalize_date` 无异常处理 — 错误信息不友好

**文件：** `analysis_v2/core/utils.py:83-99`

```python
def normalize_date(date):
    if date is None:
        return None
    if isinstance(date, str):
        return pd.Timestamp(date)  # ← 无效字符串抛 ValueError
    return pd.Timestamp(date)
```

### 问题

- 调用方传入 `"2026/13/45"` 或 `"not-a-date"` 时，`pd.Timestamp` 抛出 `ValueError`
- 错误信息是 pandas 内部格式，不包含哪个函数的哪个参数有问题
- 调用链很长（`fetcher.py` → `normalize_date`），最终用户看到的 traceback 定位困难
- `fetcher.py` 中所有函数都调用 `normalize_date`，但没有任何一层捕获并包装异常

### 修复方向

```python
def normalize_date(date, param_name="date"):
    if date is None:
        return None
    try:
        if isinstance(date, str):
            return pd.Timestamp(date)
        return pd.Timestamp(date)
    except (ValueError, TypeError) as e:
        raise ValueError(f"Invalid {param_name}: {date!r}. Expected YYYY-MM-DD.") from e
```

---

## 11. `safe_divide` 中的死代码分支

**文件：** `analysis_v2/core/utils.py:27-41`

```python
def safe_divide(a, b, fill_value=np.nan):
    with np.errstate(divide='ignore', invalid='ignore'):
        if isinstance(a, pd.Series) and isinstance(b, pd.Series):
            result = a / b
            result = result.where(np.isfinite(result), fill_value)
        elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            result = np.divide(a, b)
            result = np.where(np.isfinite(result), result, fill_value)
        elif isinstance(a, pd.Series) or isinstance(b, np.ndarray):  # ← 永远不执行
            result = a / b
            result = result.where(np.isfinite(result), fill_value)
        else:
            result = a / b if b != 0 else fill_value
            if not np.isfinite(result):
                result = fill_value
    return result
```

### 问题

第三个分支 `isinstance(a, pd.Series) or isinstance(b, np.ndarray)` 永远不会执行：
- 如果 `b` 是 ndarray，第二个分支已捕获
- 如果 `a` 是 Series 且 `b` 不是 Series，第二个分支检查了 `isinstance(b, np.ndarray)`，如果不满足则进入第三分支——但此时 `a` 是 Series、`b` 是标量，这种情况很少见且 `a / b` 在 pandas 中本身就能正确处理

死代码增加维护成本，且可能误导后续开发者以为这个分支有实际作用。

### 修复方向

删除死分支，简化为三个分支：Series、ndarray、标量。

---

## 12. `daily_job/runner.py` CLI 入口缺少日期格式校验

**文件：** `analysis_v2/daily_job/runner.py:127`

```python
date = args.date or datetime.now().strftime("%Y-%m-%d")
result = run_daily(date=date, force_refresh=args.force)
```

### 问题

- CLI 接受任意字符串作为 `--date` 参数，没有格式校验
- 传入 `"2026/04/26"` 或 `"20260426"` 会导致下游 `store.exists()`、`loader.load_all()` 等行为不可预期
- `store.write()` 中使用日期作为文件名或目录名的一部分，格式不一致可能导致缓存无法匹配
- 错误可能在流程中段才暴露，而非在入口处快速失败

### 修复方向

```python
import re
date = args.date or datetime.now().strftime("%Y-%m-%d")
if not re.match(r"^\d{4}-\d{2}-\d{2}$", date):
    parser.error(f"Invalid date format: {date}, expected YYYY-MM-DD")
```

---

## 总结

| # | 问题 | 严重程度 | 影响范围 |
|---|------|---------|---------|
| 1 | `_find_local_extrema` 未来信息偏差 | **严重** | 所有背离信号回测结果不可信 |
| 2 | RSI 零波动返回 100 | **高** | 停牌股/低波动股因子值错误 |
| 3 | `RSSRSIndexSignal` 重复数据获取 | **低** | 性能浪费 |
| 4 | OBV 初始方向偏差 | **低** | 短期 OBV 值可能偏差 |
| 5 | `.values` 静默数据错位 | **高** | 批量因子计算可能产生静默错误 |
| 6 | `compute_all_technical` 冗余中间 DataFrame | **中** | 内存峰值高 |
| 7 | strength 计算公式边界错误 | **中** | 信号强度可能超出 [0,1] 范围 |
| 8 | `ExpressionFactor` 沙箱限制不足 | **高** | 代码注入风险 |
| 9 | TR 计算依赖 `shift(1)` | **低** | 停牌恢复后 TR 可能不准确 |
| 10 | `normalize_date` 无异常处理 | **低** | 调试困难 |
| 11 | `safe_divide` 死代码分支 | **低** | 维护负担 |
| 12 | CLI 日期格式无校验 | **中** | 缓存匹配可能失败 |

建议优先处理：**问题 1**（未来信息偏差）和**问题 5**（静默数据错位），这两类问题直接导致因子计算结果不正确且难以察觉。
