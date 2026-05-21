# 因子向量化 — 基础设施设计文档

> 目标：将 `compute()` 逐 symbol 串行 → `compute_batch()` 面板向量化
> 
> **本文档只涉及基础设施和架构层面，不包含具体因子的迁移。**

---

## 0. 基础设施现状审计

### 0.1 架构完备性

| 组件 | 文件 | 状态 |
|------|------|------|
| `PanelContext`（唯一版本） | `factor_batch/_panel_context.py:560` | ✅ 完整 |
| `factors/_panel_ctx.py`（re-export） | `factors/_panel_ctx.py:11` | ✅ 已是 re-export，无副本 |
| `_group_rolling`（numba kernels） | `factor_batch/_group_rolling.py:1294` | ✅ 25 个函数 + fallback |
| `LazyPanelCtx` + batch registry | `factor_batch/_panel_context.py:524-560` | ✅ 完整 |
| `get_or_create_ctx` + `vec_to_wide` | `factors/_vectorize.py:121` | ✅ 完整 |
| `compute_factors_batch`（编排器） | `factors/base.py:888` | ✅ 完整 |
| 迁移等价性测试框架 | `tests/test_migration_equivalence.py:140` | ✅ 已覆盖 8 个方法 |

### 0.2 判定：基础设施已就绪

经过代码审计，以下是实际状态：

- **PanelContext 双份拷贝问题** — **已解决**。`factors/_panel_ctx.py` 是纯 re-export，不影响维护。
- **P1/P2/P3 方法** — **已全部实现**。`factor_batch/_panel_context.py` 共含 30+ 个缓存方法。
- **`_group_rolling` API** — **已完整**。25 个 numba 函数 + 无 numba fallback。
- **LazyPanelCtx + batch registry** — **已实现**，含 `set_batch_ctx_builder`/`get_batch_ctx`/`clear_batch_ctx`。
- **测试框架** — **已建立**。`test_migration_equivalence.py` 含 8 个等价性测试。

**基础设施无需新增代码。**

### 0.3 现存缺口（需要补齐）

| 缺口 | 说明 | 优先级 |
|------|------|--------|
| PanelContext 方法测试覆盖不足 | 当前只测了 8 个方法（ma, ema, roc, atr, cci, willr, trix, sharpe），其余 20+ 个无独立测试 | P0 |
| `_group_rolling` 无独立单元测试 | 只有间接覆盖（通过 `test_factor_batch.py`） | P1 |
| `vec_to_wide` / `get_or_create_ctx` 无测试 | 核心工具函数未覆盖 | P1 |
| 因子 `min_history` 未完整设置 | 许多未迁移因子未设置 `min_history` 类属性，导致 `compute_factors_batch` 中 `max_min_history` 可能为 0 | P1 |

---

## 1. PanelContext 完整方法清单

### 1.1 基础数据属性（L3: lazy 属性级缓存）

| 属性 | 类型 | 数据列 | 说明 |
|------|------|--------|------|
| `ctx.close` | `np.ndarray[float]` | `daily["close"]` | 收盘价 |
| `ctx.high` | `np.ndarray[float]` | `daily["high"]` | 最高价 |
| `ctx.low` | `np.ndarray[float]` | `daily["low"]` | 最低价 |
| `ctx.open_` | `np.ndarray[float]` | `daily["open"]` | 开盘价 |
| `ctx.volume` | `np.ndarray[float]` | `daily["volume"]` | 成交量 |
| `ctx.amount` | `np.ndarray[float]` | `daily["amount"]` | 成交额（缺失时 fallback 0） |
| `ctx.turnover_rate` | `np.ndarray[float]` | `daily["turnover_rate"]` 或 `"turn"` | 换手率（缺失 fallback 0） |
| `ctx.gl` | `np.ndarray[int]` | — | pd.factorize 连续组号 |

### 1.2 单标量输出方法（L2: `_lazy` 缓存）

| 方法 | 签名 | 底层调用 | 已测试 |
|------|------|---------|--------|
| `ma(window)` | `int → ndarray` | `_rm(close, gl, window, 1)` | ✅ |
| `ema(span)` | `int → ndarray` | `_rewm(close, gl, 2/(span+1), 1)` | ✅ |
| `mac(window)` | `int → ndarray` | `ma(window) / close` | — |
| `emac(span)` | `int → ndarray` | `ema(span) / close` | — |
| `rsi(window)` | `int → ndarray` | Wilder's RSI (EMA 方式) | — |
| `roc(periods)` | `int → ndarray` | `_rpct(close, gl, periods)` | ✅ |
| `bias(window)` | `int → ndarray` | `(close - ma) / ma * 100` | — |
| `atr(window)` | `int → ndarray` | `_rewm(tr, gl, 1/window, 1)` | ✅ |
| `cci(window)` | `int → ndarray` | `(tp - ma_tp) / (0.015 * mad)` | ✅ |
| `willr(window)` | `int → ndarray` | `(hh - close) / (hh - ll) * -100` | ✅ |
| `trix(span)` | `int → ndarray` | Triple EMA ROC | ✅ |
| `mass(w, s)` | `int, int → ndarray` | rolling sum of EMA ratio | — |
| `ar(window=26)` | `int → ndarray` | `Σ(H-O) / Σ(O-L) * 100` | — |
| `br(window=26)` | `int → ndarray` | `Σ(H-PC) / Σ(PC-L) * 100` | — |
| `psy(window=12)` | `int → ndarray` | `up_days / window * 100` | — |
| `vr(window=26)` | `int → ndarray` | Volume ratio | — |
| `wvad(window=6)` | `int → ndarray` | `rolling_sum((C-O)/(H-L)*V)` | — |
| `force_index()` | `() → ndarray` | `(close - prev_c) * vol` | — |
| `force_index_ma(span=13)` | `int → ndarray` | EMA of force_index | — |
| `sharpe(window=20, rf=0.02)` | `int, float → ndarray` | Annualized rolling Sharpe | ✅ |
| `sortino(window=20, rf=0.02)` | `int, float → ndarray` | Annualized Sortino | — |
| `volatility(window=20)` | `int → ndarray` | Annualized std of returns | — |
| `parkinson_vol(window=20)` | `int → ndarray` | High-low based volatility | — |
| `plrc(window)` | `int → ndarray` | Linear regression slope | — |
| `efficiency_ratio(window)` | `int → ndarray` | `|ΔN| / Σ|Δ1|` | — |
| `distance_to_high(window)` | `int → ndarray` | `(hh - close) / hh` | — |
| `distance_to_low(window)` | `int → ndarray` | `(close - ll) / ll` | — |

### 1.3 多输出方法（返回 tuple，L2 缓存）

| 方法 | 签名 | 返回值 | 已测试 |
|------|------|--------|--------|
| `macd()` | `() → (dif, dea, hist)` | 3 个 ndarray | — |
| `kdj()` | `() → (k, d, j)` | 3 个 ndarray | — |
| `boll(w=20, k=2.0)` | `(int, float) → (upper, mid, lower, width)` | 4 个 ndarray | — |
| `aroon(window=25)` | `int → (up, down)` | 2 个 ndarray | — |
| `true_range()` | `() → ndarray` | 1 个 ndarray | — |

### 1.4 内部辅助

| 方法 | 说明 |
|------|------|
| `_returns()` | `pct_change(close, 1)`，被 sharpe/sortino/volatility 共享 |
| `_lazy(key, fn)` | 线程安全缓存方法 |

---

## 2. _group_rolling 完整 API

```python
from analysis_v2.factor_batch._group_rolling import (
    rolling_mean,        # 按组滚动均值
    rolling_std,         # 按组滚动标准差 (ddof=1)
    rolling_sum,         # 按组滚动和
    rolling_var,         # 按组滚动方差
    rolling_skew,        # 按组滚动偏度 (min_periods=5)
    rolling_kurt,        # 按组滚动峰度 (min_periods=5)
    rolling_min,         # 按组滚动最小值
    rolling_max,         # 按组滚动最大值
    rolling_ewm,         # 按组 EMA (span-based)
    rolling_ewm_alpha,   # 按组 EMA (alpha-based, 用于 ATR)
    pct_change,          # 按组百分比变化
    shift,               # 按组前移
    rolling_rank,        # 按组滚动百分位排名
    rolling_dot,         # 按组滚动点积（VWAP 等）
    rolling_argmax,      # 按组滚动最大值位置
    rolling_argmin,      # 按组滚动最小值位置
    rolling_slope,       # 按组滚动线性回归斜率
    rolling_rsi,         # 按组 RSI
    rolling_macd,        # 按组 MACD 差值
    rolling_median,      # 按组滚动中位数
    rolling_corr,        # 按组滚动相关系数
    rolling_cov,         # 按组滚动协方差
    rolling_decay_linear,# 按组线性衰减加权
    rolling_prod,        # 按组滚动连乘
    rolling_ols_resid,   # 按组 OLS 残差
)
# 签名: func(values, group_labels, window|periods, min_periods=1) -> pd.Series
```

**所有函数输入/输出都是 `pd.Series`**，可在因子 `compute_batch` 中直接调用。返回的 Series 索引与输入对齐。

**注意**：`group_labels` 必须是 `ctx.gl` 类型（np.ndarray[int]），且数据按 symbol 排序。PanelContext 已保证顺序。

---

## 3. 四种迁移模式

### 模式 A：纯 PanelContext 方法（最简单，~5 行）

因子直接使用 `ctx.method(param)` 计算，无需接触 `_group_rolling`。

```python
def compute_batch(self, symbols, end_date=None, serial=False,
                  start_date=None, _ctx=None, **kwargs):
    ctx = get_or_create_ctx(_ctx, symbols, end_date, start_date,
                            self.data_source, self.min_history, **kwargs)
    return vec_to_wide(ctx.method(param), ctx, symbols,
                       start_date, self.name, **kwargs)
```

**适用于**：MA, EMA, RSI, ROC, BIAS, ATR, CCI, WILLR, TRIX, AR, BR, PSY, VR, WVAD, Force Index, Sharpe, Sortino, Volatility, Parkinson Vol, PLRC 等。

**多输出因子**（MACD/KDJ/BOLL/AROON）：

```python
def compute_batch(self, symbols, end_date=None, serial=False,
                  start_date=None, _ctx=None, **kwargs):
    ctx = get_or_create_ctx(_ctx, symbols, end_date, start_date,
                            self.data_source, self.min_history, **kwargs)
    # 从 tuple 取需要的元素
    result, _, _, _ = ctx.boll(20, 2.0)
    return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)
```

### 模式 B：纯 numpy 元素级（5-8 行）

因子是 OHLCV 的逐元素运算，无需滚动窗口。

```python
def compute_batch(self, symbols, end_date=None, serial=False,
                  start_date=None, _ctx=None, **kwargs):
    ctx = get_or_create_ctx(_ctx, symbols, end_date, start_date,
                            self.data_source, self.min_history, **kwargs)
    result = np.where(ctx.high != ctx.low,
                      (ctx.close - ctx.open_) / (ctx.high - ctx.low),
                      0.0)
    return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)
```

**适用于**：candlestick 全部（BodyRatio, Upper/LowerShadow, CLV, HighLowRatio, CloseOpenRatio）。

### 模式 C：组合 PanelContext 方法 + numpy（8-12 行）

```python
def compute_batch(self, symbols, end_date=None, serial=False,
                  start_date=None, _ctx=None, **kwargs):
    ctx = get_or_create_ctx(_ctx, symbols, end_date, start_date,
                            self.data_source, self.min_history, **kwargs)
    ma20 = ctx.ma(20)
    result = np.where(ma20 != 0, ctx.close / ma20 - 1.0, 0.0)
    return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)
```

**适用于**：Price1m/3m/1y, BearPower/BullPower, MAC, EMAC 等组合型因子。

### 模式 D：直接调用 `_group_rolling`（10-15 行）

需要 PanelContext 没有直接暴露的 `_group_rolling` 函数。

```python
def compute_batch(self, symbols, end_date=None, serial=False,
                  start_date=None, _ctx=None, **kwargs):
    ctx = get_or_create_ctx(_ctx, symbols, end_date, start_date,
                            self.data_source, self.min_history, **kwargs)
    from analysis_v2.factor_batch._group_rolling import rolling_mean as _rm
    # 使用 ctx.turnover_rate / ctx.volume / ctx.amount
    series = ctx.turnover_rate
    result = _rm(series, ctx.gl, 5, 1).to_numpy(dtype=float)
    return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)
```

**适用于**：VOL 系列, VSTD, VROC, VEMA, TVMA, TVSTD, 换手率因子，以及需要 `rolling_rank`/`rolling_dot`/`rolling_skew` 的因子。

---

## 4. 因子分类与迁移匹配

### 4.1 可迁移因子全景（按文件）

| 文件 | 因子数 | 主要模式 | PanelContext 方法覆盖 | 备注 |
|------|--------|---------|----------------------|------|
| `technical.py` 剩余 | ~31 | A, B, C, D | ✅ 全覆盖 | RSI/BOLL/ATR/ROC/BIAS/Volume等 |
| `momentum.py` | 24 | A, C, D | ✅ 全覆盖 | CCI/TRIX/MASS/AROON/CR/BBIC等 |
| `volume.py` + `volume_extended.py` | ~25 | D 为主 | ✅（turnover_rate/amount） | 直接用 _group_rolling |
| `candlestick.py` | 6 | B | ✅（close/open/high/low） | 仅需 base 属性 |
| `sentiment.py` | ~15 | A, D | ✅ 全覆盖 | AR/BR/PSY/VR/WVAD等 |
| `money_flow.py` | 6 | A, D | ✅ 全覆盖 | ForceIndex/VWMA等 |
| `risk.py` + `volatility_extended.py` | ~21 | A, D | ✅ 全覆盖 | Sharpe/Sortino/Kurt/Skew等 |
| `price_position.py` + `return_derived.py` + `trend_efficiency.py` | ~16 | A, C, D | ✅ 全覆盖 | 除KAMA外全可迁移 |
| **合计（可迁移）** | **~143** | | | |

### 4.2 不迁移的因子

| 类别 | 因子数 | 原因 |
|------|--------|------|
| 财务/估值（financials, style_*） | ~173 | PanelContext 无 DataCube 接入，远期 Phase 3 |
| Qlib Alpha | ~292 | 已有独立高效的 pandas 分组计算路径 |
| TA-Lib | ~68 | `IndicatorFactor` 包装，逐 symbol 已够快 |
| KAMARatio | 1 | 状态递归（类似 Kalman 滤波），无法向量化 |
| 事件/北向/宏观/行业 | ~35 | 需特殊非 OHLCV 数据源 |
| Guosheng（大部分） | ~50 | 依赖财务+估值 |
| Barra（大部分） | 13 | 需 index_close + 截面 neutralization |

---

## 5. 需要补齐的基础设施

### 5.1 测试覆盖（P0-1）

```
需新增测试文件: tests/test_migration_equivalence.py
当前覆盖: ma, ema, roc, atr, cci, willr, trix, sharpe (8 个)

需补充的 PanelContext 方法测试（按优先级）:
  P1: bias, boll, rsi, macd, kdj, mass, ar, br, psy, vr         (10 个)
  P2: wvad, force_index, force_index_ma, sortino, volatility,     (8 个)
       parkinson_vol, plrc, efficiency_ratio
  P3: distance_to_high, distance_to_low, aroon, true_range        (4 个)

共计: 22 个方法需要独立的等价性测试。

每个测试的模式（以 bias 为例）:
  def _ref_bias(grp, w):
      c = grp["close"]
      ma = c.rolling(w, min_periods=1).mean()
      return np.where(ma != 0, (c - ma) / ma * 100.0, 0.0).astype(float)

  @pytest.mark.parametrize("func_name,args", [("bias", (20,)), ...])
  def test_method_matches_groupby(self, ctx, mock_panel_2symbol, func_name, args):
      ...
```

### 5.2 `_group_rolling` 单元测试（P1）

当前 `_group_rolling.py` 没有独立的单元测试文件。每个 kernel 函数应有基础回归测试：

```
需新增: tests/test_group_rolling.py
覆盖内容:
  1. rolling_mean/rolling_std vs pandas groupby 等价性 (基础)
  2. rolling_rank/rolling_dot/rolling_decay_linear (复合)
  3. rolling_skew/rolling_kurt vs scipy.stats (统计精度)
  4. rolling_ols_resid vs statsmodels OLS (回归)
  5. 边界条件: 单 group, 空数据, NaN propagation
```

### 5.3 `min_history` 属性补全

所有待迁移因子需在类体中设置 `min_history`，用于 `compute_factors_batch` 计算 `max_min_history`：

```python
class RSI6Factor(FactorBase):
    name = "rsi_6"
    min_history = 6    # ← 新增
    ...

class CCI20Factor(FactorBase):
    name = "cci_20"
    min_history = 20   # ← 新增
    ...
```

这个修改在迁移每个因子时一并加上，不需要单独做。

---

## 6. 迁移执行清单

### 6.1 前置条件

- [ ] 所有 PanelContext 方法有独立等价性测试
- [ ] `_group_rolling` 函数有单元测试
- [ ] 所有迁移目标因子的 `min_history` 已设置

### 6.2 迁移顺序（按依赖）

```
Step 1: candlestick.py (6 个) — 模式 B，无依赖，最安全
Step 2: volume.py + volume_extended.py (25 个) — 模式 D，测试 _group_rolling
Step 3: technical.py 剩余 (31 个) — 模式 A/C/D，PanelContext 方法测试在此覆盖
Step 4: momentum.py (24 个) — 模式 A/C/D
Step 5: sentiment.py (15 个) — 模式 A/D
Step 6: money_flow.py + risk.py + volatility_extended.py
Step 7: price_position + return_derived + trend_efficiency
```

### 6.3 每步验证

每个因子迁移后运行：

```bash
# 等价性验证（mock 数据，不依赖外部数据源）
pytest tests/test_migration_equivalence.py -v -k "<factor_name>"
# 如果有 golden 数据（16 个因子）
python -c "..."  # 对比 golden .npy
# 类型检查
mypy analysis_v2/factors/<file>.py
```

---

## 7. 因子开发者自检清单

迁移因子时检查以下项目：

1. **`min_history` 设置**：设为该因子所需的最大窗口值
2. **`compute()` 保留**：不要删除旧的 `compute()`，保证向后兼容
3. **输入对齐**：PanelContext 的 `close`/`high`/`low` 是 flat numpy array，sort 顺序为 `(symbol, date)`
4. **输出对齐**：`vec_to_wide` 返回 `pd.DataFrame(index=date, columns=symbols)`，与 `compute_batch` 默认返回格式一致
5. **等价性测试通过**：mock 数据下新旧路径结果一致（atol=1e-8）
6. **类型注解完整**：`compute_batch` 的签名包含所有必需类型注解

---

## 附录 A：基础架构文件位置速查

| 用途 | 文件 | 关键行 |
|------|------|--------|
| `PanelContext` 单源定义 | `analysis_v2/factor_batch/_panel_context.py` | 1-560 |
| `re-export`（不修改） | `analysis_v2/factors/_panel_ctx.py` | 1-11 |
| `get_or_create_ctx` + `vec_to_wide` | `analysis_v2/factors/_vectorize.py` | 18-121 |
| `FactorBase.compute_batch`（默认） | `analysis_v2/factors/base.py` | 99-335 |
| `compute_factors_batch`（编排器） | `analysis_v2/factors/base.py` | 888-1004 |
| `_group_rolling` 全部函数 | `analysis_v2/factor_batch/_group_rolling.py` | 757-1294 |
| 等价性测试 | `tests/test_migration_equivalence.py` | 1-140 |

## 附录 B：PanelContext 方法 → 因子映射

| PanelContext 方法 | 使用该方法的因子 |
|---|---|
| `ma()` | Price1m/3m/1y, BIAS 系列, EfficiencyRatio, MAMultiAlign → 共 20+ |
| `ema()` | BearPower, BullPower → 与 macd/kdj/trix 共享 |
| `rsi()` | RSI6, RSI14 → 2 |
| `macd()` | MACD_dif/dea/hist, MACDC → 4 |
| `kdj()` | KDJ_k/d/j → 3 |
| `boll()` | BollUp/Down/Mid/Width → 4 |
| `atr()` | ATR6, ATR14, ATRNorm, BreakoutStrength → 4 |
| `roc()` | ROC6/10/12/20/60/120, Momentum10, PriceChange*, Reversal* → 8+ |
| `bias()` | BIAS5/6/10/12/20/24/60 → 7 |
| `cci()` | CCI10/15/20/88 → 4 |
| `aroon()` | AroonUp25, AroonDown25, AroonDown → 3 |
| `trix()` | TRIX5, TRIX10 → 2 |
| `mass()` | MASS → 1 |
| `ar()` | AR → 1 |
| `br()` | BR → 1 |
| `psy()` | PSY → 1 |
| `vr()` | VR → 1 |
| `wvad()` | WVAD, MAWVAD → 2 |
| `force_index()` | ForceIndex → 1 |
| `force_index_ma()` | ForceIndexMA → 1 |
| `sharpe()` | SharpeRatio20/60/120 → 3 |
| `sortino()` | SortinoRatio 系列 → 3 |
| `volatility()` | Volatility20/60/120/250 → 4 |
| `parkinson_vol()` | ParkinsonVol → 1 |
| `plrc()` | Plrc6/12/24 → 3 |
| `distance_to_high()` | DistanceToHigh20 → 1 |
| `distance_to_low()` | DistanceToLow20 → 1 |
| `efficiency_ratio()` | EfficiencyRatio20 → 1 |

## 附录 C：已在 technical.py 中迁移的因子（22 个，无需再处理）

MA5, MA10, MA20, MA60, MA120, EMA5, EMA10, EMA12, EMA20, EMA26, MAC5, MAC10, MAC20, MAC60, MAC120, EMAC5, EMAC10, EMAC12, EMAC20, EMAC26, EMAC60, EMAC120
