# 信号模块重构方案 — 消除重复逻辑与统一抽象

---

## 1. 现状问题总览

### 1.1 P0 级（功能性缺陷）

| # | 问题 | 位置 | 具体表现 |
|---|------|------|----------|
| 1 | `SignalBase` 只是注册器，无模板方法 | `signals/base.py` | 200+ 子类的 `detect()` 中 18-22 行样板代码（数据加载 + 列检查 + 早返 + 异常处理）各自重复实现 |
| 2 | `_find_local_extrema` 重复定义且语义不一致 | `divergence.py:15`, `volume_signals.py:10` | 两份实现，`divergence.py` 用 `>`（严格），`volume_signals.py` 用 `>=`（宽松），是 bug 温床 |
| 3 | K线实体/影线计算已 indicators 存在但仍重复 | `candlestick.py:42-48` vs `indicators.py:1048-1083` | `body_ratio`/`upper_shadow`/`lower_shadow` 已在 indicators 层，signals 重新实现 |

### 1.2 P1 级（代码重复）

| # | 问题 | 位置 | 重复度 |
|---|------|------|--------|
| 4 | MTF weekly→daily 对齐 4 类 3 种不同实现 | `multi_timeframe.py` | `MTFCrossSignal`(dict遍历) / `MTFRSISignal`+`MTFMACDSignal`(zip遍历) / `MTFBollingerSignal`(dict反转) |
| 5 | 复合信号聚合样板代码 20 行重复 | `composite.py` | `MultiSignalConfirmSignal.detect()` 与 `EnsembleSignal.detect()` 前 20 行（collect→concat→groupby）完全一致 |
| 6 | patterns.py 峰谷查找 3 份重复 | `patterns.py:528-531, 624-627, 721-729` | `HeadShouldersTop`/`HeadShouldersBottom`/`TriangleBreakout` 各自实现 5 点局部极值搜索 |
| 7 | patterns.py gap 检测 3 份重复 | `patterns.py` | `GapUpSignal` / `GapDownSignal` / `IslandReversalSignal` 各实现一次跳空检测 |
| 8 | support_resistance.py 5 类 × 3 段样板 | `support_resistance.py` | 每类的早返、列检查、date 取法模板完全一致 |

### 1.3 P2 级（归类不当）

| # | 问题 | 位置 | 说明 |
|---|------|------|------|
| 9 | `EMACrossSignal` 与 `MACrossSignal(ma_type="ema")` 功能重复 | `cross.py:16-96` vs `cross.py:190-286` | 区别仅默认参数（fast=12/slow=26 vs fast=5/slow=20） |
| 10 | `RSISignal` 误归 `cross.py` | `cross.py:376-452` | 它是阈值穿越（signal_type="extreme"），非交叉 |
| 11 | `intraday_signals.py` 手写 cross 等价逻辑 | `intraday_signals.py:64,82,167` | `prev_below & now_above` 模式，未复用 `indicators.cross_up` |
| 12 | `CompositeRegimeSignal` 不继承 SignalBase | `regime_composite.py` | 信号体系外的孤儿，无法被 `SignalDetector` 调用 |

---

## 2. 分层重构方案

### 2.1 Layer 0 — 下沉公共原语到 `indicators/`（零风险，纯新增）

#### 新增 `indicators/pivots.py`

```python
def find_local_extrema(
    series: pd.Series, window: int = 5, strict: bool = True
) -> tuple[pd.Series, pd.Series]:
    """统一局部极值检测。

    strict=True  → divergence.py 版本（比较用 >, <）
    strict=False → volume_signals.py 版本（比较用 >=, <=）
    """
    rolling_max = series.rolling(window * 2 + 1, center=True).max()
    rolling_min = series.rolling(window * 2 + 1, center=True).min()
    if strict:
        local_high = (series == rolling_max) & (series > series.shift(1)) & (series > series.shift(-1))
        local_low  = (series == rolling_min) & (series < series.shift(1)) & (series < series.shift(-1))
    else:
        local_high = (series == rolling_max) & (series > series.shift(1)) & (series >= series.shift(-1))
        local_low  = (series == rolling_min) & (series < series.shift(1)) & (series <= series.shift(-1))
    return local_high, local_low


def find_peaks(series: pd.Series, order: int = 2) -> np.ndarray:
    """5 点局部最大（左右各 order 个点都比它小）。

    替换 patterns.py:HeadShouldersTop / TriangleBreakout 等 3 处峰搜索。

    返回 boolean mask，True 表示峰值位置。
    """
    ...


def find_troughs(series: pd.Series, order: int = 2) -> np.ndarray:
    """5 点局部最小，逻辑同 find_peaks 镜像。"""
    ...


def pivot_points(
    high: pd.Series, low: pd.Series, close: pd.Series, kind: str = "camarilla"
) -> pd.DataFrame:
    """通用 Pivot 计算（Camarilla / Classic / Woodie / Fibonacci）。

    从 SupportBounceSignal / PivotPointSignal 抽出纯计算逻辑。
    """
    ...
```

#### 新增 `indicators/gaps.py`

```python
def gap_up_mask(high: pd.Series, low: pd.Series) -> pd.Series:
    """今日 low > 前日 high → 向上跳空。"""
    return low > high.shift(1)


def gap_down_mask(high: pd.Series, low: pd.Series) -> pd.Series:
    """今日 high < 前日 low → 向下跳空。"""
    return high < low.shift(1)


def gap_pct(high: pd.Series, low: pd.Series) -> pd.Series:
    """跳空幅度百分比（占前日收盘）。"""
    return (low - high.shift(1)) / high.shift(1).where(high.shift(1) != 0, 1)
```

#### 暴露已有原语

`indicators/indicators.py` 已有 `body_ratio` / `upper_shadow_ratio` / `lower_shadow_ratio`（L1048-1083），但 `candlestick.py` 未使用。**无需新增函数**。

---

### 2.2 Layer 1 — 强化 `signals/base.py` 模板方法

将 `SignalBase` 从"注册器"升级为"骨架 + 钩子"模式，200+ 子类不再重写 `detect()`，改为重写 `_detect_impl()`。

#### 基类变更

```python
class SignalBase(ABC):
    # —— 已有 ——
    name: str; signal_type: str; description: str
    timeframe: str; tags: list[str]; param_grid: dict

    # —— 新增常量 ——
    STANDARD_COLUMNS = ["date", "type", "direction", "strength", "metadata"]

    # —— 新增模板方法（正式路径） ——
    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self._load_data(symbol, end_date)
        if df.empty or len(df) < self._min_lookback:
            return self._empty_result()
        self._validate_columns(df)
        try:
            result = self._detect_impl(df)
            return self._post_process(result)
        except Exception:
            logger.warning(f"{self.name} detect failed", exc_info=True)
            return self._empty_result()

    # 子类只实现这一个方法
    @abstractmethod
    def _detect_impl(self, df: pd.DataFrame) -> pd.DataFrame:
        ...

    # —— 共享工具方法 ——
    def _empty_result(self) -> pd.DataFrame:
        return pd.DataFrame(columns=self.STANDARD_COLUMNS)

    def _validate_columns(self, df: pd.DataFrame) -> None:
        needed = getattr(self, "required_columns", [])
        missing = [c for c in needed if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")

    def _make_signal(
        self, date, type_: str, direction: str, strength: float, metadata: dict = None
    ) -> dict:
        return dict(date=date, type=type_, direction=direction,
                    strength=max(0.0, min(1.0, float(strength))),
                    metadata=metadata or {})

    def _load_data(self, symbol: str, end_date: str | None) -> pd.DataFrame:
        # 默认从 data_source 取 OHLCV
        return self.data_source.get_stock_daily(symbol, ...)

    @property
    def _min_lookback(self) -> int:
        return getattr(self, "min_lookback", 30)

    # —— 钩子（可选覆盖） ——
    def _post_process(self, result: pd.DataFrame) -> pd.DataFrame:
        return result.sort_values("date").reset_index(drop=True)
```

#### 迁移策略

1. **Phase A — 共存期**：保留旧的 `detect()` 路径，新 `_detect_impl()` 与旧路径用 feature flag `ANALYSIS_NEW_SIGNAL_PIPELINE` 切换
2. **Phase B — 灰度**：跑 200+ 现有信号测试，建立黄金输出 baseline，新管线与旧管线按 `date, type, direction` 列做 diff
3. **Phase C — 切换默认**：默认启用新路径，旧路径保留 6 个月 deprecation 警告
4. **Phase D — 清理**：删除旧路径

#### 验证基线

```python
# tests/signals/test_base_template.py
def test_old_vs_new_pipeline(signal_class):
    """新/旧管线输出 diff < 1%（允许 strength ±1e-9 浮点差）。"""
    ...
```

---

### 2.3 Layer 2 — 新建 `signals/mtf_base.py`

```python
class MTFSignalBase(SignalBase):
    """multi_timeframe.py 4 个 MTF 信号的公共父类。

    子类只需实现 _mtf_signal_logic(daily, weekly) → pd.DataFrame。
    """

    def _get_weekly(self, df: pd.DataFrame) -> pd.DataFrame:
        """日线 → 周线重采样（已在模块级函数, 移入此类）。"""
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"])
        return df.resample("W-FRI", on="date").agg({
            "open": "first", "high": "max", "low": "min",
            "close": "last", "volume": "sum",
        }).dropna()

    def _align_weekly_to_daily(
        self, daily_idx: pd.Index, weekly_series: pd.Series
    ) -> pd.Series:
        """统一 weekly→daily 对齐。

        用 pd.merge_asof 替换 4 类 3 种实现（dict 遍历 / zip 遍历 / dict 反转）。
        """
        daily_df = pd.DataFrame({"date": daily_idx}).sort_values("date")
        weekly_df = weekly_series.reset_index()
        weekly_df.columns = ["date", "value"]
        weekly_df["date"] = pd.to_datetime(weekly_df["date"])
        aligned = pd.merge_asof(
            daily_df, weekly_df, on="date", direction="backward"
        )
        return aligned.set_index("date")["value"]

    def _prepare_mtf_data(
        self, df: pd.DataFrame, min_len: int
    ) -> tuple[pd.Series, pd.Series]:
        """统一数据准备：close + weekly_close + 列检查。"""
        df = df.copy()
        if "date" not in df.columns:
            df = df.reset_index()
        if len(df) < min_len:
            raise ValueError(f"Need at least {min_len} bars")
        weekly = self._get_weekly(df)
        close = df.set_index("date")["close"]
        weekly_close = weekly["close"]
        return close, weekly_close

    def _detect_impl(self, df: pd.DataFrame) -> pd.DataFrame:
        close, weekly_close = self._prepare_mtf_data(df, self._min_lookback)
        return self._mtf_signal_logic(df, close, weekly_close)

    @abstractmethod
    def _mtf_signal_logic(self, df, close, weekly_close) -> pd.DataFrame:
        ...
```

**收益**：4 个 MTF 子类的 weekly 对齐从 18 行循环变为 1 行 `merge_asof`，数据准备完全统一。

---

### 2.4 Layer 3 — 新建 `signals/composite_base.py`

```python
class CompositeSignalBase(SignalBase):
    """composite.py 聚合/组合信号的公共父类。

    子类只需实现 _aggregate_signals(combined: pd.DataFrame) → pd.DataFrame。
    """

    def __init__(self, signals: list[SignalBase], **kwargs):
        super().__init__(**kwargs)
        self._child_signals = signals

    def _collect_child_signals(
        self, symbol: str, end_date: str | None
    ) -> pd.DataFrame:
        """统一调用子信号 detect → concat → 排序。

        替换 MultiSignalConfirmSignal 与 EnsembleSignal 前 20 行重复。
        """
        parts = []
        for sig in self._child_signals:
            try:
                result = sig.detect(symbol, end_date)
                if not result.empty:
                    parts.append(result)
            except Exception:
                logger.warning(f"Child signal {sig.name} failed", exc_info=True)
        if not parts:
            return self._empty_result()
        combined = pd.concat(parts, ignore_index=True)
        return combined.sort_values("date").reset_index(drop=True)

    def _detect_impl(self, df: pd.DataFrame) -> pd.DataFrame:
        # 子类被传入 symbol/end_date, df 在这里无用
        # — 真正的入口在 run_detect()
        raise NotImplementedError("Use run_detect() instead")

    def run_detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        combined = self._collect_child_signals(symbol, end_date)
        if combined.empty:
            return self._empty_result()
        grouped = combined.groupby("date")
        result = self._aggregate_signals(grouped)
        return self._post_process(result)

    @abstractmethod
    def _aggregate_signals(self, grouped) -> pd.DataFrame:
        ...


class FactorScoreSignalBase(SignalBase):
    """因子加权分数的公共父类。

    子类只需实现 _factor_weights() → dict[str, float]。
    """
    def _load_factor_panel(self, factors: list[str]) -> pd.DataFrame:
        ...

    def _rolling_zscore(self, panel: pd.DataFrame, window: int = 252) -> pd.DataFrame:
        ...

    def _weighted_score(self, factors_df: pd.DataFrame, weights: dict) -> pd.Series:
        ...

    def _detect_impl(self, df: pd.DataFrame) -> pd.DataFrame:
        # 类似 FactorScoreSignal 逻辑
        ...
```

---

### 2.5 Layer 4 — 文件级清理（行为不变，机械搬移）

| # | 操作 | 文件 | 说明 |
|---|------|------|------|
| A | 删除 `EMACrossSignal`，合并到 `MACrossSignal` | `cross.py:16-96` | 完全重复，`MACrossSignal(ma_type="ema")` 等价 |
| B | 把 `RSISignal` 从 `cross.py` 移到 `extreme.py` | `cross.py:376-452` | 它是 `signal_type="extreme"`，非 cross |
| C | `intraday_signals.py` 改用 `cross_up/down` | `intraday_signals.py:64,82,167` | 现成原语 |
| D | `CompositeRegimeSignal` 继承 `CompositeSignalBase` | `regime_composite.py` | 信号体系外的孤儿 |
| E | `candlestick.py` 改 import `indicators.body_ratio` | `candlestick.py:42-48` | 已有原语未用 |

---

## 3. 执行顺序

```
Phase 1 (1 周)  Layer 0: indicators 下沉原语
                → 纯新增，零风险，不破坏现有行为

Phase 2 (1 周)  Layer 4: 文件级清理
                → 机械搬移，各改一个提交
                → D 项（CompositeRegimeSignal）先建立测试 baseline

Phase 3 (2 周)  Layer 1: SignalBase 模板方法
                → 建立黄金输出 baseline
                → feature flag 灰度
                → 逐个迁移子类到 _detect_impl

Phase 4 (1 周)  Layer 2: MTFBase
                → 新建一个父类，改 4 个子类
                → merge_asof 逐日对拍

Phase 5 (1 周)  Layer 3: CompositeBase
                → 新建一个父类，改 4 个子类
                → 20 行样板归并

Phase 6 (持续)  修补子类，逐个迁移到 _detect_impl
                → 按 signal_type 分组，每组提一个 PR
```

---

## 4. 风险与验证

| 风险 | 概率 | 验证方法 |
|------|------|----------|
| SignalBase 改造破坏 200+ 子类 | 高 | 建立"黄金输出" baseline；新旧管线并行跑 1 个月，diff 比对 |
| `_find_local_extrema` 严格 vs 宽松丢失 | 中 | 用 `strict` 参数保留；divergence=True, volume_signals=False |
| MTF 改用 `merge_asof` 边界差 | 低 | 构造跨周边界 fixture（周五/周一数据），逐行对拍 |
| Composite 排序差异 | 低 | 对拍 `date, type, direction`，允许 strength ±1e-9 |
| 测试覆盖不够 | 中 | Phase 3 前补 `tests/signals/test_base_template.py`，覆盖空数据/列缺/异常路径 |

### 验证命令

```bash
# 黄金输出 baseline
analysis-v2 signal run --signal EMACross --symbol 000001.SZ --save-baseline tests/baselines/

# 新管线 vs baseline diff
analysis-v2 signal run --signal EMACross --symbol 000001.SZ --compare-baseline

# 全信号回归
pytest tests/signals/ -v --run-signal-regression
```

---

## 5. 设计决策记录

| 决策 | 选项 | 选择 |
|------|------|------|
| strength 公式统一 | A.统一公式 / B.保留差异 | **B 保留差异** — ADX 用阈值比例、DMI 用 DI 差、SAR 用价差，强行统一丢失语义 |
| support_resistance 合并 | A.统一抽象层 / B.保留 5 种独立 | **B 保留** — HHV/LLV、Camarilla、Fibonacci、整数关口是算法不同，抽象层增加复杂度 |
| patterns.py 形态合并 | A.统一抽象 / B.保留独立 | **B 保留** — 头肩、三角、岛形是完全不同的图形识别算法 |
| 不提前改上层 | A.同步改 timing_engine / B.先只改 signals | **B 先只改 signals** — signals 稳定后再看 timing_engine |

---

## 6. 已知偏差

- `CompositeRegimeSignal`（`regime_composite.py`）当前完全独立，不继承 `SignalBase`，Phase 2 先做兼容性封装再迁移
- `volatility_signals.py` 存在与 `trend_signals.py` 类似模式（阈值 + 状态判定），但 Phase 3-6 时才评估是否纳入统一抽象
