# 信号体系设计开发文档
> **状态**: 活跃 | **类别**: 领域设计 | **更新**: 2026-07-02

> 范围：仅信号模块（`analysis_v2/signals/`），不动架构、不动 base 类、不动 registry。
> 现状：158 个已注册信号（截至 2026-05-20）（日级 143 + 分钟级 15）+ 12 个待实现事件信号 + 4 个待实现 K 线模式。
> 目的：把"哪些信号要实现、怎么实现、谁来测"沉淀到一份文档，新人按文档就能开干。

---

## 0. 阅读对象 & 不动红线

| 项 | 内容 |
|---|---|
| 阅读对象 | 想加新信号 / 改现有信号 / 调参扫参的研发 |
| 不动的东西 | `SignalBase`、`SignalRegistry`、`SignalDetector`、`__init__.py` 中已有的导出（除非新增） |
| 可以加的东西 | 在 `signals/<domain>.py` 加新类、新文件、新测试；CLI / evaluator 调用方式不变 |

**为什么"只做信号不动架构"**：
- 现存 154 个信号（截至 2026-05-20）在 `SignalBase` 接口下已经可发现、可注册、可运行
- 改架构会牵连 `factor_batch`、CLI、回测组件、整套测试，回报/成本不划算
- 新信号照 `SignalBase` 加就行，符合 **AGENTS.md** 的"最小改动"原则

---

## 1. 信号接口契约（现状，已固定）

### 1.1 `SignalBase` 必填项

```python
class MySignal(SignalBase):
    name        = "my_signal"            # snake_case，全局唯一
    signal_type = "candlestick"          # 见 §3 分类字典
    description = "我的信号中文描述"     # 必须包含中文（test_signals_attributes 会卡）
    timeframe   = "daily"                # "daily" / "intraday" / "minute"

    def __init__(self, param1=默认, ..., data_source=None):
        super().__init__(data_source)
        ...

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        ...
```

### 1.2 `detect()` 返回表固定 5 列

| 列 | 类型 | 说明 |
|---|---|---|
| `date` | str / Timestamp | 信号发生日 |
| `type` | str | 信号子类型标识 |
| `direction` | `"buy"` / `"sell"` / `"hold"` | 方向 |
| `strength` | float ∈ [0, 1] | 强度 |
| `metadata` | dict | 中间计算值（zscore、threshold、vol_ratio 等） |

**约定**：
- 没信号就返回空 DataFrame（**不要**填 0 / 占位行）
- `metadata` 用 dict，不要塞 numpy / pandas 对象（防序列化问题）
- 异常必须 try/except 后返回空表（`SignalDetector` 默认 swallow）

### 1.3 必带的 4 个类属性（CI 会卡）

```python
test_signals_attributes.py 强制要求:
- name        : 非空 snake_case
- signal_type : 非空
- description : 非空 + 含中文
- 名字全局唯一
```

---

## 2. 新增一个信号的完整工序

### 2.1 Step 1 — 选文件位置

按 `signal_type` 归类到对应文件，无对应文件就新建：

| signal_type 域 | 文件 |
|---|---|
| `candlestick` | `candlestick.py` |
| `cross` | `cross.py` |
| `extreme` | `extreme.py` |
| `breakthrough` | `breakthrough.py` |
| `sr` (支撑阻力) | `support_resistance.py` |
| `divergence` | `divergence.py` |
| `trend` | `trend_signals.py` |
| `volatility` | `volatility_signals.py` |
| `volume_flow` | `volume_signals.py` |
| `regime` | `regime.py` |
| `timing` | `rsrs.py` |
| `cross_sectional` | `cross_sectional.py` |
| `multi_tf` | `multi_timeframe.py` |
| `event` | `events.py` |
| `fundamental` | `fundamental.py` |
| `smart_money` | `smart_money.py` |
| `sentiment` | `sentiment.py` |
| `news` | `news_signals.py` |
| `calendar` | `calendar.py` |
| `hedging` | `hedging.py` |
| `composite` | `composite.py` |
| `market_breadth` | `market_breadth.py` |
| `pattern` | `patterns.py` |
| `intraday` | `intraday_signals.py` |
| `minute` | `minute_signals.py` |

### 2.2 Step 2 — 写代码（参考模板）

```python
"""<域>信号模块

新增信号: <Name>Signal — <一句话描述>
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..indicators import <需要的指标>
from .base import SignalBase

logger = logging.getLogger(__name__)

_EMPTY = pd.DataFrame(columns=["date", "type", "direction", "strength", "metadata"])


class MyNewSignal(SignalBase):
    """<类 docstring：参数、触发条件、典型用法>"""

    name = "my_new_signal"
    signal_type = "candlestick"
    description = "我的新信号中文说明"
    timeframe = "daily"
    param_grid = {"window": [10, 20, 30]}   # 可选：扫参建议范围

    def __init__(self, window: int = 20, data_source=None):
        super().__init__(data_source)
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        self.window = window

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        signals = []
        try:
            df = self.data_source.get_stock_daily(
                symbol, end_date=end_date, count=self.window + 10
            )
            if df.empty or len(df) < self.window:
                return _EMPTY

            if "close" not in df.columns:
                return _EMPTY

            close = df["close"]
            <指标计算>
            <触发判断>

            for i in range(...):
                if <条件>:
                    signals.append({
                        "date": ...,
                        "type": "<type_name>",
                        "direction": "buy" or "sell" or "hold",
                        "strength": float(np.clip(...)),
                        "metadata": {...},
                    })
        except Exception as e:
            logger.warning("MyNewSignal detect failed for %s: %s", symbol, e)
            return _EMPTY

        if signals:
            return pd.DataFrame(signals).sort_values("date").reset_index(drop=True)
        return _EMPTY
```

### 2.3 Step 3 — 注册到 `__init__.py`

打开 `analysis_v2/signals/__init__.py`，加两处：

1. import 段加入新类：
   ```python
   from .<file> import MyNewSignal
   ```
2. `__all__` 列表里追加：
   ```python
   "MyNewSignal",
   ```

### 2.4 Step 4 — 写测试（pytest 模式）

参考 `tests/test_signals_direction_consistency.py`：

```python
# tests/test_signals_my_new.py
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock
from analysis_v2.signals.<file> import MyNewSignal


def _make_ohlcv(n=200, seed=42):
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range("2023-06-01", periods=n)
    close = 100 * np.exp(np.cumsum(rng.randn(n) * 0.02))
    high = close * (1 + rng.rand(n) * 0.03)
    low  = close * (1 - rng.rand(n) * 0.03)
    open_p = close * (1 + rng.randn(n) * 0.01)
    vol  = rng.randint(1000000, 10000000, n)
    return pd.DataFrame({"open": open_p, "high": high, "low": low,
                         "close": close, "volume": vol}, index=dates)


class TestMyNewSignal:
    def test_attributes(self):
        assert MyNewSignal.name == "my_new_signal"
        assert MyNewSignal.signal_type == "candlestick"
        assert "中文" in MyNewSignal.description

    def test_detect_returns_correct_schema(self):
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = _make_ohlcv()
        s = MyNewSignal(window=20)
        s._data_source = mock_ds
        result = s.detect("000001.SZ", end_date="2024-01-15")
        assert list(result.columns) == ["date","type","direction","strength","metadata"]
        assert result["direction"].isin(["buy","sell","hold"]).all()

    def test_empty_dataframe_when_short(self):
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        s = MyNewSignal(window=20)
        s._data_source = mock_ds
        result = s.detect("000001.SZ")
        assert result.empty
```

跑测试：
```bash
uv run pytest tests/test_signals_my_new.py -v
```

### 2.5 Step 5 — 跑全局回归（防命名冲突）

```bash
uv run pytest tests/test_signals_attributes.py -v
uv run pytest tests/test_signals_base.py -v
uv run pytest tests/test_signals_direction_consistency.py -v
```

如果新信号的 `name` 撞了已有信号 → 上一步会失败；改了 `signal_type` 字典不在上表 → 仍能跑但要更新 §3 分类。

### 2.6 Step 6 — 入档

更新本文档对应章节（§3.x）的"已实现"标记 → "已实现"。

---

## 3. 全量信号清单（154 现有 + 12 待实现 + 4 模式待实现）

### 3.0 信号状态图例

- ✅ **已实现** — 已在 `signals/` 中、注册成功、有测试
- 🆕 **待实现** — 数据源就绪，需要新建 `SignalBase` 子类
- 🚧 **待实现 (模式)** — 需要写识别算法，无对应数据源

### 3.1 日级 K 线/价格行为（25 ✅）

| 状态 | 信号 | 类 | 关键参数 | 触发条件 |
|---|---|---|---|---|
| ✅ | `golden_cross` | `GoldenCrossSignal` | `fast=5, slow=20, ma_type=ema` | 快上穿慢均线 |
| ✅ | `death_cross` | `DeathCrossSignal` | `fast=5, slow=20, ma_type=ema` | 快下穿慢均线 |
| ✅ | `ma_cross` | `MACrossSignal` | `fast=5, slow=20` | SMA 金叉/死叉 |
| ✅ | `ema_cross` | `EMACrossSignal` | `fast=12, slow=26` | EMA 金叉/死叉 |
| ✅ | `macd_cross` | `MACDSignal` | `12,26,9` | MACD 金叉/死叉 |
| ✅ | `vmacd_cross` | `VMACDCrossSignal` | `fast=12, slow=26` | VMACD 0 轴穿越 |
| ✅ | `rsi_signal` | `RSISignal` | `window=14, ob=70, os=30` | RSI 超买/超卖 |
| ✅ | `gap_up` | `GapUpSignal` | — | 今低 > 昨高 |
| ✅ | `gap_down` | `GapDownSignal` | — | 今高 < 昨低 |
| ✅ | `three_rising_candles` | `ThreeRisingCandlesSignal` | — | 连续 3 阳 |
| ✅ | `three_falling_candles` | `ThreeFallingCandlesSignal` | `min_body_ratio=0.0` | 连续 3 阴 |
| ✅ | `bullish_candle` | `BullishCandleSignal` | `min_body_ratio=0.0` | 单日收阳 |
| ✅ | `w_pattern` | `WPatternSignal` | 详见 `w_pattern.py` | W 底形态 |
| ✅ | `doji` | `DojiSignal` | `body_ratio=0.1, shadow_imbalance=2.0` | 十字星（墓碑/蜻蜓/中性） |
| ✅ | `hammer` | `HammerSignal` | `body_ratio=0.3` | 锤头线 |
| ✅ | `hanging_man` | `HangingManSignal` | `body_ratio=0.3` | 上吊线 |
| ✅ | `shooting_star` | `ShootingStarSignal` | `body_ratio=0.3` | 射击之星 |
| ✅ | `inverted_hammer` | `InvertedHammerSignal` | `body_ratio=0.3` | 倒锤头 |
| ✅ | `engulfing` | `EngulfingSignal` | — | 阳包阴 / 阴包阳 |
| ✅ | `harami` | `HaramiSignal` | — | 孕线 |
| ✅ | `morning_star` | `MorningStarSignal` | `body_ratio=0.3` | 晨星 |
| ✅ | `evening_star` | `EveningStarSignal` | `body_ratio=0.3` | 暮星 |
| ✅ | `piercing_line` | `PiercingLineSignal` | `body_ratio=0.5` | 刺透线 |
| ✅ | `dark_cloud_cover` | `DarkCloudCoverSignal` | `body_ratio=0.5` | 乌云盖顶 |
| ✅ | `three_wb` | `ThreeWhiteBlackSignal` | — | 三白兵/三黑鸦 |

### 3.2 日级 极值（4 ✅）

| 状态 | 信号 | 类 | 关键参数 | 触发条件 |
|---|---|---|---|---|
| ✅ | `bias_extreme` | `BIASExtremeSignal` | `window=6, ob=5, os=-5` | 乖离率超买/超卖 |
| ✅ | `kdj_signal` | `KDJSignal` | `n=9, m1=3, m2=3, ob=80, os=20` | KDJ 超买/超卖 + 金叉 |
| ✅ | `wr_signal` | `WRSignal` | `window=14, ob=-20, os=-80` | WR 超买/超卖 |
| ✅ | `cci_signal` | `CCISignal` | `window=14, ob=100, os=-100` | CCI 超买/超卖 |

### 3.3 日级 突破（4 ✅）

| 状态 | 信号 | 类 | 关键参数 | 触发条件 |
|---|---|---|---|---|
| ✅ | `breakout` | `BreakoutSignal` | `window=20` | 收盘创 N 日新高/新低 |
| ✅ | `boll_breakout` | `BollingerBreakoutSignal` | `window=20, num_std=2.0` | 突破布林带 |
| ✅ | `volume_breakout` | `VolumeBreakoutSignal` | `window=20, multiplier=2.0, direction=both` | 量能突破/缩量 |
| ✅ | `highlow` | `HighLowSignal` | `window=20` | 突破 N 日 high/low |

### 3.4 日级 支撑阻力（5 ✅）

| 状态 | 信号 | 类 | 关键参数 | 触发条件 |
|---|---|---|---|---|
| ✅ | `support_bounce` | `SupportBounceSignal` | `window=20, tolerance=0.02` | 触及 N 日低点后反弹 |
| ✅ | `resistance_break` | `ResistanceBreakSignal` | `window=20, tolerance=0.02` | 突破 N 日高点 |
| ✅ | `pivot_points` | `PivotPointSignal` | — | 枢轴点支撑/阻力位 |
| ✅ | `fib_retrace` | `FibonacciRetraceSignal` | `lookback=60` | 价格触及 0.382/0.618 回撤位 |
| ✅ | `round_number` | `RoundNumberSignal` | `tolerance=0.005` | 价格接近整数关口 |

### 3.5 日级 背离（2 ✅）

| 状态 | 信号 | 类 | 关键参数 | 触发条件 |
|---|---|---|---|---|
| ✅ | `rsi_divergence` | `RSIDivergenceSignal` | `window=14, lookback=30` | RSI 顶/底背离 |
| ✅ | `macd_divergence` | `MACDDivergenceSignal` | `12,26,9` | MACD 顶/底背离 |

### 3.6 日级 趋势（8 ✅）

| 状态 | 信号 | 类 | 关键参数 | 触发条件 |
|---|---|---|---|---|
| ✅ | `adx_trend` | `ADXTrendSignal` | `window=14, threshold=25` | ADX 趋势 |
| ✅ | `dmi_cross` | `DMICrossSignal` | `window=14` | ±DI 交叉 |
| ✅ | `sar_reversal` | `SARReversalSignal` | `step=0.02, max_step=0.2` | SAR 翻转 |
| ✅ | `trix_signal` | `TRIXSignal` | `window=12, signal=9` | TRIX + 信号线 |
| ✅ | `aroon` | `AroonSignal` | `window=25` | Aroon 向上/向下/交叉 |
| ✅ | `super_trend` | `SuperTrendSignal` | `atr_period=10, mult=3.0` | SuperTrend 翻转 |
| ✅ | `ichimoku` | `IchimokuSignal` | `tenkan=9, kijun=26, senkou=52` | 一目均衡表 |
| ✅ | `donchian` | `DonchianChannelSignal` | `window=20` | Donchian 通道 |

### 3.7 日级 波动率（6 ✅）

| 状态 | 信号 | 类 | 关键参数 | 触发条件 |
|---|---|---|---|---|
| ✅ | `vol_regime` | `VolatilityRegimeSignal` | `lookback=250, window=20` | 年化 vol 历史分位 |
| ✅ | `fear_index` | `VIXStyleSignal` | — | 跌停比/涨停比 |
| ✅ | `vol_term` | `VolatilityTermSignal` | `short=10, long=30` | 短/长 vol 比 |
| ✅ | `vol_breakout` | `VolatilityBreakoutSignal` | `bb_window, num_std, squeeze_window` | 布林带收口后扩张 |
| ✅ | `tail_risk` | `TailRiskSignal` | `std_mult=3.0, reversal_lookback=5` | 单日暴跌 3σ |
| ✅ | `relative_vol` | `RVOLSignal` | `lookback=22` | 量比异常 |

### 3.8 日级 成交量/资金流（8 ✅）

| 状态 | 信号 | 类 | 关键参数 | 触发条件 |
|---|---|---|---|---|
| ✅ | `obv_divergence` | `OBVDivergenceSignal` | `window=14, lookback=30` | OBV 背离 |
| ✅ | `mfi_extreme` | `MFIExtremeSignal` | `window=14, ob=80, os=20` | MFI 超买/超卖 |
| ✅ | `cmf` | `CMFSignal` | `window=20, ob=0.2, os=-0.2` | Chaikin MF |
| ✅ | `volume_climax` | `VolumeClimaxSignal` | 详见 `volume_signals.py` | 天量+大涨/大跌 |
| ✅ | `volume_ratio` | `VolumeRatioSignal` | `ma_window=20, upper=1.5, lower=0.5` | 量比异动 |
| ✅ | `turnover_burst` | `TurnoverAnomalySignal` | `window=20, factor=2.0` | 换手率爆发 |
| ✅ | `vpt_signal` | `VolumePriceTrendSignal` | 详见 `volume_signals.py` | 量价趋势 |
| ✅ | `acc_dist` | `AccumDistSignal` | — | 累积/派发 |

### 3.9 日级 市场状态（2 ✅）

| 状态 | 信号 | 类 | 关键参数 | 触发条件 |
|---|---|---|---|---|
| ✅ | `regime_volatility` | `RegimeVolatilitySignal` | `short=20, long=60, threshold=1.2` | 短/长 vol 比 |
| ✅ | `regime_trend` | `RegimeTrendSignal` | `window=20, adx_threshold=25` | ADX + 均线排列 |

### 3.10 日级 择时（2 ✅）

| 状态 | 信号 | 类 | 关键参数 | 触发条件 |
|---|---|---|---|---|
| ✅ | `rsrs` | `RSRSSignal` | `window=18, upper=0.7, lower=-0.7` | RSRS 标准化 β |
| ✅ | `rsrs_index` | `RSRSIndexSignal` | `window=18, upper=0.7, lower=-0.7` | 同上，在指数上计算 |

### 3.11 日级 截面（6 ✅）

| 状态 | 信号 | 类 | 关键参数 | 触发条件 |
|---|---|---|---|---|
| ✅ | `ind_momentum` | `IndustryMomentumSignal` | `window=20, top_pct=0.2` | 行业前/后 20% 动量 |
| ✅ | `sector_relative` | `SectorRelativeSignal` | `window=20` | 个股相对行业超额 |
| ✅ | `limit_up_down` | `LimitUpDownSignal` | — | 涨停/跌停 |
| ✅ | `north_flow` | `NorthFlowSignal` | `window=5` | 北向资金净流入/出异常 |
| ✅ | `institutional_flow` | `InstitutionalFlowSignal` | `window=20` | 机构调研密集 |
| ✅ | `concept_rotation` | `ConceptRotationSignal` | `window=5, top_n=5` | 概念板块轮动强度排名突变 |

### 3.12 日级 多周期（4 ✅）

| 状态 | 信号 | 类 | 关键参数 | 触发条件 |
|---|---|---|---|---|
| ✅ | `mtf_ma_cross` | `MTFCrossSignal` | `fast=5, slow=20` | 日+周均线共振 |
| ✅ | `mtf_rsi` | `MTFRSISignal` | `window=14` | 日+周 RSI 共振 |
| ✅ | `mtf_macd` | `MTFMACDSignal` | `12,26,9` | 日+周 MACD 共振 |
| ✅ | `mtf_boll` | `MTFBollingerSignal` | `window=20, num_std=2` | 日+周布林带共振 |

### 3.13 日级 事件驱动（7 ✅ + 4 ✅）

**已实现 11：**

| 状态 | 信号 | 类 | 关键参数 | 触发条件 |
|---|---|---|---|---|
| ✅ | `earnings_drift` | `EarningsCalendarSignal` | `pre=10, post=5, lookback=90` | 财报前后趋势/缺口 |
| ✅ | `dividend_ex` | `DividendExDateSignal` | `min_yield=0.02, window=60` | 除权除息填权 |
| ✅ | `restricted_unlock` | `RestrictedUnlockSignal` | `window=20, unlock_pct=0.05` | 限售解禁抛压 |
| ✅ | `share_repurchase` | `ShareRepurchaseSignal` | `threshold_pct=0.03` | 股票回购公告 |
| ✅ | `high_pledge` | `EquityPledgeSignal` | `pledge_pct=0.5, warning_drop=0.3` | 股权质押强平风险 |
| ✅ | `corp_action` | `CorpActionSignal` | — | ST/摘帽/改名 |
| ✅ | `management_holdings_change` | `ManagementHoldingsChangeSignal` | `threshold_pct=0.001, window=20` | 管理层净增持集群 |
| ✅ | `dividend_plan_high_ratio` | `DividendPlanHighRatioSignal` | `dividend_threshold=0.05` | 高分红率预案 |
| ✅ | `performance_express_surprise` | `PerformanceExpressSurpriseSignal` | `growth_threshold=0.2` | 业绩超预期 |
| ✅ | `shareholder_concentration_change` | `ShareholderConcentrationChangeSignal` | `pct_threshold=0.05` | 股东集中度突变 |
| ✅ | `market_anomaly` | `MarketAnomalySignal` | `window=5` | 市场异动检测 |

### 3.14 日级 基本面（11 ✅）

**已实现 11：**

| 状态 | 信号 | 类 | 关键参数 | 触发条件 |
|---|---|---|---|---|
| ✅ | `peg_signal` | `PEGSignal` | — | PEG < 1 / > 2 |
| ✅ | `pe_percentile` | `PERatioSignal` | `lookback=252` | PE 历史分位 |
| ✅ | `pb_percentile` | `PBRatioSignal` | `lookback=252` | PB 历史分位 |
| ✅ | `roe_signal` | `ROEExtremeSignal` | `window=4` | ROE 高/低分位 |
| ✅ | `earnings_surprise` | `EarningsSurpriseSignal` | `std_mult=1.5` | 财报超预期 |
| ✅ | `cf_quality` | `CashFlowQualitySignal` | — | 现金流质量评分 |
| ✅ | `fin_health` | `FinancialHealthSignal` | — | Altman Z 综合评分 |
| ✅ | `revenue_composition_change` | `RevenueCompositionChangeSignal` | `threshold_pct=0.1, window=4` | 收入构成品类/区域结构突变 |
| ✅ | `performance_forecast_surprise` | `PerformanceForecastSurpriseSignal` | `std_mult=1.5` | 预增/预减公告 |
| ✅ | `analyst_upgrade_cluster` | `AnalystUpgradeClusterSignal` | `window=30, min_upgrades=3` | 评级上调集群 |
| ✅ | `audit_opinion_warning` | `AuditOpinionWarningSignal` | — | 非标审计意见 |

### 3.15 日级 聪明钱（6 ✅）

| 状态 | 信号 | 类 | 关键参数 | 触发条件 |
|---|---|---|---|---|
| ✅ | `dragon_tiger` | `DragonTigerSignal` | `net_buy_rank=5` | 龙虎榜机构席位净买入 |
| ✅ | `block_deal` | `BlockDealSignal` | `premium_threshold=0.02` | 大宗交易溢价/折价 |
| ✅ | `margin_balance` | `MarginBalanceSignal` | `window=10, threshold=0.1` | 融资余额增幅 |
| ✅ | `north_stock` | `NorthFlowStockSignal` | `window=5` | 北向资金个股持仓变化 |
| ✅ | `inst_holding` | `InstitutionalHoldingSignal` | `window=20` | 机构持仓变化 |
| ✅ | `insider_trade` | `InsiderTradeSignal` | `window=60` | 股东增减持 |

### 3.16 日级 市场情绪（6 ✅）

| 状态 | 信号 | 类 | 关键参数 | 触发条件 |
|---|---|---|---|---|
| ✅ | `crowding_ratio` | `CrowdingRatioSignal` | `threshold_pct=0.05` | 成交额前 5% 占比 |
| ✅ | `gisi` | `GISISignal` | — | 投资者情绪指数 |
| ✅ | `fed_model` | `FedModelSignal` | — | 股债性价比 |
| ✅ | `graham_index` | `GrahamIndexSignal` | — | 格雷厄姆指数 |
| ✅ | `below_net` | `BelowNetRatioSignal` | — | 破净占比 |
| ✅ | `new_high_ratio` | `NewHighRatioSignal` | — | 创新高/新低比例 |

### 3.17 日级 新闻（18 ✅）

| 状态 | 信号 | 类 | 关键参数 | 触发条件 |
|---|---|---|---|---|
| ✅ | `news_burst` | `NewsBurstSignal` | `threshold=2.0` | 新闻量爆发 |
| ✅ | `news_drought` | `NewsDroughtSignal` | `min_days=5` | 新闻真空 |
| ✅ | `sentiment_surge` | `SentimentSurgeSignal` | `zscore=2.0` | 情感突变 |
| ✅ | `sentiment_crash` | `SentimentCrashSignal` | `zscore=-2.0` | 情感突负 |
| ✅ | `sentiment_reversal` | `SentimentReversalSignal` | — | 情感逆转 |
| ✅ | `hot_stock_entry` | `HotStockEntrySignal` | — | 进入热门股 |
| ✅ | `hot_stock_exit` | `HotStockExitSignal` | — | 退出热门股 |
| ✅ | `analyst_upgrade` | `AnalystUpgradeSignal` | — | 分析师上调 |
| ✅ | `analyst_downgrade` | `AnalystDowngradeSignal` | — | 分析师下调 |
| ✅ | `analyst_cover_init` | `AnalystCoverInitSignal` | — | 首次覆盖 |
| ✅ | `insider_cluster_buy` | `InsiderClusterBuySignal` | `min_buyers=3, window=20` | 管理层集体增持 |
| ✅ | `insider_large_sell` | `InsiderLargeSellSignal` | `threshold_pct=0.01` | 管理层大额减持 |
| ✅ | `major_contract` | `MajorContractSignal` | — | 重大合同 |
| ✅ | `performance_warning` | `PerformanceWarningSignal` | — | 业绩预警 |
| ✅ | `announcement_burst` | `AnnouncementBurstSignal` | `threshold=2.0` | 公告量爆发 |
| ✅ | `policy_benefit` | `PolicyBenefitSignal` | — | 政策利好 |
| ✅ | `policy_risk` | `PolicyRiskSignal` | — | 政策风险 |
| ✅ | `realtime_news_spike` | `RealtimeNewsSpikeSignal` | — | 实时新闻尖峰 |

### 3.18 日级 日历（5 ✅）

| 状态 | 信号 | 类 | 关键参数 | 触发条件 |
|---|---|---|---|---|
| ✅ | `month_effect` | `MonthEffectSignal` | — | 月头/月末 |
| ✅ | `weekday_effect` | `WeekdayEffectSignal` | — | 周几效应 |
| ✅ | `pre_holiday` | `PreHolidaySignal` | — | 节前效应 |
| ✅ | `expiration_day` | `ExpirationDaySignal` | — | 衍生品到期日 |
| ✅ | `seasonal` | `SeasonalPatternSignal` | `window=20` | 季节性 |

### 3.19 日级 对冲/配对（5 ✅）

| 状态 | 信号 | 类 | 关键参数 | 触发条件 |
|---|---|---|---|---|
| ✅ | `pairs_coint` | `PairsCointegrationSignal` | `window=60, entry_z=2.0` | 配对协整 |
| ✅ | `spread_mr` | `SpreadMeanReversionSignal` | `window=20, entry_z=2.0` | 价差均值回归 |
| ✅ | `ratio_spread` | `RatioSpreadSignal` | `window=20, leg2_symbol` | 比率价差 |
| ✅ | `sector_hedge` | `SectorHedgeSignal` | `window=60` | 行业对冲比率 |
| ✅ | `beta_hedge` | `BetaHedgeSignal` | `window=60` | β 对冲比率 |

### 3.20 日级 复合（5 ✅）

| 状态 | 信号 | 类 | 关键参数 | 触发条件 |
|---|---|---|---|---|
| ✅ | `multi_confirm` | `MultiSignalConfirmSignal` | `min_agree=2` | 多信号同向 |
| ✅ | `factor_score` | `FactorScoreSignal` | — | 因子加权打分 |
| ✅ | `regime_cond` | `RegimeConditionalSignal` | — | 市场状态条件过滤 |
| ✅ | `risk_budget` | `RiskBudgetSignal` | — | 风险预算分配 |
| ✅ | `ensemble` | `EnsembleSignal` | — | 集成信号 |

### 3.21 日级 市场广度（7 ✅）

| 状态 | 信号 | 类 | 关键参数 | 触发条件 |
|---|---|---|---|---|
| ✅ | `adl_divergence` | `AdvanceDeclineSignal` | `lookback=60` | ADL 与指数背离 |
| ✅ | `mcclellan` | `McClellanOscSignal` | — | McClellan 振荡器 |
| ✅ | `stocks_above_ma` | `StocksAboveMASignal` | `ma_period=50` | 站上均线比例 |
| ✅ | `new_high_low` | `NewHighLowRatioSignal` | — | 新高/新低比 |
| ✅ | `breadth_thrust` | `MarketBreadthThrust` | `lookback=10` | 广度推力 |
| ✅ | `trin_arms` | `TRINSignal` | `lookback=20` | TRIN/Arms |
| ✅ | `industry_new_high_low` | `IndustryNewHighLowSignal` | `window=20` | 行业层面新高/新低计数比 |

### 3.22 日级 模式（1 ✅ + 4 🚧）

**已实现 1：**

| 状态 | 信号 | 类 | 关键参数 | 触发条件 |
|---|---|---|---|---|
| ✅ | `w_pattern` | `WPatternSignal` | 详见 `w_pattern.py` | W 底 |

**🚧 待实现 4（需写识别算法）：**

| 状态 | 信号 | 触发条件 | 实现要点 |
|---|---|---|---|
| 🚧 | `head_shoulders_top` | 头肩顶：左肩/头/右肩 + 颈线跌破 | 局部高+局部低交替，回看 60 日 |
| 🚧 | `head_shoulders_bottom` | 头肩底 + 颈线突破 | 同上，方向反过来 |
| 🚧 | `triangle_breakout` | 收敛三角 + 突破 | 高点下移+低点抬升+突破 |
| 🚧 | `island_reversal` | 岛形反转：两个跳空夹一段 | 2 日内 gap up + gap down |

---

## 4. 分钟级信号（15 ✅）

### 4.1 5 分钟镜像（5 ✅）

| 状态 | 信号 | 类 | 关键参数 | 触发条件 |
|---|---|---|---|---|
| ✅ | `minute_ma_cross` | `MinuteMACrossSignal` | `fast=5, slow=20` | 5分钟 SMA 金叉/死叉 |
| ✅ | `minute_rsi` | `MinuteRSISignal` | `14, ob=70, os=30` | 5分钟 RSI |
| ✅ | `minute_macd` | `MinuteMACDSignal` | `12,26,9` | 5分钟 MACD |
| ✅ | `minute_bollinger` | `MinuteBollingerBreakoutSignal` | `window=20, num_std=2` | 5分钟布林带 |
| ✅ | `minute_volume_breakout` | `MinuteVolumeBreakoutSignal` | `window=20, multiplier=2.0` | 5分钟量能爆发 |

### 4.2 日内专用（10 ✅）

| 状态 | 信号 | 类 | 关键参数 | 触发条件 |
|---|---|---|---|---|
| ✅ | `vwap` | `IntradayVWAPSignal` | `std_mult=2.0, lookback=20` | VWAP 穿越 + 偏差通道 |
| ✅ | `intraday_momentum` | `IntradayMomentumSignal` | `window=6, ob=3%, os=-3%` | 当日 ROC + 零轴穿越 |
| ✅ | `volume_profile` | `VolumeProfileSignal` | `bins=15, va_pct=0.70, lookback=12` | POC 偏移 + VAH/VAL 突破 |
| ✅ | `intraday_breakout` | `IntradayBreakoutSignal` | `lookback=6, conf_bars=2` | 日内突破前 N 根区间 |
| ✅ | `intraday_mtf` | `IntradayMTFSignal` | `fast=5, slow=20` | 5-15-30min 多周期共振 |
| ✅ | `intraday_opening_gap` | `IntradayOpeningGapSignal` | `gap_pct=0.01, retrace_pct=0.5` | 开盘缺口回补 |
| ✅ | `intraday_volume_spike` | `IntradayVolumeSpikeSignal` | `window=6, mult=2.0, min_bars=3` | 单根量能爆发 |
| ✅ | `intraday_time_pattern` | `IntradayTimePatternSignal` | — | 日内固定时间窗口 |
| ✅ | `intraday_pullback` | `IntradayPullbackSignal` | `up_threshold=0.02, pullback_pct=0.5` | 急涨后回踩 |
| ✅ | `intraday_liquidity` | `IntradayAmihudLiquiditySignal` | `lookback=6` | Amihud 非流动性突变 |

---

## 5. 数据源 ↔ 信号映射

> 标 ✅=已被信号使用 / 🆕=有数据但无信号 / —=无数据

| AbstractDataSource 方法 | 文件数 | 已有信号 | 待实现信号 |
|---|---|---|---|
| `get_stock_daily` | 5334+ | cross/breakthrough/trend/sr/volume/divergence/candlestick 全部 | — |
| `get_stock_minute` | — | minute_signals / intraday_signals 全部 15 个 | — |
| `get_index_daily` | — | rsrs_index | — |
| `get_index_components` | — | cross_sectional 部分 | — |
| `get_market_spot` | — | fear_index / adl_divergence | — |
| `get_trading_calendar` | — | calendar 全部 | — |
| `get_news_sentiment_daily` | — | news_burst/news_drought/sentiment_* | — |
| `get_news_data` | — | hot_stock_entry/exit/announcement_burst | — |
| `get_analyst_forecast` | — | analyst_cover_init/up/down | 🆕 `analyst_upgrade_cluster` |
| `get_management_holdings` | 4208 | insider_cluster_buy | 🆕 `management_holdings_change` |
| `get_dividend` | — | dividend_ex | — |
| `get_dividend_plan` | 849 | — | 🆕 `dividend_plan_high_ratio` |
| `get_performance_express` | 134 | — | 🆕 `performance_express_surprise` |
| `get_performance_forecast` | — | — | 🆕 `performance_forecast_surprise` |
| `get_audit_opinion` | 4 | — | 🆕 `audit_opinion_warning` |
| `get_shareholder_changes` | 11 | — | 🆕 `shareholder_concentration_change` |
| `get_revenue_composition` | 40 | ✅ `revenue_composition_change` | — |
| `get_concept_list` | — | ✅ `concept_rotation` | — |
| `get_new_high_low_stat` | — | ✅ `industry_new_high_low` | — |
| `get_market_anomalies` | — | ✅ `market_anomaly` | — |
| `get_st_stocks` | — | corp_action | — |
| `get_name_history` | — | corp_action | — |
| `get_policy_news` | — | policy_benefit / policy_risk | — |
| `get_realtime_news` | — | realtime_news_spike | — |

---

## 6. 实现优先级

### 6.1 P0 — 数据丰富 + 现有信号已覆盖 60%，先验证不漏

- 把已有 154 个信号在 `tests/signals/` 下补齐 **单测覆盖**（目前 `test_signals_attributes.py` / `test_signals_base.py` / `test_signals_direction_consistency.py` 只覆盖了部分）
- 跑全量回归：`uv run pytest tests/ -k signal -v`

### 6.2 P1 — 高 ROI 的事件信号（数据就绪、4 个，每个 200-400 行）

按数据量 + 学术有效性排序：

| 顺序 | 信号 | 预估行数 | 验证指标 |
|---|---|---|---|
| 1 | `management_holdings_change` | 200 | 公告日后 5/10/20 日超额收益 |
| 2 | `dividend_plan_high_ratio` | 200 | 预案日后填权表现 |
| 3 | `performance_express_surprise` | 250 | 超预期当日 / 5 日超额 |
| 4 | `shareholder_concentration_change` | 200 | 集中度上升后 20 日表现 |

### 6.3 P2 — 基本面 + 模式类（6 个）

| 顺序 | 信号 | 预估行数 | 备注 |
|---|---|---|---|
| 1 | `performance_forecast_surprise` | 200 | 复用 EarningsCalendarSignal 模板 |
| 2 | `analyst_upgrade_cluster` | 200 | 30 日窗口聚合 |
| 3 | `audit_opinion_warning` | 150 | 4 文件覆盖全周期 |
| 4 | `head_shoulders_top` | 300 | 局部高/低检测 + 颈线 |
| 5 | `head_shoulders_bottom` | 300 | 同上，反向 |
| 6 | `triangle_breakout` | 350 | 高点下移 + 低点抬升 |

### 6.4 P3 — 冷门 / 边缘信号（4 个，✅ 已实现）

| 状态 | 信号 | 实现文件 | 说明 |
|---|---|---|---|
| ✅ | `revenue_composition_change` | `fundamental.py` | 收入构成结构突变信号 |
| ✅ | `concept_rotation` | `cross_sectional.py` | 概念板块轮动强度信号 |
| ✅ | `industry_new_high_low` | `market_breadth.py` | 行业新高/新低计数信号 |
| ✅ | `market_anomaly` | `events.py` | 市场异常检测信号 |

**注意**：`island_reversal` 仍为 🚧 待实现，见 §3.22。

---

## 7. 测试与回归

### 7.1 单信号测试模板

```python
# tests/test_signals_<domain>.py
def test_<signal>_detects_known_pattern():
    """给一段已知 K 线，验证 signal 触发在预期日。"""
    pass

def test_<signal>_empty_on_short_data():
    """数据不足时返回空表。"""
    pass

def test_<signal>_strength_in_range():
    """strength ∈ [0, 1]。"""
    pass

def test_<signal>_metadata_jsonable():
    """metadata 可 json.dumps 序列化。"""
    pass
```

### 7.2 必须通过的全局测试

| 测试 | 卡什么 |
|---|---|
| `test_signals_attributes.py` | name / signal_type / description 完整性 |
| `test_signals_base.py` | `SignalBase` 接口契约 |
| `test_signals_direction_consistency.py` | 相关信号方向一致性 |
| `test_w_pattern.py` | W 底专项 |

### 7.3 跑全量命令

```bash
# 跑所有 signal 相关测试
uv run pytest tests/ -k "signal" -v

# 跑某个新信号的单测
uv run pytest tests/test_signals_my_new.py -v

# 验证命名不冲突
uv run python -c "from analysis_v2.signals.base import SignalRegistry; print(len(SignalRegistry.list_all()))"
```

### 7.4 IC 验证（信号跑出来后）

| 步骤 | 工具 |
|---|---|
| 单信号 IC/ICIR | `analysis_v2.evaluation` 模块 |
| 多信号合成 | `factor_batch` |
| 入组合回测 | `analysis_v2.backtesting` |
| 与现有因子对比 | `evaluation.compare_to_factor` |

---

## 8. 常见问题

### Q1：信号触发了 strength 怎么定？

A：用归一化的偏离度 / 突破幅度：

| 场景 | strength 计算 |
|---|---|
| 超买/超卖 | `(value - threshold) / scale`，clip 到 [0,1] |
| 金叉/死叉 | 固定 1.0（或 0.7~0.9 视与均线距离而定） |
| 形态 | `min(abs_price_diff / scale, 1.0)` |

### Q2：信号在多只股票上要 batch 怎么搞？

A：单只调用 `signal.detect(symbol, end_date)`，在脚本层用 `multiprocessing` / `asyncio` 跑。**不要在 `detect()` 里 batch**（破坏 `SignalBase` 单标的接口）。

### Q3：要不要把 `signal_type` 改成注册表？

A：**不要**。当前 `signal_type` 是字符串分类，分类表在 §3 索引章节。改注册表是改架构，违反"只做信号"原则。

### Q4：跑出来的 signal 怎么入库做横截面 IC？

A：用 `analysis_v2.evaluation` 里的 `SignalEvaluator`，详见 `docs/tasks/factor_eval.md` 场景 E（如果存在）。具体命令：
```bash
analysis-v2 factor eval --signals my_new_signal --pool HS300 --start 2018-01-01 --end 2024-12-31
```

### Q5：W 底这种"事件型"信号要不要改造成截面因子？

A：**不要**。经验证（见 `scripts/debug/w_pattern_validate.py`），W 底作为稀疏事件有效（fwd20 +9-14%，胜率 76-90%），但强行展开成日频因子后 IC ≈ 0。事件归 `signals/`，截面归 `factors/`，**不要交叉**。

---

## 9. 附录

### 9.1 154 个信号注册名清单 （截至 2026-05-20）

通过 `SignalRegistry.list_all()` 取得，按字母排序：

> 完整清单见 `docs/signal_design.md` 各小节表格，或运行：
> ```bash
> uv run python -c "from analysis_v2.signals.base import SignalRegistry; [print(n) for n in SignalRegistry.list_all()]"
> ```

### 9.2 12 个待实现信号汇总

```
events.py 中新增：
  - ManagementHoldingsChangeSignal
  - DividendPlanHighRatioSignal
  - PerformanceExpressSurpriseSignal
  - ShareholderConcentrationChangeSignal

fundamental.py 中新增：
  - PerformanceForecastSurpriseSignal
  - AnalystUpgradeClusterSignal
  - AuditOpinionWarningSignal

patterns.py 中新增：
  - HeadShouldersTopSignal
  - HeadShouldersBottomSignal
  - TriangleBreakoutSignal
  - IslandReversalSignal
```

### 9.3 4 个 P3 冷门信号（✅ 已实现）

```
P3 冷门信号（原"数据稀疏可选项"）已实现：

  ✅ RevenueCompositionChangeSignal  → signals/fundamental.py
  ✅ ConceptRotationSignal            → signals/cross_sectional.py
  ✅ IndustryNewHighLowSignal         → signals/market_breadth.py
  ✅ MarketAnomalySignal              → signals/events.py
```

### 9.4 文档变更记录

- 2026-07-01 第一版：154 信号分类清单
- 2026-07-02 改为"设计开发文档"：加入新增信号工序、测试模板、优先级、数据源映射
