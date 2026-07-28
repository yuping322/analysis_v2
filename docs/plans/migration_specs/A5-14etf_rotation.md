# A5 — #43083 14-Core-ETF Rotation + Trailing Stop

> **来源**: JQ 社区 #43083 — 55/55 全正收益
> **JQ 实测**: 38.67% 年化 / Sharpe 1.21 / DD -21.39% / 100% 正收益
> **核心机制**: 14 只核心 ETF 动量轮动 + 移动止盈止损
> **依赖**: B0-3 (TrailingStop 退出信号)
> **状态**: 草案 v1 — 2026-07-07

---

## 目录

1. [ETF Universe Definition](#1-etf-universe-definition)
2. [Momentum Scoring](#2-momentum-scoring)
3. [Rotation Logic](#3-rotation-logic)
4. [Trailing Stop Integration (B0-3)](#4-trailing-stop-integration-b0-3)
5. [ML Enhancement Path](#5-ml-enhancement-path)
6. [OOS Validation](#6-oos-validation)
7. [Code Skeletons](#7-code-skeletons)

---

## 1. ETF Universe Definition

### 1.1 14 只候选 ETF

| # | ETF 代码 | 名称 | Category | 上市日期 | 预期 2018 起可用 |
|---|----------|------|----------|---------|------------------|
| 1 | 515050.SH | 5G通信ETF | 科技 | 2019-10 | ❌ (~2020) |
| 2 | 515030.SH | 新能源车ETF | 新能源 | 2020-02 | ❌ (~2020) |
| 3 | 512480.SH | 半导体ETF | 科技 | 2019-06 | ❌ (~2019) |
| 4 | 512010.SH | 医药ETF | 医药 | 2013-09 | ✅ |
| 5 | 510150.SH | 消费ETF | 消费 | 2011-05 | ✅ |
| 6 | 510300.SH | 沪深300ETF | 宽基 | 2012-05 | ✅ |
| 7 | 510500.SH | 中证500ETF | 宽基 | 2013-04 | ✅ |
| 8 | 159915.SZ | 创业板ETF | 宽基 | 2011-09 | ✅ |
| 9 | 588000.SH | 科创50ETF | 宽基 | 2020-11 | ❌ (~2020) |
| 10 | 512690.SH | 酒ETF | 白酒/消费 | 2019-03 | ❌ (~2019) |
| 11 | 512880.SH | 证券ETF | 金融 | 2016-11 | ✅ |
| 12 | 512710.SH | 军工ETF | 军工 | 2019-08 | ❌ (~2019) |
| 13 | 515880.SH | 通信ETF | 科技 | 2019-10 | ❌ (~2020) |
| 14 | 513100.SH | 纳指ETF | 跨境 | 2013-08 | ✅ |
| 15 | 510880.SH | 红利ETF | 红利 | 2007-01 | ✅ |
| 16 | 159949.SZ | 创业板50ETF | 宽基 | 2016-07 | ✅ |
| 17 | 512170.SH | 医疗ETF | 医药 | 2019-07 | ❌ (~2019) |

> **注**: 标记为 ❌ 的 ETF 在 2018 年未上市。A5 核心挑战是修正 ETF 池以覆盖 2018-2026 完整样本。
> **策略**: 2018-2019 年使用"存活子集"，2020+ 加入新生 ETF。

### 1.2 建议实际池（2018-2026 全周期覆盖版）

JQ 原始 14 只中有约 7 只在 2018 年上市不足。为获得全样本回测，建议调整为：

#### 核心池 A（7 只 — 2018 前已上市，用于全样本）

```
513100.SH  纳指ETF     ✅ 2013上市, 跨境, 与A股收益正交
510300.SH  沪深300ETF  ✅ 2012, 大盘基准
510500.SH  中证500ETF  ✅ 2013, 中盘基准
159915.SZ  创业板ETF   ✅ 2011, 创业板
510880.SH  红利ETF     ✅ 2007, 防守
510150.SH  消费ETF     ✅ 2011, 消费行业
512010.SH  医药ETF     ✅ 2013, 医药行业
```

#### 补充池 B（7 只 — 2020 后上市，仅用于 2020-2026 子样本）

```
512690.SH  酒ETF       ✅ 2019-03
512880.SH  证券ETF     ✅ 2016-11
512710.SH  军工ETF     ✅ 2019-08
515050.SH  5G通信ETF   ✅ 2019-10
512480.SH  半导体ETF   ✅ 2019-06
588000.SH  科创50ETF   ✅ 2020-11
515030.SH  新能源车ETF ✅ 2020-02
```

#### 回测方案

```
2018-01 ~ 2019-12: 仅池 A (7 只) + 证券ETF
2020-01 ~ 2026-07: 池 A + 池 B (14 只)

敏感性: 全周期仅池 A (7 只 VS 14 只)
```

### 1.3 数据加载

```python
# data/etf_universe.py — 新增文件

ETF_POOL_A: dict[str, str] = {
    "513100.SH": "纳指ETF",
    "510300.SH": "沪深300ETF",
    "510500.SH": "中证500ETF",
    "159915.SZ": "创业板ETF",
    "510880.SH": "红利ETF",
    "510150.SH": "消费ETF",
    "512010.SH": "医药ETF",
}

ETF_POOL_B: dict[str, str] = {
    "512690.SH": "酒ETF",
    "512880.SH": "证券ETF",
    "512710.SH": "军工ETF",
    "515050.SH": "5G通信ETF",
    "512480.SH": "半导体ETF",
    "588000.SH": "科创50ETF",
    "515030.SH": "新能源车ETF",
}

def get_etf_universe(date: str) -> dict[str, str]:
    """按日期返回适用的 ETF 池。"""
    cutoff = pd.Timestamp("2020-01-01")
    dt = pd.Timestamp(date)
    if dt < cutoff:
        return dict(ETF_POOL_A)
    return {**ETF_POOL_A, **ETF_POOL_B}

def load_etf_ohlcv(
    symbols: list[str],
    start: str,
    end: str,
    source: str = "storage",
) -> dict[str, pd.DataFrame]:
    """加载多只 ETF 的 OHLCV 数据。
    
    Returns {symbol: DataFrame} — 每只有完整 o/h/l/c/v 列。
    """
    from analysis_v2.data import AutoDataSource
    ds = AutoDataSource()
    result = {}
    for sym in symbols:
        df = ds.get_etf_hist(sym, start_date=start, end_date=end)
        if df is not None and not df.empty:
            result[sym] = df
    return result

def build_etf_close_panel(
    symbols: list[str],
    start: str,
    end: str,
) -> pd.DataFrame:
    """返回 date×ETF 收盘价面板 (aligned, 统一日期索引)。"""
    data = load_etf_ohlcv(symbols, start, end)
    series = {}
    for sym, df in data.items():
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date").sort_index()
        series[sym] = df["close"]
    panel = pd.DataFrame(series)
    return panel.dropna(how="all", axis=0)
```

---

## 2. Momentum Scoring

### 2.1 复合动量分数

```python
# data/etf_universe.py — 继续

def etf_momentum_score(
    close: pd.DataFrame,
    windows: list[int] = [5, 10, 20, 60],
    weights: list[float] | None = None,
) -> pd.DataFrame:
    """复合动量得分: 多窗口收益率的加权平均, 每日截面标准化。
    
    Args:
        close: date × ETF 收盘价面板
        windows: 窗口列表 (交易日)
        weights: 各窗口权重 (默认 [0.1, 0.2, 0.4, 0.3])
    
    Returns:
        date × ETF 动量得分面板 (z-score per date)
    """
    if weights is None:
        weights = [0.1, 0.2, 0.4, 0.3]
    assert len(windows) == len(weights), "windows and weights must match"
    weights = np.array(weights) / sum(weights)  # normalize
    
    scores = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    
    for w, wt in zip(windows, weights):
        # return over window: close_t / close_{t-w} - 1
        ret = close.pct_change(w)
        # 截面 z-score
        z = ret.sub(ret.mean(axis=1), axis=0).div(ret.std(axis=1), axis=0)
        scores += wt * z.fillna(0)
    
    return scores
```

### 2.2 Volume Filter

避免选择流动性不足的 ETF（换手率太低 / 成交额太低时排除）：

```python
def etf_volume_filter(
    volume: pd.DataFrame,
    close: pd.DataFrame,
    min_adv: float = 5_000_000,  # 日均成交额最低 500 万
    lookback: int = 20,
) -> pd.DataFrame:
    """返回与 close 同形状的 bool mask: True = 流动性通过。
    
    Args:
        volume: date × ETF 成交量面板
        close: date × ETF 收盘价面板
        min_adv: 最低日均成交额
        lookback: 均线窗口
    """
    adv = (volume * close).rolling(lookback).mean()
    return adv >= min_adv
```

### 2.3 最终排名

```python
def etf_rank_scores(
    momentum: pd.DataFrame,
    volume_mask: pd.DataFrame,
    top_k: int = 3,
) -> pd.DataFrame:
    """每日返回 top-K 候选 ETF 的 mask。
    
    momentum: date × ETF 分数面板 (已 z-score)
    volume_mask: True = 流动性通过
    top_k: 最大持仓 ETF 数量
    
    Returns: date × ETF bool mask
    """
    # 先应用 volume filter
    filtered = momentum.where(volume_mask, -np.inf)
    
    # 取每日前 top_k (必须 > -inf)
    ranks = filtered.rank(axis=1, ascending=False, method="first")
    mask = (ranks <= top_k) & filtered.notna()
    
    return mask
```

---

## 3. Rotation Logic

### 3.1 策略参数

| 参数 | 范围 | 默认 | 说明 |
|------|------|------|------|
| `top_k` | 1-5 | 3 | 每期持仓 ETF 数量 |
| `mom_windows` | — | [5,10,20,60] | 动量窗口 |
| `mom_weights` | — | [0.1,0.2,0.4,0.3] | 动量权重 |
| `min_adv` | 100万-1亿 | 500万 | 最低日均成交额 |
| `rebalance_freq` | W / 2W / M | "W" | 调仓频率 |
| `stamp_duty` | 0-0.1% | 0.1% | ETF 印花税 (A股ETF免, 跨境不免) |
| `slippage` | 0.03-0.1% | 0.05% | 单边滑点 |
| `trailing_activation` | 1-5% | 3% | 移动止盈激活阈值 |
| `trailing_distance` | 1-5% | 2% | 移动止损距离 |
| `cash_on_exit` | "cash" / "511880" | "cash" | 退出时的资金去处 |

### 3.2 调仓日逻辑

```
每个 rebalance date d:

1. 加载 ETF 数据:
   - close_panel: date×ETF 日期 × 收盘价
   - volume_panel: date×ETF 成交量

2. 计算动量分数:
   - momentum = etf_momentum_score(close_panel)
   - mask = etf_volume_filter(volume_panel, close_panel)
   - candidates = etf_rank_scores(momentum, mask, top_k)

3. 选中 top_k ETFs → 等权持仓

4. 日间监控 (if trailing stop enabled):
   - 每个持仓 ETF 的当日收盘价:
     - price_drop = (high_since_buy - current_price) / high_since_buy
     - 如果 price_drop >= trailing_distance:
       → 触发 trailing stop, 卖出该 ETF
       → 将资金分配给剩余持仓 (或 cash)
     - 如果持仓数为 0 → 全 cash

5. 下一 rebalance date 循环
```

### 3.3 文件结构

```
analysis_v2/
  cli_commands/
    strategy_jq43083.py           ← 新增：A5 策略 CLI
  data/
    etf_universe.py               ← 新增：ETF 池定义 + 动量评分
  backtesting/
    strategies/
      etf_jq43083_rotation.py     ← 新增：BaseStrategy 子类
      __init__.py                 ← 注册新策略 (已自动: __init_subclass__)
  signals/
    exit_signals.py               ← 待 B0-3 创建: TrailingStop
```

### 3.4 BaseStrategy 子类

继承 `backtesting/strategies/base.py` 的 `BaseStrategy`，遵循已有 `generate_signals` / `get_weights` 接口。

**与现有 ETF 策略的区别**:

| | ETFKalmanRotation | ETFRotationRSRS | A5 (JQ43083) |
|---|---|---|---|
| 池大小 | 8 | 8 | 7-14 |
| 动量 | 单窗口 (20d) + Kalman | 单窗口 (20d) | 复合多窗口 |
| 择时 | 无 | RSRS 仓位缩放 | TrailingStop (B0-3) |
| 调仓 | 周 | 周 | 周 |
| Volume Filter | 无 | 无 | 有 |

A5 策略**不替换**现有 ETF 策略，而是新增第三条 ETF 路径。

---

## 4. Trailing Stop Integration (B0-3)

### 4.1 B0-3 ExitSignal 接口约定

B0-3 (尚未实现) 将创建 `signals/exit_signals.py`。为解耦 A5，A5 的 trailing stop 逻辑先自包含，再在 B0-3 实现后提取为共享组件。

**A5 策略内部的 TrailingStop 实现** (自包含版本，过渡期使用):

```python
# class JQ43083_ETF_Rotation 内部 / 或 signals/exit_signals.py

@dataclass
class PositionTracker:
    """跟踪每个持仓 ETF 的买入价、持有期最高价。"""
    symbol: str
    buy_price: float
    high_since_buy: float
    current_price: float
    holding_days: int

    @property
    def gain_pct(self) -> float:
        return (self.current_price / self.buy_price - 1) * 100

    @property
    def trail_drop_pct(self) -> float:
        return (self.high_since_buy - self.current_price) / self.high_since_buy * 100

    @property
    def should_exit(
        self,
        trailing_activation: float = 3.0,
        trailing_distance: float = 2.0,
    ) -> bool:
        gain = self.gain_pct
        # Hard stop: never lose more than X%
        if gain <= -5.0:
            return True
        # Trailing stop: activated after gain >= trailing_activation%
        if gain >= trailing_activation:
            return self.trail_drop_pct >= trailing_distance
        return False
```

### 4.2 A5 集成点

```python
class JQ43083_ETFRotation(BaseStrategy):
    ...
    
    def _daily_check_stops(
        self,
        positions: dict[str, PositionTracker],
        current_prices: dict[str, float],
    ) -> list[str]:
        """日间检查 trailing stop。返回需要卖出的 symbol 列表。"""
        to_exit = []
        for sym, pt in positions.items():
            pt.current_price = current_prices.get(sym, pt.current_price)
            if pt.current_price > pt.high_since_buy:
                pt.high_since_buy = pt.current_price
            pt.holding_days += 1
            if pt.should_exit(
                trailing_activation=self.trailing_activation_pct,
                trailing_distance=self.trailing_distance_pct,
            ):
                to_exit.append(sym)
        return to_exit
```

### 4.3 B0-3 实现后的迁移

当 B0-3 `signals/exit_signals.py` 实现共享 `TrailingStop` 后，A5 内部的自包含版本应废弃并导入共享版本:

```python
# 迁移后:
from analysis_v2.signals.exit_signals import TrailingStop, PositionTracker

class JQ43083_ETFRotation(BaseStrategy):
    def __init__(self):
        self.trailing_stop = TrailingStop(
            activation_pct=self.trailing_activation_pct,
            distance_pct=self.trailing_distance_pct,
            hard_stop_pct=5.0,
        )
```

---

## 5. ML Enhancement Path

### 5.1 替换方向

当前 A5 使用**确定性子动量**:

```
score = w1 * returns_5 + w2 * returns_10 + w3 * returns_20 + w4 * returns_60
```

可替换为 **ML 预测的未来 N 日收益**:

```
score = model.predict(features_t)
```

### 5.2 特征工程

| 特征 | 来源 | 说明 |
|------|------|------|
| returns_5/10/20/60 | close | 现有动量，作为基线特征 |
| volume_ma5 / volume_ma20 | volume | 成交量趋势 |
| volume_std_20 | volume | 成交量波动的倒数 |
| rsi_14 | close | 超买/超卖 |
| macd / macd_signal | close | MACD 交叉信号 |
| bb_width_20 | close | 波动率 (布林带宽) |
| close / sma_20 | close | 相对位置 |
| max_ret_60 | close | 60日最大收益 (trailing stop 替代) |
| category_dummies | — | ETF 分类编码 |
| market_regime | market_state | 牛市/熊市/震荡状态 |

### 5.3 模型选择

使用现有 `analysis_v2.ml.platform.ml.train_lightgbm` 基础设施:

```python
# 训练数据准备
def prepare_etf_ml_data(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    features: list[str],
    target_horizon: int = 5,
) -> tuple[pd.DataFrame, pd.Series]:
    """构建 ETF 级 ML 训练数据 (date × symbol × feature → target)。"""
    ...

# 训练 (复用 train_lightgbm 但需要适配 ETF 面板而非股票面板)
from analysis_v2.ml.platform.ml.train_lightgbm import _build_model

X_train, y_train = prepare_etf_ml_data(...)
model = _build_model(n_estimators=200, learning_rate=0.05, max_depth=3, ...)
model.fit(X_train, y_train)

# 预测动量:
pred_momentum = model.predict(X_test)
```

### 5.4 预期提升

| 指标 | 确定性子动量 | ML 预测 (预期) |
|------|-------------|---------------|
| IC (预测 vs 实际收益) | N/A (排序) | +0.06-0.10 |
| Sharpe | 1.0-1.21 | 1.20-1.50 |
| 调仓频率减少 | — | 15-20% |
| 过拟合风险 | 低 (确定型) | 中 (需 walk-forward) |

### 5.5 ML 实施路线

1. **Phase 1**: 纯确定性子动量 (本规范) — A5 上线
2. **Phase 2**: ML 特征工程 + LightGBM 训练 — 与 baseline 对比
3. **Phase 3**: Walk-Forward CV + 上线 ML 版 — 替换确定型

---

## 6. OOS Validation

### 6.1 三段窗口

| 窗口 | 标签 | 市场特征 | ETF 池 |
|------|------|----------|--------|
| 2018-01 ~ 2020-12 | OOS1 | 贸易战 + 新冠 + 复苏 | 池 A 7 只 |
| 2021-01 ~ 2023-12 | OOS2 | 后疫情轮动 + 加息 | 池 A+B 14 只 |
| 2024-01 ~ 2026-07 | OOS3 | 近期 | 池 A+B 14 只 |

### 6.2 验收门槛

| 验证项 | 通过门槛 | 说明 |
|--------|---------|------|
| 三段 OOS Sharpe | 每段 > 0.8 | OOS 衰减可容忍 |
| 最低/最高 Sharpe 比 | > 0.5 | 一致性 |
| 最大回撤 | ≤ -25% | 原始 -21.39%, 加成本后容忍 |
| 正收益月份 | ≥ 55% | |
| 与 HS300 基准相关性 | ≤ 0.6 | 独立性 (ETF组合天然高) |
| 与 P6 相关性 | ≤ 0.3 | ETF 资产 vs 股票因子的独立性 |
| 滑点灵敏度 | 0.03% / 0.1% 皆通过 | 成本不敏感检验 |

### 6.3 灵敏度测试

| 参数 | 范围 | 关注 |
|------|------|------|
| `top_k` | 2 / 3 / 5 | 持仓集中度 |
| `mom_windows` | [5,10,20] / [10,20,40] / [20,40,60] | 动量窗口组合 |
| `mom_weights` | 均匀 / 长端加权 / 短端加权 | 权重配置 |
| `trailing_activation` | 1% / 3% / 5% | 止盈触发 |
| `trailing_distance` | 1% / 2% / 5% | 止损距离 |
| `min_adv` | 200万 / 500万 / 1000万 | 流动性门槛 |
| `rebalance_freq` | W / 2W / M | 交易频率 |

### 6.4 池敏感性

| 测试 | 说明 |
|------|------|
| 全周期仅池 A (7只) | 检验池 B 的选择是否过拟合 |
| 全周期 N-1 留一验证 | 每只 ETF 的贡献 |
| 池 A 7 只 + 随机 3 只 | 池扩展的稳定性 |
| 全周期用 RIC 行情 (不改池) | 数据源敏感性 |

### 6.5 ETF 交易成本模型

| 成本项 | A 股 ETF | 跨境 ETF (513100) |
|--------|---------|-------------------|
| 佣金 | 0.03% | 0.03% |
| 印花税 | 0% (免) | 0.1% (部分券商收) |
| 经手费 | 0.004% | 0.004% |
| 单边合计 | ~0.034% | ~0.134% |

**回测设定**:
```python
config = BacktestConfig(
    initial_capital=1_000_000,
    commission=0.0003,      # 3bp 佣金
    slippage=0.0005,         # 5bp 滑点
    stamp_tax=0.0,           # A股 ETF 免印花税
    stamp_tax_direction="sell",
    t_plus_1=True,           # ETF T+1
    rebalance_freq="W",      # 周频
)
```

对于 513100.SH 纳指 ETF，因其含跨境费用，可独立修改:
```python
CROSS_BORDER_SLIPPAGE = {"513100.SH": 0.001}  # 跨境 10bp 滑点
```

---

## 7. Code Skeletons

### 7.1 `data/etf_universe.py`

```python
"""ETF 池定义 + 动量评分 + 流动性过滤 + 面板构建。

此文件是 A5 (#43083) 策略和所有 ETF 轮动策略的数据层。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "ETF_POOL_A",
    "ETF_POOL_B",
    "ALL_ETF_SYMBOLS",
    "etf_momentum_score",
    "etf_volume_filter",
    "etf_rank_scores",
    "build_etf_close_panel",
    "build_etf_volume_panel",
    "get_etf_universe",
    "load_etf_ohlcv",
]

# ── Pool definitions ───────────────────────────────────────────────────

ETF_POOL_A: dict[str, str] = {
    "513100.SH": "纳指ETF",
    "510300.SH": "沪深300ETF",
    "510500.SH": "中证500ETF",
    "159915.SZ": "创业板ETF",
    "510880.SH": "红利ETF",
    "510150.SH": "消费ETF",
    "512010.SH": "医药ETF",
}

ETF_POOL_B: dict[str, str] = {
    "512690.SH": "酒ETF",
    "512880.SH": "证券ETF",
    "512710.SH": "军工ETF",
    "515050.SH": "5G通信ETF",
    "512480.SH": "半导体ETF",
    "588000.SH": "科创50ETF",
    "515030.SH": "新能源车ETF",
}

ALL_ETF_SYMBOLS: list[str] = list(ETF_POOL_A) + list(ETF_POOL_B)


def get_etf_universe(date: str) -> dict[str, str]:
    """按日期返回适用的 ETF 池。"""
    cutoff = pd.Timestamp("2020-01-01")
    dt = pd.Timestamp(date)
    if dt < cutoff:
        return dict(ETF_POOL_A)
    return {**ETF_POOL_A, **ETF_POOL_B}


def load_etf_ohlcv(
    symbols: list[str],
    start: str,
    end: str,
) -> dict[str, pd.DataFrame]:
    """加载多只 ETF 的 OHLCV 数据。

    Returns:
        {symbol: DataFrame} — 每只有 o/h/l/c/v/amount 列。
    """
    from analysis_v2.data import AutoDataSource

    ds = AutoDataSource()
    result: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        df = ds.get_etf_hist(sym, start_date=start, end_date=end)
        if df is not None and not df.empty:
            result[sym] = df
    return result


def build_etf_panel(
    symbols: list[str],
    start: str,
    end: str,
    column: str = "close",
) -> pd.DataFrame:
    """提取指定列构建 date×ETF 面板。

    Args:
        symbols: ETF 代码列表
        start, end: 日期范围
        column: "open"/"high"/"low"/"close"/"volume"/"amount"

    Returns:
        pd.DataFrame: index=date, columns=symbols
    """
    data = load_etf_ohlcv(symbols, start, end)
    series: dict[str, pd.Series] = {}
    for sym, df in data.items():
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date").sort_index()
        series[sym] = df[column]
    panel = pd.DataFrame(series)
    return panel.dropna(how="all", axis=0)


def build_etf_close_panel(
    symbols: list[str],
    start: str,
    end: str,
) -> pd.DataFrame:
    return build_etf_panel(symbols, start, end, "close")


def build_etf_volume_panel(
    symbols: list[str],
    start: str,
    end: str,
) -> pd.DataFrame:
    return build_etf_panel(symbols, start, end, "volume")


# ── Momentum scoring ──────────────────────────────────────────────────


def etf_momentum_score(
    close: pd.DataFrame,
    windows: list[int] | None = None,
    weights: list[float] | None = None,
) -> pd.DataFrame:
    """复合动量得分: 多窗口收益率的加权 z-score。

    Args:
        close: date×ETF 收盘价面板
        windows: 窗口列表, 默认 [5, 10, 20, 60]
        weights: 各窗口权重, 默认 [0.1, 0.2, 0.4, 0.3]

    Returns:
        date×ETF z-score panel (0 where NaN, 每行标准化)
    """
    if windows is None:
        windows = [5, 10, 20, 60]
    if weights is None:
        weights = [0.1, 0.2, 0.4, 0.3]
    assert len(windows) == len(weights)
    w = np.array(weights) / sum(weights)

    score = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    for win, wt in zip(windows, w):
        ret = close.pct_change(win)
        z = ret.sub(ret.mean(axis=1), axis=0).div(ret.std(axis=1), axis=0)
        score += wt * z.fillna(0.0)

    return score


def etf_volume_filter(
    volume: pd.DataFrame,
    close: pd.DataFrame,
    min_adv: float = 5_000_000,
    lookback: int = 20,
) -> pd.DataFrame:
    """流动性过滤: 日均成交额 >= min_adv 且 非零。

    Returns:
        bool mask (True = 可通过)
    """
    adv = (volume * close).rolling(lookback).mean()
    return adv >= min_adv


def etf_rank_scores(
    momentum: pd.DataFrame,
    volume_mask: pd.DataFrame,
    top_k: int = 3,
) -> pd.DataFrame:
    """每日返回 top-K 候选 ETF 的 bool mask。

    momentum: z-score 面板
    volume_mask: bool 面板
    top_k: 最多选择几只

    Returns:
        bool mask, True for selected
    """
    filtered = momentum.where(volume_mask, -np.inf)
    ranks = filtered.rank(axis=1, ascending=False, method="first")
    return (ranks <= top_k) & filtered.notna() & np.isfinite(filtered)
```

### 7.2 `backtesting/strategies/etf_jq43083_rotation.py`

```python
"""A5 — #43083 14-Core-ETF Rotation + Trailing Stop.

Pipeline:
  1. Define 7–14 ETF universe (date-aware).
  2. Compute multi-window composite momentum score.
  3. Apply volume liquidity filter.
  4. Select top-K ETFs by momentum score.
  5. Equal weight; monitor trailing stop intra-week.
  6. Rebalance weekly.

Strategy follows BaseStrategy ABC:
  generate_signals(factor, **kwargs) -> pd.Series (0/1 indexed by symbol)
  get_weights(signals, **kwargs)    -> pd.Series (sums to <= 1.0)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.backtesting.strategies import strategy_registry
from analysis_v2.backtesting.strategies.base import BaseStrategy
from analysis_v2.backtesting.strategies.registry import StrategyMetadata
from analysis_v2.data.etf_universe import (
    ALL_ETF_SYMBOLS,
    build_etf_close_panel,
    build_etf_volume_panel,
    etf_momentum_score,
    etf_rank_scores,
    etf_volume_filter,
    get_etf_universe,
)

logger = logging.getLogger(__name__)


@dataclass
class PositionTracker:
    symbol: str = ""
    buy_price: float = 0.0
    high_since_buy: float = 0.0
    current_price: float = 0.0
    holding_days: int = 0

    @property
    def gain_pct(self) -> float:
        if self.buy_price <= 0:
            return 0.0
        return (self.current_price / self.buy_price - 1.0) * 100.0

    @property
    def trail_drop_pct(self) -> float:
        if self.high_since_buy <= 0:
            return 0.0
        return (self.high_since_buy - self.current_price) / self.high_since_buy * 100.0

    def should_exit(
        self,
        trailing_activation_pct: float = 3.0,
        trailing_distance_pct: float = 2.0,
        hard_stop_pct: float = -5.0,
    ) -> bool:
        gain = self.gain_pct
        if gain <= hard_stop_pct:
            return True
        if gain >= trailing_activation_pct:
            return self.trail_drop_pct >= trailing_distance_pct
        return False


class JQ43083_ETFRotation(BaseStrategy):
    """A5: #43083 14-Core-ETF Rotation + Trailing Stop."""

    name = "jq43083_etf_rotation"
    version = "1.0.0"
    author = "analysis_v2"
    description = "14只核心ETF动量轮动 + 移动止盈止损 (周频)"
    tags = ["etf", "rotation", "momentum", "trailing_stop", "jq43083"]
    required_config_keys = []

    # ── Config ────────────────────────────────────────────────────────
    top_k: int = 3
    mom_windows: list[int] = None
    mom_weights: list[float] = None
    min_adv: float = 5_000_000.0
    rebalance_freq: str = "W"
    trailing_activation_pct: float = 3.0
    trailing_distance_pct: float = 2.0
    hard_stop_pct: float = -5.0

    default_universe: dict[str, str] = {
        **dict.fromkeys(ALL_ETF_SYMBOLS, ""),
    }

    # ── Internal state ───────────────────────────────────────────────
    _positions: dict[str, PositionTracker] = field(default_factory=dict)

    def on_init(self, config: dict) -> None:
        super().on_init(config)
        for key, value in config.items():
            if hasattr(self, key):
                setattr(self, key, value)
        if self.mom_windows is None:
            self.mom_windows = [5, 10, 20, 60]
        if self.mom_weights is None:
            self.mom_weights = [0.1, 0.2, 0.4, 0.3]
        self._positions = {}

    # ── Trailing stop ────────────────────────────────────────────────

    def _update_positions(
        self,
        current_prices: dict[str, float],
    ) -> list[str]:
        """日间更新行情并检查 trailing stop。

        Returns:
            list[symbol]: 需卖出的 ETF 列表。
        """
        to_exit = []
        for sym, pt in list(self._positions.items()):
            price = current_prices.get(sym)
            if price is None or pd.isna(price):
                continue
            pt.current_price = price
            if price > pt.high_since_buy:
                pt.high_since_buy = price
            pt.holding_days += 1
            if pt.should_exit(
                trailing_activation_pct=self.trailing_activation_pct,
                trailing_distance_pct=self.trailing_distance_pct,
                hard_stop_pct=self.hard_stop_pct,
            ):
                to_exit.append(sym)
        for sym in to_exit:
            self._positions.pop(sym, None)
        return to_exit

    # ── Signals ──────────────────────────────────────────────────────

    def generate_signals(
        self,
        factor: pd.Series,
        **kwargs: Any,
    ) -> pd.Series:
        """每 rebalance 日生成 0/1 选择信号。

        kwargs:
            close_panel (pd.DataFrame): date×ETF close
            volume_panel (pd.DataFrame): date×ETF volume
            current_prices (dict[str,float]): 日间行情 for trailing stop
            date (str): rebalance 日期
            universe (pd.Index | None): 覆盖 ETF 池
        """
        close_panel = kwargs.get("close_panel")
        volume_panel = kwargs.get("volume_panel")
        current_prices = kwargs.get("current_prices", {})
        universe = kwargs.get("universe")
        symbols = (
            list(universe) if universe is not None and len(universe) > 0
            else ALL_ETF_SYMBOLS
        )

        # 1. 日间 trailing stop 检查
        exited = self._update_positions(current_prices)

        # 2. 如果没有 close 数据, 返回当前持仓 (保持)
        if close_panel is None or close_panel.empty:
            sig = pd.Series(0, index=pd.Index(symbols), dtype=int)
            for sym in self._positions:
                sig.loc[sym] = 1
            return sig

        # 3. 计算动量分数
        momentum = etf_momentum_score(close_panel, self.mom_windows, self.mom_weights)
        if volume_panel is not None and not volume_panel.empty:
            vol_mask = etf_volume_filter(volume_panel, close_panel, self.min_adv)
        else:
            vol_mask = pd.DataFrame(True, index=close_panel.index, columns=close_panel.columns)

        # 取最新一行
        date = kwargs.get("date")
        if date is not None:
            mom_row = momentum.loc[momentum.index <= pd.Timestamp(date)].iloc[-1]
            vol_row = vol_mask.loc[vol_mask.index <= pd.Timestamp(date)].iloc[-1]
        else:
            mom_row = momentum.iloc[-1]
            vol_row = vol_mask.iloc[-1]

        # 4. Rank + select
        filtered = mom_row.reindex(pd.Index(symbols)).where(
            vol_row.reindex(pd.Index(symbols)), other=np.nan
        )
        ranked = filtered.dropna().sort_values(ascending=False)
        top_idx = ranked.head(int(self.top_k)).index

        # 5. 构建信号
        signals = pd.Series(0, index=pd.Index(symbols), dtype=int)
        for sym in top_idx:
            signals.loc[sym] = 1

        # 6. 更新 position trackers
        self._positions = {}
        if close_panel is not None and not close_panel.empty:
            if date is not None:
                price_row = close_panel.loc[close_panel.index <= pd.Timestamp(date)].iloc[-1]
            else:
                price_row = close_panel.iloc[-1]
            for sym in top_idx:
                px = price_row.get(sym, np.nan)
                if pd.notna(px) and px > 0:
                    self._positions[sym] = PositionTracker(
                        symbol=sym,
                        buy_price=px,
                        high_since_buy=px,
                        current_price=px,
                    )

        return signals

    # ── Weights ──────────────────────────────────────────────────────

    def get_weights(self, signals: pd.Series, **kwargs: Any) -> pd.Series:
        selected = signals[signals > 0]
        weights = pd.Series(0.0, index=signals.index)
        if selected.empty:
            return weights
        per = 1.0 / len(selected)
        for sym in selected.index:
            weights[sym] = per
        return weights


# ── Auto-register ──────────────────────────────────────────────────────

strategy_registry.register(
    JQ43083_ETFRotation,
    name=JQ43083_ETFRotation.name,
    metadata=StrategyMetadata(
        name=JQ43083_ETFRotation.name,
        version=JQ43083_ETFRotation.version,
        strategy_class=(
            f"{JQ43083_ETFRotation.__module__}.{JQ43083_ETFRotation.__qualname__}"
        ),
        author=JQ43083_ETFRotation.author,
        description=JQ43083_ETFRotation.description,
        tags=list(JQ43083_ETFRotation.tags),
    ),
)


__all__ = ["JQ43083_ETFRotation", "PositionTracker"]
```

### 7.3 `cli_commands/strategy_jq43083.py`

```python
"""A5: #43083 14-Core-ETF Rotation CLI."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from analysis_v2.backtesting.runner import BacktestRunner
from analysis_v2.backtesting.types import BacktestConfig
from analysis_v2.data.etf_universe import (
    ALL_ETF_SYMBOLS,
    build_etf_close_panel,
    build_etf_volume_panel,
    etf_momentum_score,
    etf_rank_scores,
    etf_volume_filter,
    get_etf_universe,
)
from analysis_v2.core.config import TEMP_DIR
from analysis_v2.core.cli_output import header, info

logger = logging.getLogger(__name__)


def register(subparsers) -> None:
    parser = subparsers.add_parser(
        "strategy-jq43083",
        help="A5: #43083 14-Core-ETF Rotation + Trailing Stop",
    )
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--end", default="2026-07-07")
    parser.add_argument("--top-k", type=int, default=3, help="每期持仓ETF数")
    parser.add_argument(
        "--mom-windows", type=int, nargs="+", default=[5, 10, 20, 60],
    )
    parser.add_argument(
        "--mom-weights", type=float, nargs="+", default=[0.1, 0.2, 0.4, 0.3],
    )
    parser.add_argument("--min-adv", type=float, default=500_000, help="最低日均成交额")
    parser.add_argument(
        "--trailing-activation", type=float, default=3.0,
        help="移动止盈激活百分比",
    )
    parser.add_argument(
        "--trailing-distance", type=float, default=2.0,
        help="移动止损距离百分比",
    )
    parser.add_argument("--rebalance-freq", default="W", help="调仓频率")
    parser.add_argument("--output", default=None, help="输出目录")
    parser.add_argument("--json", action="store_true", help="JSON 格式输出")


def run(args) -> dict:
    header("A5: #43083 14-Core-ETF Rotation + Trailing Stop")

    symbols = ALL_ETF_SYMBOLS
    info(f"ETF pool: {len(symbols)} symbols")
    info(f"Period: {args.start} ~ {args.end}")
    info(f"Top-K: {args.top_k}, windows: {args.mom_windows}")
    info(f"Trailing: activation={args.trailing_activation}%, distance={args.trailing_distance}%")

    # 1. Load data
    close = build_etf_close_panel(symbols, args.start, args.end)
    volume = build_etf_volume_panel(symbols, args.start, args.end)
    info(f"Data: {len(close)} trading days, {len(close.columns)} ETFs")

    # 2. Compute momentum + filter
    momentum = etf_momentum_score(close, args.mom_windows, args.mom_weights)
    vol_mask = etf_volume_filter(volume, close, args.min_adv)
    signals = etf_rank_scores(momentum, vol_mask, args.top_k)

    # 3. Build signal dict for backtesting
    signal_dict: dict[str, list[str]] = {}
    for date in signals.index:
        selected = signals.loc[date]
        picks = selected[selected].index.tolist()
        signal_dict[str(date.date())] = picks

    # 4. Backtest
    config = BacktestConfig(
        initial_capital=1_000_000,
        commission=0.0003,
        slippage=0.0005,
        stamp_tax=0.0,
        t_plus_1=True,
        rebalance_freq=args.rebalance_freq,
    )
    runner = BacktestRunner(config)
    result = runner.run(
        ohlcv=None,  # ETF 回测走 signal_list path
        signal_list=signal_dict,
        config=config,
    )

    # 5. Report
    summary = {
        "status": "ok",
        "strategy": "jq43083_etf_rotation",
        "period": f"{args.start}~{args.end}",
        "top_k": args.top_k,
        "total_return_pct": round(result.total_return * 100, 2),
        "annual_return_pct": round(result.annual_return * 100, 2),
        "sharpe_ratio": round(result.sharpe_ratio, 4),
        "max_drawdown_pct": round(result.max_drawdown * 100, 2),
        "win_rate": round(result.win_rate * 100, 2),
        "n_trading_days": len(close) if close is not None else 0,
    }

    if args.output:
        out_dir = Path(args.output)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "result.json").write_text(json.dumps(summary, indent=2))
        if result.equity_curve is not None:
            result.equity_curve.to_csv(out_dir / "equity.csv")

    return summary
```

### 7.4 `strategies/production/__init__.py` 注册

```python
# 在 ETF 相关策略区添加:

_A5_DESC = (
    "A5 — #43083 14-Core-ETF Rotation + Trailing Stop.\n\n"
    "ETF池: 7-14只 (按日期自适应)\n"
    "动量: 复合多窗口 [5,10,20,60] × [0.1, 0.2, 0.4, 0.3]\n"
    "退出: Trailing Stop (激活 3%, 距离 2%)\n"
    "调仓: 每周, top-K 等权\n\n"
    "JQ 原始: 38.67% 年化, Sharpe 1.21, DD -21.39%, 55/55 正\n"
    "OOS 预期: 15-25% 年化, Sharpe 0.8-1.2, DD -25%"
)

_register(StrategyMeta(
    name="A5_ETF_Rotation_JQ43083",
    display="A5 14只核心ETF轮动 (#43083)",
    group="production",
    weights={},  # 非因子策略, weights=empty
    description=_A5_DESC,
    factors_needed=[],  # 不需要股票因子
    holding_periods=["W"],
))
```

---

## 附录 A: 文件清单

### 新增文件

| 文件 | 估行数 | 用途 |
|------|--------|------|
| `data/etf_universe.py` | ~200 | ETF池定义 + 动量评分 + 面板加载 |
| `backtesting/strategies/etf_jq43083_rotation.py` | ~250 | BaseStrategy 子类 |
| `cli_commands/strategy_jq43083.py` | ~150 | CLI 执行入口 |
| `scripts/validate_a5_etf_rotation.py` | ~200 | OOS 三段验证脚本 |
| `tests/data/test_etf_universe.py` | ~100 | ETF 池单元测试 |
| `tests/strategies/test_jq43083_rotation.py` | ~150 | 策略单元测试 |

### 修改文件

| 文件 | 改动 |
|------|------|
| `backtesting/strategies/__init__.py` | `import analysis_v2.backtesting.strategies.etf_jq43083_rotation` (自动注册) |
| `strategies/production/__init__.py` | 注册 `A5_ETF_Rotation_JQ43083` 的 StrategyMeta |
| `docs/tasks/migration_checklist.md` | 标记 A5 完成 |

## 附录 B: 依赖关系

| 前置 | 需完成 | 备注 |
|------|--------|------|
| B0-3 | trailing stop 共享组件 | A5 先自包含，B0-3 上线后切换 |
| `etf_hist` 数据 | ✅ 存在 (`data_cache/market_data/daily/etf_hist/`) | 通过 `AutoDataSource.get_etf_hist()` |
| `BacktestRunner.run(signal_list=)` | ✅ 已支持 | `runner.py:64` 有 `_run_daily_hold_backtest` |
| ETF 代码标准化 | ✅ 已有 `_etf_code_variants()` | `data/storage.py:1198` |
