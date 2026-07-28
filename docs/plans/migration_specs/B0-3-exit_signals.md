# B0-3 — Exit Signals 退出信号模块 技术方案

**优先级:** P1 | **预估工时:** 5 天 | **核心目标:** P6 DD -38.57% → -20%

---

## 1. 背景与动机

P6 第二工资 V1 策略（4 稳定因子等权持仓）夏普 1.302, 年化 +28.21%，但最大回撤 **-38.57%**。根因是：退出仅靠固定持有期（`holding_days=20`），无任何止损/止盈/趋势跟踪退出。30+ 入场信号完备，0 退出信号。

目标：引入 `TrailingStop + ProfitTarget + CalendarExit` 三个退出信号，在 engine 和 sparse_signal 两个路径叠加退出 mask，将 P6 DD 压到 -20% 以内。

---

## 2. 现状摸底

### 2.1 signals/ 目录 0 退出信号

`signals/__init__.py` 共导出 40 个信号类，全部是 **入场/方向判断** 信号（cross, divergence, sentiment, calendar, regime 等）。0 个退出信号（exit signal）。

`SignalBase` (signals/base.py:97) 的 `detect()` 抽象方法签名：`detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame`。所有子类都按单标的时序检测设计，批量检测通过 `SignalDetector` 封装。退出信号需要接受 **持仓维度**（symbol + entry_price + high_since_buy + holding_days），与现有入口不兼容。

### 2.2 StopLossManager 孤儿代码

`backtesting/risk_stop_loss.py` 已实现 `StopLossManager`，含：
- `check_position_stop(symbol, price, buy_price, high_since_buy)` → bool — 硬止损 + 追踪止损
- `check_portfolio_stop(nav, peak, daily_ret)` → list[str] — 组合级止损
- `check_consecutive_losses(results)` → bool — 断路器
- `check_time_stop(holding_days)` → bool — 最大持仓

`StopLossConfig` 默认参数：
- `position_stop_loss_pct: 0.05` — 硬止损 5%
- `trailing_stop_activation_pct: 0.03` — 追踪止损激活阈值 3%
- `trailing_stop_distance_pct: 0.02` — 追踪止损回撤 2%

**问题**：`StopLossManager` 仅在 `risk_stop_loss.py` 中定义，`engine.py` 和 `sparse_signal.py` 均未 import/引用。完全是孤儿代码。

### 2.3 回测器无退出钩子

**sparse_signal.py `daily_hold_backtest()`** (line 598-771) 主循环：
- 598-653 行：仅按 `h.exit_date <= dt` 卖出到期持仓
- 无止损/止盈/追踪止损切入点
- `HoldingRecord` 仅有 `(entry_date, exit_date, stock, shares, entry_price)` — 缺少 `high_since_buy` 字段

**engine.py** (line 104-155):
- `long_exits` 来自 `SignalGenerator.generate()` (QuantileSignalGenerator 的分位数下降退出)
- 支持叠加额外 exit mask：`long_exits = long_exits | exit_signals` — 这里就是注入点
- vectorbt 路径可直接叠加 exit DataFrame

---

## 3. API 设计

### 3.1 ExitSignal 基类（独立体系，不继承 SignalBase）

`SignalBase.detect(symbol, end_date)` 是针对单标的时序信号，退出信号需要 **持仓上下文**。故退出信号使用独立基类，不与现有 SignalBase 耦合。

```python
# analysis_v2/signals/exits/base.py

from abc import ABC, abstractmethod
from dataclasses import dataclass
import pandas as pd


@dataclass
class PositionContext:
    """An active position's state for exit-signal evaluation."""
    symbol: str
    entry_date: pd.Timestamp
    entry_price: float
    high_since_entry: float          # updated each bar
    low_since_entry: float           # updated each bar
    holding_days: int                # calendar/bar count
    current_price: float
    current_nav: float | None = None # optional portfolio NAV
    peak_nav: float | None = None    # optional portfolio peak NAV


@dataclass
class ExitSignalResult:
    """Result from an exit-signal evaluation."""
    should_exit: bool
    reason: str = ""                  # e.g. "trailing_stop", "profit_target", "calendar"
    exit_price_modifier: float | None = None  # optional alternative exit price


class ExitSignal(ABC):
    name: str = ""
    description: str = ""

    @abstractmethod
    def evaluate(self, ctx: PositionContext) -> ExitSignalResult:
        ...
```

### 3.2 TrailingStop

继承 `ExitSignal`，实现经典的固定比率追踪止损。

```python
class TrailingStop(ExitSignal):
    name = "trailing_stop"
    description = "Fixed-ratio trailing stop: activates after gain >= activation_pct, trail from high."

    def __init__(self, activation_pct: float = 0.03, distance_pct: float = 0.02):
        self.activation_pct = activation_pct
        self.distance_pct = distance_pct

    def evaluate(self, ctx: PositionContext) -> ExitSignalResult:
        gain_since_entry = (ctx.high_since_entry - ctx.entry_price) / ctx.entry_price
        if gain_since_entry < self.activation_pct:
            return ExitSignalResult(False)
        drawdown_from_high = (
            ctx.high_since_entry - ctx.current_price
        ) / ctx.high_since_entry
        if drawdown_from_high >= self.distance_pct:
            return ExitSignalResult(True, f"trailing_stop: {drawdown_from_high:.1%} drop from peak")
        return ExitSignalResult(False)
```

JQ 典型参数：3% 激活 / 2% 距离。激进：5% / 3%。保守：2% / 1.5%。

### 3.3 ProfitTarget

固定比率止盈 — 达到目标收益立即退出。

```python
class ProfitTarget(ExitSignal):
    name = "profit_target"
    description = "Fixed profit target: exit when gain >= target_pct."

    def __init__(self, target_pct: float = 0.10):
        self.target_pct = target_pct

    def evaluate(self, ctx: PositionContext) -> ExitSignalResult:
        gain = (ctx.current_price - ctx.entry_price) / ctx.entry_price
        if gain >= self.target_pct:
            return ExitSignalResult(True, f"profit_target: {gain:.1%} gain")
        return ExitSignalResult(False)
```

P6 原期望止盈 2%，但 2% 过于激进会导致频繁换手、交易成本吞噬收益。推荐 10%-15% 作为主止盈线，可选 5% 作为保守版。

### 3.4 CalendarExit

按持有日历日强制退出 — 替代 `daily_hold_backtest` 现在 `holding_days` 简单逻辑。

```python
class CalendarExit(ExitSignal):
    name = "calendar_exit"
    description = "Time-based exit: force close after max_holding_bars."

    def __init__(self, max_holding_bars: int = 10):
        self.max_holding_bars = max_holding_bars

    def evaluate(self, ctx: PositionContext) -> ExitSignalResult:
        if ctx.holding_days >= self.max_holding_bars:
            return ExitSignalResult(
                True, f"calendar_exit: held {ctx.holding_days} days"
            )
        return ExitSignalResult(False)
```

### 3.5 StopLoss（重新包装 StopLossManager）

复用 `StopLossManager.check_position_stop()` 逻辑，包装为 ExitSignal：

```python
class HardStopLoss(ExitSignal):
    name = "hard_stop_loss"
    description = "Fixed-ratio stop loss: exit when loss >= stop_loss_pct."

    def __init__(self, stop_loss_pct: float = 0.05):
        self.stop_loss_pct = stop_loss_pct

    def evaluate(self, ctx: PositionContext) -> ExitSignalResult:
        loss = (ctx.current_price - ctx.entry_price) / ctx.entry_price
        if loss <= -self.stop_loss_pct:
            return ExitSignalResult(True, f"stop_loss: {loss:.1%} loss")
        return ExitSignalResult(False)
```

---

## 4. 回测器集成

### 4.1 daily_hold_backtest 退出钩子点

在 `sparse_signal.py:598-653` 的退出循环中插入：

```python
# --- exit hook: check exit signals ---
HoldingRecord.high_since_buy = None  # new field
HoldingRecord.low_since_buy = None   # new field

for dt in dates:
    # --- update position context for open holdings ---
    for h in portfolio.holdings:
        price = close.loc[dt, h.stock]
        if pd.notna(price):
            h.high_since_buy = max(h.high_since_buy or 0, price)
            h.low_since_buy = min(h.low_since_buy or price, price)

    # --- exit signal evaluation (before time-based exit) ---
    early_exit = []
    for h in portfolio.holdings:
        ctx = PositionContext(
            symbol=h.stock,
            entry_date=h.entry_date,
            entry_price=h.entry_price,
            high_since_entry=h.high_since_buy,
            low_since_entry=h.low_since_buy,
            holding_days=(dt - h.entry_date).days,
            current_price=close.loc[dt, h.stock],
        )
        for sig_name, sig in exit_signals.items():
            result = sig.evaluate(ctx)
            if result.should_exit:
                early_exit.append(h)
                break

    # --- merge early exits into matured ---
    all_exits = set(early_exit) | set(matured)
    # ... sell logic on all_exits ...
```

### 4.2 engine.py vectorbt exit mask

`engine.py:125-126` 已有 exit mask 叠加逻辑：

```python
if exit_signals is not None:
    long_exits = long_exits | exit_signals  # overlay exit mask
```

新增参数 `exit_signals: pd.DataFrame | None` 到 `single_factor_backtest` 签名。调用方可在回测前生成 exit mask DataFrame（date × symbol, True=应退出），直接叠加。

### 4.3 双线方案（sparse_signal + engine）

| 路径 | 集成方式 | 适用场景 |
|------|---------|---------|
| `sparse_signal.daily_hold_backtest` | 主循环内逐持仓 eval ExitSignal 链 | 信号驱动回测（P1-P6 策略） |
| `engine.py` 单因子回测 | 预生成 exit mask DataFrame 叠加 | 因子评估场景（analysis-v2 eval run） |

两条路径不重复实现逻辑：`TrailingStop.evaluate()` 等核心逻辑在 `ExitSignal` 子类中实现，sparse_signal 实时调用，engine 批量预计算后传 mask。

---

## 5. 代码骨架（~150 行）

```
analysis_v2/signals/exits/
├── __init__.py          # 导出 ExitSignal, TrailingStop, ProfitTarget, CalendarExit, HardStopLoss
├── base.py              # PositionContext, ExitSignalResult, ExitSignal(ABC)
├── trailing_stop.py     # TrailingStop
├── profit_target.py     # ProfitTarget
├── calendar_exit.py     # CalendarExit
└── hard_stop_loss.py    # HardStopLoss（包装 risk_stop_loss.py 逻辑）
```

**修改（已有文件）：**

1. `analysis_v2/backtesting/sparse_signal.py`:
   - `HoldingRecord` 增加 `high_since_buy: float` / `low_since_buy: float` 字段
   - `daily_hold_backtest()` 增加参数 `exit_signals: dict[str, ExitSignal] | None = None`
   - 退出循环前插入 exit signal hook

2. `analysis_v2/backtesting/engine.py`:
   - `single_factor_backtest()` 增加参数 `exit_signals: pd.DataFrame | None`
   - 在 line 125 处叠加 `long_exits = long_exits | exit_signals`

---

## 6. 实施步骤与工时

| 天 | 任务 | 产出 |
|:--:|------|------|
| 1 | 创建 `signals/exits/` 目录 + `ExitSignal` 基类 + 4 个子类 | skeleton 可 import |
| 2 | 集成到 `sparse_signal.py`: HoldingRecord 扩展 + 退出钩子 | 回测能跑 exit signal |
| 3 | 集成到 `engine.py`: exit_signals 参数 + mask 叠加 | 单因子回测支持退出 |
| 4 | P6 策略调参：trailing 3%/2% + profit 10% + calendar 20d | DD -38% → ~-20% |
| 5 | 回测验证 + 回归测试 + ruff/mypy | 验收通过 |

## 7. 验收门槛

| # | 条件 | 检查方式 |
|:--:|------|----------|
| 1 | 4 个 ExitSignal 子类均可 import，继承 ExitSignal(ABC) | `pytest tests/signals/exits/` |
| 2 | `daily_hold_backtest(exit_signals={...})` 使用退出信号正确提前卖出 | 回测 trade log 对比天数 |
| 3 | P6 策略 DD -38.57% → -20% within（年化收益损失 ≤ 5%） | `analysis-v2 backtest run P6 --exit-signals trailing=0.03/0.02,profit=0.10` |
| 4 | engine.py 单因子回测叠加 exit mask 后 trade count 增加 | `analysis-v2 eval run --factor prod_amt_std --exit-mask` |
| 5 | ruff + mypy 零错误 | `ruff check . && mypy analysis_v2/` |
| 6 | `StopLossManager` 被正式引用，不再孤儿代码 | 至少一个回测路径 import |
