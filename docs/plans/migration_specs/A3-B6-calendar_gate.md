# A3 + B1-6 技术实施规范：CalendarGate + #47562 小市值月空仓策略

> **关联项**: A3（独立 alpha 策略）、B1-6（CalendarGate 共享组件）
> **来源**: JQ 社区 #47562 — 26/26 全正收益，89.35% 年化，Sharpe 3.00，DD -18.63%
> **核心机制**: 小市值因子 + 1/4/7/10 月空仓切换货币基金（银华日利 511880）
> **状态**: 草案 v1 — 2026-07-07

---

## 目录

1. [CalendarGate 信号组件](#1-calendargate-信号组件)
2. [货币基金集成](#2-货币基金集成)
3. [A3 策略实现](#3-a3-策略实现)
4. [B1-6 已有策略集成](#4-b1-6-已有策略集成)
5. [OOS 验证计划](#5-oos-验证计划)
6. [代码骨架](#6-代码骨架)
7. [验证步骤](#7-验证步骤)

---

## 1. CalendarGate 信号组件

### 1.1 文件位置

```
analysis_v2/
  signals/
    calendar_gate.py       ← 新增：CalendarGate 信号
```

### 1.2 设计思路

CalendarGate 是一个**市场择时退出信号**：在指定月份（如 1/4/7/10 月）前 N 个交易日，发出清仓信号（signal=0），其他时间正常持仓（signal=1）。

与现有 `signals/calendar.py` 中的 `MonthEffectSignal` 不同：
- `MonthEffectSignal` 是**入场信号**（月初买、月末买）
- `CalendarGate` 是**退出信号**（月前清仓）—— 仓库目前 0 个退出信号，这是第一个

### 1.3 `SignalBase` 接口适配

现有 `SignalBase` 的 `detect(symbol, end_date)` 签名是针对单标的的逐日检测（返回 signal DataFrame）。CalendarGate 需要一个**不同的接口模式**：

- **模式 A（SignalBase 兼容）**: 给定 symbol + date → 返回该日是否应空仓
- **模式 B（批量）**: 给定日期范围 + 可选股票列表 → 返回 `pd.Series(date→float)` 或 `pd.DataFrame(date×symbol→float)`，其中 1.0 = 正常仓位，0.0 = 空仓

**实施建议**: 实现 `CalendarGate` 同时支持两种模式，模式 B 用于回测集成（按日期切片），模式 A 用于通过 `SignalRegistry` 发现和调用。

### 1.4 类设计

```python
class CalendarGateSignal(SignalBase):
    """日历空仓门信号 — 在指定月份前清仓。
    
    Signal 输出语义:
      1.0 = 正常持仓（不受门控影响）
      0.0 = 应清仓（切换到货币基金/现金）
    """
    
    name = "calendar_gate"
    signal_type = "calendar_exit"      # ← 新增 signal_type，与其他入场信号区分
    description = "日历空仓门：指定月份前清仓，月后恢复"
    tags = ["exit", "calendar", "cash_management"]
    timeframe = "daily"
    
    def __init__(
        self,
        exit_months: list[int] | None = None,   # 空仓月份（1=一月），默认 [1,4,7,10]
        buffer_days: int = 5,                     # 空仓日前 N 个交易日开始清仓
        exit_target: str = "cash",                # 退出目标: "cash" | "511880"
        data_source=None,
    ):
        ...
```

### 1.5 信号生成逻辑

```
给定: exit_months=[1,4,7,10], buffer_days=5

对于每一个 exit_month m:
  1. 找到 m 月的第一个交易日 → first_trading_day(m)
  2. 往前推 buffer_days 个交易日 → gate_open_date(m)
  3. [gate_open_date(m), first_trading_day(m) - 1] → signal = 0.0
  4. 当月剩余时间 → signal = 1.0

非空仓月份的月末最后交易日 → signal = 1.0（正常）
```

**边界情况**:
- 如果 `exit_month` 刚好是回测开始月份 → 从 `[开始日期, gate_open_date]` 阶段视为 1.0（已来不及清仓）
- 如果 `exit_month` 跨年 → 每年独立计算，不需要显式年份参数
- `buffer_days` 超过前一个月剩余交易日 → 合约数量，前移 git commit 以容纳

### 1.6 信号输出格式

```python
# 批量模式（回测用）:
generate_gate_series(
    trading_dates: pd.DatetimeIndex,
) -> pd.Series  # index=trading_dates, values=float (0.0 or 1.0)

# SignalBase 兼容模式（单日单票）:
detect(
    symbol: str,          # 忽略，CalendarGate 不限股票
    end_date: str | None,
) -> pd.DataFrame  # columns=["date", "type", "direction", "strength", "metadata"]
```

---

## 2. 货币基金集成

### 2.1 数据现状

| ETF | 代码 | 状态 |
|-----|------|------|
| 银华日利 | 511880.SH | ETF 历史数据在 `etf_hist/` 目录中存在，列名为 `etf_code` |
| 华宝添益 | 511990.SH | 同上 |

`etf_hist` 按日期分区（`date=YYYY-MM-DD/data.parquet`），每行一个 ETF 的 OHLCV 数据。

### 2.2 数据加载路径

```python
from analysis_v2.data import AutoDataSource

# 方案 A：通过标准数据源接口
ds = AutoDataSource()
mmf_data = ds.get_etf_daily(
    symbols=["511880.SH"],
    start="2018-01-01",
    end="2026-07-07",
)

# 方案 B：直接读 etf_hist (Parquet)
# etf_hist 列名: etf_code, open, high, low, close, volume, amount, _source
```

### 2.3 回测中的现金处理

#### 场景 1：银华日利数据可用

在回测引擎中，CalendarGate 清仓期的资金不闲置，而是「持有」511880.SH。

```python
# 回测集成点：
# 在每个 rebalance date，检查 CalendarGate 信号：
#   - signal == 0.0 → 卖空所有股票仓位 → 买入 511880.SH（100% 仓位）
#   - signal == 1.0 → 卖空 511880.SH → 买入选中股票（正常仓位）
```

#### 场景 2：银华日利数据不可用

回退为无风险利率模拟：

```python
# 回测引擎的 AssetConfig 已有 cash_interest_rate=0.02
# risk_free_rate=0.03
# 清仓期资金按 risk_free_rate 计息
```

#### 现有基础设施

`backtesting/multi_asset.py` 已有 `cash_asset` 参数：
```python
def run_multi_asset_backtest(
    ...
    cash_asset: str | None = None,    # "511880.SH" → 用 ETF 日收益替代现金利息
    risk_free_rate: float = 0.03,
): ...
```

这个可以直接复用：把 CalendarGate 清仓期的资金路由到 `cash_asset="511880.SH"`。

### 2.4 持仓切换的冲击成本估算

| 操作 | 成本 | 说明 |
|------|------|------|
| 清仓（卖股票）| 0.1-0.3% / 边 | 正常 A 股卖单成本 |
| 买入 511880.SH | ≈ 0%（免印花税） | 货币 ETF 交易费用极低 |
| 恢复持仓（卖 511880）| ≈ 0% | 同上 |
| 恢复持仓（买股票）| 0.1-0.3% / 边 | 正常 A 股买单成本 |

**每年清仓-恢复 1-2 次（如 1/4 月模式），年化交易成本约 0.6-1.2%。**

---

## 3. A3 策略实现

### 3.1 文件位置

```
analysis_v2/
  cli_commands/
    strategy_jq47562.py       ← 新增：A3 策略 CLI 命令
  strategies/
    production/
      __init__.py              ← 注册 A3 策略的 StrategyMeta
```

### 3.2 策略参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| 股票池 | `market_cap_inv` top 20-30 | 小市值因子排名前 20-30 只 |
| 调仓频率 | 每周（每周二） | 与 JQ 原始一致 |
| 持仓数 | 20-30 | JQ 原始 20 只，扩展可到 30 |
| 空仓月份 | `[1, 4, 7, 10]` | 每年 1/4/7/10 月空仓 |
| 清仓提前 | 5 个交易日 | `buffer_days=5` |
| 空仓资产 | 银华日利 511880 | 如数据不可用 → 现金 |
| 手续费 | 0.05% | 双边 |
| 滑点 | 0.1% | 单边 |

### 3.3 调仓日逻辑

```
每个 rebalance date d:
  1. 加载 CalendarGate 信号 gate_signal[d]
  2. 如果 gate_signal[d] == 0.0:
     - 当前持仓 → 全部卖出
     - 资金 → 511880.SH（或现金）
     - 跳过调仓
  3. 如果 gate_signal[d] == 1.0:
     - 上次空仓？→ 先卖 511880.SH → 恢复现金
     - 加载 market_cap_inv 因子（已有 prod_market_cap_inv）
     - 全市场排名，取 top 20-30
     - 等权买入
  4. 记录调仓后的持仓
```

### 3.4 CLI 接口

```python
# cli_commands/strategy_jq47562.py

def register(subparsers):
    parser = subparsers.add_parser("strategy-jq47562", help="A3: #47562 小市值+月空仓")
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--end", default="2026-07-07")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--exit-months", nargs="+", type=int, default=[1,4,7,10])
    parser.add_argument("--buffer-days", type=int, default=5)
    parser.add_argument("--cash-etf", default="511880.SH")
    parser.add_argument("--output", help="输出目录（可选）")

def run(args):
    # 1. 加载 market_cap_inv 因子面板
    # 2. 生成 CalendarGate 信号序列
    # 3. 按 rebalance 日执行调仓
    # 4. 生成回测结果
```

### 3.5 策略注册到 StrategyMeta

```python
# strategies/production/__init__.py

_P7_EXPRESSIONS 旁边或独立注册
```

---

## 4. B1-6 已有策略集成

### 4.1 `CalendarGate` 作为可组合覆盖层

B1-6 的目标不是新写策略，而是提供一个**插入式退出覆盖层**，任何现有持仓策略（P6、P3、P4、C6、C7 等）都可附加。

### 4.2 A/B 测试框架架构

```
                                  ┌──────────────────┐
                                  │   Original         │
                                  │   Strategy (P6)    │
                                  └────────┬─────────┘
                                           │
                      ┌────────────────────┼────────────────────┐
                      │                    │                    │
                      ▼                    ▼                    ▼
              ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
              │ Without Gate  │    │  With Gate   │    │ With Gate    │
              │ (baseline)    │    │ (exit month) │    │ (etf mode)   │
              └──────────────┘    └──────────────┘    └──────────────┘
```

### 4.3 回测集成点

在 `backtesting/runner.py` 中，`BacktestRunner.run()` 增加可选 `calendar_gate` 参数：

```python
class BacktestRunner:
    def run(
        self,
        ohlcv: pd.DataFrame,
        *,
        factor: pd.DataFrame | None = None,
        signals: pd.DataFrame | None = None,
        signal_list: dict[str, list[str]] | None = None,
        calendar_gate: CalendarGateSignal | None = None,   # ← 新增
        cash_asset: str | None = "511880.SH",              # ← 新增
        **kwargs,
    ):
        # 在调仓日逻辑中插入 gate 检查
```

每个 rebalance 日，在信号生成和持仓计算之间插入 gate 检查：

```python
def _apply_calendar_gate(
    self,
    rebalance_dates: list[pd.Timestamp],
    calendar_gate: CalendarGateSignal,
    trading_calendar: pd.DatetimeIndex,
) -> dict[str, bool]:
    """返回 {date_str: should_liquidate}"""
```

### 4.4 覆盖层改动量

| 文件 | 改动 | 行数（估） |
|------|------|-----------|
| `backtesting/runner.py` | `run()` 加参数 + `_apply_calendar_gate()` | +30 行 |
| `backtesting/engine.py` | 支持调仓时全清仓信号 | +15 行 |
| `backtesting/multi_asset.py` | 已有 `cash_asset` 参数，不需改 | 0 |
| 现有策略文件 | 不修改 | 0 |

### 4.5 注册到 CLI

```bash
# 用法示例：
analysis-v2 backtest run \
  --strategy P6_SecondSalaryV1 \
  --calendar-gate          \        # 开启 CalendarGate
  --exit-months 1 4 7 10           # 空仓月份

# 对比运行：
analysis-v2 backtest run \
  --strategy P6_SecondSalaryV1 \
  --a-b-test calendar_gate          # A/B 模式：同时跑 with/without
```

---

## 5. OOS 验证计划

### 5.1 三段窗口

| 窗口 | 标签 | 市场特征 |
|------|------|----------|
| 2018-01 ~ 2020-12 | OOS1 | 贸易战 + 新冠 + 复苏 |
| 2021-01 ~ 2023-12 | OOS2 | 后疫情轮动 + 加息 |
| 2024-01 ~ 2026-07 | OOS3 | 近期（JQ 原始训练期）|

### 5.2 A3 独立策略验证

| 验证项 | 通过门槛 | 说明 |
|--------|---------|------|
| 三段 OOS Sharpe | 每段 > 0.8 | 衰减容忍，原始 3.00 过高 |
| 最小/最大 Sharpe 比 | > 0.4 | 一致性 |
| 最大回撤 | ≤ -22% | 原始 -18.63% 加成本 |
| 正收益月份 | ≥ 55% | |
| 与 P6 相关性 | ≤ 0.5 | 独立性 |
| 滑点灵敏度 | 0.1% / 0.3% 皆通过 | 交易成本不敏感 |

### 5.3 B1-6 辅助验证

| 验证项 | 通过门槛 | 说明 |
|--------|---------|------|
| P6 + Gate vs P6 纯 | Sharpe 不降 | Gate 不伤害非空仓期 |
| P6 + Gate DD | 比纯 P6 低 ≥ 3% | Gate 保护有效 |
| 空仓期收益 | ≥ 无风险利率 | 银华日利不亏钱 |
| 每年 Gate 触发 | 1-4 次（按月份配）| 预期内 |

### 5.4 灵敏度测试

| 参数 | 范围 | 关注 |
|------|------|------|
| `exit_months` | `[1,4]` / `[1,4,7,10]` / `[1]` | 不同频率 |
| `buffer_days` | 3 / 5 / 10 / 20 | 清仓速度 |
| `top_k` | 10 / 20 / 30 / 50 | 容量测试 |
| 手续费 | 0.05% / 0.1% / 0.3% | 成本不敏感检验 |
| `cash_asset` | 511880 / 511990 / 现金 | 货币基金选择 |

### 5.5 `market_cap_inv` 备选方案

如果 `prod_market_cap_inv` 数据不可用（缺失日期或未计算）：

```python
# 回退方案
def fallback_market_cap_inv(date: str) -> pd.Series:
    """使用 load_meta_panel("stock_valuation") 中的 circ_mv 计算"""
    panel = cache.load_meta_panel("stock_valuation", date, date)
    # 取当日截面 circ_mv, 排名取倒数（大市值→低分）
    ...
```

---

## 6. 代码骨架

### 6.1 `signals/calendar_gate.py`

```python
"""CalendarGate — 日历空仓门信号。
可在指定月份前清仓，月后恢复持仓。
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from analysis_v2.signals.base import SignalBase

logger = logging.getLogger(__name__)


class CalendarGateSignal(SignalBase):
    """日历空仓门 —— 在指定月份前 N 个交易日清仓。

    信号语义:
      1.0 = 正常持仓
      0.0 = 清仓（退出到现金/货币基金）

    用法:
        gate = CalendarGateSignal(exit_months=[1,4,7,10], buffer_days=5)
        series = gate.generate_gate_series(trading_calendar)
        # series: date → 0.0 or 1.0
    """

    name = "calendar_gate"
    signal_type = "calendar_exit"
    description = "日历空仓门：指定月份前清仓，切换货币基金"
    timeframe = "daily"
    tags = ["exit", "calendar", "cash_management"]

    def __init__(
        self,
        exit_months: list[int] | None = None,
        buffer_days: int = 5,
        exit_target: str = "cash",
        data_source=None,
    ):
        super().__init__(data_source)
        self.exit_months = sorted(set(exit_months or [1, 4, 7, 10]))
        self.buffer_days = buffer_days
        self.exit_target = exit_target

        if not all(1 <= m <= 12 for m in self.exit_months):
            raise ValueError(f"exit_months must be in [1,12], got {self.exit_months}")

    def generate_gate_series(
        self,
        trading_dates: pd.DatetimeIndex,
    ) -> pd.Series:
        """生成日期序列的空仓信号。

        Args:
            trading_dates: 交易日历（所有交易日）。

        Returns:
            pd.Series: index=trading_dates, values=float (0.0=清仓, 1.0=正常)
        """
        if len(trading_dates) == 0:
            return pd.Series(dtype=float)

        dates = pd.DatetimeIndex(sorted(trading_dates))
        signal = pd.Series(1.0, index=dates, dtype=float)

        for year in range(dates.year.min(), dates.year.max() + 1):
            year_dates = dates[dates.year == year]
            for month in self.exit_months:
                month_dates = year_dates[year_dates.month == month]
                if len(month_dates) == 0:
                    continue
                first_trade = month_dates[0]
                loc = list(dates).index(first_trade)
                gate_open_idx = max(0, loc - self.buffer_days)
                for i in range(gate_open_idx, loc):
                    signal.iloc[i] = 0.0

        return signal

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        """SignalBase 兼容的 detect 接口。

        返回一个 DataFrame，列: [date, type, direction, strength, metadata]
        """
        end = pd.Timestamp(end_date) if end_date else pd.Timestamp.now()

        cal = self.data_source.get_trading_calendar(
            start_date=(end - pd.DateOffset(years=1)).strftime("%Y-%m-%d"),
            end_date=end.strftime("%Y-%m-%d"),
        )
        if cal is None or len(cal) == 0:
            return pd.DataFrame(columns=["date", "type", "direction", "strength", "metadata"])

        cal_idx = pd.DatetimeIndex(cal)
        series = self.generate_gate_series(cal_idx)

        today_signal = series.get(end, 1.0)
        month = end.month

        if today_signal == 0.0:
            direction = "sell"
            signal_type = "calendar_exit"
            strength = 0.8
        elif month in self.exit_months and end.day <= 10:
            direction = "hold"
            signal_type = "calendar_gate_inactive"
            strength = 0.5
        else:
            direction = "hold"
            signal_type = "calendar_normal"
            strength = 0.5

        return pd.DataFrame([{
            "date": end,
            "type": signal_type,
            "direction": direction,
            "strength": strength,
            "metadata": {
                "exit_months": self.exit_months,
                "buffer_days": self.buffer_days,
                "exit_target": self.exit_target,
                "gate_signal": today_signal,
            },
        }])


def compute_calendar_gate_weights(
    gate_signal: pd.Series,
    base_weights: pd.DataFrame | dict[str, float],
    cash_symbol: str = "511880.SH",
) -> dict[str, Any]:
    """根据 CalendarGate 信号调整持仓权重。

    Args:
        gate_signal: 每日信号序列 (date → 0.0/1.0).
        base_weights: 正常调仓日的权重 (symbol→weight 或 date×symbol).
        cash_symbol: 空仓期的现金替代 ETF 代码。

    Returns:
        调整后的 {symbol: weight}，gate==0 日所有 weight 给 cash_symbol。
    """
    ...
```

### 6.2 `cli_commands/strategy_jq47562.py`

```python
"""A3: #47562 小市值 + CalendarGate 月空仓策略。"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from analysis_v2.core.config import TEMP_DIR
from analysis_v2.core.factor_cache import FactorCache
from analysis_v2.backtesting.runner import BacktestRunner
from analysis_v2.backtesting.types import BacktestConfig
from analysis_v2.signals.calendar_gate import CalendarGateSignal

logger = logging.getLogger(__name__)


def register(subparsers) -> None:
    parser = subparsers.add_parser(
        "strategy-jq47562",
        help="A3: #47562 小市值 + 月空仓 (CalendarGate)",
    )
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--end", default="2026-07-07")
    parser.add_argument("--top-k", type=int, default=20, help="持仓数")
    parser.add_argument(
        "--exit-months", type=int, nargs="+", default=[1, 4, 7, 10],
        help="空仓月份 (1=一月)",
    )
    parser.add_argument("--buffer-days", type=int, default=5, help="提前清仓天数")
    parser.add_argument("--cash-etf", default="511880.SH", help="空仓持有标的")
    parser.add_argument("--output", default=None, help="输出目录")


def run(args) -> dict:
    cache = FactorCache()

    # 1. 加载小市值因子
    factor = cache.get("prod_market_cap_inv", args.start, args.end)

    # 2. 生成 CalendarGate 信号
    gate = CalendarGateSignal(
        exit_months=args.exit_months,
        buffer_days=args.buffer_days,
        exit_target=args.cash_etf,
    )
    # 获取交易日历
    trading_dates = pd.DatetimeIndex(factor.index)
    gate_series = gate.generate_gate_series(trading_dates)

    # 3. 根据 gate 调整因子值
    # gate==0 的日期: 所有股票因子值 = -inf (不可选)，资金进 cash
    for dt in gate_series[gate_series == 0.0].index:
        if dt in factor.index:
            factor.loc[dt] = float("-inf")

    # 4. 加载行情数据
    ohlcv = cache.load_market_panel(args.start, args.end)

    # 5. 运行回测
    runner = BacktestRunner()
    config = BacktestConfig(
        initial_capital=1_000_000,
        commission=0.0005,
        slippage=0.001,
    )
    result = runner.run(
        ohlcv=ohlcv,
        factor=factor,
        config=config,
        benchmark=None,
    )

    # 6. 输出
    output_dir = args.output or str(TEMP_DIR / "temp" / "research")
    ...

    return {"status": "ok", "output_dir": output_dir}
```

### 6.3 `backtesting/runner.py` 改动

```diff
 class BacktestRunner:
     def run(
         self,
         ohlcv: pd.DataFrame,
         *,
         factor: pd.DataFrame | None = None,
         signals: pd.DataFrame | None = None,
         signal_list: dict[str, list[str]] | None = None,
+        calendar_gate: CalendarGateSignal | None = None,
+        cash_asset: str | None = None,
         config: BacktestConfig | None = None,
         benchmark: pd.Series | None = None,
         n_quantiles: int = 5,
         **kwargs: Any,
     ) -> UnifiedBacktestResult:
+        if calendar_gate is not None:
+            # 在信号生成前应用 gate
+            gate_series = calendar_gate.generate_gate_series(ohlcv.index)
+            if factor is not None:
+                for dt in gate_series[gate_series == 0.0].index:
+                    if dt in factor.index:
+                        factor.loc[dt] = float("-inf")
+            # 记录 gate 元数据
+            self._gate_applied = True
+            ...
```

### 6.4 `strategies/production/__init__.py` 注册

```python
# 在 P7 (market cap size premium) 附近或之后：

_A3_DESC = (
    "A3 — #47562 小市值+CalendarGate 月空仓。\n\n"
    "因子: prod_market_cap_inv (已在 FactorRegistry 注册)\n"
    "门控: CalendarGate — 1/4/7/10 月前 5 个交易日清仓至银华日利\n"
    "调仓: 每周二, top-20 等权, 空仓期持有 511880.SH\n\n"
    "JQ 原始: 89.35% 年化, Sharpe 3.00, DD -18.63%, 26/26 正\n"
    "OOS 预期: 20-35% 年化, Sharpe 0.8-1.5, DD -22%"
)

_register(
    StrategyMeta(
        name="A3_CalendarJQ47562",
        display="A3 小市值月空仓 (#47562)",
        group="production",
        weights={"prod_market_cap_inv": 1.0},
        description=_A3_DESC,
        factors_needed=["prod_market_cap_inv"],
        holding_periods=["5d"],
    )
)
```

---

## 7. 验证步骤

### 7.1 组件单元测试

```bash
# CalendarGate 信号测试
pytest tests/signals/test_calendar_gate.py -v

# 测试用例：
#   1. exit_months=[1,4], buffer_days=5 → 1月前5天=0, 4月前5天=0
#   2. 无空仓月份 = 全是 1.0
#   3. buffer_days=0 → 仅空仓月首日=0
#   4. 跨年边界（12月→1月连续）
#   5. 交易日历不连续时正确
```

### 7.2 数据可用性检查

```bash
# 1. prod_market_cap_inv 因子
uv run python3 -c "
from analysis_v2.core.factor_cache import FactorCache
cache = FactorCache()
df = cache.get('prod_market_cap_inv', '2018-01-01', '2026-07-07')
print(f'可用天数: {len(df)}, 股票数: {len(df.columns)}')
"

# 2. 银华日利 511880.SH ETF 数据
uv run python3 -c "
from analysis_v2.data import AutoDataSource
ds = AutoDataSource()
df = ds.get_etf_daily(symbols=['511880.SH'], start='2018-01-01', end='2026-07-07')
print(f'ETF 数据天数: {len(df)}')
print(df.head())
"
```

### 7.3 OOS 验证

```bash
# A3 三段 OOS
uv run python3 scripts/validate_a3_jq47562.py

# B1-6 A/B 对比
uv run python3 scripts/validate_b6_calendar_gate.py \
  --strategies P6_SecondSalaryV1 P3_ConcentratedV3 C6_CompositeAlpha
```

### 7.4 输出验证

```python
# 验证 Checklist（手动检查）
OOS_METRICS = {
    "sharpe_ratio": "float ≥ 0.8",
    "annual_return": "float %",
    "max_drawdown": "float ≤ -22%",
    "calmar_ratio": "float ≥ 0.5",
    "win_rate": "float ≥ 55%",
    "monthly_hit_rate": "float ≥ 55%",
    "p6_correlation": "float ≤ 0.5",
    "gate_trigger_count": "int 4-16/year",
    "gate_period_return": "≥ risk_free_rate",
}
```

### 7.5 预期结果

| 指标 | A3 独立（OOS 衰减后）| B1-6 叠加 P6 |
|------|---------------------|--------------|
| Sharpe | 0.8 - 1.5 | 1.30 → 1.35-1.40 |
| 年化收益 | 15-35% | 28% → 26-30%（减少 2-3% 空仓期）|
| 最大回撤 | -18% ~ -22% | -38% → -30% ~ -35% |
| 月度正收益比 | 55-65% | ~70% → ~72% |
| 与 P6 相关性 | ~0.3-0.5（小市值+月效应）| 0.8-0.9（同一策略加 Gate）|

---

## 附录 A：文件清单

### 新增文件

| 文件 | 估行数 | 用途 |
|------|--------|------|
| `signals/calendar_gate.py` | ~150 | CalendarGate 信号组件 |
| `cli_commands/strategy_jq47562.py` | ~150 | A3 策略 CLI |
| `scripts/validate_a3_jq47562.py` | ~200 | A3 OOS 验证脚本 |
| `scripts/validate_b6_calendar_gate.py` | ~200 | B1-6 A/B 验证脚本 |
| `tests/signals/test_calendar_gate.py` | ~100 | CalendarGate 单元测试 |

### 修改文件

| 文件 | 改动 |
|------|------|
| `backtesting/runner.py` | `run()` 加 `calendar_gate` + `cash_asset` 参数 |
| `strategies/production/__init__.py` | 注册 `A3_CalendarJQ47562` 的 StrategyMeta |
| `docs/tasks/../migration_checklist.md` | 标记 A3/B1-6 完成 |

## 附录 B：依赖关系

| 前置 | 需完成 | 备注 |
|------|--------|------|
| `prod_market_cap_inv` 因子 | ✅ 已注册 | `factor_batch.run()` 已含 |
| 511880.SH ETF 数据 | ✅ `etf_hist/` 存在 | 通过 `AutoDataSource` 访问 |
| `CalendarGateSignal` | 本规范 | 核心组件 |
| `BacktestRunner` 修改 | 并行 | 只需加参数 |
