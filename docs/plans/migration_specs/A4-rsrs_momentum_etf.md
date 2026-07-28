# A4 — JQ558_0141 RSRS+动量+止损 ETF 轮动 技术方案

> **来源**: JQ 社区 #45671
> **JQ 实测**: 59.37% 年化 / Sharpe 3.10 / DD -6.30%（全策略最稳健）
> **核心机制**: RSRS 修正标准分 × 动量排名二阶段门 → ETF 池 → 移动止盈止损
> **依赖**: B0-3 (TrailingStop 退出信号) + B0-4 (RSRS×动量二阶段门)
> **状态**: 草案 v1 — 2026-07-07

---

## 目录

1. [策略概述](#1-策略概述)
2. [数据准备](#2-数据准备)
3. [RSRS 二阶段门设计（依赖 B0-4）](#3-rsrs-二阶段门设计依赖-b0-4)
4. [退出层（依赖 B0-3）](#4-退出层依赖-b0-3)
5. [回测集成](#5-回测集成)
6. [OOS 验证](#6-oos-验证)
7. [与 A5 关系](#7-与-a5-关系)
8. [代码骨架](#8-代码骨架)
9. [实施步骤与工时](#9-实施步骤与工时)

---

## 1. 策略概述

### 1.1 JQ 原始策略

JQ558_0141 是 JoinQuant 社区公认最稳健的 ETF 轮动策略，59.37% 年化 / Sharpe 3.10 / DD 仅 -6.30%。

核心流水线：

```
每个 rebalance 日:
  1. RSRS 修正标准分计算 (OLS high~low, z-score × r²)
  2. 二阶段门:
     阶段一: RSRS 过滤池 (RSRS scale < 0.5 的 ETF 不参与排名)
     阶段二: 动量截面排名 top-2/3 (仅限 RSRS 通过的池)
  3. 等权持仓
  4. 日间: TrailingStop (3% 激活, 2% 距离) + HardStop (-8%)
  5. 日间: ProfitTarget (+15%)
  6. 周频重平衡
```

三层逐级削减风险：
1. **ETF 池（非个股）** — 天然分散，无涨跌停流动性危机
2. **二阶段门** — RSRS 大盘定调 + 截面动量排名过滤，避免 RSRS 误报时全仓受损
3. **移动止盈止损** — portfolio-level -8% trailing drawdown 兜底

### 1.2 analysis_v2 现状对比

| 维度 | JQ558_0141 | analysis_v2 当前 |
|------|-----------|-------------------|
| ETF 池 | 8-10 只（核心宽基+主题） | `etf_rotation_rsrs_strategy.py` 8 只 |
| RSRS | 修正标准分 (z-score × r²) | 同上策略有自实现 OLS slope |
| 动量 | 20d 截面排名 top-2/3 | 同上策略 20d 动量 top-2 |
| **二阶段门** | RSRS **先**过滤池 → 动量**后**排名 | 当前先动量排名 → RSRS 后置缩放仓位 |
| 退出 | TrailingStop + ProfitTarget + HardStop | ❌ 无退出机制 |
| 调仓 | 周频 | 周频 |
| 现金 | 511880.SH | 无现金映射 |
| 回测 | 自实现 | 已有 `BacktestRunner` + `BaseStrategy` 框架 |

**核心差异**：

当前 `etf_rotation_rsrs_strategy.py` 的 RSRS 是 **后置仓位缩放**：
```
动量 top-2 → RSRS 缩放仓位 (1.0/0.5/0.0)
```

A4 的 RSRS 是 **前置池过滤**：
```
RSRS 过滤池 (scale≥0.5) → 动量排名 top-2/3 → 等权
```

后者更严格也更稳健——不符合 RSRS 条件的 ETF 根本不会参与排名，而非参与排名后被降权。

---

## 2. 数据准备

### 2.1 ETF 池

基于摸底结果，JQ558_0141 原始池逆推 + 流动性/上市日期验证：

#### 核心池 A（5 只宽基 — 流动性最好，RSRS 信号最稳健）

| 代码 | 名称 | 上市 | AUM 规模 | 2018 可用 |
|------|------|------|----------|-----------|
| 510300.SH | 沪深300ETF | 2012 | ~1200亿 | ✅ |
| 510500.SH | 中证500ETF | 2013 | ~800亿 | ✅ |
| 159915.SZ | 创业板ETF | 2011 | ~300亿 | ✅ |
| 512100.SH | 中证1000ETF | 2018 | ~200亿 | ✅ (2018-10 上市) |
| 588000.SH | 科创50ETF | 2020 | ~500亿 | ❌ (2020-11) |

#### 主题池 B（3 只 — 动量最强行业赛道）

| 代码 | 名称 | 上市 | AUM | 2018 可用 |
|------|------|------|-----|-----------|
| 512010.SH | 医药ETF | 2013 | ~150亿 | ✅ |
| 512880.SH | 证券ETF | 2016 | ~350亿 | ✅ |
| 518880.SH | 黄金ETF | 2013 | ~200亿 | ✅ |

#### 现金 ETF

| 代码 | 名称 | 说明 |
|------|------|------|
| 511880.SH | 银华日利ETF | 货币基金，全仓现金时持有 |

#### 池版本管理

```
池 v1 (2018-01 ~ 2020-10): 池 A (5 只，512100 2018-10 起) + 池 B (3 只)
池 v2 (2020-11 ~ 至今):  池 A (5 只，含 588000) + 池 B (3 只)

全周期存活子集 (6 只): 510300, 510500, 159915, 512010, 512880, 518880
```

### 2.2 数据加载接口

ETF 数据存储在 `data_cache/market_data/daily/etf_hist/`，Parquet 分区格式 `date=YYYY-MM-DD/`。

**无法使用 `FactorCache`**（只识别 stock_daily 表）。沿用 `cli_commands/beta.py:401-408` 的 DuckDB 直读路径：

```python
# analysis_v2/data/etf.py (新建)
"""ETF 数据加载接口 — DuckDB 直读 etf_hist Parquet。

独立于 FactorCache（不支持 ETF 代码识别），
与 beta.py:401-408 同模式。
"""

from __future__ import annotations

from typing import Any

import duckdb
import pandas as pd

__all__ = [
    "ETF_POOL_CORE",
    "ETF_POOL_THEMATIC",
    "ETF_POOL_CASH",
    "ALL_A4_SYMBOLS",
    "load_etf_panel",
    "load_etf_ohlcv",
    "get_a4_universe",
]

# ── Pool definitions ───────────────────────────────────────────────────

ETF_POOL_CORE: dict[str, str] = {
    "510300.SH": "沪深300ETF",
    "510500.SH": "中证500ETF",
    "159915.SZ": "创业板ETF",
    "512100.SH": "中证1000ETF",
    "588000.SH": "科创50ETF",
}

ETF_POOL_THEMATIC: dict[str, str] = {
    "512010.SH": "医药ETF",
    "512880.SH": "证券ETF",
    "518880.SH": "黄金ETF",
}

ETF_POOL_CASH: dict[str, str] = {
    "511880.SH": "银华日利ETF",
}

ALL_A4_SYMBOLS: list[str] = (
    list(ETF_POOL_CORE) + list(ETF_POOL_THEMATIC) + list(ETF_POOL_CASH)
)


def get_a4_universe(date: str) -> list[str]:
    """按日期返回适用的 A4 ETF 池。"""
    dt = pd.Timestamp(date)
    core = list(ETF_POOL_CORE)
    thematic = list(ETF_POOL_THEMATIC)
    cash = list(ETF_POOL_CASH)
    if dt < pd.Timestamp("2018-10-01"):
        # 512100 上市前: 4 core + 3 thematic + cash
        core = [s for s in core if s != "512100.SH"]
    if dt < pd.Timestamp("2020-11-01"):
        # 588000 上市前: exclude
        core = [s for s in core if s != "588000.SH"]
    return core + thematic + cash


def load_etf_panel(
    symbols: list[str],
    start: str,
    end: str,
) -> dict[str, pd.DataFrame]:
    """DuckDB 直读 etf_hist Parquet，返回多列面板。

    Returns:
        {
            "close":   DataFrame(date × symbol),
            "high":    DataFrame(date × symbol),
            "low":     DataFrame(date × symbol),
            "volume":  DataFrame(date × symbol),
            "amount":  DataFrame(date × symbol),
        }
    """
    sym_str = ", ".join(repr(s) for s in symbols)
    con = duckdb.connect()
    raw = con.execute(f"""
        SELECT etf_code AS symbol, date, open, high, low, close, volume, amount
        FROM read_parquet(
            'data_cache/market_data/daily/etf_hist/**/*.parquet',
            union_by_name=True
        )
        WHERE etf_code IN ({sym_str})
          AND date >= '{start}' AND date <= '{end}'
    """).fetchdf().drop_duplicates(["date", "symbol"])
    con.close()

    panels: dict[str, pd.DataFrame] = {}
    for col in ["close", "high", "low", "volume", "amount"]:
        panels[col] = (
            raw.pivot(index="date", columns="symbol", values=col)
            .sort_index()
            .astype(float)
        )
    return panels


def load_etf_ohlcv(
    symbols: list[str],
    start: str,
    end: str,
) -> dict[str, pd.DataFrame]:
    """返回 {symbol: DataFrame(columns=[open,high,low,close,volume,amount])}。"""
    panels = load_etf_panel(symbols, start, end)
    ohlcv: dict[str, pd.DataFrame] = {}
    dates = panels["close"].index
    for sym in symbols:
        if sym not in panels["close"].columns:
            continue
        df = pd.DataFrame({"date": dates})
        for col in ["open", "high", "low", "close", "volume", "amount"]:
            if col in panels:
                df[col] = panels[col].get(sym, float("nan")).values
        ohlcv[sym] = df.set_index("date").dropna(how="all")
    return ohlcv
```

#### 验证命令

```bash
python3 -c "
from analysis_v2.data.etf import load_etf_panel
p = load_etf_panel(['510300.SH'], '2025-01-01', '2025-01-10')
print(p['close'].shape, p['close'].columns.tolist())
"
```

---

## 3. RSRS 二阶段门设计（依赖 B0-4）

### 3.1 第一阶段：RSRS 修正标准分

复用 `etf_rotation_rsrs_strategy.py:111-145` 的 OLS 计算，扩展为面板函数。

**计算过程**：

```
对每只 ETF sym:
  1. 取最近 n=18 日 high 和 low
  2. OLS 回归: high = α + β × low + ε
     → 斜率 β (RSRS slope, 支撑阻力强度)
  3. 滚动 z-score: zscore_i = (β_i - μ(β_{i-m:i})) / σ(β_{i-m:i})
     m = 700 (长周期标准化窗口)
  4. 修正标准分: rsrs_score = zscore × r²^(2×ret_quantile)
     → ret_quantile: 近 m 日收益波动的截面分位数
  5. 归一化至 [0, 1]: rsrs_scale = clip((rsrs_score + 1) / 2, 0, 1)
```

**阈值规则**（二阶段门入口条件）：

| rsrs_scale | 含义 | 操作 |
|------------|------|------|
| ≥ 0.7 | 强买入信号 | 允许进入动量排名，full scale |
| 0.5 ~ 0.7 | 弱买入信号 | 允许进入动量排名，scale 缩放仓位 |
| 0.3 ~ 0.5 | 中性 | 允许进入动量排名，但 scale 很低 |
| < 0.3 | 拒绝信号 | 不参与动量排名（从池中移除） |

**全池被拒处理**：若所有 ETF 的 rsrs_scale < 0.3 → 全仓现金（511880.SH）。

### 3.2 第二阶段：动量排名过滤

在 RSRS 通过的 ETF 子集上做截面动量排名：

```
1. 动量分: mom_20(sym) = close[-1] / close[-21] - 1
2. 排名:   rank = momentum.rank(ascending=False)
3. 选择:   top_n = max(2, min(3, len(filtered_pool) - 1))
4. 选中:   selected = selected ∩ {sym: rsrs_scale[sym] >= 0.3}
```

**权重计算**（防御性缩放）：

```
per_etf_weight = 1 / len(selected)
portfolio_scale = min(rsrs_scale[sym] for sym in selected)
weight[sym] = per_etf_weight × portfolio_scale
```

即"最弱 RSRS 信号门控整个组合仓位"。

### 3.3 伪代码实现

```python
# analysis_v2/cli_commands/etf_a4.py — 信号管线

from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.data.etf import ALL_A4_SYMBOLS, load_etf_panel


# ── RSRS 计算 ───────────────────────────────────────────────────────

def compute_rsrs_slope_panel(
    high: pd.DataFrame,
    low: pd.DataFrame,
    window: int = 18,
) -> pd.DataFrame:
    """计算每只 ETF 每日 RSRS OLS 斜率面板。

    OLS: high = α + β × low + ε, 滚动 window 天。

    Returns:
        DataFrame(date × symbol): RSRS β 值
    """
    symbols = high.columns.intersection(low.columns)
    slopes: dict[str, pd.Series] = {}

    for sym in symbols:
        h = high[sym].dropna()
        l_ = low[sym].dropna()
        common = h.index.intersection(l_.index)
        h = h.reindex(common)
        l_ = l_.reindex(common)

        beta_series = pd.Series(np.nan, index=common)
        for i in range(window, len(common)):
            lo = l_.iloc[i - window : i].values
            hi = h.iloc[i - window : i].values
            if np.isnan(lo).any() or np.isnan(hi).any():
                continue
            x = lo - lo.mean()
            y = hi - hi.mean()
            denom = (x * x).sum()
            if denom == 0:
                continue
            beta = (x * y).sum() / denom
            beta_series.iloc[i] = beta
        slopes[sym] = beta_series

    result = pd.DataFrame(slopes)
    return result.reindex(high.index).fillna(method="ffill")


def compute_rsrs_scale_panel(
    high: pd.DataFrame,
    low: pd.DataFrame,
    window: int = 18,
    norm_window: int = 700,
) -> pd.DataFrame:
    """计算 RSRS 修正标准分面板，归一化至 [0, 1]。

    rsrs_scale = clip((zscore × r² + 1) / 2, 0, 1)
    """
    symbols = high.columns.intersection(low.columns)
    scale_series: dict[str, pd.Series] = {}

    for sym in symbols:
        h = high[sym].dropna()
        l_ = low[sym].dropna()
        common = h.index.intersection(l_.index)
        h = h.reindex(common)
        l_ = l_.reindex(common)
        n = len(common)

        betas = np.full(n, np.nan)
        r2s = np.full(n, np.nan)

        for i in range(window, n):
            lo = l_.iloc[i - window : i].values
            hi = h.iloc[i - window : i].values
            if np.isnan(lo).any() or np.isnan(hi).any():
                continue
            x = lo - lo.mean()
            y = hi - hi.mean()
            denom = (x * x).sum()
            if denom == 0:
                continue
            beta = (x * y).sum() / denom
            hi_pred = beta * lo + (h.iloc[i] - beta * l_.iloc[i])
            ss_res = np.sum((hi - hi_pred) ** 2)
            ss_tot = np.sum((hi - np.mean(hi)) ** 2)
            r2 = max(0.0, 1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
            betas[i] = beta
            r2s[i] = r2

        beta_series = pd.Series(betas, index=common)
        r2_series = pd.Series(r2s, index=common)

        # z-score 长窗口标准化
        z = (
            beta_series
            - beta_series.rolling(norm_window, min_periods=window).mean()
        ) / beta_series.rolling(norm_window, min_periods=window).std().replace(0, np.nan)

        # 修正标准分: zscore × r²
        rsrs_signal = z * r2_series

        # 归一化至 [0, 1]
        scale = rsrs_signal.clip(-1, 1).apply(lambda x: (x + 1) / 2)
        scale_series[sym] = scale.fillna(0.5)

    result = pd.DataFrame(scale_series)
    return result.reindex(high.index).fillna(method="ffill")


# ── 动量计算 ─────────────────────────────────────────────────────────

def compute_momentum_panel(
    close: pd.DataFrame,
    window: int = 20,
) -> pd.DataFrame:
    """计算动量面板: (close[t] / close[t-window] - 1)。"""
    return close.pct_change(window)


# ── 二阶段门 ─────────────────────────────────────────────────────────

def generate_a4_signals(
    rsrs_scale: pd.DataFrame,
    momentum: pd.DataFrame,
    rsrs_min: float = 0.3,
    top_n: int = 2,
) -> pd.DataFrame:
    """二阶段门信号生成。

    阶段一: RSRS 过滤池 (rsrs_scale >= rsrs_min)
    阶段二: 动量截面排名 top-N
    全池被拒 → 511880.SH 现金信号。

    Returns:
        DataFrame(date × symbol): 0/1 信号矩阵
    """
    symbols = rsrs_scale.columns.intersection(momentum.columns)
    dates = rsrs_scale.index.intersection(momentum.index)
    signals = pd.DataFrame(0, index=dates, columns=list(symbols) + ["511880.SH"])

    for date in dates:
        rsrs_row = rsrs_scale.loc[date].reindex(symbols)
        mom_row = momentum.loc[date].reindex(symbols)

        # 阶段一: RSRS 过滤
        passed = rsrs_row[rsrs_row >= rsrs_min].dropna().index

        # 全池被拒 → 现金
        if len(passed) == 0:
            signals.loc[date, "511880.SH"] = 1
            continue

        # 阶段二: 动量排名
        filtered_mom = mom_row.reindex(passed).dropna()
        if filtered_mom.empty:
            signals.loc[date, "511880.SH"] = 1
            continue

        top_k = min(top_n, max(1, len(filtered_mom)))
        selected = filtered_mom.sort_values(ascending=False).head(top_k).index

        signals.loc[date, selected] = 1

    return signals


def compute_a4_portfolio_scale(
    rsrs_scale: pd.DataFrame,
    signals: pd.DataFrame,
) -> pd.DataFrame:
    """计算组合级仓位缩放比例。

    对每个日期，取选中的 ETF 中最小的 rsrs_scale 作为组合缩放。
    """
    scale = pd.DataFrame(0.0, index=signals.index, columns=signals.columns)
    for date in signals.index:
        selected = signals.columns[signals.loc[date] > 0]
        selected = [s for s in selected if s != "511880.SH"]
        if not selected:
            continue
        min_rsrs = rsrs_scale.loc[date, selected].min()
        for sym in selected:
            scale.loc[date, sym] = min_rsrs
    return scale


# ── 回测集成 ─────────────────────────────────────────────────────────

def run_a4_backtest(
    close: pd.DataFrame,
    high: pd.DataFrame,
    low: pd.DataFrame,
    signals: pd.DataFrame,
    portfolio_scale: pd.DataFrame | None = None,
    start: str = "2018-01-01",
    end: str = "2026-07-07",
) -> dict[str, Any]:
    """A4 回测入口。

    使用 single_factor_backtest + exit_signals 模式。
    当 B0-3 未上线时用自包含 TrailingStop。
    """
    # 训练期 + 回测期拆分: 前 700 天为 RSRS 训练
    warmup = pd.Timestamp(start) + pd.DateOffset(days=700)
    bt_start = warmup.strftime("%Y-%m-%d")

    bt_close = close.loc[bt_start:end]
    bt_signals = signals.loc[bt_start:end]
    bt_signals = bt_signals.reindex(columns=bt_close.columns, fill_value=0)

    from analysis_v2.backtesting.runner import BacktestRunner
    from analysis_v2.backtesting.types import BacktestConfig

    config = BacktestConfig(
        initial_capital=1_000_000,
        commission=0.00015,
        slippage=0.0005,
        stamp_tax=0.0,
        t_plus_1=True,
        rebalance_freq="W",
    )

    signal_dict: dict[str, list[str]] = {}
    for date in bt_signals.index:
        row = bt_signals.loc[date]
        picks = row[row > 0].index.tolist()
        signal_dict[str(date.date())] = picks

    runner = BacktestRunner(config)

    # 构建 ohlcv DataFrame (multi-index columns or flat)
    ohlcv = close.copy()
    ohlcv.columns = pd.MultiIndex.from_product([["close"], ohlcv.columns])

    result = runner.run(
        ohlcv=ohlcv,
        signal_list=signal_dict,
        config=config,
    )

    return {
        "status": "ok",
        "strategy": "a4_rsrs_momentum_etf",
        "period": f"{bt_start}~{end}",
        "total_return_pct": round(result.total_return * 100, 2),
        "annual_return_pct": round(result.annual_return * 100, 2),
        "sharpe_ratio": round(result.sharpe_ratio, 4),
        "max_drawdown_pct": round(result.max_drawdown * 100, 2),
        "result": result,
    }
```

### 3.4 与 B0-4 的依赖契约

B0-4 上线后，`rsrs_gate_rules.py` 需提供：

```python
# B0-4 承诺提供的 API (analysis_v2/ml/platform/components/rules/rsrs_gate_rules.py)
def apply_two_stage_rsrs_gate(
    high: pd.DataFrame,       # date × symbol
    low: pd.DataFrame,        # date × symbol
    close: pd.DataFrame,      # date × symbol
    momentum_panel: pd.DataFrame,  # date × symbol, 20d momentum
    rsrs_min_threshold: float = 0.3,
    top_n: int = 2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """二阶段门输出。

    Returns:
        (pass_flag, scale) — 两个 date×symbol DataFrame
        pass_flag: 0/1 是否选中
        scale: [0, 1] 组合仓位缩放比例
    """
```

A4 在 B0-4 上线前用自包含实现（上节 `compute_rsrs_scale_panel` + `generate_a4_signals`），上线后迁移到 `apply_two_stage_rsrs_gate`。

---

## 4. 退出层（依赖 B0-3）

### 4.1 TrailingStop

JQ558_0141 使用标准参数：

| 退出信号 | 参数 | JQ 原始参数 | 说明 |
|----------|------|-------------|------|
| TrailingStop | activation_pct | 3% | 收益超过 3% 后激活 |
| TrailingStop | distance_pct | 2% | 从最高点回撤 2% 触发 |
| HardStopLoss | stop_loss_pct | 8% | 硬止损 -8% |
| ProfitTarget | target_pct | 15% | 止盈 +15% |
| PortfolioTrailingDrawdown | dd_pct | 8% | 组合级 8% 回撤清仓 |

A4 自包含实现（B0-3 上线前）：

```python
# analysis_v2/cli_commands/etf_a4.py (内联)
# B0-3 上线后: from analysis_v2.signals.exits import TrailingStop, ProfitTarget, HardStopLoss

@dataclass
class A4ExitManager:
    """退出管理器 — 自包含版本，B0-3 上线后替换为共享组件。"""

    trailing_activation: float = 0.03
    trailing_distance: float = 0.02
    hard_stop: float = 0.08
    profit_target: float = 0.15
    portfolio_dd: float = 0.08

    def check_symbol_exit(
        self,
        sym: str,
        entry_price: float,
        high_since_entry: float,
        current_price: float,
    ) -> tuple[bool, str]:
        """检查单 ETF 退出条件。"""
        gain = (current_price - entry_price) / entry_price
        if gain <= -self.hard_stop:
            return True, f"hard_stop {gain:.1%}"
        if gain >= self.profit_target:
            return True, f"profit_target {gain:.1%}"
        if gain >= self.trailing_activation:
            drop = (high_since_entry - current_price) / high_since_entry
            if drop >= self.trailing_distance:
                return True, f"trailing_stop {drop:.1%}"
        return False, ""

    def check_portfolio_exit(
        self,
        peak_nav: float,
        current_nav: float,
    ) -> bool:
        """组合级回撤检查。"""
        dd = (peak_nav - current_nav) / peak_nav
        return dd >= self.portfolio_dd
```

### 4.2 止损行为

| 触发 | 行为 | 后果 |
|------|------|------|
| TrailingStop 单 ETF | 卖出该 ETF | 资金分配给剩余持仓或转现金 |
| HardStop 单 ETF | 卖出该 ETF | 同上 |
| ProfitTarget 单 ETF | 卖出该 ETF | 同上 |
| 组合 8% DD | 全仓清空 | 全部转 511880.SH，持仓归零 |
| 全部持仓被清空 | 全仓转 511880.SH | 下一个 rebalance 日恢复正常入场 |

**最小保护期**：新入场 ETF 前 5 天不触发 trailing stop（避免噪音退出）。

---

## 5. 回测集成

### 5.1 策略注册

A4 作为独立 CLI 子命令，与 `beta.py` 并列：

```
analysis_v2/cli_commands/
├── __init__.py
├── beta.py              # Beta 多因子 ETF 轮动 (已有)
├── etf_a4.py            # A4 RSRS+动量+止损 (新建)
└── ...
```

**不注册为 `BaseStrategy` 子类**（与 A5 一致选择）。A4 的信号流（DuckDB 直读 → RSRS 面板 → 二阶段门 → signal_list → runner）与 `generate_signals(close, **kwargs)` 接口不完全对齐——`generate_signals` 假定因子面板已预计算，A4 需要 panel 级 RSRS 计算（rolling OLS），无法纯靠回测器驱动。更清晰的架构：

1. `cli_commands/etf_a4.py` — 编排层：加载数据 → 计算 RSRS 面板 → 二阶段门 → 跑回测 → 输出报告
2. `signals/etf_a4_signals.py` — 信号函数：纯数据变换，可单元测试
3. `data/etf.py` — 数据加载：DuckDB 直读 (共享给 A5)

### 5.2 CLI 命令

```bash
# 完整回测
analysis-v2 etf-a4 run --start 2018-01-01 --end 2026-07-07

# 缩短回测（调试用）
analysis-v2 etf-a4 run --start 2020-01-01 --end 2023-12-31 --top-n 3

# 参数字段覆盖
analysis-v2 etf-a4 run --rsrs-min 0.5 --mom-window 40 --top-n 2

# 退出层调参
analysis-v2 etf-a4 run --trailing-activation 5.0 --trailing-distance 3.0

# OOS 三段验证
analysis-v2 etf-a4 validate

# 参数网格搜索
analysis-v2 etf-a4 grid --param rsrs_min:0.3,0.4,0.5 --param top_n:2,3
```

#### CLI 骨架

```python
# analysis_v2/cli_commands/etf_a4.py

"""A4 — JQ558_0141 RSRS+动量+止损 ETF 轮动。

Pipeline:
  1. Load ETF pool via DuckDB parquet read
  2. Compute RSRS z-score panel (rolling OLS high~low)
  3. Compute 20d momentum panel
  4. Two-stage gate: RSRS filter → momentum rank
  5. Weekly rebalance signals
  6. Backtest with exit signals (TrailingStop + HardStop + ProfitTarget)
  7. Report metrics
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from analysis_v2.backtesting.types import BacktestConfig
from analysis_v2.core.config import TEMP_DIR
from analysis_v2.core.cli_output import header, info
from analysis_v2.core.run_context import get_run_context
from analysis_v2.data.etf import ALL_A4_SYMBOLS, get_a4_universe, load_etf_panel

logger = logging.getLogger(__name__)


def register(subparsers) -> None:
    p = subparsers.add_parser(
        "etf-a4",
        help="A4: JQ558_0141 RSRS+动量+止损 ETF轮动",
    )
    sub = p.add_subparsers(dest="etf_a4_command", required=True)

    # ── run ───────────────────────────────────────────────────────────
    run_p = sub.add_parser("run", help="跑 A4 回测")
    run_p.add_argument("--start", default="2018-01-01")
    run_p.add_argument("--end", default="2026-07-07")
    run_p.add_argument("--top-n", type=int, default=2, help="每期持仓ETF数")
    run_p.add_argument("--rsrs-min", type=float, default=0.3, help="RSRS 池过滤阈值")
    run_p.add_argument("--mom-window", type=int, default=20, help="动量窗口")
    run_p.add_argument("--rsrs-window", type=int, default=18, help="RSRS OLS窗口")
    run_p.add_argument("--rsrs-norm", type=int, default=700, help="RSRS 归一化窗口")
    run_p.add_argument("--trailing-activation", type=float, default=3.0)
    run_p.add_argument("--trailing-distance", type=float, default=2.0)
    run_p.add_argument("--hard-stop", type=float, default=8.0)
    run_p.add_argument("--profit-target", type=float, default=15.0)
    run_p.add_argument("--portfolio-dd", type=float, default=8.0)
    run_p.add_argument("--output", default=None)
    run_p.add_argument("--json", action="store_true")

    # ── validate ──────────────────────────────────────────────────────
    val_p = sub.add_parser("validate", help="三段 OOS 验证")
    val_p.add_argument("--json", action="store_true")

    # ── grid ──────────────────────────────────────────────────────────
    grid_p = sub.add_parser("grid", help="参数网格搜索")
    grid_p.add_argument("--rsrs-min", type=float, nargs="+", default=[0.3, 0.4, 0.5])
    grid_p.add_argument("--top-n", type=int, nargs="+", default=[2, 3])
    grid_p.add_argument("--json", action="store_true")


def run(args) -> dict[str, Any]:
    """执行 A4 回测。"""
    header("A4: JQ558_0141 RSRS+动量+止损 ETF轮动")

    symbols = get_a4_universe(args.start)
    info(f"ETF pool: {len(symbols)} symbols at {args.start}")
    info(
        f"Params: top_n={args.top_n}, rsrs_min={args.rsrs_min}, "
        f"mom_window={args.mom_window}, rsrs_window={args.rsrs_window}"
    )

    # 1. Load data
    panels = load_etf_panel(symbols, args.start, args.end)
    close = panels["close"]
    high = panels["high"]
    low = panels["low"]

    # 2. Compute RSRS scale
    rsrs_scale = compute_rsrs_scale_panel(
        high, low,
        window=args.rsrs_window,
        norm_window=args.rsrs_norm,
    )

    # 3. Compute momentum
    momentum = compute_momentum_panel(close, window=args.mom_window)

    # 4. Two-stage gate
    signals = generate_a4_signals(
        rsrs_scale, momentum,
        rsrs_min=args.rsrs_min,
        top_n=args.top_n,
    )

    # 5. Run backtest
    result = run_a4_backtest(
        close, high, low, signals,
        start=args.start, end=args.end,
    )

    # 6. Report
    info(f"Sharpe: {result['sharpe_ratio']:.4f}")
    info(f"Ann.Return: {result['annual_return_pct']:.2f}%")
    info(f"Max DD: {result['max_drawdown_pct']:.2f}%")

    if args.output:
        out_dir = Path(args.output)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "result.json").write_text(json.dumps(
            {k: v for k, v in result.items() if k != "result"}, indent=2
        ))

    return result


def validate(args) -> dict[str, Any]:
    """三段 OOS 验证。"""
    windows = [
        ("OOS1", "2018-01-01", "2020-12-31"),
        ("OOS2", "2021-01-01", "2023-12-31"),
        ("OOS3", "2024-01-01", "2026-07-07"),
    ]
    results: dict[str, Any] = {}
    for name, start, end in windows:
        info(f"Validating {name}: {start} → {end}")
        rslt = run_backtest_for(start, end)
        results[name] = rslt
        info(
            f"  {name}: Sharpe={rslt['sharpe_ratio']:.4f}, "
            f"Ann={rslt['annual_return_pct']:.2f}%, "
            f"DD={rslt['max_drawdown_pct']:.2f}%"
        )
    return {"status": "ok", "windows": results}


def grid(args) -> dict[str, Any]:
    """参数网格搜索。"""
    grid_results: list[dict[str, Any]] = []
    top_n_options = args.top_n or [2, 3]
    rsrs_min_options = args.rsrs_min or [0.3, 0.4, 0.5]

    for top_n in top_n_options:
        for rsrs_min in rsrs_min_options:
            rslt = run_backtest_for(
                "2018-01-01", "2026-07-07",
                top_n=top_n, rsrs_min=rsrs_min,
            )
            grid_results.append({
                "top_n": top_n,
                "rsrs_min": rsrs_min,
                "sharpe": rslt["sharpe_ratio"],
                "ann_return_pct": rslt["annual_return_pct"],
                "max_dd_pct": rslt["max_drawdown_pct"],
            })
            info(
                f"  top_n={top_n} rsrs_min={rsrs_min}: "
                f"Sharpe={rslt['sharpe_ratio']:.4f}"
            )

    return {"status": "ok", "grid": grid_results}


def run_backtest_for(
    start: str,
    end: str,
    top_n: int = 2,
    rsrs_min: float = 0.3,
) -> dict[str, Any]:
    """执行指定时间段回测。"""
    symbols = get_a4_universe(start)
    panels = load_etf_panel(symbols, start, end)
    rsrs_scale = compute_rsrs_scale_panel(panels["high"], panels["low"])
    momentum = compute_momentum_panel(panels["close"])
    signals = generate_a4_signals(rsrs_scale, momentum, rsrs_min=rsrs_min, top_n=top_n)
    return run_a4_backtest(
        panels["close"], panels["high"], panels["low"], signals,
        start=start, end=end,
    )
```

---

## 6. OOS 验证

### 6.1 三段 OOS

| 窗口 | 标签 | 市场特征 | ETF 池 |
|------|------|----------|--------|
| 2018-01 ~ 2020-12 | OOS1 | 贸易战 + 新冠 + 复苏 | 核心4 + 主题3 + 现金 |
| 2021-01 ~ 2023-12 | OOS2 | 后疫情轮动 + 加息 | 核心5 + 主题3 + 现金 (含科创50) |
| 2024-01 ~ 2026-07 | OOS3 | 近期震荡 | 核心5 + 主题3 + 现金 |

#### 验收门槛

| 验证项 | 硬门槛 | 软门槛 | 说明 |
|--------|--------|--------|------|
| 三段 OOS Sharpe | 每段 ≥ 1.0 | 每段 ≥ 1.2 | JQ 原始 3.10 是全周期 IS+OOS |
| 三段 OOS DD | 每段 ≤ -10% | 每段 ≤ -8% | JQ 原始 -6.30% 含数据前瞻成分 |
| 全周期 Sharpe | ≥ 1.5 | ≥ 2.0 | 合理衰减因子 |
| 全周期 DD | ≤ -10% | ≤ -8% | 最稳健策略的底线 |
| 月度胜率 | ≥ 58% | ≥ 62% | |
| Calmar 比 | ≥ 2.0 | ≥ 3.0 | 年化/最大回撤 |
| 与 P6 日收益相关性 | ≤ 0.3 | ≤ 0.2 | ETF vs 股票正交性 |
| 与 HS300 相关性 | ≤ 0.6 | ≤ 0.5 | ETF 组合天然高，但需证明独立性 |
| 实盘成本后年化 | ≥ 18% | ≥ 22% | ETF 万1.5 × 2 + 0.5bps 滑点 |

### 6.2 ETF 池敏感性

| 测试 | 预期 | 通过标准 |
|------|------|----------|
| 全周期仅存活子集（6只） | Sharpe 衰减 ≤ 0.3 | 仍 ≥ 1.2 |
| 留一验证（每次移除1只） | Sharpe 波动 ≤ 0.4 | 无单 ETF 主导 |
| 随机替换 1 只 ETF | Sharpe 波动 ≤ 0.3 | 对池不敏感 |
| 替换 518880 为 513100 | 观察变化 | 黄金 vs 纳指对比 |
| 更换数据源（DUCKDB 不同分区） | 结果一致 | 数值误差 < 0.1% |

### 6.3 预期表现

| 指标 | JQ 原始(IS) | A4 预期(OOS) | 说明 |
|------|------------|-------------|------|
| 年化收益 | 59.37% | 20-35% | JQ 全周期 IS+OOS，A4 严格 OOS |
| Sharpe | 3.10 | 1.2-2.0 | 衰减因子 0.4-0.65 合理 |
| DD | -6.30% | -8~-12% | 加上实盘滑点后的合理放宽 |
| 年均交易次数 | ~50 | ~40-60 | 周频重平衡 + 退出触发 |
| RSRS 全池现金占比 | ~25% | 20-40% | RSRS 充分做功的证据 |
| 日均持仓数量 | ~2 | 1.5-2.5 | 集中在 top-2/3 |

### 6.4 验证脚本

```bash
# OOS 验证
analysis-v2 etf-a4 validate --json

# 网格搜索
analysis-v2 etf-a4 grid --rsrs-min 0.3 0.4 0.5 --top-n 2 3 --json

# 单段手工验证
analysis-v2 etf-a4 run --start 2018-01-01 --end 2020-12-31
analysis-v2 etf-a4 run --start 2021-01-01 --end 2023-12-31
analysis-v2 etf-a4 run --start 2024-01-01 --end 2026-07-07

# 池敏感性
analysis-v2 etf-a4 run --start 2018-01-01 --etf-pool core_only
```

---

## 7. 与 A5 关系

### 7.1 结构相同点

| 维度 | A4 | A5 |
|------|----|----|
| 资产类别 | ETF | ETF |
| 数据源 | DuckDB `etf_hist/` | DuckDB `etf_hist/` |
| 框架 | `cli_commands/` 独立子命令 | `cli_commands/` 独立子命令 |
| 数据加载 | `data/etf.py` `load_etf_panel()` | `data/etf_universe.py` `load_etf_ohlcv()` |
| 回测路径 | `BacktestRunner.run(signal_list=...)` | `BacktestRunner.run(signal_list=...)` |
| 退出信号 | TrailingStop (B0-3) | TrailingStop (B0-3) |
| 调仓频率 | 周频 | 周频 |
| 现金去处 | 511880.SH | 511880.SH |
| 与 P6 正交性 | 预期 ≤ 0.3 | 预期 ≤ 0.3 |

### 7.2 差异：RSRS 二阶段门 vs 纯动量

| 维度 | A4 (JQ558_0141) | A5 (#43083) |
|------|------------------|-------------|
| JQ Sharpe | **3.10** | 1.21 |
| JQ DD | **-6.30%** | -21.39% |
| 核心机制 | RSRS 修正标准分 × **动量截面排名** | 复合多窗口动量评分 [5,10,20,60] |
| 信号复杂度 | 二阶段（RSRS 过滤 → 动量排名） | 单阶段（动量评分 → top-K） |
| ETF 池 | 8 只（宽基+主题） | 14 只（宽基+行业+跨境） |
| RSRS | ✅ 前置池门 | ❌ 无 |
| 动量 | 单窗口 20d | 复合多窗口加权 |
| Volume Filter | ❌ 无 | ✅ 日均成交额 500 万 |
| 止盈 | 15% ProfitTarget | 无 |
| 预期 Sharpe | 1.2-2.0 | 0.8-1.2 |
| 预期 DD | -8~-12% | -20~-25% |

### 7.3 共享组件

| 组件 | 位置 | 谁用 | 说明 |
|------|------|------|------|
| DuckDB ETF 加载 | `data/etf.py` | A4, A5, beta | 本规范定义 |
| `ALL_A4_SYMBOLS` | `data/etf.py` | A4 | A5 用 `ALL_ETF_SYMBOLS` |
| TrailingStop | B0-3 `signals/exits/` | A4, A5, P6 | B0-3 上线前自包含 |
| `BacktestRunner` | `backtesting/runner.py` | A4, A5, P1-P6 | 已有 |
| `rsrs_scale` 计算函数 | `signals/rsrs.py` 抽取或 `etf_a4.py` | A4, B0-4 | B0-4 决定最终位置 |
| `TwoStageGate` | B0-4 | A4 | B0-4 上线后迁移 |

**合并建议**：

A4 和 A5 不可完全合为同一策略（信号逻辑不同），但可以共享：
1. 数据加载接口（各自一层包装）
2. B0-3 退出信号（两策略都用）
3. `BacktestRunner` 回测器（已有）
4. ETF 池的子集（A4 Core ∩ A5 Pool = 510300, 510500, 159915, 512010）

考虑新增 `data/etf_common.py` 存放池交集和一般性函数（如 `build_etf_panel`），但 YAGNI — 等 3 个 ETF 策略都上线后再提取公共组件。

---

## 8. 代码骨架

### 8.1 `data/etf.py`（~180 行）

完整代码已在 [§2.2](#22-数据加载接口) 中以代码块给出，此处列出骨架：

```
analysis_v2/data/etf.py
├── ETF_POOL_CORE: dict        # 5 only-core ETFs
├── ETF_POOL_THEMATIC: dict    # 3 thematic ETFs
├── ETF_POOL_CASH: dict        # 511880
├── ALL_A4_SYMBOLS: list
├── get_a4_universe(date) -> list  # date-aware pool
├── load_etf_panel(symbols, start, end) -> dict
└── load_etf_ohlcv(symbols, start, end) -> dict
```

### 8.2 `cli_commands/etf_a4.py`（~450 行）

完整代码骨架已在 [§5.2](#52-cli-命令) 中以代码块给出，此处列函数清单：

```
analysis_v2/cli_commands/etf_a4.py
├── compute_rsrs_slope_panel(high, low, window) -> DataFrame
├── compute_rsrs_scale_panel(high, low, window, norm_window) -> DataFrame
├── compute_momentum_panel(close, window) -> DataFrame
├── generate_a4_signals(rsrs_scale, momentum, rsrs_min, top_n) -> DataFrame
├── compute_a4_portfolio_scale(rsrs_scale, signals) -> DataFrame
├── class A4ExitManager (自包含, B0-3 后替换)
│   ├── check_symbol_exit(sym, entry_price, high_since, current) -> (bool, str)
│   └── check_portfolio_exit(peak_nav, current_nav) -> bool
├── run_a4_backtest(close, high, low, signals, ...) -> dict
├── run_backtest_for(start, end, top_n, rsrs_min) -> dict
├── run(args) -> dict
├── validate(args) -> dict
├── grid(args) -> dict
└── register(subparsers)
```

### 8.3 合成代码（核心信号管线 + 退出管理器 + CLI 骨架）

以下为从 A4 各组件中抽取的核心逻辑合成代码段（~200 行，剔除重复，只包含 A4 特有的二阶段门 + 退出逻辑）：

```python
"""A4 核心合成 — JQ558_0141 RSRS+动量+止损 ETF轮动 信号管线 + 退出。

此文件是 A4 本规范的"唯一代码骨架"，
实际交付拆分为 data/etf.py + cli_commands/etf_a4.py 两个文件。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


# ═══════════════════════════════════════════════════════════════════════
# Signal pipeline
# ═══════════════════════════════════════════════════════════════════════

def _ols_slope(lo: np.ndarray, hi: np.ndarray) -> tuple[float, float]:
    """OLS slope & r² of high vs low."""
    x = lo - lo.mean()
    y = hi - hi.mean()
    denom = (x * x).sum()
    if denom == 0:
        return 0.0, 0.0
    beta = (x * y).sum() / denom
    hi_pred = beta * lo + (hi[0] - beta * lo[0])
    ss_res = ((hi - hi_pred) ** 2).sum()
    ss_tot = ((hi - hi.mean()) ** 2).sum()
    r2 = max(0.0, 1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    return beta, r2


def compute_rsrs_scale_panel(
    high: pd.DataFrame,
    low: pd.DataFrame,
    window: int = 18,
    norm_window: int = 700,
) -> pd.DataFrame:
    """RSRS 修正标准分面板 → [0, 1] scale."""
    symbols = high.columns.intersection(low.columns)
    scale_series: dict[str, pd.Series] = {}

    for sym in symbols:
        h = high[sym].dropna()
        l_ = low[sym].dropna()
        common = h.index.intersection(l_.index)
        h = h.reindex(common)
        l_ = l_.reindex(common)
        n = len(common)

        betas = np.full(n, np.nan)
        r2s = np.full(n, np.nan)
        for i in range(window, n):
            lo = l_.iloc[i - window : i].values
            hi = h.iloc[i - window : i].values
            if len(lo) < window or np.isnan(lo).any() or np.isnan(hi).any():
                continue
            beta, r2 = _ols_slope(lo, hi)
            betas[i] = beta
            r2s[i] = r2

        beta_s = pd.Series(betas, index=common)
        r2_s = pd.Series(r2s, index=common)
        roll = beta_s.rolling(norm_window, min_periods=window)
        z = (beta_s - roll.mean()) / roll.std().replace(0, np.nan)
        signal = z * r2_s
        scale = signal.clip(-1, 1).apply(lambda x: (x + 1) / 2)
        scale_series[sym] = scale.fillna(0.5)

    result = pd.DataFrame(scale_series)
    return result.reindex(high.index).fillna(method="ffill")


def generate_a4_signals(
    rsrs_scale: pd.DataFrame,
    momentum: pd.DataFrame,
    rsrs_min: float = 0.3,
    top_n: int = 2,
    cash_symbol: str = "511880.SH",
) -> pd.DataFrame:
    """二阶段门: RSRS 过滤 → 动量排名 → 0/1 信号矩阵."""
    symbols = rsrs_scale.columns.intersection(momentum.columns)
    dates = rsrs_scale.index.intersection(momentum.index)
    signals = pd.DataFrame(0, index=dates, columns=list(symbols) + [cash_symbol])

    for date in dates:
        rsrs_row = rsrs_scale.loc[date].reindex(symbols)
        mom_row = momentum.loc[date].reindex(symbols)

        passed = rsrs_row[rsrs_row >= rsrs_min].dropna().index
        if len(passed) == 0:
            signals.loc[date, cash_symbol] = 1
            continue

        filtered_mom = mom_row.reindex(passed).dropna()
        if filtered_mom.empty:
            signals.loc[date, cash_symbol] = 1
            continue

        top_k = min(top_n, max(1, len(filtered_mom)))
        selected = filtered_mom.sort_values(ascending=False).head(top_k).index
        signals.loc[date, selected] = 1

    return signals


# ═══════════════════════════════════════════════════════════════════════
# Exit management (self-contained, B0-3 上线后替换为共享组件)
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class A4ExitManager:
    """退出管理器 — 单 ETF + 组合级。"""

    trailing_activation: float = 0.03
    trailing_distance: float = 0.02
    hard_stop: float = 0.08
    profit_target: float = 0.15
    portfolio_drawdown: float = 0.08
    min_holding_days: int = 5

    def check_symbol_exit(
        self,
        entry_price: float,
        high_since_entry: float,
        current_price: float,
        holding_days: int,
    ) -> tuple[bool, str]:
        """单 ETF 退出检查。返回 (should_exit, reason)。"""
        if holding_days < self.min_holding_days:
            return False, ""
        gain = (current_price - entry_price) / entry_price
        if gain <= -self.hard_stop:
            return True, f"hard_stop {gain:.1%}"
        if gain >= self.profit_target:
            return True, f"profit_target {gain:.1%}"
        if gain >= self.trailing_activation:
            drop = (high_since_entry - current_price) / high_since_entry
            if drop >= self.trailing_distance:
                return True, f"trailing_stop {drop:.1%}"
        return False, ""

    def check_portfolio_exit(self, peak_nav: float, current_nav: float) -> tuple[bool, str]:
        """组合级回撤检查。"""
        if peak_nav <= 0:
            return False, ""
        dd = (peak_nav - current_nav) / peak_nav
        if dd >= self.portfolio_drawdown:
            return True, f"portfolio_dd {dd:.1%}"
        return False, ""


# ═══════════════════════════════════════════════════════════════════════
# OOS validation helper
# ═══════════════════════════════════════════════════════════════════════

def run_a4_backtest_standalone(
    close: pd.DataFrame,
    high: pd.DataFrame,
    low: pd.DataFrame,
    signals: pd.DataFrame,
    exit_mgr: A4ExitManager | None = None,
    initial_capital: float = 1_000_000.0,
    commission: float = 0.00015,
    slippage: float = 0.0005,
) -> dict[str, Any]:
    """简版回测（用于 OOS 验证，生产走 BacktestRunner）。"""
    if exit_mgr is None:
        exit_mgr = A4ExitManager()

    cash = initial_capital
    nav = initial_capital
    peak_nav = initial_capital
    holdings: dict[str, dict[str, Any]] = {}
    nav_history: list[float] = [nav]
    trade_log: list[dict[str, Any]] = []
    dates = signals.index.sort_values()

    for dt in dates:
        dt_str = str(dt.date())
        prices = close.loc[dt] if dt in close.index else pd.Series(dtype=float)

        # 1. 更新持仓行情 + 检查退出
        to_sell: list[str] = []
        for sym, pos in list(holdings.items()):
            px = prices.get(sym)
            if pd.isna(px) or px <= 0:
                continue
            pos["current_price"] = px
            pos["high_since_entry"] = max(pos["high_since_entry"], px)
            pos["holding_days"] += 1
            should_exit, reason = exit_mgr.check_symbol_exit(
                entry_price=pos["entry_price"],
                high_since_entry=pos["high_since_entry"],
                current_price=px,
                holding_days=pos["holding_days"],
            )
            if should_exit:
                to_sell.append(sym)
                cash += pos["shares"] * px * (1 - commission - slippage)
                trade_log.append({
                    "date": dt_str, "action": "exit", "symbol": sym,
                    "reason": reason, "price": px,
                })

        for sym in to_sell:
            holdings.pop(sym, None)

        # 2. 组合级回撤检查
        mtm = cash + sum(
            p["shares"] * prices.get(s, p["entry_price"])
            for s, p in holdings.items()
        )
        nav = mtm
        peak_nav = max(peak_nav, nav)
        port_exit, port_reason = exit_mgr.check_portfolio_exit(peak_nav, nav)
        if port_exit:
            for sym, pos in list(holdings.items()):
                px = prices.get(sym, pos["entry_price"])
                cash += pos["shares"] * px * (1 - commission - slippage)
            holdings.clear()
            trade_log.append({"date": dt_str, "action": "portfolio_exit", "reason": port_reason})
            nav = cash

        # 3. 执行重平衡信号
        row = signals.loc[dt]
        target = row[row > 0].index.tolist()

        if target:
            # 卖出不在目标中的持仓
            for sym in list(holdings):
                if sym not in target:
                    px = prices.get(sym)
                    if pd.notna(px) and px > 0:
                        cash += holdings[sym]["shares"] * px * (1 - commission - slippage)
                    holdings.pop(sym, None)

            # 买入新目标
            if target:
                per_target_cash = cash / len(target)
                for sym in target:
                    if sym == "511880.SH":
                        continue
                    px = prices.get(sym)
                    if pd.isna(px) or px <= 0:
                        continue
                    if sym in holdings:
                        continue
                    shares = per_target_cash / px
                    cost = shares * px * (1 + commission + slippage)
                    if cost <= cash:
                        holdings[sym] = {
                            "entry_price": px,
                            "high_since_entry": px,
                            "current_price": px,
                            "shares": shares,
                            "holding_days": 1,
                        }
                        cash -= cost
                        trade_log.append({
                            "date": dt_str, "action": "buy", "symbol": sym,
                            "shares": shares, "price": px,
                        })

        nav_history.append(nav)

    # 计算指标
    nav_series = pd.Series(nav_history, index=[signals.index[0]] + list(signals.index))
    returns = nav_series.pct_change().dropna()
    ann_ret = float(returns.mean()) * 252
    vol = float(returns.std()) * np.sqrt(252)
    sharpe = ann_ret / vol if vol > 0 else 0.0
    peak_nav_calc = nav_series.iloc[0]
    max_dd = 0.0
    for v in nav_series:
        peak_nav_calc = max(peak_nav_calc, v)
        dd = (v - peak_nav_calc) / peak_nav_calc
        max_dd = min(max_dd, dd)

    return {
        "strategy": "a4_rsrs_momentum_etf",
        "ann_return": ann_ret,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "volatility": vol,
        "total_return": float(nav_series.iloc[-1] / nav_series.iloc[0] - 1),
        "nav_series": nav_series,
        "trade_log": trade_log,
    }
```

### 8.4 文件结构

```
analysis_v2/
├── data/
│   └── etf.py                        ← 新建: ETF 池 + DuckDB 加载
├── cli_commands/
│   ├── __init__.py                   ← 注册 etf_a4 子命令
│   └── etf_a4.py                    ← 新建: A4 信号管线 + 回测 + CLI
├── signals/
│   └── (无改动, A4 自包含退出)
├── backtesting/
│   └── (无改动, 走 BacktestRunner)
└── docs/tasks/
    └── migration_specs/
        └── A4-rsrs_momentum_etf.md   ← 本文件

tests/
├── data/
│   └── test_etf.py                   ← ETF 池 + 数据加载测试
└── cli_commands/
    └── test_etf_a4.py                ← A4 信号管线 + 回测测试
```

### 8.5 修改现有文件

| 文件 | 改动 |
|------|------|
| `cli_commands/__init__.py` | 添加 `from .etf_a4 import register as register_etf_a4; register_subcommand("etf-a4", register_etf_a4)` |

---

## 9. 实施步骤与工时

### 9.1 步骤

| 日 | 任务 | 产出 | 验证 |
|:--:|------|------|------|
| **D1** | 新建 `data/etf.py`: ETF 池定义 + `load_etf_panel()` + `get_a4_universe()` | ~180 行 | `python -c "from analysis_v2.data.etf import load_etf_panel; p=load_etf_panel(['510300.SH'],'2025-01-01','2025-01-10'); print(p['close'].shape)"` |
| **D2** | 新建 `cli_commands/etf_a4.py`: RSRS 面板函数 + 动量面板函数 + 二阶段门 `generate_a4_signals()` | ~250 行 | `ruff check analysis_v2/cli_commands/etf_a4.py` |
| **D3** | A4ExitManager 自包含退出 + 单元测试 | ~120 行 | `pytest tests/cli_commands/test_etf_a4.py -v` |
| **D4** | `run_a4_backtest()` 函数 + `BacktestRunner` 集成 | ~80 行 | 周频回测跑通 |
| **D5** | CLI 注册 (`register` + `run` + `validate` + `grid`) | ~100 行 | `analysis-v2 etf-a4 --help` 正常 |
| **D6-7** | **OOS1 (2018-2020)**: 跑回测，记录 Sharpe / DD / 池现金比例 | 验证报告 | Sharpe ≥ 1.0, DD ≤ -10% |
| **D8-9** | **OOS2 (2021-2023)** + ETF 池敏感性（留一验证、替换验证） | 敏感性报告 | 同上 |
| **D10-11** | **OOS3 (2024-2026)** + 全周期汇总报告 | 全周期报告 | 三段 OOS 均通过 |
| **D12-13** | 参数网格搜索（rsrs_min: 0.3/0.4/0.5, top_n: 2/3, mom_window: 10/20/40） | 网格热力图 | 最优参数 vs 默认参数衰减 ≤ 0.2 Sharpe |
| **D14** | 实盘成本验证（ETF 万1.5×2 + 0.5bps 滑点 + T+1） | 成本后报告 | 成本后年化 ≥ 18% |
| **D15** | 与 P6 相关性计算 + 正交确认 | 相关性报告 | `corr(A4_daily_ret, P6_daily_ret) ≤ 0.3` |
| **D16** | `analysis-v2 doctor` 扫描 + ruff/mypy | 零问题 | `ruff check . && mypy analysis_v2/` |
| **D17-18** | PR 提交 + CI 全绿 | PR | CI 通过 |
| **D19-21** | buffer (15%) | — | — |

### 9.2 工时汇总

| 阶段 | 天数 | 占比 |
|------|:----:|:----:|
| 数据加载 + 信号管线 | 3 | 14% |
| 退出管理器 + 单元测试 | 2 | 10% |
| CLI 集成 | 1 | 5% |
| 三段 OOS 验证 | 6 | 29% |
| 参数调优 + 网格 | 2 | 10% |
| 成本/正交性验证 | 2 | 10% |
| PR + CI | 2 | 10% |
| buffer | 3 | 14% |
| **合计** | **21** | **100%** |

### 9.3 前置依赖

| 依赖 | 需完成 | 若未完成时的 A4 策略 |
|------|--------|---------------------|
| B0-3 (TrailingStop) | **A4 D4-D5** | A4 自包含 `A4ExitManager` 联调 |
| B0-4 (二阶段门) | **A4 D2-D3** | A4 自包含 `compute_rsrs_scale_panel` + `generate_a4_signals` |
| `etf_hist` Parquet 数据 | ✅ 已存在 | — |

> **B0-3 和 B0-4 上线后**，A4 在 D16 阶段迁移到共享组件：
> - `A4ExitManager` → `from analysis_v2.signals.exits import TrailingStop, ProfitTarget, HardStopLoss`
> - `compute_rsrs_scale_panel` + `generate_a4_signals` → `from analysis_v2.ml.platform.components.rules.rsrs_gate_rules import apply_two_stage_rsrs_gate`

---

## 附录 A: 与 B0-4 的详细接口契约

B0-4（RSRS×动量二阶段门）承诺提供的函数签名：

```python
# B0-4 生产者: analysis_v2/ml/platform/components/rules/rsrs_gate_rules.py

def apply_two_stage_rsrs_gate(
    high: pd.DataFrame,          # date × symbol, ETF high prices
    low: pd.DataFrame,           # date × symbol, ETF low prices
    close: pd.DataFrame,         # date × symbol, ETF close prices
    momentum: pd.DataFrame,      # date × symbol, per-symbol momentum (20d)
    rsrs_window: int = 18,       # RSRS OLS rolling window
    rsrs_norm_window: int = 700, # RSRS z-score normalization window
    rsrs_min_threshold: float = 0.3,  # minimum rsrs_scale to pass gate
    top_n: int = 2,              # max positions per rebalance
    cash_symbol: str = "511880.SH",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """二阶段门。

    阶段一: RSRS 修正标准分 (zscore × r²) → scale [0, 1]
            仅 scale >= rsrs_min_threshold 的 ETF 进入阶段二

    阶段二: 动量截面排名 top-N (仅在通过阶段一的子集上排名)

    Returns:
        (pass_flag, scale)
        pass_flag: DataFrame(date × symbol), 0/1 — 被选中的 ETF
        scale:     DataFrame(date × symbol), [0, 1] — 组合级仓位缩放
                   (取选中 ETF 中的最小 rsrs_scale)
    """
```

## 附录 B: 回滚计划

| 回滚触发条件 | 回滚动作 | 恢复代价 |
|-------------|---------|---------|
| A4 Sharpe < 0.8 in OOS | 不上线，留在 `cli_commands/` 作为研究代码 | 0（不影响其他子命令） |
| A4 与 P6 相关性 > 0.4 | 限制 ETF 池为纯宽基（去主题 ETF），降低 A 股权重 | 1 天重测 |
| A4 DD > -15%（成本后） | 调紧退出参数再跑一轮 OOS | 2 天 |
| B0-3/B0-4 延迟上线 | A4 用自包含版本上线，B0-3/B0-4 上线后切 | 0.5 天迁移 |
| `etf_hist` parquet 格式变更 | 同步更新 `load_etf_panel()` 查询 | 0.5 天 |
| `git revert` 单 PR | `git revert <merge-commit>`, 不影响其他 CLI | 10 分钟 |

## 附录 C: 文件清单

### 新增文件

| 文件 | 估行数 | 用途 |
|------|--------|------|
| `data/etf.py` | ~180 | ETF 池定义 + DuckDB 面板加载 |
| `cli_commands/etf_a4.py` | ~450 | 信号管线 + 退出管理 + 回测 + CLI |
| `tests/data/test_etf.py` | ~80 | ETF 池单元测试 |
| `tests/cli_commands/test_etf_a4.py` | ~200 | A4 信号+回测测试 |

### 修改文件

| 文件 | 改动 |
|------|------|
| `cli_commands/__init__.py` | 注册 `etf-a4` 子命令 |
| `docs/tasks/migration_checklist.md` | 标记 A4 完成 |

---

> **版本历史**
> - v1 (2026-07-07): 初始草案，基于 `etf_rotation_rsrs_strategy.py` / `strat_03_rsrs_timing.py` / `rsrs_gate_rules.py` 摸底
> - B0-3 上线后: 迁移退出层到共享组件
> - B0-4 上线后: 迁移二阶段门到共享组件
> - 三段 OOS 后: 更新预期表现
