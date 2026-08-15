"""新高/回调择时策略回测：基于"上涨过程摸新高"事件研究结果落地为交易规则。

策略逻辑（来自 new_high_pullback.py 研究结论）:
- 趋势内创新高（entry_horizon）= 动量延续 → 顺势进场
- 持有中回调 add_pullback（积累能量）→ 加仓
- 大级别新高（reduce_horizon=250 日）= 警惕回调 → 减仓一半
- 止损 / 跌破趋势 → 退出

用法:
    uv run python3 scripts/research/new_high_strategy_backtest.py [--json]
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis_v2.core.config import TEMP_DIR  # noqa: E402
from scripts.research.new_high_pullback import (  # noqa: E402
    TREND_MA,
    UP_MA,
    build_panels,
)

ANNUAL = 252


@dataclass
class StrategyConfig:
    name: str
    entry_horizon: int = 60  # 进场新高窗口（0=买入持有）
    entry_mode: str = "new_high"  # "new_high" 新高追入 / "dip" 回调买入
    add_pullback: float = 0.05  # 回调加仓阈值（0=不加仓）
    reduce_horizon: int = 250  # 大级别新高减仓窗口（0=不减仓）
    stop_loss: float = 0.10  # 止损（相对买入价，0=不设）
    trend_exit: bool = True  # 跌破慢趋势线退出
    up_ma: int = UP_MA
    trend_ma: int = TREND_MA


GRID: dict[str, StrategyConfig] = {
    # ---- 基准 ----
    "var_基准_买入持有": StrategyConfig("var_基准_买入持有", entry_horizon=0),
    # ---- A. 进场时机的边际贡献（其余成分全关，进场后持有到底）----
    "A1_新高60d追入_持有到底": StrategyConfig(
        "A1_新高60d追入_持有到底", entry_horizon=60, trend_exit=False, stop_loss=0.0
    ),
    "A2_回调5买入_持有到底": StrategyConfig(
        "A2_回调5买入_持有到底",
        entry_horizon=60,
        entry_mode="dip",
        trend_exit=False,
        stop_loss=0.0,
    ),
    "A3_新高20d追入_持有到底": StrategyConfig(
        "A3_新高20d追入_持有到底", entry_horizon=20, trend_exit=False, stop_loss=0.0
    ),
    "A4_新高120d追入_持有到底": StrategyConfig(
        "A4_新高120d追入_持有到底", entry_horizon=120, trend_exit=False, stop_loss=0.0
    ),
    # ---- B. 在推荐入场(60d新高)基础上，逐个开关风控成分 ----
    "B1_基础_60d新高+趋势退出": StrategyConfig(
        "B1_基础_60d新高+趋势退出", entry_horizon=60
    ),
    "B2_加10%止损": StrategyConfig("B2_加10%止损", entry_horizon=60, stop_loss=0.10),
    "B3_加250d减仓": StrategyConfig(
        "B3_加250d减仓", entry_horizon=60, reduce_horizon=250
    ),
    "B4_加5%回调加仓": StrategyConfig(
        "B4_加5%回调加仓", entry_horizon=60, add_pullback=0.05
    ),
    "B5_全开_完整逻辑": StrategyConfig("B5_全开_完整逻辑", entry_horizon=60),
    # ---- D. 风控强度敏感性（固定 60d 新高+止损+减仓）----
    "D1_止损5%": StrategyConfig(
        "D1_止损5%", entry_horizon=60, stop_loss=0.05, reduce_horizon=250
    ),
    "D2_止损15%": StrategyConfig(
        "D2_止损15%", entry_horizon=60, stop_loss=0.15, reduce_horizon=250
    ),
    "D3_止损20%": StrategyConfig(
        "D3_止损20%", entry_horizon=60, stop_loss=0.20, reduce_horizon=250
    ),
    "D4_减仓窗口120": StrategyConfig(
        "D4_减仓窗口120", entry_horizon=60, reduce_horizon=120
    ),
    "D5_减仓窗口60": StrategyConfig(
        "D5_减仓窗口60", entry_horizon=60, reduce_horizon=60
    ),
    "D6_无趋势退出": StrategyConfig(
        "D6_无趋势退出", entry_horizon=60, trend_exit=False
    ),
    "D7_趋势慢慢": StrategyConfig(
        "D7_趋势慢慢", entry_horizon=60, trend_ma=120, up_ma=60
    ),
    "D8_回调加仓3": StrategyConfig("D8_回调加仓3", entry_horizon=60, add_pullback=0.03),
    "D9_回调加仓8": StrategyConfig("D9_回调加仓8", entry_horizon=60, add_pullback=0.08),
}


@dataclass
class BacktestResult:
    equity: pd.Series = field(default_factory=pd.Series)
    positions: pd.Series = field(default_factory=pd.Series)
    trades: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)


def _uptrend(close: pd.Series, up_ma: int, trend_ma: int) -> pd.Series:
    ma_up = close.rolling(up_ma).mean()
    ma_tr = close.rolling(trend_ma).mean()
    return ((close > ma_up) & (ma_up > ma_tr)).fillna(value=False).astype(bool)


def _slow_trend(close: pd.Series, trend_ma: int) -> pd.Series:
    """慢趋势：close > MA(trend_ma)。用于持有期退出，容忍趋势内回调。"""
    return (close > close.rolling(trend_ma).mean()).fillna(value=False).astype(bool)


def _new_high(close: pd.Series, horizon: int) -> pd.Series:
    prior_max = close.shift(1).rolling(horizon).max()
    return close > prior_max * 1.000001


def _run_state_machine(  # noqa: C901
    close: pd.Series, cfg: StrategyConfig, cost: float = 0.0005
) -> tuple[np.ndarray, np.ndarray, list]:
    """状态机。返回 (position, daily_gross_return, trades)。

    进场（取决于 entry_mode）:
      new_high: 上涨趋势内创 entry_horizon 新高。
      dip:      慢趋势(MA60)之上，距 120 日峰值回调 cfg.add_pullback 深度。
    退出：跌破慢趋势 MA(cfg.trend_ma) 或触发止损（容忍回调，符合"积累能量"结论）。
    减仓：创大级别新高（reduce_horizon）减半。
    加仓：半仓时，回调 add_pullback 后回到上涨趋势，回补满仓。
    cost: 单边换手成本（佣金+滑点），作用于持仓变化。
    """
    n = len(close)
    ret = close.pct_change().fillna(0.0).to_numpy()
    up = _uptrend(close, cfg.up_ma, cfg.trend_ma).to_numpy()
    slow_up = _slow_trend(close, cfg.trend_ma).to_numpy()
    entry = _new_high(close, cfg.entry_horizon).to_numpy()
    # dip 进场条件：慢趋势上 + 距 120 日峰值回撤达到 add_pullback
    peak120 = close.rolling(120).max().to_numpy()
    dip120 = np.divide(peak120, close.to_numpy()) - 1.0
    dip_entry = (
        (slow_up & (dip120 >= cfg.add_pullback))
        if cfg.entry_mode == "dip"
        else np.zeros(n, dtype=bool)
    )
    reduce = (
        _new_high(close, cfg.reduce_horizon).to_numpy()
        if cfg.reduce_horizon > 0
        else np.zeros(n, dtype=bool)
    )
    peak20 = close.rolling(20).max().to_numpy()
    dip20 = np.divide(peak20, close.to_numpy()) - 1.0  # 当日距 20 日峰值回撤比例（>=0）

    pos = np.zeros(n)
    prices = close.to_numpy()
    current: float = 0.0
    entry_price: float | None = None
    trades: list[dict] = []

    for i in range(1, n - 1):
        price = prices[i]
        # ---- 退出（基于当日信号，作用于次日）----
        if current > 0:
            exit_now = False
            # 持有期用慢趋势（容忍回调），仅破 MA60 退出
            if cfg.trend_exit and not slow_up[i]:
                exit_now = True
            if (
                cfg.stop_loss > 0
                and entry_price is not None
                and price <= entry_price * (1 - cfg.stop_loss)
            ):
                exit_now = True
            if exit_now:
                # 卖出反向成本（平仓换手）
                trades.append({"type": "exit", "entry": entry_price, "exit": price})
                current = 0.0
                entry_price = None
        # ---- 减仓：大级别新高 ----
        if current > 0.99 and cfg.reduce_horizon > 0 and reduce[i]:
            current = 0.5
            trades.append({"type": "reduce", "exit": prices[i]})
        # ---- 加仓：回调 add_pullback 后（半仓以下可回满）----
        elif (
            0 < current <= 0.5
            and cfg.add_pullback > 0
            and dip20[i] >= cfg.add_pullback
            and up[i]
        ):
            current = 1.0
            trades.append({"type": "add", "exit": prices[i]})
        # ---- 进场：趋势或回调，且当前空仓 ----
        if current == 0:
            if cfg.entry_mode == "dip":
                if dip_entry[i]:
                    current = 1.0
                    entry_price = price
                    trades.append({"type": "entry", "entry": price, "exit": price})
            elif entry[i] and up[i]:
                current = 1.0
                entry_price = price
                trades.append({"type": "entry", "entry": price, "exit": price})
        pos[i + 1] = max(current, 0.0)  # 该持仓作用于次日; 已平仓记 0

    # 换手成本：持仓变化在次日生效，成本计入该日收益
    pos_change = np.abs(
        np.diff(pos, prepend=0.0)
    )  # 变化发生在 pos[i-1]->pos[i]，随 pos[i] 于 i 日生效
    cost_at = pos_change * cost
    gross = 1.0 + pos * ret - cost_at
    return pos, gross, trades


def _metrics(equity: pd.Series, close: pd.Series, trades: list) -> dict:
    cret = equity.pct_change().fillna(0.0)
    years = len(equity) / ANNUAL
    ann_ret = float(equity.iloc[-1] ** (1 / years) - 1) if years > 0 else 0.0
    ann_vol = float(cret.std() * np.sqrt(ANNUAL))
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0
    max_dd = float((equity / equity.cummax() - 1).min())
    bench = float(close.iloc[-1] / close.iloc[0])
    bench_ann = float(bench ** (1 / years) - 1) if years > 0 else 0.0
    n_trades = len([t for t in trades if t["type"] == "entry"])
    round_trips = [
        t["entry"] for t in trades if t["type"] == "entry" and t.get("entry")
    ]
    exits = [t for t in trades if t["type"] == "exit"]
    if round_trips and exits:
        wins = 0
        used = 0
        for en in round_trips:
            ex = None
            for t in exits:
                if t.get("entry") == en:
                    ex = t["exit"]
                    break
            if ex is not None and ex / en - 1 > 0:
                wins += 1
            used += 1
        win_rate = wins / used if used else None
    else:
        win_rate = None
    return {
        "ann_return": ann_ret,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "total_return": float(equity.iloc[-1] - 1),
        "benchmark_annual": bench_ann,
        "excess_annual": float(ann_ret - bench_ann),
        "n_trades": n_trades,
        "exit_win": win_rate,
        "final_equity": float(equity.iloc[-1]),
    }


def run_one(
    close: pd.Series, cfg: StrategyConfig, cost: float = 0.0005
) -> BacktestResult:
    if cfg.entry_horizon == 0 or len(close) < 60:
        eq = close / close.iloc[0]
        ann = float(eq.iloc[-1] ** (ANNUAL / len(eq)) - 1) if len(eq) > 0 else 0.0
        return BacktestResult(
            equity=eq,
            positions=pd.Series(np.ones(len(close)), index=close.index),
            trades=[],
            metrics={
                "ann_return": ann,
                "sharpe": None,
                "max_drawdown": float((eq / eq.cummax() - 1).min()),
                "total_return": float(eq.iloc[-1] - 1),
                "benchmark_annual": ann,
                "excess_annual": 0.0,
                "n_trades": 0,
                "exit_win": None,
                "final_equity": float(eq.iloc[-1]),
            },
        )
    pos, gross, trades = _run_state_machine(close, cfg, cost)
    equity = pd.Series(np.cumprod(gross), index=close.index, dtype=float)
    return BacktestResult(
        equity=equity,
        positions=pd.Series(pos, index=close.index),
        trades=trades,
        metrics=_metrics(equity, close, trades),
    )


def run_many(
    panels: dict[str, pd.DataFrame], configs: dict[str, StrategyConfig]
) -> pd.DataFrame:
    rows = []
    for sym, g in panels.items():
        close = g["close"].dropna()
        for vname, cfg in configs.items():
            r = run_one(close, cfg)
            m = dict(r.metrics)
            m["symbol"] = sym
            m["variant"] = vname
            m.update({k: v for k, v in asdict(cfg).items() if k != "name"})
            rows.append(m)
    return pd.DataFrame(rows)


def yearly_returns(
    panels: dict[str, pd.DataFrame], cfg: StrategyConfig, cost: float = 0.0005
) -> pd.DataFrame:
    """逐年收益：策略 vs 基准，全部标的等权平均。"""
    strat, bench = [], []
    for g in panels.values():
        close = g["close"].dropna()
        if cfg.entry_horizon == 0 or len(close) < 60:
            r = run_one(close, cfg)
        else:
            _, gross, _ = _run_state_machine(close, cfg, cost)
            r = BacktestResult(equity=pd.Series(np.cumprod(gross), index=close.index))
        yr = r.equity.resample("YE").last().pct_change().dropna()
        by = close.resample("YE").last().pct_change().dropna()
        strat.append(yr)
        bench.append(by)
    s = pd.concat(strat, axis=1).mean(axis=1)
    b = pd.concat(bench, axis=1).mean(axis=1)
    out = pd.DataFrame({"strategy": s, "benchmark": b, "excess": s - b})
    return out.round(3)


def per_symbol(panels: dict[str, pd.DataFrame], variants: list[str]) -> pd.DataFrame:
    """指定变体在分标的上的表现矩阵。"""
    rows = []
    for vname in variants:
        cfg = GRID[vname]
        for sym, g in panels.items():
            r = run_one(g["close"].dropna(), cfg)
            rows.append(
                {
                    "variant": vname,
                    "symbol": sym,
                    "ann_return": r.metrics["ann_return"],
                    "excess": r.metrics["excess_annual"],
                    "mdd": r.metrics["max_drawdown"],
                }
            )
    df = pd.DataFrame(rows)
    return df.pivot_table(
        index="variant", columns="symbol", values="excess", aggfunc="mean"
    ).round(3)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", default="2018-01-01")
    ap.add_argument("--end", default="2026-08-03")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    panels = build_panels(args.start, args.end)
    if not panels:
        print("no data", file=sys.stderr)
        sys.exit(1)
    grid = run_many(panels, GRID)
    run_dir = (
        TEMP_DIR
        / "research"
        / f"new_high_strategy_bt_{pd.Timestamp.now():%Y%m%d_%H%M%S}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    grid.to_csv(run_dir / "grid_results.csv", index=False)
    avg = (
        grid.groupby("variant")[
            ["ann_return", "sharpe", "max_drawdown", "excess_annual", "n_trades"]
        ]
        .mean()
        .round(3)
    )
    # 推荐变体：A1 持有到底 与 B1 基础 与 基准
    yearly = yearly_returns(panels, GRID["A1_新高60d追入_持有到底"])
    yearly.to_csv(run_dir / "yearly_A1.csv")
    psym = per_symbol(
        panels,
        ["var_基准_买入持有", "A1_新高60d追入_持有到底", "B1_基础_60d新高+趋势退出"],
    )
    psym.to_csv(run_dir / "per_symbol_excess.csv")
    result = {
        "run_dir": str(run_dir),
        "instruments": list(panels.keys()),
        "grid": grid.to_dict("records"),
        "average": avg.to_dict("index"),
        "yearly_A1": {str(k): dict(v) for k, v in yearly.to_dict("index").items()},
        "per_symbol_excess": psym.to_dict("index"),
    }
    (run_dir / "result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, default=str)
    )
    print(f"run_dir: {run_dir}")
    print(avg.to_string())
    print("\n=== A1 持有到底 逐年（11 标的等权） ===")
    print(yearly.to_string())
    print("\n=== 分标的超额收益（ann - 基准） ===")
    print(psym.to_string())
    if args.json:
        print(json.dumps(result, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
