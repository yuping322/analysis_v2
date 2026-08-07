"""新高/回调择时策略——详细回测。

基于"上涨过程摸新高"事件研究结果落地；重点考察：
  进场方式（new_high 新高追入 / dip 回调买入）× 新高窗口 × 退出纪律（持有到底 / 慢趋势跟踪）。
输出：全网格指标、逐笔交易、逐年/分期、分标的、净值曲线。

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
COST = 0.0005  # 单边成本


@dataclass
class StrategyConfig:
    name: str
    entry_horizon: int = 60  # 进场新高窗口
    entry_mode: str = "new_high"  # new_high 追涨 / dip 回调
    trend_exit: int = 0  # 慢趋势跟踪止损窗口（0=持有到底，60/120/200=跌破该MA离场）
    higher_trend: str = ""  # 更高级别趋势破坏离场："weekly"/"monthly"/""（0 不设）
    stop_loss: float = 0.0  # 止损（相对买入价，0=不设）
    up_ma: int = UP_MA
    trend_ma: int = TREND_MA


GRID: dict[str, StrategyConfig] = {
    # ---- 基准 ----
    "base_买入持有": StrategyConfig("base_买入持有", entry_horizon=0),
    # ---- A 新高追高,持有到底（上次最优）----
    "A_new60_持有": StrategyConfig("A_new60_持有", entry_horizon=60, trend_exit=0),
    "A_new20_持有": StrategyConfig("A_new20_持有", entry_horizon=20, trend_exit=0),
    "A_new120_持有": StrategyConfig("A_new120_持有", entry_horizon=120, trend_exit=0),
    # ---- B 新高 + 日线慢趋势跟踪止损 ----
    "B_new20_ma60": StrategyConfig("B_new20_ma60", entry_horizon=20, trend_exit=60),
    "B_new60_ma60": StrategyConfig("B_new60_ma60", entry_horizon=60, trend_exit=60),
    "B_new120_ma60": StrategyConfig("B_new120_ma60", entry_horizon=120, trend_exit=60),
    "B_new60_ma120": StrategyConfig("B_new60_ma120", entry_horizon=60, trend_exit=120),
    "B_new60_ma200": StrategyConfig("B_new60_ma200", entry_horizon=60, trend_exit=200),
    # ---- E 新高追入 + 更高级别（周/月）趋势破坏才离场 ----
    "E_new60_week20": StrategyConfig(
        "E_new60_week20", entry_horizon=60, higher_trend="weekly"
    ),
    "E_new60_month6": StrategyConfig(
        "E_new60_month6", entry_horizon=60, higher_trend="monthly"
    ),
    # ---- C 回调追买 + 持有 ----
    "C_dip5_持有": StrategyConfig(
        "C_dip5_持有", entry_horizon=60, entry_mode="dip", trend_exit=0
    ),
    "C_dip5_ma60": StrategyConfig(
        "C_dip5_ma60", entry_horizon=60, entry_mode="dip", trend_exit=60
    ),
    # ---- D 新高 + 回调加仓（积累能量）----
    "D_new60_add5": StrategyConfig(
        "D_new60_add5", entry_horizon=60, trend_exit=0, stop_loss=0.10
    ),
}


@dataclass
class BacktestResult:
    equity: pd.Series = field(default_factory=pd.Series)
    positions: pd.Series = field(default_factory=pd.Series)
    metrics: dict = field(default_factory=dict)
    trades: pd.DataFrame = field(default_factory=pd.DataFrame)
    signal: pd.Series = field(default_factory=pd.Series)


def _ma(close: pd.Series, w: int) -> pd.Series:
    return close.rolling(w).mean()


def _new_high(close: pd.Series, horizon: int) -> pd.Series:
    prior_max = close.shift(1).rolling(horizon).max()
    return close > prior_max * 1.000001


def _higher_trend_line(close: pd.Series, level: str) -> pd.Series:
    """周/月级别的趋势支撑线（无前视：只用已完成聚合期）。

    weekly → 周收盘 MA20；monthly → 月收盘 MA6（≈半年）。
    用 shift(1) 确保任意交易日的判定只用到上一个已完成周期。
    """
    if level == "weekly":
        freq, w = "W", 20
    elif level == "monthly":
        freq, w = "ME", 6
    else:
        return pd.Series(np.nan, index=close.index)
    agg = close.resample(freq).last()
    line = agg.rolling(w).mean().shift(1)
    return line.reindex(close.index, method="ffill").bfill()


def run_strategy(
    close: pd.Series, cfg: StrategyConfig, cost: float = COST
) -> BacktestResult:
    """事件回测（收盘信号 → 次日生效，无前视）。

    进场：new_high=创 entry_horizon 新高且处上涨结构；dip=回调至 60MA 下方 3%。
    退出：跌破日线慢趋势跟踪 MA(trend_exit)，或更高级别(周/月)趋势线 higher_trend
          被跌破才离场（允许回调，符合"积累能量"）。
    """
    n = len(close)
    close = close.astype(float)
    ret = close.pct_change().fillna(0.0)
    # 信号（当日收盘）
    entry = _new_high(close, cfg.entry_horizon)
    if cfg.entry_mode == "dip":
        entry = close < close.rolling(60).mean() * 0.97  # 回调至 60MA 下方 3%
    ma_up = _ma(close, cfg.up_ma)
    ma_tr = _ma(close, cfg.trend_ma)
    bull = (close > ma_up) | (close > ma_tr)  # 上涨结构
    exit_ma = (
        _ma(close, cfg.trend_exit)
        if cfg.trend_exit > 0
        else pd.Series(np.nan, index=close.index)
    )
    exit_hi = (
        _higher_trend_line(close, cfg.higher_trend)
        if cfg.higher_trend
        else pd.Series(np.nan, index=close.index)
    )

    pos = np.zeros(n)
    entry_price: float | None = None
    trades: list[dict] = []

    for i in range(1, n - 1):
        p = close.iloc[i]
        holding = pos[i] > 0  # 前一日决策、今日持有的仓位
        out = False
        if holding:
            if cfg.trend_exit > 0 and p < exit_ma.iloc[i]:
                out = True
            if (
                cfg.higher_trend
                and not np.isnan(exit_hi.iloc[i])
                and p < exit_hi.iloc[i]
            ):
                out = True
            if (
                cfg.stop_loss > 0
                and entry_price is not None
                and p <= entry_price * (1 - cfg.stop_loss)
            ):
                out = True
        if out:
            trades.append(
                {
                    "type": "exit",
                    "entry": entry_price,
                    "exit": p,
                    "date": close.index[i],
                }
            )
            entry_price = None
            pos[i + 1] = 0.0
        elif holding:
            pos[i + 1] = 1.0
        elif entry.iloc[i] and bull.iloc[i]:
            pos[i + 1] = 1.0
            entry_price = p
            trades.append(
                {"type": "entry", "entry": p, "exit": np.nan, "date": close.index[i]}
            )

    dpos = np.abs(np.diff(np.concatenate([[0.0], pos])))  # 换手（生效日计成本）
    cost_s = dpos * cost
    gros = 1.0 + pos * ret.to_numpy() - cost_s
    equity = pd.Series(np.cumprod(gros), index=close.index)
    m = _metrics(equity, pos, close, trades)
    return BacktestResult(
        equity=equity,
        positions=pd.Series(pos, index=close.index),
        metrics=m,
        trades=pd.DataFrame(trades),
        signal=pd.Series(pos, index=close.index),
    )


def _metrics(
    equity: pd.Series, pos: np.ndarray, close: pd.Series, trades: list
) -> dict:
    years = len(equity) / ANNUAL
    if years <= 0:
        return {}
    ann_ret = float(equity.iloc[-1] ** (1 / years) - 1)
    cret = equity.pct_change().fillna(0.0)
    ann_vol = float(cret.std() * np.sqrt(ANNUAL))
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0
    downside = cret[cret < 0].std() * np.sqrt(ANNUAL)
    sortino = ann_ret / downside if downside > 0 else 0.0
    roll_max = equity.cummax()
    dd = equity / roll_max - 1
    max_dd = float(dd.min())
    calmar = ann_ret / abs(max_dd) if max_dd < 0 else 0.0
    bench = float(close.iloc[-1] / close.iloc[0])
    bench_ann = float(bench ** (1 / years) - 1) if years > 0 else 0.0
    exposure = float((pos > 0).mean())
    n_trades = sum(1 for t in trades if t["type"] == "entry")
    exits = [t for t in trades if t["type"] == "exit"]
    wins = [t for t in exits if t.get("entry") and t["exit"] / t["entry"] - 1 > 0]
    win_rate = len(wins) / len(exits) if exits else None
    return {
        "ann_return": round(ann_ret, 4),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "max_drawdown": round(max_dd, 4),
        "calmar": round(calmar, 3),
        "total_return": round(float(equity.iloc[-1] - 1), 4),
        "benchmark_annual": round(bench_ann, 4),
        "excess_annual": round(ann_ret - bench_ann, 4),
        "n_trades": n_trades,
        "win_rate": round(win_rate, 3) if win_rate is not None else None,
        "exposure": round(exposure, 3),
        "final_equity": round(float(equity.iloc[-1]), 4),
    }


def yearly_equity(
    panels: dict[str, pd.DataFrame], cfg: StrategyConfig, cost: float = COST
) -> pd.DataFrame:
    """指定策略逐年收益（11 标的等权）。"""
    strat, bench = [], []
    for g in panels.values():
        close = g["close"].dropna()
        if cfg.entry_horizon == 0 or len(close) < 60:
            eq = close / close.iloc[0]
        else:
            eq = run_strategy(close, cfg, cost).equity
        strat.append(eq.resample("YE").last().pct_change().dropna())
        bench.append(close.resample("YE").last().pct_change().dropna())
    s = pd.concat(strat, axis=1).mean(axis=1)
    b = pd.concat(bench, axis=1).mean(axis=1)
    return pd.DataFrame({"strategy": s, "benchmark": b, "excess": s - b}).round(3)


def run_many(
    panels: dict[str, pd.DataFrame],
    configs: dict[str, StrategyConfig],
    cost: float = COST,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = []
    trade_rows = []
    equity_out: dict[str, pd.Series] = {}
    for sym, g in panels.items():
        close = g["close"].dropna()
        for vname, cfg in configs.items():
            if cfg.entry_horizon == 0 or len(close) < 60:
                eq = close / close.iloc[0]
                m = {
                    "ann_return": round(
                        float(eq.iloc[-1] ** (ANNUAL / len(eq)) - 1), 4
                    ),
                    "sharpe": None,
                    "sortino": None,
                    "max_drawdown": round(float((eq / eq.cummax() - 1).min()), 4),
                    "calmar": None,
                    "total_return": round(float(eq.iloc[-1] - 1), 4),
                    "benchmark_annual": round(
                        float(eq.iloc[-1] ** (ANNUAL / len(eq)) - 1), 4
                    ),
                    "excess_annual": 0.0,
                    "n_trades": 0,
                    "win_rate": None,
                    "exposure": 1.0,
                    "final_equity": round(float(eq.iloc[-1]), 4),
                }
                trades = pd.DataFrame()
            else:
                r = run_strategy(close, cfg, cost)
                m = r.metrics
                trades = r.trades
            m.update({"symbol": sym, "variant": vname})
            m.update({k: v for k, v in asdict(cfg).items() if k != "name"})
            rows.append(m)
            if not trades.empty:
                t = trades.copy()
                t["symbol"] = sym
                t["variant"] = vname
                trade_rows.append(t)
            if cfg.entry_horizon == 0 or len(close) < 60:
                eq_row = eq
            else:
                eq_row = run_strategy(close, cfg, cost).equity
            equity_out[f"{vname}_{sym}"] = eq_row
    df = pd.DataFrame(rows)
    trades_df = (
        pd.concat(trade_rows, ignore_index=True) if trade_rows else pd.DataFrame()
    )
    eq = pd.DataFrame(equity_out)
    return df, trades_df, eq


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
    grid, trades, eq = run_many(panels, GRID)
    run_dir = (
        TEMP_DIR / "research" / f"new_high_bt_deep_{pd.Timestamp.now():%Y%m%d_%H%M%S}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    grid.to_csv(run_dir / "grid.csv")
    trades.to_csv(run_dir / "trades.csv")
    eq.to_csv(run_dir / "equity.csv")
    avg = (
        grid.groupby("variant")[
            [
                "ann_return",
                "sharpe",
                "sortino",
                "max_drawdown",
                "calmar",
                "excess_annual",
                "n_trades",
                "win_rate",
                "exposure",
            ]
        ]
        .mean()
        .round(3)
    )
    avg.to_csv(run_dir / "average.csv")
    infrastructure = {
        v: yearly_equity(panels, GRID[v])
        for v in [
            "A_new60_持有",
            "E_new60_week20",
            "E_new60_month6",
            "B_new60_ma60",
            "B_new60_ma120",
        ]
    }
    for v, t in infrastructure.items():
        t.to_csv(run_dir / f"yearly_{v}.csv")
    extt = {
        v: {str(k): dict(x) for k, x in infrastructure[v].to_dict("index").items()}
        for v in infrastructure
    }
    result = {
        "run_dir": str(run_dir),
        "instruments": list(panels.keys()),
        "average": avg.to_dict("index"),
        "grid": grid.to_dict("records"),
        "trades": trades.to_dict("records") if not trades.empty else [],
        "yearly": extt,
    }
    (run_dir / "result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, default=str)
    )
    print(f"run_dir: {run_dir}")
    print("\n=== 全变体 11 标的等权平均 ===")
    print(avg.to_string())
    for v in [
        "A_new60_持有",
        "E_new60_week20",
        "E_new60_month6",
        "B_new60_ma60",
        "B_new60_ma120",
        "B_new60_ma200",
        "C_dip5_ma60",
    ]:
        print(f"\n=== {v} 逐年 ===")
        t = yearly_equity(panels, GRID[v])
        print(t.to_string())
    if args.json:
        print(json.dumps(result, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
