#!/usr/bin/env python3
"""成交量监控 (EmotionMonitor) 顶层市场择时门 — 研究.

origin: 聚宽 strategy 68/81 中的 EmotionMonitor 函数。
signal:
  - vol_above_ma 持续 >= bull_thresh 天 → +1  (bullish regime)
  - vol_below_ma 持续 >= bear_thresh 天 (lag0) → -1 (bearish regime)
  - 否则 0

核心问题:
  1. 该信号作为 ETF rotation 的顶层观察市场门 (信号=-1 时空仓)
  2. 该信号作为 HS300 top-100 个股的仓位控制 (信号=-1 时减半)
  3. 参数敏感性: lag0 (MA 窗口) / bear_thresh (跌破天数) / bull_thresh (站上天数)

数据:
  - index_daily / etf_hist / stock_daily  (data_cache/market_data/daily/)
  - HS300 成分股 (index_weight)

输出:
  data_cache/temp/reports/volume_monitor_gate/
    ├── report.md                 (本研究生成报告)
    ├── result.json
    ├── equity_baseline.csv
    ├── equity_bull_only.csv
    ├── equity_bear_reduce50.csv
    └── sensitivity.csv

usage:
  uv run python3 scripts/research/volume_monitor_gate.py
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from analysis_v2.core.config import TEMP_REPORTS_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s %(name)s: %(message)s",
)
log = logging.getLogger("vol_gate")

# ===========================================================================
# 配置
# ===========================================================================
START = "2020-01-01"
END = "2026-06-30"

# 27-ETF pool (来自 scripts/debug/etf_rotation_research_v4.py CORE_ETF_POOL)
ETF_POOL_27: list[str] = [
    "510300.SH",
    "510050.SH",
    "510500.SH",
    "512100.SH",
    "159915.SZ",
    "588000.SH",
    "512880.SH",
    "512800.SH",
    "512200.SH",
    "512690.SH",
    "159928.SZ",
    "512010.SH",
    "512170.SH",
    "512760.SH",
    "512480.SH",
    "515700.SH",
    "515030.SH",
    "515050.SH",
    "159980.SZ",
    "518880.SH",
    "513100.SH",
    "513500.SH",
    "513050.SH",
    "513180.SH",
    "511010.SH",
    "511220.SH",
    "511880.SH",
]

# 货币 ETF (用作空仓时的 cash proxy); 不能为空, 但 511880 (货币 ETF) 已在池里
CASH_ETF = "511880.SH"
BENCHMARK = "510300.SH"
INDEX_FOR_SIGNAL = "000300.SH"  # HS300 用作 EmotionMonitor 的 target_market

REBALANCE_FREQ = "M"  # 月末调仓（pandas period compatible）
TOP_N = 3  # top-3 momentum
MOMENTUM_WINDOW = 20  # 20d momentum
COMMISSION = 0.0003
SLIPPAGE = 0.0001

# 默认参数 (与聚宽一致)
DEFAULT_LAG0 = 7  # MA 窗口
DEFAULT_BULL_THRESH = 3  # 站上 MA 多少天 → bullish
DEFAULT_BEAR_THRESH = 6  # lag0 默认 (跌破 MA 多少天 → bearish)

OUT_DIR = TEMP_REPORTS_DIR / "volume_monitor_gate"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ETF_DIR = Path("data_cache/market_data/daily/etf_hist")
INDEX_DIR = Path("data_cache/market_data/daily/index_daily")
STOCK_DIR = Path("data_cache/market_data/daily/stock_daily")
INDEX_WEIGHT_DIR = Path("data_cache/market_data/daily/index_weight")


# ===========================================================================
# 数据加载 — 与 etf_momentum_rotation_backtest.py 一致 (避免 schema 冲突)
# ===========================================================================
def _scan_partitions(
    data_dir: Path,
    columns: list[str] | None = None,
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    records: list[pd.DataFrame] = []
    start_dt = pd.Timestamp(start) if start else pd.Timestamp.min
    end_dt = pd.Timestamp(end) if end else pd.Timestamp.max
    for parquet_path in sorted(data_dir.glob("date=*/data.parquet")):
        date_str = parquet_path.parent.name.removeprefix("date=")
        date = pd.Timestamp(date_str)
        if date < start_dt or date > end_dt:
            continue
        try:
            df = pd.read_parquet(parquet_path, columns=columns)
            if not df.empty:
                df["date"] = date
                records.append(df)
        except Exception:
            continue
    if not records:
        return pd.DataFrame()
    return pd.concat(records, ignore_index=True)


def _pivot_panel(
    df: pd.DataFrame,
    index_col: str = "date",
    cols_col: str = "etf_code",
    value_col: str = "close",
) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    wide = df.pivot_table(
        index=index_col, columns=cols_col, values=value_col, aggfunc="first"
    )
    wide.index = pd.DatetimeIndex(wide.index)
    return wide.sort_index()


def load_etf_close(start: str, end: str, codes: list[str]) -> pd.DataFrame:
    raw = _scan_partitions(ETF_DIR, columns=["etf_code", "close"], start=start, end=end)
    if raw.empty:
        return pd.DataFrame()
    raw = raw[raw["etf_code"].isin(codes)]
    return _pivot_panel(raw, value_col="close")


def load_index_volume(index_code: str, start: str, end: str) -> pd.Series:
    """加载指数日线 volume 序列。"""
    raw = _scan_partitions(
        INDEX_DIR, columns=["index_code", "volume", "close"], start=start, end=end
    )
    if raw.empty:
        return pd.Series(dtype=float)
    df = raw[raw["index_code"] == index_code].copy()
    df = df.dropna(subset=["volume"])
    df = df.drop_duplicates(subset=["date"])
    s = df.set_index("date")["volume"]
    s.index = pd.DatetimeIndex(s.index)
    return s.sort_index().astype(float)


def load_stock_close(
    start: str, end: str, codes: list[str] | None = None
) -> pd.DataFrame:
    raw = _scan_partitions(STOCK_DIR, columns=["symbol", "close"], start=start, end=end)
    if raw.empty:
        return pd.DataFrame()
    if codes is not None:
        raw = raw[raw["symbol"].isin(codes)]
    return _pivot_panel(raw, cols_col="symbol", value_col="close")


def load_hs300_constituents(at_date: str, top_n: int = 100) -> list[str]:
    """获取 HS300 在 at_date 之前最近的成分股快照, 取前 top_n 只。"""
    start_dt = pd.Timestamp(at_date)
    best: tuple[int, str] | None = None
    for parquet_path in sorted(INDEX_WEIGHT_DIR.glob("date=*/data.parquet")):
        date_str = parquet_path.parent.name.removeprefix("date=")
        snap_date = pd.Timestamp(date_str)
        if snap_date > start_dt:
            continue
        days_diff = (start_dt - snap_date).days
        if best is None or days_diff < best[0]:
            best = (days_diff, str(parquet_path))
    if best is None:
        return []
    df = pd.read_parquet(best[1], columns=["index_code", "symbol", "weight"])
    df = df[df["index_code"] == "000300.SH"]
    if "weight" in df.columns and df["weight"].notna().any():
        df = df.sort_values("weight", ascending=False)
    return df["symbol"].head(top_n).tolist()


# ===========================================================================
# EmotionMonitor (聚宽 → analysis_v2)
# ===========================================================================
def emotion_monitor(
    volume: pd.Series,
    lag0: int = 7,
    bull_thresh: int = 3,
    bear_thresh: int | None = None,
) -> pd.Series:
    """聚宽 EmotionMonitor 函数端口。

    Parameters
    ----------
    volume : pd.Series         市场指数日成交量
    lag0 : int                 MA 窗口 (默认 7)
    bull_thresh : int          站上 MA 多少天 → bullish (默认 3)
    bear_thresh : int | None   跌破 MA 多少天 → bearish. None 表示等于 lag0 (聚宽原版).

    Returns
    -------
    pd.Series of int ∈ {-1, 0, +1}, index = volume.index
       +1: 量持续站上 MA bull_thresh 天
       -1: 量持续跌破 MA bear_thresh 天
        0: 否则
    """
    if bear_thresh is None:
        bear_thresh = lag0
    v_ma = volume.rolling(lag0).mean()
    vol_diff = volume - v_ma
    pos = vol_diff >= 0
    neg = vol_diff < 0

    # 计算每个时点向前 bull_thresh 天 / bear_thresh 天是否全为正/负
    bullish = pos.rolling(bull_thresh).apply(
        lambda w: bool((w >= 0).all()) and w.sum() == len(w), raw=False
    )
    bearish = neg.rolling(bear_thresh).apply(
        lambda w: bool((w >= 0).all()) and w.sum() == len(w), raw=False
    )

    signal = pd.Series(0, index=volume.index, dtype=int)
    signal[bullish.fillna(False).astype(bool)] = 1
    signal[bearish.fillna(False).astype(bool)] = -1
    # 若同时满足 bullish/bearish (理论上不会), 以 bullish 优先 → 已经被后面覆盖
    return signal


# ===========================================================================
# 通用回测工具
# ===========================================================================
def pct_momentum(close_panel: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    return close_panel.pct_change(window)


def monthly_topk_weights(
    mom_panel: pd.DataFrame, reb_dates: pd.DatetimeIndex, topk: int = 3
) -> pd.DataFrame:
    """每个调仓日选 mom 最大的 topk → 等权; 返回 (date × symbol) 权重。"""
    weight_rows = {}
    for d in reb_dates:
        if d not in mom_panel.index:
            # 找最近一个 <= d 的交易日
            cand = mom_panel.index[mom_panel.index <= d]
            if len(cand) == 0:
                continue
            d = cand[-1]
        row = mom_panel.loc[d].dropna()
        if len(row) < topk:
            continue
        selected = row.nlargest(topk).index.tolist()
        w = dict.fromkeys(selected, 1.0 / topk)
        weight_rows[d] = w
    if not weight_rows:
        return pd.DataFrame()
    return pd.DataFrame.from_dict(weight_rows, orient="index").fillna(0.0).sort_index()


def backtest_etf_rotation(
    close_panel: pd.DataFrame,
    weights: pd.DataFrame,
    cash_etf: str = CASH_ETF,
    gate_signal: pd.Series | None = None,
    bear_reduce: float | None = None,
    commission: float = COMMISSION,
    slippage: float = SLIPPAGE,
) -> pd.Series:
    """ETF rotation 回测, 可选 EmotionMonitor 门。

    Parameters
    ----------
    close_panel   : (date × etf) 收盘价
    weights       : (date × etf) 调仓日权重 (来自 monthly_topk_weights)
    cash_etf      : 当 gate=-1 且 bear_reduce 表示空仓标的 (货币 ETF)
    gate_signal   : pd.Series of {-1,0,+1}, indexed by trading date
    bear_reduce   : None → 信号=-1 时全部切到 cash_etf (ETF 场景)
                   float (e.g. 0.5) → 信号=-1 时减仓 (1-bear_reduce) 切到 cash_etf (个股场景)
    """
    # 把 weights reindex 到 close_panel 的所有交易日 (forward-fill)
    all_dates = close_panel.index
    weights = weights.reindex(all_dates).ffill().fillna(0.0)

    # 加上 cash_etf 列 (若不在 weights 列中)
    if cash_etf not in weights.columns:
        weights[cash_etf] = 0.0

    # gate signal 应用
    if gate_signal is not None:
        gate_signal = gate_signal.reindex(all_dates).ffill().fillna(0).astype(int)
        # 对每个调仓日, 若信号=-1, 该日持仓 (除 cash_etf) 切到 cash_etf
        for d in all_dates:
            sig = gate_signal.loc[d]
            if sig == -1:
                if bear_reduce is None:
                    # 全部切到 cash
                    cash_share = weights.loc[d].sum()
                    weights.loc[d] = 0.0
                    weights.loc[d, cash_etf] = cash_share
                else:
                    # 减仓 share: 把 bear_reduce 比例切到 cash
                    held = weights.loc[d]
                    held_non_cash = held.drop(labels=[cash_etf], errors="ignore")
                    total_non_cash = held_non_cash.sum()
                    if total_non_cash > 0:
                        cut = total_non_cash * bear_reduce
                        remaining = total_non_cash - cut
                        scale = (
                            remaining / total_non_cash if total_non_cash > 0 else 1.0
                        )
                        weights.loc[d, held_non_cash.index] = held_non_cash * scale
                        weights.loc[d, cash_etf] = float(weights.loc[d, cash_etf]) + cut
            # signal 0/+1 时维持原始权重

    # 计算每日收益 (cash_etf 收益=0)
    close_with_cash = close_panel.copy()
    # 计算 cash 收益率: 把 cash_etf 的收盘价改造成单位净值恒=1, 使得 ret=0
    close_with_cash[cash_etf] = 1.0
    daily_ret = close_with_cash.pct_change().fillna(0.0)
    # 确保 weights 包含 daily_ret 所有列
    for c in daily_ret.columns:
        if c not in weights.columns:
            weights[c] = 0.0
    weights = weights[daily_ret.columns]  # 对齐列序

    # 交易成本: 调仓日 (weights 变化) 收 commission+slippage * turnover
    turnover = weights.diff().abs().sum(axis=1) / 2.0  # 单边换手
    cost = turnover * (commission + slippage)

    portfolio_ret = (weights.shift(1) * daily_ret).sum(axis=1) - cost
    portfolio_ret = portfolio_ret.fillna(0.0)
    equity = (1 + portfolio_ret).cumprod()
    equity.name = "equity"
    return equity


def calc_metrics(equity: pd.Series, periods_per_year: int = 252) -> dict:
    if equity.empty or len(equity) < 2:
        return {}
    rets = equity.pct_change().dropna()
    ann = (1 + rets.mean()) ** periods_per_year - 1 if rets.mean() > -1 else -1
    vol = rets.std() * np.sqrt(periods_per_year)
    sharpe = ann / vol if vol > 0 else 0.0
    peak = equity.cummax()
    dd = (equity - peak) / peak
    max_dd = float(dd.min())
    n_years = len(equity) / periods_per_year
    cagr = (
        (equity.iloc[-1] / equity.iloc[0]) ** (1 / n_years) - 1 if n_years > 0 else 0.0
    )
    return {
        "total_return_pct": float((equity.iloc[-1] / equity.iloc[0] - 1) * 100),
        "cagr_pct": float(cagr * 100),
        "annual_vol_pct": float(vol * 100),
        "sharpe": float(sharpe),
        "max_drawdown_pct": float(max_dd * 100),
        "n_days": len(equity),
    }


def pct_time_in_market(weights: pd.DataFrame, cash_etf: str = CASH_ETF) -> float:
    """计算非 cash 持仓占比 (时间加权)."""
    if weights.empty or cash_etf not in weights.columns:
        # 没有 cash 列 → 全程满仓
        return 100.0
    non_cash = weights.drop(columns=[cash_etf], errors="ignore").sum(axis=1)
    return float((non_cash > 1e-6).mean() * 100)


# ===========================================================================
# 主流程
# ===========================================================================
def get_rebalance_dates(
    close_index: pd.DatetimeIndex, freq: str = "ME"
) -> pd.DatetimeIndex:
    """获取月末交易日 (或其它频率) 的日期."""
    s = pd.Series(close_index, index=close_index)
    return s.groupby(s.index.to_period(freq)).last().values


def run_baseline_etf(
    close_panel: pd.DataFrame,
    gate_signal: pd.Series | None = None,
    bear_reduce: float | None = None,
    lag0: int = DEFAULT_LAG0,
    bull_thresh: int = DEFAULT_BULL_THRESH,
    bear_thresh: int | None = DEFAULT_BEAR_THRESH,
) -> tuple[pd.Series, pd.DataFrame]:
    mom = pct_momentum(close_panel, MOMENTUM_WINDOW)
    reb_dates = pd.DatetimeIndex(get_rebalance_dates(close_panel.index, REBALANCE_FREQ))
    weights = monthly_topk_weights(mom, reb_dates, topk=TOP_N)
    equity = backtest_etf_rotation(
        close_panel, weights, gate_signal=gate_signal, bear_reduce=bear_reduce
    )
    return equity, weights


def run_baseline_stock(
    close_panel: pd.DataFrame,
    gate_signal: pd.Series | None = None,
    bear_reduce: float | None = None,
) -> tuple[pd.Series, pd.DataFrame]:
    """个股池: 100只 HS300 成分股, 20d momentum top-10, 月频调仓."""
    mom = pct_momentum(close_panel, MOMENTUM_WINDOW)
    reb_dates = pd.DatetimeIndex(get_rebalance_dates(close_panel.index, REBALANCE_FREQ))
    weights = monthly_topk_weights(mom, reb_dates, topk=10)
    # 个股池: 没有 cash_etf 列, 但 backtest 函数需要 — 用一个虚拟 cash 列恒为0
    # 实际上 bear_reduce 切到的 cash 我们用 zero-return asset 模拟
    close_with_cash = close_panel.copy()
    close_with_cash["__CASH__"] = 1.0  # 单位净值, 恒为 1 → 收益率 0
    weights_w_cash = weights.copy()
    weights_w_cash["__CASH__"] = 0.0
    # 重新对齐 (backtest 内部会处理)
    equity = backtest_etf_rotation(
        close_with_cash,
        weights_w_cash,
        cash_etf="__CASH__",
        gate_signal=gate_signal,
        bear_reduce=bear_reduce,
    )
    # weights 出去时把 __CASH__ 替回原始 weights (用于统计)
    out_w = weights.copy()
    if gate_signal is not None and bear_reduce is not None:
        # 重算有效持仓 (含 cash 比例)
        gate_idx = gate_signal.reindex(weights.index).ffill().fillna(0).astype(int)
        out_w["__CASH__"] = 0.0
        for d in weights.index:
            if gate_idx.loc[d] == -1:
                held = weights.loc[d].sum()
                out_w.loc[d] = weights.loc[d] * (1 - bear_reduce)
                out_w.loc[d, "__CASH__"] = held * bear_reduce
    return equity, out_w


def build_report(
    equity_baseline_etf: pd.Series,
    equity_gated_etf: pd.Series,
    equity_baseline_stock: pd.Series,
    equity_gated_stock: pd.Series,
    weights_baseline_etf: pd.DataFrame,
    weights_gated_etf: pd.DataFrame,
    weights_baseline_stock: pd.DataFrame,
    weights_gated_stock: pd.DataFrame,
    gate_signal: pd.Series,
    sensitivity_rows: list[dict],
) -> str:
    m_b = calc_metrics(equity_baseline_etf)
    m_g = calc_metrics(equity_gated_etf)
    m_bs = calc_metrics(equity_baseline_stock)
    m_gs = calc_metrics(equity_gated_stock)

    # 信号分布
    sig_counts = gate_signal.value_counts().to_dict()
    total_days = len(gate_signal)
    sig_dist = {
        "bull(+1) days": int(sig_counts.get(1, 0)),
        "neutral(0) days": int(sig_counts.get(0, 0)),
        "bear(-1) days": int(sig_counts.get(-1, 0)),
        "% time bearish": f"{sig_counts.get(-1, 0) / total_days * 100:.2f}%"
        if total_days
        else "n/a",
        "% time bullish": f"{sig_counts.get(1, 0) / total_days * 100:.2f}%"
        if total_days
        else "n/a",
    }

    rate_b_etf = pct_time_in_market(weights_baseline_etf, CASH_ETF)
    # 对于 gated etf: 在场时间 ≈ 100% - bear signal 占比
    bear_pct = (gate_signal == -1).mean() * 100 if gate_signal is not None else 0.0
    rate_g_etf = 100.0 - bear_pct

    md = []
    md.append("# 成交量监控 (EmotionMonitor) 顶层市场择时门研究\n")
    md.append(f"**研究周期**: {START} ~ {END}  | **市场指数**: {INDEX_FOR_SIGNAL}\n")
    md.append("\n## 1. EmotionMonitor 函数 (聚宽 → analysis_v2 端口)\n")
    md.append(
        "```python\n"
        "def EmotionMonitor(volume, lag0=7, bull_thresh=3, bear_thresh=None):\n"
        "    bear_thresh = bear_thresh or lag0\n"
        "    v_ma = volume.rolling(lag0).mean()\n"
        "    diff = volume - v_ma\n"
        "    if diff >= 0:\n"
        "        return +1 if (diff[-bull_thresh:] >= 0).all() else 0\n"
        "    else:\n"
        "        return -1 if (diff[-bear_thresh:] < 0).all() else 0\n"
        "```\n"
    )
    md.append(
        f"- **lag0 (MA 窗口)** = {DEFAULT_LAG0}, **bull_thresh** = {DEFAULT_BULL_THRESH}, "
        f"**bear_thresh** = {DEFAULT_BEAR_THRESH}\n"
    )
    md.append(f"- target_market = `{INDEX_FOR_SIGNAL}` (HS300 指数日成交量)\n")

    md.append("\n## 2. 信号分布统计\n")
    md.append("| 状态 | 天数 | 占比 |\n|---|---:|---:|")
    for k, v in sig_dist.items():
        if isinstance(v, str):
            md.append(f"| {k} | — | {v} |")
        else:
            md.append(
                f"| {k} | {v} | {v / total_days * 100:.2f}% |"
                if total_days
                else f"| {k} | {v} | n/a |"
            )

    md.append("\n## 3. ETF 轮动回测对比 (27-ETF pool, 20d momentum top-3, 月频调仓)\n")
    md.append(
        "| 策略 | 年化收益 | 年化波动 | 夏普比 | 最大回撤 | 总收益 | 在场时间% |\n"
    )
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    md.append(
        f"| **Baseline** (无门) | {m_b['cagr_pct']:.2f}% | {m_b['annual_vol_pct']:.2f}% | "
        f"{m_b['sharpe']:.3f} | {m_b['max_drawdown_pct']:.2f}% | {m_b['total_return_pct']:.2f}% | "
        f"{rate_b_etf:.1f}% |"
    )
    md.append(
        f"| **With Gate** (信号-1空仓) | {m_g['cagr_pct']:.2f}% | {m_g['annual_vol_pct']:.2f}% | "
        f"{m_g['sharpe']:.3f} | {m_g['max_drawdown_pct']:.2f}% | {m_g['total_return_pct']:.2f}% | "
        f"{rate_g_etf:.1f}% |"
    )
    if m_b["sharpe"] != 0:
        sharpe_delta = m_g["sharpe"] - m_b["sharpe"]
        dd_delta = m_g["max_drawdown_pct"] - m_b["max_drawdown_pct"]
        md.append(
            f"\n**Δ (gate - baseline)**: Sharpe {sharpe_delta:+.3f} / "
            f"MaxDD {dd_delta:+.2f}pp / 在场时间 {rate_g_etf - rate_b_etf:+.1f}pp\n"
        )

    md.append("\n## 4. HS300 top-100 个股池对比 (20d momentum top-10, 月频调仓)\n")
    md.append("| 策略 | 年化收益 | 年化波动 | 夏普比 | 最大回撤 | 总收益 |\n")
    md.append("|---|---:|---:|---:|---:|---:|")
    md.append(
        f"| **Baseline** (无门) | {m_bs['cagr_pct']:.2f}% | {m_bs['annual_vol_pct']:.2f}% | "
        f"{m_bs['sharpe']:.3f} | {m_bs['max_drawdown_pct']:.2f}% | {m_bs['total_return_pct']:.2f}% |"
    )
    md.append(
        f"| **With Gate** (信号-1 减仓50%) | {m_gs['cagr_pct']:.2f}% | {m_gs['annual_vol_pct']:.2f}% | "
        f"{m_gs['sharpe']:.3f} | {m_gs['max_drawdown_pct']:.2f}% | {m_gs['total_return_pct']:.2f}% |"
    )
    if m_bs["sharpe"] != 0:
        sd = m_gs["sharpe"] - m_bs["sharpe"]
        dd = m_gs["max_drawdown_pct"] - m_bs["max_drawdown_pct"]
        md.append(f"\n**Δ (gate - baseline)**: Sharpe {sd:+.3f} / MaxDD {dd:+.2f}pp\n")

    md.append("\n## 5. 参数敏感性 (ETF rotation 应用门)\n")
    md.append(
        "base: lag0=7, bull_thresh=3, bear_thresh=6. 仅 ETF rotation 场景 (信号-1空仓).\n"
    )
    md.append(
        "| lag0 | bull_thresh | bear_thresh | Sharpe | MaxDD% | 年化% | 在场% |\n|---:|---:|---:|---:|---:|---:|---:|"
    )
    for row in sensitivity_rows:
        md.append(
            f"| {row['lag0']} | {row['bull_thresh']} | {row['bear_thresh']} | "
            f"{row['sharpe']:.3f} | {row['max_dd']:.2f} | {row['cagr']:.2f} | "
            f"{row['in_mkt']:.1f} |"
        )

    md.append("\n## 6. 结论与发现\n")
    sig_helps_etf = m_g["sharpe"] > m_b["sharpe"]
    sig_helps_stock = m_gs["sharpe"] > m_bs["sharpe"]
    md.append(
        f"- **ETF rotation 场景**: 门信号 Sharpe {'改善' if sig_helps_etf else '降低'}"
        f" ({m_b['sharpe']:.3f} → {m_g['sharpe']:.3f}), "
        f"MaxDD {'改善' if m_g['max_drawdown_pct'] > m_b['max_drawdown_pct'] else '恶化'}"
        f" ({m_b['max_drawdown_pct']:.2f}% → {m_g['max_drawdown_pct']:.2f}%), "
        f"在场时间 {rate_b_etf:.1f}% → {rate_g_etf:.1f}%.\n"
    )
    md.append(
        f"- **个股 pool 场景**: 减仓 50% 后 Sharpe {'改善' if sig_helps_stock else '降低'}"
        f" ({m_bs['sharpe']:.3f} → {m_gs['sharpe']:.3f}), "
        f"MaxDD ({m_bs['max_drawdown_pct']:.2f}% → {m_gs['max_drawdown_pct']:.2f}%).\n"
    )
    md.append(
        f"- **信号 -1 天数占比**: {sig_counts.get(-1, 0) / total_days * 100:.2f}%  "
        f"(全样本 {total_days} 个交易日)\n"
    )
    md.append(
        "\n> 注: 此为简化研究. 未考虑交易成本外的影响 (停牌/ST/涨跌停板/流动性冲击). "
        "HS300 个股池使用 100 只高频市值股快照, 实际操作中应动态调整成分. "
        "ETF 池含 511880 货币 ETF, 因此空仓切到 cash = 持有 511880.\n"
    )
    return "\n".join(md)


def run_sensitivity(
    close_panel: pd.DataFrame, volume: pd.Series, reb_dates: pd.DatetimeIndex
) -> list[dict]:
    mom = pct_momentum(close_panel, MOMENTUM_WINDOW)
    weights = monthly_topk_weights(mom, reb_dates, topk=TOP_N)
    rows = []
    base = (DEFAULT_LAG0, DEFAULT_BULL_THRESH, DEFAULT_BEAR_THRESH)
    grid: list[tuple[int, int, int]] = [
        base,
        (10, 3, 6),
        (20, 3, 6),
        (7, 5, 6),
        (7, 3, 10),
        (7, 3, 14),
        (10, 5, 10),
        (20, 5, 14),
    ]
    for lag0, bt, br in grid:
        sig = emotion_monitor(volume, lag0=lag0, bull_thresh=bt, bear_thresh=br)
        eq = backtest_etf_rotation(
            close_panel, weights, gate_signal=sig, bear_reduce=None
        )
        m = calc_metrics(eq)
        w = weights.reindex(eq.index).ffill().fillna(0.0)
        if CASH_ETF not in w.columns:
            w[CASH_ETF] = 0.0
        # 实际在场% 应考虑 gate 把仓位切到 cash — 重新模拟
        # 简化: 用 gate 信号 -1 的天数占比
        bear_pct = (sig == -1).mean() * 100
        rows.append(
            {
                "lag0": lag0,
                "bull_thresh": bt,
                "bear_thresh": br,
                "sharpe": m["sharpe"],
                "max_dd": m["max_drawdown_pct"],
                "cagr": m["cagr_pct"],
                "in_mkt": 100.0 - bear_pct,
            }
        )
    return rows


def main():
    t0 = time.time()
    log.info("Loading index volume %s ...", INDEX_FOR_SIGNAL)
    vol = load_index_volume(INDEX_FOR_SIGNAL, START, END)
    log.info("  index vol: %d days, range [%.2e, %.2e]", len(vol), vol.min(), vol.max())
    if vol.empty:
        log.error("No volume data for %s", INDEX_FOR_SIGNAL)
        sys.exit(1)

    log.info("Loading ETF close panel (%d ETFs) ...", len(ETF_POOL_27))
    etf_close = load_etf_close(START, END, ETF_POOL_27)
    # 只保留有数据的 ETF + CASH_ETF
    etf_close = etf_close.dropna(axis=1, how="all")
    if CASH_ETF not in etf_close.columns:
        log.error("Cash ETF %s not in data — cannot simulate 空仓", CASH_ETF)
        sys.exit(1)
    log.info("  ETF panel: %s", etf_close.shape)

    # 信号
    gate_signal = emotion_monitor(
        vol,
        lag0=DEFAULT_LAG0,
        bull_thresh=DEFAULT_BULL_THRESH,
        bear_thresh=DEFAULT_BEAR_THRESH,
    )
    log.info("  EmotionMonitor signal: %s", gate_signal.value_counts().to_dict())

    # ---- ETF rotation ----
    log.info("Running ETF rotation baseline ...")
    eq_base_etf, w_base_etf = run_baseline_etf(etf_close, gate_signal=None)
    log.info("Running ETF rotation with gate ...")
    eq_gated_etf, w_gated_etf = run_baseline_etf(
        etf_close, gate_signal=gate_signal, bear_reduce=None
    )

    # ---- 个股池 ----
    log.info("Loading HS300 top-100 constituents snapshot ...")
    stock_codes = load_hs300_constituents(END, top_n=100)
    log.info("  stocks: %d", len(stock_codes))
    if not stock_codes:
        log.error("No HS300 constituent snapshot found")
        stock_close = pd.DataFrame()
        eq_base_stock = pd.Series(dtype=float)
        eq_gated_stock = pd.Series(dtype=float)
        w_base_stock = pd.DataFrame()
        w_gated_stock = pd.DataFrame()
    else:
        stock_close = load_stock_close(START, END, stock_codes)
        stock_close = stock_close.dropna(axis=1, how="all")
        log.info("  stock panel: %s", stock_close.shape)
        log.info("Running stock pool baseline ...")
        eq_base_stock, w_base_stock = run_baseline_stock(stock_close, gate_signal=None)
        log.info("Running stock pool with gate (bear_reduce=0.5) ...")
        eq_gated_stock, w_gated_stock = run_baseline_stock(
            stock_close, gate_signal=gate_signal, bear_reduce=0.5
        )

    # ---- 敏感性 ----
    log.info("Running sensitivity grid ...")
    reb_dates = pd.DatetimeIndex(get_rebalance_dates(etf_close.index, REBALANCE_FREQ))
    sens_rows = run_sensitivity(etf_close, vol, reb_dates)

    # ---- 写入文件 ----
    report_md = build_report(
        eq_base_etf,
        eq_gated_etf,
        eq_base_stock,
        eq_gated_stock,
        w_base_etf,
        w_gated_etf,
        w_base_stock,
        w_gated_stock,
        gate_signal,
        sens_rows,
    )
    report_path = OUT_DIR / "report.md"
    report_path.write_text(report_md, encoding="utf-8")

    eq_base_etf.to_csv(OUT_DIR / "equity_baseline.csv", header=True)
    eq_gated_etf.to_csv(OUT_DIR / "equity_bull_only.csv", header=True)
    eq_gated_stock.name = "equity"
    eq_gated_stock.to_csv(OUT_DIR / "equity_bear_reduce50.csv", header=True)
    pd.DataFrame(sens_rows).to_csv(OUT_DIR / "sensitivity.csv", index=False)

    # result.json
    m_b = calc_metrics(eq_base_etf)
    m_g = calc_metrics(eq_gated_etf)
    m_bs = calc_metrics(eq_base_stock) if not eq_base_stock.empty else {}
    m_gs = calc_metrics(eq_gated_stock) if not eq_gated_stock.empty else {}
    result = {
        "index_for_signal": INDEX_FOR_SIGNAL,
        "period": [START, END],
        "default_params": {
            "lag0": DEFAULT_LAG0,
            "bull_thresh": DEFAULT_BULL_THRESH,
            "bear_thresh": DEFAULT_BEAR_THRESH,
        },
        "etf_baseline": m_b,
        "etf_with_gate": m_g,
        "stock_baseline": m_bs,
        "stock_with_gate_50pct": m_gs,
        "sensitivity": sens_rows,
    }
    (OUT_DIR / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    log.info("Wrote report to %s", report_path)
    log.info("Done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
