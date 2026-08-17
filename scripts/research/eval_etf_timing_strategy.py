"""ETF 择时策略原型 + 等权合成 + IS/OOS backtest — Batch S.

策略原型：
  - 单维度策略：D1 / D2 / D4 各自等权合成所有因子 → top-K ETF 持仓
  - 全维度合成：D1+D2+D4 等权合成 → top-K ETF
  - 调仓：周频（每周最后一个交易日）

回测：日频 NAV，等于等权持仓 ETF 月末组合下周收益。
IS: 2020-01 ~ 2024-12，OOS: 2025-01 ~ 2026-06

用法：
    uv run python3 scripts/research/eval_etf_timing_strategy.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import analysis_v2.factors.etf_timing  # noqa: F401
from analysis_v2.factors.etf_timing.money_flow.margin_change import (
    compute_margin_balance_change,
)
from analysis_v2.factors.etf_timing.money_flow.north_money import (
    compute_north_money_signal,
)
from analysis_v2.factors.etf_timing.trend.adx import compute_adx
from analysis_v2.factors.etf_timing.trend.donchian_breakout import (
    compute_donchian_breakout,
)
from analysis_v2.factors.etf_timing.trend.ma_alignment import compute_ma_alignment
from analysis_v2.factors.etf_timing.trend.macd_cross import compute_macd_cross_signal
from analysis_v2.factors.etf_timing.trend.trend_r2 import compute_trend_r2_score
from analysis_v2.factors.etf_timing.volatility.realized_vol import (
    compute_realized_vol_percentile,
)
from analysis_v2.factors.etf_timing.volatility.rsrs_zscore import compute_rsrs_zscore
from analysis_v2.factors.etf_timing.volatility.vol_target import (
    compute_vol_target_weight,
)


def _broadcast_to_close(close: pd.DataFrame, sig: pd.Series) -> pd.DataFrame:
    """把 date-indexed 信号广播到 close 面板 (同列同值)。"""
    if sig is None or sig.empty:
        return pd.DataFrame(index=close.index, columns=close.columns, dtype=float)
    sig = sig.reindex(close.index).ffill().fillna(0.0)
    return pd.DataFrame(
        np.tile(sig.values.reshape(-1, 1), (1, len(close.columns))),
        index=close.index,
        columns=close.columns,
    )


ETF_POOL_27 = [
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

D1_FACTORS = [
    "etf_ma_alignment",
    "etf_macd_cross",
    "etf_adx_trend",
    "etf_donchian_breakout",
    "etf_price_r2",
]
D2_FACTORS = ["etf_realized_vol_pctile", "etf_vol_target_pos", "etf_rsrs_z"]
D4_FACTORS = ["etf_north_inflow_10d", "etf_margin_chg_5d"]  # 临时因子（信号不同）


def _load_etf_ohlcv_local(start_date: str, end_date: str) -> dict[str, pd.DataFrame]:
    base = Path("data_cache/market_data/daily/etf_hist")
    if not base.exists():
        return {}
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    warmup_start = start - pd.Timedelta(days=180)
    parts = []
    for d_dir in sorted(base.iterdir()):
        if not d_dir.name.startswith("date="):
            continue
        date_str = d_dir.name[5:]
        try:
            dt = pd.Timestamp(date_str)
        except Exception:
            continue
        if dt < warmup_start or dt > end:
            continue
        pq = d_dir / "data.parquet"
        if not pq.exists():
            continue
        df = pd.read_parquet(pq)
        if df.empty or "etf_code" not in df.columns:
            continue
        df = df[["etf_code", "open", "high", "low", "close", "volume"]].copy()
        df["date"] = dt
        parts.append(df)
    if not parts:
        return {}
    long_df = pd.concat(parts, ignore_index=True).rename(columns={"etf_code": "symbol"})
    pool_syms = [s for s in ETF_POOL_27 if s in long_df["symbol"].unique()]
    long_df = long_df[long_df["symbol"].isin(pool_syms)]
    long_df = long_df.drop_duplicates(subset=["date", "symbol"], keep="first")
    out = {}
    for col in ("open", "high", "low", "close", "volume"):
        out[col] = long_df.pivot(
            index="date", columns="symbol", values=col
        ).sort_index()
    return out


def _compute_factor_panel(
    factor_name: str, ohlcv, start_date, end_date, ds=None
) -> pd.DataFrame:
    close = ohlcv.get("close")
    high = ohlcv.get("high")
    low = ohlcv.get("low")
    if close is None or close.empty:
        return pd.DataFrame()
    if factor_name == "etf_ma_alignment":
        out = compute_ma_alignment(close)
    elif factor_name == "etf_macd_cross":
        out = compute_macd_cross_signal(close)
    elif factor_name == "etf_adx_trend":
        out = compute_adx(high, low, close)
    elif factor_name == "etf_donchian_breakout":
        out = compute_donchian_breakout(close)
    elif factor_name == "etf_price_r2":
        out = compute_trend_r2_score(close)
    elif factor_name == "etf_realized_vol_pctile":
        out = compute_realized_vol_percentile(close)
    elif factor_name == "etf_vol_target_pos":
        out = compute_vol_target_weight(close)
    elif factor_name == "etf_rsrs_z":
        # rsrs 期望 Series 输入; 这里用 panel 化逐 column 调用
        rsrs_parts = []
        for col in close.columns:
            try:
                z = compute_rsrs_zscore(high[col], low[col], close[col])
                rsrs_parts.append(z.rename(col))
            except Exception:
                continue
        out = pd.concat(rsrs_parts, axis=1) if rsrs_parts else pd.DataFrame()
    elif factor_name == "etf_north_inflow_10d":
        sig = compute_north_money_signal(start_date, end_date, lookback=10)
        out = _broadcast_to_close(close, sig)
    elif factor_name == "etf_margin_chg_5d":
        sig = compute_margin_balance_change(start_date, end_date, lookback=5)
        out = _broadcast_to_close(close, sig)
    else:
        return pd.DataFrame()
    if out is None or out.empty:
        return pd.DataFrame()
    if start_date:
        out = out[out.index >= pd.Timestamp(start_date)]
    if end_date:
        out = out[out.index <= pd.Timestamp(end_date)]
    return out


def _cross_sectional_zscore(panel: pd.DataFrame) -> pd.DataFrame:
    """横截面 z-score: 每行 demean / std。"""
    mean = panel.mean(axis=1)
    std = panel.std(axis=1).replace(0, np.nan)
    return panel.sub(mean, axis=0).div(std, axis=0)


def _equal_weight_composite(panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """等权合成多个因子面板（先 z-score 再求均值）。"""
    if not panels:
        return pd.DataFrame()
    z_parts = []
    for _name, p in panels.items():
        if p is None or p.empty:
            continue
        z_parts.append(_cross_sectional_zscore(p))
    if not z_parts:
        return pd.DataFrame()
    # 对齐 index/columns
    common_idx = z_parts[0].index
    common_cols = z_parts[0].columns
    for z in z_parts[1:]:
        common_idx = common_idx.intersection(z.index)
        common_cols = common_cols.intersection(z.columns)
    if len(common_idx) < 30 or len(common_cols) < 5:
        return pd.DataFrame()
    aligned = [z.loc[common_idx, common_cols] for z in z_parts]
    return pd.concat(aligned, axis=0, keys=range(len(aligned))).groupby(level=1).mean()


def _weekly_rebalance_signals(composite: pd.DataFrame, top_k: int = 5) -> pd.DataFrame:
    """周频调仓：每周最后一个交易日 rank top-K → 0/1 持仓权重。"""
    if composite.empty:
        return pd.DataFrame()
    # 取每周最后一行
    weekly = composite.groupby(pd.Grouper(freq="W")).last()
    if weekly.empty:
        return pd.DataFrame()
    # 每周 top-K 等权
    pos = pd.DataFrame(0.0, index=weekly.index, columns=composite.columns)
    for date, row in weekly.iterrows():
        ranked = row.dropna().sort_values(ascending=False)
        if len(ranked) < top_k:
            continue
        picks = ranked.head(top_k).index.tolist()
        for s in picks:
            pos.loc[date, s] = 1.0 / top_k
    return pos


def _backtest_nav(
    positions: pd.DataFrame, close: pd.DataFrame, freq: str = "W"
) -> tuple[pd.Series, dict]:
    """从周持仓权重日频推 NAV。

    Args:
        positions: 周频持仓面板 (date × symbol)
        close: 日频 close 面板
    Returns:
        (nav_series, stats_dict)
    """
    if positions.empty or close.empty:
        return pd.Series(dtype=float), {}
    # 把周持仓 ffill 到日频
    daily_pos = positions.reindex(close.index, method="ffill").fillna(0.0)
    daily_pos = daily_pos[[c for c in daily_pos.columns if c in close.columns]]
    close = close[daily_pos.columns]
    daily_ret = close.pct_change().fillna(0.0)
    # portfolio daily return
    port_ret = (daily_pos * daily_ret).sum(axis=1)
    nav = (1.0 + port_ret).cumprod()
    # 统计
    nav_clean = nav.dropna()
    if len(nav_clean) < 30:
        return nav, {}
    n_years = len(nav_clean) / 252
    ann_ret = float(nav_clean.iloc[-1] ** (1.0 / n_years) - 1.0) if n_years > 0 else 0.0
    ann_vol = float(port_ret.std() * np.sqrt(252))
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0
    cummax = nav_clean.cummax()
    drawdown = (nav_clean - cummax) / cummax
    max_dd = float(drawdown.min())
    stats = {
        "ann_return": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "n_days": len(nav_clean),
        "final_nav": float(nav_clean.iloc[-1]),
    }
    return nav, stats


def _create_run_dir(prefix: str = "etf_timing_strategy") -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    short = os.urandom(3).hex()
    run_id = f"{prefix}_{ts}_{short}"
    p = Path("data_cache/temp/backtest") / run_id
    p.mkdir(parents=True, exist_ok=True)
    return p


# ── 主流程 ──────────────────────────────────────────────────────


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default="2026-06-30")
    parser.add_argument("--is-split", default="2025-01-01")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    t0 = time.time()
    run_dir = _create_run_dir()
    print(f"[INFO] run dir: {run_dir}", file=sys.stderr)

    print("[INFO] loading OHLCV from local etf_hist...", file=sys.stderr)
    ohlcv = _load_etf_ohlcv_local(args.start, args.end)
    if not ohlcv or "close" not in ohlcv or ohlcv["close"].empty:
        print("[ERROR] OHLCV empty", file=sys.stderr)
        return 1
    close = ohlcv["close"]
    print(f"[INFO] close panel: {close.shape}", file=sys.stderr)

    # 1) 算所有因子面板
    factor_panels: dict[str, pd.DataFrame] = {}
    for fname in D1_FACTORS + D2_FACTORS + D4_FACTORS:
        print(f"[INFO] factor: {fname}", file=sys.stderr)
        p = _compute_factor_panel(fname, ohlcv, args.start, args.end)
        if not p.empty:
            factor_panels[fname] = p
            print(f"  shape={p.shape} non_nan={p.notna().sum().sum()}", file=sys.stderr)

    # 2) 单维度合成 + 全维度合成
    d1_panels = {k: v for k, v in factor_panels.items() if k in D1_FACTORS}
    d2_panels = {k: v for k, v in factor_panels.items() if k in D2_FACTORS}
    d4_panels = {k: v for k, v in factor_panels.items() if k in D4_FACTORS}

    composites: dict[str, pd.DataFrame] = {}
    if d1_panels:
        composites["D1_only"] = _equal_weight_composite(d1_panels)
    if d2_panels:
        composites["D2_only"] = _equal_weight_composite(d2_panels)
    if d4_panels:
        composites["D4_only"] = _equal_weight_composite(d4_panels)
    if d1_panels and d2_panels and d4_panels:
        composites["D1+D2+D4"] = _equal_weight_composite(
            {**d1_panels, **d2_panels, **d4_panels}
        )
    elif d1_panels and d2_panels:
        composites["D1+D2"] = _equal_weight_composite({**d1_panels, **d2_panels})

    # 3) 周频调仓 → NAV → IS/OOS 统计
    results: list[dict] = []
    navs: dict[str, pd.Series] = {}
    for name, comp in composites.items():
        print(f"\n[INFO] strategy: {name}", file=sys.stderr)
        if comp.empty:
            print("  [WARN] composite empty", file=sys.stderr)
            results.append({"strategy": name, "status": "EMPTY_COMPOSITE"})
            continue
        pos = _weekly_rebalance_signals(comp, top_k=args.top_k)
        if pos.empty:
            print("  [WARN] positions empty", file=sys.stderr)
            results.append({"strategy": name, "status": "EMPTY_POSITIONS"})
            continue
        nav, all_stats = _backtest_nav(pos, close)
        if not all_stats:
            results.append({"strategy": name, "status": "BACKTEST_FAILED"})
            continue
        navs[name] = nav
        # IS/OOS 切分
        is_end = pd.Timestamp(args.is_split)
        is_nav = nav[nav.index < is_end]
        oos_nav = nav[nav.index >= is_end]
        is_stats = _compute_stats(is_nav) if len(is_nav) > 30 else {}
        oos_stats = _compute_stats(oos_nav) if len(oos_nav) > 30 else {}
        results.append(
            {
                "strategy": name,
                "status": "OK",
                "top_k": args.top_k,
                **all_stats,
                "is_sharpe": is_stats.get("sharpe"),
                "is_ann_return": is_stats.get("ann_return"),
                "is_max_drawdown": is_stats.get("max_drawdown"),
                "is_n_days": is_stats.get("n_days"),
                "oos_sharpe": oos_stats.get("sharpe"),
                "oos_ann_return": oos_stats.get("ann_return"),
                "oos_max_drawdown": oos_stats.get("max_drawdown"),
                "oos_n_days": oos_stats.get("n_days"),
            }
        )
        print(
            f"  all: Sharpe={all_stats['sharpe']:.3f} AnnRet={all_stats['ann_return']:.3f} "
            f"MaxDD={all_stats['max_drawdown']:.3f}",
            file=sys.stderr,
        )
        if is_stats:
            print(
                f"  IS:  Sharpe={is_stats['sharpe']:.3f} AnnRet={is_stats['ann_return']:.3f} "
                f"MaxDD={is_stats['max_drawdown']:.3f}",
                file=sys.stderr,
            )
        if oos_stats:
            print(
                f"  OOS: Sharpe={oos_stats['sharpe']:.3f} AnnRet={oos_stats['ann_return']:.3f} "
                f"MaxDD={oos_stats['max_drawdown']:.3f}",
                file=sys.stderr,
            )

    # 4) 等权基准（all ETF）
    print("\n[INFO] benchmark: equal-weight all 27 ETFs", file=sys.stderr)
    eq_weights = pd.Series(1.0 / len(close.columns), index=close.columns)
    daily_eq_ret = (close.pct_change().fillna(0.0) * eq_weights).sum(axis=1)
    eq_nav = (1.0 + daily_eq_ret).cumprod()
    eq_stats = _compute_stats(eq_nav)
    is_eq = _compute_stats(eq_nav[eq_nav.index < pd.Timestamp(args.is_split)])
    oos_eq = _compute_stats(eq_nav[eq_nav.index >= pd.Timestamp(args.is_split)])
    results.append(
        {
            "strategy": "benchmark_equal_weight",
            "status": "OK",
            **eq_stats,
            "is_sharpe": is_eq.get("sharpe"),
            "is_ann_return": is_eq.get("ann_return"),
            "is_max_drawdown": is_eq.get("max_drawdown"),
            "is_n_days": is_eq.get("n_days"),
            "oos_sharpe": oos_eq.get("sharpe"),
            "oos_ann_return": oos_eq.get("ann_return"),
            "oos_max_drawdown": oos_eq.get("max_drawdown"),
            "oos_n_days": oos_eq.get("n_days"),
        }
    )

    # 5) 输出
    _write_outputs(
        run_dir, results, navs, eq_nav, args, exit_code=0, elapsed=time.time() - t0
    )
    return 0


def _compute_stats(nav: pd.Series) -> dict:
    nav_clean = nav.dropna()
    if len(nav_clean) < 2:
        return {}
    n_years = len(nav_clean) / 252
    if n_years <= 0 or nav_clean.iloc[-1] <= 0:
        return {}
    ann_ret = float(nav_clean.iloc[-1] ** (1.0 / n_years) - 1.0)
    daily_ret = nav_clean.pct_change().fillna(0.0)
    ann_vol = float(daily_ret.std() * np.sqrt(252))
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0
    cummax = nav_clean.cummax()
    drawdown = (nav_clean - cummax) / cummax
    max_dd = float(drawdown.min())
    return {
        "ann_return": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "n_days": len(nav_clean),
        "final_nav": float(nav_clean.iloc[-1]),
    }


def _write_outputs(run_dir, results, navs, eq_nav, args, exit_code, elapsed):
    # result.json + manifest
    result = {
        "run_id": run_dir.name,
        "exit_code": exit_code,
        "elapsed_sec": elapsed,
        "strategies": results,
        "args": vars(args),
    }
    (run_dir / "result.json").write_text(json.dumps(result, indent=2, default=str))
    (run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": run_dir.name,
                "command": " ".join(sys.argv),
                "exit_code": exit_code,
                "timestamp": datetime.now().isoformat(),
                "elapsed_sec": elapsed,
            },
            indent=2,
            default=str,
        )
    )

    # navs.csv
    nav_df = pd.DataFrame({k: v for k, v in navs.items()})
    nav_df["benchmark_equal_weight"] = eq_nav
    nav_df.to_csv(run_dir / "navs.csv")

    # stats.csv
    if results:
        pd.DataFrame(results).to_csv(run_dir / "stats.csv", index=False)

    # report.md
    md = ["# ETF 择时策略原型回测 — Batch S\n"]
    md.append(f"- 时间范围: {args.start} → {args.end}\n")
    md.append(f"- IS/OOS 切分: {args.is_split}\n")
    md.append(f"- Top-K: {args.top_k}\n")
    md.append("- 调仓频率: 周频\n")
    md.append(f"- 耗时: {elapsed:.1f}s\n\n")
    md.append("## 策略绩效对比\n\n")
    md.append(
        "| 策略 | IS Sharpe | IS AnnRet | IS MaxDD | OOS Sharpe | OOS AnnRet | OOS MaxDD | All Sharpe | All AnnRet | All MaxDD |\n"
    )
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    for r in results:
        if r.get("status") != "OK":
            md.append(
                f"| {r['strategy']} | - | - | - | - | - | - | - | - | - | ({r.get('status')})\n"
            )
            continue
        md.append(
            f"| {r['strategy']} | "
            f"{r.get('is_sharpe', float('nan')):.3f} | "
            f"{(r.get('is_ann_return') or 0):.3f} | "
            f"{(r.get('is_max_drawdown') or 0):.3f} | "
            f"{r.get('oos_sharpe', float('nan')):.3f} | "
            f"{(r.get('oos_ann_return') or 0):.3f} | "
            f"{(r.get('oos_max_drawdown') or 0):.3f} | "
            f"{r.get('sharpe', float('nan')):.3f} | "
            f"{r.get('ann_return', float('nan')):.3f} | "
            f"{r.get('max_drawdown', float('nan')):.3f} |\n"
        )
    (run_dir / "report.md").write_text("".join(md))

    print(f"\n[DONE] exit={exit_code}, run={run_dir}", file=sys.stderr)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
