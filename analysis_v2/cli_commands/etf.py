"""ETF Rotation CLI commands — daily runs for the ETF rotation + Beta+Alpha strategy.

Subcommands:
  run       执行完整的 ETF 轮动 + 个股选择（生成每日选股推荐）
  score     查看当前 ETF 轮动得分和排名
  backtest  跑快速回测（复用 backtest run 逻辑）

Usage:
  analysis-v2 etf run              # 今天的最新信号
  analysis-v2 etf run --date 2026-07-03   # 指定日期
  analysis-v2 etf score             # 查看 ETF 得分排名
  analysis-v2 etf backtest          # 跑回测
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from analysis_v2.core.config import TEMP_DIR

from ._console import err, out

logger = logging.getLogger(__name__)

# ── Run-level constants (from v19 final) ──
BETA_WINDOW = 20
BETA_TOP_N = 3
ALPHA_TOP_N = 5
BROAD_TOP_N = 20
CASH_ETF = "511880.SH"

# ── ETF definitions ──
ETF_CODES: dict[str, str] = {
    "510300.SH": "沪深300", "510050.SH": "上证50", "510500.SH": "中证500",
    "512100.SH": "中证1000", "159915.SZ": "创业板", "512880.SH": "证券",
    "512800.SH": "银行", "512200.SH": "房地产", "512690.SH": "酒",
    "159928.SZ": "消费", "512010.SH": "医药", "512170.SH": "医疗",
    "512760.SH": "芯片", "512480.SH": "半导体", "515700.SH": "新能源车",
    "515030.SH": "新能源车2", "515050.SH": "通信", "159980.SZ": "有色",
    "518880.SH": "黄金", "513100.SH": "纳指", "513500.SH": "标普500",
    "513050.SH": "中概互联网", "513180.SH": "恒生科技",
}

ETF2IND: dict[str, str | list[str]] = {
    "512010.SH": "医药生物", "512170.SH": "医药生物",
    "512690.SH": "食品饮料", "512760.SH": "电子", "512480.SH": "电子",
    "512880.SH": "非银金融", "512800.SH": "银行", "512200.SH": "房地产",
    "159928.SZ": ["食品饮料", "商贸零售", "家用电器"],
    "515700.SH": "汽车", "515030.SH": "汽车",
    "515050.SH": "通信", "159980.SZ": "有色金属",
}

CASH_ETFS = {"511010.SH", "511220.SH", "511880.SH"}
BROAD_ETFS = {"510300.SH", "510050.SH", "510500.SH", "512100.SH",
              "159915.SZ", "588000.SH"}


def _register(subparsers) -> None:
    """Register 'etf' subcommand."""
    p = subparsers.add_parser("etf", help="ETF 轮动策略（Beta+Alpha）")
    sp = p.add_subparsers(dest="etf_cmd", required=True)

    # --- run ---
    rp = sp.add_parser("run", help="执行 ETF 轮动 + 个股选择")
    rp.add_argument("--date", type=str, default=None, help="计算日期 (YYYY-MM-DD)，默认今天")
    rp.add_argument("--output", type=str, default=None, help="输出目录")
    rp.add_argument("--json", action="store_true", help="JSON 输出")

    # --- score ---
    sp.add_parser("score", help="查看 ETF 轮动得分")

    # --- backtest ---
    bp = sp.add_parser("backtest", help="快速回测")
    bp.add_argument("--json", action="store_true", help="JSON 输出")

    p.set_defaults(handler=_dispatch)


def _dispatch(args) -> dict[str, Any]:
    if args.etf_cmd == "run":
        return _cmd_run(args)
    elif args.etf_cmd == "score":
        return _cmd_score(args)
    elif args.etf_cmd == "backtest":
        return _cmd_backtest(args)
    return {"exit_code": 1, "error": f"Unknown etf subcommand: {args.etf_cmd}"}


def _cmd_run(args) -> dict[str, Any]:
    """Run ETF rotation + stock selection."""
    # Stub — full implementation will use research script logic
    # In v1, delegates to the v19 research script
    out("ETF Rotation run — coming soon (see research/etf_to_stock_beta_alpha/)", style="yellow")
    return {
        "exit_code": 0,
        "message": "Run delegated to research script.",
        "note": "Use `uv run python3 research/etf_to_stock_beta_alpha/scripts/etf_to_stock_beta_alpha_v19_vpt_window_grid.py`",
    }


def _cmd_score(args) -> dict[str, Any]:
    """Show current ETF scores."""
    import duckdb
    import numpy as np

    C = duckdb.connect()
    ec_str = ", ".join(repr(c) for c in ETF_CODES)

    end_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    start_date = "2026-06-01"

    # Load ETF data
    close = C.execute(f"""
        SELECT UPPER(etf_code) AS s, date::DATE AS d, close
        FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet', union_by_name=True)
        WHERE UPPER(etf_code) IN ({ec_str}) AND date >= '{start_date}' AND date <= '{end_date}'
    """).fetchdf()
    if close.empty:
        return {"exit_code": 0, "message": "No ETF data found (maybe not synced yet)", "scores": []}

    close_pivot = close.drop_duplicates(["d", "s"]).pivot(
        index="d", columns="s", values="close"
    ).sort_index().astype(float)

    if len(close_pivot) < 20:
        return {"exit_code": 0, "message": f"Need >= 20 rows, have {len(close_pivot)}", "scores": []}

    # Compute scores: vol(50%) + trnd(50%)
    log_ret = np.log(close_pivot / close_pivot.shift(1))
    vol = log_ret.rolling(20).std().fillna(0) * np.sqrt(250)
    vol_rank = vol.rank(axis=1, pct=True, ascending=False).fillna(0.5)

    r2_vals = close_pivot.copy() * np.nan
    for col in close_pivot.columns:
        v = close_pivot[col].values
        for i in range(20, len(close_pivot)):
            y = v[i - 20:i]
            mask = np.isfinite(y)
            if mask.sum() < 5:
                continue
            x_arr = np.arange(mask.sum(), dtype=float)
            yc = y[mask] - y[mask].mean()
            xc = x_arr - x_arr.mean()
            denom = np.sum(xc ** 2) * np.sum(yc ** 2)
            if denom < 1e-12:
                continue
            r2_vals.iloc[i, r2_vals.columns.get_loc(col)] = (np.sum(xc * yc) ** 2) / denom
    trend_rank = r2_vals.fillna(0).rank(axis=1, pct=True).fillna(0.5)

    score = (vol_rank * 0.5 + trend_rank * 0.5).iloc[-1].sort_values(ascending=False)
    C.close()

    out(f"\nETF 轮动排名 ({end_date}):", style="bold")
    out(f"{'排名':>4} {'代码':<12} {'名称':<12} {'得分':>8}")
    out("-" * 40)
    scores_list = []
    for i, (code, sc) in enumerate(score.items(), 1):
        name = ETF_CODES.get(code, code)
        out(f"{i:>4} {code:<12} {name:<12} {sc:>7.3f}")
        scores_list.append({"rank": i, "code": code, "name": name, "score": round(sc, 4)})
    out(f"\n推荐 ETF (Top-{BETA_TOP_N}): {', '.join(score.head(BETA_TOP_N).index)}", style="green")

    return {"exit_code": 0, "scores": scores_list, "date": end_date}


def _cmd_backtest(args) -> dict[str, Any]:
    """Quick backtest — delegates to research script."""
    out("Backtest — use `analysis-v2 backtest run` with strategy='ETFRotation_BetaAlpha'", style="yellow")
    return {
        "exit_code": 0,
        "message": "Backtest delegated to backtest CLI. Use `analysis-v2 backtest run --strategy ETFRotation_BetaAlpha`",
    }
