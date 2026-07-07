"""ETF Rotation CLI commands — daily runs for the ETF rotation + Beta+Alpha strategy.

Subcommands:
  run       执行完整的 ETF 轮动 + 个股选择（生成每日选股推荐）
  score     查看当前 ETF 轮动得分和排名
  backtest  跑快速回测（委托给 backtest run）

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

import duckdb
import numpy as np
import pandas as pd

from analysis_v2.core.config import TEMP_DIR, MARKET_DATA_DIR
from analysis_v2.core.run_context import get_run_context

from ._console import err, out

logger = logging.getLogger(__name__)

# ── Strategy constants (from v19 final) ──
BETA_WINDOW = 20
ALPHA_WINDOW = 20
BETA_TOP_N = 3
ALPHA_TOP_N = 5
BROAD_TOP_N = 20
COMM = 0.0005
SLIP = 0.001
STAMP_DUTY = 0.0005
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


def register(subparsers) -> None:
    """Register 'etf' subcommand."""
    p = subparsers.add_parser("etf", help="ETF 轮动策略（Beta+Alpha）")
    sp = p.add_subparsers(dest="etf_cmd", required=True)

    rp = sp.add_parser("run", help="执行 ETF 轮动 + 个股选择")
    rp.add_argument("--date", type=str, default=None, help="计算日期 (YYYY-MM-DD)")
    rp.add_argument("--output", type=str, default=None, help="输出目录")
    rp.add_argument("--json", action="store_true", help="JSON 输出")

    sp.add_parser("score", help="查看 ETF 轮动得分")

    p.set_defaults(handler=_dispatch)


def _dispatch(args) -> dict[str, Any]:
    if args.etf_cmd == "run":
        return _cmd_run(args)
    elif args.etf_cmd == "score":
        return _cmd_score(args)
    return {"exit_code": 1, "error": f"Unknown etf subcommand: {args.etf_cmd}"}


# ══════════════════════════════════════════════════════════════════════
# Core computation functions (from v19 research — run_beta_alpha logic)
# ══════════════════════════════════════════════════════════════════════


def _compute_vol_rank(close: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """ETF volatility rank (lower vol = higher rank)."""
    log_ret = np.log(close / close.shift(1))
    vol = log_ret.rolling(window).std().fillna(0) * np.sqrt(250)
    return vol.rank(axis=1, pct=True, ascending=False).fillna(0.5)


def _compute_trend_r2(close: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """ETF trend R² (linear fit strength = higher rank)."""
    n = len(close)
    x_idx = np.arange(n, dtype=float)
    result = close.copy() * np.nan
    for col in close.columns:
        vals = close[col].values
        ci = result.columns.get_loc(col)
        for i in range(window, n):
            y = vals[i - window:i]
            mask = np.isfinite(y)
            if mask.sum() < 5:
                continue
            yc = y[mask] - y[mask].mean()
            xc = x_idx[i - window:i][mask] - x_idx[i - window:i][mask].mean()
            denom = np.sum(xc**2) * np.sum(yc**2)
            if denom < 1e-12:
                continue
            result.iloc[i, ci] = (np.sum(xc * yc) ** 2) / denom
    return result.fillna(0).rank(axis=1, pct=True).fillna(0.5)


def _compute_vpt20(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    """VPT(20d): windowed Volume Price Trend, cross-sectional ranked."""
    pct_chg = close.pct_change().fillna(0)
    vpt = pct_chg * volume
    num = vpt.rolling(20).sum()
    den = volume.rolling(20).sum().replace(0, np.nan)
    result = num / den
    return result.rank(axis=1, pct=True).fillna(0.5)


def _load_hs300_pit(C: duckdb.DuckDBPyConnection) -> dict[str, set[str]]:
    """Load HS300 PIT (point-in-time) constituent snapshots."""
    snaps = C.execute("""
        SELECT date, UPPER(symbol) AS s
        FROM read_parquet('data_cache/market_data/snapshot/index_components/**/*.parquet', union_by_name=True)
        WHERE index_code = '000300.SH' AND date >= '2019-01-01'
    """).fetchdf()
    hb: dict[str, set[str]] = {}
    for _, r in snaps.iterrows():
        hb.setdefault(str(r["date"])[:10], set()).add(str(r["s"]))
    return hb


def _load_industry_map(C: duckdb.DuckDBPyConnection) -> dict[str, list[str]]:
    """Load industry L1 classification for all stocks."""
    idf = C.execute("""
        SELECT DISTINCT UPPER(symbol) AS s, industry_l1
        FROM read_parquet('data_cache/market_data/meta/industry/**/*.parquet', union_by_name=True)
    """).fetchdf()
    ind2: dict[str, list[str]] = {}
    for _, r in idf.iterrows():
        ind2.setdefault(str(r["industry_l1"]), []).append(str(r["s"]))
    return ind2


def _load_all_stock_data(
    C: duckdb.DuckDBPyConnection, start: str, end: str, symbols: list[str]
) -> dict[str, pd.DataFrame]:
    """Load close, volume, high, low for given symbols."""
    chunk_size = 50
    close_list, vol_list, high_list, low_list = [], [], [], []
    for i in range(0, len(symbols), chunk_size):
        chunk = symbols[i:i + chunk_size]
        cs = ", ".join(repr(s) for s in chunk)
        chunk_df = C.execute(f"""
            SELECT UPPER(symbol) AS s, date::DATE AS d, close, volume, high, low
            FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
            WHERE UPPER(symbol) IN ({cs}) AND date >= '{start}' AND date <= '{end}' AND adjust='none'
        """).fetchdf()
        if len(chunk_df) == 0:
            continue
        for field, lst in [(["d", "s", "close"], close_list),
                           (["d", "s", "volume"], vol_list),
                           (["d", "s", "high"], high_list),
                           (["d", "s", "low"], low_list)]:
            sub = chunk_df[field].drop_duplicates(["d", "s"])
            lst.append(sub.pivot(index="d", columns="s", values=field[-1]).sort_index().astype(float))

    def _concat(lst):
        if not lst:
            return pd.DataFrame()
        return pd.concat(lst, axis=1)

    return {
        "close": _concat(close_list),
        "volume": _concat(vol_list).fillna(0),
        "high": _concat(high_list).ffill().bfill(),
        "low": _concat(low_list).ffill().bfill(),
    }


# ══════════════════════════════════════════════════════════════════════
# _cmd_run — Full ETF+Alpha daily signal
# ══════════════════════════════════════════════════════════════════════

def _cmd_run(args) -> dict[str, Any]:
    """Execute full ETF rotation + stock selection for a given date."""
    end_date = args.date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    start_date = pd.Timestamp(end_date) - pd.Timedelta(days=365)
    start_date = start_date.strftime("%Y-%m-%d")
    ctx = get_run_context()
    out_dir = Path(args.output) if args.output else Path('data_cache/temp/etf')
    out_dir.mkdir(parents=True, exist_ok=True)

    C = duckdb.connect()

    # 1. Load ETF close data
    ec_str = ", ".join(repr(c) for c in ETF_CODES)
    etf_close = C.execute(f"""
        SELECT UPPER(etf_code) AS s, date::DATE AS d, close
        FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet', union_by_name=True)
        WHERE UPPER(etf_code) IN ({ec_str}) AND date >= '{start_date}' AND date <= '{end_date}'
    """).fetchdf()
    etf_close_p = etf_close.drop_duplicates(["d", "s"]).pivot(
        index="d", columns="s", values="close"
    ).sort_index().astype(float)

    if len(etf_close_p) < 20:
        C.close()
        return {"exit_code": 1, "error": f"Not enough ETF data: {len(etf_close_p)} rows < 20"}

    # 2. Compute Beta scores (vol+trnd)
    vol_r = _compute_vol_rank(etf_close_p, BETA_WINDOW)
    trnd_r = _compute_trend_r2(etf_close_p, BETA_WINDOW)
    beta_score = (vol_r * 0.5 + trnd_r * 0.5)

    # 3. Pick top-3 ETFs
    latest_date = etf_close_p.index[-1]
    latest_scores = beta_score.loc[latest_date].dropna().sort_values(ascending=False)
    top_etfs = latest_scores.head(BETA_TOP_N).index.tolist()

    # 4. Load HS300 PIT + industry map
    hb = _load_hs300_pit(C)
    snap_dates = sorted(d for d in hb if d <= end_date)
    pit_members = hb.get(snap_dates[-1], set()) if snap_dates else set()

    ind2 = _load_industry_map(C)

    # 5. Load stock data (from latest HS300 snapshot)
    hs300_stocks = sorted(pit_members)
    stock_data = _load_all_stock_data(C, start_date, end_date, hs300_stocks)
    if stock_data["close"].empty:
        C.close()
        return {"exit_code": 1, "error": "No stock data loaded"}

    stock_close = stock_data["close"].reindex(etf_close_p.index).ffill()
    stock_volume = stock_data["volume"].reindex(etf_close_p.index).ffill().fillna(0)
    good = [s for s in stock_close.columns if stock_close[s].notna().sum() >= 250]
    stock_close = stock_close[good]
    stock_volume = stock_volume[good] if not stock_volume.empty else stock_volume

    # 6. Compute VPT20 for stocks
    vpt20 = _compute_vpt20(stock_close, stock_volume)

    # 7. Select stocks from chosen ETFs
    latest_vpt = vpt20.loc[latest_date].dropna()
    selected_stocks = []
    for etf_code in top_etfs:
        if etf_code in BROAD_ETFS:
            for sym in latest_vpt.sort_values(ascending=False).index:
                if sym not in selected_stocks and sym in pit_members:
                    selected_stocks.append(sym)
                    if len(selected_stocks) >= BROAD_TOP_N:
                        break
        elif etf_code in ETF2IND:
            industry = ETF2IND[etf_code]
            ind_stocks = []
            if isinstance(industry, list):
                for ind in industry:
                    ind_stocks.extend(ind2.get(ind, []))
            else:
                ind_stocks = ind2.get(industry, [])
            ind_stocks = [s for s in ind_stocks if s in pit_members and s in latest_vpt.index]
            top_inds = latest_vpt[ind_stocks].sort_values(ascending=False).head(ALPHA_TOP_N)
            for sym in top_inds.index:
                if sym not in selected_stocks:
                    selected_stocks.append(sym)

    # Fallback: if no stocks selected, pick top VPT20 from HS300
    if not selected_stocks:
        for sym in latest_vpt.sort_values(ascending=False).index:
            if sym in pit_members:
                selected_stocks.append(sym)
                if len(selected_stocks) >= BROAD_TOP_N:
                    break

    C.close()

    # 8. Build output
    stock_picks = []
    for sym in selected_stocks:
        score = latest_vpt.get(sym, 0.0)
        stock_picks.append({"symbol": sym, "vpt20_score": round(score, 4)})

    top_etf_info = [{"code": c, "name": ETF_CODES.get(c, c), "beta_score": round(latest_scores[c], 4)} for c in top_etfs]
    all_etf_rankings = [{"rank": i+1, "code": c, "name": ETF_CODES.get(c, c), "beta_score": round(s, 4)}
                        for i, (c, s) in enumerate(latest_scores.items())]

    output = {
        "date": end_date,
        "etf_top3": top_etf_info,
        "stock_picks": stock_picks[:25],  # top 25 to keep output reasonable
        "num_stocks_picked": len(stock_picks),
        "all_etf_rankings": all_etf_rankings,
    }

    out_file = out_dir / "result.json"
    with open(out_file, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    # Print summary
    out(f"\nETF 轮动信号 ({end_date}):", style="bold")
    out(f"  Top ETF: {', '.join(f'{c}({ETF_CODES.get(c,c)})' for c in top_etfs)}")
    out(f"  选股: {len(stock_picks)} 只")
    out(f"  输出: {out_dir}/")

    return {"exit_code": 0, **output}


# ══════════════════════════════════════════════════════════════════════
# _cmd_score — Show ETF rankings only
# ══════════════════════════════════════════════════════════════════════

def _cmd_score(args) -> dict[str, Any]:
    """Show current ETF scores and rankings."""
    C = duckdb.connect()
    end_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    start_date = "2026-06-01"
    ec_str = ", ".join(repr(c) for c in ETF_CODES)

    close = C.execute(f"""
        SELECT UPPER(etf_code) AS s, date::DATE AS d, close
        FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet', union_by_name=True)
        WHERE UPPER(etf_code) IN ({ec_str}) AND date >= '{start_date}' AND date <= '{end_date}'
    """).fetchdf()
    C.close()

    if close.empty:
        return {"exit_code": 0, "message": "No ETF data found", "scores": []}

    close_p = close.drop_duplicates(["d", "s"]).pivot(
        index="d", columns="s", values="close"
    ).sort_index().astype(float)

    if len(close_p) < 20:
        return {"exit_code": 0, "message": f"Need >= 20 rows, have {len(close_p)}", "scores": []}

    vol_r = _compute_vol_rank(close_p)
    trnd_r = _compute_trend_r2(close_p)
    score = (vol_r * 0.5 + trnd_r * 0.5).iloc[-1].sort_values(ascending=False)

    out(f"\nETF 轮动排名 ({end_date}):", style="bold")
    out(f"  {'排名':>4} {'代码':<12} {'名称':<12} {'得分':>8}")
    out("  " + "-" * 40)
    scores_list = []
    for i, (code, sc) in enumerate(score.items(), 1):
        name = ETF_CODES.get(code, code)
        out(f"  {i:>4} {code:<12} {name:<12} {sc:>7.3f}")
        scores_list.append({"rank": i, "code": code, "name": name, "score": round(sc, 4)})
    out(f"\n  推荐 ETF (Top-{BETA_TOP_N}): {', '.join(score.head(BETA_TOP_N).index)}", style="green")

    return {"exit_code": 0, "scores": scores_list, "date": end_date}
