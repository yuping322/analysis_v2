"""W3.1 验证：扩大选股半径 vs v19 baseline (HS300 only)。

假设（来自方案 §0.5）：alpha 层在被选中行业内的 top-5 选股空间太窄，
弱信号（质量/价值）没区分空间。如果扩到 HS300+ZZ500，选股 N 从 5 提高
到 ~10，alpha 信号有更多发挥空间，Sharpe 可能上升。

执行：
  baseline_HS300     = v19 (alpha=vpt20, universe=HS300 PIT)
  wide_HS300_ZZ500   = alpha=vpt20, universe=HS300+ZZ500 PIT

  实际 PIT 数据只有 HS300，所以这里用ZZ500的近似（latest_snapshot ZZ500成分）
+ 历史回填（早期可能 ST/退市 noise，但量级足够看趋势）。
"""

from __future__ import annotations

import argparse
import json
import time

import duckdb
import numpy as np
import pandas as pd

from analysis_v2.backtesting.etf_backtest import (
    _compute_metrics,
    run_beta_alpha,
)
from analysis_v2.cli_commands.etf import (
    ETF_CODES,
    _load_hs300_pit,
    _load_industry_map,
)
from analysis_v2.core.config import TEMP_BACKTEST_DIR
from analysis_v2.core.run_context import init_run_context


def _get_zz500_pit(conn) -> dict[str, set[str]]:
    """加载中证500成分PIT。snapshot/index_components 是真 PIT 表，137 个月度
    snapshot 覆盖 2015-01 ~ 2026-07（远比 index_weight 的 14 个 dates 全）。

    与 _load_hs300_pit 同源（同个 parquet 目录），只是 index_code 改 000905.SH。
    """
    try:
        df = conn.execute("""
            SELECT date, UPPER(symbol) s
            FROM read_parquet('data_cache/market_data/snapshot/index_components/**/*.parquet',
                              union_by_name=true)
            WHERE index_code = '000905.SH' AND date >= '2019-01-01'
        """).fetchdf()
        if df.empty:
            return {}
        pit: dict[str, set[str]] = {}
        for _, r in df.iterrows():
            pit.setdefault(str(r["date"])[:10], set()).add(str(r["s"]))
        return pit
    except Exception:
        return {}


def _load_zz500_snapshot_fallback(conn) -> set[str]:
    """PIT 没的话，至少拿到 latest snapshot 给 baseline 试。

    tushare/akshare 各有 index_weight 接口可以从 conn 拉。
    这里只填 latest snapshot 然后回填所有日期。
    """
    try:
        df = conn.execute("""
            SELECT DISTINCT UPPER(symbol) s
            FROM read_parquet('data_cache/market_data/daily/index_weight/**/*.parquet',
                              union_by_name=true, hive_partitioning=true)
            WHERE UPPER(index_code) IN ('000905.SH', 'CSI500', 'ZZ500')
        """).fetchdf()
        return set(df["s"].dropna().tolist()) if not df.empty else set()
    except Exception:
        return set()


def _load_stock_close(conn, symbols, start, end):
    """加载股票 close + volume，分片查避免 SQL 过长。"""
    sl_close, sl_vol = [], []
    for i in range(0, len(symbols), 50):
        chunk = list(symbols)[i : i + 50]
        cs = ",".join(repr(s) for s in chunk)
        df = conn.execute(f"""
            SELECT UPPER(symbol) s, date::DATE d, close, volume
            FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet',
                              union_by_name=true, hive_partitioning=true)
            WHERE UPPER(symbol) IN ({cs}) AND date >= '{start}' AND date <= '{end}'
              AND adjust='none'
        """).fetchdf()
        if not df.empty:
            sl_close.append(df.drop(columns=["volume"]))
            sl_vol.append(df.drop(columns=["close"]))
    if not sl_close:
        return pd.DataFrame(), pd.DataFrame()
    close_df = pd.concat(sl_close, ignore_index=True)
    vol_df = pd.concat(sl_vol, ignore_index=True)
    close = (
        close_df.drop_duplicates(["d", "s"])
        .pivot(index="d", columns="s", values="close")
        .sort_index()
        .astype(float)
    )
    vol = (
        vol_df.drop_duplicates(["d", "s"])
        .pivot(index="d", columns="s", values="volume")
        .sort_index()
        .astype(float)
    )
    return close, vol


def main(start="2020-01-01", end="2026-06-30"):
    ctx = init_run_context(domain="backtest", command="w31-wide-universe")
    out = ctx.output_dir(TEMP_BACKTEST_DIR)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[w31] {start} → {end}")

    # ── A. baseline: HS300 only ──
    conn = duckdb.connect()
    ec_str = ",".join(repr(c) for c in ETF_CODES)
    etf_close_df = conn.execute(f"""
        SELECT UPPER(etf_code) s, date::DATE d, close, volume
        FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet',
                          union_by_name=true, hive_partitioning=true)
        WHERE UPPER(etf_code) IN ({ec_str}) AND date >= '{start}' AND date <= '{end}'
    """).fetchdf()
    etf_close = (
        etf_close_df.drop_duplicates(["d", "s"])
        .pivot(index="d", columns="s", values="close")
        .sort_index()
        .astype(float)
    )
    etf_volume = (
        etf_close_df.drop_duplicates(["d", "s"])
        .drop(columns=["close"])
        .pivot(index="d", columns="s", values="volume")
        .sort_index()
        .astype(float)
        if "volume" in etf_close_df.columns
        else etf_close * 1000
    )
    if "511880.SH" not in etf_close.columns:
        etf_close["511880.SH"] = np.nan
    if "511880.SH" not in etf_volume.columns:
        etf_volume["511880.SH"] = np.nan

    hb_pit_hs300 = _load_hs300_pit(conn)
    ind_map = _load_industry_map(conn)

    latest = max(hb_pit_hs300.keys())
    hs300_set = sorted(hb_pit_hs300[latest])
    stock_close_300, stock_vol_300 = _load_stock_close(conn, hs300_set, start, end)
    print(
        f"[w31] HS300 stocks loaded: {stock_close_300.shape}, PIT snapshots: {len(hb_pit_hs300)} [{time.time() - t0:.0f}s]"
    )

    nav_hs300 = run_beta_alpha(
        etf_close,
        etf_volume,
        stock_close_300,
        stock_vol_300,
        hb_pit_hs300,
        ind_map,
    )
    pd.DataFrame({"nav": nav_hs300}).to_parquet(out / "nav_baseline_hs300.parquet")
    m_300 = _compute_metrics(nav_hs300)
    print(
        f"[w31] baseline HS300: Sharpe={m_300['sharpe_ratio']:.4f}, "
        f"AnnRet={m_300['annual_return']:.4f}, MaxDD={m_300['max_drawdown']:.4f} "
        f"[{time.time() - t0:.0f}s]"
    )

    # ── B. wide: HS300 + ZZ500 PIT ──
    zz500_pit = _get_zz500_pit(conn)
    if not zz500_pit:
        print(
            "[w31] WARNING: ZZ500 PIT unavailable in index_weight; "
            "using latest snapshot fallback (will over-include delisted, but "
            "mainline trend observable)"
        )
        zz500_latest = _load_zz500_snapshot_fallback(conn)
        if not zz500_latest:
            print(
                "[w31] FAILED: ZZ500 snapshot also empty; aborting wide universe test"
            )
            return
        # 把 latest snapshot backfill 到所有 HS300 PIT snapshot 日期
        zz500_pit = {d: set(zz500_latest) for d in hb_pit_hs300.keys()}
        print(
            f"[w31] using ZZ500 snapshot fallback: {len(zz500_latest)} symbols backfilled"
        )
    else:
        print(f"[w31] ZZ500 PIT snapshots: {len(zz500_pit)}")

    # 合并 PIT：每个日期 = HS300 PIT ∪ ZZ500 PIT
    all_dates = set(hb_pit_hs300.keys()) | set(zz500_pit.keys())
    merged_pit = {
        d: hb_pit_hs300.get(d, set()) | zz500_pit.get(d, set()) for d in all_dates
    }
    latest_wide = max(merged_pit.keys())
    wide_symbols = sorted(merged_pit[latest_wide])
    print(
        f"[w31] wide universe @ {latest_wide}: {len(wide_symbols)} symbols, "
        f"PIT snapshots: {len(merged_pit)}"
    )
    stock_close_wide, stock_vol_wide = _load_stock_close(conn, wide_symbols, start, end)
    print(f"[w31] wide stock_close: {stock_close_wide.shape} [{time.time() - t0:.0f}s]")

    nav_wide = run_beta_alpha(
        etf_close,
        etf_volume,
        stock_close_wide,
        stock_vol_wide,
        merged_pit,
        ind_map,
    )
    pd.DataFrame({"nav": nav_wide}).to_parquet(out / "nav_wide_hs300_zz500.parquet")
    m_wide = _compute_metrics(nav_wide)
    print(
        f"[w31] wide HS300+ZZ500: Sharpe={m_wide['sharpe_ratio']:.4f}, "
        f"AnnRet={m_wide['annual_return']:.4f}, MaxDD={m_wide['max_drawdown']:.4f} "
        f"[{time.time() - t0:.0f}s]"
    )

    # ── C. wide + alpha_top_n=10 (扩 top-N) ──
    nav_wide_top10 = run_beta_alpha(
        etf_close,
        etf_volume,
        stock_close_wide,
        stock_vol_wide,
        merged_pit,
        ind_map,
        alpha_top_n=10,
        broad_top_n=40,
    )
    pd.DataFrame({"nav": nav_wide_top10}).to_parquet(out / "nav_wide_top10.parquet")
    m_top10 = _compute_metrics(nav_wide_top10)
    print(
        f"[w31] wide + top10/broad40: Sharpe={m_top10['sharpe_ratio']:.4f}, "
        f"AnnRet={m_top10['annual_return']:.4f}, MaxDD={m_top10['max_drawdown']:.4f} "
        f"[{time.time() - t0:.0f}s]"
    )

    print("\n=== Summary ===")
    print(f"{'Config':<32} {'Sharpe':>8} {'AnnRet':>8} {'MaxDD':>8}")
    print(
        f"{'baseline HS300':<32} {m_300['sharpe_ratio']:>8.4f} {m_300['annual_return']:>8.4f} {m_300['max_drawdown']:>8.4f}"
    )
    print(
        f"{'wide HS300+ZZ500':<32} {m_wide['sharpe_ratio']:>8.4f} {m_wide['annual_return']:>8.4f} {m_wide['max_drawdown']:>8.4f}"
    )
    print(
        f"{'wide + top10/broad40':<32} {m_top10['sharpe_ratio']:>8.4f} {m_top10['annual_return']:>8.4f} {m_top10['max_drawdown']:>8.4f}"
    )

    summary = {
        "start": start,
        "end": end,
        "zz500_pit_used": bool(zz500_pit),
        "wide_universe_size": len(wide_symbols),
        "results": {
            "baseline_HS300": m_300,
            "wide_HS300_ZZ500": m_wide,
            "wide_HS300_ZZ500_top10": m_top10,
        },
    }
    (out / "w31_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n[w31] output_dir={out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2020-01-01")
    p.add_argument("--end", default="2026-06-30")
    args = p.parse_args()
    main(args.start, args.end)
