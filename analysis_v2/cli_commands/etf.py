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

from analysis_v2.core.console import err, out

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
    "510300.SH": "沪深300",
    "510050.SH": "上证50",
    "510500.SH": "中证500",
    "512100.SH": "中证1000",
    "159915.SZ": "创业板",
    "512880.SH": "证券",
    "512800.SH": "银行",
    "512200.SH": "房地产",
    "512690.SH": "酒",
    "159928.SZ": "消费",
    "512010.SH": "医药",
    "512170.SH": "医疗",
    "512760.SH": "芯片",
    "512480.SH": "半导体",
    "515700.SH": "新能源车",
    "515030.SH": "新能源车2",
    "515050.SH": "通信",
    "159980.SZ": "有色",
    "518880.SH": "黄金",
    "513100.SH": "纳指",
    "513500.SH": "标普500",
    "513050.SH": "中概互联网",
    "513180.SH": "恒生科技",
}

ETF2IND: dict[str, str | list[str]] = {
    "512010.SH": "医药生物",
    "512170.SH": "医药生物",
    "512690.SH": "食品饮料",
    "512760.SH": "电子",
    "512480.SH": "电子",
    "512880.SH": "非银金融",
    "512800.SH": "银行",
    "512200.SH": "房地产",
    "159928.SZ": ["食品饮料", "商贸零售", "家用电器"],
    "515700.SH": "汽车",
    "515030.SH": "汽车",
    "515050.SH": "通信",
    "159980.SZ": "有色金属",
}

CASH_ETFS = {"511010.SH", "511220.SH", "511880.SH"}
BROAD_ETFS = {
    "510300.SH",
    "510050.SH",
    "510500.SH",
    "512100.SH",
    "159915.SZ",
    "588000.SH",
}


def _cmd_backtest(args: argparse.Namespace) -> dict[str, Any]:
    """Run ETF rotation backtest (Beta+Alpha two-layer strategy).

    Delegates to analysis_v2.backtesting.etf_backtest which implements
    the v19 final strategy configuration.

    Strategy config (from v19 conclusion):
      Beta:  vol(50%) + trend-R²(50%), 20d, top-3, monthly rebalance
      Alpha: VPT(20d), ETF→industry→stock bridge, HS300 PIT
      Cost:  comm=0.0005, slip=0.001, stamp_duty=0.0005
    """
    import time as _time
    from analysis_v2.backtesting.etf_backtest import (
        COMM,
        SLIP,
        STAMP_DUTY,
        run_beta_only,
        run_beta_alpha,
        run_alpha_only,
        _compute_metrics,
    )
    from analysis_v2.core.config import TEMP_DIR
    from analysis_v2.core.run_context import get_run_context

    start = args.start or "2020-01-01"
    end = args.end or "2026-06-30"
    mode = args.mode
    t_start = _time.time()

    ctx = get_run_context()
    universe = getattr(args, "universe", "hs300")
    run_id = f"etf_backtest_{mode}_{universe}_{_time.strftime('%Y%m%d_%H%M%S')}"
    out_dir = ctx.output_dir(TEMP_DIR / "research") / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    out(f"\nETF Rotation Backtest ({mode}, universe={universe})", style="bold")
    out(f"  Period: {start} -> {end}")
    out(f"  Cost: comm={COMM} slip={SLIP} stamp={STAMP_DUTY}")
    out(f"  Output: {out_dir}/")
    out(f"  Loading data...")

    # ── Load data ──
    # allowlisted: ETF 历史行情读取（FactorCache 未覆盖 ETF 域，按 etf_code 过滤）
    conn = duckdb.connect()

    # ETF close + volume
    ec_str = ", ".join(repr(c) for c in ETF_CODES)
    etf_close = conn.execute(f"""
        SELECT UPPER(etf_code) s, date::DATE d, close
        FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet', union_by_name=True)
        WHERE UPPER(etf_code) IN ({ec_str}) AND date >= '{start}' AND date <= '{end}'
    """).fetchdf()
    etf_close = (
        etf_close.drop_duplicates(["d", "s"])
        .pivot(index="d", columns="s", values="close")
        .sort_index()
        .astype(float)
    )
    out(f"  ETF close: {etf_close.shape} [{_time.time() - t_start:.0f}s]")

    etf_volume = conn.execute(f"""
        SELECT UPPER(etf_code) s, date::DATE d, volume
        FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet', union_by_name=True)
        WHERE UPPER(etf_code) IN ({ec_str}) AND date >= '{start}' AND date <= '{end}'
    """).fetchdf()
    etf_volume = (
        etf_volume.drop_duplicates(["d", "s"])
        .pivot(index="d", columns="s", values="volume")
        .sort_index()
        .astype(float)
    )

    # Industry → stock mapping
    idf = conn.execute("""
        SELECT DISTINCT UPPER(symbol) s, industry_l1
        FROM read_parquet('data_cache/market_data/meta/industry/**/*.parquet', union_by_name=True)
    """).fetchdf()
    ind_map: dict[str, list[str]] = {}
    for _, r in idf.iterrows():
        ind_map.setdefault(str(r["industry_l1"]), []).append(str(r["s"]))
    out(f"  Industries: {len(ind_map)} [{_time.time() - t_start:.0f}s]")

    # HS300 PIT
    hsn = conn.execute("""
        SELECT date, UPPER(symbol) s
        FROM read_parquet('data_cache/market_data/snapshot/index_components/**/*.parquet', union_by_name=True)
        WHERE index_code = '000300.SH' AND date >= '2019-01-01'
    """).fetchdf()
    hb_pit: dict[str, set[str]] = {}
    for _, r in hsn.iterrows():
        hb_pit.setdefault(str(r["date"])[:10], set()).add(str(r["s"]))

    # W3.1 扩大选股半径：universe=hs300_zz500 时合并 HS300 + ZZ500 PIT
    # universe=all_a 实验性：无 PIT 保护，仅取 latest snapshot 加权覆盖（带 caution）
    universe = getattr(args, "universe", "hs300")
    if universe == "hs300_zz500":
        zz500_pit = _load_index_pit(conn, "000905.SH")
        n_hs300 = len(hb_pit)
        hb_pit = _merge_pit(hb_pit, zz500_pit)
        out(
            f"  Universe: HS300+ZZ500 → {len(hb_pit)} PIT dates "
            f"(HS300 {n_hs300} + ZZ500 {len(zz500_pit)} merged) "
            f"[{_time.time() - t_start:.0f}s]"
        )
    elif universe == "all_a":
        # 全 A 股：latest snapshot of HS300+ZZ500+ZZ1000 = ~1800 + 一些
        # 不做 PIT 保护（estimation），合并 ZZ1000 (000852.SH) PIT
        zz500_pit = _load_index_pit(conn, "000905.SH")
        zz1000_pit = _load_index_pit(conn, "000852.SH")
        n_hs300 = len(hb_pit)
        hb_pit = _merge_pit(hb_pit, zz500_pit, zz1000_pit)
        out(
            f"  Universe: ALL_A → {len(hb_pit)} PIT dates "
            f"(HS300 {n_hs300} + ZZ500 {len(zz500_pit)} + ZZ1000 {len(zz1000_pit)} merged) "
            f"— WARNING: experimental, no survivorship-bias control"
        )
    elif universe.startswith("concept:"):
        # 概念板块：用 concept_member latest snapshot 作为静态 universe，
        # 覆盖 HS300 PIT (alpha layer 仍 ∩ HS300 PIT 才 eligible)
        # — 无板块 PIT 历史 → lookahead bias, 仅乐观估计上界
        concept_code = universe.split(":", 1)[1]
        try:
            cmdf = conn.execute("""
                SELECT concept_code, symbol
                FROM read_parquet('data_cache/market_data/meta/concept_member/concept_member.parquet')
            """).fetchdf()
            cm = cmdf[cmdf["concept_code"] == concept_code]["symbol"].unique().tolist()
            cm = [s.upper() for s in cm]
            out(
                f"  Universe: concept {concept_code} → {len(cm)} members "
                f"(WARNING: no Pit, lookahead bias, 仅乐观估计上界)"
            )
        except Exception as e:
            out(f"  ERROR: failed to load concept_member: {e}")
            return 1
        # 把 PIT 全部时点的成分设为 cm
        # 仅保留 HS300 PIT 日期 (rebalance 口径)，但每个 rebalance date 都用 latest snapshot
        if not hb_pit:
            out("  ERROR: HS300 PIT empty, no rebalance dates")
            return 1
        concept_pit: dict[str, set[str]] = {}
        for d in hb_pit.keys():
            concept_pit[d] = set(cm)
        n_hs300 = len(hb_pit)
        hb_pit = concept_pit
        out(
            f"  Concept PIT: {len(hb_pit)} rebalance dates × {len(cm)} stocks "
            f"(从 HS300 {n_hs300} dates 复用 rebalance 日历)"
        )
    else:
        out(f"  Universe: HS300 only (v19 default) → {len(hb_pit)} PIT dates")
    out(f"  PIT: {len(hb_pit)} dates [{_time.time() - t_start:.0f}s]")

    # Stock close + volume (HS300 universe)
    latest_snap = max(hb_pit.keys())
    universe_syms = sorted(hb_pit[latest_snap])
    scl_list = []
    stock_syms = list(universe_syms)
    for i in range(0, len(stock_syms), 50):
        cs = ",".join(repr(s) for s in stock_syms[i : i + 50])
        scl_list.append(
            conn.execute(f"""
            SELECT UPPER(symbol) s, date::DATE d, close
            FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
            WHERE UPPER(symbol) IN ({cs}) AND date >= '{start}' AND date <= '{end}' AND adjust='none'
        """).fetchdf()
        )
    dfc = pd.concat(scl_list, ignore_index=True)
    stock_close = (
        dfc.drop_duplicates(["d", "s"])
        .pivot(index="d", columns="s", values="close")
        .sort_index()
        .astype(float)
    )
    # 数据完备性过滤：≥250 个有效交易日（v19 默认，避免新上市/IPO 噪声）
    # wide universe 下放宽到 200 日（ZZ500 后上市成分多，250 太严会丢掉一半）
    min_obs = 200 if universe != "hs300" else 250
    gs = [s for s in stock_close.columns if stock_close[s].notna().sum() >= min_obs]
    stock_close = stock_close[gs]
    out(
        f"  Stock close: {stock_close.shape} (universe={universe}, min_obs={min_obs}) [{_time.time() - t_start:.0f}s]"
    )

    svl_list = []
    for i in range(0, len(stock_close.columns), 50):
        cs = ",".join(repr(c) for c in list(stock_close.columns)[i : i + 50])
        svl_list.append(
            conn.execute(f"""
            SELECT UPPER(symbol) s, date::DATE d, volume
            FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
            WHERE UPPER(symbol) IN ({cs}) AND date >= '{start}' AND date <= '{end}' AND adjust='none'
        """).fetchdf()
        )
    dfv = pd.concat(svl_list, ignore_index=True)
    stock_volume = (
        dfv.drop_duplicates(["d", "s"])
        .pivot(index="d", columns="s", values="volume")
        .sort_index()
        .astype(float)
    )
    # 对齐 stock_volume 列到 stock_close（修 pre-existing bug：原代码在自家字面量里
    # 引用尚未构造完的 stock_volume，触发 UnboundLocalError）
    common_cols = [c for c in stock_close.columns if c in stock_volume.columns]
    stock_volume = stock_volume[common_cols]
    out(f"  Stock volume: {stock_volume.shape} [{_time.time() - t_start:.0f}s]")
    conn.close()

    # ── Run backtest ──
    t_bk = _time.time()
    out(f"  Running {mode} backtest...")

    if mode == "beta":
        nav = run_beta_only(etf_close, etf_volume)
    elif mode == "alpha_only":
        nav = run_alpha_only(stock_close, stock_volume, hb_pit)
    else:  # beta_alpha
        nav = run_beta_alpha(
            etf_close,
            etf_volume,
            stock_close,
            stock_volume,
            hb_pit,
            ind_map,
        )

    elapsed = _time.time() - t_bk
    benchmark = (
        etf_close.get("510300.SH", etf_close.iloc[:, 0])
        / etf_close.get("510300.SH", etf_close.iloc[:, 0]).iloc[0]
    )
    metrics = _compute_metrics(nav, benchmark)
    metrics["elapsed_seconds"] = round(elapsed, 1)
    metrics["universe"] = universe
    metrics["n_pit_dates"] = len(hb_pit)
    metrics["n_stocks_loaded"] = int(stock_close.shape[1])

    # ── Save results ──
    # nav 是 pd.Series；to_parquet 在 Series 上不存在（pre-existing bug），转 DataFrame
    nav.to_frame("nav").to_parquet(out_dir / "nav.parquet")
    # 月度收益序列：DSR/PBO 校准脚本（scripts/eval_beta_alpha_v20_credibility.py）
    # 与 v19 历史扫描可比对的输入。resample("ME") 对齐 v19 月末调仓口径。
    nav.resample("ME").last().pct_change().dropna().to_frame("monthly_ret").to_csv(
        out_dir / "monthly_returns.csv"
    )
    (out_dir / "result.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Report
    report = f"""# ETF Rotation Backtest Report

**Mode:** {mode}
**Universe:** {universe} (PIT dates: {len(hb_pit)}, stocks loaded: {stock_close.shape[1]})
**Period:** {start} → {end}
**Run ID:** {run_id}

## Metrics

| Metric | Value |
|:---|---:|
| Annual Return | {metrics["annual_return"] * 100:.2f}% |
| Sharpe Ratio | {metrics["sharpe_ratio"]:.2f} |
| Max Drawdown | {metrics["max_drawdown"] * 100:.2f}% |
| Total Return | {metrics["total_return"] * 100:.2f}% |
| Win Rate | {metrics["win_rate"] * 100:.1f}% |
| Calmar Ratio | {metrics["calmar_ratio"]:.2f} |
| Information Ratio | {metrics["information_ratio"]:.2f} |
| vs HS300 | benchmark |

**Elapsed:** {elapsed:.1f}s

## Configuration

| Parameter | Value |
|:---|---:|
| Beta Window | 20d |
| Alpha Window | 20d |
| Beta Top-N | 3 |
| Alpha Top-N | 5 |
| Commission | {COMM} |
| Slippage | {SLIP} |
| Stamp Duty | {STAMP_DUTY} |
| Rebalance | Monthly (ME) |
| Cash ETF | {CASH_ETF} |
"""
    from analysis_v2.core.md2html import write_md_and_html

    write_md_and_html(out_dir / "report.md", report)

    out(f"  Done in {elapsed:.1f}s", style="green")
    out(f"  Annual Return: {metrics['annual_return'] * 100:.2f}%", style="bold")
    out(
        f"  Sharpe: {metrics['sharpe_ratio']:.2f}  MaxDD: {metrics['max_drawdown'] * 100:.2f}%"
    )
    out(f"  Total Return: {metrics['total_return'] * 100:.2f}%")
    out(f"  Output: {out_dir}/")

    if args.json:
        print(json.dumps(metrics, indent=2))

    return {
        "exit_code": 0,
        "mode": mode,
        "metrics": metrics,
        "output_dir": str(out_dir),
    }


def register(subparsers) -> None:
    """Register 'etf' subcommand."""
    p = subparsers.add_parser("etf", help="ETF 轮动策略（Beta+Alpha）")
    sp = p.add_subparsers(dest="etf_cmd", required=True)

    rp = sp.add_parser("run", help="执行 ETF 轮动 + 个股选择")
    rp.add_argument("--date", type=str, default=None, help="计算日期 (YYYY-MM-DD)")
    rp.add_argument("--output", type=str, default=None, help="输出目录")
    rp.add_argument("--json", action="store_true", help="JSON 输出")

    sp.add_parser("score", help="查看 ETF 轮动得分")

    bp = sp.add_parser("backtest", help="跑 ETF 轮动策略回测（Beta+Alpha 全量）")
    bp.add_argument("--start", type=str, default=None, help="开始日期 (YYYY-MM-DD)")
    bp.add_argument("--end", type=str, default=None, help="结束日期 (YYYY-MM-DD)")
    bp.add_argument(
        "--mode",
        type=str,
        default="beta_alpha",
        choices=["beta", "beta_alpha", "alpha_only"],
        help="回测模式: beta=纯ETF轮动, beta_alpha=全量, alpha_only=纯个股",
    )
    bp.add_argument(
        "--universe",
        type=str,
        default="hs300",
        help=(
            "选股域 (W3.1 扩大选股半径): "
            "hs300=仅沪深300 (v19 默认, 字节级锁住); "
            "hs300_zz500=沪深300+中证500 PIT 合并 (~800 symbols, 实证 Sharpe +17%); "
            "all_a=全 A 股 (~5000 symbols, 实验用, 无 PIT 保护); "
            "concept:CODE=指定概念板块成分股 (e.g. concept:885338.TI, "
            "用 data_cache/market_data/meta/concept_member snapshot, "
            "**无 PIT 历史**, 含 lookahead bias, 仅乐观估计上界)"
        ),
    )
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
            y = vals[i - window : i]
            mask = np.isfinite(y)
            if mask.sum() < 5:
                continue
            yc = y[mask] - y[mask].mean()
            xc = x_idx[i - window : i][mask] - x_idx[i - window : i][mask].mean()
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


def _load_index_pit(
    C: duckdb.DuckDBPyConnection, index_code: str, since: str = "2019-01-01"
) -> dict[str, set[str]]:
    """Load constituent PIT snapshots for any index from snapshot/index_components.

    同 _load_hs300_pit 但参数化 index_code，供 ZZ500 等指数复用。
    HD 数据集 snapshot/index_components 已覆盖 137 个月度 snapshot 2015-01~2026-07，
    含 000300.SH / 000905.SH / 000852.SH / 000906.SH / 000985.SH 五大主流指数。
    """
    snaps = C.execute(f"""
        SELECT date, UPPER(symbol) AS s
        FROM read_parquet('data_cache/market_data/snapshot/index_components/**/*.parquet', union_by_name=True)
        WHERE index_code = '{index_code}' AND date >= '{since}'
    """).fetchdf()
    out: dict[str, set[str]] = {}
    for _, r in snaps.iterrows():
        out.setdefault(str(r["date"])[:10], set()).add(str(r["s"]))
    return out


def _merge_pit(*pits: dict[str, set[str]]) -> dict[str, set[str]]:
    """合并多个 PIT dict，按日期 union 全部成分。

    用于 W3.1 wide universe：HS300 PIT ∪ ZZ500 PIT → 800 symbols。
    """
    merged: dict[str, set[str]] = {}
    for pit in pits:
        for d, syms in pit.items():
            merged.setdefault(d, set()).update(syms)
    return merged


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
    all_dfs = []
    for i in range(0, len(symbols), chunk_size):
        chunk = symbols[i : i + chunk_size]
        cs = ", ".join(repr(s) for s in chunk)
        df = C.execute(f"""
            SELECT UPPER(symbol) AS s, date::DATE AS d, close, volume, high, low
            FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
            WHERE UPPER(symbol) IN ({cs}) AND date >= '{start}' AND date <= '{end}' AND adjust='none'
        """).fetchdf()
        if len(df) > 0:
            all_dfs.append(df)
    if not all_dfs:
        return {
            "close": pd.DataFrame(),
            "volume": pd.DataFrame(),
            "high": pd.DataFrame(),
            "low": pd.DataFrame(),
        }
    raw = pd.concat(all_dfs, ignore_index=True)
    panels = {}
    for col in ["close", "volume", "high", "low"]:
        sub = (
            raw[["d", "s", col]]
            .drop_duplicates(["d", "s"])
            .pivot(index="d", columns="s", values=col)
            .sort_index()
            .astype(float)
        )
        panels[col] = sub
    panels["volume"] = panels["volume"].fillna(0)
    panels["high"] = panels["high"].ffill().bfill()
    panels["low"] = panels["low"].ffill().bfill()
    return panels


# ══════════════════════════════════════════════════════════════════════
# _cmd_run — Full ETF+Alpha daily signal
# ══════════════════════════════════════════════════════════════════════


def _cmd_run(args) -> dict[str, Any]:
    """Execute full ETF rotation + stock selection for a given date."""
    end_date = args.date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    start_date = pd.Timestamp(end_date) - pd.Timedelta(days=365)
    start_date = start_date.strftime("%Y-%m-%d")
    ctx = get_run_context()
    out_dir = Path(args.output) if args.output else TEMP_ETF_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    # allowlisted: ETF 历史行情读取（FactorCache 未覆盖 ETF 域）
    C = duckdb.connect()

    # 1. Load ETF close data
    ec_str = ", ".join(repr(c) for c in ETF_CODES)
    etf_close = C.execute(f"""
        SELECT UPPER(etf_code) AS s, date::DATE AS d, close
        FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet', union_by_name=True)
        WHERE UPPER(etf_code) IN ({ec_str}) AND date >= '{start_date}' AND date <= '{end_date}'
    """).fetchdf()
    etf_close_p = (
        etf_close.drop_duplicates(["d", "s"])
        .pivot(index="d", columns="s", values="close")
        .sort_index()
        .astype(float)
    )

    if len(etf_close_p) < 20:
        C.close()
        return {
            "exit_code": 1,
            "error": f"Not enough ETF data: {len(etf_close_p)} rows < 20",
        }

    # 2. Compute Beta scores (vol+trnd)
    vol_r = _compute_vol_rank(etf_close_p, BETA_WINDOW)
    trnd_r = _compute_trend_r2(etf_close_p, BETA_WINDOW)
    beta_score = vol_r * 0.5 + trnd_r * 0.5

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
    good = [s for s in stock_close.columns if stock_close[s].notna().sum() >= 60]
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
            ind_stocks = [
                s for s in ind_stocks if s in pit_members and s in latest_vpt.index
            ]
            top_inds = (
                latest_vpt[ind_stocks].sort_values(ascending=False).head(ALPHA_TOP_N)
            )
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

    top_etf_info = [
        {
            "code": c,
            "name": ETF_CODES.get(c, c),
            "beta_score": round(latest_scores[c], 4),
        }
        for c in top_etfs
    ]
    all_etf_rankings = [
        {
            "rank": i + 1,
            "code": c,
            "name": ETF_CODES.get(c, c),
            "beta_score": round(s, 4),
        }
        for i, (c, s) in enumerate(latest_scores.items())
    ]

    output = {
        "date": end_date,
        "etf_top3": top_etf_info,
        "stock_picks": stock_picks[:25],  # top 25 to keep output reasonable
        "num_stocks_picked": len(stock_picks),
        "all_etf_rankings": all_etf_rankings,
    }

    out_file = out_dir / "result.json"
    with open(out_file, "w") as f:
        json.dump(
            output,
            f,
            indent=2,
            ensure_ascii=False,
            default=lambda x: float(x) if hasattr(x, "item") else str(x),
        )

    # Print summary
    out(f"\nETF 轮动信号 ({end_date}):", style="bold")
    out(f"  Top ETF: {', '.join(f'{c}({ETF_CODES.get(c, c)})' for c in top_etfs)}")
    out(f"  选股: {len(stock_picks)} 只")
    out(f"  输出: {out_dir}/")

    return {"exit_code": 0, **output}


# ══════════════════════════════════════════════════════════════════════
# _cmd_score — Show ETF rankings only
# ══════════════════════════════════════════════════════════════════════


def _cmd_score(args) -> dict[str, Any]:
    """Show current ETF scores and rankings."""
    # allowlisted: ETF 历史行情读取（FactorCache 未覆盖 ETF 域）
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

    close_p = (
        close.drop_duplicates(["d", "s"])
        .pivot(index="d", columns="s", values="close")
        .sort_index()
        .astype(float)
    )

    if len(close_p) < 20:
        return {
            "exit_code": 0,
            "message": f"Need >= 20 rows, have {len(close_p)}",
            "scores": [],
        }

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
        scores_list.append(
            {"rank": i, "code": code, "name": name, "score": round(sc, 4)}
        )
    out(
        f"\n  推荐 ETF (Top-{BETA_TOP_N}): {', '.join(score.head(BETA_TOP_N).index)}",
        style="green",
    )

    return {"exit_code": 0, "scores": scores_list, "date": end_date}
