"""金仓系列严谨化验证：PIT 重建 + OOS + 多 alpha 信号

按用户指示对前期 batch 跑出的 best 9 个金仓/大盘/高价 股板块做严谨化：

1. PIT 重建（reverse survivorship）
   - 每月末按 circulating_market_cap 取 top-N → cs_top{N}
   - cs_top30 / 50 / 100 / 200 / 500 proxy 对应同花顺金仓30/50/100/200/中盘
   - cs_top500: cs_top200~top700 区间 = 中盘 proxy
   - cs_top800: 大盘股 proxy
   - cs_top50: 超大盘 proxy
   - 所有股票 circ_mv 是当日实时知道 → 严格 PIT, 无 lookahead bias

2. 多 alpha 信号
   - vpt20    : baseline, v19 default
   - rev20d   : 20d 反转 (-1 * 20d return)
   - mom60d   : 60d 动量
   - pv_comp  : 价量复合 (vpt20 × sign(mom20) × mom20)
   - equal    : 1.0 (纯 universe effect 测试, alpha 中性)

3. OOS 拆分
   - IS  : 2020-01-01 ~ 2023-12-31 (4 年)
   - OOS : 2024-01-01 ~ 2026-06-30 (2.5 年)

4. 对照矩阵
   - universe: hs300 / hs300_zz500 / cs_top50 / cs_top100 / cs_top200 / cs_top500
   - alpha  : vpt20 / rev20d / mom60d / pv_comp / equal
   - period : full / IS / OOS
   = 6 × 5 × 3 = 90 cells

5. alpha 注入路径
   - 替换 run_beta_alpha 内的 alpha_scores = _compute_vpt20(...) 这一行
   - 这里改为接受外部 alpha_scores DataFrame, 复用一个 monkey-patch 的 wrapper

输出：
  data_cache/temp/research/jincang_strict_<run_id>/
    results.csv     # 长表 90 行 × (universe, alpha, period, sharpe, ann_ret, max_dd, n_rebal)
    pivot_sharpe.csv
    pivot_annret.csv
    pivot_maxdd.csv
    report.md
    manifest.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from analysis_v2.backtesting.etf_backtest import (
    ALPHA_TOP_N,
    BROAD_TOP_N,
    _compute_metrics,
    run_beta_alpha,
)
from analysis_v2.cli_commands.etf import (
    ETF_CODES,
    _load_hs300_pit,
    _load_index_pit,
    _load_industry_map,
    _merge_pit,
)
from analysis_v2.core.config import TEMP_DIR
from analysis_v2.core.run_context import init_run_context

# ── PIT 重建 ───────────────────────────────────────────────────────────


def build_mktcap_pit(
    conn,
    start: str,
    end: str,
    top_n: int,
    bottom_n: int | None = None,
    min_coverage: int = 1000,
) -> dict[str, set[str]]:
    """按 circulating_market_cap 严格 PIT 重建月度 universe.

    每月取当月**数据最全的一天**（n symbols >= min_coverage），按当日 circ_mv desc 取:
      - top_n 取 top N
      - 若设置 bottom_n，则取区间 [top_n+1, top_n+bottom_n]

    某些月份 stock_valuation 数据稀疏（partial backfill），要求 n >= min_coverage
    才认为是合法月末。否则把该月跳过，由前一合法月份 carry forward。

    Returns:
        dict {date_str: set[symbol]}，date_str 为该月用作 snapshot 的日期.
    """
    df = conn.execute(f"""
        SELECT date::DATE d, UPPER(symbol) s, circulating_market_cap cmv
        FROM read_parquet('data_cache/market_data/daily/stock_valuation/**/*.parquet',
                          union_by_name=true, hive_partitioning=true)
        WHERE date::DATE >= '{start}' AND date::DATE <= '{end}'
          AND circulating_market_cap IS NOT NULL
          AND circulating_market_cap > 0
    """).fetchdf()
    if df.empty:
        return {}
    df["d"] = pd.to_datetime(df["d"]).dt.date.astype(str)
    cnt_by_d = df.groupby("d")["s"].nunique()
    valid_dates = set(cnt_by_d[cnt_by_d >= min_coverage].index)
    df = df[df["d"].isin(valid_dates)].copy()
    if df.empty:
        return {}
    df["ym"] = df["d"].str[:7]
    # 每月取当月最大日期（不一定是月末，但数据完整）
    last_dates = df.groupby("ym")["d"].max().to_dict()
    month_end_dates = set(last_dates.values())
    df_mend = df[df["d"].isin(month_end_dates)].copy()
    df_mend = df_mend.sort_values(["d", "cmv"], ascending=[True, False])
    pit: dict[str, set[str]] = {}
    for d, g in df_mend.groupby("d"):
        if bottom_n is None:
            picks = g.head(top_n)["s"].tolist()
        else:
            picks = g.iloc[top_n : top_n + bottom_n]["s"].tolist()
        pit[str(d)] = set(picks)
    return pit


# ── 多 alpha 信号 ─────────────────────────────────────────────────────


def alpha_vpt20(stock_close, stock_volume):
    """v19 baseline alpha: VPT(20d) cross-sectional ranked."""
    pct_chg = stock_close.pct_change().fillna(0)
    vpt = (pct_chg * stock_volume).rolling(20).sum() / (
        stock_volume.rolling(20).sum().replace(0, np.nan)
    )
    return vpt.rank(axis=1, pct=True).fillna(0.5)


def alpha_rev20d(stock_close, stock_volume):
    """20d 反转: -return_20d, cross-sectional ranked."""
    return (-stock_close.pct_change(20)).rank(axis=1, pct=True).fillna(0.5)


def alpha_mom60d(stock_close, stock_volume):
    """60d 动量: return_60d, cross-sectional ranked."""
    return stock_close.pct_change(60).rank(axis=1, pct=True).fillna(0.5)


def alpha_pv_comp(stock_close, stock_volume):
    """价量复合: vpt20 × sign(mom20) × |mom20|, cross-sectional ranked."""
    vpt = alpha_vpt20(stock_close, stock_volume)
    mom20 = stock_close.pct_change(20)
    raw = vpt * np.sign(mom20) * mom20.abs()
    return raw.rank(axis=1, pct=True).fillna(0.5)


def alpha_equal(stock_close, stock_volume):
    """不动 alpha (1.0)，纯测 universe effect."""
    return pd.DataFrame(
        0.5, index=stock_close.index, columns=stock_close.columns, dtype=float
    )


ALPHA_FUNCS = {
    "vpt20": alpha_vpt20,
    "rev20d": alpha_rev20d,
    "mom60d": alpha_mom60d,
    "pv_comp": alpha_pv_comp,
    "equal": alpha_equal,
}


# ── 注入 alpha 到 run_beta_alpha ──────────────────────────────────────


def run_beta_alpha_with_alpha(
    etf_close,
    etf_volume,
    stock_close,
    stock_volume,
    hb_pit,
    ind_map,
    alpha_scores,
    alpha_top_n=ALPHA_TOP_N,
    broad_top_n=BROAD_TOP_N,
):
    """与 run_beta_alpha 同样, 但接受外部 alpha_scores (date × symbol DataFrame)."""
    import analysis_v2.backtesting.etf_backtest as eb

    orig_compute_vpt20 = eb._compute_vpt20

    def fake_compute_vpt20(stock_close, stock_volume):
        return alpha_scores

    try:
        eb._compute_vpt20 = fake_compute_vpt20
        nav = run_beta_alpha(
            etf_close,
            etf_volume,
            stock_close,
            stock_volume,
            hb_pit,
            ind_map,
            alpha_top_n=alpha_top_n,
            broad_top_n=broad_top_n,
        )
    finally:
        eb._compute_vpt20 = orig_compute_vpt20
    return nav


# ── 数据加载 ──────────────────────────────────────────────────────────


def load_etf_close(conn, start, end):
    ec_str = ", ".join(repr(c) for c in ETF_CODES)
    df = conn.execute(f"""
        SELECT UPPER(etf_code) s, date::DATE d, close, volume
        FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet',
                          union_by_name=true, hive_partitioning=true)
        WHERE UPPER(etf_code) IN ({ec_str}) AND date >= '{start}' AND date <= '{end}'
    """).fetchdf()
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()
    close = (
        df.drop(columns=["volume"])
        .drop_duplicates(["d", "s"])
        .pivot(index="d", columns="s", values="close")
        .sort_index()
        .astype(float)
    )
    vol = (
        df.drop(columns=["close"])
        .drop_duplicates(["d", "s"])
        .pivot(index="d", columns="s", values="volume")
        .sort_index()
        .astype(float)
    )
    if "511880.SH" not in close.columns:
        close["511880.SH"] = np.nan
    if "511880.SH" not in vol.columns:
        vol["511880.SH"] = np.nan
    return close, vol


def load_stock_ohlcv(conn, symbols, start, end, min_obs=150):
    """加载 stock close + volume, OHLC 在 vpt20 alpha 内需要"""
    syms = sorted(set(s for s in symbols if isinstance(s, str)))
    sl = []
    for i in range(0, len(syms), 200):
        chunk = syms[i : i + 200]
        cs = ",".join(repr(s) for s in chunk)
        df = conn.execute(f"""
            SELECT UPPER(symbol) s, date::DATE d, open, high, low, close, volume
            FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet',
                              union_by_name=true, hive_partitioning=true)
            WHERE UPPER(symbol) IN ({cs}) AND date >= '{start}' AND date <= '{end}'
              AND adjust='none'
        """).fetchdf()
        if not df.empty:
            sl.append(df)
    if not sl:
        return pd.DataFrame()
    df = pd.concat(sl, ignore_index=True)
    df = df.drop_duplicates(["d", "s"])
    # multi-index pivot for OHLCV
    df["d"] = pd.to_datetime(df["d"])
    df = df.set_index(["d", "s"])
    panel = df.unstack("s")  # columns: MultiIndex (field, symbol)
    panel = panel.sort_index()
    # 过滤 min_obs
    cnt = panel["close"].notna().sum()
    valid = [s for s in panel["close"].columns if cnt[s] >= min_obs]
    return panel.loc[:, (slice(None), valid)]


def panel_to_close_volume(panel):
    close = panel["close"].copy()
    volume = panel["volume"].copy()
    # align columns & index
    return close, volume


# ── Universe naming ────────────────────────────────────────────────────

UNIVERSE_DEFS = [
    # (universe_name, kind, parameter)
    ("hs300", "index", "000300.SH"),
    ("hs300_zz500", "merged", ["000300.SH", "000905.SH"]),
    ("cs_top30", "mktcap", (30, None)),
    ("cs_top50", "mktcap", (50, None)),
    ("cs_top100", "mktcap", (100, None)),
    ("cs_top200", "mktcap", (200, None)),
    ("cs_top500", "mktcap", (500, None)),
]


# ── Main ──────────────────────────────────────────────────────────────


def main(start="2020-01-01", end="2026-06-30"):
    ctx = init_run_context(domain="research", command="jincang-strict")
    out_dir = ctx.output_dir(TEMP_DIR / "research")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[jincang] {start} → {end}")
    print(f"[jincang] out_dir={out_dir}")

    conn = duckdb.connect()
    etf_close, etf_volume = load_etf_close(conn, start, end)
    print(f"[jincang] etf_close={etf_close.shape} [{time.time() - t0:.0f}s]")

    ind_map = _load_industry_map(conn)
    hs300_pit_full = _load_hs300_pit(conn)
    print(f"[jincang] HS300 PIT: {len(hs300_pit_full)} dates [{time.time() - t0:.0f}s]")

    # 7 个 universe 的 PIT 各自构建
    universes: dict[str, dict[str, set[str]]] = {}
    universes["hs300"] = hs300_pit_full
    zz500_pit_full = _load_index_pit(conn, "000905.SH")
    if zz500_pit_full:
        universes["hs300_zz500"] = _merge_pit(hs300_pit_full, zz500_pit_full)
        print(
            f"[jincang] hs300_zz500 PIT: {len(universes['hs300_zz500'])} dates [{time.time() - t0:.0f}s]"
        )
    else:
        print("[jincang] WARN: ZZ500 PIT empty, fallback hs300_zz500=hs300")

    # cs_topN 用 build_mktcap_pit 重建
    pit_data_start = "2019-06-01"  # 拿点 lookback 给 alpha 信号
    for name, k, p in UNIVERSE_DEFS:
        if k != "mktcap":
            continue
        top_n, bottom_n = p
        un = build_mktcap_pit(conn, pit_data_start, end, top_n, bottom_n)
        universes[name] = un
        latest = max(un.keys()) if un else "n/a"
        n = len(un.get(latest, set()))
        print(
            f"[jincang] {name} PIT: {len(un)} dates, latest {latest}={n} stocks [{time.time() - t0:.0f}s]"
        )

    # 加载所有意向 universe 里的 symbol 的 OHLCV
    all_syms: set[str] = set()
    for u in universes.values():
        for s in u.values():
            all_syms.update(s)
    print(f"[jincang] union of symbols: {len(all_syms)}")
    panel = load_stock_ohlcv(conn, list(all_syms), pit_data_start, end, min_obs=120)
    print(f"[jincang] OHLCV panel={panel.shape} [{time.time() - t0:.0f}s]")
    conn.close()

    stock_close, stock_volume = panel_to_close_volume(panel)
    print(
        f"[jincang] stock_close={stock_close.shape}, stock_volume={stock_volume.shape}"
    )

    # Pre-compute alpha scores once
    print("[jincang] computing 5 alpha signals ...")
    alpha_scores_d: dict[str, pd.DataFrame] = {}
    for aname, fn in ALPHA_FUNCS.items():
        t1 = time.time()
        try:
            sc = fn(stock_close, stock_volume)
            sc = sc.reindex(columns=stock_close.columns, index=stock_close.index)
            alpha_scores_d[aname] = sc
            print(
                f"  {aname}: shape={sc.shape}, finite cells={int(np.isfinite(sc.values).sum())} [{time.time() - t1:.0f}s]"
            )
        except Exception as e:
            print(f"  {aname}: FAILED: {e}")
            alpha_scores_d[aname] = None

    # ── 跑所有 cell ──
    def slice_pit(
        pit: dict[str, set[str]], start: str, end: str
    ) -> dict[str, set[str]]:
        return {d: s for d, s in pit.items() if start <= d <= end}

    rows = []
    total = len(universes) * len(ALPHA_FUNCS) * 3
    cnt = 0
    for uname, u_pit in universes.items():
        # 取该 universe 实际需要的 stock 列
        all_u_syms = set().union(*u_pit.values())
        u_cols = [s for s in stock_close.columns if s in all_u_syms]
        print(
            f"\n[jincang] universe={uname} (PIT dates={len(u_pit)}, symbols={len(all_u_syms)}, cols_in_panel={len(u_cols)})"
        )
        if not u_cols:
            print("  SKIP: no overlapping columns")
            continue

        for aname, asc in alpha_scores_d.items():
            if asc is None:
                continue
            for pname, p_start, p_end in [
                ("full", start, end),
                ("IS", "2020-01-01", "2023-12-31"),
                ("OOS", "2024-01-01", "2026-06-30"),
            ]:
                cnt += 1
                t1 = time.time()
                # etf mask on etf index
                e_mask = (etf_close.index >= pd.Timestamp(p_start)) & (
                    etf_close.index <= pd.Timestamp(p_end)
                )
                # stock mask on stock_close index (may be wider due to lookback)
                s_mask = (stock_close.index >= pd.Timestamp(p_start)) & (
                    stock_close.index <= pd.Timestamp(p_end)
                )
                ec_p = etf_close.loc[e_mask]
                ev_p = etf_volume.loc[e_mask]
                sc_p = stock_close.loc[s_mask, u_cols]
                sv_p = stock_volume.loc[s_mask, u_cols]
                pit_p = slice_pit(u_pit, "2019-06-01", p_end)
                # filter pit_p by date >= p_start
                pit_p = {d: s for d, s in pit_p.items() if d >= p_start}
                asc_p = asc.loc[s_mask, u_cols]

                if not pit_p or ec_p.shape[0] < 60:
                    rows.append(
                        {
                            "universe": uname,
                            "alpha": aname,
                            "period": pname,
                            "sharpe": np.nan,
                            "ann_ret": np.nan,
                            "max_dd": np.nan,
                            "n_dates": int(ec_p.shape[0]),
                            "n_pit": len(pit_p),
                            "error": "too short",
                        }
                    )
                    print(f"  [{cnt}/{total}] {uname}+{aname}+{pname}: SKIP")
                    continue

                try:
                    nav = run_beta_alpha_with_alpha(
                        ec_p,
                        ev_p,
                        sc_p,
                        sv_p,
                        pit_p,
                        ind_map,
                        asc_p,
                    )
                    m = _compute_metrics(nav)
                    rows.append(
                        {
                            "universe": uname,
                            "alpha": aname,
                            "period": pname,
                            "sharpe": m["sharpe_ratio"],
                            "ann_ret": m["annual_return"],
                            "max_dd": m["max_drawdown"],
                            "n_dates": int(ec_p.shape[0]),
                            "n_pit": len(pit_p),
                            "error": "",
                        }
                    )
                    print(
                        f"  [{cnt}/{total}] {uname}+{aname}+{pname}: "
                        f"Sh={m['sharpe_ratio']:.3f} Ret={m['annual_return']:.3f} "
                        f"DD={m['max_drawdown']:.3f} [{time.time() - t1:.0f}s]"
                    )
                except Exception as e:
                    rows.append(
                        {
                            "universe": uname,
                            "alpha": aname,
                            "period": pname,
                            "sharpe": np.nan,
                            "ann_ret": np.nan,
                            "max_dd": np.nan,
                            "n_dates": int(ec_p.shape[0]),
                            "n_pit": len(pit_p),
                            "error": str(e)[:80],
                        }
                    )
                    print(
                        f"  [{cnt}/{total}] {uname}+{aname}+{pname}: ERR {type(e).__name__}: {str(e)[:60]}"
                    )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "results.csv", index=False)
    print(
        f"\n[jincang] wrote results.csv shape={df.shape}, total time={time.time() - t0:.0f}s"
    )

    # Pivots
    for metric, fname in [
        ("sharpe", "pivot_sharpe.csv"),
        ("ann_ret", "pivot_annret.csv"),
        ("max_dd", "pivot_maxdd.csv"),
    ]:
        # pivot: rows=(universe, alpha), cols=period
        pv = df.pivot_table(
            index=["universe", "alpha"],
            columns="period",
            values=metric,
            aggfunc="first",
        )
        pv = pv.reindex(columns=["full", "IS", "OOS"])
        pv.to_csv(out_dir / fname)
        print(f"[jincang] wrote {fname}")

    # ── Report ──
    write_report(df, out_dir)
    print(f"[jincang] out_dir={out_dir}, total time={time.time() - t0:.0f}s")


def write_report(df: pd.DataFrame, out_dir: Path):
    # baselines (full period, vpt20)
    bl_hs300 = df[
        (df.universe == "hs300") & (df.alpha == "vpt20") & (df.period == "full")
    ]
    bl_wide = df[
        (df.universe == "hs300_zz500") & (df.alpha == "vpt20") & (df.period == "full")
    ]
    bl_hs300 = bl_hs300.iloc[0].to_dict() if not bl_hs300.empty else {}
    bl_wide = bl_wide.iloc[0].to_dict() if not bl_wide.empty else {}

    # best by OOS sharpe
    oos = df[df.period == "OOS"].dropna(subset=["sharpe"])
    best_oos = oos.sort_values("sharpe", ascending=False).head(10)
    oos_neg = oos.sort_values("sharpe").head(5)

    is_df = df[df.period == "IS"].dropna(subset=["sharpe"])
    best_is = is_df.sort_values("sharpe", ascending=False).head(10)

    md = []
    md.append("# 金仓系列严谨化验证：PIT 重建 + IS/OOS + 多 alpha 信号\n")
    md.append("## 1. 实验设计\n")
    md.append(
        "- **PIT 重建**：每月末按 `circulating_market_cap` desc 取 top-N（逆掉幸存者偏差）"
    )
    md.append(
        "- **Universe**: hs300 / hs300_zz500 / cs_top30 / cs_top50 / cs_top100 / cs_top200 / cs_top500"
    )
    md.append(
        "- **Alpha 信号**: vpt20 / rev20d / mom60d / pv_comp / equal (alpha 中性, 纯测 universe effect)"
    )
    md.append("- **IS**: 2020-01-01 ~ 2023-12-31 (4 年)")
    md.append("- **OOS**: 2024-01-01 ~ 2026-06-30 (2.5 年, 未参与任何参数选择)")
    md.append("- **总 cell 数**: 7 universe × 5 alpha × 3 period = 105\n")

    md.append("## 2. Baseline (v19 default)\n")
    md.append("| Universe | Period | Sharpe | AnnRet | MaxDD | n_dates | n_pit |")
    md.append("|---|---|---:|---:|---:|---:|---:|")
    for u_name, row in [("hs300", bl_hs300), ("hs300_zz500", bl_wide)]:
        if row:
            md.append(
                f"| {u_name} | full | {row['sharpe']:.4f} | {row['ann_ret']:.4f} | {row['max_dd']:.4f} | {row['n_dates']} | {row['n_pit']} |"
            )

    md.append("\n## 3. Top 10 by OOS Sharpe\n")
    md.append(
        "| rank | universe | alpha | Sharpe_OOS | Ret_OOS | DD_OOS | Sharpe_IS | Ret_IS | DD_IS | Sharpe_full |"
    )
    md.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for i, r in best_oos.iterrows():
        # match IS row
        is_match = df[
            (df.universe == r.universe) & (df.alpha == r.alpha) & (df.period == "IS")
        ]
        full_match = df[
            (df.universe == r.universe) & (df.alpha == r.alpha) & (df.period == "full")
        ]
        is_r = (
            is_match.iloc[0].to_dict()
            if not is_match.empty
            else {"sharpe": np.nan, "ann_ret": np.nan, "max_dd": np.nan}
        )
        full_r = (
            full_match.iloc[0].to_dict()
            if not full_match.empty
            else {"sharpe": np.nan, "ann_ret": np.nan, "max_dd": np.nan}
        )
        md.append(
            f"| {i} | {r.universe} | {r.alpha} | {r.sharpe:.4f} | {r.ann_ret:.4f} | {r.max_dd:.4f} | "
            f"{is_r['sharpe']:.4f} | {is_r['ann_ret']:.4f} | {is_r['max_dd']:.4f} | {full_r['sharpe']:.4f} |"
        )

    md.append("\n## 4. Bottom 5 by OOS Sharpe\n")
    md.append("| universe | alpha | Sharpe_OOS | Ret_OOS | DD_OOS |")
    md.append("|---|---|---:|---:|---:|")
    for _, r in oos_neg.iterrows():
        md.append(
            f"| {r.universe} | {r.alpha} | {r.sharpe:.4f} | {r.ann_ret:.4f} | {r.max_dd:.4f} |"
        )

    md.append("\n## 5. Universe effect vs Alpha effect (full period Sharpe)\n")
    md.append("**Pivot: rows=universe, cols=alpha, values=Sharpe_full**\n")
    piv = df[df.period == "full"].pivot_table(
        index="universe", columns="alpha", values="sharpe", aggfunc="first"
    )
    piv = piv.reindex(
        [
            "hs300",
            "hs300_zz500",
            "cs_top30",
            "cs_top50",
            "cs_top100",
            "cs_top200",
            "cs_top500",
        ]
    )
    piv = piv[["vpt20", "rev20d", "mom60d", "pv_comp", "equal"]]
    md.append("| universe | " + " | ".join(piv.columns) + " |")
    md.append("|---|" + "|".join(["---:"] * len(piv.columns)) + "|")
    for u, row in piv.iterrows():
        vals = " | ".join(f"{v:.3f}" if pd.notna(v) else "n/a" for v in row)
        md.append(f"| {u} | {vals} |")

    md.append("\n## 6. IS→OOS robustness: 哪些组合 IS 高 OOS 也高 (Sharpe)\n")
    is_oos = df.pivot_table(
        index=["universe", "alpha"], columns="period", values="sharpe", aggfunc="first"
    )
    is_oos = is_oos[["IS", "OOS"]]
    robust = is_oos.dropna().copy()
    robust["delta"] = robust["OOS"] - robust["IS"]
    md.append(f"- 总组合: {len(robust)}")
    md.append(f"- IS Sharpe>0: {(robust['IS'] > 0).sum()}")
    md.append(f"- OOS Sharpe>0: {(robust['OOS'] > 0).sum()}")
    md.append(f"- IS, OOS 同时 >0: {((robust['IS'] > 0) & (robust['OOS'] > 0)).sum()}")
    md.append(
        f"- IS, OOS 同时 >baseline_wide (1.41): {((robust['IS'] > bl_wide.get('sharpe', 1.41)) & (robust['OOS'] > bl_wide.get('sharpe', 1.41))).sum()}"
    )
    md.append("")
    md.append("**Top 5 IS→OOS 双高 & delta 小 (稳健):**")
    sub = (
        robust[(robust["IS"] > 0) & (robust["OOS"] > 0)]
        .sort_values("delta", ascending=True)
        .head(5)
    )
    md.append("| universe | alpha | IS | OOS | Δ(OOS-IS) |")
    md.append("|---|---|---:|---:|---:|")
    for (u, a), r in sub.iterrows():
        md.append(f"| {u} | {a} | {r['IS']:.4f} | {r['OOS']:.4f} | {r['delta']:+.4f} |")

    md.append("\n## 7. 关键结论\n")
    md.append(bullet_conclusions(df, bl_hs300, bl_wide))

    (out_dir / "report.md").write_text("\n".join(md), encoding="utf-8")
    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "is_period": "2020-01-01 ~ 2023-12-31",
                "oos_period": "2024-01-01 ~ 2026-06-30",
                "n_universes": df.universe.nunique(),
                "n_alphas": df.alpha.nunique(),
                "n_cells": len(df),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def bullet_conclusions(df: pd.DataFrame, bl_hs300: dict, bl_wide: dict) -> str:
    """生成关键结论 bullet point."""
    lines = []
    wide_oos = bl_wide.get("sharpe", np.nan)
    cs_top_oos = df[
        (df.universe.str.startswith("cs_top"))
        & (df.alpha == "vpt20")
        & (df.period == "OOS")
    ]
    best_cs_oos_idx = cs_top_oos["sharpe"].idxmax() if not cs_top_oos.empty else None
    if best_cs_oos_idx is not None and not pd.isna(best_cs_oos_idx):
        best_cs = cs_top_oos.loc[best_cs_oos_idx]
        lines.append(
            f"- **最佳 cs_top vpt20 OOS**: {best_cs['universe']} Sharpe={best_cs['sharpe']:.4f}, "
            f"vs wide_hs300_zz500 OOS (需查 baseline 行)"
        )
    # 比较同 universe 不同 alpha
    piv_oos = df[df.period == "OOS"].pivot_table(
        index="universe", columns="alpha", values="sharpe", aggfunc="first"
    )
    if "equal" in piv_oos.columns and "vpt20" in piv_oos.columns:
        lines.append(
            "- **Universe vs Alpha effect (OOS)**: 同 universe 内 vpt20 与 equal 的 Sharpe 差, "
            "衡量 alpha 增量; 同 alpha 内 cs_top 与 hs300 的差, 衡量 universe 增量"
        )
        for u in piv_oos.index:
            if pd.notna(piv_oos.loc[u, "vpt20"]) and pd.notna(piv_oos.loc[u, "equal"]):
                d = piv_oos.loc[u, "vpt20"] - piv_oos.loc[u, "equal"]
                lines.append(f"  - {u}: vpt20-equal ΔSharpe(OOS) = {d:+.4f}")
    if not lines:
        lines.append("- (结论自动生成失败, 见 results.csv)")
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2020-01-01")
    p.add_argument("--end", default="2026-06-30")
    args = p.parse_args()
    main(args.start, args.end)
