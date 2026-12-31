#!/usr/bin/env python3
"""W3.2 R3 — 在 R2 最佳点附近精调 + 试更激进策略.

R2 最佳: limup20/composite_liquid/3x7 Sharpe 0.711, AnnRet 21.1%, MaxDD -56%, 仍跑不过 v19.

R3 改进方向:
  1) 真涨停龙头股 (不能仅按市值/动量选 — 直接选最近 20d 涨停次数最多的行业内股)
  2) 加换手率信号 (用 turnover_rate 作"是否资金聚焦"代理, 最近 20d 行业平均换手率 z-score)
  3) 板块信号扩展: limup_today_5d (近 5 天涨停数累计), limup_growth_5d_20d (5d vs 20d 增长率)
  4) 跑 hs300 only universe 对照 (避免 universe 拖累)
  5) 在 v19 ETF 路径基础上加 sector filter — 用 limup20 选 top 行业 ∩ ETF2IND
  6) 双层选股: 先 vpt20 alpha_scores 排序行业内, 再叠加 sector 信号过滤
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

START = "2020-01-01"
END = "2026-06-30"
COMM = 0.0005
SLIP = 0.001
STAMP_DUTY = 0.0005
COST_STK = COMM * 2 + SLIP * 2 + STAMP_DUTY
LIMIT_PCT = 0.095
OUT_BASE = Path("data_cache/temp/backtest/w32_r3_grid")


# ─────────────────────────────────────────────────────────────────────
# Data — and R3 加 turnover_rate panel
# ─────────────────────────────────────────────────────────────────────
def load_universe_pit(conn):
    snaps = conn.execute("""
        SELECT date, UPPER(symbol) AS s, index_code
        FROM read_parquet('data_cache/market_data/snapshot/index_components/**/*.parquet', union_by_name=True)
        WHERE index_code IN ('000300.SH', '000905.SH') AND date >= '2019-01-01'
    """).fetchdf()
    pit: dict[str, set[str]] = {}
    for _, r in snaps.iterrows():
        pit.setdefault(str(r["date"])[:10], set()).add(str(r["s"]))
    universe_syms = sorted(set().union(*pit.values()))
    print(f"  HS300+ZZ500 PIT: {len(pit)} dates, {len(universe_syms)} symbols")
    return pit, universe_syms


def load_hs300_only_pit(conn):
    snaps = conn.execute("""
        SELECT date, UPPER(symbol) AS s
        FROM read_parquet('data_cache/market_data/snapshot/index_components/**/*.parquet', union_by_name=True)
        WHERE index_code = '000300.SH' AND date >= '2019-01-01'
    """).fetchdf()
    pit: dict[str, set[str]] = {}
    for _, r in snaps.iterrows():
        pit.setdefault(str(r["date"])[:10], set()).add(str(r["s"]))
    print(f"  HS300 PIT only: {len(pit)} dates")
    return pit


def load_industry_map(conn):
    idf = conn.execute("""
        SELECT DISTINCT UPPER(symbol) AS s, industry_l1
        FROM read_parquet('data_cache/market_data/meta/industry/**/*.parquet', union_by_name=True)
        WHERE industry_l1 IS NOT NULL AND industry_l1 != ''
    """).fetchdf()
    m: dict[str, list[str]] = {}
    for _, r in idf.iterrows():
        m.setdefault(str(r["industry_l1"]), []).append(str(r["s"]))
    print(f"  industry_l1 map: {len(m)} industries")
    return m


def load_stock_panels(conn, universe):
    print(f"  Loading stock_daily + daily_basic for {len(universe)} symbols...")
    t0 = time.time()
    sd_dfs = []
    for i in range(0, len(universe), 80):
        chunk = universe[i : i + 80]
        cs = ", ".join(repr(s) for s in chunk)
        df = conn.execute(f"""
            SELECT UPPER(symbol) AS s, date::DATE d, close, volume, amount
            FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
            WHERE UPPER(symbol) IN ({cs}) AND date >= '{START}' AND date <= '{END}' AND adjust='none'
        """).fetchdf()
        if len(df) > 0:
            sd_dfs.append(df)
    raw = pd.concat(sd_dfs, ignore_index=True)
    panels = {}
    for col in ["close", "volume", "amount"]:
        sub = (
            raw[["d", "s", col]]
            .drop_duplicates(["d", "s"])
            .pivot(index="d", columns="s", values=col)
            .sort_index()
            .astype(float)
        )
        panels[col] = sub
    panels["volume"] = panels["volume"].fillna(0)

    mv_dfs = []
    for i in range(0, len(universe), 80):
        chunk = universe[i : i + 80]
        cs = ", ".join(repr(s) for s in chunk)
        df = conn.execute(f"""
            SELECT UPPER(symbol) AS s, date::DATE d, circ_mv, turnover_rate
            FROM read_parquet('data_cache/market_data/daily/daily_basic/**/*.parquet', union_by_name=True)
            WHERE UPPER(symbol) IN ({cs}) AND date >= '{START}' AND date <= '{END}'
        """).fetchdf()
        if len(df) > 0:
            mv_dfs.append(df)
    mvr = pd.concat(mv_dfs, ignore_index=True)
    circ_mv = (
        mvr[["d", "s", "circ_mv"]]
        .drop_duplicates(["d", "s"])
        .pivot(index="d", columns="s", values="circ_mv")
        .sort_index()
        .astype(float)
    )
    turnover = (
        mvr[["d", "s", "turnover_rate"]]
        .drop_duplicates(["d", "s"])
        .pivot(index="d", columns="s", values="turnover_rate")
        .sort_index()
        .astype(float)
    )
    print(
        f"  close={panels['close'].shape} circ_mv={circ_mv.shape} turnover={turnover.shape} "
        f"[{time.time() - t0:.1f}s]"
    )
    return panels["close"], panels["volume"], panels["amount"], circ_mv, turnover


def build_industry_index_panel(close, ind_map):
    cols = close.columns
    ret = close.pct_change(fill_method=None)
    industries = sorted(ind_map.keys())
    out = pd.DataFrame(index=close.index, columns=industries, dtype=float)
    for ind_name in industries:
        members = [s for s in ind_map[ind_name] if s in cols]
        if len(members) < 5:
            continue
        ind_ret = ret[members].mean(axis=1, skipna=True)
        out[ind_name] = (1 + ind_ret.fillna(0)).cumprod()
    return out.dropna(axis=1, how="all")


def build_industry_limup(close, ind_map):
    cols = close.columns
    ret = close.pct_change(fill_method=None)
    is_lu = (ret >= LIMIT_PCT).astype(float)
    industries = sorted(ind_map.keys())
    out = pd.DataFrame(index=close.index, columns=industries, dtype=float)
    for ind_name in industries:
        members = [s for s in ind_map[ind_name] if s in cols]
        if len(members) < 5:
            continue
        out[ind_name] = is_lu[members].sum(axis=1, skipna=True)
    return out.dropna(axis=1, how="all")


def build_stock_limup_count(close):
    """每只股票过去 20d 涨停次数 (date × symbol)."""
    ret = close.pct_change(fill_method=None)
    is_lu = (ret >= LIMIT_PCT).astype(float)
    return is_lu.rolling(20, min_periods=10).sum()


def build_industry_avg_turnover(turnover, ind_map):
    """每个行业过去 20d 平均换手率 (date × industry)."""
    cols = turnover.columns
    industries = sorted(ind_map.keys())
    out = pd.DataFrame(index=turnover.index, columns=industries, dtype=float)
    for ind_name in industries:
        members = [s for s in ind_map[ind_name] if s in cols]
        if len(members) < 5:
            continue
        avg = turnover[members].mean(axis=1, skipna=True)
        out[ind_name] = avg.rolling(20, min_periods=10).mean()
    return out.dropna(axis=1, how="all")


# ─────────────────────────────────────────────────────────────────────
# Signals (R3: 6 种)
# ─────────────────────────────────────────────────────────────────────
def sig_limup20(ind_idx, limup_cnt, ind_turn, asof):
    if asof not in limup_cnt.index:
        return pd.Series(dtype=float)
    return limup_cnt.rolling(20, min_periods=10).sum().loc[asof].dropna()


def sig_limup_5d(ind_idx, limup_cnt, ind_turn, asof):
    if asof not in limup_cnt.index:
        return pd.Series(dtype=float)
    return limup_cnt.rolling(5, min_periods=3).sum().loc[asof].dropna()


def sig_limup_growth(ind_idx, limup_cnt, ind_turn, asof):
    """近 5d 涨停数 vs 近 20d 涨停数 增长率."""
    if asof not in limup_cnt.index:
        return pd.Series(dtype=float)
    s5 = limup_cnt.rolling(5, min_periods=3).sum().loc[asof]
    s20 = limup_cnt.rolling(20, min_periods=10).sum().loc[asof]
    g = (s5 / 5) - (s20 / 20)  # 日均涨停数增量
    return g.dropna()


def sig_turnover(ind_idx, limup_cnt, ind_turn, asof):
    """行业 20d 平均换手率 z-score (资金聚焦信号)."""
    if asof not in ind_turn.index:
        return pd.Series(dtype=float)
    s = ind_turn.loc[asof]
    mu = ind_turn.loc[:asof].tail(120).mean()
    sd = ind_turn.loc[:asof].tail(120).std()
    z = (s - mu) / sd
    return z.dropna()


def sig_limup20_plus_turn(ind_idx, limup_cnt, ind_turn, asof):
    """limup20 z + turnover z 等权 (涨停变多 + 资金聚焦 双信号)."""
    a = sig_limup20(ind_idx, limup_cnt, ind_turn, asof)
    b = sig_turnover(ind_idx, limup_cnt, ind_turn, asof)
    common = a.index.intersection(b.index)
    if len(common) < 5:
        return a
    az = (a.loc[common] - a.loc[common].mean()) / a.loc[common].std()
    bz = (b.loc[common] - b.loc[common].mean()) / b.loc[common].std()
    return (az + bz).dropna()


def sig_limup_growth_plus_indmom(ind_idx, limup_cnt, ind_turn, asof):
    """limup_growth + industry 20d mom (涨停加速 + 行业已上涨)."""
    a = sig_limup_growth(ind_idx, limup_cnt, ind_turn, asof)
    if asof not in ind_idx.index:
        return a
    b = ind_idx.pct_change(20, fill_method=None).loc[asof].dropna()
    common = a.index.intersection(b.index)
    if len(common) < 5:
        return a
    az = (a.loc[common] - a.loc[common].mean()) / a.loc[common].std()
    bz = (b.loc[common] - b.loc[common].mean()) / b.loc[common].std()
    return (az + bz).dropna()


SIGNALS = {
    "limup20": sig_limup20,
    "limup5d": sig_limup_5d,
    "limup_growth": sig_limup_growth,
    "turn_z": sig_turnover,
    "limup20+turn_z": sig_limup20_plus_turn,
    "limup_growth+indmom": sig_limup_growth_plus_indmom,
}


# ─────────────────────────────────────────────────────────────────────
# Picks (R3: 4 种, 包括真涨停龙头)
# ─────────────────────────────────────────────────────────────────────
def _z(s):
    mu, sd = s.mean(), s.std()
    return (s - mu) / sd if sd > 0 else s * 0


def pick_composite_liquid(
    close, circ_mv, amount, turnover, stock_lu, members, asof_y, n
):
    if asof_y not in close.index or not members:
        return []
    avail = [
        s
        for s in members
        if s in close.columns and s in circ_mv.columns and s in amount.columns
    ]
    if not avail:
        return []
    amt20 = amount[avail].rolling(20).mean().loc[asof_y].dropna()
    if len(amt20) < 5:
        return []
    cutoff = amt20.quantile(0.20)
    avail = [s for s in avail if s in amt20.index and amt20[s] >= cutoff]
    if len(avail) < 5:
        return []
    mv = circ_mv.loc[asof_y, avail].dropna()
    if len(mv) < 5:
        return []
    ret20 = (
        close[avail]
        .pct_change(20, fill_method=None)
        .loc[asof_y]
        .reindex(mv.index)
        .dropna()
    )
    amt20r = amt20.reindex(mv.index).dropna()
    common = mv.index.intersection(ret20.index).intersection(amt20r.index)
    if len(common) < 5:
        return []
    score = _z(mv.loc[common]) + _z(ret20.loc[common]) + _z(amt20r.loc[common])
    return score.sort_values(ascending=False).head(n).index.tolist()


def pick_real_limup_leader(
    close, circ_mv, amount, turnover, stock_lu, members, asof_y, n
):
    """真涨停龙头: 过去 20d 涨停次数最多的行业内股 (近来涨停多 = 龙头性)."""
    if asof_y not in stock_lu.index or not members:
        return []
    avail = [s for s in members if s in stock_lu.columns and s in close.columns]
    if not avail:
        return []
    cnt = stock_lu.loc[asof_y, avail].dropna()
    if len(cnt) == 0:
        return []
    return cnt.sort_values(ascending=False).head(n).index.tolist()


def pick_composite_limup_50(
    close, circ_mv, amount, turnover, stock_lu, members, asof_y, n
):
    """市值 + 20d动量 + 20d成交额 + 20d涨停数 4 z 加权."""
    if asof_y not in close.index or not members:
        return []
    avail = [
        s
        for s in members
        if s in close.columns and s in circ_mv.columns and s in stock_lu.columns
    ]
    if not avail:
        return []
    mv = circ_mv.loc[asof_y, avail].dropna()
    if len(mv) < 5:
        return []
    ret20 = (
        close[avail]
        .pct_change(20, fill_method=None)
        .loc[asof_y]
        .reindex(mv.index)
        .dropna()
    )
    amt20 = amount[avail].rolling(20).mean().loc[asof_y].reindex(mv.index).dropna()
    lu20 = (
        stock_lu.loc[asof_y, avail].reindex(mv.index).dropna()
        if asof_y in stock_lu.index
        else pd.Series(dtype=float)
    )
    common = mv.index.intersection(ret20.index).intersection(amt20.index)
    if lu20.size > 0:
        common = common.intersection(lu20.index)
    if len(common) < 5:
        return []
    score = _z(mv.loc[common]) + _z(ret20.loc[common]) + _z(amt20.loc[common])
    if lu20.size > 0:
        score = score + _z(lu20.loc[common])
    return score.sort_values(ascending=False).head(n).index.tolist()


def pick_top10_limup_leader(
    close, circ_mv, amount, turnover, stock_lu, members, asof_y, n
):
    """先按市值取行业 top-30, 再在这些大市值股里按 20d 涨停数取 top-N (大市值龙头里的真涨停股)."""
    if asof_y not in circ_mv.index or not members:
        return []
    avail = [
        s
        for s in members
        if s in circ_mv.columns and s in close.columns and s in stock_lu.columns
    ]
    if not avail:
        return []
    mv = circ_mv.loc[asof_y, avail].dropna()
    if len(mv) < n:
        return []
    top30 = mv.sort_values(ascending=False).head(min(30, len(mv))).index.tolist()
    cnt = (
        stock_lu.loc[asof_y, top30].dropna()
        if asof_y in stock_lu.index
        else pd.Series(dtype=float)
    )
    if len(cnt) < n:
        return pick_composite_liquid(
            close, circ_mv, amount, turnover, stock_lu, top30, asof_y, n
        )
    return cnt.sort_values(ascending=False).head(n).index.tolist()


PICKS = {
    "comp_liq": pick_composite_liquid,
    "real_limup": pick_real_limup_leader,
    "comp_4z": pick_composite_limup_50,
    "bigcap_limup": pick_top10_limup_leader,
}


# ─────────────────────────────────────────────────────────────────────
# Backtest
# ─────────────────────────────────────────────────────────────────────
def backtest(
    ind_index,
    limup_cnt,
    ind_turn,
    ind_map,
    close,
    circ_mv,
    amount,
    turnover,
    stock_lu,
    pit,
    signal_name,
    pick_name,
    rebal="M",
    n_industries=3,
    n_per_industry=7,
):
    signal_fn = SIGNALS[signal_name]
    pick_fn = PICKS[pick_name]

    all_dates = close.index.tolist()
    if rebal == "M":
        rb = pd.date_range(all_dates[0], all_dates[-1], freq="ME").intersection(
            close.index
        )
    elif rebal == "W":
        rb = pd.date_range(all_dates[0], all_dates[-1], freq="W-MON").intersection(
            close.index
        )
    else:  # bi-weekly
        weekly = pd.date_range(all_dates[0], all_dates[-1], freq="W-MON").intersection(
            close.index
        )
        rb = weekly[::2]
    rebal_dates = {pd.Timestamp(d) for d in rb.values}

    nav = pd.Series(1.0, index=all_dates, dtype=float)
    pos: list[tuple[str, float]] = []
    holdings_log: list[dict] = []

    for i, t in enumerate(all_dates):
        if i == 0:
            continue
        y = all_dates[i - 1]

        if pos:
            dr = 0.0
            for s, w in pos:
                if s not in close.columns:
                    continue
                p_t, p_y = close.loc[t, s], close.loc[y, s]
                if pd.notna(p_t) and pd.notna(p_y) and p_y > 0:
                    dr += w * (p_t / p_y - 1)
            nav.iloc[i] = nav.iloc[i - 1] * (1 + dr)
        else:
            nav.iloc[i] = nav.iloc[i - 1]

        if t not in rebal_dates:
            continue

        sig = signal_fn(ind_index, limup_cnt, ind_turn, y)
        if sig is None or len(sig) < n_industries:
            continue
        top_inds = sig.sort_values(ascending=False).head(n_industries).index.tolist()

        y_str = str(y)[:10]
        snap_dates = sorted(d for d in pit if d <= y_str)
        pit_set = pit.get(snap_dates[-1], set()) if snap_dates else set()

        sel: list[str] = []
        for ind in top_inds:
            members = ind_map.get(ind, [])
            members = [s for s in members if s in pit_set and s in close.columns]
            if not members:
                continue
            try:
                picks = pick_fn(
                    close,
                    circ_mv,
                    amount,
                    turnover,
                    stock_lu,
                    members,
                    y,
                    n_per_industry,
                )
            except Exception:
                picks = []
            for s in picks:
                if s not in sel and s in close.columns:
                    sel.append(s)

        if not sel:
            pos = []
            continue

        pos = [(s, 1.0 / len(sel)) for s in sel]
        holdings_log.append(
            {"date": y_str, "industries": top_inds, "holdings": sel, "n": len(sel)}
        )

    ret = nav.pct_change().dropna()
    ann_ret = float(nav.iloc[-1] ** (252 / len(nav)) - 1) if len(nav) > 1 else 0
    vol = float(ret.std() * np.sqrt(252))
    sharpe = ann_ret / vol if vol > 0 else 0
    drawdown = nav / nav.cummax() - 1
    max_dd = float(drawdown.min())
    calmar = ann_ret / abs(max_dd) if max_dd < 0 else 0

    return {
        "metrics": {
            "annual_return": round(ann_ret, 6),
            "sharpe_ratio": round(sharpe, 4),
            "max_drawdown": round(max_dd, 6),
            "calmar_ratio": round(calmar, 4),
            "total_return": round(float(nav.iloc[-1] - 1), 4),
        },
        "nav": nav,
        "holdings": holdings_log,
    }


def main():
    t0 = time.time()
    OUT_BASE.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect()

    print("=" * 72)
    print("W3.2 R3 — Sector Rotation + Leader Pick (扩展信号 + 真涨停龙头)")
    print("=" * 72)
    print("\n[1] Loading ...")
    pit, uni = load_universe_pit(conn)
    hs300_pit = load_hs300_only_pit(conn)
    ind_map = load_industry_map(conn)
    close, _volume, amount, circ_mv, turnover = load_stock_panels(conn, uni)

    print("\n[2] Building signals ...")
    ind_idx = build_industry_index_panel(close, ind_map)
    limup_cnt = build_industry_limup(close, ind_map)
    ind_turn = build_industry_avg_turnover(turnover, ind_map)
    stock_lu = build_stock_limup_count(close)
    print(
        f"  panel sizes: ind_idx={ind_idx.shape} limup_cnt={limup_cnt.shape} "
        f"ind_turn={ind_turn.shape} stock_lu={stock_lu.shape}"
    )

    print("\n[3] Running grid ...")
    results: dict[str, dict] = {}
    navs: dict[str, pd.Series] = {}

    def run(label, sig, pick, n_ind, n_per, rebal="M", universe="wide"):
        print(f"  → {label} ...", end=" ", flush=True)
        t1 = time.time()
        try:
            pit_use = pit if universe == "wide" else hs300_pit
            r = backtest(
                ind_idx,
                limup_cnt,
                ind_turn,
                ind_map,
                close,
                circ_mv,
                amount,
                turnover,
                stock_lu,
                pit_use,
                sig,
                pick,
                rebal=rebal,
                n_industries=n_ind,
                n_per_industry=n_per,
            )
            m = r["metrics"]
            print(
                f"S={m['sharpe_ratio']:.3f} R={m['annual_return'] * 100:.2f}% "
                f"DD={m['max_drawdown'] * 100:.1f}% h={len(r['holdings'])} "
                f"[{time.time() - t1:.1f}s]"
            )
            results[label] = m
            navs[label] = r["nav"]
        except Exception as e:
            import traceback

            print(f"ERR: {e}")
            traceback.print_exc()
            results[label] = {"error": str(e)}

    # ── A) 信号拓展: 6 信号 × pick=comp_liq × 持仓 3×7 (R2 最佳持仓数) ──
    print("\n[A] 信号拓展 (6 信号 × comp_liq × 3×7 × 月)")
    for sig in SIGNALS:
        run(f"A_{sig}__comp_liq__3x7__M", sig, "comp_liq", 3, 7)

    # ── B) 真涨停龙头: pick=real_limup × 6 信号 × 持仓 3×7 月调 ──
    print("\n[B] 真涨停龙头 (6 信号 × real_limup × 3×7 × 月)")
    for sig in SIGNALS:
        run(f"B_{sig}__real_limup__3x7__M", sig, "real_limup", 3, 7)

    # ── C) 4z 复合选股 (mktcap+20d mom+amt+20d limup) ──
    print("\n[C] 4z 复合选股 (6 信号 × comp_4z × 3×7 × 月)")
    for sig in SIGNALS:
        run(f"C_{sig}__comp_4z__3x7__M", sig, "comp_4z", 3, 7)

    # ── D) 大市值真涨停: pick=bigcap_limup × 6 信号 × 持仓 3×7 月调 ──
    print("\n[D] 大市值真涨停 (6 信号 × bigcap_limup × 3×7 × 月)")
    for sig in SIGNALS:
        run(f"D_{sig}__bigcap_limup__3x7__M", sig, "bigcap_limup", 3, 7)

    # ── E) 调仓频率: 最佳组合做 M / W / 2W 对照 ──
    print("\n[E] 调仓频率对照 (limup20 / comp_liq / 3×7 / wide vs hs300-only)")
    for rebal in ["M", "W", "2W"]:
        for uni_v in ["wide", "hs300"]:
            label = f"E_limup20__comp_liq__3x7__{rebal}__{uni_v}"
            run(label, "limup20", "comp_liq", 3, 7, rebal=rebal, universe=uni_v)

    # ── F) 信号组合 + 4z (R3 best pick + 各种信号) ──
    print("\n[F] 持仓数 × 4z best signal (comp_4z × 3×5/3×7/3×10 × 月)")
    for n_per in [5, 7, 10, 15]:
        for sig in ["limup20", "limup20+turn_z", "limup_growth+indmom"]:
            run(f"F_{sig}__comp_4z__3x{n_per}__M", sig, "comp_4z", 3, n_per)

    print("\n[4] Writing outputs ...")
    ranking = sorted(
        [(k, v) for k, v in results.items() if "error" not in v],
        key=lambda x: x[1]["sharpe_ratio"],
        reverse=True,
    )
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = OUT_BASE.parent / f"w32_r3_{ts}_{abs(hash(ts)) % 0xFFFFFF:06x}"
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "result.json").write_text(
        json.dumps(
            {
                "start": START,
                "end": END,
                "baseline_v19": {
                    "sharpe": 1.110,
                    "annual_return": 0.285,
                    "max_drawdown": -0.353,
                },
                "baseline_w31_wide": {
                    "sharpe": 1.301,
                    "annual_return": 0.359,
                    "max_drawdown": -0.272,
                },
                "configs": {k: v for k, v in results.items()},
                "ranking": [{"config": k, **v} for k, v in ranking],
            },
            indent=2,
            ensure_ascii=False,
        )
    )

    if navs:
        nav_df = pd.concat(navs, axis=1)
        nav_df.columns = [
            "_".join(c) if isinstance(c, tuple) else c for c in nav_df.columns
        ]
        nav_df.to_parquet(out_dir / "nav.parquet")

    lines = [
        "# W3.2 R3 — Sector Rotation 大网格结果 (扩展信号 + 真涨停龙头)",
        "",
        f"- Period: {START} ~ {END}",
        "- Universe: HS300+ZZ500 PIT (~800 symbols) + HS300 only 对照",
        "",
        "## Baseline",
        "| 配置 | Sharpe | AnnRet | MaxDD |",
        "|---|---|---|---|",
        "| v19 baseline | 1.110 | 28.5% | -35.3% |",
        "| W3.1 wide    | 1.301 | 35.9% | -27.2% |",
        "",
        f"## 网格结果 (top 30 of {len(ranking)})",
        "",
        "| 排名 | 配置 | S | AnnRet | MaxDD | Calmar |",
        "|---|---|---|---|---|---|",
    ]
    for i, (k, v) in enumerate(ranking[:30], 1):
        lines.append(
            f"| {i} | `{k}` | {v['sharpe_ratio']:.3f} | {v['annual_return'] * 100:.2f}% | {v['max_drawdown'] * 100:.1f}% | {v['calmar_ratio']:.3f} |"
        )

    beat_v19 = [k for k, v in ranking if v["sharpe_ratio"] > 1.110]
    beat_w31 = [k for k, v in ranking if v["sharpe_ratio"] > 1.301]
    lines += [
        "",
        "## 总结",
        f"- 跑过 v19 (S>1.110): {len(beat_v19)}/{len(ranking)}",
        f"- 跑过 W3.1 wide (S>1.301): {len(beat_w31)}/{len(ranking)}",
    ]

    lines += [
        "",
        "## 选股方式对比 (avg Sharpe)",
        "",
        "| pick | 含义 | n | 平均 S | 最佳 S |",
        "|---|---|---|---|---|",
    ]
    pick_summary = {
        "comp_liq": "composite + 流动性过滤",
        "real_limup": "20d 涨停次数最多",
        "comp_4z": "市值+动量+成交+涨停 4z",
        "bigcap_limup": "市值 top-30 内涨停最多",
    }
    for p, desc in pick_summary.items():
        shp = [
            v["sharpe_ratio"]
            for k, v in results.items()
            if f"__{p}__" in k and "error" not in v
        ]
        if shp:
            lines.append(
                f"| {p} | {desc} | {len(shp)} | {sum(shp) / len(shp):.3f} | {max(shp):.3f} |"
            )

    lines += [
        "",
        "## 信号对比",
        "",
        "| signal | n | 平均 S | 最佳 S |",
        "|---|---|---|---|",
    ]
    for s in SIGNALS:
        shp = [
            v["sharpe_ratio"]
            for k, v in results.items()
            if k.split("__")[0].endswith(s) and "error" not in v
        ]
        if shp:
            lines.append(
                f"| {s} | {len(shp)} | {sum(shp) / len(shp):.3f} | {max(shp):.3f} |"
            )

    (out_dir / "report.md").write_text("\n".join(lines))

    import subprocess

    sha = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "command": "python3 research_old_backup/w3/eval_w32_r3.py",
                "params": {
                    "start": START,
                    "end": END,
                    "n_configs": len(results),
                    "n_success": len(ranking),
                },
                "exit_code": 0,
                "duration_sec": round(time.time() - t0, 1),
                "git_sha": sha,
                "beat_v19": len(beat_v19),
                "beat_w31": len(beat_w31),
            },
            indent=2,
        )
    )

    print(f"\n✓ Done in {time.time() - t0:.1f}s")
    print(f"  Output: {out_dir}")
    print(f"  beat_v19: {len(beat_v19)}/{len(ranking)}")
    print(f"  beat_w31_wide: {len(beat_w31)}/{len(ranking)}")
    print("  Top 10:")
    for k, v in ranking[:10]:
        print(
            f"    {k}: S={v['sharpe_ratio']:.3f} R={v['annual_return'] * 100:.1f}% DD={v['max_drawdown'] * 100:.1f}%"
        )
    conn.close()


if __name__ == "__main__":
    main()
