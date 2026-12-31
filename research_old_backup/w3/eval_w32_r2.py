#!/usr/bin/env python3
"""Beta+Alpha W3.2 R2 — 持仓数 + 信号组合 + 风控 联合网格。

R1 已知 baseline (Sharpe 全 0~0.58, 无组合跑过 v19=1.11):
  - limup20 信号 > mom20 > mom60
  - 月调 >> 周调
  - composite 选股 > mktcap ≈ mom20

R2 改进方向:
  1. 持仓数 (N_IND × N_PER): (3,3)=9 / (3,5)=15 / (5,3)=15 / (3,7)=21 / (5,5)=25 / (3,10)=30
  2. 信号组合 (5 种):
     - limup20 (R1 baseline)
     - limup20 + mom20 z-score 加权 (复合)
     - limup20 + mom60 加权
     - limup20_today (只有今天涨停数, 不累 20d, 更敏锐)
     - limup20_zscore (行业内相对自己历史的 z-score, 行业内涨停变多的"突破"信号)
  3. 选股改进 (3 种):
     - composite (R1 baseline)
     - composite + 流动性过滤 (剔除 20d 平均成交额 bottom-20% 股)
     - mktcap_top20_guard (要求是行业市值前 20, 避免选到垃圾股)
  4. 风控:
     - pos_stop_loss (组合 NAV 累计回撤 > 阈值则空仓)
     - 行业反转过滤 (该行业 5d 涨幅 > 30% 的剔除, 避开顶背离)

固定:
  - rebal = M 月末 (R1 已验证 M >> W)
  - universe = HS300+ZZ500 PIT
  - 成本 = 0.0005/0.001/0.0005
  - 时间 = 2020-01-02 ~ 2026-06-30
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

# ── 常量 ──
START = "2020-01-01"
END = "2026-06-30"
COMM = 0.0005
SLIP = 0.001
STAMP_DUTY = 0.0005
COST_STK = COMM * 2 + SLIP * 2 + STAMP_DUTY
LIMIT_PCT = 0.095
OUT_BASE = Path("data_cache/temp/backtest/w32_r2_grid")


# ─────────────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────────────
def load_universe_pit(conn):
    snaps = conn.execute("""
        SELECT date, UPPER(symbol) AS s
        FROM read_parquet('data_cache/market_data/snapshot/index_components/**/*.parquet', union_by_name=True)
        WHERE index_code IN ('000300.SH', '000905.SH') AND date >= '2019-01-01'
    """).fetchdf()
    pit: dict[str, set[str]] = {}
    for _, r in snaps.iterrows():
        pit.setdefault(str(r["date"])[:10], set()).add(str(r["s"]))
    universe_syms = sorted(set().union(*pit.values()))
    print(f"  HS300+ZZ500 PIT: {len(pit)} dates, {len(universe_syms)} symbols")
    return pit, universe_syms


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
            SELECT UPPER(symbol) AS s, date::DATE d, circ_mv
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
    print(
        f"  close={panels['close'].shape} circ_mv={circ_mv.shape} "
        f"[{time.time() - t0:.1f}s]"
    )
    return panels["close"], panels["volume"], panels["amount"], circ_mv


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
        cnt = is_lu[members].sum(axis=1, skipna=True)
        out[ind_name] = cnt
    return out.dropna(axis=1, how="all")


# ─────────────────────────────────────────────────────────────────────
# 5 种信号
# ─────────────────────────────────────────────────────────────────────
def sig_limup20(ind_idx, limup_cnt, asof):
    if asof not in limup_cnt.index:
        return pd.Series(dtype=float)
    return limup_cnt.rolling(20, min_periods=10).sum().loc[asof].dropna()


def sig_limup60(ind_idx, limup_cnt, asof):
    if asof not in limup_cnt.index:
        return pd.Series(dtype=float)
    return limup_cnt.rolling(60, min_periods=20).sum().loc[asof].dropna()


def sig_limup_today(ind_idx, limup_cnt, asof):
    if asof not in limup_cnt.index:
        return pd.Series(dtype=float)
    return limup_cnt.loc[asof].dropna()


def sig_limup_z(ind_idx, limup_cnt, asof):
    """行业内累计涨停数 - 行业自身历史均值, 标准差归一化."""
    if asof not in limup_cnt.index:
        return pd.Series(dtype=float)
    roll_sum = limup_cnt.rolling(60, min_periods=30).sum()
    s = roll_sum.loc[asof]
    mu = roll_sum.loc[:asof].tail(120).mean()
    sd = roll_sum.loc[:asof].tail(120).std()
    z = (s - mu) / sd
    return z.dropna()


def sig_combo(ind_idx, limup_cnt, asof):
    """limup20 z + mom20 z 等权复合."""
    a = sig_limup20(ind_idx, limup_cnt, asof)
    if asof not in ind_idx.index:
        return a
    b = ind_idx.pct_change(20, fill_method=None).loc[asof].dropna()
    if a.empty or b.empty:
        return a if not a.empty else b
    common = a.index.intersection(b.index)
    if len(common) < 5:
        return a
    az = (a.loc[common] - a.loc[common].mean()) / a.loc[common].std()
    bz = (b.loc[common] - b.loc[common].mean()) / b.loc[common].std()
    return (az + bz).dropna()


SIGNALS = {
    "limup20": sig_limup20,
    "limup60": sig_limup60,
    "limup_today": sig_limup_today,
    "limup_z": sig_limup_z,
    "combo_limup20_mom20": sig_combo,
}


# ─────────────────────────────────────────────────────────────────────
# 3 种选股
# ─────────────────────────────────────────────────────────────────────
def _z(s):
    mu, sd = s.mean(), s.std()
    return (s - mu) / sd if sd > 0 else s * 0


def pick_composite(close, circ_mv, amount, members, asof_y, n):
    if asof_y not in close.index or not members:
        return []
    avail = [s for s in members if s in close.columns and s in circ_mv.columns]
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
    if len(ret20) < 5:
        return []
    amt20 = amount[avail].rolling(20).mean().loc[asof_y].reindex(mv.index).dropna()
    if len(amt20) < 5:
        return []
    common = mv.index.intersection(ret20.index).intersection(amt20.index)
    if len(common) < 5:
        return []
    score = _z(mv.loc[common]) + _z(ret20.loc[common]) + _z(amt20.loc[common])
    return score.sort_values(ascending=False).head(n).index.tolist()


def pick_composite_liquid(close, circ_mv, amount, members, asof_y, n):
    """composite + 流动性过滤: 剔除 20d 平均成交额 bottom-20%."""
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
    keep = set(amt20[amt20 >= cutoff].index.tolist())
    members2 = [s for s in avail if s in keep]
    if len(members2) < 5:
        return []
    return pick_composite(close, circ_mv, amount, members2, asof_y, n)


def pick_mktcap_topguard(close, circ_mv, amount, members, asof_y, n):
    """mktcap 取 top-N 但要求是行业市值 top-30 (避免选到小盘垃圾股)."""
    if asof_y not in circ_mv.index or not members:
        return []
    avail = [s for s in members if s in circ_mv.columns and s in close.columns]
    if not avail:
        return []
    mv = circ_mv.loc[asof_y, avail].dropna()
    if len(mv) < n:
        return []
    top30 = mv.sort_values(ascending=False).head(min(30, len(mv))).index.tolist()
    # 在 top30 内做 composite 选 top-N
    return pick_composite(close, circ_mv, amount, top30, asof_y, n)


PICKS = {
    "composite": pick_composite,
    "composite_liquid": pick_composite_liquid,
    "mktcap_topguard": pick_mktcap_topguard,
}


# ─────────────────────────────────────────────────────────────────────
# Backtest
# ─────────────────────────────────────────────────────────────────────
def backtest(
    ind_index,
    limup_cnt,
    ind_map,
    close,
    circ_mv,
    amount,
    pit,
    signal_name,
    pick_name,
    rebal="M",
    n_industries=3,
    n_per_industry=5,
    stop_loss_pct=None,
    ind_rev_filter_pct=None,
):
    signal_fn = SIGNALS[signal_name]
    pick_fn = PICKS[pick_name]

    all_dates = close.index.tolist()
    if rebal == "M":
        rb = pd.date_range(all_dates[0], all_dates[-1], freq="ME").intersection(
            close.index
        )
    else:
        rb = pd.date_range(all_dates[0], all_dates[-1], freq="W-MON").intersection(
            close.index
        )
    rebal_dates = {pd.Timestamp(d) for d in rb.values}

    nav = pd.Series(1.0, index=all_dates, dtype=float)
    pos: list[tuple[str, float]] = []
    holdings_log: list[dict] = []

    peak = 1.0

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
        peak = max(peak, nav.iloc[i])

        # 组合止损
        if stop_loss_pct is not None and peak > 0:
            dd = nav.iloc[i] / peak - 1
            if dd < -stop_loss_pct:
                pos = []
                continue

        if t not in rebal_dates:
            continue

        sig = signal_fn(ind_index, limup_cnt, y)
        if sig is None or len(sig) < n_industries:
            continue

        # 行业反转过滤: 5d 涨幅 > ind_rev_filter_pct 的剔除 (避开顶背离)
        if ind_rev_filter_pct is not None and y in ind_index.index:
            r5 = ind_index.pct_change(5, fill_method=None).loc[y]
            bad = set(r5[r5 > ind_rev_filter_pct].index)
            sig = sig[~sig.index.isin(bad)]

        if len(sig) < n_industries:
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
                picks = pick_fn(close, circ_mv, amount, members, y, n_per_industry)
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


# ─────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────
def main():
    t0 = time.time()
    OUT_BASE.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect()

    print("=" * 72)
    print(
        "W3.2 R2 — Sector Rotation + Leader Pick 大网格 (持仓数 × 信号 × 选股 × 风控)"
    )
    print("=" * 72)
    print("\n[1] Loading ...")
    pit, uni = load_universe_pit(conn)
    ind_map = load_industry_map(conn)
    close, _volume, amount, circ_mv = load_stock_panels(conn, uni)

    print("\n[2] Building industry-level signals ...")
    ind_idx = build_industry_index_panel(close, ind_map)
    limup_cnt = build_industry_limup(close, ind_map)

    print("\n[3] Running grid search ...")

    # Grid 设计:
    # A) 持仓数网格: (3,3)=9 / (3,5)=15 / (5,3)=15 / (3,7)=21 / (5,5)=25 / (3,10)=30
    #    × 信号 (limup20, limup_z, combo_limup20_mom20) — 3 种最佳信号
    #    × 选股 (composite_liquid, mktcap_topguard) — 2 种
    #    fixed M / no stop-loss / no rev filter
    HOLDING_GRID = [(3, 3), (3, 5), (5, 3), (3, 7), (5, 5), (3, 10)]
    SIG_GRID_A = ["limup20", "limup_z", "combo_limup20_mom20"]
    PICK_GRID_A = ["composite_liquid", "mktcap_topguard"]

    # B) 风控网格: 在最佳持仓数 (待定) 上加 stop_loss + ind_rev_filter
    # 暂用 (3,5) 做风控试点, 跑完再做 C 网格定 best picking
    STOP_LOSS_GRID = [None, 0.10, 0.15, 0.20]
    REV_FILTER_GRID = [None, 0.20, 0.30]

    results: dict[str, dict] = {}
    navs: dict[str, pd.Series] = {}

    def run(
        label,
        sig_name,
        pick_name,
        n_ind,
        n_per,
        stop_loss=None,
        rev_filter=None,
        rebal="M",
    ):
        print(f"  → {label} ...", end=" ", flush=True)
        t1 = time.time()
        try:
            r = backtest(
                ind_idx,
                limup_cnt,
                ind_map,
                close,
                circ_mv,
                amount,
                pit,
                sig_name,
                pick_name,
                rebal=rebal,
                n_industries=n_ind,
                n_per_industry=n_per,
                stop_loss_pct=stop_loss,
                ind_rev_filter_pct=rev_filter,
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
            print(f"ERR: {e}")
            results[label] = {"error": str(e)}

    # ── A grid: 持仓数 × 信号 × 选股 ──
    print("\n[A] 持仓数 × 信号 × 选股 网格")
    for n_ind, n_per in HOLDING_GRID:
        for sig in SIG_GRID_A:
            for pick in PICK_GRID_A:
                label = f"A_{sig}__{pick}__{n_ind}x{n_per}"
                run(label, sig, pick, n_ind, n_per)

    # ── B grid: 风控 ──
    print("\n[B] 风控网格 (sig=limup20_z, pick=composite_liquid, hold=3x5)")
    for sl in STOP_LOSS_GRID:
        for rf in REV_FILTER_GRID:
            label = f"B_limup_z__comp_liq__3x5__sl{sl}_rf{rf}"
            run(label, "limup_z", "composite_liquid", 3, 5, stop_loss=sl, rev_filter=rf)

    # 输出
    print("\n[4] Writing outputs ...")
    ranking = sorted(
        [(k, v) for k, v in results.items() if "error" not in v],
        key=lambda x: x[1]["sharpe_ratio"],
        reverse=True,
    )

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = OUT_BASE.parent / f"w32_r2_{ts}_{abs(hash(ts)) % 0xFFFFFF:06x}"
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
        "# W3.2 R2 — Sector Rotation 大网格结果",
        "",
        f"- Period: {START} ~ {END}",
        "- Universe: HS300+ZZ500 PIT",
        "- 月度调仓，固定",
        "",
        "## Baseline 对照",
        "| 配置 | Sharpe | AnnRet | MaxDD |",
        "|---|---|---|---|",
        "| v19 baseline | 1.110 | 28.5% | -35.3% |",
        "| W3.1 wide    | 1.301 | 35.9% | -27.2% |",
        "",
        f"## 网格结果 (按 Sharpe 降序, top 30 of {len(ranking)})",
        "",
        "| 排名 | 配置 | S | AnnRet | MaxDD | Calmar |",
        "|---|---|---|---|---|---|",
    ]
    for i, (k, v) in enumerate(ranking[:30], 1):
        lines.append(
            f"| {i} | `{k}` | {v['sharpe_ratio']:.3f} | "
            f"{v['annual_return'] * 100:.2f}% | {v['max_drawdown'] * 100:.1f}% | "
            f"{v['calmar_ratio']:.3f} |"
        )

    beat_v19 = [k for k, v in ranking if v["sharpe_ratio"] > 1.110]
    beat_w31 = [k for k, v in ranking if v["sharpe_ratio"] > 1.301]
    lines += [
        "",
        "## 总结",
        f"- 跑过 v19 (S>1.110): {len(beat_v19)}/{len(ranking)}",
        f"- 跑过 W3.1 wide (S>1.301): {len(beat_w31)}/{len(ranking)}",
    ]

    # 持仓数分析
    lines += [
        "",
        "## 持仓数影响 (avg Sharpe by N)",
        "",
        "| 持仓 | 平均 S | 最佳 S |",
        "|---|---|---|",
    ]
    for n_ind, n_per in HOLDING_GRID:
        shp = [
            v["sharpe_ratio"]
            for k, v in results.items()
            if k.endswith(f"__{n_ind}x{n_per}") and "error" not in v
        ]
        if shp:
            lines.append(
                f"| {n_ind}×{n_per}={n_ind * n_per} | {sum(shp) / len(shp):.3f} | {max(shp):.3f} |"
            )

    lines += ["", "## 信号影响", "", "| signal | 平均 S | 最佳 S |", "|---|---|---|"]
    for sig in SIG_GRID_A:
        shp = [
            v["sharpe_ratio"]
            for k, v in results.items()
            if k.split("__")[0].endswith(sig) and "error" not in v
        ]
        if shp:
            lines.append(f"| {sig} | {sum(shp) / len(shp):.3f} | {max(shp):.3f} |")

    lines += ["", "## 选股方式影响", "", "| pick | 平均 S | 最佳 S |", "|---|---|---|"]
    for pick in PICK_GRID_A:
        shp = [
            v["sharpe_ratio"]
            for k, v in results.items()
            if pick in k and "error" not in v
        ]
        if shp:
            lines.append(f"| {pick} | {sum(shp) / len(shp):.3f} | {max(shp):.3f} |")

    lines += [
        "",
        "## 风控影响 (limup_z / composite_liquid / 3×5)",
        "",
        "| stop_loss / rev_filter | S / AnnRet / MaxDD |",
        "|---|---|",
    ]
    for sl in STOP_LOSS_GRID:
        for rf in REV_FILTER_GRID:
            label = f"B_limup_z__comp_liq__3x5__sl{sl}_rf{rf}"
            if label in results and "error" not in results[label]:
                v = results[label]
                lines.append(
                    f"| sl={sl} rf={rf} | {v['sharpe_ratio']:.3f} / {v['annual_return'] * 100:.1f}% / {v['max_drawdown'] * 100:.1f}% |"
                )

    (out_dir / "report.md").write_text("\n".join(lines))

    import subprocess

    sha = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "command": "python3 research_old_backup/w3/eval_w32_r2.py",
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
    print("  Top 5:")
    for k, v in ranking[:5]:
        print(
            f"    {k}: S={v['sharpe_ratio']:.3f} R={v['annual_return'] * 100:.1f}% DD={v['max_drawdown'] * 100:.1f}%"
        )
    conn.close()


if __name__ == "__main__":
    main()
