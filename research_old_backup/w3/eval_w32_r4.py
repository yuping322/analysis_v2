#!/usr/bin/env python3
"""W3.2 R4 — Sector Rotation 与 v19 ETF beta+alpha 路径混合.

设计:
  v19 baseline 核心架构 (Beta=vol+trendR², Alpha=VPT20, top-3 ETF, 月调仓,
  反转过滤, 持仓 etc.) 全部保留. 只把"beta 层选 ETF top-3"换成"行业信号
  选 ETF top-3". 这样能直接对比 v19 (Sharpe 1.110):
    - 三个 ETF beta 选股路径替换为 "limup20 top-3 行业 → 行业 ETF"
    - 行业 ETF 缺时用 broad ETF 作 fallback
  维持 v19 的 alpha_scores / ind_map / HS300 PIT / 反转过滤 / 持仓数 unchanged.

  对照组:
    - v19 原路径 (作为对照, 应复现 1.110)
    - R4 sector-ETF 替换路径
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

# ── 复用 v19 核心模块 ──
from analysis_v2.backtesting.etf_backtest import (
    ALPHA_TOP_N,
    BROAD_ETFS,
    BROAD_TOP_N,
    CASH_ETF,
    COMM,
    FIXED_INCOME_ETFS,
    SLIP,
    STAMP_DUTY,
    _compute_beta_score,
    _compute_vpt20,
    run_beta_alpha,
)
from analysis_v2.cli_commands.etf import (
    ETF2IND,  # 从 cli 来, 跟 backtesting 模块的 ETF2IND 应一致
    _load_hs300_pit,
    _load_index_pit,
    _load_industry_map,
    _merge_pit,
)
from analysis_v2.cli_commands.etf import (
    ETF_CODES as ETF_CODES_DICT,  # dict[str, str] with 24 ETFs
)

# 用 cli 的 ETF list (dict 的 keys), 确保与 cli baseline 完全一致
ETF_CODES = sorted(ETF_CODES_DICT.keys())

START = "2020-01-01"
END = "2026-06-30"
LIMIT_PCT = 0.095
OUT_BASE = Path("data_cache/temp/backtest/w32_r4_v19mix")


# ─────────────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────────────
def load_universe_pit(conn):
    """HS300+ZZ500 PIT 合并 (直接调 cli 函数确保口径一致)."""
    hs300_pit = _load_hs300_pit(conn)
    zz500_pit = _load_index_pit(conn, "000905.SH")
    pit = _merge_pit(hs300_pit, zz500_pit)
    print(
        f"  HS300+ZZ500 PIT (cli fn): {len(pit)} dates, {sum(len(v) for v in pit.values())} rows"
    )
    return pit


def load_industry_map(conn):
    return _load_industry_map(conn)


def load_etf_panels(conn):
    """v19 全量 ETF close/volume. 完全等价 cli_baseline 口径."""
    cs = ", ".join(repr(c) for c in ETF_CODES)
    ec = conn.execute(f"""
        SELECT UPPER(etf_code) s, date::DATE d, close, volume
        FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet', union_by_name=True)
        WHERE UPPER(etf_code) IN ({cs}) AND date >= '{START}' AND date <= '{END}'
    """).fetchdf()
    etf_close = (
        ec.drop_duplicates(["d", "s"])
        .pivot(index="d", columns="s", values="close")
        .sort_index()
        .astype(float)
    )
    etf_volume = (
        ec.drop_duplicates(["d", "s"])
        .pivot(index="d", columns="s", values="volume")
        .sort_index()
        .astype(float)
    )
    print(f"  etf_close: {etf_close.shape}, etf_volume: {etf_volume.shape}")
    return etf_close, etf_volume


def load_stock_panels(conn, pit, min_obs=200):
    """完全等价 cli_commands.etf._cmd_backtest 的 stock 加载口径.

    IMPORTANT: cli 用 latest snapshot 的 universe (~790 stocks), 不是 PIT 累计 union (~1318).
    这影响 _compute_vpt20 的 cross-sectional rank. 必须严格 match.
    """
    latest_snap = max(pit.keys())
    universe_syms = sorted(pit[latest_snap])
    print(
        f"  Loading stock_close for {len(universe_syms)} symbols (latest PIT snap @ {latest_snap})..."
    )
    t0 = time.time()
    sl_c = []
    for i in range(0, len(universe_syms), 50):
        chunk = universe_syms[i : i + 50]
        cs = ", ".join(repr(s) for s in chunk)
        df = conn.execute(f"""
            SELECT UPPER(symbol) AS s, date::DATE d, close
            FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
            WHERE UPPER(symbol) IN ({cs}) AND date >= '{START}' AND date <= '{END}' AND adjust='none'
        """).fetchdf()
        if len(df) > 0:
            sl_c.append(df)
    dfc = pd.concat(sl_c, ignore_index=True)
    close = (
        dfc.drop_duplicates(["d", "s"])
        .pivot(index="d", columns="s", values="close")
        .sort_index()
        .astype(float)
    )

    gs = [s for s in close.columns if close[s].notna().sum() >= min_obs]
    close = close[gs]
    print(
        f"  after min_obs={min_obs} filter: stock_close={close.shape}  [{time.time() - t0:.1f}s]"
    )

    sl_v = []
    for i in range(0, len(close.columns), 50):
        chunk = list(close.columns)[i : i + 50]
        cs = ", ".join(repr(s) for s in chunk)
        df = conn.execute(f"""
            SELECT UPPER(symbol) AS s, date::DATE d, volume
            FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
            WHERE UPPER(symbol) IN ({cs}) AND date >= '{START}' AND date <= '{END}' AND adjust='none'
        """).fetchdf()
        if len(df) > 0:
            sl_v.append(df)
    dfv = pd.concat(sl_v, ignore_index=True)
    volume = (
        dfv.drop_duplicates(["d", "s"])
        .pivot(index="d", columns="s", values="volume")
        .sort_index()
        .astype(float)
    )

    common_cols = [c for c in close.columns if c in volume.columns]
    volume = volume[common_cols]
    print(f"  stock_volume: {volume.shape}  [{time.time() - t0:.1f}s]")
    return close, volume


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


# ─────────────────────────────────────────────────────────────────────
# ETF → 行业 映射 (用于替换 v19 中 ETF2IND 反查)
# ─────────────────────────────────────────────────────────────────────
IND_TO_ETFS: dict[str, list[str]] = {
    # 30 申万一级 → 对应行业 ETF (能找到就用, 找不到进 fallback)
    "银行": ["512800.SH"],
    "非银金融": ["512070.SH"],
    "医药生物": ["512010.SH", "159992.SZ"],
    "电子": ["159997.SZ"],
    "计算机": ["512720.SH"],
    "通信": ["515880.SH"],
    "传媒": ["512980.SH"],
    "电力设备": ["516110.SH", "316800.SH"],
    "食品饮料": ["515170.SH", "159998.SZ"],
    "消费": ["159928.SZ"],
    "家用电器": ["159996.SZ"],
    "有色金属": ["512400.SH"],
    "煤炭": ["515220.SH"],
    "钢铁": ["515210.SH"],
    "国防军工": ["512660.SH"],
    "机械设备": ["516950.SH"],
    "汽车": ["516110.SH"],
    "新能源车": ["515030.SH", "159925.SZ"],
    "光伏": ["515790.SH"],
    "证券": ["512880.SH", "515000.SH"],
    "化工": ["516220.SH"],
    "建筑材料": ["516850.SH"],
    "房地产": ["512200.SH"],
    "交通运输": ["516980.SH"],
    "公用事业": ["516970.SH"],
    "环保": ["516950.SH"],
    "农林牧渔": ["516820.SH"],
    "商贸零售": ["516280.SH"],
    "食品饮料应该有": [],
    "美容护理": ["517160.SH"],
    "电力": ["516160.SH"],
    "基础化工": ["516220.SH"],
    "轻工制造": [],
    "纺织服饰": [],
    "农林": ["516820.SH"],
    "环保设备": [],
    "建筑": ["516850.SH"],
    "建筑装饰": [],
    "社会服务": [],
    "美容": ["517160.SH"],
    "食品": ["515170.SH"],
    "机械设备制造": ["516950.SH"],
    "电力设备新能源": ["516110.SH"],
    "通信服务": [],
    "医药": ["512010.SH"],
    "新能源": ["515030.SH"],
    "计算机设备": ["512720.SH"],
    "军工装备": ["512660.SH"],
    "社会": [],
    "AI": ["515980.SH"],
    "半导体": ["512480.SH"],
    "芯片": ["512480.SH", "159995.SZ"],
    "军工": ["512660.SH"],
    "全指能源": ["515230.SH"],
    "煤炭开采加工": ["515220.SH"],
    "新能源车板块": ["515030.SH"],
    "电池": ["159755.SZ"],
    "中证全指证券公司": ["512880.SH"],
    "化工新材料": ["516220.SH"],
    "光伏产业": ["515790.SH"],
    "电力指数": ["516160.SH"],
    "畜牧": ["159865.SZ"],
    "食品饮料制造": ["515170.SH"],
}
BROAD_FALLBACK = ["510300.SH", "510500.SH"]


# ─────────────────────────────────────────────────────────────────────
# 混合 v19 + 板块信号
# ─────────────────────────────────────────────────────────────────────
def run_sector_alpha(
    etf_close,
    etf_volume,
    stock_close,
    stock_volume,
    hb_pit,
    ind_map,
    limup_cnt,
    alpha_top_n=ALPHA_TOP_N,
    broad_top_n=BROAD_TOP_N,
    reversal_filter_pct=None,
    stock_weight=1.0,
    top_k_etfs=3,
    limup_signal_fn=None,
    fallback_v19_if_empty=True,
):
    """v19 完整框架，唯一改动: beta 层选 ETF top-K 替换为板块信号推 ETF top-K.

    beta 层替代:
      - limup_signal_fn(industry_limup, asof_y) → 30 个行业得分序列
      - 取 top-K 行业, 每个行业映射到一个 ETF (按 IND_TO_ETFS 字典, fallback broad)
      - 不在 ETF2IND / BROAD_ETFS / FIXED_INCOME_ETFS 内的 ETF 暴力通过 elif e not in sel 分支
      - 行业 → 找不到 ETF 时进 broad fallback
    """
    # ── 计算 alpha / beta scores (复用 v19 实际计算) ──
    alpha_scores = _compute_vpt20(stock_close, stock_volume)
    mom20 = stock_close.pct_change(20) if reversal_filter_pct is not None else None

    dates = etf_close.index.tolist()
    nav = pd.Series(1.0, index=etf_close.index, dtype=float)
    rebal_dates = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))
    cost_stk = COMM * 2 + SLIP * 2 + STAMP_DUTY
    cost_etf = COMM * 2 + SLIP * 2

    def _drop_reversal_tail(candidates, as_of):
        if reversal_filter_pct is None or mom20 is None or not candidates:
            return candidates
        if as_of not in mom20.index:
            return candidates
        avail = [s for s in candidates if s in mom20.columns]
        m = mom20.loc[as_of, avail].dropna()
        if len(m) < 5:
            return candidates
        cutoff = m.quantile(1 - reversal_filter_pct)
        excluded = set(m[m >= cutoff].index)
        return [s for s in candidates if s not in excluded]

    pos: list[tuple[str, float]] = []
    for i, t in enumerate(dates):
        if i == 0:
            continue
        y = dates[i - 1]

        if pos:
            dr = 0.0
            for it, w in pos:
                if it in etf_close.columns:
                    p_t, p_y = etf_close.loc[t, it], etf_close.loc[y, it]
                else:
                    if t not in stock_close.index or y not in stock_close.index:
                        continue
                    p_t, p_y = stock_close.loc[t, it], stock_close.loc[y, it]
                if pd.notna(p_t) and pd.notna(p_y) and p_y > 0:
                    dr += w * (p_t / p_y - 1)
            nav.iloc[i] = nav.iloc[i - 1] * (1 + dr)
        else:
            nav.iloc[i] = nav.iloc[i - 1]

        if t not in rebal_dates:
            continue

        # ── 替换处: 用行业 limup 信号推 top-K ETF 候选 ──
        sig = limup_signal_fn(limup_cnt, y) if limup_signal_fn else None
        if sig is None or len(sig) == 0:
            # fallback v19 beta top-3
            v = (
                _compute_beta_score(etf_close).loc[y].dropna()
                if y in _compute_beta_score(etf_close).index
                else _compute_beta_score(etf_close).loc[t].dropna()
            )
            top = v.sort_values(ascending=False).head(top_k_etfs).index.tolist()
        else:
            top_inds = sig.sort_values(ascending=False).head(top_k_etfs).index.tolist()
            etf_cand: list[str] = []
            for ind in top_inds:
                etfs = IND_TO_ETFS.get(ind, [])
                for e in etfs:
                    if e in etf_close.columns and e not in etf_cand:
                        etf_cand.append(e)
                if not etfs:
                    etf_cand.extend(BROAD_FALLBACK)
            # dedup
            seen = set()
            etf_cand = [e for e in etf_cand if not (e in seen or seen.add(e))]
            if not etf_cand or not fallback_v19_if_empty:
                top = etf_cand[:top_k_etfs]
            else:
                top = etf_cand[:top_k_etfs]
                # 不到 K 个补 broad
                if len(top) < top_k_etfs:
                    extra = [
                        e
                        for e in BROAD_FALLBACK
                        if e in etf_close.columns and e not in top
                    ]
                    top.extend(extra[: top_k_etfs - len(top)])
                # 还不到就补 v19 beta
                if len(top) < top_k_etfs:
                    v = (
                        _compute_beta_score(etf_close).loc[y].dropna()
                        if y in _compute_beta_score(etf_close).index
                        else _compute_beta_score(etf_close).loc[t].dropna()
                    )
                    for e in v.sort_values(ascending=False).index.tolist():
                        if e not in top and len(top) < top_k_etfs:
                            top.append(e)

        # HS300 PIT snapshot
        y_str = str(y)[:10]
        snap_dates = sorted(d for d in hb_pit if d <= y_str)
        pit_set = hb_pit.get(snap_dates[-1], set()) if snap_dates else set()

        as_of = y if y in alpha_scores.index else t

        sel: list[str] = []
        slot_stocks: dict[str, list[str]] = {}
        for e in top:
            before = len(sel)
            if e in BROAD_ETFS:
                at = (
                    alpha_scores.loc[y].dropna().sort_values(ascending=False)
                    if y in alpha_scores.index
                    else alpha_scores.loc[t].dropna().sort_values(ascending=False)
                )
                candidates = _drop_reversal_tail(at.index.tolist(), as_of)
                for s in candidates:
                    if s not in sel and s in stock_close.columns and s in pit_set:
                        sel.append(s)
                        if len(sel) >= broad_top_n:
                            break
            elif e in ETF2IND:
                ind_s = ETF2IND[e]
                iss: list[str] = []
                if isinstance(ind_s, list):
                    for i_ind in ind_s:
                        iss.extend(ind_map.get(i_ind, []))
                else:
                    iss = ind_map.get(ind_s, [])
                iss = [s for s in iss if s in pit_set and s in stock_close.columns]
                iss = _drop_reversal_tail(iss, as_of)
                ia = (
                    alpha_scores.loc[
                        y, [s for s in iss if s in alpha_scores.columns]
                    ].dropna()
                    if y in alpha_scores.index
                    else alpha_scores.loc[
                        t, [s for s in iss if s in alpha_scores.columns]
                    ].dropna()
                )
                top_is = (
                    ia.sort_values(ascending=False).head(alpha_top_n).index.tolist()
                )
                for s in top_is:
                    if s not in sel and s in stock_close.columns:
                        sel.append(s)
            elif e in FIXED_INCOME_ETFS:
                continue
            elif e not in sel:
                sel.append(e)

            picked = sel[before:]
            if picked and all(s in stock_close.columns for s in picked):
                slot_stocks[e] = picked

        # Fallback (与 v19 完全一致)
        if not sel:
            at = (
                alpha_scores.loc[y].dropna().sort_values(ascending=False)
                if y in alpha_scores.index
                else alpha_scores.loc[t].dropna().sort_values(ascending=False)
            )
            candidates = _drop_reversal_tail(at.index.tolist(), as_of)
            sel.extend(
                s
                for s in candidates[:broad_top_n]
                if s in stock_close.columns and s in pit_set
            )
            if not sel:
                pos = [(CASH_ETF, 1.0)]
                continue

        if stock_weight >= 1.0 or not slot_stocks:
            sc_cnt = len([s for s in sel if s in stock_close.columns])
            ef_cnt = len([s for s in sel if s in etf_close.columns])
            if sc_cnt > 0:
                pos = [(s, 1.0 / sc_cnt) for s in sel if s in stock_close.columns]
            else:
                pos = [(s, 1.0 / max(ef_cnt, 1)) for s in sel]
        else:
            # layered (W3.3) - rare use
            n_total = len(sel)
            flat_share = 1.0 / n_total if n_total else 0.0
            weighted: dict[str, float] = {}
            slotted_symbols = {s for picks in slot_stocks.values() for s in picks}
            for s in sel:
                if s not in slotted_symbols:
                    weighted[s] = weighted.get(s, 0.0) + flat_share
            for etf_code, picks in slot_stocks.items():
                slot_share = flat_share * len(picks)
                per_stock = slot_share * stock_weight / len(picks)
                for s in picks:
                    weighted[s] = weighted.get(s, 0.0) + per_stock
                weighted[etf_code] = weighted.get(etf_code, 0.0) + slot_share * (
                    1 - stock_weight
                )
            pos = list(weighted.items())

    return nav


# ── 信号函数 ──
def sig_limup20(limup_cnt, asof):
    if asof not in limup_cnt.index:
        return pd.Series(dtype=float)
    return limup_cnt.rolling(20, min_periods=10).sum().loc[asof].dropna()


def sig_limup5d(limup_cnt, asof):
    if asof not in limup_cnt.index:
        return pd.Series(dtype=float)
    return limup_cnt.rolling(5, min_periods=3).sum().loc[asof].dropna()


def sig_limup_growth(limup_cnt, asof):
    if asof not in limup_cnt.index:
        return pd.Series(dtype=float)
    s5 = limup_cnt.rolling(5, min_periods=3).sum().loc[asof]
    s20 = limup_cnt.rolling(20, min_periods=10).sum().loc[asof]
    g = (s5 / 5) - (s20 / 20)
    return g.dropna()


SIGNALS = {
    "limup20": sig_limup20,
    "limup5d": sig_limup5d,
    "limup_growth": sig_limup_growth,
}


def metrics(nav):
    ret = nav.pct_change().dropna()
    ann_ret = float(nav.iloc[-1] ** (252 / len(nav)) - 1) if len(nav) > 1 else 0
    vol = float(ret.std() * np.sqrt(252))
    sharpe = ann_ret / vol if vol > 0 else 0
    drawdown = nav / nav.cummax() - 1
    max_dd = float(drawdown.min())
    calmar = ann_ret / abs(max_dd) if max_dd < 0 else 0
    return {
        "annual_return": round(ann_ret, 6),
        "sharpe_ratio": round(sharpe, 4),
        "max_drawdown": round(max_dd, 6),
        "calmar_ratio": round(calmar, 4),
        "total_return": round(float(nav.iloc[-1] - 1), 4),
    }


def main():
    t0 = time.time()
    OUT_BASE.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect()

    print("=" * 72)
    print("W3.2 R4 — v19 ETF 路径 + 板块信号混合 (Beta 层用 limup 替换)")
    print("=" * 72)
    print("\n[1] Loading ...")
    pit = load_universe_pit(conn)
    ind_map = load_industry_map(conn)
    etf_close, etf_volume = load_etf_panels(conn)

    universe = sorted(set().union(*pit.values()))
    print(f"  wide PIT union: {len(universe)} symbols (not for stock loading)")
    stock_close, stock_volume = load_stock_panels(conn, pit)

    print("\n[2] 板块信号...")
    limup_cnt = build_industry_limup(stock_close, ind_map)
    print(f"  limup_cnt panel: {limup_cnt.shape}")

    print("\n[3] 跑回测 ...")
    results: dict[str, dict] = {}
    navs: dict[str, pd.Series] = {}

    def run(label, **kwargs):
        print(f"  → {label} ...", end=" ", flush=True)
        t1 = time.time()
        try:
            nav = run_sector_alpha(
                etf_close,
                etf_volume,
                stock_close,
                stock_volume,
                pit,
                ind_map,
                limup_cnt,
                **kwargs,
            )
            m = metrics(nav)
            print(
                f"S={m['sharpe_ratio']:.3f} R={m['annual_return'] * 100:.2f}% "
                f"DD={m['max_drawdown'] * 100:.1f}% [{time.time() - t1:.1f}s]"
            )
            results[label] = m
            navs[label] = nav
        except Exception as e:
            import traceback

            print(f"ERR: {e}")
            traceback.print_exc()
            results[label] = {"error": str(e)}

    # ── A) 对照组 1: 直接调 v19 run_beta_alpha (真复现, 应 ~1.110) ──
    print("\n[A] v19 baseline 对照 (直接 call run_beta_alpha)")

    # A1: HS300 only (真 v19 原版)
    print("  → A_v19_HS300 ...", end=" ", flush=True)
    t1 = time.time()
    try:
        hs300_pit = _load_hs300_pit(conn)
        latest = max(hs300_pit.keys())
        hs300_syms = sorted(hs300_pit[latest])

        # 仅加载 HS300 的 close/volume 节省时间
        def _load_hs300_close(c, syms, st, en):
            sl_c, sl_v = [], []
            for i in range(0, len(syms), 50):
                chunk = syms[i : i + 50]
                cs = ",".join(repr(s) for s in chunk)
                df = c.execute(f"""
                    SELECT UPPER(symbol) s, date::DATE d, close, volume
                    FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet',
                                      union_by_name=true, hive_partitioning=true)
                    WHERE UPPER(symbol) IN ({cs}) AND date >= '{st}' AND date <= '{en}'
                      AND adjust='none'
                """).fetchdf()
                if not df.empty:
                    sl_c.append(df.drop(columns=["volume"]))
                    sl_v.append(df.drop(columns=["close"]))
            if not sl_c:
                return pd.DataFrame(), pd.DataFrame()
            c_df = pd.concat(sl_c, ignore_index=True)
            v_df = pd.concat(sl_v, ignore_index=True)
            cv = (
                c_df.drop_duplicates(["d", "s"])
                .pivot(index="d", columns="s", values="close")
                .sort_index()
                .astype(float)
            )
            vv = (
                v_df.drop_duplicates(["d", "s"])
                .pivot(index="d", columns="s", values="volume")
                .sort_index()
                .astype(float)
            )
            return cv, vv

        stock_close_hs300, stock_vol_hs300 = _load_hs300_close(
            conn, hs300_syms, START, END
        )
        if CASH_ETF not in stock_close_hs300.columns:
            stock_close_hs300[CASH_ETF] = np.nan
        if CASH_ETF not in stock_vol_hs300.columns:
            stock_vol_hs300[CASH_ETF] = np.nan
        nav_v19 = run_beta_alpha(
            etf_close,
            etf_volume,
            stock_close_hs300,
            stock_vol_hs300,
            hs300_pit,
            ind_map,
        )
        m = metrics(nav_v19)
        print(
            f"S={m['sharpe_ratio']:.3f} R={m['annual_return'] * 100:.2f}% "
            f"DD={m['max_drawdown'] * 100:.1f}% [{time.time() - t1:.1f}s]"
        )
        results["A_v19_HS300"] = m
        navs["A_v19_HS300"] = nav_v19
    except Exception as e:
        import traceback

        print(f"ERR: {e}")
        traceback.print_exc()
        results["A_v19_HS300"] = {"error": str(e)}

    # A2: HS300 + ZZ500 wide (W3.1)
    print("  → A_v19_w31_wide ...", end=" ", flush=True)
    t1 = time.time()
    try:
        nav_w31 = run_beta_alpha(
            etf_close,
            etf_volume,
            stock_close,
            stock_volume,
            pit,
            ind_map,  # pit 已是 HS300+ZZ500
        )
        m = metrics(nav_w31)
        print(
            f"S={m['sharpe_ratio']:.3f} R={m['annual_return'] * 100:.2f}% "
            f"DD={m['max_drawdown'] * 100:.1f}% [{time.time() - t1:.1f}s]"
        )
        results["A_v19_w31_wide"] = m
        navs["A_v19_w31_wide"] = nav_w31
    except Exception as e:
        print(f"ERR: {e}")
        results["A_v19_w31_wide"] = {"error": str(e)}

    # ── B) 板块信号用作 beta 替换 (3 信号) ──
    print("\n[B] v19 框架 + 板块信号推 ETF (3 信号 × top K)")
    for sig_name, sig_fn in SIGNALS.items():
        for top_k in [2, 3, 4]:
            run(f"B_{sig_name}__topk{top_k}", limup_signal_fn=sig_fn, top_k_etfs=top_k)

    # ── C) 反转过滤敏感性 ──
    print("\n[C] 反转过滤敏感性 (limup20 / topk=3)")
    for rev in [None, 0.05, 0.10, 0.15, 0.20]:
        run(
            f"C_limup20__topk3__rev{rev}",
            limup_signal_fn=SIGNALS["limup20"],
            top_k_etfs=3,
            reversal_filter_pct=rev,
        )

    # ── D) alpha_top_n / broad_top_n 调整 ──
    print("\n[D] alpha_top_n / broad_top_n 调整 (limup20 / topk=3)")
    for atn in [3, 5, 7, 10]:
        for btn in [10, 15, 20]:
            run(
                f"D_limup20__topk3__atn{atn}_btn{btn}",
                limup_signal_fn=SIGNALS["limup20"],
                top_k_etfs=3,
                alpha_top_n=atn,
                broad_top_n=btn,
            )

    # ── E) stock_weight layered (50% ETF + 50% 个股) ──
    print("\n[E] layered stock_weight 改造 (limup20 / topk=3)")
    for sw in [0.5, 0.7, 1.0]:
        run(
            f"E_limup20__topk3__sw{sw}",
            limup_signal_fn=SIGNALS["limup20"],
            top_k_etfs=3,
            stock_weight=sw,
        )

    # ── F) limup_today (今天涨停数) 比较 ──
    print("\n[F] 各信号 topk=3, alpha_top_n=7, reversal=0.05 联合验证")
    for sig_name, sig_fn in SIGNALS.items():
        run(
            f"F_{sig_name}__topk3__atn7__rev0.05",
            limup_signal_fn=sig_fn,
            top_k_etfs=3,
            alpha_top_n=7,
            reversal_filter_pct=0.05,
        )

    # 输出
    print("\n[4] 输出 ...")
    ranking = sorted(
        [(k, v) for k, v in results.items() if "error" not in v],
        key=lambda x: x[1]["sharpe_ratio"],
        reverse=True,
    )
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = OUT_BASE.parent / f"w32_r4_{ts}_{abs(hash(ts)) % 0xFFFFFF:06x}"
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
        "# W3.2 R4 — v19 + Sector Signal 混合结果",
        "",
        f"- Period: {START} ~ {END}",
        "- Universe: HS300+ZZ500 PIT (~800-1300 symbols, 同 W3.1)",
        "- Beta 层用板块信号推 ETF 候选 → 经 ETF2IND/ind_map → VPT20 选股",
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

    # 信号对比
    lines += [
        "",
        "## 信号对比 (topk=3)",
        "",
        "| signal | 配置数 | 平均 S | 最佳 S | 最佳配置 |",
        "|---|---|---|---|---|",
    ]
    for s in SIGNALS:
        shp = [
            (k, v["sharpe_ratio"])
            for k, v in results.items()
            if k.split("__")[0].endswith(f"B_{s}") and "error" not in v
        ]
        if shp:
            avg = sum(x[1] for x in shp) / len(shp)
            best = max(shp, key=lambda x: x[1])
            lines.append(
                f"| {s} | {len(shp)} | {avg:.3f} | {best[1]:.3f} | `{best[0]}` |"
            )

    # 反转过滤影响
    lines += [
        "",
        "## 反转过滤影响 (limup20 / topk=3)",
        "",
        "| rev | S | AnnRet | MaxDD |",
        "|---|---|---|---|",
    ]
    for rev in [None, 0.05, 0.10, 0.15, 0.20]:
        k = f"C_limup20__topk3__rev{rev}"
        if k in results and "error" not in results[k]:
            v = results[k]
            lines.append(
                f"| rev={rev} | {v['sharpe_ratio']:.3f} | {v['annual_return'] * 100:.2f}% | {v['max_drawdown'] * 100:.1f}% |"
            )

    # alpha/broad top_n 影响
    lines += [
        "",
        "## alpha/broad top_n 影响 (limup20 / topk=3)",
        "",
        "| atn/btn | S | AnnRet | MaxDD |",
        "|---|---|---|---|",
    ]
    for atn in [3, 5, 7, 10]:
        for btn in [10, 15, 20]:
            k = f"D_limup20__topk3__atn{atn}_btn{btn}"
            if k in results and "error" not in results[k]:
                v = results[k]
                lines.append(
                    f"| atn={atn} btn={btn} | {v['sharpe_ratio']:.3f} | {v['annual_return'] * 100:.2f}% | {v['max_drawdown'] * 100:.1f}% |"
                )

    lines += ["", "## v19 baseline 对照", ""]
    if "A_v19_baseline" in results and "error" not in results["A_v19_baseline"]:
        v = results["A_v19_baseline"]
        lines.append(
            f"- v19 baseline 复现: S={v['sharpe_ratio']:.3f} R={v['annual_return'] * 100:.2f}% DD={v['max_drawdown'] * 100:.1f}%"
        )
    (out_dir / "report.md").write_text("\n".join(lines))

    import subprocess

    sha = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "command": "python3 research_old_backup/w3/eval_w32_r4.py",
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
