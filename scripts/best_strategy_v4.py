#!/usr/bin/env python3
"""
Multi-Factor Ranking Strategy v4
=================================
核心: 基本面多因子复合排序 + 市场状态条件调整

因子: F_SCORE, M_SCORE, SUE, Altman Z, yoy_roe, yoy_eps, ocfp,
       yoy_np_q, yoy_or_q, cash_to_current_liability
      (10个基本面因子, 88.5% 文件覆盖率)

策略:
  1. 每20交易日调仓 (月频)
  2. 截面 rank-normalized z-score, 分组加权复合
  3. Top 20% 等权做多
  4. HIGH_VOL 状态持仓减半
  5. 0.15% 双边交易成本
"""

import json
import os
import time
from datetime import datetime

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STOCK_DIR = os.path.join(ROOT, "data_cache", "market_data", "daily", "stock_daily")
FACT_DIR = os.path.join(ROOT, "data_cache", "factors", "consolidated_v3")
OUT_DIR = os.path.join(ROOT, "data_cache", "temp", "research", "best_strategy_v4")
os.makedirs(OUT_DIR, exist_ok=True)

# 因子定义: (列名, 方向+1/-1, 分组, 权重)
FACTORS = [
    ("F_SCORE", +1, "quality", 1.5),
    ("M_SCORE", -1, "quality", 0.8),
    ("sue", +1, "momentum", 1.5),
    ("altman_z", +1, "safety", 1.0),
    ("yoy_roe", +1, "growth", 1.0),
    ("yoy_eps", +1, "growth", 0.8),
    ("ocfp", +1, "quality", 1.0),
    ("yoy_np_q", +1, "growth", 0.5),
    ("yoy_or_q", +1, "growth", 0.5),
    ("cash_to_current_liability", +1, "safety", 0.5),
]
COL_NAMES = [f[0] for f in FACTORS]
GROUPS = list(dict.fromkeys(f[2] for f in FACTORS))
GW = {}  # group_weights
for _, _, g, w in FACTORS:
    GW[g] = GW.get(g, 0) + w


def load_returns(start, end):
    """加载股票收益率, 返回 (DataFrame[date,symbol,change_pct], pivot)"""
    t0 = time.time()
    sd = datetime.strptime(start, "%Y-%m-%d")
    ed = datetime.strptime(end, "%Y-%m-%d")
    frames = []
    for dn in sorted(os.listdir(STOCK_DIR)):
        ds = dn.replace("date=", "")
        try:
            dt = datetime.strptime(ds, "%Y-%m-%d")
        except ValueError:
            continue
        if dt < sd or dt > ed:
            continue
        fp = os.path.join(STOCK_DIR, dn, "data.parquet")
        if not os.path.exists(fp):
            continue
        try:
            pf = pq.ParquetFile(fp)
            cols = [c.name for c in pf.schema]
            want = [c for c in ["symbol", "change_pct", "close"] if c in cols]
            df = pf.read(columns=want).to_pandas()
            df["date"] = dt
            frames.append(df)
        except Exception:
            continue
    df = pd.concat(frames, ignore_index=True)
    df["symbol"] = df["symbol"].str.lower().str.strip()
    df = df[df["change_pct"].notna() & (df["close"] > 0)].copy()
    pv = df.pivot_table(index="date", columns="symbol", values="change_pct")
    print(
        f"  Returns: {len(df):,} rows, {len(pv):,}D, {df['symbol'].nunique()} stocks "
        f"({time.time() - t0:.1f}s)",
        flush=True,
    )
    return df, pv


def load_factors(dates):
    """加载 consolidated_v3 因子"""
    t0 = time.time()
    frames = []
    for ds in dates:
        y, m, d = ds.split("-")
        fp = os.path.join(FACT_DIR, y, f"factors_{y}{m}{d}.parquet")
        if not os.path.exists(fp):
            continue
        try:
            pf = pq.ParquetFile(fp)
            avail = {c.name for c in pf.schema}
            want = ["symbol"] + [
                c for c in COL_NAMES if c in avail or c.lower() in avail
            ]
            want = list(dict.fromkeys(want))
            if len(want) <= 1:
                continue
            df = pf.read(columns=want).to_pandas()
            df["date"] = ds
            df["symbol"] = df["symbol"].str.lower().str.strip()
            # 列名统一小写
            # 统一所有因子列名到小写
            rename_map = {}
            for col in list(df.columns):
                if (
                    col.lower() not in ("symbol", "date")
                    and col.lower() not in rename_map
                ):
                    lc = col.lower()
                    if lc in (x.lower() for x in COL_NAMES):
                        rename_map[col] = lc
            if rename_map:
                df = df.rename(columns=rename_map)
            frames.append(df)
        except Exception:
            continue
    if not frames:
        msg = "No factors loaded!"
        raise RuntimeError(msg)
    df = pd.concat(frames, ignore_index=True)
    print(
        f"  Factors: {len(df):,} rows, {df['date'].nunique():,} dates "
        f"({time.time() - t0:.1f}s)",
        flush=True,
    )
    return df


def compute_scores(fd):
    """截面复合得分"""
    scores = {}
    for ds in fd["date"].unique():
        f = fd[fd["date"] == ds].set_index("symbol")
        if len(f) < 30:
            continue
        comp = pd.Series(0.0, index=f.index)
        tgw = 0.0
        for g in GROUPS:
            gw = GW[g]
            gfs = [x for x in FACTORS if x[2] == g]
            zs = []
            tfw = 0.0
            for name, d, _, fw in gfs:
                lc = name.lower()
                if lc not in f.columns:
                    continue
                vals = f[lc].astype(float)
                if vals.dropna().shape[0] < 20:
                    continue
                r = vals.rank(pct=True)
                if d == -1:
                    r = 1.0 - r
                mu, s = r.mean(), r.std()
                if s < 1e-8:
                    continue
                zs.append(((r - mu) / s).clip(-3, 3) * fw)
                tfw += fw
            if not zs or tfw <= 0:
                continue
            comp += (sum(zs) / tfw) * gw
            tgw += gw
        if tgw > 0:
            scores[ds] = comp / tgw
    return scores


def detect_regime(pv, w=20):
    """截面波动率状态检测"""
    cs = pv.std(axis=1)
    ma = cs.rolling(w, min_periods=10).mean()
    pct = ma.rank(pct=True)
    regimes = {}
    for dt in ma.index:
        ds = dt.strftime("%Y-%m-%d")
        v, p = ma.get(dt), pct.get(dt)
        if pd.isna(v) or pd.isna(p):
            regimes[ds] = "NORMAL"
        elif p > 0.65:
            regimes[ds] = "HIGH_VOL"
        elif p < 0.35:
            regimes[ds] = "LOW_VOL"
        else:
            regimes[ds] = "NORMAL"
    rs = pd.Series(regimes)
    print(
        f"  Regime: HV={(rs == 'HIGH_VOL').sum()}, "
        f"N={(rs == 'NORMAL').sum()}, LV={(rs == 'LOW_VOL').sum()}",
        flush=True,
    )
    return rs


def run_bt(df, scores, rb_dates, regime=None, top=0.2, cost=0.0015):
    """截面因子回测"""
    pv = df.pivot_table(index="date", columns="symbol", values="change_pct")
    all_dates = list(pv.index)
    actual_rb = sorted(set(rb_dates) & set(scores.keys()))
    rb_set = set(actual_rb)

    pos, dr, sz, tr = [], [], [], []
    for dt in all_dates:
        ds = dt.strftime("%Y-%m-%d")

        if ds in rb_set:
            sc = scores[ds]
            n = max(20, int(len(sc) * top))
            if regime is not None and ds in regime.index:
                if regime[ds] == "HIGH_VOL":
                    n = max(10, int(n * 0.5))
            new = sc.nlargest(n).index.tolist()
            old = set(s[0] for s in pos)
            ch = len(old ^ set(new)) / max(len(old), 1) if old else 1
            tr.append(ch)
            pos = [(s, 1 / len(new)) for s in new]
            sz.append(len(new))

        if pos:
            n, r = 0, 0.0
            for sym, w in pos:
                if sym in pv.columns:
                    v = pv.loc[dt, sym]
                    if not pd.isna(v):
                        r += v * w
                        n += 1
            dr.append(r / n if n else 0)
        else:
            dr.append(0)

    ti = 0
    for i, dt in enumerate(all_dates):
        if dt.strftime("%Y-%m-%d") in rb_set and ti < len(tr):
            dr[i] -= tr[ti] * cost
            ti += 1

    strat = pd.Series(dr, index=all_dates)
    bench = pv.median(axis=1)
    met = metrics(strat, bench)
    met.update(
        num_rb=len(actual_rb),
        avg_pos=np.mean(sz) if sz else 0,
        avg_to=np.mean(tr) if tr else 0,
    )
    return strat, bench, met, actual_rb


def metrics(s, b):
    """绩效指标"""
    n, y = len(s), max(len(s) / 252, 0.1)
    cs, cb = (1 + s).cumprod(), (1 + b).cumprod()
    tr_s = cs.iloc[-1] if not pd.isna(cs.iloc[-1]) else 1.0
    tr_b = cb.iloc[-1] if not pd.isna(cb.iloc[-1]) else 1.0
    a_s = float(tr_s ** (1 / y) - 1) if tr_s > 0 else 0.0
    a_b = float(tr_b ** (1 / y) - 1) if tr_b > 0 else 0.0
    v_s = float(s.dropna().std() * np.sqrt(252)) if s.notna().sum() > 5 else 0.0
    v_b = float(b.dropna().std() * np.sqrt(252)) if b.notna().sum() > 5 else 0.0
    sh_s = a_s / v_s if v_s > 0 else 0
    sh_b = a_b / v_b if v_b > 0 else 0
    dd_s = (
        float((cs.dropna() / cs.dropna().expanding().max() - 1).min())
        if cs.notna().sum() > 0
        else 0.0
    )
    dd_b = (
        float((cb.dropna() / cb.dropna().expanding().max() - 1).min())
        if cb.notna().sum() > 0
        else 0.0
    )
    ex = s - b
    ce = (1 + ex).cumprod()
    a_ex = float(ce.iloc[-1] ** (1 / y) - 1)
    te = float(ex.std() * np.sqrt(252))
    ir = a_ex / te if te else 0
    mr = s.resample("ME").apply(lambda x: (1 + x).prod() - 1)
    return {
        "tr": float(cs.iloc[-1] - 1),
        "btr": float(cb.iloc[-1] - 1),
        "ar": a_s,
        "ba": a_b,
        "av": v_s,
        "bv": v_b,
        "sh": sh_s,
        "bs": sh_b,
        "dd": dd_s,
        "bdd": dd_b,
        "ir": ir,
        "ex": a_ex,
        "te": te,
        "wr": float((s > b).mean()),
        "nd": n,
        "yr": y,
        "mw": float((mr > 0).mean()),
    }


def report(s, b, met, regime, label, rb):
    """输出报告"""
    tag = label.strip().replace(" ", "_")
    print(f"\n  {'=' * 60}")
    print(f"  RESULTS {label}")
    print(f"  {'=' * 60}")
    print(
        f"  Period: {s.index[0].strftime('%Y-%m-%d')} -> {s.index[-1].strftime('%Y-%m-%d')}"
    )
    print(
        f"  Days: {met['nd']} ({met['yr']:.1f}y)  RB: {len(rb)}  Pos: {met.get('avg_pos', 0):.0f}"
    )
    print(
        f"  Return:    {met['ar']:>+9.2%}  Bench: {met['ba']:>+9.2%}  Excess: {met['ex']:>+9.2%}"
    )
    print(f"  Vol:       {met['av']:>9.2%}  Bench: {met['bv']:>9.2%}")
    print(f"  Sharpe:    {met['sh']:>9.3f}  Bench: {met['bs']:>9.3f}")
    print(f"  Max DD:    {met['dd']:>9.2%}  Bench: {met['bdd']:>9.2%}")
    print(f"  InfoRatio: {met['ir']:>9.3f}")
    print(f"  WinRate:   {met['wr']:>9.1%}")
    print(f"  MWinRate:  {met['mw']:>9.1%}")
    print(f"  AvgTO:     {met.get('avg_to', 0):>9.1%}")

    print("\n  Yearly:")
    print(f"  {'Year':>6} {'Strat':>9} {'Sharpe':>7} {'Bench':>9} {'Excess':>9}")
    for yr in range(s.index[0].year, s.index[-1].year + 1):
        sy, by = s[s.index.year == yr], b[b.index.year == yr]
        if len(sy) < 50:
            continue
        sa = (1 + sy).prod() ** (252 / len(sy)) - 1
        ba = (1 + by).prod() ** (252 / len(by)) - 1
        ss = sa / (sy.std() * np.sqrt(252)) if sy.std() > 0 else 0
        print(f"  {yr:>6} {sa:>+8.2%} {ss:>6.2f} {ba:>+8.2%} {sa - ba:>+8.2%}")

    if regime is not None:
        rm = regime.to_dict()
        print("\n  Regime:")
        for rg in ["LOW_VOL", "NORMAL", "HIGH_VOL"]:
            mk = (
                pd.Series(s.index).map(lambda d: rm.get(d.strftime("%Y-%m-%d"), ""))
                == rg
            )
            if mk.sum() < 5:
                continue
            sy, by = s[mk.values], b[mk.values]
            if len(sy) == 0:
                continue
            sa = (1 + sy).prod() ** (252 / len(sy)) - 1
            ba = (1 + by).prod() ** (252 / len(by)) - 1
            ss = sa / (sy.std() * np.sqrt(252)) if sy.std() > 0 else 0
            print(
                f"    {rg:<10}: {len(sy):>4d}d  Ret={sa:>+7.2%}  S={ss:.2f}  B={ba:>+7.2%}  E={sa - ba:>+7.2%}"
            )

    # Write files
    rp = os.path.join(OUT_DIR, f"report_{tag}.md")
    with open(rp, "w") as f:
        f.write(f"# Strategy Performance {label}\n\n")
        f.write(
            f"Period: {s.index[0].strftime('%Y-%m-%d')} -> {s.index[-1].strftime('%Y-%m-%d')}\n\n"
        )
        f.write("| Metric | Strategy | Benchmark | Excess |\n|---|---|---|---|\n")
        f.write(
            f"| Return | {met['ar']:+.2%} | {met['ba']:+.2%} | {met['ex']:+.2%} |\n"
        )
        f.write(f"| Vol | {met['av']:.2%} | {met['bv']:.2%} | - |\n")
        f.write(f"| Sharpe | {met['sh']:.3f} | {met['bs']:.3f} | - |\n")
        f.write(f"| Max DD | {met['dd']:.2%} | {met['bdd']:.2%} | - |\n")
        f.write(f"| IR | {met['ir']:.3f} | - | - |\n")
        f.write(f"| Win Rate | {met['wr']:.1%} | - | - |\n")
        f.write(f"| Rebalance | {len(rb)} | - | - |\n\n")
        f.write(
            "## Yearly\n\n| Year | Strat | Sharpe | Bench | Excess |\n|---|---|---|---|---|\n"
        )
        for yr in range(s.index[0].year, s.index[-1].year + 1):
            sy, by = s[s.index.year == yr], b[b.index.year == yr]
            if len(sy) < 50:
                continue
            sa = (1 + sy).prod() ** (252 / len(sy)) - 1
            ba = (1 + by).prod() ** (252 / len(by)) - 1
            ss = sa / (sy.std() * np.sqrt(252)) if sy.std() > 0 else 0
            f.write(f"| {yr} | {sa:+.2%} | {ss:.2f} | {ba:+.2%} | {sa - ba:+.2%} |\n")
    jp = os.path.join(OUT_DIR, f"metrics_{tag}.json")
    with open(jp, "w") as f:
        json.dump(met, f, indent=2, default=str)
    print(f"\n  Report: {rp}")


def main():
    T0 = time.time()
    T_S, T_E = "2018-01-01", "2025-12-31"
    O_S, O_E = "2026-01-01", "2026-07-03"
    HOLD, TOP = 20, 0.2

    print("=" * 60)
    print("  Multi-Factor Ranking Strategy v4")
    print("=" * 60)
    print(f"  Train: {T_S} -> {T_E}")
    print(f"  OOS:   {O_S} -> {O_E}")
    print(f"  Rebalance: every {HOLD}d, Top {TOP:.0%}")
    print(f"  Factors: {', '.join(COL_NAMES)}")

    # 1. Returns
    print(f"\n{'=' * 40}\n  STEP 1: Returns\n{'=' * 40}")
    all_ret, ret_pv = load_returns(T_S, O_E)

    # 2. Rebalance dates
    all_dates = list(ret_pv.index)
    rb_all = [d.strftime("%Y-%m-%d") for i, d in enumerate(all_dates) if i % HOLD == 0]
    print(f"  Rebalance candidates: {len(rb_all)}")

    # 3. Factors
    print(f"\n{'=' * 40}\n  STEP 2: Factors\n{'=' * 40}")
    fd = load_factors(rb_all)
    # Coverage
    for c in COL_NAMES:
        lc = c.lower()
        if lc in fd.columns:
            print(f"    {c:<30} {fd[lc].notna().mean():>6.1%}", flush=True)
        else:
            print(f"    {c:<30} MISSING", flush=True)

    # 4. Scores
    print(f"\n{'=' * 40}\n  STEP 3: Scores\n{'=' * 40}")
    scores = compute_scores(fd)
    print(f"  Scored dates: {len(scores)}")

    # 5. Regime
    print(f"\n{'=' * 40}\n  STEP 4: Regime\n{'=' * 40}")
    regime = detect_regime(ret_pv)

    # 6. Train BT
    train_rb = [d for d in rb_all if T_S <= d <= T_E]
    train_df = all_ret[all_ret["date"].between(T_S, T_E)]
    print(f"\n{'=' * 60}")
    print("  BACKTEST: TRAIN")
    bt_tr = run_bt(train_df, scores, train_rb, regime, TOP)
    strat_tr, bench_tr, m_tr, rb_tr = bt_tr
    report(strat_tr, bench_tr, m_tr, regime, " [TRAIN]", rb_tr)

    # 7. OOS BT
    oos_df = all_ret[all_ret["date"].between(O_S, O_E)]
    oos_dates = sorted(oos_df["date"].unique())
    oos_rb = [d.strftime("%Y-%m-%d") for i, d in enumerate(oos_dates) if i % HOLD == 0]
    print(f"\n{'=' * 60}")
    print("  BACKTEST: OOS")
    bt_oos = run_bt(oos_df, scores, oos_rb, regime, TOP)
    strat_oos, bench_oos, m_oos, rb_oos = bt_oos
    report(strat_oos, bench_oos, m_oos, regime, " [OOS]", rb_oos)

    # Summary
    print(
        f"  Train:  Ret={m_tr['ar']:+.2%} S={m_tr['sh']:.3f} DD={m_tr['dd']:.1%} IR={m_tr['ir']:.3f}"
    )
    print(
        f"  OOS:    Ret={m_oos['ar']:+.2%} S={m_oos['sh']:.3f} DD={m_oos['dd']:.1%} IR={m_oos['ir']:.3f}"
    )
    print(f"\n  Time: {time.time() - T0:.1f}s")
    print(f"  Output: {OUT_DIR}/")
    print(f"\n{'=' * 60}")
    print("  SUMMARY")
    print(f"{'=' * 60}")
    print(
        f"  Train:  Ret={m_tr['ar']:+.2%} S={m_tr['sh']:.3f} DD={m_tr['dd']:.1%} IR={m_tr['ir']:.3f}"
    )
    print(
        f"  OOS:    Ret={m_oos['ar']:+.2%} S={m_oos['sh']:.3f} DD={m_oos['dd']:.1%} IR={m_oos['ir']:.3f}"
    )
    print(f"\n  Time: {time.time() - T0:.1f}s")
    print(f"  Output: {OUT_DIR}/")


if __name__ == "__main__":
    main()
