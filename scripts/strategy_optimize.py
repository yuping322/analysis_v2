"""
网格优化：TeamCoin + CGO + CPV 策略参数调优

搜索维度：
  - top_k: [50, 100, 150, 200]
  - rebalance_days: [10, 20, 40]
  - weight schemes: equal / cgo_only / team_coin_only / cpv_only
  - with/without proxy
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

START = "2018-01-01"
END = "2025-12-31"
MAX_SYMBOLS = 2000

PROXY_FACTORS = [
    "liquidity_amihud",
    "flow_net_mom_20",
    "single_day_vpt",
    "volume_1m",
    "corr_c10_vol60",
]


def load_all(start: str, end: str, max_syms: int) -> dict:
    from analysis_v2.core import FactorCache

    cache = FactorCache()
    md = cache.load_market_panel(start, end)
    for k in ["close", "amount", "volume", "open"]:
        if k not in md:
            md[k] = md["close"].copy()

    close = md["close"]
    amount = md.get("amount", close)
    volume = md.get("volume", close)
    open_ = md.get("open", close)

    coverage = close.notna().sum()
    valid = coverage[coverage >= 200].index.tolist()
    avg_amt = amount[valid].mean(axis=0).sort_values(ascending=False)
    symbols = sorted(avg_amt.head(max_syms).index.tolist())

    for k in ["close", "amount", "volume", "open"]:
        md[k] = md[k][symbols].ffill().bfill().sort_index()

    # novel factors (vectorized)
    cr, vl, op = md["close"], md["volume"], md["open"]
    intra_ret = cr / op - 1.0
    vol20 = intra_ret.rolling(20, min_periods=10).std()
    ret20 = intra_ret.rolling(20, min_periods=10).mean()
    flag = vol20.gt(vol20.median(axis=1), axis=0).astype(float) * 2 - 1
    novel = {
        "team_coin_cond_mom": (ret20 * flag).rank(axis=1, pct=True),
        "cpv_pv_corr": (-cr.rolling(20, min_periods=10).corr(vl)).rank(
            axis=1, pct=True
        ),
        "cgo": ((cr / cr.rolling(20, min_periods=10).mean() - 1.0) * -1.0).rank(
            axis=1, pct=True
        ),
    }

    # proxy factors
    proxy = {}
    for fname in PROXY_FACTORS:
        try:
            df = cache.get(fname, start, end)
            if df is not None and not df.empty:
                common = [s for s in symbols if s in df.columns]
                p = df[common].sort_index()
                p = (
                    p.reindex(index=close.index, columns=close.columns)
                    .ffill()
                    .bfill()
                    .fillna(0.5)
                )
                proxy[fname] = p.rank(axis=1, pct=True)
        except Exception:
            pass

    return {
        "close": md["close"],
        "symbols": symbols,
        "novel": novel,
        "proxy": proxy,
        "max_syms": max_syms,
    }


def bt(
    factor_panels: dict[str, pd.DataFrame],
    close: pd.DataFrame,
    top_k: int,
    rebal: int,
    name: str = "",
) -> dict:
    fwd = close.shift(-rebal) / close - 1.0
    n = len(factor_panels)
    if n == 0:
        return {"name": name, "error": "no factors"}

    processed = {}
    for fname, panel in factor_panels.items():
        p = (
            panel.reindex(index=close.index, columns=close.columns)
            .ffill()
            .bfill()
            .fillna(0.5)
        )
        if "cgo" in fname.lower():
            p = 1.0 - p
        processed[fname] = p

    rd = close.index[::rebal]
    if len(rd) and rd[0] != close.index[0]:
        rd = close.index[[0]] + rd

    dr = pd.Series(index=close.index, dtype=float)
    ic_list = []
    w = 1.0 / n

    for i, d in enumerate(rd):
        if d not in close.index:
            continue
        pe = rd[i + 1] if i + 1 < len(rd) else close.index[-1]
        score = pd.Series(0.0, index=close.columns)
        for _, p in processed.items():
            s = (p.loc[d] if d in p.index else pd.Series(dtype=float)).dropna()
            if len(s) < 50:
                continue
            score.loc[s.index] += s.values * w
        score = score.dropna()
        if len(score) < top_k:
            continue
        picks = score.nlargest(top_k).index
        period = close.index[(close.index >= d) & (close.index < pe)]
        if len(period) <= 1:
            continue
        port = close.loc[period, picks].pct_change(fill_method=None).mean(axis=1)
        dr.loc[period] = port
        fr = fwd.loc[d] if d in fwd.index else pd.Series(dtype=float)
        common = score.dropna().align(fr, join="inner")
        if len(common[0]) >= 20:
            from scipy.stats import spearmanr

            ic, _ = spearmanr(common[0], common[1])
        else:
            ic = np.nan
        ic_list.append(ic)

    dr = dr.dropna()
    if len(dr) < 20:
        return {"name": name, "error": f"days={len(dr)}"}
    cum = (1 + dr).cumprod()
    tr = float(cum.iloc[-1] - 1)
    ny = len(dr) / 252
    ar = (1 + tr) ** (1 / ny) - 1 if ny > 0 else 0
    av = float(dr.std() * np.sqrt(252))
    sp = ar / av if av > 0 else 0
    peak = cum.expanding().max()
    dd = (cum - peak) / peak
    md = float(dd.min())
    ca = ar / abs(md) if md < 0 else 0
    wr = float((dr > 0).mean())
    icm = float(np.nanmean(ic_list)) if ic_list else 0

    return {
        "name": name,
        "ann_return": round(ar, 6),
        "sharpe": round(sp, 4),
        "max_dd": round(md, 6),
        "calmar": round(ca, 4),
        "win_rate": round(wr, 4),
        "avg_ic": round(icm, 4),
        "n_trades": len(rd),
    }


def main():
    t0 = time.time()
    print("=" * 72)
    print("  网格搜索: TeamCoin + CGO + CPV 最优参数")
    print(f"  {START} ~ {END} | Top-{MAX_SYMBOLS}", flush=True)
    print("=" * 72)

    data = load_all(START, END, MAX_SYMBOLS)
    close = data["close"]
    novel, proxy = data["novel"], data["proxy"]
    print(
        f"  close: {close.shape}, novel: {list(novel.keys())}, proxy: {list(proxy.keys())}"
    )

    param_grid = [
        (top_k, rebal, top_k, rebal)
        for top_k in [50, 100, 150, 200]
        for rebal in [10, 20, 40]
    ]

    # Weight schemes
    weight_sets = {
        "CGO_only": {"cgo": novel["cgo"]},
        "CPV_only": {"cpv": novel["cpv_pv_corr"]},
        "TeamCoin_only": {"tc": novel["team_coin_cond_mom"]},
        "Novel3": novel,
        "Novel3+CGOx2": {**novel, "cgo_x2": novel["cgo"]},
        "Novel3+Proxy5": {**novel, **proxy},
        "CGO+CPV": {"cgo": novel["cgo"], "cpv": novel["cpv_pv_corr"]},
        "CGO+TeamCoin": {"cgo": novel["cgo"], "tc": novel["team_coin_cond_mom"]},
    }

    results = []
    total = len(param_grid) * len(weight_sets)
    count = 0

    for top_k, rebal, _, _ in param_grid:
        for ws_name, ws_panels in weight_sets.items():
            count += 1
            label = f"{ws_name}_k{top_k}_d{rebal}"
            r = bt(ws_panels, close, top_k, rebal, name=label)
            if "error" in r:
                continue
            r["top_k"] = top_k
            r["rebal_days"] = rebal
            r["ws_name"] = ws_name
            results.append(r)

    # Show top-20
    print(f"\n  {len(results)} of {total} combos succeeded\n")
    results.sort(key=lambda x: -x["sharpe"])
    print(
        f"{'Rank':<5} {'Weight':<20} {'k':<5} {'d':<4} {'AnnRet':>8} {'Sharpe':>7} {'MaxDD':>7} {'Calmar':>7} {'Win':>5} {'IC':>5}"
    )
    print("-" * 76)
    for i, r in enumerate(results[:30]):
        print(
            f"{i + 1:<5} {r['ws_name']:<20} {r['top_k']:<5} {r['rebal_days']:<4} "
            f"{r['ann_return']:>+7.2%} {r['sharpe']:>7.3f} {r['max_dd']:>6.2%} "
            f"{r['calmar']:>7.3f} {r['win_rate']:>4.1%} {r['avg_ic']:>+5.3f}"
        )

    # Best per category
    print("\n  Best per weight scheme:\n")
    print(
        f"{'Weight':<20} {'Best_k':<5} {'Best_d':<5} {'AnnRet':>8} {'Sharpe':>7} {'MaxDD':>7} {'Calmar':>7}"
    )
    print("-" * 65)
    for ws_name in weight_sets:
        ws_results = [r for r in results if r["ws_name"] == ws_name]
        if not ws_results:
            continue
        best = max(ws_results, key=lambda x: x["sharpe"])
        print(
            f"{ws_name:<20} {best['top_k']:<5} {best['rebal_days']:<5} "
            f"{best['ann_return']:>+7.2%} {best['sharpe']:>7.3f} "
            f"{best['max_dd']:>6.2%} {best['calmar']:>7.3f}"
        )

    elapsed = time.time() - t0
    print(f"\n  Total: {elapsed:.0f}s")

    out = {"elapsed_seconds": elapsed, "results": results}
    p = Path("data_cache/temp/research/team_coin_grid.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"  Saved: {p}")


if __name__ == "__main__":
    main()
