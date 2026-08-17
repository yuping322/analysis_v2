"""
最佳策略深度分析 + 报告
CPV 50/40d 夏普 2.552
CGO+CPV 50/10d 年化 35.7%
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


def load_all(start: str, end: str, max_syms: int) -> dict:
    from analysis_v2.core import FactorCache

    cache = FactorCache()
    md = cache.load_market_panel(start, end)
    close, volume, open_ = (
        md["close"],
        md.get("volume", md["close"]),
        md.get("open", md["close"]),
    )

    coverage = close.notna().sum()
    valid = coverage[coverage >= 200].index.tolist()
    avg_amt = md.get("amount", close)[valid].mean(axis=0).sort_values(ascending=False)
    symbols = sorted(avg_amt.head(max_syms).index.tolist())
    close = close[symbols].ffill().bfill().sort_index()
    volume = (
        volume[symbols].ffill().bfill().sort_index()
        if md.get("volume") is not None
        else close.copy()
    )
    open_ = (
        open_[symbols].ffill().bfill().sort_index()
        if md.get("open") is not None
        else close.copy()
    )

    intra_ret = close / open_ - 1.0
    vol20 = intra_ret.rolling(20, min_periods=10).std()
    ret20 = intra_ret.rolling(20, min_periods=10).mean()
    flag = vol20.gt(vol20.median(axis=1), axis=0).astype(float) * 2 - 1
    novel = {
        "team_coin_cond_mom": (ret20 * flag).rank(axis=1, pct=True),
        "cpv": (-close.rolling(20, min_periods=10).corr(volume)).rank(axis=1, pct=True),
        "cgo": ((close / close.rolling(20, min_periods=10).mean() - 1.0) * -1.0).rank(
            axis=1, pct=True
        ),
    }
    return {"close": close, "novel": novel, "symbols": symbols}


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
    picks_history = {}  # date -> n_picks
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
        picks_history[str(d.date())] = len(picks)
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
    ic_std = float(np.nanstd(ic_list)) if ic_list else 0
    ic_ir = icm / ic_std * np.sqrt(252) if ic_std > 0 else 0

    # year-by-year breakdown
    dr_s = dr.groupby(dr.index.year).apply(lambda x: (1 + x).prod() - 1)
    yby = {str(k): round(float(v), 6) for k, v in dr_s.items()}

    # max dd period
    dd_peak = cum.expanding().max()
    dd_series = (cum - dd_peak) / dd_peak
    dd_min_idx = dd_series.idxmin()
    dd_from = (
        dd_series[:dd_min_idx].idxmax()
        if not dd_series[:dd_min_idx].empty
        else close.index[0]
    )

    return {
        "name": name,
        "ann_return": round(ar, 6),
        "sharpe": round(sp, 4),
        "max_dd": round(md, 6),
        "max_dd_from": str(dd_from.date()),
        "max_dd_to": str(dd_min_idx.date()),
        "calmar": round(ca, 4),
        "win_rate": round(wr, 4),
        "avg_ic": round(icm, 4),
        "ic_std": round(ic_std, 4),
        "ic_ir": round(ic_ir, 4),
        "n_trades": len(rd),
        "year_by_year": yby,
        "total_return": round(tr, 6),
        "ann_vol": round(av, 6),
    }


def main():
    t0 = time.time()
    print("=" * 72)
    print("  最佳策略深度分析", flush=True)
    print("=" * 72)

    data = load_all(START, END, MAX_SYMBOLS)
    close = data["close"]
    novel = data["novel"]

    strategies = [
        ("CGO+CPV 50/10d", {"cgo": novel["cgo"], "cpv": novel["cpv"]}, 50, 10),
        ("CPV_only 50/40d", {"cpv": novel["cpv"]}, 50, 40),
        ("CGO+CPV 50/40d", {"cgo": novel["cgo"], "cpv": novel["cpv"]}, 50, 40),
        ("Novel3 50/40d", novel, 50, 40),
        ("Novel3+CGOx2 50/40d", {**novel, "cgo_x2": novel["cgo"]}, 50, 40),
        ("CGO_only 50/20d", {"cgo": novel["cgo"]}, 50, 20),
    ]

    results = []
    for name, panels, top_k, rebal in strategies:
        r = bt(panels, close, top_k, rebal, name=name)
        if "error" in r:
            print(f"  {name:<30}: FAIL {r['error']}")
            continue
        results.append(r)
        print(f"\n  {name:<30}")
        print(
            f"    年化: {r['ann_return']:>+7.2%}  夏普: {r['sharpe']:.3f}  "
            f"回撤: {r['max_dd']:>6.2%}  Calmar: {r['calmar']:.3f}"
        )
        print(f"    最大回撤 {r['max_dd_from']} ~ {r['max_dd_to']}")
        print(
            f"    年胜率: {r['win_rate']:.1%}  IC Mean: {r['avg_ic']:+.3f}  IC IR: {r['ic_ir']:.2f}"
        )
        print("    分年收益: ", end="")
        yby_items = sorted(r["year_by_year"].items())
        for yr, ret in yby_items:
            print(f"{yr}={ret:+.1%} ", end="")
        print()

    # Summary table
    print("\n" + "=" * 72)
    print("  Best Strategies Summary (sorted by Sharpe)")
    print("=" * 72)
    cols = ["ann_return", "sharpe", "max_dd", "calmar", "win_rate", "avg_ic", "ic_ir"]
    fmt = f"{'Strategy':<25} {'AnnRet':>8} {'Sharpe':>7} {'MaxDD':>7} {'Calmar':>7} {'Win':>5} {'IC':>6} {'IC_IR':>6}"
    print(fmt)
    print("-" * 75)
    for r in sorted(results, key=lambda x: -x["sharpe"]):
        print(
            f"{r['name']:<25} {r['ann_return']:>+7.2%} {r['sharpe']:>7.3f} "
            f"{r['max_dd']:>6.2%} {r['calmar']:>7.3f} {r['win_rate']:>4.1%} "
            f"{r['avg_ic']:>+5.3f} {r['ic_ir']:>5.1f}"
        )

    print(f"\n  Total: {time.time() - t0:.0f}s")

    # Save
    out = {"results": results}
    p = Path("data_cache/temp/research/team_coin_best.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"  Saved: {p}")


if __name__ == "__main__":
    main()
