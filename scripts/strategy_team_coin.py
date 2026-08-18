"""
策略：TeamCoin + CGO简化版 + CPV + Proxy-Prod
2018-01 ~ 2025-12, 全A股流动性Top-2000, 20日调仓

流程:
  1. FactorCache 加载 OHLCV + consolidated 因子
  2. 内存计算 3 条新因子（简化 CGO）
  3. 回测：多策略对比
  4. 输出 JSON 报告
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

import analysis_v2.factors.capital_gain_overhang
import analysis_v2.factors.cpv
import analysis_v2.factors.jk2bt  # noqa
from analysis_v2.core import FactorCache
from analysis_v2.data.context import DataSourceContext
from analysis_v2.factors import FactorRegistry

START = "2018-01-01"
END = "2025-12-31"
MAX_SYMBOLS = 2000

# proxy factors that exist in consolidated_v3
PROXY_FACTORS = [
    "liquidity_amihud",
    "flow_net_mom_20",
    "single_day_vpt",
    "volume_1m",
    "corr_c10_vol60",
]


def get_universe(close: pd.DataFrame, amount: pd.DataFrame) -> list[str]:
    coverage = close.notna().sum()
    valid = coverage[coverage >= 200].index.tolist()
    avg_amt = amount[valid].mean(axis=0).sort_values(ascending=False)
    return sorted(avg_amt.head(MAX_SYMBOLS).index.tolist())


def compute_novel(symbols: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
    ds = DataSourceContext.get_data_source()
    panels = {}
    # team_coin and cpv use vectorized compute_batch
    for name in ["team_coin_cond_mom", "cpv_pv_corr"]:
        f = FactorRegistry.get(name)
        t0 = time.time()
        try:
            df = f.compute_batch(
                symbols, end_date=end, start_date=start, data_source=ds
            )
            if df is not None and not df.empty:
                panels[name] = df.sort_index()
                print(f"  {name}: {df.shape}  {time.time() - t0:.0f}s")
        except Exception as e:
            print(f"  {name}: FAIL {e}")
    # CGO simplified (jk2bt version) - also vectorized
    f = FactorRegistry.get("cgo_capital_gain_overhang")
    t0 = time.time()
    try:
        df = f.compute_batch(symbols, end_date=end, start_date=start, data_source=ds)
        if df is not None and not df.empty:
            panels["cgo_capital_gain_overhang"] = df.sort_index()
            print(f"  cgo_capital_gain_overhang: {df.shape}  {time.time() - t0:.0f}s")
    except Exception as e:
        print(f"  cgo_capital_gain_overhang: FAIL {e}")
    return panels


def load_proxy(start: str, end: str, symbols: list[str]) -> dict[str, pd.DataFrame]:
    cache = FactorCache()
    # use FactorCache.get_many for consolidated factors
    panels = {}
    for fname in PROXY_FACTORS:
        t0 = time.time()
        try:
            df = cache.get(fname, start, end)
            if df is not None and not df.empty:
                # intersect with target symbols
                common = [s for s in symbols if s in df.columns]
                panels[fname] = df[common].sort_index()
                print(f"  {fname}: {panels[fname].shape}  {time.time() - t0:.0f}s")
            else:
                print(f"  {fname}: empty")
        except Exception as e:
            print(f"  {fname}: FAIL {e}")
    return panels


def backtest(
    factor_panels: dict[str, pd.DataFrame],
    close: pd.DataFrame,
    start: str,
    end: str,
    top_k: int = 100,
    rebalance_days: int = 20,
    cgo_sign: float = -1.0,
    name: str = "strategy",
) -> dict:
    close = close.loc[start:end].copy()
    fwd = close.shift(-rebalance_days) / close - 1.0

    factor_list = list(factor_panels.items())
    n_fac = len(factor_list)
    if n_fac == 0:
        return {"name": name, "error": "no factors"}

    # rank all factor panels cross-sectionally
    processed = {}
    for fname, panel in factor_panels.items():
        p = panel.reindex(index=close.index, columns=close.columns).ffill().bfill()
        if "cgo" in fname.lower():
            p = p * cgo_sign
        processed[fname] = p.rank(axis=1, pct=True)

    rebal_dates = close.index[::rebalance_days]
    if len(rebal_dates) and rebal_dates[0] != close.index[0]:
        rebal_dates = close.index[[0]] + rebal_dates

    daily_ret = pd.Series(index=close.index, dtype=float)
    ic_list = []
    trades = []

    for i, d in enumerate(rebal_dates):
        if d not in close.index:
            continue
        period_end = rebal_dates[i + 1] if i + 1 < len(rebal_dates) else close.index[-1]

        score = pd.Series(0.0, index=close.columns)
        for fname, p in processed.items():
            series = p.loc[d] if d in p.index else pd.Series(dtype=float)
            series = series.dropna()
            if len(series) < 50:
                continue
            score.loc[series.index] += series.values * (1.0 / n_fac)

        score = score.dropna()
        if len(score) < top_k:
            continue

        picks = score.nlargest(top_k).index
        period = close.index[(close.index >= d) & (close.index < period_end)]
        if len(period) <= 1:
            continue

        port = close.loc[period, picks].pct_change(fill_method=None).mean(axis=1)
        daily_ret.loc[period] = port

        fr = fwd.loc[d] if d in fwd.index else pd.Series(dtype=float)
        common = score.dropna().align(fr, join="inner")
        if len(common[0]) >= 20:
            from scipy.stats import spearmanr

            ic, _ = spearmanr(common[0], common[1])
        else:
            ic = np.nan
        ic_list.append(ic)
        trades.append(
            {
                "date": str(d.date()),
                "n": len(picks),
                "ic": round(float(ic) if not np.isnan(ic) else 0, 4),
            }
        )

    daily_ret = daily_ret.dropna()
    if len(daily_ret) < 20:
        return {"name": name, "error": f"insufficient data: {len(daily_ret)} days"}

    cum = (1 + daily_ret).cumprod()
    total_ret = cum.iloc[-1] - 1
    ny = len(daily_ret) / 252
    ann_ret = (1 + total_ret) ** (1 / ny) - 1 if ny > 0 else 0
    ann_vol = daily_ret.std() * np.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
    peak = cum.expanding().max()
    dd = (cum - peak) / peak
    max_dd = dd.min()
    calmar = ann_ret / abs(max_dd) if max_dd < 0 else 0
    win_rate = (daily_ret > 0).mean()
    ic_mean = float(np.nanmean(ic_list)) if ic_list else 0.0

    return {
        "name": name,
        "ann_return": round(ann_ret, 6),
        "sharpe": round(sharpe, 4),
        "max_dd": round(max_dd, 6),
        "ann_vol": round(ann_vol, 6),
        "total_return": round(total_ret, 6),
        "calmar": round(calmar, 4),
        "win_rate": round(win_rate, 4),
        "avg_ic": round(ic_mean, 4),
        "n_trades": len(trades),
    }


def main():
    t0 = time.time()
    print("=" * 70)
    print("  TeamCoin + CGO(简化版) + CPV + Proxy-Prod 综合策略")
    print(f"  {START} ~ {END} | {MAX_SYMBOLS} stocks | 20d rebal | Top-100")
    print("=" * 70)

    # 1. Market data
    print("\n[1] Loading market data...")
    cache = FactorCache()
    ohlcv = cache.load_market_panel(START, END)
    close, amount = ohlcv["close"], ohlcv.get("amount", ohlcv["close"])
    print(f"  close: {close.shape}")

    symbols = get_universe(close, amount)
    close = close[symbols]
    amount = amount[symbols] if "amount" in ohlcv else close.copy()
    print(f"  Universe: {len(symbols)} stocks")

    # 2. Novel factors
    print("\n[2] Computing novel factors...")
    novel = compute_novel(symbols, START, END)
    print(f"  Novel factors ready: {list(novel.keys())}")

    # 3. Proxy factors from cache
    print("\n[3] Loading proxy factors from FactorCache...")
    proxy = load_proxy(START, END, symbols)
    print(f"  Proxy factors ready: {list(proxy.keys())}")

    # 4. Backtest strategies
    print("\n[4] Running backtests...\n")

    strategy_defs = [
        ("S1 新3因子等权", novel),
        ("S2 代理5因子等权", proxy),
    ]
    if novel and proxy:
        strategy_defs.append(("S3 全部8因子等权", {**novel, **proxy}))

    # also test each novel factor alone
    for fname in novel:
        strategy_defs.append((f"S4_{fname[:20]}", {fname: novel[fname]}))

    results = []
    for label, panels in strategy_defs:
        if len(panels) == 0:
            continue
        r = backtest(panels, close, START, END, name=label)
        if "error" in r:
            print(f"  {label:<28}: FAIL {r['error']}")
            continue
        results.append(r)
        print(
            f"  {label:<28}: Ann {r['ann_return']:>+7.2%}  Sharpe {r['sharpe']:.3f}  "
            f"MaxDD {r['max_dd']:>6.2%}  Calmar {r['calmar']:.3f}  "
            f"Win {r['win_rate']:.1%}  IC {r['avg_ic']:+.3f}"
        )

    # Summary
    print("\n" + "=" * 70)
    print("  Performance Summary (sorted by Sharpe)")
    print("=" * 70)
    cols = [
        "name",
        "ann_return",
        "sharpe",
        "max_dd",
        "calmar",
        "win_rate",
        "avg_ic",
        "n_trades",
    ]
    header = f"{'Strategy':<28} {'AnnRet':>8} {'Sharpe':>7} {'MaxDD':>7} {'Calmar':>7} {'Win':>6} {'AvgIC':>6} {'Trades':>6}"
    print(header)
    print("-" * 75)
    for r in sorted(results, key=lambda x: -x["sharpe"]):
        print(
            f"{r['name']:<28} {r['ann_return']:>+7.2%} {r['sharpe']:>7.3f} "
            f"{r['max_dd']:>6.2%} {r['calmar']:>7.3f} {r['win_rate']:>5.1%} "
            f"{r['avg_ic']:>+5.3f} {r['n_trades']:>6d}"
        )

    elapsed = time.time() - t0
    print(f"\n  Total: {elapsed:.0f}s")

    # Save
    out = {
        "elapsed_seconds": elapsed,
        "config": {
            "start": START,
            "end": END,
            "max_symbols": MAX_SYMBOLS,
            "proxy_factors": PROXY_FACTORS,
        },
        "results": results,
    }
    from pathlib import Path

    p = Path("data_cache/temp/research/team_coin_result.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\n  Saved to {p}")


if __name__ == "__main__":
    main()
