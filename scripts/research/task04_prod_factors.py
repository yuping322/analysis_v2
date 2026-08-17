"""Task 04: P6 prod_* 因子管道计算 + 对标回测.

简化计算（从 close/volume 面板推）：
  - prod_low_close_var = -close.rolling(20).var() → rank_pct
  - prod_low_volume_var = -volume.rolling(20).var() → rank_pct
  - prod_low_turnover_20d = adv20; -(volume/adv20).rolling(20).mean() → rank_pct
  - prod_close_rank_std = cross-section rank(0-1)*100 → rolling(15).std → rank_pct → 取负

P6 权重: [0.30, 0.25, 0.25, 0.20]
对比: P6, ML_S3_LiqOnly, Fusion_RiskParity, ML_S1_YoyOnly, 市场等权
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache

OUT = Path("data_cache/temp/research/task04_prod_factors")
START = "2018-01-01"
END = "2025-12-31"
TOP_K = 30
REBAL_DAYS = 20
COST_BP = 3
MIN_STOCKS = 200


# ── helpers ──────────────────────────────────────────────────────────────


def rank_pct(df: pd.DataFrame) -> pd.DataFrame:
    return df.rank(axis=1, pct=True)


def safe_get(cache: FactorCache, name: str) -> pd.DataFrame:
    try:
        p = cache.get(name, START, END)
        if p is not None and not p.empty and p.notna().sum().sum() > 0:
            print(f"  {name}: {p.shape}", flush=True)
            return p
    except Exception as e:
        print(f"  {name}: ERROR {e}", flush=True)
    return pd.DataFrame()


# ── prod_* 因子计算 ──────────────────────────────────────────────────────


def compute_prod_factors(
    close: pd.DataFrame, volume: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """Return dict {name: panel(date × symbol)} with values already rank_pct'd."""
    factors = {}

    # prod_low_close_var: -close.rolling(20).var() → rank_pct
    v = -close.rolling(20, min_periods=5).var()
    factors["prod_low_close_var"] = rank_pct(v)

    # prod_low_volume_var: -volume.rolling(20).var() → rank_pct
    v = -volume.rolling(20, min_periods=5).var()
    factors["prod_low_volume_var"] = rank_pct(v)

    # prod_low_turnover_20d: adv20; -(volume/adv20).rolling(20).mean() → rank_pct
    adv20 = volume.rolling(20, min_periods=5).mean()
    turn = (volume / adv20.replace(0, np.nan)).rolling(20, min_periods=5).mean()
    factors["prod_low_turnover_20d"] = rank_pct(-turn)

    # prod_close_rank_std: cross-section rank(0-1)*100 → rolling(15).std → rank_pct → 取负
    cs_rank = close.rank(axis=1, pct=True) * 100.0
    std15 = cs_rank.rolling(15, min_periods=5).std()
    factors["prod_close_rank_std"] = rank_pct(-std15)

    for name, f in factors.items():
        print(f"  computed {name}: {f.shape}", flush=True)
    return factors


# ── ML / 对比因子加载 ──────────────────────────────────────────────────


def _load_panel_group(
    cache: FactorCache, names: list[str], label: str
) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for n in names:
        p = safe_get(cache, n)
        if not p.empty:
            out[n] = p
    print(f"  {label}: {len(out)}/{len(names)} factors loaded", flush=True)
    return out


# ── 策略组合 ────────────────────────────────────────────────────────────


def composite_weighted(
    factors: dict[str, pd.DataFrame],
    weights: dict[str, float],
) -> pd.DataFrame:
    ps = []
    for name, w in weights.items():
        f = factors.get(name)
        if f is None or f.empty:
            continue
        ps.append(w * rank_pct(f))
    if not ps:
        return pd.DataFrame()
    base = ps[0]
    cols = sorted(base.columns)
    idx = base.index
    for p in ps[1:]:
        cols = sorted(set(cols) & set(p.columns))
        idx = idx.intersection(p.index)
    if len(cols) < MIN_STOCKS or len(idx) < 60:
        return pd.DataFrame()
    result = pd.DataFrame(0.0, index=idx, columns=cols)
    for p in ps:
        result += p.reindex(index=idx, columns=cols).fillna(0.0)
    return result


def composite_equal(factors: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return composite_weighted(factors, {k: 1.0 / len(factors) for k in factors})


# ── 回测引擎 ────────────────────────────────────────────────────────────


def backtest(
    composite: pd.DataFrame,
    fwd_ret: pd.DataFrame,
) -> dict:
    if composite.empty:
        return _empty_result()
    dates = sorted(composite.index.intersection(fwd_ret.index))
    if len(dates) < 60:
        return _empty_result()
    cpb = COST_BP / 10000.0
    daily = pd.Series(0.0, index=dates, dtype=float)
    pos: set[str] | None = None
    rebal_cnt = 0
    turnover_sum = 0.0

    for i, dt in enumerate(dates):
        is_rebal = i % REBAL_DAYS == 0
        if is_rebal:
            fv = composite.loc[dt].dropna()
            rv = fwd_ret.loc[dt]
            common = fv.index.intersection(rv.dropna().index)
            if len(common) < TOP_K:
                daily[dt] = np.nan
                pos = None
                continue
            new_pos = set(fv[common].nlargest(TOP_K).index)
            if pos is not None:
                turnover_sum += (
                    len(new_pos.symmetric_difference(pos)) / 2 / max(TOP_K, 1)
                )
            pos = new_pos
            rebal_cnt += 1
        if pos is None or not pos:
            daily[dt] = np.nan
            continue
        rv = fwd_ret.loc[dt]
        holders = [s for s in pos if s in rv.index and not np.isnan(rv[s])]
        if not holders:
            daily[dt] = 0.0
            continue
        gross = float(rv[holders].mean())
        if is_rebal and rebal_cnt > 1:
            avg_turn = turnover_sum / max(rebal_cnt - 1, 1)
            gross -= 2 * cpb * avg_turn
        daily[dt] = gross

    ret = daily.dropna()
    return _calc_stats(ret, turnover_sum, rebal_cnt)


def _empty_result() -> dict:
    return {
        "ann_ret": 0.0,
        "sharpe": 0.0,
        "mdd": 0.0,
        "n_days": 0,
        "win_rate": 0.0,
        "avg_turnover": 0.0,
        "ic_mean": 0.0,
        "ir": 0.0,
    }


def _calc_stats(ret: pd.Series, turnover_sum: float, rebal_cnt: int) -> dict:
    n = len(ret)
    if n < 60:
        return _empty_result()
    ann = float(np.exp(np.log1p(ret).sum() * 252 / n) - 1)
    std = float(ret.std())
    sharpe = float(ret.mean() / std * np.sqrt(252)) if std > 1e-10 else 0.0
    cum = np.cumprod(1 + ret.values)
    peak = np.maximum.accumulate(cum)
    mdd = float(np.min((cum - peak) / peak))
    win = float((ret > 0).mean())
    avg_turn = float(turnover_sum / max(rebal_cnt - 1, 1)) if rebal_cnt > 1 else 0.0
    return {
        "ann_ret": ann,
        "sharpe": sharpe,
        "mdd": mdd,
        "n_days": n,
        "win_rate": win,
        "avg_turnover": avg_turn,
    }


# ── 逐年回测 ────────────────────────────────────────────────────────────


def backtest_yearly(
    composite: pd.DataFrame,
    fwd_ret: pd.DataFrame,
    label: str,
) -> dict[str, dict]:
    yearly = {}
    for yr in range(2018, 2026):
        sub_c = (
            composite.loc[composite.index.year == yr]
            if yr in composite.index.year
            else pd.DataFrame()
        )
        sub_r = fwd_ret.loc[fwd_ret.index.year == yr]
        if sub_c.empty or sub_r.empty:
            continue
        r = backtest(sub_c, sub_r)
        if r["n_days"] > 0:
            yearly[str(yr)] = r
            print(
                f"  {label} {yr}: Ann={r['ann_ret']:.2%} Sharpe={r['sharpe']:.2f}",
                flush=True,
            )
    return yearly


# ── 报告 ────────────────────────────────────────────────────────────────


def write_report(
    total: dict[str, dict],
    yearly: dict[str, dict[str, dict]],
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, r in total.items():
        rows.append(
            {
                "Strategy": name,
                "AnnRet": f"{r['ann_ret']:.2%}",
                "Sharpe": f"{r['sharpe']:.3f}",
                "MDD": f"{r['mdd']:.2%}",
                "WinRate": f"{r['win_rate']:.1%}",
                "N_days": r["n_days"],
                "Turnover": f"{r['avg_turnover']:.1%}",
                "IC1d": f"{r.get('ic_mean', 0):.4f}",
                "IR1d": f"{r.get('ir', 0):.2f}",
            }
        )
    rows.sort(key=lambda x: float(x["Sharpe"]), reverse=True)

    lines = [
        "# Task 04: P6 prod_* 因子对标回测\n\n",
        f"**时间**: {datetime.now(tz=timezone.utc).isoformat()}\n\n",
        f"**区间**: {START} ~ {END} | Top {TOP_K} | 每 {REBAL_DAYS}d 调仓 | 成本 {COST_BP}bp\n\n",
        "P6 因子权重: prod_low_close_var=0.30, prod_low_volume_var=0.25, "
        "prod_low_turnover_20d=0.25, prod_close_rank_std=0.20\n\n",
        "## 汇总绩效\n\n",
        "| Rank | Strategy | AnnRet | Sharpe | MDD | WinRate | Turnover | N_days |\n",
        "|:---:|:---|---:|---:|---:|---:|---:|---:|\n",
    ]
    for i, r in enumerate(rows):
        ann_v = float(r["AnnRet"].strip("%"))
        mdd_v = float(r["MDD"].strip("%"))
        lines.append(
            f"| {i + 1} | {r['Strategy']} | {r['AnnRet']} | {r['Sharpe']} | {r['MDD']} | "
            f"{r['WinRate']} | {r['Turnover']} | {r['N_days']} |\n"
        )

    lines.append("\n## 逐年 Sharpe 对比\n\n")
    strategies = sorted(
        yearly.keys(), key=lambda s: total.get(s, {}).get("sharpe", 0), reverse=True
    )
    years = sorted({yr for vy in yearly.values() for yr in vy})
    header = "| Year | " + " | ".join(s for s in strategies) + " |\n"
    sep = "|:---|" + "---:|" * len(strategies) + "\n"
    lines.append(header)
    lines.append(sep)
    for yr in years:
        vals = []
        for s in strategies:
            v = yearly.get(s, {}).get(yr, {}).get("sharpe", None)
            vals.append(f"{v:.2f}" if v is not None else "—")
        lines.append(f"| {yr} | " + " | ".join(vals) + " |\n")

    for s in strategies:
        anns = [
            f"{yearly.get(s, {}).get(yr, {}).get('ann_ret', 0):+.1%}"
            if yearly.get(s, {}).get(yr, {}).get("ann_ret")
            else "—"
            for yr in years
        ]
        lines.append(
            f"\n### {s} 年化收益\n| {' | '.join(years)} |\n| {' | '.join('---:' for _ in years)} |\n| {' | '.join(anns)} |\n"
        )

    (out_dir / "report.md").write_text("".join(lines), encoding="utf-8")
    print(f"  Report: {out_dir / 'report.md'}", flush=True)

    total_out = {k: dict(v.items()) for k, v in total.items()}
    yearly_out = {s: dict(v.items()) for s, v in yearly.items()}
    (out_dir / "result.json").write_text(
        json.dumps(
            {"total": total_out, "yearly": yearly_out},
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )


def _benchmark(fwd_ret: pd.DataFrame) -> dict:
    bench_ret = fwd_ret.mean(axis=1).dropna()
    n = len(bench_ret)
    ann = float(np.exp(np.log1p(bench_ret).sum() * 252 / n) - 1)
    std = float(bench_ret.std())
    sharpe = float(bench_ret.mean() / std * np.sqrt(252)) if std > 1e-10 else 0.0
    cum = np.cumprod(1 + bench_ret.values)
    peak = np.maximum.accumulate(cum)
    return {
        "ann_ret": ann,
        "sharpe": sharpe,
        "mdd": float(np.min((cum - peak) / peak)),
        "n_days": n,
        "win_rate": float((bench_ret > 0).mean()),
        "avg_turnover": 0.0,
        "ic_mean": 0.0,
        "ir": 0.0,
    }


def _build_strategies(
    cache: FactorCache, close: pd.DataFrame, volume: pd.DataFrame
) -> tuple[dict[str, pd.DataFrame], dict]:
    """Build all strategy composites. Returns (composites, yearly_results)."""
    prod_factors = compute_prod_factors(close, volume)

    p6 = composite_weighted(
        prod_factors,
        {
            "prod_low_close_var": 0.30,
            "prod_low_volume_var": 0.25,
            "prod_low_turnover_20d": 0.25,
            "prod_close_rank_std": 0.20,
        },
    )
    print(f"\nP6 composite: {p6.shape}", flush=True)

    liq = _load_panel_group(
        cache,
        ["liquidity", "liquidity_amihud", "liquidity_barra", "dlta_liquid"],
        "Liq",
    )
    risk = _load_panel_group(
        cache, ["beta_barra", "residual_volatility_barra", "liquidity_barra"], "Risk"
    )
    yoy = _load_panel_group(
        cache, ["yoy_np", "yoy_op", "yoy_or", "yoy_roe", "yoy_np_q"], "YoY"
    )

    return {
        "P6_ProdFactors": p6,
        "ML_S3_LiqOnly": composite_equal(liq) if liq else pd.DataFrame(),
        "Fusion_RiskParity": composite_equal(risk) if risk else pd.DataFrame(),
        "ML_S1_YoyOnly": composite_equal(yoy) if yoy else pd.DataFrame(),
    }


# ── 主流程 ──────────────────────────────────────────────────────────────


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)

    print("Loading market data...", flush=True)
    cache = FactorCache()
    ohlcv = cache.load_market_panel(START, END)
    close = ohlcv["close"]
    volume = ohlcv["volume"]
    fwd_ret = close.pct_change(fill_method=None).shift(-1)
    print(f"  close: {close.shape}, volume: {volume.shape}", flush=True)

    cache_avail = cache.list_available(START, END)
    print(f"  Available factors: {len(cache_avail)}", flush=True)

    print("\nBuilding strategy composites...", flush=True)
    composites = _build_strategies(cache, close, volume)

    print("\nComputing market benchmark...", flush=True)
    bench_total = _benchmark(fwd_ret)
    print(
        f"  MarketBench: Ann={bench_total['ann_ret']:.2%} Sharpe={bench_total['sharpe']:.2f}",
        flush=True,
    )

    print("\nRunning backtests...", flush=True)
    total_results: dict[str, dict] = {}
    yearly_results: dict[str, dict[str, dict]] = {}
    for label, comp in composites.items():
        if comp.empty:
            print(f"  {label}: empty, skipping", flush=True)
            continue
        r = backtest(comp, fwd_ret)
        total_results[label] = r
        print(
            f"  {label}: Ann={r['ann_ret']:.2%} Sharpe={r['sharpe']:.2f} MDD={r['mdd']:.2%}",
            flush=True,
        )
        yr = backtest_yearly(comp, fwd_ret, label)
        if yr:
            yearly_results[label] = yr

    total_results["MarketBench"] = bench_total

    write_report(total_results, yearly_results, OUT)
    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.1f}s — results in {OUT}", flush=True)


if __name__ == "__main__":
    main()
