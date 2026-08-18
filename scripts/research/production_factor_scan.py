#!/usr/bin/env python3
"""Scan all 28 prod_* factors for momentum/reversal alpha.

Pipeline:
  1. Load OHLCV → compute 28 prod factors via evaluate_panel_expression (parallel)
  2. IC scan: IC5d/IC10d/IC20d for each factor (using FactorEval)
  3. Rolling 60d IC stability (mean, std, IR, hit rate)
  4. Pair-wise correlation among top-10 factors
  5. Build optimal composite from uncorrelated top factors
  6. Verify: composite vs best single factor
  7. Sub-period analysis (HS300 vs all-A)

Output: data_cache/temp/reports/production_factor_scan/report.md
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING, format="%(message)s")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from analysis_v2.evaluation.unified import FactorEval

START = "2018-01-01"
END = "2026-07-01"
# For speed, primary scan uses top-1500 by avg daily amount, full universe for sub-period verification
SCAN_TOP_N = 1500
OUT_DIR = ROOT / "data_cache/temp/reports/production_factor_scan"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MIN_STOCKS = 50
N_WORKERS = 6

SUB_PERIODS: list[tuple[str, str, str]] = [
    ("全周期", START, END),
    ("2018-2020", "2018-01-01", "2020-12-31"),
    ("2021-2023", "2021-01-01", "2023-12-31"),
    ("2024-2026", "2024-01-01", END),
]

PROD_EXPRESSIONS: dict[str, str] = {
    "prod_amt_std": "-1 * rank(ts_std(amount, 10))",
    "prod_pv_anomaly_std": "-1 * ts_std(negate(zscore(close/open-1) + zscore(close)), 15)",
    "prod_vol_mean_decline": "-1 * rank(ts_av_diff(adv60, 20))",
    "prod_close_rank_std": "-1 * rank(ts_std(rank(close), 15))",
    "prod_amp_vol_std": "-1 * ts_std(negate(zscore(volume) + zscore(close)), 13)",
    "prod_indneut_ret_amt_std": "-1 * rank(ts_std(returns * amount, 10))",
    "prod_reversal_5d": "rank(-1 * ts_sum(returns, 5))",
    "prod_low_turnover_20d": "rank(-1 * ts_mean(volume / adv20, 20))",
    "prod_vwap_price_std": "-1 * rank(ts_std(rank(vwap * close), 15))",
    "prod_pv_neg_corr_10d": "rank(negate(ts_corr(close, volume, 10)))",
    "prod_delta_pv_neg_corr": "rank(negate(ts_corr(ts_delta(close, 5), ts_delta(volume, 5), 15)))",
    "prod_close_std": "-1 * rank(ts_std(close, 15))",
    "prod_ret_amt_std": "-1 * rank(ts_std(returns * amount, 10))",
    "prod_intraday_ret_std": "-1 * rank(ts_std(close/open - 1, 15))",
    "prod_rel_volume_momentum": "rank(decay_linear(amount / ts_mean(amount, 20), 5))",
    "prod_vwap_deviation_decay": "rank(-1 * decay_linear(close / vwap, 5))",
    "prod_low_close_var": "rank(-1 * (ts_std(close, 20) ** 2))",
    "prod_low_volume_var": "rank(-1 * (ts_std(volume, 20) ** 2))",
    "prod_volume_amplitude": "-1 * ts_std(negate(zscore(amount) + zscore(close)), 13)",
    "prod_ret_vol_combo": "-1 * ts_std(negate(zscore(returns) + zscore(volume)), 10)",
    "prod_vwap_vol_combo": "-1 * ts_std(negate(zscore(vwap) + zscore(volume)), 13)",
    "prod_indneut_pv_neg_corr": "rank(negate(ts_corr(close, volume, 10)))",
    "prod_indneut_price_momentum": "-1 * rank(ts_delta(close, 20))",
    "prod_indneut_ret_vol": "rank(-1 * ts_std(returns, 10))",
    "prod_vol_exchange_ratio": "rank(amount / ts_std(volume, 20))",
    "prod_fund_flow_corr": "-1 * rank(ts_corr(close, amount, 60))",
}

nan = float("nan")


def fmt(v: float, s: str = "+.4f") -> str:
    return f"{v:{s}}" if not np.isnan(v) else "N/A"


def load_market(start: str, end: str) -> dict[str, pd.DataFrame]:
    from analysis_v2.core import FactorCache

    cache = FactorCache()
    ohlcv = cache.load_market_panel(start, end)
    close = ohlcv["close"]
    volume = ohlcv["volume"]
    amount = ohlcv["amount"]
    returns = close.pct_change()
    open_p = ohlcv["open"]
    vwap = (amount / volume.clip(lower=1)).fillna(0)
    adv60 = volume.rolling(60, min_periods=10).mean()
    adv20 = volume.rolling(20, min_periods=5).mean()
    return {
        "close": close,
        "open": open_p,
        "volume": volume,
        "amount": amount,
        "vwap": vwap,
        "returns": returns,
        "adv60": adv60,
        "adv20": adv20,
    }


def compute_factors(market: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    from analysis_v2.factors.expression.evaluator import evaluate_panel_expression

    close = market["close"]
    raw_cols = market
    seen: set[str] = set()
    deduped: list[tuple[str, str]] = []
    for k, v in PROD_EXPRESSIONS.items():
        if k in seen:
            continue
        deduped.append((k, v))
        seen.add(k)

    def _compute_one(fn: str, ex: str) -> tuple[str, pd.DataFrame | None]:
        try:
            r = evaluate_panel_expression(ex, close.copy(), raw_columns=raw_cols)
            if isinstance(r, pd.Series):
                r = r.unstack()
            return fn, r.ffill(limit=5)
        except Exception as e:
            print(f"  ⚠ {fn}: {e}")
            return fn, None

    panels: dict[str, pd.DataFrame] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=N_WORKERS) as pool:
        fut = {pool.submit(_compute_one, n, e): n for n, e in deduped}
        for f in concurrent.futures.as_completed(fut):
            name, result = f.result()
            if result is not None:
                panels[name] = result
    return panels


def load_hs300_membership() -> pd.DataFrame:
    df = pd.read_parquet(ROOT / "data_cache/temp/hs300_pit_lookup.parquet")
    df["date"] = pd.to_datetime(df["trade_date"])
    return df[["date", "symbol"]]


def eval_ic_quick(
    eval_obj: FactorEval, factor: pd.DataFrame, close: pd.DataFrame, h: int
) -> pd.Series:
    fwd_ret = close.pct_change(h).shift(-h)
    common = factor.index.intersection(fwd_ret.index)
    return eval_obj.ic(factor.loc[common], fwd_ret.loc[common], min_stocks=MIN_STOCKS)


def ic_stats(s: pd.Series) -> dict[str, Any]:
    c = s.dropna()
    if len(c) < 10:
        return {"n_days": len(c), "mean": nan, "std": nan, "ir": nan, "hit_rate": nan}
    mu = float(c.mean())
    sd = float(c.std())
    return {
        "n_days": len(c),
        "mean": mu,
        "std": sd,
        "ir": mu / sd * np.sqrt(len(c)) if sd > 0 else 0.0,
        "hit_rate": float((c > 0).mean()),
    }


def main():
    t0 = time.time()
    report_path = OUT_DIR / "report.md"
    eval_obj = FactorEval()

    print("Loading OHLCV...", end=" ", flush=True)
    market = load_market(START, END)
    close = market["close"]
    hs300_df = load_hs300_membership()
    print(f"{close.shape[1]} stocks, {len(close)} dates")

    # Restrict to top-N liquid stocks for IC scan speed
    avg_amt = market["amount"].mean(axis=0).fillna(0)
    top_syms = avg_amt.nlargest(SCAN_TOP_N).index.tolist()
    hs300_in_top = [
        s
        for s in close.columns
        if s.lower() in set(hs300_df["symbol"].str.lower().unique()) and s in top_syms
    ]
    print(
        f"  Restricting IC scan to top-{SCAN_TOP_N} by avg amount (HS300 ⊂ top: {len(hs300_in_top)})"
    )

    # Subset the loaded market (re-compute factors only for subset to save time)
    for k in market:
        market[k] = market[k][top_syms]
    close_top = market["close"]

    print("Computing 28 prod_* factors (parallel)...", end=" ", flush=True)
    tf = time.time()
    factors = compute_factors(market)
    print(f"{len(factors)} factors in {time.time() - tf:.0f}s")

    # Full close (kept for sub-period verification) — also subset to top
    close = close_top
    close_hs = close[hs300_in_top]
    print(f"HS300 in top-N: {len(hs300_in_top)} symbols")

    # ── IC scan (parallel over factors) ──
    horizons = [5, 10, 20]
    ic_data: dict[str, dict[int, pd.Series]] = {}

    print("IC scan (parallel per factor)...")
    tis = time.time()

    def _ic_one(fn: str) -> tuple[str, dict[int, pd.Series]]:
        fp = factors[fn]
        res: dict[int, pd.Series] = {}
        for h in horizons:
            res[h] = eval_ic_quick(eval_obj, fp, close, h)
        return fn, res

    with concurrent.futures.ThreadPoolExecutor(max_workers=N_WORKERS) as pool:
        fut = {pool.submit(_ic_one, fn): fn for fn in sorted(factors)}
        for f in concurrent.futures.as_completed(fut):
            fn, res = f.result()
            ic_data[fn] = res

    print(f"  IC scan done in {time.time() - tis:.0f}s")

    # Build summary
    summary: dict[str, dict[int, dict[str, Any]]] = {}
    for fn in sorted(ic_data):
        summary[fn] = {}
        for h in horizons:
            summary[fn][h] = ic_stats(ic_data[fn].get(h, pd.Series()))

    # HS300 subset IC (existing field reused since hs300 is already subset of top-N)
    for fn in sorted(factors):
        fp_hs = factors[fn][hs300_in_top] if len(hs300_in_top) >= 20 else None
        if fp_hs is not None:
            s = eval_ic_quick(eval_obj, fp_hs, close_hs, 5)
            st = ic_stats(s)
            if st["n_days"] >= 10:
                summary[fn]["hs300"] = {5: st}

    # ── Top-10 by |IC5d| ──
    ic5d_abs = {f: abs(summary[f].get(5, {}).get("mean", -999)) for f in summary}
    top10 = sorted(ic5d_abs, key=ic5d_abs.get, reverse=True)[:10]

    # ── Top-10 correlation ──
    top10_corr: pd.DataFrame | None = None
    pieces = []
    for n in top10:
        if n in factors:
            pieces.append(pd.Series(factors[n].values.flatten(), name=n))
    if len(pieces) >= 2:
        top10_corr = pd.concat(pieces, axis=1).dropna().corr()

    # ── Low-correlation subset ──
    low_corr: list[str] = []
    if top10_corr is not None:
        used: set[str] = set()
        for n in top10:
            if n in used:
                continue
            used.add(n)
            cluster = [n]
            for m in top10:
                if m not in used and abs(top10_corr.loc[n, m]) < 0.6:
                    cluster.append(m)
                    used.add(m)
            if len(cluster) >= 2:
                low_corr = cluster
                break
    if not low_corr:
        low_corr = top10[:3]

    # ── Build composites ──
    def rank_norm(p: pd.DataFrame) -> pd.DataFrame:
        return p.rank(axis=1, pct=True)

    def build_comp(w: dict[str, float]) -> pd.DataFrame:
        names = [n for n in w if n in factors]
        if not names:
            return pd.DataFrame()
        total = None
        for n in names:
            norm = rank_norm(factors[n])
            total = w[n] * norm if total is None else total + w[n] * norm
        ws = sum(w[n] for n in names)
        return total / ws if ws > 0 else total

    composites: dict[str, pd.DataFrame] = {}
    comp_labels: dict[str, str] = {}

    if low_corr:
        composites["equal"] = build_comp(dict.fromkeys(low_corr, 1.0))
        comp_labels["equal"] = f"等权({','.join(low_corr)})"

        ic_w = {}
        ic_s = 0.0
        for n in low_corr:
            v = abs(summary.get(n, {}).get(5, {}).get("mean", 0))
            ic_w[n] = v
            ic_s += v
        if ic_s > 0:
            composites["ic_weighted"] = build_comp(ic_w)
            comp_labels["ic_weighted"] = f"IC加权({','.join(low_corr)})"

        ir_w = {}
        ir_s = 0.0
        for n in low_corr:
            v = abs(summary.get(n, {}).get(5, {}).get("ir", 0))
            ir_w[n] = v
            ir_s += v
        if ir_s > 0:
            composites["ir_weighted"] = build_comp(ir_w)
            comp_labels["ir_weighted"] = f"IR加权({','.join(low_corr)})"

    # ── Compare composites vs best single ──
    comp_compare: list[dict[str, Any]] = []
    best_single = top10[0] if top10 else None
    if best_single:
        s = eval_ic_quick(eval_obj, factors[best_single], close, 5)
        st = ic_stats(s)
        comp_compare.append(
            {
                "name": f"最佳单因子: {best_single}",
                "ic5d": st["mean"],
                "ir": st["ir"],
                "hit": st["hit_rate"],
            }
        )

    for cl, comp in composites.items():
        if comp is None or comp.empty:
            continue
        s = eval_ic_quick(eval_obj, comp, close, 5)
        st = ic_stats(s)
        comp_compare.append(
            {
                "name": comp_labels.get(cl, cl),
                "ic5d": st["mean"],
                "ir": st["ir"],
                "hit": st["hit_rate"],
            }
        )

    # ── Sub-period ──
    sub_data: dict[str, list[dict[str, Any]]] = {}
    for label, sp_s, sp_e in SUB_PERIODS:
        row = []
        sp_c = close.loc[sp_s:sp_e]
        for fn in top10[:5]:
            fp = factors[fn].loc[sp_s:sp_e]
            s = eval_ic_quick(eval_obj, fp, sp_c, 5)
            st = ic_stats(s)
            row.append({"factor": fn, "ic5d": st["mean"]})
        sub_data[label] = row

    # ── Write report ──
    def w(s: str = ""):
        print(s)

    buf: list[str] = []

    def wb(s: str = ""):
        buf.append(s)

    w("Writing report...")

    # Build report in memory
    wb("# 28 生产因子扫描报告：动量/反转 Alpha 分析")
    wb(
        f"\n**时间段**: {START} ~ {END}  |  **因子数**: {len(factors)}  |  **耗时**: {time.time() - t0:.0f}s"
    )
    wb("---")

    # 1. Full IC table
    wb("\n## 一、IC 全景扫描 (全 A 股)")
    sfactors = sorted(
        summary, key=lambda x: abs(summary[x].get(5, {}).get("mean", 0)), reverse=True
    )
    wb("| 因子 | IC5d | IR5d | Hit5d | N5d | IC10d | IR10d | IC20d | IR20d |")
    wb("|:---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for fn in sfactors:
        r = summary[fn]
        wb(
            f"| {fn} | {fmt(r.get(5, {}).get('mean'))} | {fmt(r.get(5, {}).get('ir'), '+.2f')} | {fmt(r.get(5, {}).get('hit_rate'), '.1%')} | {r.get(5, {}).get('n_days', '')} | {fmt(r.get(10, {}).get('mean'))} | {fmt(r.get(10, {}).get('ir'), '+.2f')} | {fmt(r.get(20, {}).get('mean'))} | {fmt(r.get(20, {}).get('ir'), '+.2f')} |"
        )

    # 2. HS300 vs All
    wb("\n## 二、HS300 子集 vs 全 A")
    wb("| 因子 | 全A IC5d | 全A IR5d | HS300 IC5d | HS300 IR5d | 差值 |")
    wb("|:---|---:|---:|---:|---:|---:|")
    for fn in sfactors:
        r = summary[fn]
        a5 = r.get(5, {})
        hs = r.get("hs300", {}).get(5, {})
        d = (
            hs.get("mean", nan) - a5.get("mean", nan)
            if "mean" in hs and "mean" in a5
            else nan
        )
        wb(
            f"| {fn} | {fmt(a5.get('mean'))} | {fmt(a5.get('ir'), '+.2f')} | {fmt(hs.get('mean'))} | {fmt(hs.get('ir'), '+.2f')} | {fmt(d)} |"
        )

    # 3. Correlation
    wb("\n## 三、Top-10 因子相关性")
    wb(f"**Top-10 (by |IC5d|)**: {', '.join(top10)}")
    if top10_corr is not None:
        wb(f"```\n{top10_corr.round(3).to_string()}\n```")
    wb(f"\n**低相关性组合** (|ρ|<0.6): {', '.join(low_corr)}")

    # 4. Composite
    wb("\n## 四、Composite 对比")
    wb("| 方案 | IC5d | IR | HitRate |")
    wb("|:---|---:|---:|---:|")
    for cc in comp_compare:
        wb(
            f"| {cc['name']} | {fmt(cc['ic5d'])} | {fmt(cc['ir'], '+.2f')} | {fmt(cc['hit'], '.1%')} |"
        )

    # 5. Sub-period
    wb("\n## 五、子周期 IC5d (Top-5)")
    wb("| 因子 | " + " | ".join(sp[0] for sp in SUB_PERIODS) + " |")
    wb("|:---|" + "|".join("---:" for _ in SUB_PERIODS) + "|")
    for fn in top10[:5]:
        vals = [fn]
        for label, _, _ in SUB_PERIODS:
            v = next(
                (x["ic5d"] for x in sub_data.get(label, []) if x["factor"] == fn), nan
            )
            vals.append(fmt(v))
        wb("| " + " | ".join(vals) + " |")

    # 6. Conclusion
    wb("\n## 六、动量/反转 Alpha 最优方案")
    if comp_compare:
        best = max(
            comp_compare, key=lambda x: x["ic5d"] if not np.isnan(x["ic5d"]) else -999
        )
        wb(f"**最优方案**: {best['name']}")
        wb(
            f"**IC5d**: {best['ic5d']:.4f}  |  **IR**: {best['ir']:.2f}  |  **Hit Rate**: {best['hit']:.1%}"
        )
        for cl in composites:
            wb(f"- **{cl}**: {comp_labels.get(cl, '')}")

    wb("\n---")
    wb(f"Report: `{report_path}`  |  JSON: `{OUT_DIR / 'result.json'}`")

    text = "\n".join(buf)
    report_path.write_text(text)
    print(text)

    # JSON
    json_out: dict[str, Any] = {
        "n_factors": len(factors),
        "top10": top10,
        "low_corr_factors": low_corr,
        "composite_best": {
            "name": best["name"],
            "ic5d": round(best["ic5d"], 6) if not np.isnan(best["ic5d"]) else None,
            "ir": round(best["ir"], 4) if not np.isnan(best["ir"]) else None,
        }
        if comp_compare
        else None,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (OUT_DIR / "result.json").write_text(json.dumps(json_out, indent=2, default=str))


if __name__ == "__main__":
    main()
