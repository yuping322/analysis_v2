"""方向16 — 波动率定价偏差 (BS 模型 + realized vol)。

修复：日期对齐用 reindex，不用 buggy 的 .loc[] 索引。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shared import ROOT, RunContext, setup_logging

CB_CACHE_DIR = (
    ROOT / "data_cache" / "temp" / "research" / "convertible_bond_20260727" / "cb_cache"
)


def _load_cached(table: str) -> pd.DataFrame | None:
    fpath = CB_CACHE_DIR / f"{table}.parquet"
    if fpath.exists():
        return pd.read_parquet(fpath)
    return None


def bs_price(S, K, T, sigma, r=0.03):
    if S <= 0 or K <= 0 or T <= 0 or sigma <= 0 or np.isnan(sigma):
        return np.nan
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    from math import erf, sqrt

    nd1 = 0.5 * (1 + erf(d1 / sqrt(2)))
    nd2 = 0.5 * (1 + erf(d2 / sqrt(2)))
    return max(0.0, S * nd1 - K * np.exp(-r * T) * nd2) * (100.0 / K)


def vol_pricing_run(
    cb_daily, stk_daily, universe, start, end, vol_w=60, n_long=10, n_short=10, reb=5
):
    cb_close = cb_daily.pivot_table(
        index="trade_date", columns="ts_code", values="close", aggfunc="first"
    )
    cb_close = cb_close.loc[start:end].copy()

    stk_map = universe.set_index("ts_code")["stk_code"].to_dict()
    cp_map = universe.set_index("ts_code")["conv_price"].to_dict()

    if stk_daily is None or stk_daily.empty or "ts_code" not in stk_daily.columns:
        return {"error": "no stk data"}

    stk_close = stk_daily.pivot_table(
        index="trade_date", columns="ts_code", values="close", aggfunc="first"
    )
    stk_ret = stk_close.pct_change()
    stk_vol = stk_ret.rolling(vol_w, min_periods=20).std() * np.sqrt(252)

    outcomes = []
    for ts_code in cb_close.columns:
        stk_code = str(stk_map.get(ts_code, ""))
        cp = cp_map.get(ts_code)
        if not stk_code or stk_code not in stk_vol.columns or pd.isna(cp) or cp <= 0:
            continue

        # 用 reindex 对齐，避免 KeyError
        masked_dates = cb_close.index.intersection(stk_vol.index)
        if len(masked_dates) < vol_w + 5:
            continue

        sigma_s = stk_vol[stk_code].reindex(masked_dates)
        stk_s = stk_close[stk_code].reindex(masked_dates)
        cb_s = cb_close[ts_code].reindex(masked_dates)

        ok = (
            sigma_s.notna()
            & stk_s.notna()
            & cb_s.notna()
            & (sigma_s > 0)
            & (sigma_s < 2)
            & (stk_s > 0)
            & (cb_s > 0)
        )
        idx_v = masked_dates[ok]
        if len(idx_v) < 10:
            continue

        sv = stk_s.loc[idx_v]
        sp = sigma_s.loc[idx_v]
        vd = []
        for i in range(len(idx_v)):
            bs_p = bs_price(sv.iloc[i], cp, 3.0, sp.iloc[i])
            if pd.isna(bs_p) or bs_p <= 0:
                vd.append(np.nan)
            else:
                vd.append(
                    (cb_s.loc[idx_v].iloc[i] - bs_p * 100.0 / cp)
                    / (bs_p * 100.0 / cp)
                    * 100.0
                )
        vd = np.array(vd)
        valid_vd = vd[~np.isnan(vd)]
        if len(valid_vd) < 5:
            continue

        outcomes.append(pd.Series(vd, index=idx_v, name=ts_code))

    if not outcomes:
        return {"error": "no valid outcomes"}

    vol_diff = pd.concat(outcomes, axis=1)
    weights = pd.DataFrame(0.0, index=cb_close.index, columns=cb_close.columns)
    start_dt = pd.Timestamp(start)
    rebal_dates = pd.date_range(start=start_dt, end=pd.Timestamp(end), freq=f"{reb}D")

    for dt in rebal_dates:
        if dt not in vol_diff.index:
            continue
        row = vol_diff.loc[dt].dropna()
        if len(row) < n_long + n_short + 5:
            continue
        longs = row.nsmallest(n_long).index.tolist()
        shorts = row.nlargest(n_short).index.tolist()
        mask = (weights.index > dt) & (weights.index <= dt + pd.Timedelta(days=reb))
        for c in longs:
            weights.loc[mask, c] = 1.0 / n_long
        for c in shorts:
            weights.loc[mask, c] = -1.0 / n_short

    rets = cb_close.pct_change(fill_method=None)
    port_rets = (weights * rets).sum(axis=1).dropna()
    port_rets = port_rets.replace([np.inf, -np.inf], np.nan).dropna()

    n_days = len(port_rets)
    if n_days > 1 and port_rets.std() > 0:
        cum = (1 + port_rets).cumprod()
        ann = float(cum.iloc[-1] ** (252 / n_days) - 1)
        sharpe = float(port_rets.mean() / port_rets.std() * np.sqrt(252))
        mdd = float((cum / cum.cummax() - 1).min())
    else:
        ann = sharpe = mdd = 0.0

    return {
        "strategy": "vol_pricing",
        "n_dates": n_days,
        "annual_return": ann,
        "sharpe_gross": sharpe,
        "max_drawdown": mdd,
    }


def main() -> int:
    run = RunContext.create("research", "cb_dir16_vol_pricing")
    logger = setup_logging("cb_vol", run.log_path)
    logger.info("方向16: 波动率偏差")

    start, end = "2020-01-01", "2026-06-30"
    cb_daily = _load_cached("convert_bond_daily")
    stk_daily = _load_cached("convert_bond_stock_daily")
    universe = _load_cached("convert_bond_universe")
    if cb_daily is None or universe is None:
        run.finish(1)
        return 1

    cb_daily["trade_date"] = pd.to_datetime(cb_daily["trade_date"])
    if stk_daily is not None and not stk_daily.empty:
        stk_daily["trade_date"] = pd.to_datetime(stk_daily["trade_date"])

    results = []
    for vw, n, rb in [(20, 5, 5), (40, 10, 5), (60, 10, 5), (60, 15, 10)]:
        r = vol_pricing_run(cb_daily, stk_daily, universe, start, end, vw, n, n, rb)
        if "error" not in r:
            results.append(r)

    best = max(results, key=lambda x: x.get("sharpe_gross", -999)) if results else {}
    kill_pass = best.get("sharpe_gross", 0) >= 0.5

    payload = {
        "phase": "dir16_vol_pricing",
        "kill_pass": kill_pass,
        "best": best,
        "n_tried": len(results),
    }
    run.write_result_json(payload)

    md = [
        "# 方向16 — 波动率定价偏差",
        "",
        f"## Kill: {'PASS' if kill_pass else 'FAIL'}",
    ]
    if results:
        for r in results:
            md.append(
                f"- vol_w={r.get('n_dates', '?')} Sharpe={r.get('sharpe_gross', 0):.4f}"
            )
        md += [
            f"- 最佳: Sharpe={best.get('sharpe_gross', 0):.4f}, 年化={best.get('annual_return', 0):.4f}"
        ]
    else:
        md.append("**无有效结果**")
    run.write_report_md("\n".join(md))
    run.finish(0 if kill_pass else 1)
    return 0 if kill_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
