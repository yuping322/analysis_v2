"""方向 16 — 波动率定价偏差。

CB 本质是 vol 产品。用近 60 日正股 realized vol + Black-Scholes
理论价格 vs 实际 CB 价格 的偏差，衡量 CB 是"贵"还是"便宜"。

策略：理论价 < 实际价 (CB overpriced in vol terms) → 做空
      理论价 > 实际价 (CB underpriced) → 做多
需要：正股日线 + 无风险利率 (用 coupon_rate / 100 近似)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shared import RunContext, setup_logging, ROOT

CB_CACHE_DIR = ROOT / "data_cache" / "temp" / "research" / "convertible_bond_20260727" / "cb_cache"


def _load_cached(table: str) -> pd.DataFrame | None:
    fpath = CB_CACHE_DIR / f"{table}.parquet"
    if fpath.exists():
        return pd.read_parquet(fpath)
    return None


def bs_call_price(S: float, K: float, T: float, sigma: float, r: float = 0.03) -> float:
    """Black-Scholes call price (normalized to face=100)."""
    if S <= 0 or K <= 0 or T <= 0 or sigma <= 0:
        return np.nan
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    # N(d1), N(d2) 用累积正态近似
    from math import erf, sqrt
    nd1 = 0.5 * (1 + erf(d1 / sqrt(2)))
    nd2 = 0.5 * (1 + erf(d2 / sqrt(2)))
    return max(0, S * nd1 - K * np.exp(-r * T) * nd2) * (100.0 / K)


def vol_pricing_backtest(
    cb_daily: pd.DataFrame, stk_daily: pd.DataFrame, universe: pd.DataFrame,
    start: str, end: str, vol_window: int = 60, n_long: int = 10,
    n_short: int = 10, rebal_days: int = 5,
) -> dict:
    """基于 vol 定价偏差的多空策略。"""
    cb_close = cb_daily.pivot_table(index="trade_date", columns="ts_code", values="close", aggfunc="first")
    stk_close = stk_daily.pivot_table(index="trade_date", columns="ts_code", values="close", aggfunc="first") if not stk_daily.empty and "ts_code" in stk_daily.columns else pd.DataFrame()
    cb_close = cb_close.loc[start:end].copy()

    conv_price_map = universe.set_index("ts_code")["conv_price"].to_dict()
    stk_map = universe.set_index("ts_code")["stk_code"].to_dict()

    # 对每只券，计算每日 vol 偏差
    vol_diff = pd.DataFrame(np.nan, index=cb_close.index, columns=cb_close.columns)

    for ts_code in cb_close.columns:
        if ts_code not in conv_price_map or ts_code not in stk_map:
            continue
        conv_price = conv_price_map[ts_code]
        stk_code = stk_map[ts_code]
        if conv_price is None or pd.isna(conv_price) or conv_price <= 0:
            continue
        if stk_code not in stk_close.columns:
            continue

        # 正股 60d realized vol
        stk_ret = stk_close[stk_code].pct_change().loc[start:end]
        stk_vol = stk_ret.rolling(vol_window, min_periods=20).std() * np.sqrt(252)

        for dt in cb_close.index:
            if dt not in stk_vol.index or pd.isna(stk_vol.loc[dt]):
                continue
            sigma = stk_vol.loc[dt]
            cb_p = cb_close.loc[dt, ts_code]
            stk_p = stk_close.loc[dt, stk_code] if dt in stk_close.index else np.nan
            if pd.isna(cb_p) or pd.isna(stk_p) or stk_p <= 0:
                continue

            # BS 理论价
            years_to_maturity = 3.0  # 近似剩余年限
            bs_price = bs_call_price(stk_p, conv_price, years_to_maturity, sigma, r=0.03)
            # 溢价 (BS 面值100 = 理论价×100/conv_price)
            bs_par = bs_price * 100.0 / conv_price
            vol_diff.loc[dt, ts_code] = (cb_p - bs_par) / bs_par * 100.0  # 溢价百分比

    if vol_diff.dropna(how="all").empty:
        return {"error": "no vol pricing data"}

    # 策略：vol_diff 截面 rank → 便宜(负溢价)做多，贵(正溢价)做空
    weights = pd.DataFrame(0.0, index=cb_close.index, columns=cb_close.columns)
    start_dt = pd.Timestamp(start)
    rebal_dates = pd.date_range(start=start_dt, end=pd.Timestamp(end), freq=f"{rebal_days}D")

    for dt in rebal_dates:
        if dt not in vol_diff.index:
            continue
        row = vol_diff.loc[dt].dropna()
        if len(row) < n_long + n_short + 5:
            continue

        shorts = row.nlargest(n_short).index.tolist()
        longs = row.nsmallest(n_long).index.tolist()

        hold_end = dt + pd.Timedelta(days=rebal_days)
        mask = (weights.index > dt) & (weights.index <= hold_end)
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
        ann_ret = float(cum.iloc[-1] ** (252 / n_days) - 1)
        sharpe = float(port_rets.mean() / port_rets.std() * np.sqrt(252))
        max_dd = float((cum / cum.cummax() - 1).min())
    else:
        ann_ret = sharpe = max_dd = 0.0

    return {
        "strategy": "vol_pricing",
        "vol_window": vol_window,
        "n_long": n_long,
        "n_short": n_short,
        "rebal_days": rebal_days,
        "annual_return": ann_ret,
        "sharpe_gross": sharpe,
        "max_drawdown": max_dd,
        "n_dates": n_days,
    }


def main() -> int:
    run = RunContext.create("research", "cb_dir16_vol_pricing")
    logger = setup_logging("cb_vol", run.log_path)
    logger.info("方向16: 波动率定价偏差")

    start = "2020-01-01"
    end = "2026-06-30"

    cb_daily = _load_cached("convert_bond_daily")
    stk_daily = _load_cached("convert_bond_stock_daily")
    universe = _load_cached("convert_bond_universe")

    if cb_daily is None or stk_daily is None or universe is None:
        logger.error("data missing")
        run.finish(1)
        return 1

    cb_daily["trade_date"] = pd.to_datetime(cb_daily["trade_date"])
    stk_daily["trade_date"] = pd.to_datetime(stk_daily["trade_date"])
    universe["conv_price"] = pd.to_numeric(universe["conv_price"], errors="coerce")
    universe["stk_code"] = universe["stk_code"].astype(str)

    results = []
    for vol_w in [20, 40, 60]:
        for n in [5, 10, 15]:
            for r in [5, 10]:
                r2 = vol_pricing_backtest(cb_daily, stk_daily, universe, start, end,
                                           vol_window=vol_w, n_long=n, n_short=n,
                                           rebal_days=r)
                if "error" not in r2:
                    results.append(r2)

    best = max(results, key=lambda x: x["sharpe_gross"]) if results else {}
    kill_pass = best.get("sharpe_gross", 0) >= 0.5

    payload = {
        "phase": "dir16_vol_pricing",
        "kill_pass": kill_pass,
        "best": best,
        "total_combinations": len(results),
    }
    run.write_result_json(payload)

    md = [
        "# 方向16 — 波动率定价偏差 (Black-Scholes)",
        "",
        f"## Kill: {'PASS' if kill_pass else 'FAIL'}",
        "",
    ]
    if best:
        md += [
            f"- 最佳 Sharpe: {best.get('sharpe_gross', 0):.4f}",
            f"- 最佳年化: {best.get('annual_return', 0):.4f}",
            f"- vol_window={best.get('vol_window')}, N={best.get('n_long')}, rebal={best.get('rebal_days')}",
            f"- 组合数: {len(results)}",
        ]
    else:
        md.append("**无有效结果**")

    run.write_report_md("\n".join(md))
    run.finish(0 if kill_pass else 1)
    return 0 if kill_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())