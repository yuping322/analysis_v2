#!/usr/bin/env python3
"""商品期货 Alpha 因子计算（A+B+C 合并）

A. 基础因子（阶段1）: 时序动量、截面排名、持仓量、波动率、量价
B. 产业链因子（阶段2）: 黑色系/大豆系/能化系/原油系共振、跨品种价差
C. 季节性因子（阶段2）: 月度平均收益率、月度胜率、剔除季调动量

用法:
  uv run python3 scripts/commodity_futures_alpha.py --start 2018-01-01 --ic --save
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ))

from analysis_v2.core.config import (
    COMMODITY_FUTURES_AKS_CODES,
    COMMODITY_FUTURES_SYMBOLS,
)
from analysis_v2.data.context import DataSourceContext

START = "2020-01-01"
END = datetime.now().strftime("%Y-%m-%d")


def _safe(s, period=1):
    return s.pct_change(period).replace([np.inf, -np.inf], np.nan)


def load_all(start=START, end=END):
    ds = DataSourceContext.get_data_source()
    parts = []
    for sym in COMMODITY_FUTURES_AKS_CODES:
        df = ds.get_commodity_futures_daily(sym, start_date=start, end_date=end)
        if df is not None and not df.empty:
            d = df.copy()
            d["symbol"] = sym
            parts.append(d)
    if not parts:
        return pd.DataFrame()
    return (
        pd.concat(parts)
        .reset_index()
        .rename(columns={"index": "date"})
        .set_index(["date", "symbol"])
        .sort_index()
    )


def compute(panel):
    """A+B+C 合并: 60+ 因子"""
    df = panel.copy()
    df = df.reset_index(level="symbol")
    g = df.groupby("symbol")

    df["ret"] = _safe(g["close"], 1)

    # ===== A-1: 时序动量 (10个) =====
    for w in [5, 10, 20, 60, 120]:
        df[f"mom_{w}d"] = _safe(g["close"], w)
    df["mom_accel"] = df["mom_20d"] - df["mom_5d"]
    df["mom_ewm"] = g["ret"].transform(lambda x: x.ewm(halflife=10).mean())
    df["mom_reversal_5d"] = -df["mom_5d"]
    df["macd_hist"] = g["close"].transform(
        lambda c: (
            c.ewm(span=12).mean()
            - c.ewm(span=26).mean()
            - (c.ewm(span=12).mean() - c.ewm(span=26).mean()).ewm(span=9).mean()
        )
    )
    # RSV (KDJ 原始值)
    low_9 = g["low"].transform(lambda x: x.rolling(9).min())
    high_9 = g["high"].transform(lambda x: x.rolling(9).max())
    df["rsv_9"] = (df["close"] - low_9) / (high_9 - low_9 + 1e-10) * 100

    # ===== A-2: 持仓量 (11个) =====
    for w in [5, 20]:
        df[f"oi_chg_{w}d"] = _safe(g["open_interest"], w)
    df["oi_trend_60d"] = (
        df["open_interest"]
        / (g["open_interest"].transform(lambda x: x.rolling(60).mean()) + 1)
        - 1
    )
    df["vol_oi_ratio"] = df["volume"] / (df["open_interest"] + 1)
    df["vol_oi_chg_5d"] = _safe(g["vol_oi_ratio"], 5)
    df["oi_x_price"] = df["oi_chg_5d"] * df["mom_5d"]
    df["vol_x_price"] = _safe(g["volume"], 5) * df["mom_5d"]
    df["cum_oi_20d"] = g["open_interest"].diff(20)
    df["oi_divergence"] = np.where(
        df["mom_5d"].notna() & df["oi_chg_5d"].notna(),
        ((df["mom_5d"] > 0) & (df["oi_chg_5d"] < 0)).astype(float)
        - ((df["mom_5d"] < 0) & (df["oi_chg_5d"] > 0)).astype(float),
        np.nan,
    )
    df["oi_volume_divergence"] = (
        df.get("oi_chg_20d", 0) - df.get("vol_chg_20d", 0)
    ).abs()

    # ===== A-3: 成交量 (4个) =====
    for w in [5, 20]:
        df[f"vol_chg_{w}d"] = _safe(g["volume"], w)
    vol_ma20 = g["volume"].transform(lambda x: x.rolling(20).mean())
    df["vol_ma_ratio"] = df["volume"] / (vol_ma20 + 1)
    df["volume_std_20"] = g["volume"].transform(lambda x: x.rolling(20).std()) / (
        vol_ma20 + 1
    )

    # ===== A-4: 波动率 (13个) =====
    for w in [10, 20, 60]:
        df[f"hist_vol_{w}d"] = g["ret"].transform(lambda x: x.rolling(w).std())
    df["vol_ratio_20_60"] = df["hist_vol_20d"] / (df["hist_vol_60d"] + 1e-10)
    df["vol_skew_20d"] = g["ret"].transform(lambda x: x.rolling(20).skew())
    df["ret_skew_20"] = g["ret"].transform(lambda x: x.rolling(20).skew())
    df["ret_kurt_20"] = g["ret"].transform(lambda x: x.rolling(20).kurt())

    hl = df["high"] - df["low"]
    hc = (df["high"] - df["close"].shift(1)).abs()
    lc = (df["low"] - df["close"].shift(1)).abs()
    df["tr"] = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    df["atr_14"] = g["tr"].transform(lambda x: x.rolling(14).mean())
    df["atr_pct"] = df["atr_14"] / (df["close"] + 1)
    df["tr_regime"] = df["atr_14"] / (
        g["close"].transform(lambda x: x.rolling(60).mean()) + 1
    )
    df["high_low_ratio"] = (df["high"] / (df["low"] + 1)).replace(
        [np.inf, -np.inf], np.nan
    )

    bb_ma20 = g["close"].transform(lambda x: x.rolling(20).mean())
    bb_std20 = g["close"].transform(lambda x: x.rolling(20).std())
    df["bb_width"] = bb_std20 / (bb_ma20 + 1)
    df["bb_position"] = (df["close"] - bb_ma20) / (bb_std20 * 2 + 1e-10)
    df["smart_money_index"] = (df.get("oi_chg_20d", 0) * df.get("mom_20d", 0)) / (
        df.get("hist_vol_20d", 1e-10) + 1e-10
    )
    df["trend_strength"] = df.get("mom_20d", 0) / (
        df.get("hist_vol_20d", 1e-10) + 1e-10
    )

    # ===== A-5: 截面因子 (rank+zscore) =====
    cross_cols = [
        c
        for c in df.columns
        if c.startswith("mom_")
        or c.startswith("hist_vol_")
        or c in ("atr_14", "vol_oi_ratio")
    ]
    for c in cross_cols:
        if c in df.columns:
            df[f"{c}_rank"] = df.groupby(level=0)[c].rank(pct=True)
            df[f"{c}_zscore"] = df.groupby(level=0)[c].transform(
                lambda x: (x - x.mean()) / (x.std() + 1e-10)
            )

    # ===== A-6: 量价 (8个) =====
    vol_pct = _safe(g["volume"], 1)
    pvc = df["ret"].copy()
    for sym in df["symbol"].unique():
        m = df["symbol"] == sym
        pvc.loc[m] = df.loc[m, "ret"].rolling(20, min_periods=10).corr(vol_pct.loc[m])
    df["price_vol_corr_20d"] = pvc.replace([np.inf, -np.inf], np.nan)

    # VWAP
    df["_typ_price"] = (df["high"] + df["low"] + df["close"]) / 3
    df["_pv"] = df["_typ_price"] * df["volume"]
    df["vwap_deviation"] = np.nan
    df["vwap_trend"] = np.nan
    for sym in df["symbol"].unique():
        m = df["symbol"] == sym
        c5 = df.loc[m, "volume"].rolling(5).sum()
        pv5 = df.loc[m, "_pv"].rolling(5).sum()
        vwap5 = pv5 / (c5 + 1)
        df.loc[m, "vwap_deviation"] = (
            (df.loc[m, "close"] - vwap5) / (df.loc[m, "close"] + 1)
        ).replace([np.inf, -np.inf], np.nan)
        df.loc[m, "vwap_trend"] = (
            (vwap5 - df.loc[m, "close"].rolling(20).mean()) / (df.loc[m, "close"] + 1)
        ).replace([np.inf, -np.inf], np.nan)

    # OBV slope
    obv = (np.sign(df["ret"]) * df["volume"]).fillna(0)
    obv_cum = obv.groupby(df["symbol"]).cumsum()

    def _calc_slope(x):
        return x.rolling(20, min_periods=5).apply(
            lambda y: np.polyfit(range(len(y)), y, 1)[0] if len(y) >= 5 else np.nan,
            raw=False,
        )

    df["obv_slope_20d"] = obv_cum.groupby(df["symbol"]).transform(_calc_slope)

    prev_close = g["close"].shift(1)
    gap = (df["open"] - prev_close) / (prev_close + 1)
    df["gap_up"] = np.where(gap > 0.005, gap, np.nan)
    df["gap_down"] = np.where(gap < -0.005, -gap, np.nan)

    # 附加时序因子: 最大回撤 / 涨跌比 / 连涨天 / Hurst
    def _mdd(s):
        if len(s) < 5:
            return np.nan
        return (s / s.expanding().max() - 1).min()

    df["max_dd_20"] = g["close"].transform(
        lambda x: x.rolling(20).apply(_mdd, raw=False)
    )

    def _udr(s):
        up = s[s > 0].sum()
        dn = abs(s[s < 0]).sum()
        return up / dn if dn > 0 else np.nan

    df["up_down_ratio_20"] = g["ret"].transform(
        lambda x: x.rolling(20).apply(_udr, raw=False)
    )

    def _n_up(s):
        return (s > 0).sum() if len(s) >= 3 else np.nan

    df["consecutive_gain_5"] = g["ret"].transform(
        lambda x: x.rolling(5).apply(_n_up, raw=False)
    )

    def _hurst(s):
        if len(s) < 10 or s.std() == 0:
            return np.nan
        cs = s.cumsum()
        r = cs.max() - cs.min()
        return 0.5 + 0.5 * r / (s.std() * np.sqrt(len(s)))

    df["hurst_20"] = g["ret"].transform(
        lambda x: x.rolling(20).apply(_hurst, raw=False)
    )

    # ===== B: 产业链因子 (8个) =====
    code_map = {v["aks_code"]: k for k, v in COMMODITY_FUTURES_SYMBOLS.items()}
    dr_panel = df[["ret"]].copy()
    dr_panel["_code"] = df["symbol"].map(code_map)
    dates = dr_panel.index.get_level_values(0)
    dp = dr_panel.groupby([dates, "_code"])["ret"].mean().reset_index()
    dp = dp.rename(columns={"level_0": "date"})
    dp = dp.pivot(index="date", columns="_code", values="ret")

    chains = [
        ("black", ["J", "JM", "I"]),
        ("soy", ["M", "Y", "A"]),
        ("oil", ["SC", "LU"]),
        ("chem", ["TA", "MA", "L", "PP"]),
        ("steel", ["RB", "HC", "I"]),
    ]
    for cname, codes in chains:
        avail = [c for c in codes if c in dp.columns]
        if avail:
            s = dp[avail].mean(axis=1, skipna=True).rolling(20).sum()
            df = df.merge(
                s.to_frame(f"{cname}_chain_mom"),
                left_on="date",
                right_index=True,
                how="left",
            )

    for pair_name, (a, b) in [
        ("steel_spread", ("RB", "HC")),
        ("gold_silver", ("AU", "AG")),
        ("cu_al", ("CU", "AL")),
    ]:
        if a in dp.columns and b in dp.columns:
            s = (dp[a] - dp[b]).rolling(20).mean()
            df = df.merge(
                s.to_frame(f"{pair_name}_mom"),
                left_on="date",
                right_index=True,
                how="left",
            )

    if len(dp) > 20:
        try:
            mc = dp.rolling(5).corr().groupby(level=0).mean().mean(axis=1)
            df = df.merge(
                mc.to_frame("market_corr_5d"),
                left_on="date",
                right_index=True,
                how="left",
            )
        except Exception:
            df["market_corr_5d"] = np.nan

    # ===== C: 季节性因子 (4个) =====
    df["_month"] = pd.to_datetime(df.index.get_level_values(0)).month
    df["harvest_dummy"] = df["_month"].isin([9, 10, 11]).astype(float)
    mr = (
        df.groupby(["symbol", "_month"])["ret"]
        .mean()
        .reset_index()
        .rename(columns={"ret": "seasonal_ret"})
    )
    mw = (
        df.groupby(["symbol", "_month"])["ret"]
        .apply(lambda x: (x > 0).mean())
        .reset_index(name="seasonal_win_rate")
    )
    df = df.merge(mr, on=["symbol", "_month"], how="left")
    df = df.merge(mw, on=["symbol", "_month"], how="left")
    df["roll_basis_5d"] = df["mom_5d"] - df["seasonal_ret"]
    df = df.drop(columns=["_month"])

    # ===== 复合因子 (2个) =====
    ts = df.get("trend_strength", 0).fillna(0)
    df["composite_mom"] = (
        0.25 * df.get("mom_5d_zscore", 0).fillna(0)
        + 0.25 * df.get("mom_20d_zscore", 0).fillna(0)
        + 0.35 * df.get("mom_60d_zscore", 0).fillna(0)
        + 0.15 * ts.groupby(level=0).rank(pct=True)
    )
    sm = df.get("smart_money_index", 0).fillna(0)
    df["smart_money_composite"] = (
        0.3 * sm.groupby(level=0).rank(pct=True)
        + 0.3 * df.get("mom_20d_zscore", 0).fillna(0)
        + 0.2 * (-df.get("bb_position", 0).fillna(0))
        + 0.2
        * df.get("price_vol_corr_20d", 0).fillna(0).groupby(level=0).rank(pct=True)
    )

    # ===== 清理 =====
    drop_cols = {"tr", "_typ_price", "_pv"}
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")
    for c in df.columns:
        if df[c].dtype in ("float64", "float32"):
            df[c] = df[c].replace([np.inf, -np.inf], np.nan)
    return df


def summarize(factors):
    exclude = {
        "symbol",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "open_interest",
        "_source",
        "ret",
        "tr",
        "date",
        "_typ_price",
        "_pv",
    }
    stats = []
    for c in factors.columns:
        if c in exclude:
            continue
        s = factors[c].dropna().replace([np.inf, -np.inf], np.nan).dropna()
        if not len(s):
            continue
        stats.append(
            {
                "factor": c,
                "count": len(s),
                "mean": s.mean(),
                "std": s.std(),
                "coverage": f"{len(s) / len(factors):.1%}",
            }
        )
    return pd.DataFrame(stats).sort_values("count", ascending=False)


def evaluate_ic(factors):
    df = factors.copy()
    df["fwd_1d"] = _safe(df.groupby("symbol")["close"], -1)
    df["fwd_5d"] = _safe(df.groupby("symbol")["close"], -5)
    exclude = {
        "symbol",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "open_interest",
        "_source",
        "ret",
        "fwd_1d",
        "fwd_5d",
        "tr",
        "date",
        "_typ_price",
        "_pv",
    }
    cols = [c for c in df.columns if c not in exclude]
    rows = []
    for fc in cols:
        for fwd in ["fwd_1d", "fwd_5d"]:
            ic = (
                df.groupby(level=0)
                .apply(lambda g: g[fc].rank().corr(g[fwd].rank()))
                .dropna()
            )
            ic = ic.replace([np.inf, -np.inf], np.nan).dropna()
            if not len(ic):
                continue
            rows.append(
                {
                    "factor": fc,
                    "forward": fwd.replace("fwd_", ""),
                    "ic_mean": ic.mean(),
                    "ic_ir": ic.mean() / (ic.std() + 1e-10),
                    "n": len(ic),
                }
            )
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--start", default=START)
    p.add_argument("--end", default=END)
    p.add_argument("--save", action="store_true")
    p.add_argument("--ic", action="store_true")
    args = p.parse_args()

    t0 = time.time()
    print(
        f"加载 {len(COMMODITY_FUTURES_AKS_CODES)} 合约 ({args.start} ~ {args.end})..."
    )
    panel = load_all(start=args.start, end=args.end)
    if panel.empty:
        print("ERROR: 无数据")
        return
    print(
        f"  {len(panel)} 行, {panel.index.get_level_values('symbol').nunique()} 合约, {time.time() - t0:.1f}s"
    )

    t1 = time.time()
    print("\n计算因子...")
    factors = compute(panel)
    print(f"  {len(factors)} 行, {time.time() - t1:.1f}s")

    stats = summarize(factors)
    print(f"\n因子摘要 ({len(stats)} 因子):")
    print(stats.to_string(index=False))

    if args.ic:
        t2 = time.time()
        print("\n计算 IC...")
        ic_df = evaluate_ic(factors)
        print(f"  {time.time() - t2:.1f}s")
        if not ic_df.empty:
            pv = ic_df.pivot_table(
                index="factor", columns="forward", values="ic_mean", aggfunc="first"
            )
            pv["|IC|>0.02"] = pv.abs().mean(axis=1) > 0.02
            pv = pv.sort_values("1d", ascending=False)
            print(pv.to_string())

    if args.save:
        from analysis_v2.core.config import TEMP_DIR

        out = Path(TEMP_DIR) / "commodity_futures_alpha"
        out.mkdir(parents=True, exist_ok=True)
        factors.to_parquet(out / "factors.parquet")
        stats.to_parquet(out / "factor_stats.parquet")
        if args.ic and not ic_df.empty:
            ic_df.to_parquet(out / "factor_ic.parquet")
        print(f"\n已保存: {out}")

    print(f"\n总耗时: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
