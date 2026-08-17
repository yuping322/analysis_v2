"""
DEPRECATED: 使用 `analysis-v2 eval comprehensive --factor X --mode all` 代替。

此文件为历史脚本，保留用于参考。请勿复制此文件的代码模式
(pd.read_parquet 直接遍历 / scipy.stats.spearmanr 自写 IC /
 groupby(industry).transform 自写中性化)。

替代方案：
- 因子读取: FactorCache().get(name, start, end)
- 因子评估: FactorEval.ic() / FactorEval.group_returns() / FactorEval.ic_decay()
- 综合评估: analysis-v2 eval comprehensive
- API 详见 docs/api_reference.md
"""

import glob
import os
import pathlib
import sys
import time
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from analysis_v2.core.ic_core import cross_sectional_ic, ic_summary

CACHE = "data_cache/market_data/daily"
META = "data_cache/market_data/meta"
OUTPUT_DIR = pathlib.Path("output/temp/evaluation/four_dimensions")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

START_DATE = "2025-09-01"
END_DATE = "2026-06-30"


def load_ohlcv():
    dates = sorted(
        [
            d.split("=")[1]
            for d in os.listdir(f"{CACHE}/stock_daily")
            if d.startswith("date=")
        ]
    )
    dates = [d for d in dates if START_DATE <= d <= END_DATE]
    print(f"  Dates: {len(dates)} ({dates[0]} -> {dates[-1]})", flush=True)

    all_dfs = []
    for dt in dates:
        try:
            df = pd.read_parquet(f"{CACHE}/stock_daily/date={dt}/data.parquet")
            df = df.drop_duplicates(subset=["symbol"])
            df["date"] = pd.to_datetime(dt)
            all_dfs.append(df)
        except Exception:
            continue
    full = pd.concat(all_dfs, ignore_index=True)
    full["symbol"] = full["symbol"].str.upper().str.strip()

    panels = {}
    p_close = (
        full.pivot_table(
            index="date", columns="symbol", values="close", aggfunc="first"
        )
        .sort_index()
        .astype(np.float64)
    )
    p_close = p_close.dropna(axis=1, thresh=60)
    panels["close"] = p_close
    for col in ["open", "high", "low", "volume", "amount", "turnover_rate"]:
        p = (
            full.pivot_table(
                index="date", columns="symbol", values=col, aggfunc="first"
            )
            .sort_index()
            .astype(np.float64)
        )
        p = p.reindex(columns=p_close.columns)
        panels[col] = p
    return panels, dates


def load_valuation_snapshot():
    val_dir = f"{CACHE}/stock_valuation"
    val_dates = sorted(
        [d.split("=")[1] for d in os.listdir(val_dir) if d.startswith("date=")]
    )
    latest = None
    for d in reversed(val_dates):
        vdf = pd.read_parquet(f"{val_dir}/date={d}")
        if len(vdf) > 1000:
            latest = d
            break
    val_df = pd.read_parquet(f"{val_dir}/date={latest}")
    val_df["symbol"] = val_df["symbol"].str.upper()
    print(f"  Valuation: {latest}, {len(val_df)} stocks")
    return val_df


def load_industry_mapping():
    ind_dirs = sorted(glob.glob(f"{META}/industry/fetch_date=*/data.parquet"))
    if not ind_dirs:
        return None
    ind_df = pd.read_parquet(ind_dirs[-1])
    ind_df["symbol"] = ind_df["symbol"].str.upper()
    print(
        f"  Industry mapping: {len(ind_df)} stocks, {ind_df['industry_l1'].nunique()} L1"
    )
    return ind_df


def load_industry_daily():
    ind_dir = f"{CACHE}/industry_daily"
    dates = sorted(
        [d.split("=")[1] for d in os.listdir(ind_dir) if d.startswith("date=")]
    )
    dates = [d for d in dates if START_DATE <= d <= END_DATE]
    all_dfs = []
    for dt in dates:
        try:
            df = pd.read_parquet(f"{ind_dir}/date={dt}/data.parquet")
            df["date"] = pd.to_datetime(dt)
            all_dfs.append(df)
        except Exception:
            continue
    full = pd.concat(all_dfs, ignore_index=True)
    if "industry_code" in full.columns:
        nind = full["industry_code"].nunique()
    else:
        nind = 0
    print(
        f"  Industry daily: {len(full)} rows, {full['date'].nunique()} days, {nind} industries"
    )
    return full


def load_limit_data():
    ld_dir = f"{CACHE}/limit_data"
    dates = sorted(
        [d.split("=")[1] for d in os.listdir(ld_dir) if d.startswith("date=")]
    )
    dates = [d for d in dates if START_DATE <= d <= END_DATE]
    all_dfs = []
    for dt in dates:
        try:
            df = pd.read_parquet(f"{ld_dir}/date={dt}/data.parquet")
            df["date"] = pd.to_datetime(dt)
            all_dfs.append(df)
        except Exception:
            continue
    if not all_dfs:
        return None
    full = pd.concat(all_dfs, ignore_index=True)
    full["symbol"] = full["symbol"].str.upper()
    print(f"  Limit data: {len(full)} rows, {full['date'].nunique()} days")
    return full


def build_dividend_event_ttm(close_panel):
    div_dirs = sorted(glob.glob(f"{META}/dividend/ex_date=*/data.parquet"))
    div_dirs = [
        fp
        for fp in div_dirs
        if START_DATE <= fp.split("ex_date=")[1].split("/")[0] <= END_DATE
    ]

    print(f"  Dividend events: {len(div_dirs)} ex_date dirs", flush=True)

    div_records = []
    for fp in div_dirs:
        try:
            df = pd.read_parquet(fp)
            df["symbol"] = df["symbol"].str.upper()
            df["ex_date"] = pd.to_datetime(fp.split("ex_date=")[1].split("/")[0])
            div_records.append(
                df[df["cash_dividend"] > 0][["symbol", "ex_date", "cash_dividend"]]
            )
        except Exception:
            continue
    if not div_records:
        return None
    div_all = pd.concat(div_records, ignore_index=True)
    print(
        f"  Dividend events: {len(div_all)} non-zero payouts, {div_all['symbol'].nunique()} symbols"
    )

    div_all = div_all.sort_values(["symbol", "ex_date"])
    close_dates = close_panel.index

    def yield_at_row(row):
        idx = close_dates.get_indexer([row["ex_date"]], method="ffill")[0]
        if idx < 0:
            return np.nan
        return row["cash_dividend"] / close_panel.iloc[idx].get(row["symbol"], np.nan)

    div_all["yield"] = div_all.apply(yield_at_row, axis=1)
    div_all = div_all.dropna(subset=["yield"])

    daily_idx = close_panel.index
    symbols = close_panel.columns
    out = pd.DataFrame(np.nan, index=daily_idx, columns=symbols, dtype=np.float64)
    for sym, sub in div_all.groupby("symbol"):
        if sym not in symbols:
            continue
        ts = pd.Series(0.0, index=daily_idx)
        for _, row in sub.iterrows():
            try:
                if row["ex_date"] in daily_idx:
                    ts.loc[row["ex_date"]] += row["yield"]
            except Exception:
                continue
        rolling = ts.rolling("365D", min_periods=1).sum()
        out[sym] = rolling
    return out.astype(np.float64)


def make_eval_panel(fwd_rets_dict, min_stocks=30, min_dates=20):
    def eval_panel(fp):
        if fp is None or fp.empty or fp.shape[1] < min_stocks:
            return None
        result = {"n_stocks": fp.shape[1]}
        for period in [1, 5, 10, 20]:
            fr = fwd_rets_dict[period]
            common_d = fp.index.intersection(fr.index)
            if len(common_d) < min_dates:
                continue
            fp_a = fp.loc[common_d]
            fr_a = fr.loc[common_d]
            valid_rows = fp_a.notna().any(axis=1)
            fp_a = fp_a[valid_rows]
            fr_a = fr_a[valid_rows]
            if len(fp_a) < 20:
                continue
            try:
                ic_s = cross_sectional_ic(
                    fp_a, fr_a, method="rank", min_stocks=30
                ).dropna()
            except Exception:
                continue
            if len(ic_s) < 15:
                continue
            s = ic_summary(ic_s)
            result[f"ic_{period}d"] = round(s["ic_mean"], 4)
            result[f"ir_{period}d"] = round(s["ic_ir"], 4)
            result[f"pos_{period}d"] = round(s["ic_positive_ratio"], 3)
            result[f"n_dates_{period}d"] = len(ic_s)
        return result if len(result) > 1 else None

    return eval_panel


def make_compute_iciles(fwd_rets_dict):
    def compute_iciles(fp, n=5):
        if fp is None or fp.empty:
            return {}
        res = {}
        for period in [1, 5]:
            fr = fwd_rets_dict[period]
            common_d = fp.index.intersection(fr.index)
            if len(common_d) < 20:
                continue
            fp_a = fp.loc[common_d].copy()
            fr_a = fr.loc[common_d].copy()
            valid_rows = fp_a.notna().any(axis=1)
            fp_a = fp_a[valid_rows]
            fr_a = fr_a[valid_rows]
            if len(fp_a) < 20:
                continue
            q_ret = []
            for dt in fp_a.index:
                fv = fp_a.loc[dt].dropna()
                rv = fr_a.loc[dt].reindex(fv.index).dropna()
                common_idx = fv.index.intersection(rv.index)
                if len(common_idx) < 30:
                    continue
                fv = fv[common_idx]
                rv = rv[common_idx]
                try:
                    q = pd.qcut(
                        fv.rank(method="first"), n, labels=False, duplicates="drop"
                    )
                    mean_ret = rv.groupby(q).mean()
                    q_ret.append(mean_ret)
                except Exception:
                    continue
            if len(q_ret) > 10:
                q_df = pd.DataFrame(q_ret)
                res[f"q1_q5_spread_{period}d"] = (
                    q_df.iloc[:, 0].mean() - q_df.iloc[:, -1].mean()
                )
                res[f"q1_{period}d"] = q_df.iloc[:, 0].mean()
                res[f"q5_{period}d"] = q_df.iloc[:, -1].mean()
        return res

    return compute_iciles


def main():
    print("=" * 75)
    print("  全面因子评估 v4 — 修复 industry + 新增 5 因子")
    print("=" * 75)

    print("\n[1/5] 加载数据...", flush=True)
    t0 = time.time()
    panels, _dates = load_ohlcv()
    c = panels["close"]
    v = panels["volume"]
    a = panels["amount"]
    h = panels["high"]
    l_ = panels["low"]
    tr_panel = panels["turnover_rate"]
    rets = c.pct_change()
    S = c.shape[1]
    print(f"  OHLCV: {S} stocks x {len(c)} days ({time.time() - t0:.1f}s)", flush=True)

    val_df = load_valuation_snapshot()
    ind_df = load_industry_mapping()
    ind_daily = load_industry_daily()
    limit_df = load_limit_data()

    fwd_rets = {}
    for period in [1, 5, 10, 20]:
        fr = (c.shift(-period) / c.values - 1).iloc[:-period]
        fwd_rets[period] = fr.replace([np.inf, -np.inf], np.nan).dropna(how="all")

    eval_panel = make_eval_panel(fwd_rets)
    compute_iciles = make_compute_iciles(fwd_rets)

    all_factors = defaultdict(list)

    def add_factors(cat, factor_dict):
        for name, fp in factor_dict.items():
            if fp is None or (hasattr(fp, "empty") and fp.empty):
                continue
            r = eval_panel(fp)
            if r:
                iciles = compute_iciles(fp)
                r.update(iciles)
                all_factors[cat].append((name, r))

    def val_panel(col, invert=False, winsor=10.0):
        if col not in val_df.columns:
            return None
        s = val_df.set_index("symbol")[col].dropna()
        common = s.index.intersection(c.columns)
        if len(common) < 50:
            return None
        s = s[common]
        lo, hi = s.quantile(0.01), s.quantile(0.99)
        s = s.clip(lo, hi)
        if invert:
            s = 1.0 / s.clip(lower=1e-10).replace([np.inf, -np.inf, 0], np.nan)
            s = s.clip(-winsor, winsor)
        return pd.DataFrame(
            np.tile(s.values, (len(c), 1)), index=c.index, columns=s.index
        ).astype(np.float64)

    # 1. 防御底仓
    print("\n[2/5] 防御底仓...", end=" ", flush=True)
    st_def = time.time()
    defense = {}

    profit = rets.rolling(60, min_periods=20).mean() / rets.rolling(
        60, min_periods=20
    ).std().replace(0, np.nan)
    defense["profitability"] = profit
    log_ret = np.log(c / c.shift(1))
    defense["quality_raw"] = log_ret.rolling(60, min_periods=20).mean() / rets.rolling(
        60, min_periods=20
    ).std().replace(0, np.nan)
    defense["quality_profitability"] = (
        rets.rolling(20, min_periods=15).apply(
            lambda x: (x > 0).mean() if len(x) >= 15 else np.nan, raw=True
        )
        - 0.5
    )
    defense["roa_proxy"] = rets.rolling(20).mean() * 252
    defense["roe_proxy"] = rets.rolling(60).mean() * 252
    defense["accrual_proxy"] = -(rets.rolling(60, min_periods=20).std())
    defense["earnings_stability"] = -rets.rolling(60).std() / rets.rolling(
        60
    ).mean().abs().replace(0, np.nan)
    defense["return_on_risk_20"] = rets.rolling(20).mean() / rets.rolling(
        20
    ).std().replace(0, np.nan)
    defense["return_on_risk_60"] = rets.rolling(60).mean() / rets.rolling(
        60
    ).std().replace(0, np.nan)
    defense["gain_loss_asym"] = rets.rolling(60).apply(
        lambda x: x[x > 0].sum() / abs(x[x < 0].sum()) if (x < 0).sum() > 3 else np.nan,
        raw=True,
    )
    defense["profit_ratio_20"] = rets.rolling(20).apply(
        lambda x: (x > 0).sum() / max((x < 0).sum(), 1), raw=True
    )
    defense["downside_protection"] = -rets.rolling(60).apply(
        lambda x: x[x < 0].mean() if (x < 0).sum() > 5 else np.nan, raw=True
    )

    for col in ["pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio", "peg_ratio"]:
        vp = val_panel(col, invert=True)
        if vp is not None:
            defense[f"value_{col.split('_')[0]}_inv"] = vp

    val_comps = [
        vv for k, vv in defense.items() if k.startswith("value_") and vv is not None
    ]
    if val_comps:
        val_comp = pd.concat(val_comps, axis=1).mean(axis=1)
        if isinstance(val_comp, pd.DataFrame):
            defense["value_composite"] = val_comp
        elif isinstance(val_comp, pd.Series):
            defense["value_composite"] = val_comp.to_frame()
        else:
            defense["value_composite"] = pd.DataFrame(
                val_comp, index=c.index, columns=c.columns
            )

    # Dividend
    vp_dv = val_panel("dv_ttm")
    if vp_dv is not None:
        defense["dividend_yield"] = vp_dv
        defense["dividend_yield_rank"] = vp_dv.rank(axis=1, pct=True)
    vp_dvr = val_panel("dv_ratio")
    if vp_dvr is not None:
        defense["dividend_payout_ratio"] = vp_dvr

    div_ttm_panel = build_dividend_event_ttm(c)
    if div_ttm_panel is not None:
        defense["dividend_ttm_event"] = div_ttm_panel
        div_3y_mean = div_ttm_panel.rolling("730D", min_periods=180).mean()
        defense["dividend_growth_3y"] = (
            div_ttm_panel / div_3y_mean.replace(0, np.nan)
        ).clip(0, 5)
        defense["dividend_stability_event"] = -div_ttm_panel.rolling(
            "365D", min_periods=180
        ).std()

    # Low Vol
    for w in [5, 10, 20, 60, 120]:
        if len(c) < w + 5:
            continue
        vol = rets.rolling(w, min_periods=max(5, w // 3)).std()
        defense[f"volatility_{w}"] = vol
        defense[f"volatility_{w}_inv"] = -vol
        if w >= 20:
            cum = (
                (1 + rets)
                .rolling(w)
                .apply(
                    lambda x: np.prod(1 + x) - 1 if len(x) == w else np.nan, raw=True
                )
            )
            defense[f"max_dd_{w}"] = -cum.rolling(w).min().fillna(0)

    for w in [20, 60]:
        defense[f"downside_risk_{w}"] = rets.rolling(w).apply(
            lambda x: np.sqrt((x[x < 0] ** 2).mean()) if (x < 0).sum() > 3 else np.nan,
            raw=True,
        )
        defense[f"var_95_{w}"] = rets.rolling(w).apply(
            lambda x: np.percentile(x, 5) if len(x) >= w // 2 else np.nan, raw=True
        )
        defense[f"cvar_95_{w}"] = rets.rolling(w).apply(
            lambda x: (
                x[x <= np.percentile(x, 5)].mean()
                if (x <= np.percentile(x, 5)).sum() > 2
                else np.nan
            ),
            raw=True,
        )

    for w in [20, 60, 120]:
        if len(c) < w:
            continue
        vol = rets.rolling(w).std().replace(0, np.nan)
        defense[f"sharpe_{w}"] = rets.rolling(w).mean() / vol
        defense[f"calmar_{w}"] = rets.rolling(w).mean() * 252 / (vol * np.sqrt(252))

    mkt_ret = rets.mean(axis=1)
    mkt_var = mkt_ret.rolling(60, min_periods=20).var().replace(0, np.nan)
    beta_parts = []
    for col in c.columns:
        cov = rets[col].rolling(60, min_periods=20).cov(mkt_ret)
        beta_parts.append((cov / mkt_var).to_frame(col))
    defense["beta_60"] = pd.concat(beta_parts, axis=1)
    defense["beta_sq"] = defense["beta_60"] ** 2
    resid_parts = []
    for col in c.columns:
        stock_rets = rets[col]
        beta_s = defense["beta_60"][col]
        resid = stock_rets - beta_s * mkt_ret
        resid_vol = resid.rolling(60).std().to_frame(col)
        resid_parts.append(resid_vol)
    defense["specific_risk"] = pd.concat(resid_parts, axis=1)

    if "dividend_yield" in defense and "volatility_60_inv" in defense:
        defense["guotiao_div_lowvol"] = (
            defense["dividend_yield"].rank(axis=1, pct=True)
            + defense["volatility_60_inv"].rank(axis=1, pct=True)
        ) / 2
    if "profitability" in defense and "value_composite" in defense:
        defense["guotiao_qual_val"] = (
            defense["profitability"].rank(axis=1, pct=True)
            + defense["value_composite"].rank(axis=1, pct=True)
        ) / 2
    if "profitability" in defense:
        sz_inv = -np.log(c.rolling(20).mean())
        defense["small_quality"] = sz_inv.rank(axis=1, pct=True) * defense[
            "profitability"
        ].rank(axis=1, pct=True)
    defense["low_leverage"] = -defense.get("volatility_60", rets.rolling(60).std())
    if "dividend_yield" in defense:
        defense["div_lowvol_rank"] = (
            defense["dividend_yield"].rank(axis=1, pct=True) * 0.6
            + defense["volatility_60_inv"].rank(axis=1, pct=True) * 0.4
        )

    for w in [60, 120]:
        defense[f"tail_ratio_{w}"] = rets.rolling(w).apply(
            lambda x: (
                (x > np.percentile(x, 95)).mean()
                / ((x < np.percentile(x, 5)).mean() + 1e-6)
                if len(x) == w
                else np.nan
            ),
            raw=True,
        )
        defense[f"skew_{w}"] = rets.rolling(w).skew()
        defense[f"kurtosis_{w}"] = rets.rolling(w).kurt()
        defense[f"pain_index_{w}"] = rets.rolling(w).apply(
            lambda x: np.sqrt((x[x < 0] ** 2).sum()) if (x < 0).sum() > 5 else np.nan,
            raw=True,
        )

    add_factors("1_防御底仓", defense)
    print(
        f"  {len(defense)} panels, {len(all_factors['1_防御底仓'])} OK ({time.time() - st_def:.1f}s)",
        flush=True,
    )

    # 2. 进攻 Alpha
    print("\n[3/5] 进攻Alpha...", end=" ", flush=True)
    st_alpha = time.time()
    alpha = {}

    for w in [5, 10, 20, 60]:
        if len(c) < w + 5:
            continue
        alpha[f"price_{w}d"] = c.pct_change(w)
        alpha[f"rank_{w}d"] = c.pct_change(w).rank(axis=1, pct=True)
        if w >= 20:
            alpha[f"momentum_{w}d"] = c.pct_change(w)

    if len(c) >= 30:
        ema1 = c.ewm(span=15, adjust=False).mean()
        ema2 = ema1.ewm(span=15, adjust=False).mean()
        ema3 = ema2.ewm(span=15, adjust=False).mean()
        alpha["trix_15d"] = (ema3 - ema3.shift(1)) / ema3.shift(1).replace(0, np.nan)

    for w in [20, 60]:
        if len(c) < w:
            continue
        ma = c.rolling(w).mean()
        std = c.rolling(w).std()
        bb_upper = ma + 2 * std
        bb_lower = ma - 2 * std
        alpha[f"bbic_{w}d"] = (bb_upper - c) / (bb_upper - bb_lower).replace(0, np.nan)

    # Industry momentum (FIXED: use 3000-stock mapping)
    if (
        ind_df is not None
        and ind_daily is not None
        and len(ind_daily) > 0
        and "industry_code" in ind_daily.columns
    ):
        ind_close = ind_daily.pivot_table(
            index="date", columns="industry_code", values="close"
        ).sort_index()
        ind_close = ind_close.ffill()
        ind_rets_ind = ind_close.pct_change()

        sym_industry = ind_df.drop_duplicates("symbol").set_index("symbol")[
            "industry_l3"
        ]
        common_stocks = sym_industry.index.intersection(c.columns)

        for w in [20, 60]:
            ind_mom = ind_rets_ind.rolling(w).mean()
            ind_mom_stock = pd.DataFrame(
                np.nan, index=c.index, columns=c.columns, dtype=np.float64
            )
            for sym in common_stocks:
                ind_code = sym_industry[sym]
                if ind_code in ind_mom.columns:
                    ind_mom_stock[sym] = ind_mom[ind_code].reindex(c.index)
            alpha[f"industry_mom_{w}d"] = ind_mom_stock

        # NEW: industry_relative_strength
        if "industry_mom_20d" in alpha:
            stock_20d = c.pct_change(20)
            common = alpha["industry_mom_20d"].columns.intersection(stock_20d.columns)
            alpha["industry_relative_strength_20d"] = (
                stock_20d[common] - alpha["industry_mom_20d"][common]
            )
        if "industry_mom_60d" in alpha:
            stock_60d = c.pct_change(60)
            common = alpha["industry_mom_60d"].columns.intersection(stock_60d.columns)
            alpha["industry_relative_strength_60d"] = (
                stock_60d[common] - alpha["industry_mom_60d"][common]
            )

        # NEW: industry_rotation_signal
        if "industry_mom_20d" in alpha and "industry_mom_60d" in alpha:
            r20 = alpha["industry_mom_20d"].rank(axis=1, pct=True)
            r60 = alpha["industry_mom_60d"].rank(axis=1, pct=True)
            common = r20.columns.intersection(r60.columns)
            alpha["industry_rotation_signal"] = r20[common] - r60[common]

        # NEW: theme_sector_linkage
        if "industry_mom_20d" in alpha and tr_panel is not None:
            tr_rank = tr_panel.rank(axis=1, pct=True)
            common = alpha["industry_mom_20d"].columns.intersection(tr_rank.columns)
            alpha["theme_sector_linkage"] = (
                alpha["industry_mom_20d"][common] * tr_rank[common]
            )

    # VPIN / order imbalance
    if a is not None and v is not None:
        for w in [5, 10, 20, 60]:
            signed_w = (rets > 0).astype(float) * v - (rets < 0).astype(float) * v
            vs = v.rolling(w, min_periods=max(3, w // 3)).sum().replace(0, np.nan)
            alpha[f"vpin_{w}"] = (
                signed_w.rolling(w, min_periods=max(3, w // 3)).sum().abs() / vs
            )
            alpha[f"order_imbalance_{w}"] = (
                signed_w.rolling(w, min_periods=max(3, w // 3)).sum() / vs
            )
            alpha[f"vpin_div_{w}"] = (
                alpha[f"vpin_{w}"] - alpha[f"vpin_{w}"].rolling(20).mean()
            )

    # North
    nh_dir = f"{CACHE}/north_holdings"
    if os.path.isdir(nh_dir):
        nh_dates = sorted(
            [d.split("=")[1] for d in os.listdir(nh_dir) if d.startswith("date=")]
        )
        nh_dates = [d for d in nh_dates if d >= START_DATE]
        all_nh = []
        for dt in nh_dates:
            try:
                df = pd.read_parquet(f"{nh_dir}/date={dt}")
                df["date"] = pd.to_datetime(dt)
                all_nh.append(df)
            except Exception:
                continue
        if all_nh:
            nh_full = pd.concat(all_nh, ignore_index=True)
            nh_full["symbol"] = nh_full["symbol"].str.upper()
            nh_panel = nh_full.pivot_table(
                index="date", columns="symbol", values="hold_ratio"
            )
            nh_panel = nh_panel.reindex(c.index, method="ffill").fillna(0)
            nh_change = nh_panel.diff()
            alpha["north_hold_ratio"] = nh_panel
            alpha["north_hold_change"] = nh_change
            nh_mom_5d = nh_panel.pct_change(5)
            stock_mom_5d = c.pct_change(5)
            common = nh_mom_5d.columns.intersection(stock_mom_5d.columns)
            alpha["north_momentum_5d"] = nh_mom_5d
            alpha["north_divergence"] = stock_mom_5d[common] - nh_mom_5d[common]
            alpha["north_price_confirm"] = stock_mom_5d[common].rank(
                axis=1, pct=True
            ) - nh_mom_5d[common].rank(axis=1, pct=True)

    # Money flow
    mf_dir = f"{CACHE}/money_flow"
    if os.path.isdir(mf_dir):
        mf_dates_all = sorted(
            [d.split("=")[1] for d in os.listdir(mf_dir) if d.startswith("date=")]
        )
        mf_dates = [d for d in mf_dates_all if START_DATE <= d <= END_DATE]
        all_mf = []
        for dt in mf_dates:
            try:
                df = pd.read_parquet(f"{mf_dir}/date={dt}")
                df["date"] = pd.to_datetime(dt)
                all_mf.append(df)
            except Exception:
                continue
        if all_mf:
            mf_full = pd.concat(all_mf, ignore_index=True)
            mf_full["symbol"] = mf_full["symbol"].str.upper()
            for col in [
                "main_force",
                "super_large",
                "large",
                "medium",
                "small",
                "total",
            ]:
                colname = f"{col}_net"
                if colname in mf_full.columns:
                    p = mf_full.pivot_table(
                        index="date", columns="symbol", values=colname, aggfunc="sum"
                    ).sort_index()
                    p = p.reindex(c.index).fillna(0)
                    alpha[f"mf_{col}_net"] = p
            if "main_force_net" in mf_full.columns and "small_net" in mf_full.columns:
                p_main = (
                    mf_full.pivot_table(
                        index="date",
                        columns="symbol",
                        values="main_force_net",
                        aggfunc="sum",
                    )
                    .reindex(c.index)
                    .fillna(0)
                )
                p_small = (
                    mf_full.pivot_table(
                        index="date",
                        columns="symbol",
                        values="small_net",
                        aggfunc="sum",
                    )
                    .reindex(c.index)
                    .fillna(0)
                )
                alpha["mf_main_force_ratio"] = p_main / (
                    p_main.abs() + p_small.abs() + 1
                )
                alpha["mf_retail_vs_main"] = p_small - p_main
            if "super_large_net" in mf_full.columns:
                p_sl = (
                    mf_full.pivot_table(
                        index="date",
                        columns="symbol",
                        values="super_large_net",
                        aggfunc="sum",
                    )
                    .reindex(c.index)
                    .fillna(0)
                )
                alpha["mf_super_large_cum_5d"] = p_sl.rolling(5).sum()

    if tr_panel is not None and a is not None:
        smart = (
            a > a.quantile(0.8, axis=1).to_frame().reindex(columns=a.columns)
        ).astype(float)
        alpha["smart_money_activity"] = smart.rolling(20).mean()

    add_factors("2_进攻Alpha", alpha)
    print(
        f"  {len(alpha)} panels, {len(all_factors['2_进攻Alpha'])} OK ({time.time() - st_alpha:.1f}s)",
        flush=True,
    )

    # 3. 小盘暴露
    print("\n[4/5] 小盘暴露...", end=" ", flush=True)
    st_smb = time.time()
    smb = {}
    mcap_panel = val_panel("market_cap")
    if mcap_panel is not None:
        sz = np.log(mcap_panel.replace(0, np.nan))
        smb["size"] = sz
        smb["size_inv"] = -sz
        smb["size_rank"] = sz.rank(axis=1, pct=True)
        smb["mcap"] = mcap_panel
        smb["inv_mcap"] = 1.0 / mcap_panel.replace(0, np.nan)
        smb["size_sq"] = sz**2
        smb["size_cubed"] = sz**3
        smb["size_non_linear"] = sz**1.5
        smb["micro_cap"] = (sz.rank(axis=1, pct=True) < 0.1).astype(float)

    if "size_rank" in smb and "volatility_20" in defense:
        smb["small_lowvol"] = smb["size_rank"] * defense["volatility_20"].rank(
            axis=1, pct=True
        )
    if "size_rank" in smb and "profitability" in defense:
        smb["small_quality"] = smb["size_rank"] * defense["profitability"].rank(
            axis=1, pct=True
        )
    if "size_rank" in smb and "value_composite" in defense:
        smb["small_value"] = smb["size_rank"] * defense["value_composite"].rank(
            axis=1, pct=True
        )

    add_factors("3_小盘暴露", smb)
    print(
        f"  {len(smb)} panels, {len(all_factors['3_小盘暴露'])} OK ({time.time() - st_smb:.1f}s)",
        flush=True,
    )

    # 4. 短线题材
    print("\n[5/5] 短线题材...", end=" ", flush=True)
    st_sent = time.time()
    sent = {}

    if h is not None and l_ is not None:
        for w in [20, 60]:
            if len(c) < w:
                continue
            up_vol = v.where(rets > 0, 0).rolling(w).sum()
            dn_vol = v.where(rets < 0, 0).rolling(w).sum()
            sent[f"AR_{w}d"] = (h - c.shift(1)).rolling(w).sum() / (
                c.shift(1) - l_
            ).rolling(w).sum().replace(0, np.nan)
            sent[f"BR_{w}d"] = up_vol.rolling(w).sum() / dn_vol.rolling(
                w
            ).sum().replace(0, np.nan)

    for w in [12, 24]:
        if len(c) < w:
            continue
        sent[f"PSY_{w}d"] = (rets > 0).rolling(w).mean()

    for w in [20, 60]:
        if len(c) < w:
            continue
        av = v.where(rets > 0.01, 0).rolling(w).sum()
        bv = v.where((rets >= -0.01) & (rets <= 0.01), 0).rolling(w).sum()
        cv = v.where(rets < -0.01, 0).rolling(w).sum()
        sent[f"VR_{w}d"] = (av + bv / 2) / cv.replace(0, np.nan)

    if h is not None and l_ is not None:
        wvad = ((c - l_) - (h - c)) / (h - l_).replace(0, np.nan) * v
        sent["WVAD_20d"] = wvad.rolling(20).sum()
        sent["WVAD_60d"] = wvad.rolling(60).sum()

    if v is not None:
        sent["OBV_slope_20d"] = (v * np.sign(rets)).cumsum().pct_change(20)
        sent["force_index_20d"] = (c.diff() * v).rolling(20).mean()
        sent["CMF_20"] = (a - a.rolling(20).mean()) / a.rolling(20).std().replace(
            0, np.nan
        )

    if h is not None and l_ is not None:
        body = (c - l_).abs()
        upper_shadow = h - pd.concat([c, l_], axis=1).max(axis=1)
        sent["body_ratio_20d"] = body.rolling(20).mean() / (h - l_).rolling(
            20
        ).mean().replace(0, np.nan)
        sent["upper_shadow_ratio_20d"] = upper_shadow.rolling(20).mean() / (
            h - l_
        ).rolling(20).mean().replace(0, np.nan)
        sent["close_location_value"] = (c - l_) / (h - l_).replace(0, np.nan)

    for w in [2, 3, 5]:
        if len(rets) < w + 5:
            continue
        limit_up = (rets > 0.095).rolling(w).sum()
        sent[f"limit_up_{w}d_streak"] = limit_up / w
        limit_down = (rets < -0.095).rolling(w).sum()
        sent[f"limit_down_{w}d_streak"] = limit_down / w

    # Limit seal rate
    if limit_df is not None and len(limit_df) > 0 and "open_times" in limit_df.columns:
        seal_data = limit_df[["date", "symbol", "open_times", "limit_times"]].copy()
        seal_data["symbol"] = seal_data["symbol"].str.upper()
        seal_data["date"] = pd.to_datetime(seal_data["date"])
        seal_data = seal_data.drop_duplicates(["date", "symbol"], keep="last")
        seal_pivot = seal_data.pivot_table(
            index="date", columns="symbol", values="open_times", aggfunc="first"
        )
        seal_pivot = seal_pivot.reindex(c.index)
        sent["limit_seal_rate"] = 1.0 / (1.0 + seal_pivot.fillna(2))
        if "limit_times" in seal_data.columns:
            lt_pivot = seal_data.pivot_table(
                index="date", columns="symbol", values="limit_times", aggfunc="first"
            ).reindex(c.index)
            sent["limit_repeat_strength"] = lt_pivot

    sent["concept_heat"] = val_panel("turnover_ratio")
    if sent["concept_heat"] is not None:
        sent["concept_heat_rank"] = sent["concept_heat"].rank(axis=1, pct=True)

    # Baker-Wurgler composite
    bw_parts = []
    if tr_panel is not None and not tr_panel.empty:
        tr_w = tr_panel.rank(axis=1, pct=True)
        common = tr_w.columns.intersection(c.columns)
        bw_parts.append(tr_w[common])
    if "dividend_yield" in defense:
        dv_w = defense["dividend_yield"].rank(axis=1, pct=True)
        common = dv_w.columns.intersection(c.columns)
        bw_parts.append(dv_w[common])
    if bw_parts:
        bw_panel = sum(bw_parts) / len(bw_parts)
        sent["baker_wurgler_index"] = bw_panel

    add_factors("4_短线题材", sent)
    print(
        f"  {len(sent)} panels, {len(all_factors['4_短线题材'])} OK ({time.time() - st_sent:.1f}s)",
        flush=True,
    )

    # Output
    print("\n[Output] 写结果...", flush=True)
    all_rows = []
    for cat, items in all_factors.items():
        for name, r in items:
            row = {"category": cat, "factor": name, **r}
            all_rows.append(row)

    results_df = pd.DataFrame(all_rows)
    out_csv = OUTPUT_DIR / "comprehensive_eval_v4.csv"
    out_parquet = OUTPUT_DIR / "comprehensive_eval_v4.parquet"
    results_df.to_csv(out_csv, index=False)
    results_df.to_parquet(out_parquet, index=False)

    def compute_score(row):
        ic = abs(row.get("ic_5d", 0) or 0)
        ir = row.get("ir_5d", 0) or 0
        pos = row.get("pos_5d", 0) or 0.5
        nd = row.get("n_dates_5d", 50) or 50
        return (
            ic
            * (1 + abs(ir) / max(abs(ir), 1))
            * (1 + abs(pos - 0.5) * 2)
            * min(nd / 150, 1)
            * 100
        )

    results_df["score"] = results_df.apply(compute_score, axis=1)
    results_df.to_csv(OUTPUT_DIR / "scored_eval_v4.csv", index=False)

    print(f"\n{'=' * 90}")
    print("  v4 评估完成")
    print(f"{'=' * 90}")
    print(f"  Total: {len(results_df)} factors, {S} stocks, {len(c)} days")
    for cat in ["1_防御底仓", "2_进攻Alpha", "3_小盘暴露", "4_短线题材"]:
        sub = results_df[results_df["category"] == cat]
        print(f"  {cat}: {len(sub)} factors")
    print(f"\n  Saved: {out_csv}")

    for cat, cat_label in [
        ("1_防御底仓", "防御底仓"),
        ("2_进攻Alpha", "进攻Alpha"),
        ("3_小盘暴露", "小盘暴露"),
        ("4_短线题材", "短线题材"),
    ]:
        sub = results_df[results_df["category"] == cat].sort_values(
            "score", ascending=False, na_position="last"
        )
        if len(sub) == 0:
            continue
        print(f"\n{'=' * 90}")
        print(f"  {cat_label} Top 5:")
        print(f"{'=' * 90}")
        for _, r in sub.head(5).iterrows():
            ic5 = r.get("ic_5d", np.nan)
            ir5 = r.get("ir_5d", np.nan)
            score = r.get("score", 0)
            print(
                f"  {r['factor']:35s} IC5d={ic5:+.4f} IR5d={ir5:+.4f} Score={score:.1f}"
            )

    return results_df


if __name__ == "__main__":
    main()
