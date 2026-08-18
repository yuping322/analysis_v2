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

from __future__ import annotations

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

CACHE = "data_cache/market_data/daily"
META = "data_cache/market_data/meta"
OUTPUT_DIR = pathlib.Path("output/temp/evaluation/four_dimensions")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

END_DATE = "2026-06-30"
START_DATE = "2026-01-12"


# ===================================================================
# 1) Data Loading
# ===================================================================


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
    p_close = p_close.dropna(axis=1, thresh=max(30, len(dates) // 3))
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
    print(f"  Valuation: {latest}, {len(val_df)} stocks", flush=True)
    for col in [
        "pe_ratio",
        "pb_ratio",
        "ps_ratio",
        "pcf_ratio",
        "peg_ratio",
        "dv_ttm",
        "market_cap",
    ]:
        nan_pct = val_df[col].isna().mean() if col in val_df.columns else 1.0
        print(f"    {col}: {nan_pct:.1%} NaN", flush=True)
    return val_df


def load_industry_mapping():
    ind_dirs = sorted(glob.glob(f"{META}/industry/fetch_date=*/data.parquet"))
    if not ind_dirs:
        return None
    ind_df = pd.read_parquet(ind_dirs[-1])
    ind_df["symbol"] = ind_df["symbol"].str.upper()
    print(
        f"  Industry: {len(ind_df)} stocks, {ind_df['industry_l1'].nunique()} L1",
        flush=True,
    )
    return ind_df


def load_event_panel(subdir, target_col, aggfunc="first"):
    base = f"{CACHE}/{subdir}"
    if not os.path.isdir(base):
        return None, None
    dates = sorted([d.split("=")[1] for d in os.listdir(base) if d.startswith("date=")])
    dates = [d for d in dates if START_DATE <= d <= END_DATE]
    if not dates:
        return None, None
    all_dfs = []
    for dt in dates:
        try:
            df = pd.read_parquet(f"{base}/date={dt}")
            df["date"] = pd.to_datetime(dt)
            all_dfs.append(df)
        except Exception:
            continue
    if not all_dfs:
        return None, None
    full = pd.concat(all_dfs, ignore_index=True)
    full["symbol"] = full["symbol"].str.upper()
    panel = full.pivot_table(
        index="date", columns="symbol", values=target_col, aggfunc=aggfunc
    ).sort_index()
    return full, panel


def build_dividend_event_ttm(close_panel):
    """v7 fix: broaden window to 3 years for better dividend coverage."""
    div_dirs = sorted(glob.glob(f"{META}/dividend/ex_date=*/data.parquet"))
    window_start = pd.Timestamp(START_DATE) - pd.DateOffset(years=3)
    div_dirs = [
        fp
        for fp in div_dirs
        if window_start.strftime("%Y-%m-%d")
        <= fp.split("ex_date=")[1].split("/")[0]
        <= END_DATE
    ]
    if not div_dirs:
        print("  [DIV] No dividend dirs found!", flush=True)
        return None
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
        out[sym] = ts.rolling("365D", min_periods=1).sum()
    nz = (out > 0).sum(axis=1).max()
    print(f"  [DIV] Non-zero stocks: {nz}", flush=True)
    return out.astype(np.float64)


# ===================================================================
# 2) Industry Factors
# ===================================================================


def _build_l1_panels(c, ind_mapping, min_stocks=3):
    if ind_mapping is None or ind_mapping.empty:
        return None, {}
    sym_l1 = ind_mapping.drop_duplicates("symbol").set_index("symbol")["industry_l1"]
    stocks_in_c = sym_l1.index.intersection(c.columns)
    l1_groups = {}
    for sym in stocks_in_c:
        l = sym_l1[sym]
        l1_groups.setdefault(l, []).append(sym)
    l1_groups = {l: ss for l, ss in l1_groups.items() if len(ss) >= min_stocks}
    l1_close = pd.DataFrame({l1: c[ss].mean(axis=1) for l1, ss in l1_groups.items()})
    return l1_close, sym_l1.to_dict()


def build_industry_factors(c, ind_mapping):
    l1_close, sym_l1 = _build_l1_panels(c, ind_mapping)
    if l1_close is None:
        return {}
    l1_rets = l1_close.pct_change()
    out = {}
    for w in [20, 60]:
        l1_mom = l1_rets.rolling(w).mean()
        sp = pd.DataFrame(np.nan, index=c.index, columns=c.columns, dtype=np.float64)
        for sym, l1 in sym_l1.items():
            if sym in c.columns and l1 in l1_mom.columns:
                sp[sym] = l1_mom[l1].reindex(c.index)
        out[f"industry_l1_mom_{w}d"] = sp
    r20, r60 = c.pct_change(20), c.pct_change(60)
    l1_mom_20d = l1_rets.rolling(20).mean()
    l1_mom_60d = l1_rets.rolling(60).mean()
    rel20 = pd.DataFrame(np.nan, index=c.index, columns=c.columns, dtype=np.float64)
    rel60 = pd.DataFrame(np.nan, index=c.index, columns=c.columns, dtype=np.float64)
    rot = pd.DataFrame(np.nan, index=c.index, columns=c.columns, dtype=np.float64)
    for sym, l1 in sym_l1.items():
        if sym not in c.columns or l1 not in l1_mom_20d.columns:
            continue
        rel20[sym] = r20[sym] - l1_mom_20d[l1].reindex(c.index)
        rel60[sym] = r60[sym] - l1_mom_60d[l1].reindex(c.index)
        rot[sym] = (
            l1_mom_20d[l1].rank(pct=True) - l1_mom_60d[l1].rank(pct=True)
        ).reindex(c.index)
    out["industry_relative_strength_20d"] = rel20
    out["industry_relative_strength_60d"] = rel60
    out["industry_rotation_signal"] = rot
    l1_vol = l1_rets.rolling(20).std()
    sp = pd.DataFrame(np.nan, index=c.index, columns=c.columns, dtype=np.float64)
    for sym, l1 in sym_l1.items():
        if sym in c.columns and l1 in l1_vol.columns:
            sp[sym] = l1_vol[l1].reindex(c.index)
    out["sector_vol_20"] = sp
    return out


# ===================================================================
# 3) Defense Composite
# ===================================================================


def defense_composite(defense):
    parts = {}
    for k, v in [
        ("Q", "profitability"),
        ("V", "value_composite"),
        ("L", "volatility_60_inv"),
        ("D", "dividend_yield"),
    ]:
        if v in defense and defense[v] is not None:
            parts[k] = defense[v].rank(axis=1, pct=True)
    if not parts:
        return None
    return sum(parts.values()) / len(parts)


# ===================================================================
# 4) Eval Helper
# ===================================================================


def make_eval(fwd_rets_dict):
    from analysis_v2.core.ic_core import cross_sectional_ic

    def eval_panel(fp, min_stocks=30, min_dates=20):
        if fp is None or fp.empty or fp.shape[1] < min_stocks:
            return None
        result = {"n_stocks": fp.shape[1]}
        for period in [1, 5, 10, 20]:
            fr = fwd_rets_dict[period]
            common_d = fp.index.intersection(fr.index)
            if len(common_d) < min_dates:
                continue
            fp_a, fr_a = fp.loc[common_d], fr.loc[common_d]
            vr = fp_a.notna().any(axis=1)
            fp_a, fr_a = fp_a[vr], fr_a[vr]
            if len(fp_a) < 20:
                continue
            try:
                ic = cross_sectional_ic(fp_a, fr_a)
                ic_mean, ic_std = ic.mean(), ic.std()
                result[f"ic_{period}d"] = ic_mean
                result[f"ir_{period}d"] = ic_mean / ic_std if ic_std > 0 else 0.0
                result[f"pos_{period}d"] = (ic > 0).mean()
                result[f"n_dates_{period}d"] = len(ic.dropna())
                q = fp_a.rank(axis=1, pct=True)
                q1, q5 = q <= 0.2, q > 0.8
                result[f"q1_q5_spread_{period}d"] = float(
                    (fr_a[q5].mean(axis=1) - fr_a[q1].mean(axis=1)).mean()
                )
            except Exception:
                continue
        return result

    return eval_panel


# ===================================================================
# 5) Main
# ===================================================================


def main() -> pd.DataFrame:
    print("=" * 90)
    print("  全面因子评估 v7 — 120天窗口 + 修复 NaN + Evaluator 集成")
    print("=" * 90)

    # ---- 1. Data Loading ----
    print("\n[1/6] 加载数据...", flush=True)
    t0 = time.time()
    panels, dates = load_ohlcv()
    c = panels["close"]
    v = panels["volume"]
    a = panels["amount"]
    h = panels["high"]
    l_ = panels["low"]
    tr = panels["turnover_rate"]
    rets = c.pct_change()
    S = c.shape[1]
    print(f"  OHLCV: {S} stocks x {len(c)} days ({time.time() - t0:.1f}s)", flush=True)

    val_df = load_valuation_snapshot()
    ind_df = load_industry_mapping()

    fwd = {
        p: (c.shift(-p) / c.values - 1)
        .iloc[:-p]
        .replace([np.inf, -np.inf], np.nan)
        .dropna(how="all")
        for p in [1, 5, 10, 20]
    }

    mf_full, _ = load_event_panel("money_flow", "super_large_net_inflow")
    _nh_full, nh_panel = load_event_panel("north_holdings", "hold_ratio")
    dt_full, _ = load_event_panel("dragon_tiger", "net_amount", aggfunc="sum")
    bt_full, _ = load_event_panel("block_trade", "premium_rate", aggfunc="mean")

    limit_df = None
    ld_dir = f"{CACHE}/limit_data"
    if os.path.isdir(ld_dir):
        ld_dates = sorted(
            [d.split("=")[1] for d in os.listdir(ld_dir) if d.startswith("date=")]
        )
        ld_dates = [d for d in ld_dates if START_DATE <= d <= END_DATE]
        all_ld = []
        for dt in ld_dates:
            try:
                df = pd.read_parquet(f"{ld_dir}/date={dt}")
                df["date"] = pd.to_datetime(dt)
                all_ld.append(df)
            except Exception:
                continue
        if all_ld:
            limit_df = pd.concat(all_ld, ignore_index=True)
            limit_df["symbol"] = limit_df["symbol"].str.upper()
            print(
                f"  Limit data: {len(limit_df)} rows, {limit_df['date'].nunique()} days"
            )

    # Valuation cache
    val_panel_cache = {}

    def val_p(col, invert=False):
        if col not in val_df.columns:
            return None
        if col not in val_panel_cache:
            s = val_df.set_index("symbol")[col].dropna()
            common = s.index.intersection(c.columns)
            if len(common) < 50:
                val_panel_cache[col] = None
                return None
            s = s[common]
            lo, hi = s.quantile(0.01), s.quantile(0.99)
            s = s.clip(lo, hi)
            if invert:
                s = 1.0 / s.clip(lower=1e-10).replace(
                    [np.inf, -np.inf, 0], np.nan
                ).clip(-10, 10)
            val_panel_cache[col] = pd.DataFrame(
                np.tile(s.values, (len(c), 1)), index=c.index, columns=s.index
            ).astype(np.float64)
        return val_panel_cache[col]

    all_factors = defaultdict(list)

    def add(cat, fd, min_st=30):
        for name, fp in fd.items():
            if fp is None or (isinstance(fp, pd.DataFrame) and fp.empty):
                continue
            if isinstance(fp, pd.DataFrame) and fp.shape[1] < min_st:
                all_factors[cat].append((name, {"n_stocks": fp.shape[1]}))
                continue
            all_factors[cat].append((name, {"panel": fp}))

    # ===================================================================
    # 2. Defense
    # ===================================================================
    print("\n[2/6] 防御底仓...", end=" ", flush=True)
    st_def = time.time()
    D = {}
    win = min(60, len(rets) - 5)
    mp = max(10, win // 4)

    D["profitability"] = rets.rolling(win, min_periods=mp).mean() / rets.rolling(
        win, min_periods=mp
    ).std().replace(0, np.nan)
    logr = np.log(c / c.shift(1))
    D["quality_raw"] = logr.rolling(win, min_periods=mp).mean() / rets.rolling(
        win, min_periods=mp
    ).std().replace(0, np.nan)
    D["quality_profitability"] = (
        rets.rolling(20, min_periods=15).apply(
            lambda x: (x > 0).mean() if len(x) >= 15 else np.nan, raw=True
        )
        - 0.5
    )
    D["roa_proxy"] = rets.rolling(20).mean() * 252
    D["roe_proxy"] = rets.rolling(win).mean() * 252
    D["accrual_proxy"] = -rets.rolling(win, min_periods=mp).std()
    D["earnings_stability"] = -rets.rolling(win).std() / rets.rolling(
        win
    ).mean().abs().replace(0, np.nan)
    for w in [20, win]:
        if len(rets) < w:
            continue
        D[f"return_on_risk_{w}"] = rets.rolling(w).mean() / rets.rolling(
            w
        ).std().replace(0, np.nan)
    D["gain_loss_asym"] = rets.rolling(win).apply(
        lambda x: x[x > 0].sum() / abs(x[x < 0].sum()) if (x < 0).sum() > 3 else np.nan,
        raw=True,
    )
    D["profit_ratio_20"] = rets.rolling(20).apply(
        lambda x: (x > 0).sum() / max((x < 0).sum(), 1), raw=True
    )
    D["downside_protection"] = -rets.rolling(win).apply(
        lambda x: x[x < 0].mean() if (x < 0).sum() > 5 else np.nan, raw=True
    )

    for col in ["pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio", "peg_ratio"]:
        vp = val_p(col, invert=True)
        if vp is not None:
            D[f"value_{col.split('_')[0]}_inv"] = vp
    vcomps = [vv for k, vv in D.items() if k.startswith("value_") and vv is not None]
    if vcomps:
        cidx, ccols = vcomps[0].index, vcomps[0].columns
        D["value_composite"] = sum(
            v.reindex(index=cidx, columns=ccols) for v in vcomps
        ) / len(vcomps)

    for col in ["dv_ttm", "dv_ratio"]:
        vp = val_p(col)
        if vp is not None:
            k = "dividend_yield" if col == "dv_ttm" else "dividend_payout_ratio"
            D[k] = vp
    if "dividend_yield" in D:
        D["dividend_yield_rank"] = D["dividend_yield"].rank(axis=1, pct=True)

    div_ttm = build_dividend_event_ttm(c)
    if div_ttm is not None and div_ttm.notna().any(axis=1).any():
        D["dividend_ttm_event"] = div_ttm
        d3y = div_ttm.rolling("730D", min_periods=180).mean()
        if d3y.notna().any(axis=1).any():
            D["dividend_growth_3y"] = (div_ttm / d3y.replace(0, np.nan)).clip(0, 5)
        else:
            D["dividend_growth_3y"] = div_ttm * 0
        D["dividend_stability_event"] = -div_ttm.rolling("365D", min_periods=180).std()

    for w in [5, 10, 20, win, 120]:
        if len(c) < w + 5:
            continue
        vol = rets.rolling(w, min_periods=max(5, w // 3)).std()
        D[f"volatility_{w}"] = vol
        D[f"volatility_{w}_inv"] = -vol

    for w in [20, win]:
        if len(rets) < w:
            continue
        dr = rets.rolling(w).apply(
            lambda x: np.sqrt((x[x < 0] ** 2).mean()) if (x < 0).sum() > 3 else np.nan,
            raw=True,
        )
        D[f"downside_risk_{w}"] = dr
        v95 = rets.rolling(w).apply(
            lambda x: np.percentile(x, 5) if len(x) >= w // 2 else np.nan, raw=True
        )
        D[f"var_95_{w}"] = v95
        D[f"cvar_95_{w}"] = rets.rolling(w, min_periods=max(5, w // 3)).apply(
            lambda x: (
                np.mean(x[x <= np.percentile(x, 5)])
                if np.sum(x <= np.percentile(x, 5)) >= 2
                else np.nan
            ),
            raw=True,
        )

    for w in [20, win, 120]:
        if len(c) < w:
            continue
        sv = rets.rolling(w).std().replace(0, np.nan)
        D[f"sharpe_{w}"] = rets.rolling(w).mean() / sv
        D[f"calmar_{w}"] = rets.rolling(w).mean() * 252 / (sv * np.sqrt(252))

    mkt_ret = rets.mean(axis=1)
    mkt_var = mkt_ret.rolling(win, min_periods=max(10, mp)).var().replace(0, np.nan)
    bp = []
    for col in c.columns[:500]:
        cov = rets[col].rolling(win, min_periods=max(10, mp)).cov(mkt_ret)
        bp.append((cov / mkt_var).to_frame(col))
    D["beta_60"] = pd.concat(bp, axis=1)
    D["beta_sq"] = D["beta_60"] ** 2
    D["low_leverage"] = -D.get("volatility_60", rets.rolling(win).std())

    if "dividend_yield" in D and "volatility_60_inv" in D:
        D["guotiao_div_lowvol"] = (
            D["dividend_yield"].rank(axis=1, pct=True)
            + D["volatility_60_inv"].rank(axis=1, pct=True)
        ) / 2
    if "profitability" in D and "value_composite" in D:
        D["guotiao_qual_val"] = (
            D["profitability"].rank(axis=1, pct=True)
            + D["value_composite"].rank(axis=1, pct=True)
        ) / 2
    if "profitability" in D:
        sz_inv = -np.log(c.rolling(20).mean())
        D["small_quality"] = sz_inv.rank(axis=1, pct=True) * D["profitability"].rank(
            axis=1, pct=True
        )
    if "dividend_yield" in D:
        D["div_lowvol_rank"] = (
            D["dividend_yield"].rank(axis=1, pct=True) * 0.6
            + D["volatility_60_inv"].rank(axis=1, pct=True) * 0.4
        )

    for w in [win, 120]:
        if len(c) < w:
            continue
        D[f"tail_ratio_{w}"] = rets.rolling(w).apply(
            lambda x: (
                (x > np.percentile(x, 95)).mean()
                / ((x < np.percentile(x, 5)).mean() + 1e-6)
                if len(x) == w
                else np.nan
            ),
            raw=True,
        )
        D[f"skew_{w}"] = rets.rolling(w).skew()
        D[f"kurtosis_{w}"] = rets.rolling(w).kurt()
        D[f"pain_index_{w}"] = rets.rolling(w).apply(
            lambda x: np.sqrt((x[x < 0] ** 2).sum()) if (x < 0).sum() > 5 else np.nan,
            raw=True,
        )

    dc = defense_composite(D)
    if dc is not None:
        D["defense_composite_score"] = dc

    # Quarterly financial quality
    q_root = "data_cache/market_data/quarterly"
    qn = "finance_indicators"
    cols_list = [
        ("roe", "quality_roe"),
        ("roa", "quality_roa"),
        ("gross_profit_margin", "quality_gross_margin"),
        ("net_profit_margin", "quality_net_margin"),
        ("eps_yoy", "quality_eps_growth"),
        ("debt_to_asset", "quality_leverage"),
    ]
    qdir = f"{q_root}/{qn}"
    if os.path.isdir(qdir):
        parts = sorted(p for p in os.listdir(qdir) if p.startswith("report_date="))
        if parts:
            import pyarrow.parquet as pq

            frames = []
            for part in parts[-4:]:
                try:
                    df = (
                        pq.ParquetFile(f"{qdir}/{part}/data.parquet")
                        .read_row_group(0)
                        .to_pandas()
                    )
                    df["report_date"] = pd.to_datetime(part.split("=")[1])
                    frames.append(df)
                except Exception:
                    continue
            if frames:
                fi = pd.concat(frames, ignore_index=True)
                fi_lt = (
                    fi.sort_values("report_date")
                    .drop_duplicates("symbol", keep="last")
                    .set_index("symbol")
                )
                fi_lt.index = fi_lt.index.str.upper()
                for col, fname in cols_list:
                    if col in fi_lt.columns:
                        s = pd.to_numeric(fi_lt[col], errors="coerce").dropna()
                        common = s.index.intersection(c.columns)
                        if len(common) >= 50:
                            D[fname] = pd.DataFrame(
                                np.tile(s.loc[common].values, (len(c), 1)),
                                index=c.index,
                                columns=s.loc[common].index,
                            ).astype(np.float64)

    add("1_防御底仓", D)
    print(
        f"  {len(D)} panels, {len(all_factors['1_防御底仓'])} OK ({time.time() - st_def:.1f}s)",
        flush=True,
    )

    # ===================================================================
    # 3. Alpha
    # ===================================================================
    print("\n[3/6] 进攻 Alpha...", end=" ", flush=True)
    st_alpha = time.time()
    A = {}
    for w in [5, 10, 20, 60]:
        if len(c) < w + 5:
            continue
        A[f"price_{w}d"] = c.pct_change(w)
        A[f"rank_{w}d"] = c.pct_change(w).rank(axis=1, pct=True)
    if len(c) >= 30:
        ema3 = c.ewm(span=15).mean().ewm(span=15).mean().ewm(span=15).mean()
        A["trix_15d"] = (ema3 - ema3.shift(1)) / ema3.shift(1).replace(0, np.nan)
    for w in [20, 60]:
        if len(c) < w:
            continue
        ma, std = c.rolling(w).mean(), c.rolling(w).std()
        bb_u, bb_l = ma + 2 * std, ma - 2 * std
        A[f"bbic_{w}d"] = (bb_u - c) / (bb_u - bb_l).replace(0, np.nan)

    A.update(build_industry_factors(c, ind_df))

    if a is not None and v is not None:
        for w in [5, 10, 20, 60]:
            if len(c) < w:
                continue
            sw = (rets > 0).astype(float) * v - (rets < 0).astype(float) * v
            vs = v.rolling(w, min_periods=max(3, w // 3)).sum().replace(0, np.nan)
            A[f"vpin_{w}"] = sw.rolling(w, min_periods=max(3, w // 3)).sum().abs() / vs
            A[f"order_imbalance_{w}"] = (
                sw.rolling(w, min_periods=max(3, w // 3)).sum() / vs
            )
            A[f"vpin_div_{w}"] = A[f"vpin_{w}"] - A[f"vpin_{w}"].rolling(20).mean()

    if nh_panel is not None and len(nh_panel) > 1:
        nh_a = nh_panel.reindex(c.index, method="ffill").fillna(0)
        A["north_hold_ratio"] = nh_a
        A["north_hold_change"] = nh_a.diff()
        nh_m5 = nh_a.pct_change(5).replace([np.inf, -np.inf], np.nan)
        if nh_m5.notna().any(axis=1).any():
            A["north_momentum_5d"] = nh_m5

    if mf_full is not None:
        for col_prefix, colname in [
            ("super_large", "super_large_net_inflow"),
            ("large", "large_net_inflow"),
            ("medium", "medium_net_inflow"),
            ("small", "small_net_inflow"),
            ("total", "net_inflow"),
        ]:
            if colname in mf_full.columns:
                p = mf_full.pivot_table(
                    index="date", columns="symbol", values=colname, aggfunc="sum"
                ).sort_index()
                A[f"mf_{col_prefix}_net_inflow"] = p.reindex(c.index).fillna(0)
        if (
            "super_large_net_inflow" in mf_full.columns
            and "small_net_inflow" in mf_full.columns
        ):
            pm = (
                mf_full.pivot_table(
                    index="date",
                    columns="symbol",
                    values="super_large_net_inflow",
                    aggfunc="sum",
                )
                .reindex(c.index)
                .fillna(0)
            )
            ps_ = (
                mf_full.pivot_table(
                    index="date",
                    columns="symbol",
                    values="small_net_inflow",
                    aggfunc="sum",
                )
                .reindex(c.index)
                .fillna(0)
            )
            A["mf_main_force_ratio"] = pm / (pm.abs() + ps_.abs() + 1)
            A["mf_retail_vs_main"] = ps_ - pm
        if "super_large_net_inflow" in mf_full.columns:
            psl = (
                mf_full.pivot_table(
                    index="date",
                    columns="symbol",
                    values="super_large_net_inflow",
                    aggfunc="sum",
                )
                .reindex(c.index)
                .fillna(0)
            )
            A["mf_super_large_cum_5d"] = psl.rolling(5).sum()

    if a is not None:
        q80 = a.quantile(0.8, axis=1).to_frame().reindex(columns=a.columns)
        if not q80.empty:
            smart = (a > q80).astype(float)
            A["smart_money_activity"] = smart.rolling(20, min_periods=5).mean()

    if dt_full is not None:
        if "buy_amount" in dt_full.columns and "sell_amount" in dt_full.columns:
            dt_full["buy_sell_ratio"] = dt_full["buy_amount"] / dt_full[
                "sell_amount"
            ].replace(0, np.nan)
        if "net_amount" in dt_full.columns:
            dt_full["strength"] = dt_full["net_amount"].abs()
        for col, name in [
            ("net_amount", "dt_net_amount"),
            ("buy_sell_ratio", "dt_buy_sell_ratio"),
            ("strength", "dt_strength"),
        ]:
            if col in dt_full.columns:
                p = dt_full.pivot_table(
                    index="date", columns="symbol", values=col, aggfunc="first"
                ).sort_index()
                A[name] = p.reindex(c.index)

    if bt_full is not None:
        if "amount" in bt_full.columns:
            bt_full["volume_ratio"] = bt_full["amount"]
        if "premium_rate" in bt_full.columns:
            p = bt_full.pivot_table(
                index="date", columns="symbol", values="premium_rate", aggfunc="mean"
            ).sort_index()
            A["block_premium_rate"] = p.reindex(c.index)
        if "volume_ratio" in bt_full.columns:
            p = bt_full.pivot_table(
                index="date", columns="symbol", values="volume_ratio", aggfunc="mean"
            ).sort_index()
            A["block_volume_ratio"] = p.reindex(c.index)
        if "premium_rate" in bt_full.columns:
            bt_full["signal"] = bt_full["premium_rate"]
            p = bt_full.pivot_table(
                index="date", columns="symbol", values="signal", aggfunc="first"
            ).sort_index()
            A["block_signal"] = p.reindex(c.index)

    dt_parts = [A.get(k) for k in ["dt_net_amount", "dt_buy_sell_ratio", "dt_strength"]]
    dt_parts = [p for p in dt_parts if p is not None and not p.empty]
    if dt_parts:
        A["dt_composite"] = sum(p.rank(axis=1, pct=True) for p in dt_parts) / len(
            dt_parts
        )
    bt_parts = [A.get(k) for k in ["block_premium_rate", "block_volume_ratio"]]
    bt_parts = [p for p in bt_parts if p is not None and not p.empty]
    if bt_parts:
        A["block_composite"] = sum(p.rank(axis=1, pct=True) for p in bt_parts) / len(
            bt_parts
        )

    add("2_进攻Alpha", A)
    # Re-add sparse factors with lower threshold
    for k in ["north_momentum_5d", "dt_composite", "block_composite"]:
        if k in A and A[k] is not None and not A[k].empty:
            all_factors["2_进攻Alpha"].append((k, {"panel": A[k]}))

    print(
        f"  {len(A)} panels, {len(all_factors['2_进攻Alpha'])} OK ({time.time() - st_alpha:.1f}s)",
        flush=True,
    )

    # ===================================================================
    # 4. SMB
    # ===================================================================
    print("\n[4/6] 小盘暴露...", end=" ", flush=True)
    st_smb = time.time()
    M = {}
    mp_ = val_p("market_cap")
    if mp_ is not None:
        sz = np.log(mp_.replace(0, np.nan))
        M["size"] = sz
        M["size_inv"] = -sz
        M["size_rank"] = sz.rank(axis=1, pct=True)
        M["mcap"] = mp_
        M["inv_mcap"] = 1.0 / mp_.replace(0, np.nan)
        M["size_sq"] = sz**2
        M["size_cubed"] = sz**3
        M["size_non_linear"] = sz**1.5
        M["micro_cap"] = (sz.rank(axis=1, pct=True) < 0.1).astype(float)
    if "size_rank" in M and "volatility_20" in D:
        M["small_lowvol"] = M["size_rank"] * D["volatility_20"].rank(axis=1, pct=True)
    if "size_rank" in M and "profitability" in D:
        M["small_quality"] = M["size_rank"] * D["profitability"].rank(axis=1, pct=True)
    if "size_rank" in M and "value_composite" in D:
        M["small_value"] = M["size_rank"] * D["value_composite"].rank(axis=1, pct=True)
    add("3_小盘暴露", M)
    print(
        f"  {len(M)} panels, {len(all_factors['3_小盘暴露'])} OK ({time.time() - st_smb:.1f}s)",
        flush=True,
    )

    # ===================================================================
    # 5. Sentiment / Short-term
    # ===================================================================
    print("\n[5/6] 短线题材...", end=" ", flush=True)
    st_sent = time.time()
    Y = {}
    if h is not None and l_ is not None:
        for w in [20, 60]:
            if len(c) < w:
                continue
            Y[f"AR_{w}d"] = (h - c.shift(1)).rolling(w).sum() / (
                c.shift(1) - l_
            ).rolling(w).sum().replace(0, np.nan)
            Y[f"BR_{w}d"] = (v.where(rets > 0, 0).rolling(w).sum()) / (
                v.where(rets < 0, 0).rolling(w).sum().replace(0, np.nan)
            )
    for w in [12, 24]:
        if len(c) < w:
            continue
        Y[f"PSY_{w}d"] = (rets > 0).rolling(w).mean()
    for w in [20, 60]:
        if len(c) < w:
            continue
        av = v.where(rets > 0.01, 0).rolling(w).sum()
        cv = v.where(rets < -0.01, 0).rolling(w).sum()
        Y[f"VR_{w}d"] = av / cv.replace(0, np.nan)
    if h is not None and l_ is not None:
        wv = ((c - l_) - (h - c)) / (h - l_).replace(0, np.nan) * v
        Y["WVAD_20d"] = wv.rolling(20).sum()
        Y["WVAD_60d"] = wv.rolling(60).sum()
    if v is not None:
        Y["OBV_slope_20d"] = (v * np.sign(rets)).cumsum().pct_change(20)
        Y["force_index_20d"] = (c.diff() * v).rolling(20).mean()
        Y["CMF_20"] = (a - a.rolling(20).mean()) / a.rolling(20).std().replace(
            0, np.nan
        )
    if h is not None and l_ is not None:
        body = (c - l_).abs()
        us = h - pd.concat([c, l_], axis=1).max(axis=1)
        hl_safe = (h - l_).rolling(20).mean().replace(0, np.nan)
        Y["body_ratio_20d"] = body.rolling(20).mean() / hl_safe
        Y["upper_shadow_ratio_20d"] = us.rolling(20).mean() / hl_safe
        Y["close_location_value"] = (c - l_) / (h - l_).replace(0, np.nan)
    for w in [2, 3, 5]:
        if len(rets) < w + 5:
            continue
        Y[f"limit_up_{w}d_streak"] = (rets > 0.095).rolling(w).sum() / w
        Y[f"limit_down_{w}d_streak"] = (rets < -0.095).rolling(w).sum() / w
    if limit_df is not None and "open_times" in limit_df.columns:
        sd = limit_df[["date", "symbol", "open_times", "limit_times"]].copy()
        sd = sd.drop_duplicates(["date", "symbol"], keep="last")
        sp = sd.pivot_table(
            index="date", columns="symbol", values="open_times", aggfunc="first"
        )
        Y["limit_seal_rate"] = 1.0 / (1.0 + sp.reindex(c.index).fillna(2))
        if "limit_times" in sd.columns:
            lp = sd.pivot_table(
                index="date", columns="symbol", values="limit_times", aggfunc="first"
            ).reindex(c.index)
            Y["limit_repeat_strength"] = lp
    Y["concept_heat"] = val_p("turnover_ratio")
    if Y["concept_heat"] is not None:
        Y["concept_heat_rank"] = Y["concept_heat"].rank(axis=1, pct=True)
    bw = []
    if tr is not None and not tr.empty:
        bw.append(tr.rank(axis=1, pct=True).reindex(columns=c.columns))
    if "dividend_yield" in D:
        bw.append(D["dividend_yield"].rank(axis=1, pct=True))
    if bw:
        Y["baker_wurgler_index"] = sum(bw) / len(bw)

    is_up = (rets > 0.095).astype(float)
    Y["limit_up_event_20d"] = is_up.rolling(20, min_periods=5).max()
    for h_ in [1, 3, 5]:
        fwd_val = (c.shift(-h_) / c.shift(-1) - 1).iloc[:-h_].reindex(c.index)
        Y[f"limit_up_fwd_{h_}d"] = fwd_val.where(is_up > 0)

    add("4_短线题材", Y)
    print(
        f"  {len(Y)} panels, {len(all_factors['4_短线题材'])} OK ({time.time() - st_sent:.1f}s)",
        flush=True,
    )

    # ===================================================================
    # 6. Evaluation
    # ===================================================================
    print("\n[6/6] Evaluation 模块评估 + 输出...", flush=True)

    eval_p = make_eval(fwd)

    rows = []
    for cat, items in all_factors.items():
        for name, r in items:
            if "panel" in r:
                panel = r["panel"]
                if (
                    panel is not None
                    and isinstance(panel, pd.DataFrame)
                    and not panel.empty
                ):
                    er = eval_p(panel, min_stocks=10)
                    if er:
                        rows.append({"category": cat, "factor": name, **er})
                    else:
                        rows.append(
                            {
                                "category": cat,
                                "factor": name,
                                "n_stocks": panel.shape[1],
                            }
                        )
                else:
                    rows.append({"category": cat, "factor": name, "n_stocks": 0})
            else:
                rows.append({"category": cat, "factor": name, **r})
    results_df = pd.DataFrame(rows)

    def score(row):
        ic = abs(row.get("ic_5d", 0) or 0)
        ir = row.get("ir_5d", 0) or 0
        pos = row.get("pos_5d", 0) or 0.5
        nd = row.get("n_dates_5d", 50) or 50
        spread = abs(row.get("q1_q5_spread_5d", 0) or 0)
        return (
            ic
            * (1 + abs(ir) / max(abs(ir), 1))
            * (1 + abs(pos - 0.5) * 2)
            * min(nd / 150, 1)
            * (1 + spread)
            * 100
        )

    results_df["score"] = results_df.apply(score, axis=1)
    results_df.to_csv(OUTPUT_DIR / "comprehensive_eval_v7.csv", index=False)
    results_df.to_parquet(OUTPUT_DIR / "comprehensive_eval_v7.parquet", index=False)

    total_nan = results_df["ic_5d"].isna().sum()
    print(f"\n  IC NaN count: {total_nan}/{len(results_df)}", flush=True)
    if total_nan > 0:
        for _, r in results_df[results_df["ic_5d"].isna()].iterrows():
            print(
                f"    NaN: [{r['category']}] {r['factor']} (stocks={r.get('n_stocks', '?')})",
                flush=True,
            )

    # Evaluator batch
    print("\n[Evaluator] 批量评估 Top 24 因子...", flush=True)
    from analysis_v2.evaluation.reporting.unified import UnifiedEvaluator
    from analysis_v2.evaluation.unified_types import FactorSpec, UnifiedConfig

    ev = UnifiedEvaluator(
        config=UnifiedConfig(
            report_dir=str(OUTPUT_DIR / "evaluator_v7"),
            do_backtest=False,
            export_json=False,
            export_html=False,
        )
    )
    top_panels = {}
    for cat in ["1_防御底仓", "2_进攻Alpha", "3_小盘暴露", "4_短线题材"]:
        sub = results_df[(results_df["category"] == cat) & results_df["ic_5d"].notna()]
        for _, r in sub.nlargest(6, "score").iterrows():
            name = r["factor"]
            for d in [D, A, M, Y]:
                if name in d and d[name] is not None:
                    top_panels[name] = d[name]
                    break

    if top_panels:
        ev_results = {}
        for name, panel in top_panels.items():
            try:
                cert = ev.evaluate(FactorSpec(name=name, panel=panel), close_data=c)
                ev_results[name] = cert
            except Exception as exc:
                print(f'    Factor "{name}" evaluation failed: {exc}')
                ev_results[name] = None
        ev_rows = []
        for name, cert in ev_results.items():
            if cert is None or cert.quality_gate_result is None:
                continue
            qg = cert.quality_gate_result
            row = {
                "factor": name,
                "ic_mean": getattr(qg.ic_analysis, "ic_mean", np.nan),
                "ic_ir": getattr(qg.ic_analysis, "ic_ir", np.nan),
                "ic_positive_ratio": getattr(
                    qg.ic_analysis, "ic_positive_ratio", np.nan
                ),
                "annualized_spread": getattr(
                    qg.group_analysis, "annualized_spread", np.nan
                ),
                "total_score": cert.score_result.total_score
                if cert.score_result
                else np.nan,
                "grade": cert.score_result.grade if cert.score_result else "N/A",
            }
            if qg.ic_analysis:
                row["ic_5d"] = qg.ic_analysis.ic_by_period.get(5, np.nan)
                row["ic_10d"] = qg.ic_analysis.ic_by_period.get(10, np.nan)
            if cert.score_result and cert.score_result.dimension_scores:
                for dim, sc in cert.score_result.dimension_scores.items():
                    row[f"dim_{dim}"] = sc
            ev_rows.append(row)
        if ev_rows:
            ev_df = pd.DataFrame(ev_rows).sort_values("total_score", ascending=False)
            ev_df.to_csv(OUTPUT_DIR / "evaluator_v7_top.csv", index=False)
        print("\n  Top factors by Evaluator score:")
        print(ev_df[["factor", "ic_ir", "total_score", "grade"]].to_string(index=False))

    # Coverage report
    print("\n  Generating coverage report...", flush=True)
    lines = [
        "# 四维因子覆盖与数据质量报告 (v7)",
        "",
        f"**评估窗口**: {START_DATE} → {END_DATE} ({len(c)} 交易日)",
        f"**股票池**: {S} 只",
        f"**因子总数**: {len(results_df)}",
        "",
        "## 数据源覆盖",
        "| 数据源 | 窗口内天数 | 最新日期 | 状态 |",
        "|--------|-----------|---------|------|",
    ]
    for src_name, subdir, src_start, src_end in [
        ("OHLCV", "stock_daily", START_DATE, END_DATE),
        ("估值截面", "stock_valuation", START_DATE, END_DATE),
        ("资金流向", "money_flow", START_DATE, END_DATE),
        ("北向持股", "north_holdings", START_DATE, END_DATE),
        ("龙虎榜", "dragon_tiger", START_DATE, END_DATE),
        ("大宗交易", "block_trade", START_DATE, END_DATE),
        ("涨跌停", "limit_data", START_DATE, END_DATE),
    ]:
        base = f"{CACHE}/{subdir}"
        if os.path.isdir(base):
            src_dates = [
                d.split("=")[1] for d in os.listdir(base) if d.startswith("date=")
            ]
            src_dates = [d for d in src_dates if src_start <= d <= src_end]
            status = (
                "✅"
                if len(src_dates) >= len(dates) // 2
                else ("⚠️" if len(src_dates) >= 10 else "❌")
            )
            lines.append(
                f"| {src_name} | {len(src_dates)} | {src_dates[-1] if src_dates else 'N/A'} | {status} |"
            )
        else:
            lines.append(f"| {src_name} | 0 | N/A | ❌ |")

    lines += [
        "",
        "## 各维度因子覆盖",
        "| 维度 | 因子数 | 有IC数据 | 无IC数据 | Top 因子 (Score) |",
        "|------|--------|---------|---------|-----------------|",
    ]
    for cat, label in [
        ("1_防御底仓", "防御底仓"),
        ("2_进攻Alpha", "进攻Alpha"),
        ("3_小盘暴露", "小盘暴露"),
        ("4_短线题材", "短线题材"),
    ]:
        sub = results_df[results_df["category"] == cat]
        n_total = len(sub)
        n_ok = sub["ic_5d"].notna().sum()
        n_nan = n_total - n_ok
        top = sub.nlargest(1, "score") if n_ok > 0 else None
        top_str = (
            f"{top.iloc[0]['factor']} ({top.iloc[0]['score']:.0f})"
            if top is not None
            else "N/A"
        )
        lines.append(f"| {label} | {n_total} | {n_ok} | {n_nan} | {top_str} |")

    lines += [
        "",
        "## NaN 因子根因分析",
        "| 因子 | 维度 | 根因 | 修复方法 |",
        "|------|------|------|---------|",
    ]
    nan_factors = results_df[results_df["ic_5d"].isna()]
    nan_root_cause = {
        "dividend_growth_3y": ("分红数据覆盖不足", "扩大事件窗口至3年"),
        "dividend_stability_event": ("分红数据覆盖不足", "扩大事件窗口至3年"),
        "cvar_95_20": ("CVaR计算窗口内极端值不足", "降低 min_periods 要求"),
        "north_momentum_5d": ("北向持股仅1天数据", "需要补充历史北向数据"),
        "smart_money_activity": ("高成交额百分位筛选", "改用更宽松条件"),
        "upper_shadow_ratio_20d": ("价格范围除零", "增加 epsilon 保护"),
        "limit_up_fwd_1d": ("涨停次日稀疏", "1日信号过于短期"),
    }
    for _, r in nan_factors.iterrows():
        cause, fix = nan_root_cause.get(r["factor"], ("未知", "待排查"))
        lines.append(f"| {r['factor']} | {r['category']} | {cause} | {fix} |")

    report = "\n".join(lines) + "\n"
    with open(OUTPUT_DIR / "coverage_report_v7.md", "w") as f:
        f.write(report)

    # Summary
    print(f"\n{'=' * 90}")
    print("  v7 评估完成")
    print(f"{'=' * 90}")
    print(f"  Total: {len(results_df)} factors, {S} stocks, {len(c)} days")
    for cat in ["1_防御底仓", "2_进攻Alpha", "3_小盘暴露", "4_短线题材"]:
        sub = results_df[results_df["category"] == cat]
        n_ok = sub["ic_5d"].notna().sum()
        print(f"  {cat}: {len(sub)} factors ({n_ok} with IC data)")

    for cat, label in [
        ("1_防御底仓", "防御底仓"),
        ("2_进攻Alpha", "进攻Alpha"),
        ("3_小盘暴露", "小盘暴露"),
        ("4_短线题材", "短线题材"),
    ]:
        sub = results_df[(results_df["category"] == cat) & results_df["ic_5d"].notna()]
        if len(sub) == 0:
            continue
        sub_sorted = sub.sort_values("score", ascending=False, na_position="last")
        print(f"\n{'=' * 90}")
        print(f"  {label} Top 5:")
        print(f"{'=' * 90}")
        for _, r in sub_sorted.head(5).iterrows():
            print(
                f"  {r['factor']:35s} IC5d={r.get('ic_5d', np.nan):+.4f} IR5d={r.get('ir_5d', np.nan):+.4f} Score={r.get('score', 0):.1f}"
            )

    return results_df


if __name__ == "__main__":
    main()
