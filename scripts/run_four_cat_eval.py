"""
四类维度因子评估 — 120天窗口 + qfq-only 修复

评估四类因子在最近一周的表现:
1. 防御底仓 — 好公司 + 便宜 + 稳定 + 分红
2. 进攻 Alpha — 趋势 + 信息
3. 小盘暴露 (SMB)
4. 短线题材 — 散户情绪
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

CACHE = Path("data_cache/market_data/daily")
META_CACHE = Path("data_cache/market_data/meta")
FACTORS_CACHE = Path("data_cache/factors")


# ════════════════════════════════════════════════════════════════
# 数据加载（qfq-only + 120天窗口）
# ════════════════════════════════════════════════════════════════


def load_clean_panel(
    start_date: str = "2025-12-01", end_date: str = "2026-06-26"
) -> tuple:
    """加载干净的日线面板（qfq-only 去重）"""
    dates = sorted(
        d.split("=")[1]
        for d in os.listdir(CACHE / "stock_daily")
        if d.startswith("date=")
    )
    window_dates = [d for d in dates if start_date <= d <= end_date]

    all_dfs = []
    for dt in window_dates:
        dpath = CACHE / "stock_daily" / f"date={dt}"
        files = [f for f in os.listdir(dpath) if f.endswith(".parquet")]
        if not files:
            continue
        try:
            df = pd.read_parquet(dpath / files[0])
        except Exception:
            continue
        if "close" not in df.columns or "symbol" not in df.columns:
            continue
        if "adjust" in df.columns:
            df = df[df["adjust"] == "qfq"]
        df = df.drop_duplicates(subset=["symbol"])
        df["date"] = pd.to_datetime(dt)
        all_dfs.append(df)

    full = pd.concat(all_dfs, ignore_index=True)
    full["symbol"] = full["symbol"].str.upper().str.strip()

    c = (
        full.pivot_table(
            index="date", columns="symbol", values="close", aggfunc="first"
        )
        .sort_index()
        .astype(float)
    )
    c = c.dropna(axis=1, thresh=int(len(c) * 0.5))

    v = (
        full.pivot_table(
            index="date", columns="symbol", values="volume", aggfunc="first"
        )
        .sort_index()
        .astype(float)
    )
    v = v[c.columns.intersection(v.columns)]

    a = (
        full.pivot_table(
            index="date", columns="symbol", values="amount", aggfunc="first"
        )
        .sort_index()
        .astype(float)
        if "amount" in full.columns
        else v * c
    )
    a = a[c.columns.intersection(a.columns)]

    return c, v, a


def load_valuation_latest(end_date: str = "2026-06-26") -> pd.DataFrame:
    """加载最新的估值数据（PE/PB/PS/PCF/dv_ratio/total_market_cap）"""
    val_dir = CACHE / "stock_valuation"
    val_dates = sorted(
        d.split("=")[1] for d in os.listdir(val_dir) if d.startswith("date=")
    )
    val_dates = [d for d in val_dates if d <= end_date]

    # 拿最近一个非空的估值日
    latest = None
    for d in reversed(val_dates[-30:]):
        try:
            files = [
                f for f in os.listdir(val_dir / f"date={d}") if f.endswith(".parquet")
            ]
            if not files:
                continue
            df = pd.read_parquet(val_dir / f"date={d}" / files[0])
            if len(df) > 1000:
                latest = (d, df)
                break
        except Exception:
            continue
    if latest is None:
        return pd.DataFrame()
    df = latest[1]
    df["symbol"] = df["symbol"].str.upper().str.strip()
    df = df.set_index("symbol")
    print(f"  ▸ 估值数据截止: {latest[0]} ({len(df)} rows)")
    return df


def load_dividend_panel(
    cache_dir: str, close: pd.DataFrame, start_date: str, end_date: str
) -> pd.DataFrame | None:
    """从 meta/dividend 事件流重建分红 TTM 面板"""
    from analysis_v2.factors.portfolio_dividend import build_dividend_ttm_panel

    try:
        return build_dividend_ttm_panel(
            cache_dir=cache_dir,
            close=close,
            start_date=start_date,
            end_date=end_date,
        )
    except Exception as e:
        print(f"  ⚠️ 分红 TTM 重建失败: {e}")
        return None


def load_event_panel_cached(
    subdir: str, cols: list, start_date: str, end_date: str
) -> pd.DataFrame | None:
    """加载事件类数据 (大宗/龙虎榜/涨停池)"""
    base = CACHE / subdir
    if not base.exists():
        return None
    dirs = sorted(
        d for d in base.glob("date=*") if start_date <= d.name.split("=")[1] <= end_date
    )
    if not dirs:
        return None
    dfs = []
    for d in dirs:
        for fn in ("data.parquet", "data_0.parquet", "part_0000.parquet"):
            f = d / fn
            if f.exists():
                try:
                    df = pd.read_parquet(f, columns=cols)
                    df["date"] = d.name.split("=")[1]
                    dfs.append(df)
                except Exception:
                    pass
                break
    if not dfs:
        return None
    df = pd.concat(dfs, ignore_index=True)
    df["symbol"] = df["symbol"].str.upper().str.strip()
    return df


# ════════════════════════════════════════════════════════════════
# 因子计算（每类一组）
# ════════════════════════════════════════════════════════════════


def calc_defense_factors(c, v, a, rets, val_df) -> dict:
    """1. 防御底仓 — 好公司 + 便宜 + 稳定 + 分红"""
    log_ret = np.log(c / c.shift(1))
    factors = {}
    vol_60 = rets.rolling(60, min_periods=20).std()

    # --- Quality ---
    factors["quality_raw"] = (
        log_ret.rolling(60, min_periods=20).mean() / vol_60.replace(0, np.nan)
    ).iloc[-1]
    factors["quality_profitability"] = (
        rets.rolling(20, min_periods=15)
        .apply(lambda x: (x > 0).mean() if len(x) >= 15 else np.nan, raw=True)
        .iloc[-1]
        - 0.5
    )
    factors["quality_price_stability"] = -(
        vol_60 / c.rolling(60).mean().replace(0, np.nan)
    ).iloc[-1]

    # --- Value ---
    for col, name, invert in [
        ("pe_ratio", "value_pe_inv", True),
        ("pb_ratio", "value_pb_inv", True),
        ("ps_ratio", "value_ps_inv", True),
        ("pcf_ratio", "value_pcf_inv", True),
    ]:
        if col in val_df.columns:
            s = val_df[col].copy()
            if invert:
                s = 1.0 / s.clip(lower=1e-10).replace([np.inf, -np.inf, 0], np.nan)
            factors[name] = s.reindex(c.columns)

    # --- Low Vol / Sharpe ---
    for w in [20, 60, 120]:
        if len(rets) >= w:
            factors[f"volatility_{w}"] = rets.rolling(w, min_periods=20).std().iloc[-1]
            vol = rets.rolling(w, min_periods=20).std()
            sharpe = rets.rolling(w, min_periods=20).mean() / vol.replace(0, np.nan)
            factors[f"sharpe_{w}"] = sharpe.iloc[-1]

    if len(rets) >= 60:
        factors["downside_risk_60"] = (
            rets.rolling(60, min_periods=20)
            .apply(
                lambda x: float(x[x < 0].std()) if (x < 0).sum() > 5 else np.nan,
                raw=True,
            )
            .iloc[-1]
        )

    if len(rets) >= 20:
        factors["var_95_20"] = (
            rets.rolling(20, min_periods=10)
            .apply(
                lambda x: (
                    float(np.percentile(x[~np.isnan(x)], 5))
                    if (~np.isnan(x)).sum() >= 10
                    else np.nan
                ),
                raw=True,
            )
            .iloc[-1]
        )

    # --- Beta vs market ---
    mkt_ret = rets.mean(axis=1)
    if len(rets) >= 60:
        var_m = mkt_ret.rolling(60, min_periods=20).var()
        cov = rets.rolling(60, min_periods=20).cov(mkt_ret)
        beta = cov.div(var_m.values[:, None], axis=0).replace([np.inf, -np.inf], np.nan)
        factors["beta_60"] = beta.iloc[-1]

    # --- Dividend ---
    if "dv_ttm" in val_df.columns:
        factors["dividend_yield_ttm"] = val_df["dv_ttm"].reindex(c.columns)
    if "dv_ratio" in val_df.columns:
        factors["dividend_yield_trailing"] = val_df["dv_ratio"].reindex(c.columns)
    if "market_cap" in val_df.columns:
        factors["size_market_cap"] = np.log(val_df["market_cap"].reindex(c.columns))

    return factors


def calc_alpha_factors(c, v, a, rets) -> dict:
    """2. 进攻 Alpha — 趋势 + 信息"""
    log_ret = np.log(c / c.shift(1))
    vol_60 = rets.rolling(60, min_periods=20).std()
    factors = {}

    # --- Price Momentum ---
    factors["price_1w"] = c.pct_change(5).iloc[-1]
    factors["price_1m"] = c.pct_change(20).iloc[-1]
    factors["price_3m"] = (
        c.pct_change(60).iloc[-1] if len(c) >= 60 else c.pct_change(40).iloc[-1]
    )
    factors["rank_1m"] = factors["price_1m"].rank(pct=True)

    # MACD
    ema12 = c.ewm(span=12).mean()
    ema26 = c.ewm(span=26).mean()
    macd_line = ema12 - ema26
    signal = macd_line.ewm(span=9).mean()
    factors["macd_histogram"] = (macd_line - signal).iloc[-1]

    # TRIX
    ema1 = c.ewm(span=15).mean()
    ema2 = ema1.ewm(span=15).mean()
    ema3 = ema2.ewm(span=15).mean()
    trix = ema3.pct_change() * 100
    factors["trix"] = trix.iloc[-1]

    # --- VPIN / Order Imbalance ---
    signed_vol = v * np.sign(log_ret.fillna(0))
    for w in [5, 10, 20]:
        cum_signed = signed_vol.rolling(w, min_periods=3).sum()
        cum_vol = v.rolling(w, min_periods=3).sum().replace(0, np.nan)
        factors[f"vpin_{w}"] = (cum_signed.abs() / cum_vol).iloc[-1]
        factors[f"order_imbalance_{w}"] = (cum_signed / cum_vol).iloc[-1]

    # --- Amihud Illiquidity ---
    for w in [20, 60]:
        illiq = (rets.abs() / a.replace(0, np.nan)).rolling(w, min_periods=10).mean()
        factors[f"amihud_illiq_{w}"] = (-illiq).iloc[-1]
        factors[f"dollar_volume_{w}"] = np.log(
            a.rolling(w, min_periods=10).mean().iloc[-1]
        )

    impact = (rets.abs() / v).replace([np.inf, -np.inf], np.nan)
    factors["price_impact_20"] = (-impact.rolling(20, min_periods=10).mean()).iloc[-1]

    # --- Smart Money ---
    factors["avg_trade_price"] = a.iloc[-1] / v.iloc[-1].replace(0, np.nan)

    # OBV
    close_chg = c.diff()
    obv = (v * close_chg.apply(np.sign)).cumsum()
    factors["obv_slope_20"] = obv.diff(20).iloc[-1]

    # --- Analyst Signal Proxy (estimate revision from price momentum × volatility) ---
    # 缺乏分析师数据，用动量反转代理
    factors["momentum_reversal_5"] = -factors["price_1w"] * (
        1 / vol_60.iloc[-1].replace(0, np.nan)
    )

    return factors


def calc_smb_factors(c, v, a, val_df) -> dict:
    """3. 小盘暴露 (SMB)"""
    factors = {}

    # --- Size ---
    mc = None
    if "market_cap" in val_df.columns:
        mc = val_df["market_cap"].reindex(c.columns)

    factors["size"] = np.log(mc) if mc is not None else np.log(c.mean())
    size_mean = factors["size"].mean()
    factors["size_non_linear"] = -((factors["size"] - size_mean) ** 2)
    factors["size_cube"] = factors["size"] ** 3

    # SMB vs market
    rets = c.pct_change()
    smb_corr = rets.rolling(60, min_periods=20).corr(factors["size"])
    factors["size_beta_60"] = smb_corr.iloc[-1]

    return factors


def calc_theme_factors(c, v, a, rets, end_date: str) -> dict:
    """4. 短线题材 — 散户情绪"""
    factors = {}

    # --- Sentiment Indicators ---
    vr_up = (v[rets > 0]).sum(axis=1)
    vr_down = (v[rets < 0]).sum(axis=1)
    vr_ratio = vr_up / vr_down.replace(0, np.nan) * 100
    factors["vr"] = (
        float(vr_ratio.iloc[-1]) if hasattr(vr_ratio, "iloc") else float(vr_ratio)
    )

    psy = (rets > 0).rolling(12, min_periods=6).sum() / 12 * 100
    factors["psy_12"] = psy.iloc[-1] if hasattr(psy, "iloc") else pd.Series(psy)

    # AR / BR
    up_amt = (a[rets > 0]).sum(axis=1)
    dn_amt = (a[rets < 0]).sum(axis=1)
    factors["ar"] = (up_amt / (up_amt + dn_amt).replace(0, np.nan) * 100).iloc[-1]
    factors["br"] = (
        a.rolling(12)
        .apply(
            lambda x: (
                (np.nanmax(x) / np.nanmin(x) * 100)
                if (~np.isnan(x)).sum() >= 5
                else np.nan
            ),
            raw=True,
        )
        .iloc[-1]
    )

    # --- Volume / Amount Signals ---
    factors["volume_ratio_5d_20d"] = v.tail(5).mean() / v.tail(20).mean().replace(
        0, np.nan
    )
    factors["amount_ratio_5d_20d"] = a.tail(5).mean() / a.tail(20).mean().replace(
        0, np.nan
    )
    factors["sentiment_vol_abnormality"] = np.log(
        v.iloc[-1] / v.tail(20).mean().replace(0, np.nan)
    )
    factors["sentiment_amount_abnormality"] = np.log(
        a.iloc[-1] / a.tail(20).mean().replace(0, np.nan)
    )

    # --- OBV slope ---
    close_chg = c.diff()
    obv = (v * close_chg.apply(np.sign)).cumsum()
    factors["obv_slope_5"] = obv.diff(5).iloc[-1]

    # --- K-line ---
    body = (c.iloc[-1] - c.shift(1).iloc[-1]).abs()
    high_low = (c.rolling(2).max().iloc[-1] - c.rolling(2).min().iloc[-1]).replace(
        0, np.nan
    )
    factors["body_ratio"] = body / high_low
    factors["upper_shadow_ratio"] = (
        c.rolling(2).max().iloc[-1] - c.iloc[-1]
    ) / high_low
    factors["lower_shadow_ratio"] = (
        c.iloc[-1] - c.rolling(2).min().iloc[-1]
    ) / high_low
    factors["close_location_value"] = (c.iloc[-1] - c.rolling(2).min().iloc[-1]) / (
        c.rolling(2).max().iloc[-1] - c.rolling(2).min().iloc[-1]
    ).replace(0, np.nan)

    # --- Streak ---
    for w in [3, 5]:
        streak_up = rets.tail(w).apply(
            lambda x: (x > 0).all() * x.sum() / w if len(x) == w else np.nan, axis=0
        )
        streak_down = rets.tail(w).apply(
            lambda x: (x < 0).all() * x.sum() / w if len(x) == w else np.nan, axis=0
        )
        factors[f"streak_up_{w}"] = streak_up
        factors[f"streak_down_{w}"] = -streak_down

    # --- Limit Up (涨停) ---
    lu_df = load_event_panel_cached(
        "limit_up_pool", ["symbol"], start_date=end_date[:7] + "-01", end_date=end_date
    )
    if lu_df is not None and "symbol" in lu_df.columns:
        # 涨停出现频率
        lu_freq = lu_df.groupby("symbol").size() / 5
        factors["limit_up_freq_5d"] = lu_freq.reindex(c.columns).fillna(0)

    return factors


# ════════════════════════════════════════════════════════════════
# 评估 + 截面分析
# ════════════════════════════════════════════════════════════════


def factor_describe(s: pd.Series, ret_5d: pd.Series, name: str = "") -> str:
    """截面描述 + 5d IC + Q1-Q5 spread"""
    if isinstance(s, (int, float, np.integer, np.floating)):
        return f"scalar={s:.4f}"
    s = s.dropna()
    if len(s) < 50:
        return f"n={len(s)} (<50, skipped)"
    common = s.index.intersection(ret_5d.dropna().index)
    if len(common) < 50:
        return f"n={len(s)} common={len(common)}"
    s = s[common]
    rr = ret_5d[common]
    try:
        rho = s.corr(rr, method="spearman")
    except Exception:
        rho = np.nan
    try:
        cats = pd.qcut(
            s.rank(method="first"),
            5,
            labels=["Q1", "Q2", "Q3", "Q4", "Q5"],
            duplicates="drop",
        )
        g = rr.groupby(cats).mean() * 100
        spread = g.iloc[-1] - g.iloc[0]
        return (
            f"n={len(s)} | mean={s.mean():.4f} std={s.std():.4f} "
            f"min={s.min():.4f} p50={s.median():.4f} max={s.max():.4f} | "
            f"IC={rho:+.4f} | Q1={g.iloc[0]:+.2f}% Q5={g.iloc[-1]:+.2f}% spread={spread:+.2f}%"
        )
    except Exception:
        return f"n={len(s)} | IC={rho:+.4f}"


def main():
    print("=" * 70)
    print("  四类因子评估 (qfq-only + 120d window)")
    print("=" * 70)

    # ── 加载数据 ──
    c, v, a = load_clean_panel(start_date="2025-12-01", end_date="2026-06-26")
    val_df = load_valuation_latest(end_date="2026-06-26")
    rets = c.pct_change()

    # ── 计算四类因子 ──
    f_defense = calc_defense_factors(c, v, a, rets, val_df)
    f_alpha = calc_alpha_factors(c, v, a, rets)
    f_smb = calc_smb_factors(c, v, a, val_df)
    f_theme = calc_theme_factors(c, v, a, rets, end_date="2026-06-26")

    last_5 = c.index[-5:]
    ret_5d = c.loc[last_5[-1]] / c.loc[last_5[0]] - 1
    print(
        f"\n  Market 5d return: mean={ret_5d.mean() * 100:+.2f}% median={ret_5d.median() * 100:+.2f}%"
    )
    print(f"  Up/Down: {(ret_5d > 0).sum()}/{(ret_5d < 0).sum()} stocks\n")

    # ── 打印四类 ──
    cats = [
        ("1. 防御底仓 — 好公司 + 便宜 + 稳定 + 分红", f_defense),
        ("2. 进攻 Alpha — 趋势 + 信息", f_alpha),
        ("3. 小盘暴露 (SMB)", f_smb),
        ("4. 短线题材 — 散户情绪", f_theme),
    ]
    for title, factors in cats:
        print("=" * 70)
        print(f"  {title}")
        print("=" * 70)
        for name in sorted(factors.keys()):
            s = factors[name]
            desc = factor_describe(s, ret_5d, name)
            print(f"    {name:<35} {desc}")

    # ── 相关性 ──
    print("\n" + "=" * 70)
    print("  维度间相关性 (代表因子)")
    print("=" * 70)
    from scipy.stats import spearmanr

    reps = {
        "Alpha.price_1m": f_alpha.get("price_1m"),
        "Defense.quality": f_defense.get("quality_profitability"),
        "Defense.vol_60": f_defense.get("volatility_60"),
        "SMB.size": f_smb.get("size"),
        "VPIN.oi5": f_alpha.get("order_imbalance_5"),
        "Sentiment.psy": f_theme.get("psy_12"),
        "Sentiment.amt": f_theme.get("amount_ratio_5d_20d"),
        "Theme.streak_up_3": f_theme.get("streak_up_3"),
    }
    names = list(reps.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            s1 = reps.get(names[i])
            s2 = reps.get(names[j])
            if s1 is None or s2 is None:
                continue
            s1 = pd.Series(s1).dropna()
            s2 = pd.Series(s2).dropna()
            common = s1.index.intersection(s2.index)
            if len(common) > 100:
                r, _ = spearmanr(s1[common], s2[common])
                if abs(r) > 0.3:
                    print(f"    {names[i]:<25} vs {names[j]:<25}: ρ={r:+.4f}")

    # ── 本周 Top Spread ──
    print("\n" + "=" * 70)
    print("  本周最大分位差因子 (|spread| 排序, top 15)")
    print("=" * 70)
    all_factors = {**f_defense, **f_alpha, **f_smb, **f_theme}
    res = []
    for name, s in all_factors.items():
        if isinstance(s, (int, float, np.integer, np.floating)):
            continue
        ss = pd.Series(s).dropna()
        if len(ss) < 100:
            continue
        common = ss.index.intersection(ret_5d.index)
        if len(common) < 100:
            continue
        ss = ss[common]
        rr = ret_5d[common]
        try:
            cats_ = pd.qcut(
                ss.rank(method="first"),
                5,
                labels=["Q1", "Q2", "Q3", "Q4", "Q5"],
                duplicates="drop",
            )
            g = rr.groupby(cats_).mean() * 100
            spread = g.iloc[-1] - g.iloc[0]
            rho = ss.corr(rr, method="spearman")
            res.append((name, spread, rho, g.iloc[0], g.iloc[-1]))
        except Exception:
            continue
    res.sort(key=lambda x: abs(x[1]), reverse=True)
    print(f"    {'Factor':<35} {'Spread':>10} {'IC':>8} {'Q1%':>8} {'Q5%':>8}")
    for name, spread, rho, q1, q5 in res[:15]:
        print(f"    {name:<35} {spread:+10.2f} {rho:+8.4f} {q1:+8.2f} {q5:+8.2f}")


if __name__ == "__main__":
    main()
