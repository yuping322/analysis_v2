#!/usr/bin/env python3
"""
Market Analysis v3  -  13分类 × 12维市场分析

完整修复:
1. is_suspended 数据异常处理
2. bias_X 列名映射 (bias5 而不是 bias_5)
3. 因子轮动计算修复
4. + 行业轮动 (申万行业分类)
5. + 资金流向 (北向资金)
6. + 概念题材情绪 (Concept Sentiment)
7. + 宏观体制数据 (宏观覆盖层)
8. + 5个新因子类别: 成长性, 杠杆风险, 会计质量, 交易活跃, 技术摆动

Usage:
    uv run python scripts/market_analysis_v3.py --weeks 4 [--verbose]
    uv run python scripts/market_analysis_v3.py --start 20260601 --end 20260626 [--verbose]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger("market_analysis")


# ═══════════════════════════════════════════════════════════════
# 9 Portfolio Categories (组合构建视角)  -  原4类 + 新增5类
# ═══════════════════════════════════════════════════════════════

CATEGORY_MAP = {
    # ── 原4类 ──
    "Defense_Quality": [
        "profit_margin_ttm",
        "operating_profit_ratio",
        "operating_profit_to_total_profit",
        "operating_profit_to_operating_revenue",
        "roaebitttm",
        "roa_ttm",
        "roe_ttm",
        "roa_ttm_8y",
        "roe_ttm_8y",
        "gross_profit_ttm",
        "operating_profit_ttm",
        "operating_profit_per_share_ttm",
    ],
    "Defense_Value": [
        "earnings_yield",
        "book_to_price_ratio",
        "sales_to_price_ratio",
        "cash_flow_to_price_ratio",
    ],
    "Defense_LowVol": [
        "variance20",
        "variance60",
        "variance120",
        "beta",
        "raw_beta",
        "residual_volatility",
        "turnover_volatility",
    ],
    "Defense_LowVol_inv": [
        "sharpe_ratio_20",
        "sharpe_ratio_60",
        "sharpe_ratio_120",
    ],
    "Alpha_Momentum": [
        "momentum",
        "bbic",
        "plrc6",
        "plrc12",
        "plrc24",
        "trix5",
        "trix10",
        "roc6",
        "roc12",
        "roc20",
        "roc60",
        "bias5",
        "bias10",
        "bias20",
        "bias60",
    ],
    "SMB_Size_inv": [
        "market_cap",
        "circulating_market_cap",
        "natural_log_of_market_cap",
        "size",
        "non_linear_size",
        "cube_of_size",
    ],
    "Theme_Sentiment": [
        "ar",
        "br",
        "arbr",
        "psy",
        "vr",
        "wvad",
        "mawvad",
        "vmacd",
    ],
    "Theme_MoneyFlow": [
        "money_flow_20",
    ],
    # ── 新增5类 (2026-07-01) ──
    "Growth_Growth": [
        "earnings_growth",
        "sales_growth",
        "net_profit_growth_rate",
        "operating_revenue_growth_rate",
        "total_asset_growth_rate",
        "total_profit_growth_rate",
        "roe_ttm",
        "roa_ttm",
        "peg",
    ],
    "Leverage_Risk_inv": [
        "leverage",
        "book_leverage",
        "market_leverage",
        "mlev",
        "debt_to_asset_ratio",
        "debt_to_equity_ratio",
        "long_debt_to_asset_ratio",
        "debt_to_tangible_equity_ratio",
    ],
    "Quality_Accounting_inv": [
        "acca",
        "dsri",
        "gmi",
        "sgai",
        "lvgi",
        "sgi",
        "degm",
        "operatenetincome",
    ],
    "Activity_Trading": [
        "volume1m",
        "share_turnover_monthly",
        "davol5",
        "davol10",
        "davol20",
        "vroc6",
        "vroc12",
        "tvma20",
        "tvma6",
        "tvstd20",
        "tvstd6",
        "vosc",
    ],
    "Technical_Oscillator": [
        "cci10",
        "cci15",
        "cci20",
        "cci88",
        "bias5",
        "bias10",
        "bias20",
        "bias60",
        "mfi14",
        "macdc",
        "atr14",
        "atr6",
        "mass",
    ],
    # ── 补充因子 (2026-07-01, target fix) ──
    "Liquidity_Solvency": [
        "current_ratio",
        "quick_ratio",
        "super_quick_ratio",
    ],
    "Operational_Efficiency": [
        "asset_turnover_ttm",
        "inventory_turnover_rate",
        "current_asset_turnover_rate",
    ],
    "CashFlow_Quality": [
        "cfo_to_ev",
        "net_operate_cash_flow_to_asset",
        "cash_rate_of_sales",
    ],
    "Analyst_Sentiment": [
        "predicted_earnings_to_price_ratio",
        "short_term_predicted_earnings_growth",
    ],
    "Defense_Dividend": [
        "earnings_yield",
        "earnings_yield_pctrank",
    ],
    "Alpha_IndustryMomentum": [
        "industry_momentum_rank",
    ],
    "Theme_Momentum": [
        "is_limit",
    ],
    "Theme_SentimentComposite": [
        "bw_sentiment",
    ],
}

MACRO_CATEGORIES = {
    "防御底仓(Defense)": [
        "Defense_Quality",
        "Defense_Value",
        "Defense_LowVol",
        "Defense_LowVol_inv",
        "Defense_Dividend",
    ],
    "进攻Alpha(Alpha)": ["Alpha_Momentum", "Alpha_IndustryMomentum"],
    "小盘SMB(SMB)": ["SMB_Size_inv"],
    "短线题材(Theme)": [
        "Theme_Sentiment",
        "Theme_MoneyFlow",
        "Theme_Momentum",
        "Theme_SentimentComposite",
    ],
    "成长性(Growth)": ["Growth_Growth"],
    "杠杆风险(Leverage)": ["Leverage_Risk_inv"],
    "会计质量(Accounting)": ["Quality_Accounting_inv"],
    "交易活跃(Activity)": ["Activity_Trading"],
    "技术摆动(Oscillator)": ["Technical_Oscillator"],
    "流动性偿债(Liquidity)": ["Liquidity_Solvency"],
    "运营效率(Efficiency)": ["Operational_Efficiency"],
    "现金流质量(CashFlow)": ["CashFlow_Quality"],
    "分析师预期(Analyst)": ["Analyst_Sentiment"],
}


# ═══════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════


def safe_zscore(s: pd.Series) -> pd.Series:
    p1 = s.quantile(0.01)
    p99 = s.quantile(0.99)
    if p1 < p99:
        clipped = s.clip(p1, p99)
        mu = clipped.mean()
        std = clipped.std()
    else:
        mu = s.mean()
        std = s.std()
    if std == 0 or pd.isna(std):
        return pd.Series(0.0, index=s.index)
    return ((s - mu) / std).clip(-3, 3)


def build_category_scores(df: pd.DataFrame) -> dict[str, pd.Series]:
    scores = {}
    for cat_name, cols in CATEGORY_MAP.items():
        invert = cat_name.endswith("_inv")
        available = [c for c in cols if c in df.columns]
        if not available:
            continue
        data = df[available].dropna(axis=1, how="all")
        if data.empty:
            continue
        z_list = []
        for col in data.columns:
            z = safe_zscore(data[col])
            if invert:
                z = -z
            z_list.append(z)
        if z_list:
            scores[cat_name] = pd.concat(z_list, axis=1).mean(axis=1)
    return scores


def macro_category_scores(scores: dict[str, pd.Series]) -> dict[str, pd.Series]:
    result = {}
    for macro, subs in MACRO_CATEGORIES.items():
        avail = [scores[s] for s in subs if s in scores]
        if avail:
            result[macro] = pd.concat(avail, axis=1).mean(axis=1)
    return result


def compute_supplementary_factors(
    df: pd.DataFrame, ind_map: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Compute supplementary factors from existing CSV columns.

    Adds computed columns that address the known gaps:
    1. bw_sentiment (Baker-Wurgler style) - composite of AR, BR, PSY, VR, WVAD, MAWVAD, VMACD
    2. industry_momentum_rank - rank of stock's industry return across sectors
    3. earnings_yield_pctrank - percentile rank of earnings_yield (dividend proxy)
    """
    # 1. Baker-Wurgler style sentiment composite
    bw_components = [
        c
        for c in ["ar", "br", "psy", "vr", "wvad", "mawvad", "vmacd"]
        if c in df.columns
    ]
    if len(bw_components) >= 3:
        bw_parts = []
        for col in bw_components:
            s = df[col].astype(float)
            mu, std = s.mean(), s.std()
            if std > 0 and not pd.isna(std):
                bw_parts.append(((s - mu) / std).clip(-3, 3))
        if bw_parts:
            df["bw_sentiment"] = pd.concat(bw_parts, axis=1).mean(axis=1)

    # 2. Industry momentum rank (if industry mapping is provided)
    if ind_map is not None and "momentum" in df.columns:
        ind_map = ind_map.copy()
        ind_map["factor_symbol"] = ind_map["factor_symbol"].str.lower().str.strip()
        df_merged = df.reset_index().merge(
            ind_map[["factor_symbol", "industry_l1"]],
            left_on="instrument",
            right_on="factor_symbol",
            how="left",
        )
        if "industry_l1" in df_merged.columns:
            ind_mom = df_merged.groupby("industry_l1")["momentum"].mean().rank(pct=True)
            ind_map_col = df_merged["industry_l1"].map(ind_mom)
            ind_map_col.index = df.index
            df["industry_momentum_rank"] = ind_map_col

    # 3. earnings_yield percentile rank (dividend/value proxy)
    if "earnings_yield" in df.columns:
        s = df["earnings_yield"].astype(float)
        df["earnings_yield_pctrank"] = s.rank(pct=True)

    return df


def to_factor_symbol(s: str) -> str:
    """Convert '600679.sh' -> '600679.XSHG' or '300750.sz' -> '300750.XSHE'"""
    try:
        code, suffix = s.rsplit(".", 1)
        if suffix == "sh":
            return f"{code}.XSHG"
        if suffix == "sz":
            return f"{code}.XSHE"
        return s
    except Exception:
        return s


# ═══════════════════════════════════════════════════════════════
# Data Loaders
# ═══════════════════════════════════════════════════════════════


def load_industry_mapping(
    path: str = "data_cache/market_data/meta/industry",
) -> pd.DataFrame | None:
    """Load 申万行业分类 and return symbol->industry_l1 mapping."""
    path = Path(path)
    dirs = sorted(path.glob("fetch_date=*"))
    if not dirs:
        logger.warning("No industry mapping found")
        return None
    try:
        ind = pd.read_parquet(dirs[-1])
        ind["factor_symbol"] = ind["symbol"].apply(to_factor_symbol)
        ind["factor_symbol"] = ind["factor_symbol"].str.lower().str.strip()
        return ind[["factor_symbol", "industry_l1", "industry_l2"]]
    except Exception as e:
        logger.warning(f"Failed to load industry mapping: {e}")
        return None


def load_north_money(
    path: str = "data_cache/market_data/daily/north_money",
    n_dates: int = 30,
) -> pd.DataFrame | None:
    """Load recent north-bound capital flow data."""
    path = Path(path)
    dirs = sorted(path.glob("date=*"))
    if not dirs:
        logger.warning("No north money data found")
        return None
    rows = []
    for d in dirs[-n_dates:]:
        try:
            df = pd.read_parquet(d / "data.parquet")
            rows.append(df)
        except Exception:
            pass
    if not rows:
        return None
    result = pd.concat(rows, ignore_index=True)
    result["trade_date"] = pd.to_numeric(result["trade_date"], errors="coerce")
    result = result.dropna(subset=["trade_date"]).sort_values("trade_date")
    for col in ["north_money", "south_money", "ggt_ss", "ggt_sz"]:
        if col in result.columns:
            result[col] = pd.to_numeric(result[col], errors="coerce")
    return result


def load_macro_regime(
    cache_dir: str = "data_cache/market_data/daily",
) -> dict:
    """加载宏观体制数据 (SHIBOR, 国债收益率, PMI, CPI, M2) 作为时间序列覆盖层."""
    result = {}
    for name, subdir, col in [
        ("shibor_on", "shibor_rate", "on"),
        ("bond_10y", "bond_yield", "yield_cn_10y"),
        ("bond_2y", "bond_yield", "yield_cn_2y"),
        ("bond_spread_10_2", "bond_yield", "yield_cn_spread_10_2"),
        ("pmi", "pmi_index", "pmi_manufacturing"),
        ("cpi_yoy", "cpi_data", "cpi_yoy"),
        ("m2_yoy", "m2_supply", "m2_yoy"),
    ]:
        ts = _load_macro_ts(f"{cache_dir}/{subdir}", col)
        if ts:
            result[name] = ts
    logger.info(f"Loaded macro regime: {list(result.keys())}")
    return result


def _load_macro_ts(base_dir: str, col: str) -> dict[str, float] | None:
    """Helper: load macro time series from parquet partition."""
    from pathlib import Path

    base = Path(base_dir)
    if not base.exists():
        return None
    dirs = sorted(base.glob("date=*"))
    if not dirs:
        return None
    result = {}
    for d in dirs:
        date_str = d.name.split("=")[1]
        fpath = d / "data.parquet"
        if fpath.exists():
            try:
                df = pd.read_parquet(fpath)
                if col in df.columns:
                    val = df[col].iloc[0]
                    if pd.notna(val):
                        result[date_str] = float(val)
            except Exception:
                pass
    return result or None


def analyze_concept_sentiment(
    cache_dir: str = "data_cache/market_data/daily",
) -> dict:
    """加载并分析概念题材情绪热度."""
    from pathlib import Path

    base = Path(cache_dir) / "concept_sentiment"
    if not base.exists():
        return {"available": False}
    dirs = sorted(base.glob("date=*"))
    if not dirs:
        return {"available": False}
    latest_dir = dirs[-1]
    date_str = latest_dir.name.split("=")[1]
    try:
        df = pd.read_parquet(latest_dir / "data.parquet")
        if df.empty:
            return {"available": False}
        result = {"available": True, "date": date_str, "n_concepts": len(df)}
        nonzero = df[df["sentiment_mean"] != 0]
        hot = (
            nonzero.nlargest(5, "sentiment_mean")[["concept", "sentiment_mean"]]
            if len(nonzero) >= 5
            else df.nlargest(5, "sentiment_mean")[["concept", "sentiment_mean"]]
        )
        cold = df.nsmallest(5, "sentiment_mean")[["concept", "sentiment_mean"]]
        for i, (_, row) in enumerate(hot.iterrows(), 1):
            result[f"hot{i}_concept"] = row["concept"]
            result[f"hot{i}_sentiment"] = round(row["sentiment_mean"], 3)
        for i, (_, row) in enumerate(cold.iterrows(), 1):
            result[f"cold{i}_concept"] = row["concept"]
            result[f"cold{i}_sentiment"] = round(row["sentiment_mean"], 3)
        result["sentiment_spread"] = round(
            df["sentiment_mean"].max() - df["sentiment_mean"].min(), 3
        )
        return result
    except Exception as e:
        logger.warning(f"Failed to load concept sentiment: {e}")
        return {"available": False}


# ═══════════════════════════════════════════════════════════════
# Analysis Dimensions
# ═══════════════════════════════════════════════════════════════


def analyze_breadth(df: pd.DataFrame) -> dict:
    """D1: 市场广度"""
    ret_col = "roc20"
    if ret_col not in df.columns:
        return {"error": f"{ret_col} not available"}
    rets = df[ret_col].dropna()
    n_total = len(rets)
    n_up = (rets > 0).sum()
    n_down = (rets < 0).sum()
    if n_total >= 20:
        dispersion = round(rets.quantile(0.9) - rets.quantile(0.1), 2)
    else:
        dispersion = 0.0
    return {
        "n_stocks": n_total,
        "advance_pct": round(n_up / n_total * 100, 1) if n_total > 0 else 0,
        "decline_pct": round(n_down / n_total * 100, 1) if n_total > 0 else 0,
        "adv_decline_ratio": round(n_up / n_down, 2) if n_down > 0 else float("inf"),
        "median_return": round(rets.median(), 2),
        "mean_return": round(rets.mean(), 2),
        "max_return": round(rets.max(), 2),
        "min_return": round(rets.min(), 2),
        "top10pct_avg": round(rets.quantile(0.9), 2),
        "bottom10pct_avg": round(rets.quantile(0.1), 2),
        "dispersion_90_10": dispersion,
        "extreme_up_pct": round((rets > 20).sum() / n_total * 100, 1)
        if n_total > 0
        else 0,
        "extreme_down_pct": round((rets < -20).sum() / n_total * 100, 1)
        if n_total > 0
        else 0,
    }


def analyze_regime(df: pd.DataFrame) -> dict:
    """D2: 市场体制"""
    result = {}
    for rc in ["roc20", "roc60"]:
        if rc not in df.columns:
            continue
        rets = df[rc].dropna()
        if len(rets) < 20:
            continue
        pct_pos = round((rets > 0).sum() / len(rets) * 100, 1)
        med_ret = round(rets.median(), 2)
        if pct_pos > 60 and med_ret > 0:
            trend = "STRONG_BULL"
        elif pct_pos > 55 and med_ret > 0:
            trend = "BULL"
        elif pct_pos < 40 and med_ret < 0:
            trend = "STRONG_BEAR"
        elif pct_pos < 45 and med_ret < 0:
            trend = "BEAR"
        else:
            trend = "SIDEWAYS"
        result[rc] = {"trend": trend, "pct_positive": pct_pos, "median_return": med_ret}
    return result


def analyze_factor_rotation(df: pd.DataFrame, scores: dict[str, pd.Series]) -> dict:
    """D3: 因子轮动  -  Top10%超额收益"""
    result = {}
    for cat, sc in scores.items():
        if sc.isna().all() or len(sc) < 20:
            continue
        common = sc.dropna().index.intersection(df.index)
        if len(common) < 20:
            continue
        sc_a = sc.loc[common]
        thresh = sc_a.quantile(0.9)
        top_mask = sc_a >= thresh
        for rc in ["roc20"]:
            if rc not in df.columns:
                continue
            ret_a = df.loc[common, rc]
            top_ret = ret_a[top_mask].mean()
            all_ret = ret_a.mean()
            result[f"{cat}_excess"] = round(top_ret - all_ret, 2)
            result[f"{cat}_top10"] = round(top_ret, 2)
    return result


def analyze_concentration(df: pd.DataFrame) -> dict:
    """D4: 集中度与风险"""
    cap_col = [c for c in ["market_cap", "circulating_market_cap"] if c in df.columns]
    if not cap_col:
        return {"error": "No market cap data"}
    cap = df[cap_col[0]].dropna()
    if len(cap) == 0:
        return {"error": "Empty market cap"}
    cap_b = cap / 1e8
    shares = cap / cap.sum()
    hhi = (shares**2).sum()
    top10 = cap.nlargest(10)
    top10_share = top10.sum() / cap.sum() * 100
    return {
        "top10_pct": round(top10_share, 1),
        "hhi_x10000": round(hhi * 10000, 1),
        "median_cap_b": round(cap_b.median(), 1),
        "mean_cap_b": round(cap_b.mean(), 1),
        "n_stocks": len(cap),
    }


def analyze_extreme_profile(df: pd.DataFrame) -> dict:
    """D5: 极端收益特征"""
    ret_col = "roc20"
    if ret_col not in df.columns:
        return {}
    rets = df[ret_col].dropna()
    n = len(rets)
    if n < 100:
        return {}
    top5_idx = rets >= rets.quantile(0.95)
    bot5_idx = rets <= rets.quantile(0.05)
    top5 = df.loc[top5_idx[top5_idx].index]
    bot5 = df.loc[bot5_idx[bot5_idx].index]
    result = {"top5pct_n": len(top5), "bot5pct_n": len(bot5)}
    for col in ["size", "market_cap", "variance20", "beta", "momentum"]:
        if col in df.columns:
            result[f"top5pct_{col}_med"] = round(top5[col].median(), 2)
            result[f"bot5pct_{col}_med"] = round(bot5[col].median(), 2)
    return result


def analyze_size_style(df: pd.DataFrame) -> dict:
    """D6: 大小盘风格"""
    rc, sc = "roc20", "size"
    if rc not in df.columns or sc not in df.columns:
        return {}
    size = df[sc].dropna()
    ret = df.loc[size.index, rc]
    try:
        quintiles = pd.qcut(size, 5, labels=["Q1(tiny)", "Q2", "Q3", "Q4", "Q5(mega)"])
    except Exception:
        return {}
    small = quintiles == "Q1(tiny)"
    large = quintiles == "Q5(mega)"
    return {
        "Q1(tiny)_median": round(ret[small].median(), 2),
        "Q5(mega)_median": round(ret[large].median(), 2),
        "Q1(tiny)_adv": round((ret[small] > 0).mean() * 100, 1),
        "Q5(mega)_adv": round((ret[large] > 0).mean() * 100, 1),
        "spread": round(ret[small].median() - ret[large].median(), 2),
    }


def analyze_factor_style(df: pd.DataFrame) -> dict:
    """D7: 风格因子溢价"""
    result = {}
    for factor, label in [
        ("earnings_yield", "Value"),
        ("momentum", "Momentum"),
        ("beta", "LowBeta"),
        ("size", "Size"),
    ]:
        if factor not in df.columns:
            continue
        rc = "roc20"
        if rc not in df.columns:
            continue
        vals = df[factor].dropna()
        if len(vals) < 100:
            continue
        ret = df.loc[vals.index, rc]
        try:
            quintiles = pd.qcut(vals, 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"])
            q1 = ret[quintiles == "Q1"].median()
            q5 = ret[quintiles == "Q5"].median()
            result[f"{label}_Q5mQ1"] = round(q5 - q1, 2)
            result[f"{label}_Q5_ret"] = round(q5, 2)
        except Exception:
            pass
    return result


def analyze_vol_regime(df: pd.DataFrame) -> dict:
    """D8: 波动率体制"""
    result = {}
    for period in [20, 60]:
        col = f"variance{period}"
        if col in df.columns:
            vol = np.sqrt(df[col].dropna() / 100) * 100
            result[f"vol_{period}d_med"] = round(vol.median(), 1)
            result[f"vol_{period}d_q90"] = round(vol.quantile(0.9), 1)
    skew_col = [c for c in df.columns if "skewness20" in c.lower()][:1]
    kurt_col = [c for c in df.columns if "kurtosis20" in c.lower()][:1]
    for c in skew_col:
        result["skew20_med"] = round(df[c].median(), 2)
    for c in kurt_col:
        result["kurt20_med"] = round(df[c].median(), 2)
    return result


# ═══════════════════════════════════════════════════════════════
# D9: 行业轮动 (Sector Rotation)
# ═══════════════════════════════════════════════════════════════


def analyze_sector_rotation(df: pd.DataFrame, ind_map: pd.DataFrame | None) -> dict:
    """行业涨跌分布分析."""
    if ind_map is None:
        return {}
    rc = "roc20"
    if rc not in df.columns:
        return {}
    # Merge industry
    df["_key"] = df.index
    merged = df[["_key", rc]].merge(
        ind_map, left_on="_key", right_on="factor_symbol", how="inner"
    )
    if merged.empty:
        return {}
    # Sector level returns
    sec = merged.groupby("industry_l1")[rc].agg(
        ["median", "mean", "count", lambda x: (x > 0).sum()]
    )
    sec.columns = ["med_ret", "mean_ret", "n_stocks", "n_up"]
    sec["adv_pct"] = round(sec["n_up"] / sec["n_stocks"] * 100, 1)
    sec = sec.sort_values("med_ret", ascending=False)
    result = {
        "n_sectors": len(sec),
        "n_sector_up": int((sec["med_ret"] > 0).sum()),
        "n_sector_down": int((sec["med_ret"] < 0).sum()),
    }
    # Top 5 and Bottom 5 sectors
    top5 = sec.head(5)
    bot5 = sec.tail(5)
    for i, (name, row) in enumerate(top5.iterrows(), 1):
        result[f"top{i}_sector"] = name
        result[f"top{i}_ret"] = round(row["med_ret"], 2)
        result[f"top{i}_adv"] = row["adv_pct"]
    for i, (name, row) in enumerate(bot5.sort_values("med_ret").head(5).iterrows(), 1):
        result[f"bot{i}_sector"] = name
        result[f"bot{i}_ret"] = round(row["med_ret"], 2)
        result[f"bot{i}_adv"] = row["adv_pct"]
    # Sector dispersion
    result["sector_dispersion"] = round(sec["med_ret"].max() - sec["med_ret"].min(), 2)
    result["sector_median_ret"] = round(sec["med_ret"].median(), 2)
    result["sector_matched_stocks"] = int(merged["_key"].nunique())
    return result


# ═══════════════════════════════════════════════════════════════
# D10: 资金流向 (Capital Flow)
# ═══════════════════════════════════════════════════════════════


def analyze_capital_flow(
    north_money: pd.DataFrame | None,
) -> dict:
    """北向资金和两融分析."""
    result = {}

    # North money
    if north_money is not None and not north_money.empty:
        nm = north_money.tail(20)  # Last 20 trading days
        total_nm = nm["north_money"].sum() if "north_money" in nm.columns else 0
        total_sm = nm["south_money"].sum() if "south_money" in nm.columns else 0
        # Recent 5 days
        recent = nm.tail(5)
        recent_nm = (
            recent["north_money"].sum() if "north_money" in recent.columns else 0
        )
        result["nm_20d_total"] = round(total_nm / 10000, 1)  # 亿
        result["nm_5d_total"] = round(recent_nm / 10000, 1)
        result["nm_net"] = round((total_nm - total_sm) / 10000, 1)
        if "ggt_ss" in nm.columns and "ggt_sz" in nm.columns:
            result["nm_sh_5d"] = round(recent["ggt_ss"].sum() / 10000, 1)
            result["nm_sz_5d"] = round(recent["ggt_sz"].sum() / 10000, 1)
        # Trend direction
        if len(nm) >= 5:
            first_half = nm["north_money"].head(len(nm) // 2).sum()
            second_half = nm["north_money"].tail(len(nm) // 2).sum()
            result["nm_trend"] = "流入加速" if second_half > first_half else "流入减缓"
        # Latest
        latest = nm.iloc[-1]
        result["nm_latest"] = round(latest.get("north_money", 0) / 10000, 1)
        result["nm_last_date"] = str(int(latest.get("trade_date", 0)))
        result["nm_data_available"] = len(nm)

    return result


# ═══════════════════════════════════════════════════════════════
# Main Pipeline
# ═══════════════════════════════════════════════════════════════


def load_factor_data(
    factor_dir: str, n_dates: int = 22
) -> list[tuple[str, pd.DataFrame]]:
    """Load factor files with safe filtering."""
    factor_dir = Path(factor_dir)
    factor_files = sorted(factor_dir.glob("factors_*.csv"))
    if not factor_files:
        logger.error(f"No factor files in {factor_dir}")
        return []
    factor_files = factor_files[-n_dates:]
    loaded = []
    for fpath in factor_files:
        date_str = fpath.stem.replace("factors_", "")
        try:
            df = pd.read_csv(fpath, low_memory=False)
            df.columns = [c.lower().strip() for c in df.columns]
            if "instrument" not in df.columns:
                continue
            df["instrument"] = df["instrument"].str.lower().str.strip()
            df.set_index("instrument", inplace=True)
            # Safe filtering
            mask = pd.Series(True, index=df.index)
            if "is_st" in df.columns:
                mask &= df["is_st"] != 1
            if "is_suspended" in df.columns:
                suspended_pct = (df["is_suspended"] == 1).mean()
                if suspended_pct < 0.3:
                    mask &= df["is_suspended"] != 1
                elif suspended_pct < 0.5:
                    logger.warning(
                        f"{date_str}: {suspended_pct:.0%} suspended (borderline)"
                    )
                    mask &= df["is_suspended"] != 1
                else:
                    logger.warning(
                        f"{date_str}: {suspended_pct:.0%} suspended  -  skipping filter"
                    )
            df = df[mask].copy()
            if df.empty:
                continue
            for col in df.columns:
                if df[col].dtype == object:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
            loaded.append((date_str, df))
        except Exception as e:
            logger.warning(f"Failed {fpath}: {e}")
    return loaded


def analyze_date(
    df: pd.DataFrame,
    ind_map: pd.DataFrame | None = None,
    north_money: pd.DataFrame | None = None,
    macro_regime: dict | None = None,
    concept_sentiment: dict | None = None,
) -> dict:
    """All dimensions for one date."""
    df = compute_supplementary_factors(df, ind_map)
    sub_scores = build_category_scores(df)
    macro_scores = macro_category_scores(sub_scores)
    row = {}
    # D1-D8
    for k, v in analyze_breadth(df).items():
        row[f"breadth_{k}"] = v
    for k, v in analyze_regime(df).items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                row[f"regime_{k}_{kk}"] = vv
    for k, v in analyze_factor_rotation(df, macro_scores).items():
        row[f"rotation_{k}"] = v
    for k, v in analyze_concentration(df).items():
        row[f"concentration_{k}"] = v
    for k, v in analyze_extreme_profile(df).items():
        row[f"extreme_{k}"] = v
    for k, v in analyze_size_style(df).items():
        row[f"stylesize_{k}"] = v
    for k, v in analyze_factor_style(df).items():
        row[f"stylefactor_{k}"] = v
    for k, v in analyze_vol_regime(df).items():
        row[f"volregime_{k}"] = v
    # D9: Sector Rotation
    for k, v in analyze_sector_rotation(df, ind_map).items():
        row[f"sector_{k}"] = v
    # D11: Concept Sentiment (add once per period)
    if concept_sentiment:
        for k, v in concept_sentiment.items():
            row[f"concept_{k}"] = v
    # Category scores  -  now 9 categories (4 original + 5 new)
    for cat, score in macro_scores.items():
        row[f"cat_{cat}_median"] = round(score.median(), 4)
        row[f"cat_{cat}_mean"] = round(score.mean(), 4)
        row[f"cat_{cat}_std"] = round(score.std(), 4)
        row[f"cat_{cat}_top10_avg"] = round(
            score.nlargest(max(1, int(len(score) * 0.1))).mean(), 4
        )
    return row, macro_scores


def analyze_market(
    factor_dir: str = "data_cache/ml_data/factors_all/2026",
    n_dates: int = 22,
    output_dir: str = "data_cache/temp/evaluation/market_analysis",
) -> pd.DataFrame:
    """Main entry."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Load auxiliary data
    ind_map = load_industry_mapping()
    nm = load_north_money()
    macro_regime = load_macro_regime()
    concept_sentiment = analyze_concept_sentiment()

    loaded = load_factor_data(factor_dir, n_dates)
    if not loaded:
        return pd.DataFrame()

    all_rows = []
    for date_str, df in loaded:
        row, macro_scores = analyze_date(
            df, ind_map, nm, macro_regime, concept_sentiment
        )
        row["date"] = date_str
        all_rows.append(row)
        cat_df = pd.DataFrame(macro_scores)
        cat_df.to_csv(out_path / f"scores_{date_str}.csv")

    summary = pd.DataFrame(all_rows).sort_values("date")

    # Add capital flow as a separate table (per-period, not per-date)
    if nm is not None and not nm.empty:
        cf = analyze_capital_flow(nm)
        for k, v in cf.items():
            summary[f"capflow_{k}"] = v

    # Add macro regime as overlay columns
    if macro_regime:
        for macro_name, ts in macro_regime.items():
            if ts:
                # Fill each summary date with the closest macro value
                for i, row_date in enumerate(summary["date"]):
                    # Find nearest macro date <= row_date
                    macro_dates = sorted([d for d in ts.keys() if d <= row_date])
                    if macro_dates:
                        summary.loc[i, f"macro_{macro_name}"] = ts[macro_dates[-1]]

    summary.to_csv(out_path / "market_analysis_summary.csv", index=False)
    logger.info(f"Saved to {out_path / 'market_analysis_summary.csv'}")
    return summary


# ═══════════════════════════════════════════════════════════════
# Report
# ═══════════════════════════════════════════════════════════════

TREND_LABELS = {
    "STRONG_BULL": "强牛",
    "BULL": "牛市",
    "SIDEWAYS": "震荡",
    "BEAR": "熊市",
    "STRONG_BEAR": "强熊",
}


def print_report(summary: pd.DataFrame):
    if summary.empty:
        print("No data.")
        return

    print("\n" + "=" * 88)
    print(f"  综合市场分析报告 v3  -  {len(MACRO_CATEGORIES)}分类 × 12维市场分析")
    print("=" * 88)
    print(f"  分析周期: {summary['date'].iloc[0]} → {summary['date'].iloc[-1]}")
    print(f"  交易日数: {len(summary)}")
    print()

    # ── D1: Market Breadth ──
    print("─" * 88)
    print("一、市场广度 (Market Breadth)")
    print("─" * 88)
    if "breadth_advance_pct" in summary.columns:
        cols = [
            "date",
            "breadth_n_stocks",
            "breadth_advance_pct",
            "breadth_decline_pct",
            "breadth_median_return",
            "breadth_max_return",
            "breadth_bottom10pct_avg",
            "breadth_top10pct_avg",
        ]
        hdr = "  ".join(
            f"{c:>10}" if i > 0 else f"{c:<10}"
            for i, c in enumerate(
                [
                    "日期",
                    "股票",
                    "上涨%",
                    "下跌%",
                    "中位收益",
                    "最大收益",
                    "底10%",
                    "顶10%",
                ]
            )
        )
        print(f"  {hdr}")
        print(f"  {'-' * 88}")
        for _, row in summary.iterrows():
            vals = [str(row.get(c, "")) for c in cols]
            print(
                "  "
                + "  ".join(
                    f"{v:>10}" if i > 0 else f"{v:<10}" for i, v in enumerate(vals)
                )
            )
    print()

    # ── D2: Market Regime ──
    print("─" * 88)
    print("二、市场体制 (Market Regime)")
    print("─" * 88)
    if "regime_roc20_trend" in summary.columns:
        for _, row in summary.iterrows():
            tr = TREND_LABELS.get(row.get("regime_roc20_trend", ""), "?")
            pct = row.get("regime_roc20_pct_positive", 0)
            med = row.get("regime_roc20_median_return", 0)
            med60 = row.get("regime_roc60_median_return", 0)
            tr60 = TREND_LABELS.get(row.get("regime_roc60_trend", ""), "?")
            print(
                f"  {row['date']}: {tr:<4} 上涨{pct:>5.1f}% 20日中位{med:>6.2f}% 60日中位{med60:>6.2f}% ({tr60})"
            )
    print()

    # ── D3: Category Scores ── (dynamic from MACRO_CATEGORIES)
    print("─" * 88)
    print(f"三、{len(MACRO_CATEGORIES)}大组合类别得分 (Z-Score中位数)")
    print("─" * 88)
    macro_keys = list(MACRO_CATEGORIES.keys())
    cat_names = macro_keys
    cat_cols = [f"cat_{c}_median" for c in cat_names]
    avail = [c for c in cat_cols if c in summary.columns]
    if avail:
        labels = [c.replace("cat_", "").replace("_median", "") for c in avail]
        hdr = "  " + "  ".join(f"{l:>18}" for l in ["日期", *labels])
        print(f"  {hdr}")
        print(f"  {'-' * 88}")
        for _, row in summary.iterrows():
            parts = [f"{row['date']:<10}"]
            for c in avail:
                parts.append(f"{row.get(c, 0):>18.4f}")
            print("  " + "".join(parts))
        # Category ranking for latest period
        print()
        lst = summary.iloc[-1]
        cat_rank = {}
        for c in avail:
            v = lst.get(c, None)
            if v is not None:
                cat_rank[c.replace("cat_", "").replace("_median", "")] = v
        if cat_rank:
            sorted_cats = sorted(cat_rank.items(), key=lambda x: x[1], reverse=True)
            print(f"  最新排名 ({lst.get('date', '')}):")
            for i, (name, val) in enumerate(sorted_cats, 1):
                emoji = "🟢" if i <= 3 else "🟡" if i <= 6 else "🔴"
                print(f"    {emoji} {i}. {name:<22} z={val:+.4f}")
    print()

    # ── D4: Factor Rotation ──
    print("─" * 88)
    print("四、因子轮动 (Top10%超额收益 vs 全市场)")
    print("─" * 88)
    # Use MACRO_CATEGORIES order for rotation columns
    rot_raw = [c for c in summary.columns if "rotation_" in c and "_excess" in c]
    rot_order = {
        f"rotation_{k}_excess": i for i, k in enumerate(MACRO_CATEGORIES.keys())
    }
    rot_cols = sorted(rot_raw, key=lambda c: rot_order.get(c, 999))
    if rot_cols:
        labels = [c.replace("rotation_", "").replace("_excess", "") for c in rot_cols]
        hdr = "  " + "  ".join(f"{l:>20}" for l in ["日期", *labels])
        print(f"  {hdr}")
        print(f"  {'-' * 88}")
        for _, row in summary.iterrows():
            parts = [f"{row['date']:<10}"]
            for c in rot_cols:
                val = row.get(c, 0)
                parts.append(f"{'':>4}{val:+.2f}%{'':>10}" if val != 0 else f"{'':>20}")
            print("  " + "".join(parts))
        print("  每期最强/最弱:")
        for _, row in summary.iterrows():
            items = {}
            for c in rot_cols:
                cat = c.replace("rotation_", "").replace("_excess", "")
                v = row.get(c, 0)
                if v != 0:
                    items[cat] = v
            if items:
                best = max(items, key=items.get)
                worst = min(items, key=items.get)
                print(
                    f"  {row['date']}: 最强={best}({items[best]:+.1f}%)  最弱={worst}({items[worst]:+.1f}%)"
                )
    print()

    # ── D5: Concentration ──
    print("─" * 88)
    print("五、集中度与风险")
    print("─" * 88)
    if "concentration_top10_pct" in summary.columns:
        fst = summary.iloc[0]
        lst = summary.iloc[-1]
        print(f"  {'指标':<30} {'期初':>10} {'最新':>10} {'变化':>10}")
        print(f"  {'-' * 60}")
        for lbl, col in [
            ("Top10集中度%", "concentration_top10_pct"),
            ("HHI(×10000)", "concentration_hhi_x10000"),
            ("市值中位数(亿)", "concentration_median_cap_b"),
        ]:
            if col in summary.columns:
                ch = lst.get(col, 0) - fst.get(col, 0)
                sg = "+" if ch > 0 else ""
                print(
                    f"  {lbl:<30} {fst.get(col, ''):>10} {lst.get(col, ''):>10} {sg}{ch:.1f}{'':>6}"
                )
    print()

    # ── D6: Extreme Profile ──
    print("─" * 88)
    print("六、极端收益特征 (Top5% vs Bottom5%)")
    print("─" * 88)
    if "extreme_top5pct_n" in summary.columns:
        lst = summary.iloc[-1]
        for attr, lbl in [
            ("size_med", "市值"),
            ("variance20_med", "波动率"),
            ("beta_med", "Beta"),
            ("momentum_med", "动量"),
        ]:
            tk = f"extreme_top5pct_{attr}"
            bk = f"extreme_bot5pct_{attr}"
            if tk in summary.columns and bk in summary.columns:
                print(
                    f"  {lbl:<10}: 赢家={lst.get(tk, ''):>10}  输家={lst.get(bk, ''):>10}"
                )
    print()

    # ── D7: Size Style ──
    print("─" * 88)
    print("七、大小盘风格 (小盘 vs 大盘)")
    print("─" * 88)
    if "stylesize_Q1(tiny)_median" in summary.columns:
        hdr = f"  {'日期':<10} {'小盘中位%':>10} {'大盘中位%':>10} {'小盘上涨%':>10} {'大小盘差':>10}"
        print(f"  {hdr}")
        print(f"  {'-' * 50}")
        for _, row in summary.iterrows():
            sm = row.get("stylesize_Q1(tiny)_median", 0)
            lg = row.get("stylesize_Q5(mega)_median", 0)
            sp = row.get("stylesize_spread", 0)
            sa = row.get("stylesize_Q1(tiny)_adv", 0)
            print(
                f"  {row['date']:<10} {sm:>10.2f}% {lg:>10.2f}% {sa:>10.1f}% {sp:>10.2f}%"
            )
    print()

    # ── D8: Style Factor Premium ──
    print("─" * 88)
    print("八、风格因子溢价 (Q5-Q1 Spread)")
    print("─" * 88)
    fc = sorted([c for c in summary.columns if "stylefactor_" in c and "_Q5mQ1" in c])
    if fc:
        labels = [c.replace("stylefactor_", "").replace("_Q5mQ1", "") for c in fc]
        hdr = "  " + "  ".join(f"{l:>14}" for l in ["日期", *labels])
        print(f"  {hdr}")
        print(f"  {'-' * 60}")
        for _, row in summary.iterrows():
            parts = [f"{row['date']:<10}"]
            for c in fc:
                parts.append(f"{row.get(c, 0):>+14.2f}")
            print("  " + "".join(parts))
        print()
        lst = summary.iloc[-1]
        for c in fc:
            lbl = c.replace("stylefactor_", "").replace("_Q5mQ1", "")
            v = lst.get(c, 0)
            sig = "做多" if v > 0 else "做空/反转"
            print(f"  {lbl}: Q5跑赢Q1 {v:+.2f}% ({sig}信号)")
    print()

    # ── D9: Sector Rotation ──
    print("─" * 88)
    print("九、行业轮动 (Sector Rotation)")
    print("─" * 88)
    if "sector_n_sectors" in summary.columns:
        lst = summary.iloc[-1]
        ns = lst.get("sector_n_sectors", 0)
        nup = lst.get("sector_n_sector_up", 0)
        ndn = lst.get("sector_n_sector_down", 0)
        disp = lst.get("sector_dispersion", 0)
        smr = lst.get("sector_median_ret", 0)
        print(
            f"  行业数: {ns} | 上涨行业: {nup} | 下跌行业: {ndn} | 中位收益: {smr:.2f}% | 极差: {disp:.2f}%"
        )
        print()
        # Top 5 sectors
        print("  📈 最强行业 (Top5):")
        for i in range(1, 6):
            name = lst.get(f"sector_top{i}_sector", "")
            ret = lst.get(f"sector_top{i}_ret", 0)
            adv = lst.get(f"sector_top{i}_adv", 0)
            if name:
                print(f"    {i}. {name:<15} 收益={ret:+.2f}%  上涨占比={adv:.1f}%")
        print()
        print("  📉 最弱行业 (Bottom5):")
        for i in range(1, 6):
            name = lst.get(f"sector_bot{i}_sector", "")
            ret = lst.get(f"sector_bot{i}_ret", 0)
            adv = lst.get(f"sector_bot{i}_adv", 0)
            if name:
                print(f"    {i}. {name:<15} 收益={ret:+.2f}%  上涨占比={adv:.1f}%")
        # Sector trend over time
        print()
        print("  行业轮动趋势 (Top/Bottom行业变化):")
        for _, row in summary.iterrows():
            t1 = row.get("sector_top1_sector", "")
            t2 = row.get("sector_top2_sector", "")
            b1 = row.get("sector_bot1_sector", "")
            print(
                f"  {row['date']}: 最强={t1}({row.get('sector_top1_ret', 0):+.1f}%)  次强={t2}({row.get('sector_top2_ret', 0):+.1f}%)  最弱={b1}({row.get('sector_bot1_ret', 0):+.1f}%)"
            )
    print()

    # ── D10: Capital Flow ──
    print("─" * 88)
    print("十、资金流向 (Capital Flow)")
    print("─" * 88)
    cf_cols = [c for c in summary.columns if c.startswith("capflow_")]
    if cf_cols:
        lst = summary.iloc[-1]
        nm20 = lst.get("capflow_nm_20d_total", "")
        nm5 = lst.get("capflow_nm_5d_total", "")
        nm_net = lst.get("capflow_nm_net", "")
        nm_latest = lst.get("capflow_nm_latest", "")
        nm_trend = lst.get("capflow_nm_trend", "")
        nm_date = lst.get("capflow_nm_last_date", "")
        nm_avail = lst.get("capflow_nm_data_available", 0)
        if nm20:
            print(f"  北向资金 (截至{nm_date}):")
            print(f"    近20日净流入: {nm20}亿")
            print(f"    近5日净流入: {nm5}亿")
            print(f"    最新单日: {nm_latest}亿")
            print(f"    趋势: {nm_trend}")
            print(f"    净额(北-南): {nm_net}亿")
            if "capflow_nm_sh_5d" in cf_cols:
                print(f"    沪市近5日: {lst.get('capflow_nm_sh_5d', '')}亿")
                print(f"    深市近5日: {lst.get('capflow_nm_sz_5d', '')}亿")
    print()

    # ── D11: Concept Sentiment ──
    print("─" * 88)
    print("十一、概念题材情绪热度 (Concept Sentiment)")
    print("─" * 88)
    cs_cols = [c for c in summary.columns if c.startswith("concept_")]
    if cs_cols:
        lst = summary.iloc[-1]
        if lst.get("concept_available", False):
            print(f"  数据日期: {lst.get('concept_date', '')}")
            print(f"  概念数量: {lst.get('concept_n_concepts', 0)}")
            print()
            print("  🔥 最热门概念 (Top5):")
            for i in range(1, 6):
                name = lst.get(f"concept_hot{i}_concept", "")
                sent = lst.get(f"concept_hot{i}_sentiment", 0)
                if name:
                    print(f"    {i}. {name:<20} 情绪={sent:+.3f}")
            print()
            print("  🧊 最冷门概念 (Bottom5):")
            for i in range(1, 6):
                name = lst.get(f"concept_cold{i}_concept", "")
                sent = lst.get(f"concept_cold{i}_sentiment", 0)
                if name:
                    print(f"    {i}. {name:<20} 情绪={sent:+.3f}")
            print(f"  情绪极差: {lst.get('concept_sentiment_spread', 0):.3f}")
        else:
            print("  概念情绪数据暂不可用 (数据稀疏)")
    print()

    # ── D12: Macro Regime ──
    print("─" * 88)
    print("十二、宏观体制 (Macro Regime Overlay)")
    print("─" * 88)
    macro_cols = [c for c in summary.columns if c.startswith("macro_")]
    if macro_cols:
        print(f"  {'指标':<20} {'期初':>10} {'最新':>10} {'方向':>10}")
        print(f"  {'-' * 50}")
        fst, lst = summary.iloc[0], summary.iloc[-1]
        for col in sorted(macro_cols):
            fv = fst.get(col, None)
            lv = lst.get(col, None)
            if fv is not None and lv is not None and fv != 0:
                chg = lv - fv
                arrow = "↑" if chg > 0 else "↓" if chg < 0 else "→"
                name = col.replace("macro_", "")
                print(f"  {name:<20} {fv:>10.2f} {lv:>10.2f} {arrow:>8}")
        print()
        # Interpret
        lst_r = summary.iloc[-1]
        bond10 = lst_r.get("macro_bond_10y", None)
        shibor = lst_r.get("macro_shibor_on", None)
        pmi = lst_r.get("macro_pmi", None)
        cpi = lst_r.get("macro_cpi_yoy", None)
        insights = []
        if bond10 is not None:
            insights.append(f"国债10Y={bond10:.2f}%")
            if bond10 < 2.0:
                insights.append("低利率环境→利多成长/杠杆")
            elif bond10 > 3.5:
                insights.append("高利率环境→防御/低杠杆占优")
        if shibor is not None:
            insights.append(f"SHIBOR隔夜={shibor:.2f}%")
            if shibor > 2.0:
                insights.append("资金偏紧")
            else:
                insights.append("资金宽松")
        if pmi is not None:
            insights.append(f"PMI={pmi:.1f}")
            if pmi > 50:
                insights.append("经济扩张")
            else:
                insights.append("经济收缩")
        if cpi is not None:
            insights.append(f"CPI={cpi:.1f}%")
        if insights:
            print(f"  宏观解读: {' | '.join(insights)}")
    print()

    # ── Summary ──
    print("=" * 88)
    print("十三、综合判断")
    print("=" * 88)
    lst = summary.iloc[-1]
    regime_lbl = TREND_LABELS.get(lst.get("regime_roc20_trend", ""), "?")
    regime60_lbl = TREND_LABELS.get(lst.get("regime_roc60_trend", ""), "?")
    adv_pct = lst.get("breadth_advance_pct", 0)
    print(f"  市场周期: {regime_lbl}(20d) / {regime60_lbl}(60d)")
    print(f"  上涨占比: {adv_pct:.1f}%")

    # Category
    cat_vals = {}
    for c in summary.columns:
        if c.startswith("cat_") and c.endswith("_median"):
            cat_vals[c.replace("cat_", "").replace("_median", "")] = lst.get(c, 0)
    if cat_vals:
        strongest = max(cat_vals, key=cat_vals.get)
        weakest = min(cat_vals, key=cat_vals.get)
        print(f"  最强组合: {strongest} (z={cat_vals[strongest]:.3f})")
        print(f"  最弱组合: {weakest} (z={cat_vals[weakest]:.3f})")

    # Breadth
    top10 = lst.get("breadth_top10pct_avg", 0)
    bot10 = lst.get("breadth_bottom10pct_avg", 0)
    disp_ = lst.get("breadth_dispersion_90_10", 0)
    print(f"  市场结构: 顶10%={top10:+.2f}%  底10%={bot10:+.2f}%  分位差={disp_:.1f}%")
    if disp_ > 50:
        print("  ⚠️ 极端分化  -  市场极度分裂")
    elif disp_ > 30:
        print("  ⚠️ 高度分化  -  结构性行情")

    # Sector
    if "sector_top1_sector" in summary.columns:
        t1 = lst.get("sector_top1_sector", "")
        t1r = lst.get("sector_top1_ret", 0)
        b1 = lst.get("sector_bot1_sector", "")
        b1r = lst.get("sector_bot1_ret", 0)
        print(f"  行业轮动: 最强={t1}({t1r:+.1f}%)  最弱={b1}({b1r:+.1f}%)")

    # Size
    if "stylesize_spread" in summary.columns:
        sp = lst.get("stylesize_spread", 0)
        print(f"  大小盘: {'小盘跑赢' if sp > 0 else '大盘跑赢'} {abs(sp):.2f}%")

    # Capital flow
    nm_tr = lst.get("capflow_nm_trend", "")
    nm5 = lst.get("capflow_nm_5d_total", "")
    if nm_tr:
        print(f"  北向资金: 近5日净流入{nm5}亿 ({nm_tr})")

    # Regime signal
    if regime_lbl in ("强牛", "牛市") and adv_pct > 50:
        print("  🟢 综合: 积极做多")
    elif regime_lbl in ("强熊", "熊市") and adv_pct < 30:
        print("  🔴 综合: 防御为主")
    elif regime_lbl in ("强熊", "熊市") and adv_pct >= 30:
        print("  🟡 综合: 结构性机会 (关注分化中的强势板块)")
    else:
        print("  🟡 综合: 震荡市中精选个股")

    print("=" * 88)


def main():
    parser = argparse.ArgumentParser(description="Market Analysis v3")
    parser.add_argument("--weeks", type=int, default=4, help="分析周数")
    parser.add_argument(
        "--factor-dir", type=str, default="data_cache/ml_data/factors_all/2026"
    )
    parser.add_argument(
        "--output-dir", type=str, default="data_cache/temp/evaluation/market_analysis"
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )
    n_dates = args.weeks * 5
    print(f"\n加载最近 {args.weeks} 周 ({n_dates} 交易日)...")
    summary = analyze_market(
        factor_dir=args.factor_dir,
        n_dates=n_dates,
        output_dir=args.output_dir,
    )
    if summary.empty:
        print("Error: No data.")
        return
    print_report(summary)
    print(f"\nCSV: {Path(args.output_dir).resolve() / 'market_analysis_summary.csv'}")


if __name__ == "__main__":
    main()
