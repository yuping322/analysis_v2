#!/usr/bin/env python3
"""因子时序增强分析 — 从35+因子中发现近期持续改善的因子。

Usage:
    python3 scripts/temporal_factor_analysis.py [--pool csi500] [--days 0]

输出 JSON 到 output/temporal_analysis/latest_report.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

# ── 确保能导入项目模块 ──────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from analysis_v2.core.config import ML_FACTORS_ALL_DIR, OUTPUT_DIR

# ── 配置 ────────────────────────────────────────────────────────
TEMP_OUTPUT_DIR = OUTPUT_DIR / "temporal_analysis"
FACTOR_NAMES_RAW = [
    # ── Barra 风格因子 ──
    "beta",
    "book_to_price_ratio",
    "earnings_to_price_ratio",
    "earnings_yield",
    "cash_earnings_to_price_ratio",
    "sales_to_price_ratio",
    "size",
    "natural_log_of_market_cap",
    "non_linear_size",
    "cube_of_size",
    "momentum",
    "relative_strength",
    "long_term_predicted_earnings_growth",
    "short_term_predicted_earnings_growth",
    "historical_sigma",
    "daily_standard_deviation",
    "residual_volatility",
    "cumulative_range",
    "liquidity",
    "average_share_turnover_annual",
    "average_share_turnover_quarterly",
    "share_turnover_monthly",
    "growth",
    "earnings_growth",
    "sales_growth",
    "book_leverage",
    "market_leverage",
    "debt_to_assets",
    "leverage",
    "roe_ttm",
    "roa_ttm",
    "roic_ttm",
    "profit_margin_ttm",
    # ── 动量/趋势 ──
    "ROC20",
    "ROC60",
    "ROC120",
    "Price1M",
    "Price3M",
    "Price1Y",
    "MAC5",
    "MAC10",
    "MAC20",
    "MAC60",
    "MAC120",
    "fifty_two_week_close_rank",
    "Rank1M",
    # ── 量价技术 ──
    "BIAS5",
    "BIAS10",
    "BIAS20",
    "BIAS60",
    "CCI10",
    "CCI20",
    "CCI88",
    "ARBR",
    "PSY",
    "TRIX5",
    "TRIX10",
    "MFI14",
    "VR",
    "WVAD",
    "ATR14",
    "ATR6",
    "VROC6",
    "VROC12",
    "turnover_volatility",
    "VEMA5",
    "VEMA10",
    "VEMA12",
    "VEMA26",
    "VMACD",
    "VDIFF",
    # ── 波动率分布 ──
    "Variance20",
    "Variance60",
    "Variance120",
    "Skewness20",
    "Skewness60",
    "Skewness120",
    "Kurtosis20",
    "Kurtosis60",
    "Kurtosis120",
    # ── 价值 ──
    "PEG",
    "predicted_earnings_to_price_ratio",
    # ── 增长 ──
    "operating_revenue_growth_rate",
    "net_profit_growth_rate",
    "operating_profit_growth_rate",
    "total_asset_growth_rate",
    "net_asset_growth_rate",
    "np_parent_company_owners_growth_rate",
]

SKIP_COLS = {
    "instrument",
    "trade_date",
    "close",
    "volume",
    "is_suspended",
    "is_st",
    "risk_flag",
    "future_return_1d",
    "open",
    "high",
    "low",
    "amount",
    "is_limit",
    "price_no_fq",
}

MARKET_CAP = "market_cap"
RETURN_COL = "future_return_1d"
DATE_COL = "trade_date"

# ── 辅助函数 ────────────────────────────────────────────────────


def load_all_data(data_dir: Path) -> pd.DataFrame:
    """加载所有日频CSV为一个DataFrame（内存优化版）。

    只读取需要计算的因子列 + 过滤所需列，大幅减少内存占用。
    """
    # 确定需要读取的列
    needed = {
        "instrument",
        DATE_COL,
        RETURN_COL,
        MARKET_CAP,
        "is_suspended",
        "is_st",
        "risk_flag",
    }
    # 从配置的因子名中筛选并去重
    all_factor_candidates = set(FACTOR_NAMES_RAW)
    needed |= all_factor_candidates

    pieces = []
    years = sorted(
        p.name for p in data_dir.iterdir() if p.is_dir() and p.name.isdigit()
    )
    if not years:
        years = ["2024", "2025", "2026"]
    for year in years:
        year_dir = data_dir / year
        if not year_dir.exists():
            continue
        csvs = sorted(year_dir.glob("factors_*.csv"))
        for f in csvs:
            try:
                # 只读取需要的列（先读取0行确定哪些列实际存在）
                all_cols = pd.read_csv(f, nrows=0).columns.tolist()
                use_cols = [c for c in needed if c in all_cols]
                df = pd.read_csv(
                    f,
                    usecols=use_cols,
                    dtype={"instrument": str, "trade_date": str},
                    low_memory=True,
                )
                pieces.append(df)
            except Exception as e:
                print(f"  ⚠ 跳过 {f.name}: {e}")
    df = pd.concat(pieces, ignore_index=True)
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    # 过滤：非停牌、非ST、非风险
    mask = (df["is_suspended"] != 1) & (df["is_st"] != 1) & (df["risk_flag"] != 1)
    df = df[mask].copy()
    # 市场市值 > 0
    if MARKET_CAP in df.columns:
        df = df[df[MARKET_CAP].fillna(0) > 0].copy()
    df = df.sort_values([DATE_COL, "instrument"]).reset_index(drop=True)
    # 释放不需要的列
    drop_cols = [
        c
        for c in df.columns
        if c not in all_factor_candidates
        and c not in {"instrument", DATE_COL, RETURN_COL}
    ]
    if drop_cols:
        df = df.drop(columns=drop_cols)
    return df


def get_valid_factor_names(df: pd.DataFrame) -> list[str]:
    """从配置的因子名中筛选出真正存在的列。"""
    valid = [c for c in FACTOR_NAMES_RAW if c in df.columns]
    missing = [c for c in FACTOR_NAMES_RAW if c not in df.columns]
    if missing:
        print(f"  ⚠ 以下因子不在数据中: {missing}")
    return valid


def compute_daily_ic(df: pd.DataFrame, factors: list[str]) -> pd.DataFrame:
    """每日计算每个因子的截面 Spearman Rank IC（向量化加速版）。"""
    records = []
    dates = sorted(df[DATE_COL].unique())
    total = len(dates)
    print(f"  计算 {total} 个交易日的 IC...", flush=True)

    step_log = max(1, total // 20)
    for idx, dt in enumerate(dates):
        if (idx + 1) % step_log == 0 or idx == 0:
            print(f"    [{idx + 1}/{total}] {dt.date()}", flush=True)

        day = df[df[DATE_COL] == dt].dropna(subset=[RETURN_COL])
        if len(day) < 30:
            continue
        ret = day[RETURN_COL].values
        # 批量计算所有因子
        for f in factors:
            vals = day[f].values
            mask = ~(np.isnan(vals) | np.isinf(vals))
            n = mask.sum()
            if n < 30:
                continue
            rho, _ = spearmanr(vals[mask], ret[mask])
            records.append({"date": dt, "factor": f, "ic": rho, "n": n})

    print(f"  ✓ 总计 {len(records)} 条 IC 记录")
    return pd.DataFrame(records)


def compute_rolling_ic_mean(ic_df: pd.DataFrame, windows: list[int]) -> pd.DataFrame:
    """计算 IC 的滚动均值（均线），用于趋势分析。"""
    result = ic_df.copy()
    for w in windows:
        col = f"ic_ma{w}"
        result[col] = result.groupby("factor")["ic"].transform(
            lambda x: x.rolling(w, min_periods=min(w, 10)).mean()
        )
    return result


def mann_kendall_trend(x: np.ndarray) -> tuple:
    """Mann-Kendall 趋势检验，返回 (tau, p_value)。"""
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 10:
        return 0.0, 1.0
    s = 0
    for i in range(n - 1):
        for j in range(i + 1, n):
            s += np.sign(x[j] - x[i])
    # 方差
    ties = np.unique(x, return_counts=True)[1]
    var_s = n * (n - 1) * (2 * n + 5) / 18
    if len(ties) > 0:
        var_s -= sum(t * (t - 1) * (2 * t + 5) for t in ties) / 18
    if var_s <= 0:
        return 0.0, 1.0
    z = (s - 1) / np.sqrt(var_s) if s > 0 else (s + 1) / np.sqrt(var_s) if s < 0 else 0
    p = 2 * (1 - norm.cdf(abs(z)))
    tau = s / (0.5 * n * (n - 1))
    return tau, p


def hurst_exponent(x: np.ndarray) -> float:
    """计算 Hurst 指数（R/S 分析法）。"""
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 50:
        return 0.5
    # 分箱
    min_chunk = 10
    max_chunk = n // 2
    n_chunks = max(5, int(np.log2(n)))
    chunk_sizes = np.logspace(
        np.log10(min_chunk), np.log10(max_chunk), n_chunks
    ).astype(int)
    chunk_sizes = np.unique(chunk_sizes)

    rs_vals = []
    for m in chunk_sizes:
        n_chunks_m = n // m
        if n_chunks_m < 2:
            continue
        rs = []
        for i in range(n_chunks_m):
            chunk = x[i * m : (i + 1) * m]
            mean = np.mean(chunk)
            dev = chunk - mean
            cumdev = np.cumsum(dev)
            r = np.max(cumdev) - np.min(cumdev)
            s = np.std(chunk, ddof=1)
            if s > 1e-10 and r > 1e-10:
                rs.append(r / s)
        if len(rs) > 0:
            rs_vals.append((np.log(m), np.log(np.mean(rs))))
    if len(rs_vals) < 3:
        return 0.5
    xs, ys = zip(*rs_vals, strict=False)
    slope, _ = np.polyfit(xs, ys, 1)
    return slope


def variance_ratio_test(x: np.ndarray, q: int = 5) -> tuple:
    """方差比检验，返回 (vr_stat, z_score)。"""
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 50:
        return 1.0, 0.0
    r = x - np.mean(x)
    var_1 = np.var(r, ddof=1)
    # q 阶滞后方差
    r_q = r[: n - q + 1] if q <= n else r
    var_q = np.var(np.diff(r_q, n=q), ddof=1) if q < len(r_q) else var_1
    if var_1 < 1e-12:
        return 1.0, 0.0
    vr = var_q / (q * var_1) if var_1 > 0 else 1.0
    # 渐近 z 统计量
    phi = (2 * (2 * q - 1) * (q - 1)) / (3 * q * n) if n > 0 else 1.0
    z = (vr - 1) / np.sqrt(phi) if phi > 0 else 0.0
    return vr, z


def detect_trend(ic_series: np.ndarray) -> dict:
    """联合三种方法检测趋势 vs 随机。返回 2/3 投票结果。"""
    tau, p = mann_kendall_trend(ic_series)
    h = hurst_exponent(ic_series)
    vr, z = variance_ratio_test(ic_series)

    # Mann-Kendall: 趋势型 p<0.05 + tau 显著
    mk_trend = (p < 0.05) and (abs(tau) > 0.1)
    mk_up = mk_trend and tau > 0
    mk_down = mk_trend and tau < 0

    # Hurst: >0.65 趋势, <0.45 均值回复
    hurst_trend = h > 0.6
    hurst_up = hurst_trend  # 长期记忆通常延续方向

    # Variance Ratio: |z| > 1.96 显著偏离随机游走
    vr_trend = abs(z) > 1.96

    votes_trend = sum([mk_trend, hurst_trend, vr_trend])
    is_trend = votes_trend >= 2
    is_up = mk_up  # 以 MK 方向为准

    return {
        "is_trend": is_trend,
        "is_up": is_up,
        "mk_tau": tau,
        "mk_p": p,
        "hurst": h,
        "vr_stat": vr,
        "vr_z": z,
        "votes": votes_trend,
    }


def compute_historical_bounds(
    ic_df: pd.DataFrame,
    window: int = 120,
    quantile_low: float = 0.05,
    quantile_high: float = 0.95,
) -> pd.DataFrame:
    """计算每个因子每个时间点的历史上下界位置。"""
    result = ic_df.copy()
    # 滚动分位数（使用 120 天窗口）
    result["bound_low"] = result.groupby("factor")["ic"].transform(
        lambda x: x.rolling(window, min_periods=min(window, 20)).quantile(quantile_low)
    )
    result["bound_high"] = result.groupby("factor")["ic"].transform(
        lambda x: x.rolling(window, min_periods=min(window, 20)).quantile(quantile_high)
    )
    # 位置%
    result["position_pct"] = np.where(
        (result["bound_high"] - result["bound_low"]) > 1e-10,
        (result["ic"] - result["bound_low"])
        / (result["bound_high"] - result["bound_low"]),
        0.5,
    )
    result["position_pct"] = result["position_pct"].clip(0, 1)
    return result


def compute_improvement(ic_df: pd.DataFrame, ic_ma_col: str) -> pd.DataFrame:
    """短周期改善检测，针对 IC 均线做改善判断。"""
    result = ic_df.copy()

    # ── 改善检测窗口定义 ──
    # 以 '2018-01-15' 这类为基准：
    # 改善 3 天: 最近 3 日均值 > 前面 6 日均值
    # 改善 1 周: 最近 5 日均值 > 前面 10 日均值
    # 改善 1 月: 最近 20 日均值 > 前面 20 日均值
    improvements = {
        "imp_3d": (3, 6),
        "imp_1w": (5, 10),
        "imp_1m": (20, 20),
    }

    for name, (recent, prior) in improvements.items():
        result[f"{name}_recent"] = result.groupby("factor")[ic_ma_col].transform(
            lambda x: x.rolling(recent, min_periods=recent).mean()
        )
        result[f"{name}_prior"] = result.groupby("factor")[ic_ma_col].transform(
            lambda x: x.shift(recent).rolling(prior, min_periods=prior).mean()
        )
        result[name] = result[f"{name}_recent"] > result[f"{name}_prior"]

    # z-score（相对 60 日均值标准差）
    result["z_3d"] = result.groupby("factor")[ic_ma_col].transform(
        lambda x: (
            (x.rolling(3).mean() - x.rolling(9).mean()) / (x.rolling(60).std() + 1e-10)
        )
    )
    result["z_1w"] = result.groupby("factor")[ic_ma_col].transform(
        lambda x: (
            (x.rolling(5).mean() - x.rolling(15).mean()) / (x.rolling(60).std() + 1e-10)
        )
    )
    result["z_1m"] = result.groupby("factor")[ic_ma_col].transform(
        lambda x: (
            (x.rolling(20).mean() - x.rolling(40).mean())
            / (x.rolling(60).std() + 1e-10)
        )
    )

    return result


def compute_signal(result: pd.DataFrame) -> pd.DataFrame:
    """根据改善检测结果生成信号分级。"""
    # 综合改善计数
    result["imp_count"] = result[["imp_3d", "imp_1w", "imp_1m"]].sum(axis=1)
    # max z-score
    result["z_max"] = result[["z_3d", "z_1w", "z_1m"]].max(axis=1)
    # z_mean
    result["z_mean"] = result[["z_3d", "z_1w", "z_1m"]].mean(axis=1)

    conditions = [
        (result["imp_count"] >= 3) & (result["z_max"] > 1.0),
        (result["imp_count"] >= 2) | (result["z_max"] > 1.5),
        (result["imp_count"] >= 1),
    ]
    choices = ["Strong Buy", "Buy", "Watch"]
    result["signal"] = np.select(conditions, choices, default="None")

    return result


def compute_composite_score(
    row: dict,
    factor_data: dict,
    ic_20d: float,
    ir_20d: float,
    ic_20d_std: float,
) -> float:
    """计算单个因子在当前时刻的综合评分。"""
    # 1. 短周期改善 (35%)
    signal_map = {"Strong Buy": 100, "Buy": 75, "Watch": 50, "None": 25}
    signal_score = signal_map.get(row.get("signal", "None"), 25)
    z_score_norm = np.clip((row.get("z_mean", 0) + 2) / 4 * 100, 0, 100)
    unanimity = row.get("imp_count", 0) / 3 * 100
    improvement_score = 0.70 * signal_score + 0.15 * z_score_norm + 0.15 * unanimity

    # 2. IC 质量 (20%)
    ic_score = np.clip(abs(ic_20d) * 1000, 0, 100)
    ir_reward = np.clip(ir_20d * 50, -50, 50)
    quality_score = np.clip(ic_score + ir_reward, 0, 100)

    # 3. 趋势方向 (15%)
    trend = factor_data.get("trend", {})
    is_trend = trend.get("is_trend", False)
    is_up = trend.get("is_up", False)
    mk_tau = trend.get("mk_tau", 0)
    mk_p = trend.get("mk_p", 1)
    signal = row.get("signal", "None")

    if is_trend and is_up:
        trend_score = 100 * (1 - mk_p) * min(abs(mk_tau) * 1.5, 1)
    elif is_trend and not is_up:
        trend_score = 60 if signal == "Strong Buy" else 20
    else:
        trend_score = 50 if signal == "Strong Buy" else 35

    # 4. 上下界位置 (15%)
    pos = row.get("position_pct", 0.5)
    if pos < 0.20:
        pos_score = 90
    elif pos > 0.80:
        pos_score = 30
    else:
        pos_score = 70

    # 5. 稳定性 (15%)
    stability_score = np.clip(100 - ic_20d_std * 500, 0, 100)

    composite = (
        0.35 * improvement_score
        + 0.20 * quality_score
        + 0.15 * trend_score
        + 0.15 * pos_score
        + 0.15 * stability_score
    )
    return round(composite, 1), {
        "improvement": round(improvement_score, 1),
        "quality": round(quality_score, 1),
        "trend_score": round(trend_score, 1),
        "position": round(pos_score, 1),
        "stability": round(stability_score, 1),
    }


def get_latest_result(ic_processed: pd.DataFrame) -> pd.DataFrame:
    """获取每个因子最新的分析结果。"""
    latest = ic_processed.sort_values("date").groupby("factor").last().reset_index()
    cols = [
        "factor",
        "date",
        "ic",
        "ic_ma40",
        "ic_ma60",
        "ic_ma120",
        "signal",
        "imp_count",
        "z_max",
        "z_mean",
        "imp_3d",
        "imp_1w",
        "imp_1m",
        "position_pct",
        "bound_low",
        "bound_high",
    ]
    cols = [c for c in cols if c in latest.columns]
    return latest[cols].copy()


def build_factor_data(ic_all: pd.DataFrame) -> dict:
    """构建每个因子的分析数据字典。"""
    factors = {}
    for f in ic_all["factor"].unique():
        sub = ic_all[ic_all["factor"] == f].sort_values("date").reset_index(drop=True)
        ic_ma40 = sub["ic_ma40"].dropna().values
        trend = (
            detect_trend(ic_ma40)
            if len(ic_ma40) > 20
            else {"is_trend": False, "is_up": False}
        )

        cur = sub.iloc[-1]
        ic_20d_data = sub["ic"].tail(20).dropna().values
        ic_20d = np.mean(ic_20d_data) if len(ic_20d_data) > 0 else 0
        ic_20d_std = np.std(ic_20d_data, ddof=1) if len(ic_20d_data) > 2 else 0.1
        ir_20d = ic_20d / (ic_20d_std + 1e-10)

        factors[f] = {
            "trend": trend,
            "ic_20d": round(ic_20d, 4),
            "ic_20d_std": round(ic_20d_std, 4),
            "ir_20d": round(ir_20d, 2),
        }
    return factors


def main():
    import argparse

    parser = argparse.ArgumentParser(description="因子时序增强分析")
    parser.add_argument("--data-dir", type=str, default=str(ML_FACTORS_ALL_DIR))
    parser.add_argument("--output-dir", type=str, default=str(TEMP_OUTPUT_DIR))
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()

    # Step 0: 加载数据
    print("=" * 60)
    print("因子时序增强分析")
    print("=" * 60)
    print("\n[Step 0] 加载数据...")
    df = load_all_data(data_dir)
    factors = get_valid_factor_names(df)
    print(f"  股票: {df['instrument'].nunique()}")
    print(f"  交易日: {df[DATE_COL].nunique()}")
    print(f"  因子: {len(factors)}")

    # Step 1: 计算日频 IC
    print("\n[Step 1] 计算日频 Spearman Rank IC...")
    ic_df = compute_daily_ic(df, factors)
    print(f"  IC 数据: {len(ic_df)} 条")

    # Step 2: 滚动 IC 均线
    print("\n[Step 2] 计算 IC 均线 (40/60/120)...")
    ic_df = compute_rolling_ic_mean(ic_df, [40, 60, 120])

    # Step 3: 历史上下界
    print("\n[Step 3] 计算历史上下界 (120天窗口, 5%/95% 分位)...")
    ic_df = compute_historical_bounds(ic_df)

    # Step 4: 短周期改善检测（在 40 日均线上）
    print("\n[Step 4] 短周期改善检测...")
    ic_df = compute_improvement(ic_df, "ic_ma40")
    ic_df = compute_signal(ic_df)

    # ── 构建最新结果 ──
    print("\n构建最新结果矩阵...")
    latest = get_latest_result(ic_df)
    factor_data = build_factor_data(ic_df)

    # ── 综合评分 ──
    results_rows = []
    for _, row in latest.iterrows():
        f = row["factor"]
        fd = factor_data.get(f, {})
        composite, breakdown = compute_composite_score(
            row.to_dict(),
            fd,
            fd.get("ic_20d", 0),
            fd.get("ir_20d", 0),
            fd.get("ic_20d_std", 0.1),
        )
        results_rows.append(
            {
                "factor": f,
                "date": str(row["date"].date()) if pd.notna(row["date"]) else "",
                "ic_latest": round(row["ic"], 4) if pd.notna(row.get("ic")) else None,
                "ic_ma40": round(row["ic_ma40"], 4)
                if pd.notna(row.get("ic_ma40"))
                else None,
                "ic_ma60": round(row["ic_ma60"], 4)
                if pd.notna(row.get("ic_ma60"))
                else None,
                "signal": row["signal"],
                "imp_count": int(row["imp_count"]),
                "z_max": round(row["z_max"], 2) if pd.notna(row.get("z_max")) else None,
                "z_mean": round(row["z_mean"], 2)
                if pd.notna(row.get("z_mean"))
                else None,
                "position_pct": round(row["position_pct"] * 100, 1)
                if pd.notna(row.get("position_pct"))
                else None,
                "composite_score": composite,
                "breakdown": breakdown,
                "ic_20d": fd.get("ic_20d"),
                "ic_20d_std": fd.get("ic_20d_std"),
                "ir_20d": fd.get("ir_20d"),
                "trend_type": "上升趋势"
                if fd.get("trend", {}).get("is_up")
                else "下降趋势"
                if fd.get("trend", {}).get("is_trend")
                else "随机型",
                "mk_tau": round(fd.get("trend", {}).get("mk_tau", 0), 3),
                "mk_p": round(fd.get("trend", {}).get("mk_p", 1), 4),
                "hurst": round(fd.get("trend", {}).get("hurst", 0.5), 3),
            }
        )

    rdf = pd.DataFrame(results_rows)
    rdf = rdf.sort_values("composite_score", ascending=False).reset_index(drop=True)

    # ── 输出 ──
    report = rdf.to_dict(orient="records")

    # 总结
    summary = {
        "total_factors": len(report),
        "signal_counts": {
            "Strong Buy": sum(1 for r in report if r["signal"] == "Strong Buy"),
            "Buy": sum(1 for r in report if r["signal"] == "Buy"),
            "Watch": sum(1 for r in report if r["signal"] == "Watch"),
            "None": sum(1 for r in report if r["signal"] == "None"),
        },
        "top5": [
            {
                "factor": r["factor"],
                "composite_score": r["composite_score"],
                "signal": r["signal"],
                "ic_20d": r["ic_20d"],
                "position_pct": r["position_pct"],
            }
            for r in report[:5]
        ],
        "reversal_candidates": [
            {
                "factor": r["factor"],
                "composite_score": r["composite_score"],
                "signal": r["signal"],
                "position_pct": r["position_pct"],
                "ic_20d": r["ic_20d"],
            }
            for r in report
            if (
                r.get("position_pct") is not None
                and r["position_pct"] < 20
                and r["signal"] != "None"
            )
        ],
    }

    output = {
        "analysis_date": str(pd.Timestamp.today().date()),
        "data_range": f"{df[DATE_COL].min().date()} ~ {df[DATE_COL].max().date()}",
        "num_stocks": int(df["instrument"].nunique()),
        "num_factors": len(factors),
        "summary": summary,
        "factors": report,
    }

    report_path = out_dir / "latest_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    elapsed = time.time() - t0
    print(f"\n✓ 完成! 耗时 {elapsed:.1f}s")
    print(f"  报告: {report_path}")
    print(f"\n信号分布: {summary['signal_counts']}")
    print("\nTop 5 因子:")
    for r in summary["top5"]:
        print(
            f"  {r['factor']:30s}  score={r['composite_score']:.1f}  "
            f"signal={r['signal']:10s}  IC_20d={r['ic_20d']:.4f}  pos={r['position_pct']}%"
        )
    if summary["reversal_candidates"]:
        print("\n反转信号因子 (位置<20% + 有改善):")
        for r in summary["reversal_candidates"]:
            print(
                f"  {r['factor']:30s}  pos={r['position_pct']:.0f}%  "
                f"signal={r['signal']:10s}  score={r['composite_score']:.1f}"
            )


if __name__ == "__main__":
    main()
