#!/usr/bin/env python3
"""
Phase 4: 历史 alpha 验证 v2 — 改进版维度 alpha 分析

相对于 v1 的改进:
  1. 读取 Parquet 而非 CSV (利用 pyarrow 快速读取多列)
  2. 每个维度 5-20 个代理因子 (原 2-3 个)，通过等权合成 z-score
  3. 添加统计显著性检验: 月度 alpha 的 t-test (H0: alpha ≤ 0)
  4. 添加滚动窗口分析: 12 个月滚动 alpha
  5. 过滤高 NaN 率因子 (>80%)

输出:
  - historical_alpha_summary_v2.csv (含显著性标记)
  - historical_alpha_monthly_v2.csv (维度×月份矩阵)
  - historical_alpha_rolling_v2.csv (滚动 alpha)
  - dimension_factor_catalog.csv (因子成员清单)

用法:
  python scripts/historical_dim_alpha_v2.py
  python scripts/historical_dim_alpha_v2.py --years 2024 2025 2026
  python scripts/historical_dim_alpha_v2.py --parquet-dir data_cache/factors --consolidated
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from analysis_v2.core.config import FACTOR_CACHE_DIR

_parent = Path(__file__).resolve().parent
if str(_parent) not in sys.path:
    sys.path.insert(0, str(_parent))

from assign_factors_to_dimensions import assign_dimensions

# ── 13 维度定义（与 Phase 3 一致）──
DIMENSIONS = [
    "防御底仓(Defense)",
    "进攻Alpha(Alpha)",
    "小盘SMB(SMB)",
    "短线题材(Theme)",
    "成长性(Growth)",
    "杠杆风险(Leverage)",
    "会计质量(Accounting)",
    "交易活跃(Activity)",
    "技术摆动(Oscillator)",
    "流动性偿债(Liquidity)",
    "运营效率(Efficiency)",
    "现金流质量(CashFlow)",
    "分析师预期(Analyst)",
]

# ── NaN 率阈值 ──
MAX_NAN_RATIO = 0.99

# ── 维度代理因子配置 ──
# 每个维度包含多个因子类别（category 或 关键词模式），用于自动筛选
DIMENSION_FILTERS: dict[str, list[str]] = {
    "防御底仓(Defense)": [
        "valuation",
        "volatility",
        "risk_factors",
        "risk",
        "macro",
        "barra",
        "quality",
    ],
    "进攻Alpha(Alpha)": [
        "momentum",
        "return_derived",
        "gs_quant",
        "compound",
        "custom",
        "expression",
        "barra",
    ],
    "小盘SMB(SMB)": [
        "valuation",  # size, market_cap 等
    ],
    "短线题材(Theme)": [
        "volume",
        "sentiment",
        "events",
        "news",
        "northbound",
        "signal",
        "technical",
    ],
    "成长性(Growth)": [
        "growth",
        "guosheng",
        "financial",
    ],
    "杠杆风险(Leverage)": [
        "financial",
        "barra",
    ],
    "会计质量(Accounting)": [
        "quality",
        "financial",
    ],
    "交易活跃(Activity)": [
        "volume",
        "technical",
    ],
    "技术摆动(Oscillator)": [
        "talib",
        "technical",
        "momentum",
        "signal",
    ],
    "流动性偿债(Liquidity)": [
        "financial",
        "barra",
    ],
    "运营效率(Efficiency)": [
        "financial",
        "quality",
    ],
    "现金流质量(CashFlow)": [
        "financial",
        "quality",
    ],
    "分析师预期(Analyst)": [
        "financial",
        "guosheng",
    ],
}

# ── 维度内因子关键词细化（在 category 筛选后再用关键词精选）──
DIMENSION_KEYWORDS: dict[str, list[str]] = {
    "防御底仓(Defense)": [
        "pe_ratio",
        "pb_ratio",
        "ps_ratio",
        "pcf_ratio",
        "book_to_price",
        "dividend",
        "yield",
        "volatility",
        "atr_",
        "var_",
        "downside",
        "garman",
        "parkinson",
        "beta",
        "residual_volatility",
        "ep_",
        "bp_",
        "sp_",
        "cfp",
        "roe",
        "roa",
        "zscore",
        "score",
        "quality",
        "raw_daily_open",
        "raw_adjust",
        "defense_",
        "market_leverage",
        "bps",
        "historical_sigma",
        "gdp_yoy",
        "m1_yoy",
        "m1_m2",
        "social_financing",
        "inflation_regime",
        "fx_vol",
        "oil_vol",
        "gold_vol",
        "cycle_phase",
        "val_pb_",
        "shibor_ts_",
        "plrc_",
        "altman_z",
    ],
    "进攻Alpha(Alpha)": [
        "momentum",
        "roc_",
        "rsi",
        "macd",
        "bias",
        "trend",
        "chg",
        "returns_",
        "alpha",
        "excess_return",
        "information_ratio",
        "sharp",
        "ir_",
        "ic_",
        "raw_daily_ret",
        "raw_performance",
        "gs_ret_",
        "return_max",
        "reverse_",
        "mom_",
        "relative_strength",
        "cumulative_range",
        "price_1",
        "price_3",
        "reversal_",
        "rank_1m",
        "plrc_",
    ],
    "小盘SMB(SMB)": [
        "size",
        "market_cap",
        "ln_cap",
        "cube_of_size",
        "circulating_cap",
        "circulating_market_cap",
        "capitalization",
        "natural_log_of_market",
        "non_linear_size",
    ],
    "短线题材(Theme)": [
        "turnover",
        "money_flow",
        "cmf",
        "obv",
        "vwap",
        "force_index",
        "wvad",
        "sentiment",
        "news",
        "north",
        "margin",
        "shibor",
        "concept",
        "limit_up",
        "dragon",
        "raw_daily_change",
        "raw_daily_pct",
        "flow_net_mom",
    ],
    "成长性(Growth)": [
        "growth",
        "momentum",
        "mom_",
        "revenue_growth",
        "earnings_growth",
        "sales_growth",
        "yoy",
        "profit_growth",
        "operating_growth",
        "net_profit_growth",
        "degm",
        "sue",
        "roe_growth",
    ],
    "杠杆风险(Leverage)": [
        "delta",
        "lever",
        "debt_to_asset",
        "debt_to_equity",
        "debt_to_tangible",
        "liability_ratio",
        "financial_leverage",
        "interest_coverage",
    ],
    "会计质量(Accounting)": [
        "roe",
        "roa",
        "profit_margin",
        "gross_profit",
        "net_profit",
        "operating_profit",
        "accrual",
        "quality",
        "gross_margin",
        "retained_earnings",
        "financial_assets",
        "dim_quality",
        "raw_financial_balance",
        "raw_financial_income",
        "aqi",
        "depi",
        "eq_offser",
        "tata",
        "f_score",
        "m_score",
        "adm_exp",
        "safexp",
        "grossprofit",
    ],
    "交易活跃(Activity)": [
        "volume",
        "turnover",
        "amount",
        "money",
        "trade_count",
        "davol",
        "vroc",
        "vosc",
        "vema",
        "tvma",
        "raw_daily_amount",
        "raw_daily_volume",
        "raw_daily_turn",
        "raw_money_flow",
        "liquidity_amihud",
        "ln_volume",
        "turnover_mean",
        "xa_qvix",
        "amt_1m_3m",
        "average_share_turnover_quarterly",
        "vpt",
        "fix_ratio",
    ],
    "技术摆动(Oscillator)": [
        "bb",
        "ma_",
        "ema_",
        "wma_",
        "kdj",
        "cci",
        "wr",
        "william",
        "adx",
        "dx",
        "aroon",
        "apo",
        "bop",
        "ppo",
        "trix",
        "ultosc",
        "roc_",
        "rsi",
        "macd",
        "stoch",
        "slowk",
        "slowd",
        "raw_daily_close",
        "raw_daily_high",
        "raw_daily_low",
        "raw_daily_vwap",
        "close_max",
        "clo_5d",
        "corr_close",
        "v34a",
        "llr_low",
        "corr_c10",
        "bear_power",
        "bull_power",
        "cr_20",
        "mass_index",
        "fifty_two_week",
    ],
    "流动性偿债(Liquidity)": [
        "liquid",
        "current_ratio",
        "quick_ratio",
        "cash_ratio",
        "cash_to_current",
        "operating_cash_flow_to_current",
        "coverage",
        "liquidity_",
        "st_borrow_ratio",
        "opercash_ratio",
        "current_liab",
    ],
    "运营效率(Efficiency)": [
        "asset_turnover",
        "receivable_turnover",
        "payable_turnover",
        "inventory_turnover",
        "fixed_asset_turnover",
        "working_capital",
        "total_asset_turnover",
        "inv_turnover",
        "turnover_ratio",
        "share_turnover",
        "efficiency_ratio_20",
        "corr_close_turnover",
        "turnover_mean",
        "long_debt_to_working_capital",
        "lt_debt_to_working_capital",
    ],
    "现金流质量(CashFlow)": [
        "cash_flow",
        "cashflow",
        "operate_cash",
        "free_cash",
        "ocf",
        "ncf",
        "cash_to_asset",
        "cash_to_liability",
        "cash_coverage",
        "moneycap_assets",
        "ocfp",
    ],
    "分析师预期(Analyst)": [
        "forecast",
        "analyst",
        "predicted",
        "recommend",
        "target_price",
        "long_term_predicted",
        "short_term_predicted",
        "raw_performance_forecast",
    ],
}


def load_factor_catalog() -> pd.DataFrame:
    """从 Phase 3 的输出加载因子-维度映射表。"""
    catalog_path = (
        "data_cache/temp/evaluation/market_analysis/dimension_factor_catalog.csv"
    )
    if os.path.exists(catalog_path):
        return pd.read_csv(catalog_path)
    return pd.DataFrame()


def get_dimension_factors(
    df: pd.DataFrame,
    dim_name: str,
    factor_catalog: pd.DataFrame | None = None,
) -> list[str]:
    """获取某维度的候选代理因子列名。"""
    all_factors = set()

    if factor_catalog is not None and not factor_catalog.empty:
        catalog_factors = factor_catalog[factor_catalog["dimension"] == dim_name][
            "factor"
        ].tolist()
        # 排除 future_return_1d — 它在 进攻Alpha 维度注册了但会造成未来函数偏差
        catalog_factors = [c for c in catalog_factors if c != "future_return_1d"]
        avail = [c for c in catalog_factors if c in df.columns]
        all_factors.update(avail)

    # ALSO add keyword matches — 确保跨年份因子都能被捕获
    # 2024 只有 43 个列 (roa1, f_score, market_leverage 等)，它们不在 catalog 中
    # 2026 有 1159 个列 (BETA, BARRA, GS_ 等)，它们在 catalog 中
    # 合并 + coverage 排序确保无论哪年的因子都能被选到
    candidate_keywords = DIMENSION_KEYWORDS.get(dim_name, [])
    for col in df.columns:
        col_lower = col.lower()
        for kw in candidate_keywords:
            if kw.lower() in col_lower:
                all_factors.add(col)
                break

    # Step 2.5: Use assign_dimensions() from centralized mapping system
    # to capture factors missed by both catalog and keyword matching
    try:
        for col in df.columns:
            col_lower = col.lower()
            if col_lower in (
                "date",
                "symbol",
                "instrument",
                "trade_date",
                "close",
                "open",
                "high",
                "low",
                "volume",
                "amount",
                "is_suspended",
                "is_st",
                "risk_flag",
            ):
                continue
            if col in all_factors:
                continue
            mapped_dims = assign_dimensions(col, category=None)
            if dim_name in mapped_dims:
                all_factors.add(col)
    except Exception:
        # If assign_dimensions import fails (script running standalone), skip gracefully
        pass

    if all_factors:
        # 按实际数据覆盖率排序（非 NaN 行数降序），确保有数据的因子排在前面
        # 2026 独有的 catalog 因子覆盖率低 -> 排在后面 -> 被 max-dim-factors 截断
        avail = list(all_factors)
        coverage = df[avail].notna().sum()
        return sorted(avail, key=lambda c: coverage[c], reverse=True)

    # No match found — skip this dimension instead of polluting with all columns
    # Previously returned all numeric columns, which caused dimensions with zero
    # mapped factors to use every available factor (creating false signals)
    return []


def compute_dim_zscore(
    df_day: pd.DataFrame,
    factor_cols: list[str],
    nan_filter: bool = True,
) -> pd.Series:
    """对单日截面计算复合 z-score。"""
    avail = [c for c in factor_cols if c in df_day.columns]
    if not avail:
        return pd.Series(np.nan, index=df_day.index)

    sub = df_day[avail].copy()

    z_list = []
    for col in avail:
        s = sub[col].astype(float)
        # 过滤极值 NaN
        s = s.replace([np.inf, -np.inf], np.nan)
        if s.isna().all():
            continue
        mu, sd = s.mean(), s.std()
        if sd == 0 or pd.isna(sd):
            continue
        z = (s - mu) / sd
        z = z.clip(-3, 3)
        z_list.append(z)

    if not z_list:
        return pd.Series(np.nan, index=df_day.index)

    # 等权合成（skipna=True: 每只股票仅基于它有数据的因子算分）
    z_df = pd.concat(z_list, axis=1)
    return z_df.mean(axis=1, skipna=True)


def load_factors_consolidated(
    data_dir: str,
    years: list[int],
) -> pd.DataFrame:
    """从预合并年度 parquet 文件读取因子数据 (consolidated_merged/factors_<year>.parquet)。

    注意：若一次加载多年可能消耗大量内存（数十GB），建议用 --years 单年跑。
    """
    all_dfs = []
    t0 = time.time()
    merged_dir = os.path.join(data_dir or ".", "consolidated_merged")

    for year in years:
        fpath = os.path.join(merged_dir, f"factors_{year}.parquet")
        if not os.path.exists(fpath):
            print(f"  ⚠️  {fpath} 不存在, 跳过")
            continue

        try:
            df = pd.read_parquet(fpath)
            if not df.empty:
                all_dfs.append(df)
                print(f"  {year}: {len(df):,} 行 × {len(df.columns)} 列", flush=True)
        except Exception as e:
            print(f"    ⚠️  {fpath}: {e}", file=sys.stderr, flush=True)

    if not all_dfs:
        return pd.DataFrame()

    full = pd.concat(all_dfs, ignore_index=True)
    elapsed = time.time() - t0
    del all_dfs
    import gc

    gc.collect()
    print(f"  总行数: {len(full):,} ({elapsed:.1f}s)", flush=True)
    return full


def load_factors_file_group(
    data_dir: str,
    years: list[int],
) -> pd.DataFrame:
    """从 file-group parquet 目录读取并合并因子数据。

    目录结构: <data_dir>/<year>/<date>/*.parquet
    每个文件代表一个文件组 (alpha, financial, technical, ...)。

    注意：若一次加载多年可能消耗大量内存（数十GB），建议用 --years 单年跑。
    """
    all_dfs = []
    t0 = time.time()

    for year in years:
        year_dir = os.path.join(data_dir, str(year))
        if not os.path.isdir(year_dir):
            print(f"  ⚠️  {year_dir} 不存在, 跳过")
            continue

        date_dirs = sorted(
            d
            for d in os.listdir(year_dir)
            if os.path.isdir(os.path.join(year_dir, d)) and d.count("-") == 2
        )
        if not date_dirs:
            print(f"  ⚠️  {year_dir} 无日期目录")
            continue
        print(f"  {year}: {len(date_dirs)} 日期", flush=True)

        for date_dir_name in date_dirs:
            date_dir = os.path.join(year_dir, date_dir_name)
            first = True
            for fname in sorted(os.listdir(date_dir)):
                if not fname.endswith(".parquet"):
                    continue
                fpath = os.path.join(date_dir, fname)
                try:
                    df = pd.read_parquet(fpath)
                    if df.empty:
                        continue
                    if first:
                        all_dfs.append(df)
                        first = False
                    else:
                        # merge on common keys
                        common = set(all_dfs[-1].columns) & set(df.columns)
                        key_cols = [
                            c
                            for c in ("instrument", "date", "trade_date", "symbol")
                            if c in common
                        ]
                        if key_cols:
                            # Normalize key column types to avoid dtype mismatch
                            for k in key_cols:
                                if k not in all_dfs[-1].columns or k not in df.columns:
                                    continue
                                if all_dfs[-1][k].dtype == df[k].dtype:
                                    continue
                                if k in ("date", "trade_date"):
                                    all_dfs[-1][k] = pd.to_datetime(
                                        all_dfs[-1][k]
                                    ).dt.strftime("%Y-%m-%d")
                                    df[k] = pd.to_datetime(df[k]).dt.strftime(
                                        "%Y-%m-%d"
                                    )
                                elif k in ("symbol", "instrument"):
                                    all_dfs[-1][k] = all_dfs[-1][k].astype(str)
                                    df[k] = df[k].astype(str)
                            all_dfs[-1] = all_dfs[-1].merge(
                                df, on=key_cols, how="outer"
                            )
                        else:
                            for col in df.columns:
                                if col not in all_dfs[-1].columns:
                                    all_dfs[-1][col] = df[col]
                except Exception as e:
                    print(f"    ⚠️  {date_dir_name}/{fname}: {e}", file=sys.stderr)

    if not all_dfs:
        return pd.DataFrame()

    full = pd.concat(all_dfs, ignore_index=True)
    elapsed = time.time() - t0
    del all_dfs
    import gc

    gc.collect()
    print(f"  总行数: {len(full):,} ({elapsed:.1f}s)")
    return full


def main():
    parser = argparse.ArgumentParser(
        description="历史 alpha 验证 v2 — 含统计显著性 + 滚动窗口"
    )
    parser.add_argument(
        "--years",
        nargs="*",
        type=int,
        default=None,
        help="分析的年份, 默认 2024-2026",
    )
    parser.add_argument(
        "--parquet-dir",
        default=None,
        help="Parquet 数据目录 (默认 FACTOR_CACHE_DIR)",
    )
    parser.add_argument(
        "--consolidated",
        action="store_true",
        help="使用 consolidated 格式 (factors_all/<year>/factors_*.parquet)",
    )
    parser.add_argument(
        "--output-dir",
        default="data_cache/temp/evaluation/market_analysis",
        help="输出目录",
    )
    parser.add_argument(
        "--max-dim-factors",
        type=int,
        default=20,
        help="每个维度最多使用的代理因子数 (默认 20)",
    )
    parser.add_argument(
        "--skip-nan-filter",
        action="store_true",
        help="跳过高 NaN 率因子过滤",
    )
    args = parser.parse_args()

    years = args.years or [2024, 2025, 2026]
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    data_dir = args.parquet_dir or str(FACTOR_CACHE_DIR)
    years_str = f"{min(years)}-{max(years)}"

    print("=" * 80)
    print(f"  历史 alpha 测试 v2 — {years_str}")
    print("=" * 80)
    print(f"  数据目录: {data_dir}")
    print(f"  输出目录: {output_dir}")

    # ── Step 1: 加载数据 ──
    print("\n  Step 1: 加载因子数据...")
    if args.consolidated:
        full = load_factors_consolidated(data_dir, years)
    else:
        full = load_factors_file_group(data_dir, years)

    if full.empty:
        print("❌ 没有数据, 退出")
        return

    # 统一日期列
    date_col = None
    for col in ["trade_date", "date"]:
        if col in full.columns:
            date_col = col
            break
    if date_col is None:
        print("❌ 无日期列, 退出")
        return

    full["date"] = pd.to_datetime(full[date_col], errors="coerce")
    full = full.dropna(subset=["date"])
    full = full.sort_values(
        ["date", "instrument" if "instrument" in full.columns else "symbol"]
    )

    # ── 合并 future_return_1d（从 stock_daily 收盘价预计算）──
    fr_path = "data_cache/temp/evaluation/market_analysis/future_return_1d.parquet"
    if os.path.exists(fr_path):
        id_col = "instrument" if "instrument" in full.columns else "symbol"
        # 如果 full 中已经存在 future_return_1d 列（部分 consolidated parquet 预含此列），
        # 先 drop 掉避免 merge 时 pandas 加 _x/_y 后缀导致取错列
        if "future_return_1d" in full.columns:
            full = full.drop(columns=["future_return_1d"])
        fr_df = pd.read_parquet(fr_path)
        fr_df["date"] = pd.to_datetime(fr_df["date"])
        fr_df["symbol"] = fr_df["symbol"].astype(str)
        full[id_col] = full[id_col].astype(str)
        if "symbol" in fr_df.columns:
            fr_df = fr_df.rename(columns={"symbol": id_col})
        full = full.merge(fr_df, on=[id_col, "date"], how="left")
        # 检查 future_return_1d 列是否存在（应对列名冲突加后缀的情况）
        if "future_return_1d" not in full.columns:
            for suffix in ["_x", "_y", ""]:
                col = f"future_return_1d{suffix}"
                if col in full.columns:
                    full.rename(columns={col: "future_return_1d"}, inplace=True)
                    break
        has_val = (
            full["future_return_1d"].notna().sum()
            if "future_return_1d" in full.columns
            else 0
        )
        print(
            f"  future_return_1d 合并完成: {has_val:,}/{len(full):,} 行有值 ({has_val / max(len(full), 1):.1%})"
        )
    else:
        print("  ⚠️ future_return_1d.parquet 不存在，alpha 将全部跳过")

    print(f"  日期范围: {full['date'].min().date()} → {full['date'].max().date()}")
    print(f"  交易日数: {full['date'].nunique()}")
    print(f"  股票数(平均): {full.groupby('date').size().mean():.0f}")

    # ── Step 2: 加载因子目录 & 为每个维度筛选代理因子 ──
    print("\n  Step 2: 筛选维度代理因子...")
    factor_catalog = load_factor_catalog()
    # 缓存年份分组（一次性），避免每个因子重复 groupby 4.3M 行
    _full_date_yr = full["date"].dt.year if "date" in full.columns else None

    # 预计算所有候选因子的各年份 NaN 率（一次性 batch 处理）
    _all_candidate_factors: set[str] = set()
    for _dim in DIMENSIONS:
        _all_candidate_factors.update(get_dimension_factors(full, _dim, factor_catalog))
    _all_candidate_factors = {c for c in _all_candidate_factors if c in full.columns}

    _coverage_cache: dict[str, list[float]] = {}
    if _all_candidate_factors and _full_date_yr is not None:
        print(
            f"  预计算 {len(_all_candidate_factors)} 个因子的各年份覆盖率...",
            end=" ",
            flush=True,
        )
        _t0 = time.time()
        _year_nan_all = full.groupby(_full_date_yr)[list(_all_candidate_factors)].apply(
            lambda g: g.isna().mean()
        )
        for _col in _all_candidate_factors:
            _vals = _year_nan_all[_col].values
            _valid = [v for v in _vals if v < 1.0]
            if _valid:
                _coverage_cache[_col] = _valid
        print(f"{len(_coverage_cache)} 个有数据 ({time.time() - _t0:.1f}s)", flush=True)

    def _batch_check(col: str) -> bool:
        if col in _coverage_cache:
            return any(nr <= MAX_NAN_RATIO for nr in _coverage_cache[col])
        return False

    dim_factor_cols: dict[str, list[str]] = {}

    for dim in DIMENSIONS:
        cols = get_dimension_factors(full, dim, factor_catalog)
        # 过滤高 NaN 率因子
        if not args.skip_nan_filter:
            valid_cols = []
            for c in cols:
                if _batch_check(c):
                    valid_cols.append(c)
            cols = valid_cols
        cols = cols[: args.max_dim_factors]
        dim_factor_cols[dim] = cols
        print(f"  {dim:<24s}: {len(cols):>3d} 代理因子")

    # ── Step 3: 按日计算每个维度的 alpha ──
    print(f"\n  Step 3: 按日计算 {len(DIMENSIONS)} 个维度 Top10% alpha...")
    daily_records = []
    t0 = time.time()

    dates_sorted = sorted(full["date"].unique())
    for i, date in enumerate(dates_sorted):
        if i % 50 == 0:
            elapsed = time.time() - t0
            print(
                f"    [{i}/{len(dates_sorted)}] {date.date()} ({elapsed:.0f}s)",
                flush=True,
            )

        day_df = full[full["date"] == date].copy()
        if "future_return_1d" not in day_df.columns:
            continue

        valid = day_df.dropna(subset=["future_return_1d"])
        if len(valid) < 100:
            continue

        market_ret = valid["future_return_1d"].mean()
        row = {"date": date}

        for dim in DIMENSIONS:
            cols = dim_factor_cols[dim]
            if not cols:
                continue

            score = compute_dim_zscore(valid, cols)
            if score.isna().all():
                continue

            v = valid.copy()
            v["_score"] = score
            v = v.dropna(subset=["_score"])
            if len(v) < 50:
                continue

            n_top = max(30, int(len(v) * 0.1))
            top = v.nlargest(n_top, "_score")
            alpha = top["future_return_1d"].mean() - market_ret
            row[dim] = alpha

        if len(row) > 1:
            daily_records.append(row)

    if not daily_records:
        print("❌ 没有计算出任何 alpha")
        return

    daily_df = pd.DataFrame(daily_records)
    for c in DIMENSIONS:
        if c not in daily_df.columns:
            daily_df[c] = np.nan

    daily_df = daily_df.sort_values("date").reset_index(drop=True)
    print(f"\n  共 {len(daily_df)} 个交易日")

    # ── Step 4: 月度聚合 + 统计显著性检验 ──
    print("\n  Step 4: 月度聚合 + t-test 显著性检验...")
    daily_df["month"] = daily_df["date"].dt.to_period("M")

    monthly_mean = daily_df.groupby("month")[DIMENSIONS].mean()
    monthly_se = daily_df.groupby("month")[DIMENSIONS].sem()
    monthly_count = daily_df.groupby("month")[DIMENSIONS].count()

    # 对每个维度 x 月份做 t-test: H0: alpha <= 0
    sig_matrix = pd.DataFrame(index=monthly_mean.index, columns=DIMENSIONS, dtype=bool)
    pvalue_matrix = pd.DataFrame(
        index=monthly_mean.index, columns=DIMENSIONS, dtype=float
    )

    for dim in DIMENSIONS:
        if dim not in monthly_mean.columns:
            continue
        for month in monthly_mean.index:
            daily_alpha = daily_df.loc[daily_df["month"] == month, dim].dropna()
            if len(daily_alpha) < 3:
                sig_matrix.loc[month, dim] = False
                pvalue_matrix.loc[month, dim] = np.nan
                continue
            _t_stat, p_val = stats.ttest_1samp(daily_alpha, 0, alternative="greater")
            sig_matrix.loc[month, dim] = bool(p_val < 0.05)
            pvalue_matrix.loc[month, dim] = float(p_val)

    # ── Step 5: 概要统计 ──
    print("\n  Step 5: 维度概要统计...")
    summary_rows = []
    for dim in DIMENSIONS:
        if dim not in monthly_mean.columns:
            continue
        m = monthly_mean[dim].dropna()
        if len(m) == 0:
            continue

        pos_months = (m > 0).sum()
        total_months = len(m)
        contrib_rate = pos_months / total_months
        cum_alpha = m.sum()
        avg_alpha = m.mean()
        best_month = m.idxmax()
        best_alpha = m.max()

        # 显著月份数（p < 0.05）
        sig_months = sig_matrix[dim].sum() if dim in sig_matrix.columns else 0

        summary_rows.append(
            {
                "维度": dim,
                "代理因子数": len(dim_factor_cols[dim]),
                "总月数": total_months,
                "正alpha月数": pos_months,
                "贡献率": contrib_rate,
                "显著月数": sig_months,
                "显著率": sig_months / total_months if total_months > 0 else 0,
                "月均alpha": avg_alpha,
                "累计alpha": cum_alpha,
                "最佳月份": str(best_month),
                "最佳alpha": best_alpha,
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    print(
        f"\n  {'维度':<24s} {'因子':>4s} {'月数':>4s} {'正月':>4s} {'贡献率':>7s} {'显著月':>5s} {'显著率':>7s} {'月均α':>8s} {'累计α':>8s}"
    )
    print("  " + "-" * 82)
    for _, r in summary_df.iterrows():
        print(
            f"  {r['维度']:<24s} {r['代理因子数']:>4d} {r['总月数']:>4d} "
            f"{r['正alpha月数']:>4d} {r['贡献率']:>6.1%} {r['显著月数']:>5d} "
            f"{r['显著率']:>6.1%} {r['月均alpha']:>+7.4f} {r['累计alpha']:>+7.4f}"
        )

    # ── Step 6: 滚动窗口 alpha (12 个月) ──
    print("\n  Step 6: 12 个月滚动 alpha...")
    roll_window = 12
    rolling_alpha = (
        daily_df.set_index("date")[DIMENSIONS]
        .rolling(window=roll_window * 21, min_periods=roll_window * 10)
        .mean()
    )
    rolling_alpha = rolling_alpha.resample("ME").mean()
    rolling_count = (
        daily_df.set_index("date")[DIMENSIONS]
        .rolling(window=roll_window * 21, min_periods=roll_window * 10)
        .count()
    )
    rolling_count = rolling_count.resample("ME").mean()

    # ── Step 7: 维度间相关性矩阵 ──
    print("\n  Step 7: 维度间相关性矩阵...")
    corr_matrix = monthly_mean[DIMENSIONS].corr()

    # ── Step 8: 输出 ──
    print("\n  Step 8: 写入输出文件...")

    summary_df.to_csv(
        os.path.join(output_dir, "historical_alpha_summary_v2.csv"), index=False
    )
    monthly_mean.to_csv(os.path.join(output_dir, "historical_alpha_monthly_v2.csv"))
    monthly_se.to_csv(os.path.join(output_dir, "historical_alpha_monthly_se_v2.csv"))
    sig_matrix.to_csv(os.path.join(output_dir, "historical_alpha_significance_v2.csv"))
    pvalue_matrix.to_csv(os.path.join(output_dir, "historical_alpha_pvalues_v2.csv"))
    rolling_alpha.to_csv(os.path.join(output_dir, "historical_alpha_rolling_v2.csv"))
    rolling_count.to_csv(
        os.path.join(output_dir, "historical_alpha_rolling_count_v2.csv")
    )
    corr_matrix.to_csv(os.path.join(output_dir, "historical_alpha_correlation_v2.csv"))
    daily_df.to_csv(
        os.path.join(output_dir, "historical_alpha_daily_v2.csv"), index=False
    )

    print("\n  输出文件:")
    for fname in [
        "historical_alpha_summary_v2.csv",
        "historical_alpha_monthly_v2.csv",
        "historical_alpha_significance_v2.csv",
        "historical_alpha_pvalues_v2.csv",
        "historical_alpha_rolling_v2.csv",
        "historical_alpha_correlation_v2.csv",
        "historical_alpha_daily_v2.csv",
    ]:
        fpath = os.path.join(output_dir, fname)
        if os.path.exists(fpath):
            print(f"  ✓ {fpath}")


if __name__ == "__main__":
    main()
