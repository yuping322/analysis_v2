"""实验：为 1400+ 自建因子列构建完整的 FAMILY_MAP。

用法：
    uv run python scripts/debug/experimental_family_map.py  # 只打印分布
    uv run python scripts/debug/experimental_family_map.py --run  # 运行 pipeline 对比
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import re

import pandas as pd

# 添加项目根目录到 sys.path 以便导入 v2 模块
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis_v2.ml.v2.pipeline import PipelineConfig, WeakFactorPipelineV2

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("experimental_family_map")


# ---------------------------------------------------------------------------
# 规则分类器：列名 → 家族
# ---------------------------------------------------------------------------


def _build_known_map() -> dict[str, str]:
    """构建已知商业因子名称到家族的映射（大小写不敏感）。

    这些是原始 FAMILY_MAP 中的 260 个因子名 + 自建数据的同名变体，
    确保无论大小写/下划线格式都能正确分类。
    """
    # 原始 FAMILY_MAP 中的因子 → 家族（使用 lowercase 作为 key）
    from analysis_v2.ml.v2.family.family_map import FAMILY_MAP as ORIG

    known: dict[str, str] = {}
    for family, factors in ORIG.items():
        for f in factors:
            known[f.lower().replace("_", "")] = family
    return known


_KNOWN_INDICATORS: dict[str, str] = _build_known_map()


def _match_known_indicator(col_lower: str, col_raw: str) -> str | None:
    """尝试用已知商业因子名称匹配。

    处理差异：
    - 商业名 BIAS5 vs 自建 BIAS5 / bias_5
    - 商业名 AR vs 自建 AR_1 / ar
    - 商业名 ROAEBITTTM vs 自建 roa_ebit_ttm / ROAEBITTTM
    """
    # 尝试直接匹配（去下划线后全小写）
    key = col_lower.replace("_", "")
    if key in _KNOWN_INDICATORS:
        return _KNOWN_INDICATORS[key]

    # 尝试匹配带 _1 后缀（商业名_AR → 自建 AR_1）
    if col_lower.endswith("_1"):
        key_no_suffix = col_lower[:-2].replace("_", "")
        if key_no_suffix in _KNOWN_INDICATORS:
            return _KNOWN_INDICATORS[key_no_suffix]

    # 尝试匹配 raw_ 前缀（自建 raw_beta → 商业 beta）
    if col_lower.startswith("raw_"):
        inner = col_lower[4:].replace("_", "")
        if inner in _KNOWN_INDICATORS:
            return _KNOWN_INDICATORS[inner]

    return None


# --- 已知的技术/动量/情绪指标前缀（带或不带下划线 + 数字后缀）---
# 用于捕获大写无下划线变体（BIAS5, EMA10, ROC20 等）
_INDICATOR_PREFIX_MAP: dict[str, list[str]] = {
    "technical": [
        "ma", "ema", "emac", "mac",  # 移动平均类
        "boll",  # 布林带
        "aroon", "arron",  # 阿隆指标
        "trix",  # TRIX（实际是 momentum，但在已知表中
        "vema", "tvma", "tvstd",  # 成交量技术
        "davol",  # 成交量偏离
    ],
    "momentum": [
        "bias",  # 乖离率
        "roc",  # 变动率
        "cci",  # 商品通道指标
        "rsi",  # 相对强弱
        "plrc",  # 价格线性回归通道
        "trix",  # TRIX 三重指数平滑平均线
    ],
    "risk": [
        "atr",  # 平均真实波幅
        "variance", "kurtosis", "skewness",  # 分布矩
    ],
    "emotion": [
        "vroc", "vstd",  # 成交量 ROC/STD
        "davol",  # 成交量偏离
    ],
}


def _match_numeric_prefix(col_lower: str) -> str | None:
    """匹配『前缀 + 可选下划线 + 数字』模式的指标名称。

    例如: bias5, bias_5, ema10, ema_10, cci20, cci_20, atr14
    """
    for family, prefixes in _INDICATOR_PREFIX_MAP.items():
        for prefix in prefixes:
            # 前缀 + 数字（无下划线），如 bias5
            if col_lower.startswith(prefix):
                rest = col_lower[len(prefix):]
                if rest and (rest[0].isdigit() or rest.startswith("_")):
                    return family
    return None


def classify_column(col: str) -> str:
    """根据列名模式将因子列归类到 9 个经济家族之一。"""
    col_lower = col.lower()
    col_raw = col

    # Step 0: 已知名称快速匹配（覆盖商业因子变体）
    known_family = _match_known_indicator(col_lower, col_raw)
    if known_family is not None:
        return known_family

    # ========================================================
    # 1. raw_* 前缀的大类
    # ========================================================
    if col.startswith("raw_"):
        rest = col[4:]  # 去掉 "raw_" 前缀
        if rest.startswith("daily_"):
            return "momentum"  # 360 cols: lagged OHLCV → 动量
        if rest.startswith("valuation_"):
            return "style"  # 180 cols: 估值指标 → 风格
        if rest.startswith("money_"):
            return "emotion"  # 60 cols: 资金流 → 情绪
        if rest.startswith("financial_"):
            return "basics"  # 51 cols: 财务报表原始项 → 基础
        if rest.startswith("finance_"):
            return "quality"  # 17 cols: 财务指标/比率 → 质量
        if rest.startswith("north_"):
            return "emotion"  # 3 cols: 北向资金 → 情绪
        if rest.startswith("shareholder_"):
            return "basics"  # 2 cols: 股东信息 → 基础
        if rest == "beta":
            return "style"  # raw_beta → 风格
        return "basics"  # fallback

    # ========================================================
    # 2. 前缀类
    # ========================================================
    if col.startswith("talib_"):
        return "technical"
    if col.startswith("ai_"):
        return "emotion"
    if col.startswith("gs_"):
        return "risk"
    if col.startswith("signal_"):
        return "momentum"

    # ========================================================
    # 3. 数字后缀指标前缀匹配（BIAS5, EMA10, ROC20 等）
    # ========================================================
    numeric_family = _match_numeric_prefix(col_lower)
    if numeric_family is not None:
        return numeric_family

    # ========================================================
    # 4. 技术指标类 (technical) — 下划线模式
    # ========================================================
    tech_prefixes = [
        "ma_", "ema_", "emac_", "boll_", "aroon", "arron",
        "macd", "kdj_",
    ]
    for prefix in tech_prefixes:
        if col_lower.startswith(prefix):
            return "technical"

    # 单字技术指标
    if col_lower in ("macd", "kdj", "macdc", "bbic"):
        return "technical"

    # Vol 技术指标（vol_ma_5, vol_ratio 等）
    if col_lower.startswith("vol_") and not col_lower.startswith("volatil"):
        if any(suffix in col_lower for suffix in ["ma_", "ratio", "std"]):
            return "technical"

    # amount_ma_*, a_* → technical
    if col_lower.startswith("amount_") or col_lower.startswith("a_"):
        return "technical"

    # boll 系列（boll_down, boll_width 等，无数字后缀）
    if "boll_" in col_lower:
        return "technical"

    # ========================================================
    # 5. 情绪/量价类 (emotion)
    # ========================================================
    emotion_keywords = [
        "ar_1", "br_1", "arbr_1", "vr_1", "psy_1",
        "davol", "tvma", "tvstd", "vema", "vdea_", "vdiff_",
        "vmacd_", "vosc", "wvad", "mawvad",
        "bear_power", "bull_power",
        "money_flow",
        "turnover_volatility",
        "mfi",
        "turnover_ratio",
    ]
    for kw in emotion_keywords:
        if kw in col_lower:
            return "emotion"

    # VOL5, VOL10 等（成交量，大写无下划线）
    # 注意: standalone "volume" 是原始价格列，在 Step 14 归为 momentum
    if col_lower.startswith("vol") and not col_lower.startswith("volatil"):
        if not col_lower.startswith("vol_") and col_lower != "volume":
            return "emotion"

    # north_* → emotion
    if col_lower.startswith("north_"):
        return "emotion"

    # ========================================================
    # 6. 动量类 (momentum)
    # ========================================================
    momentum_patterns = [
        "bias_", "roc_", "cci_", "rsi_",
        "momentum",  # momentum_20, momentum_acceleration 等
        "plrc_",
        "trix_",  # trix_5, trix_10（下划线模式，需在技术类之后）
        "rank_1m", "cumulative_range",
        "fifty_two_week",
        "relative_strength",
        "single_day_vpt",
        "breakout_strength", "reversal_",
        "price_1m", "price_3m", "price_1y", "price_change_",
        "price_momentum_strength",
        "cr_20", "mass_1",
        "log_return_",
        "close_open_ratio", "close_location_value",
        "distance_to_",
        "high_low_ratio",
        "body_ratio", "upper_shadow_ratio", "lower_shadow_ratio",
        "percentile_",
        "macd_",  # macd_dif, macd_dea, macd_hist
        "volume_",  # volume_ma_ratio, volume_zscore_20, volume_1m
        "volatility_",  # volatility_60, volatility_250
    ]
    for pat in momentum_patterns:
        if pat in col_lower:
            return "momentum"

    # momentum standalone
    if col_lower == "momentum":
        return "momentum"
    if col_lower == "combined_factor":
        return "momentum"

    # ========================================================
    # 7. 基础财务类 (basics)
    # ========================================================
    basics_keywords = [
        "operating_revenue", "operating_cost", "operating_profit",
        "operating_liability", "operating_assets",
        "total_operating_revenue", "total_operating_cost",
        "net_profit", "net_debt", "net_working_capital",
        "net_operate_cash_flow", "net_finance_cash_flow", "net_invest_cash_flow",
        "gross_profit",
        "administration_expense", "sale_expense", "financial_expense",
        "asset_impairment",
        "goods_sale", "goods_service",
        "non_operating", "non_recurring",
        "retained_earnings",
        "value_change_profit",
        "invest_income",
        "ebit_1", "ebitda_1",
        "market_cap", "circulating_market_cap", "circulating_cap",
        "np_parent_company_owners",
        "financial_assets", "financial_liability",
    ]
    for kw in basics_keywords:
        if kw in col_lower:
            return "basics"

    # net_* 系列（net_profit, net_assets 等 → basics）
    if col_lower.startswith("net_") and not any(
        skip in col_lower
        for skip in ["per_share", "growth", "_turnover", "_tax_to_"]
    ):
        return "basics"

    # total_* 系列
    if col_lower.startswith("total_") and "growth" not in col_lower:
        return "basics"

    # single word financial basics
    basics_single = {"ebit", "ebitda"}
    if col_lower in basics_single:
        return "basics"

    # ========================================================
    # 8. 成长类 (growth)
    # ========================================================
    if "_growth_rate" in col_lower or "_growth" in col_lower:
        return "growth"
    if col_lower.startswith("inc_"):
        return "growth"
    if col_lower in ("earnings_growth", "sales_growth", "revenue_growth"):
        return "growth"

    # ========================================================
    # 9. 每股类 (pershare)
    # ========================================================
    if "_per_share" in col_lower:
        return "pershare"
    pershare_single = {"eps", "eps_ttm", "cashflow_per_share_ttm"}
    if col_lower in pershare_single:
        return "pershare"
    if col_lower.startswith("capital_reserve") or col_lower.startswith(
        "surplus_reserve"
    ):
        return "pershare"
    if col_lower == "cash_and_equivalents_per_share":
        return "pershare"

    # ========================================================
    # 10. 质量类 (quality)
    # ========================================================
    quality_keywords = [
        "roa", "roe", "roic", "rnoa",
        "_ratio", "turnover_rate", "turnover_days",
        "current_ratio", "quick_ratio", "super_quick_ratio",
        "debt_to_", "debt_to_assets", "debt_to_equity",
        "equity_to_", "equity_ratio",
        "fixed_asset_ratio", "intangible_asset_ratio",
        "non_current_asset_ratio",
        "margin_stability", "maximum_margin", "profit_margin",
        "cash_to_current", "cash_rate_of_sales",
        "cfo_to_", "net_operate_cash_flow_to_",
        "admin_expense_rate", "financial_expense_rate",
        "sale_expense_to_",
        "adjusted_profit",
        "book_leverage",
        "quality_",
        "_turnover",  # asset_turnover, inventory_turnover, etc.
        "account_receivable_turnover", "accounts_payable_turnover",
        "financing_cash_growth",
        "gross_income_ratio",
        "total_profit_to_cost",
        "operating_profit_ratio", "operating_profit_to_",
        "operating_cost_to_", "operating_tax_to_",
        "net_profit_ratio", "net_profit_to_",
        "peg",
        "leverage_quality",
        "dsri", "gmi", "lvgi", "sgai", "sgi", "acca",  # M-Score 组件
        "mlev",
    ]
    for kw in quality_keywords:
        if kw in col_lower:
            return "quality"

    # single-word quality
    if col_lower in ("degm", "degm_8y", "degm_ttm"):
        return "quality"

    # ========================================================
    # 11. 风格类 (style) — Barra 风格因子
    # ========================================================
    style_keywords = [
        "size", "beta", "book_to_price",
        "earnings_yield", "earnings_to_price",
        "cash_earnings_to_price", "cash_flow_to_price",
        "sales_to_price",
        "cube_of_size", "non_linear_size",
        "natural_log_of_market_cap",
        "daily_standard_deviation", "residual_volatility",
        "average_share_turnover", "share_turnover_monthly",
        "sharpe_ratio_",
        "pb_ratio", "pe_ratio", "ps_ratio", "pcf_ratio",
        "dividend_yield",
        "analyst_consensus",
        "shareholder_count_change",
        "interest_carry", "interest_free",
        "operatenetincome", "operatingcycle",
        "liquidity_barra",
        "book_to_price_ratio",
    ]
    for kw in style_keywords:
        if kw in col_lower:
            return "style"

    # leverage (standalone) → style (Barra)
    if col_lower == "leverage":
        return "style"
    if col_lower == "liquidity":
        return "style"

    # ========================================================
    # 12. 风险类 (risk) — 尾部分布/波动率
    # ========================================================
    risk_keywords = [
        "atr_",
        "var_95", "downside_risk", "max_drawdown",
        "historical_sigma",
        "garman_klass", "parkinson_vol",
        "efficiency_ratio_",
    ]
    for kw in risk_keywords:
        if kw in col_lower:
            return "risk"

    # ========================================================
    # 13. 行业虚拟变量 → style
    # ========================================================
    industry_dummies = {
        "agriculture_forestry_fishery", "nonferrous_metals",
        "household_appliances", "food_beverage", "textile_apparel",
        "light_manufacturing", "pharmaceutical_biotech",
        "social_services", "retail_trade", "real_estate",
        "nonbank_finance", "power_equipment", "national_defense",
        "environmental_protection",
        "automobile", "banking", "chemical", "communications",
        "computer", "electronics", "machinery", "media",
        "mining", "steel", "transportation", "utilities",
    }
    if col_lower in industry_dummies:
        return "style"

    # ========================================================
    # 14. 简单价格列 → momentum
    # ========================================================
    price_cols = {"close", "high", "low", "open", "volume", "amount",
                  "close_adj", "high_adj", "low_adj", "open_adj"}
    if col_lower in price_cols:
        return "momentum"

    # zscore → technical (乖离率类)
    if col_lower in ("zscore", "zscore_slope"):
        return "technical"

    # ========================================================
    # 15. 无法分类 → basics（保守默认）
    # ========================================================
    logger.debug("未分类列，默认归入 basics: %s", col)
    return "basics"


# ---------------------------------------------------------------------------
# 构建实验用 FAMILY_MAP
# ---------------------------------------------------------------------------


def build_experimental_family_map(
    factor_cols: list[str],
) -> dict[str, list[str]]:
    """对所有因子列应用规则分类，生成实验用 FAMILY_MAP。"""
    family_map: dict[str, list[str]] = {
        "basics": [],
        "emotion": [],
        "growth": [],
        "momentum": [],
        "pershare": [],
        "quality": [],
        "risk": [],
        "style": [],
        "technical": [],
    }

    unclassified: list[tuple[str, str]] = []

    for col in sorted(factor_cols):
        family = classify_column(col)
        if family in family_map:
            family_map[family].append(col)
        else:
            unclassified.append((col, family))

    if unclassified:
        logger.warning("有 %d 列未能分类:", len(unclassified))
        for col, assigned in unclassified:
            logger.warning("  %s → %s", col, assigned)

    return family_map


# ---------------------------------------------------------------------------
# 打印分布统计
# ---------------------------------------------------------------------------


def print_family_stats(family_map: dict[str, list[str]], total: int):
    """打印各家族的列数统计。"""
    print()
    print("=" * 60)
    print(f"自建因子实验性 FAMILY_MAP 分布（总计 {total} 列）")
    print("=" * 60)
    print(f"{'家族':<12} {'列数':>6} {'占比':>8}")
    print("-" * 60)
    assigned = 0
    for family in [
        "basics", "emotion", "growth", "momentum",
        "pershare", "quality", "risk", "style", "technical",
    ]:
        count = len(family_map.get(family, []))
        assigned += count
        pct = count / total * 100 if total > 0 else 0
        print(f"{family:<12} {count:>6} {pct:>7.1f}%")
    print("-" * 60)
    print(f"{'已分配':<12} {assigned:>6} {assigned/total*100:>7.1f}%")
    unassigned = total - assigned
    if unassigned > 0:
        print(f"{'未分配':<12} {unassigned:>6} {unassigned/total*100:>7.1f}%")
    print("=" * 60)
    print()

    # 打印各家族的样例
    for family in [
        "basics", "emotion", "growth", "momentum",
        "pershare", "quality", "risk", "style", "technical",
    ]:
        cols = family_map.get(family, [])
        sample = cols[:5]
        print(f"  {family} ({len(cols)}): {sample}{'...' if len(cols) > 5 else ''}")


# ---------------------------------------------------------------------------
# Pipeline 对比实验
# ---------------------------------------------------------------------------


def run_comparison(
    original_map: dict[str, list[str]],
    new_map: dict[str, list[str]],
):
    """分别用原始 FAMILY_MAP 和新 FAMILY_MAP 运行 pipeline，对比结果。"""
    from copy import deepcopy

    factor_path = PROJECT_ROOT / "data_cache" / "factors"

    # ---- 预加载数据 ----
    logger.info("预加载自建因子数据...")
    df_all = load_all_factors(factor_path)
    logger.info("预加载完成：%s", df_all.shape)

    # ---- 原始 FAMILY_MAP ----
    logger.info("\n" + "=" * 60)
    logger.info("实验 1：原始 FAMILY_MAP（236 列）")
    logger.info("=" * 60)

    # 收集原始 MAP 中所有因子列名，仅保留在 df_all 中存在者
    original_factor_cols = []
    for cols_list in original_map.values():
        original_factor_cols.extend(c for c in cols_list if c in df_all.columns)
    logger.info(
        "原始 MAP 因子列：%d 列（在 df_all 中存在 %d 列）",
        sum(len(v) for v in original_map.values()),
        len(original_factor_cols),
    )

    config1 = PipelineConfig(
        factor_source="self",
        self_factor_path=str(factor_path),
        self_factor_col_mapping={"symbol": "stock_id"},
        self_factor_date_dir=True,
        preloaded_df=df_all[original_factor_cols + ["stock_id", "date", "pchg"]],
        new_stock_cooldown_days=5,
        holdout_periods=26,
        intra_family_method="equal_rank",
    )
    # 注入原始 FAMILY_MAP（只保留存在的列）
    config1.use_family_map = deepcopy(original_map)
    for family in config1.use_family_map:
        config1.use_family_map[family] = [
            c for c in config1.use_family_map[family]
            if c in df_all.columns
        ]

    pipeline1 = WeakFactorPipelineV2(config1)
    result1 = pipeline1.run(use_holdout=False)
    report1 = summarize_result(result1, "原始 FAMILY_MAP")

    # ---- 新 FAMILY_MAP ----
    logger.info("\n" + "=" * 60)
    logger.info("实验 2：扩展 FAMILY_MAP（全部列）")
    logger.info("=" * 60)

    config2 = PipelineConfig(
        factor_source="self",
        self_factor_path=str(factor_path),
        self_factor_col_mapping={"symbol": "stock_id"},
        self_factor_date_dir=True,
        preloaded_df=df_all,
        new_stock_cooldown_days=5,
        holdout_periods=26,
        intra_family_method="equal_rank",
    )
    config2.use_family_map = deepcopy(new_map)
    # 确保只选择存在的列
    for family in config2.use_family_map:
        config2.use_family_map[family] = [
            c for c in config2.use_family_map[family]
            if c in df_all.columns
        ]

    pipeline2 = WeakFactorPipelineV2(config2)
    result2 = pipeline2.run(use_holdout=False)
    report2 = summarize_result(result2, "扩展 FAMILY_MAP")

    # ---- 对比 ----
    print()
    print("=" * 60)
    print("对比总结")
    print("=" * 60)
    print(f"{'指标':<30} {'原始(236列)':>15} {'扩展(全部)':>15}")
    print("-" * 60)
    for key in report1:
        if key in report2:
            print(
                f"{key:<30} {str(report1[key]):>15} {str(report2[key]):>15}"
            )

    return result1, result2


def load_all_factors(factor_path: Path) -> pd.DataFrame:
    """加载所有年份的因子数据，仅读取需要的列以节省内存。"""
    from analysis_v2.ml.v2.data.pit_panel import load_self_factor

    df = load_self_factor(
        path=str(factor_path),
        col_mapping={"symbol": "stock_id"},
        date_dir_format=True,
    )
    return df


def summarize_result(result: dict, label: str) -> dict:
    """提取关键指标用于对比。"""
    oof = result.get("oof_predictions", pd.Series(dtype=float))
    weights = result.get("weights", [])
    family_beta = result.get("family_beta", {})
    # Convert Series to dict if needed
    if not isinstance(family_beta, dict):
        if hasattr(family_beta, "to_dict"):
            family_beta = family_beta.to_dict()
        else:
            family_beta = dict(family_beta)

    summary = {
        "预测数": len(oof) if hasattr(oof, "__len__") else 0,
        "再平衡日": len(weights),
        "家族数": len(family_beta),
    }
    if family_beta:
        for family, beta in sorted(
            family_beta.items(), key=lambda x: -abs(x[1])
        )[:5]:
            summary[f"β_{family}"] = round(beta, 4)

    print(f"\n{label} 摘要:")
    print(f"  预测数: {summary['预测数']}")
    print(f"  再平衡日: {summary['再平衡日']}")
    if family_beta:
        print(f"  家族 β (top5):")
        for f, b in sorted(family_beta.items(), key=lambda x: -abs(x[1]))[:5]:
            print(f"    {f}: {b:+.4f}")

    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="自建因子 FAMILY_MAP 扩展实验"
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="运行 pipeline 对比实验",
    )
    parser.add_argument(
        "--sample",
        type=str,
        default=str(PROJECT_ROOT / "data_cache/factors/2026/2026-01-05/factors.parquet"),
        help="示例 parquet 文件路径",
    )
    args = parser.parse_args()

    # 加载列名
    sample_path = Path(args.sample)
    if sample_path.exists():
        df_sample = pd.read_parquet(sample_path, columns=["date", "symbol"])
        # 只读取列名
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(sample_path)
        all_cols = [c for c in pf.schema.names if c not in ("date", "symbol")]
    else:
        logger.warning("示例文件不存在: %s，尝试从目录加载", sample_path)
        # 从所有 parquet 文件中收集列名
        all_cols_set = set()
        parquet_files = list(
            PROJECT_ROOT.glob("data_cache/factors/**/factors.parquet")
        )
        for pf_path in parquet_files[:3]:  # 只取前3个文件
            import pyarrow.parquet as pq

            pf = pq.ParquetFile(pf_path)
            all_cols_set.update(
                c for c in pf.schema.names if c not in ("date", "symbol")
            )
        all_cols = sorted(all_cols_set)

    logger.info("加载了 %d 个因子列名", len(all_cols))

    # 构建实验 FAMILY_MAP
    new_map = build_experimental_family_map(all_cols)

    # 打印分布
    print_family_stats(new_map, len(all_cols))

    # 加载原始 FAMILY_MAP 做对比
    from analysis_v2.ml.v2.family.family_map import (
        FAMILY_MAP as ORIGINAL_FAMILY_MAP,
    )

    print()
    print("原始 FAMILY_MAP 分布（260 列）:")
    original_total = sum(len(v) for v in ORIGINAL_FAMILY_MAP.values())
    for family in [
        "basics", "emotion", "growth", "momentum",
        "pershare", "quality", "risk", "style", "technical",
    ]:
        count = len(ORIGINAL_FAMILY_MAP.get(family, []))
        print(f"  {family}: {count}")
    print(f"  总计: {original_total}")

    # 对比：新 MAP 中有多少列在原始 MAP 中也出现过
    all_original = set()
    for v in ORIGINAL_FAMILY_MAP.values():
        all_original.update(v)
    all_new = set()
    for v in new_map.values():
        all_new.update(v)
    overlap = all_original & all_new
    print()
    print(f"原始 MAP 共 {len(all_original)} 列")
    print(f"新 MAP 共 {len(all_new)} 列")
    print(f"重叠: {len(overlap)} 列")
    print(f"新 MAP 新增: {len(all_new - all_original)} 列")

    # 可选：运行 pipeline 对比
    if args.run:
        run_comparison(ORIGINAL_FAMILY_MAP, new_map)


if __name__ == "__main__":
    main()
