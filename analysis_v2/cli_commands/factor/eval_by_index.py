"""按指数分组评估因子：使用完整评估管线（QualityGate + FactorScorer）。"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from analysis_v2.core.field_mapping import normalize_symbol
from analysis_v2.core.symbols import STOCK_POOL_CONFIG, get_stock_pool
from analysis_v2.evaluation.panel_utils import build_returns_panel as eval_build_returns_panel
from analysis_v2.evaluation.quality_gate import QualityGate
from analysis_v2.evaluation.scoring import FactorScorer

logger = logging.getLogger(__name__)

# 数据目录
_DATA_CACHE = Path(__file__).resolve().parents[3] / "data_cache"
FACTORS_ALL_DIR = _DATA_CACHE / "ml_data" / "factors_all"
OUTPUT_DIR = _DATA_CACHE / "evaluation" / "by_index"



def load_factors_csv(
    date: str,
    pool_symbols: set[str] | None = None,
) -> pd.DataFrame:
    """加载单个日期的因子 CSV，可选过滤到指定股票池。

    Args:
        date: 日期 YYYY-MM-DD
        pool_symbols: 可选，股票代码集合（用于过滤）

    Returns:
        DataFrame with columns: instrument, trade_date, close, factor_*, ...
    """
    date_str = date.replace("-", "")
    year = date_str[:4]

    # 先尝试直接路径，再尝试年份子目录
    csv_path = FACTORS_ALL_DIR / f"factors_{date_str}.csv"
    if not csv_path.exists():
        csv_path = FACTORS_ALL_DIR / year / f"factors_{date_str}.csv"

    if not csv_path.exists():
        return pd.DataFrame()

    df = pd.read_csv(csv_path)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df["instrument"] = df["instrument"].apply(normalize_symbol)

    if pool_symbols:
        # 过滤到指定股票池
        df = df[df["instrument"].isin(pool_symbols)]

    return df


def load_factor_panel(
    start_date: str,
    end_date: str,
    pool_name: str | None = None,
    periods: list[int] | None = None,
) -> tuple[pd.DataFrame, list[str], dict[int, pd.DataFrame]]:
    """加载日期区间的因子面板和收益率面板。

    Args:
        start_date: 起始日期 YYYY-MM-DD
        end_date: 截止日期 YYYY-MM-DD
        pool_name: 可选，股票池名称（如 HS300, ZZ500）
        periods: 持有期列表

    Returns:
        (factor_df, factor_names, returns_dict)
        - factor_df: 原始因子数据（按日期+股票）
        - factor_names: 因子名称列表
        - returns_dict: {period: (date x symbol) forward returns}
    """
    pool_symbols: set[str] | None = None
    if pool_name:
        pool_symbols = set(get_stock_pool(pool_name, start_date))
        logger.info("Pool %s: %d symbols", pool_name, len(pool_symbols))

    dates = pd.bdate_range(start_date, end_date).strftime("%Y-%m-%d").tolist()

    dfs = []
    for d in dates:
        df = load_factors_csv(d, pool_symbols)
        if not df.empty:
            dfs.append(df)

    if not dfs:
        return pd.DataFrame(), [], {}

    factor_df = pd.concat(dfs, ignore_index=True)

    meta_cols = {
        "instrument", "trade_date", "close", "open", "high", "low",
        "amount", "volume", "is_suspended", "is_st", "risk_flag",
        "is_limit", "future_return_1d",
    }
    factor_names = [c for c in factor_df.columns if c not in meta_cols]

    returns_dict = build_returns_panel(factor_df, periods=periods)

    return factor_df, factor_names, returns_dict


def build_returns_panel(
    factor_df: pd.DataFrame,
    periods: list[int] | None = None,
) -> dict[int, pd.DataFrame]:
    """构建多周期收益率面板。

    Args:
        factor_df: 包含 close 列的因子数据
        periods: 持有期列表，默认 [1, 5, 10, 20]

    Returns:
        {period: (date x symbol) forward returns panel}
    """
    if periods is None:
        periods = [1, 5, 10, 20]

    returns_dict: dict[int, pd.DataFrame] = {}

    if 1 in periods and "future_return_1d" in factor_df.columns:
        r1 = factor_df.pivot_table(
            index="trade_date",
            columns="instrument",
            values="future_return_1d",
        )
        r1.index.name = "date"
        returns_dict[1] = r1

    other = [p for p in periods if p not in returns_dict]
    if other:
        close_panel = factor_df.pivot_table(
            index="trade_date",
            columns="instrument",
            values="close",
        )
        close_panel.index.name = "date"
        returns_dict.update(eval_build_returns_panel(close_panel, periods=other))

    return returns_dict


def evaluate_index(  # noqa: PLR0913
    pool_name: str,
    start_date: str,
    end_date: str,
    factor_names: list[str] | None = None,
    output_dir: Path | None = None,
    periods: list[int] | None = None,
) -> pd.DataFrame:
    """评估指定指数内所有因子的全面表现。

    使用完整评估管线（QualityGate + FactorScorer），输出 IC 统计、
    分组收益、稳定性、容量和综合评分。

    Args:
        pool_name: 指数名称（如 HS300, ZZ500, ZZ1000, CYBZ）
        start_date: 起始日期
        end_date: 截止日期
        factor_names: 可选，指定因子列表
        output_dir: 输出目录（文件名为 {pool_name}.csv）
        periods: 持有期列表，默认 [1, 5, 10, 20]

    Returns:
        DataFrame with 30+ evaluation columns
    """
    if periods is None:
        periods = [1, 5, 10, 20]

    logger.info("Loading data for pool %s (%s to %s)", pool_name, start_date, end_date)

    factor_df, all_factors, returns_dict = load_factor_panel(
        start_date, end_date, pool_name, periods=periods
    )

    if factor_df.empty:
        logger.warning("No data loaded for pool %s", pool_name)
        return pd.DataFrame()

    if factor_names:
        target_factors = [f for f in factor_names if f in all_factors]
    else:
        target_factors = all_factors

    logger.info("Evaluating %d factors", len(target_factors))

    qg = QualityGate({"periods": list(periods)})
    scorer = FactorScorer()

    results = []
    for fname in target_factors:
        try:
            factor_panel = factor_df.pivot_table(
                index="trade_date",
                columns="instrument",
                values=fname,
            )
            factor_panel.index.name = "date"

            quality = qg.validate_factor(factor_panel, returns_dict, factor_name=fname)

            ic = quality.ic_analysis
            grp = quality.group_analysis
            stb = quality.stability_analysis
            cap = quality.capacity_analysis

            row: dict = {
                "factor": fname,
                "pool": pool_name,
                "status": quality.status,
                "n_dates": len(factor_panel),
                "n_stocks_avg": int(factor_panel.notna().sum(axis=1).mean()),
                "ic_mean": ic.ic_mean,
                "ic_std": ic.ic_std,
                "ic_ir": ic.ic_ir,
                "ic_pos_ratio": ic.ic_positive_ratio,
                "ic_pvalue": ic.ic_significance,
                "ic_half_life": ic.ic_half_life,
                "ic_decay": ic.ic_decay,
                "q1_ret": grp.q1_return,
                "q5_ret": grp.q5_return,
                "spread_ret": grp.spread_return,
                "ann_spread": grp.annualized_spread,
                "spread_t": grp.spread_t_stat,
                "max_dd": grp.max_drawdown,
                "monotonicity": grp.monotonicity,
                "roll_ic_mean": stb.rolling_ic_mean,
                "roll_ic_std": stb.rolling_ic_std,
                "seasonality": stb.seasonality_score,
                "turnover": stb.turnover_ratio,
                "coverage": cap.coverage_ratio,
                "avg_stocks": cap.avg_effective_stocks,
            }

            try:
                score = scorer.score(quality, period=periods[0], factor_name=fname)
                row["total_score"] = score.total_score
                row["grade"] = score.grade
                dims = score.dimension_scores or {}
                row["score_ic"] = dims.get("ic", 0)
                row["score_ir"] = dims.get("ir", 0)
                row["score_spread"] = dims.get("spread", 0)
                row["score_stability"] = dims.get("stability", 0)
                row["score_capacity"] = dims.get("capacity", 0)
            except Exception:
                pass

            results.append(row)

        except Exception as e:
            logger.debug("Factor %s failed: %s", fname, e)
            continue

    if not results:
        return pd.DataFrame()

    result_df = pd.DataFrame(results)
    sort_col = "total_score" if "total_score" in result_df.columns else "ic_ir"
    result_df = result_df.sort_values(sort_col, ascending=False).reset_index(drop=True)

    # 保存结果
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"{pool_name.lower()}.csv"
        result_df.to_csv(out_path, index=False)
        logger.info("Saved to %s", out_path)

    return result_df


def evaluate_all_indices(  # noqa: PLR0913
    start_date: str,
    end_date: str,
    indices: list[str] | None = None,
    factor_names: list[str] | None = None,
    output_dir: Path | None = None,
    run_id: str | None = None,
    periods: list[int] | None = None,
) -> pd.DataFrame:
    """评估所有指定指数的因子表现。

    Args:
        start_date: 起始日期
        end_date: 截止日期
        indices: 指数名称列表，默认全部
        factor_names: 可选，指定因子列表
        output_dir: 可选，输出目录
        run_id: 可选，运行ID，用于文件命名
        periods: 持有期列表

    Returns:
        DataFrame with full evaluation columns
    """
    if indices is None:
        indices = list(STOCK_POOL_CONFIG.keys())

    all_results = []
    for pool_name in indices:
        if pool_name not in STOCK_POOL_CONFIG:
            logger.warning("Unknown pool: %s", pool_name)
            continue

        logger.info("=" * 60)
        logger.info("Evaluating pool: %s", pool_name)

        df = evaluate_index(
            pool_name=pool_name,
            start_date=start_date,
            end_date=end_date,
            factor_names=factor_names,
            output_dir=output_dir,
            periods=periods,
        )

        if not df.empty:
            all_results.append(df)

    if not all_results:
        return pd.DataFrame()

    combined = pd.concat(all_results, ignore_index=True)

    # 保存汇总
    if output_dir:
        prefix = f"{run_id}_" if run_id else ""
        summary_path = output_dir / f"{prefix}all_indices_{start_date}_{end_date}.csv"
        combined.to_csv(summary_path, index=False)
        logger.info("Saved combined results to %s", summary_path)

        # 生成透视表
        pivot = combined.pivot_table(
            index="factor",
            columns="pool",
            values="ic_ir",
            aggfunc="mean",
        )
        pivot_path = output_dir / f"{prefix}ic_ir_matrix_{start_date}_{end_date}.csv"
        pivot.to_csv(pivot_path)
        logger.info("Saved IC IR matrix to %s", pivot_path)

    return combined


# ═══ CLI Entry ════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser(description="按指数分组评估因子")
    parser.add_argument("--index", type=str, required=True,
                        help="指数名称（如 HS300, ZZ500, ZZ1000）")
    parser.add_argument("--start", type=str, default="2026-02-01",
                        help="起始日期 YYYY-MM-DD")
    parser.add_argument("--end", type=str, default="2026-05-15",
                        help="截止日期 YYYY-MM-DD")
    parser.add_argument("--factors", type=str, default=None,
                        help="逗号分隔的因子名（默认全部）")
    parser.add_argument("--output", type=str, default=None,
                        help="输出目录")

    args = parser.parse_args()

    factor_names = None
    if args.factors:
        factor_names = [f.strip() for f in args.factors.split(",")]

    output_dir = Path(args.output) if args.output else OUTPUT_DIR

    result = evaluate_index(
        pool_name=args.index.upper(),
        start_date=args.start,
        end_date=args.end,
        factor_names=factor_names,
        output_dir=output_dir,
    )

    if result.empty:
        print(f"No results for {args.index}")
        return

    sort_col = "total_score" if "total_score" in result.columns else "ic_ir"

    print("\n" + "=" * 80)
    print(f"Factor Evaluation for {args.index.upper()} ({args.start} to {args.end})")
    print("=" * 80)
    print(f"\nTotal factors: {len(result)}")
    print(f"\nTop 10 by {sort_col}:")
    print(result.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
