"""
从缓存读取因子数据，做全量因子评估

用法:
  # 评估所有可用因子
  python scripts/evaluate_cached_factors.py

  # 限定日期范围
  python scripts/evaluate_cached_factors.py --start 2026-01-01 --end 2026-04-30

  # 指定输出目录
  python scripts/evaluate_cached_factors.py --output ./evaluation_results

  # 只评估前 N 个因子（快速测试）
  python scripts/evaluate_cached_factors.py --max-factors 5
"""

import sys, json, time, argparse, logging
from pathlib import Path
from typing import Optional
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("evaluate_cached_factors")

from analysis_v2.evaluation import (
    QualityGate, FactorScorer, FactorSelector,
    build_factor_panel, build_returns_panel,
    create_summary_table,
)


def load_factor_data(cache_dir: str, start_date: str, end_date: str) -> pd.DataFrame:
    """从 parquet 缓存加载全量因子数据"""
    factor_dir = Path(cache_dir) / "factors"
    if not factor_dir.exists():
        raise FileNotFoundError(f"Factor cache not found: {factor_dir}")

    dfs = []
    for year_dir in sorted(factor_dir.iterdir()):
        if not year_dir.is_dir() or not year_dir.name.isdigit():
            continue
        for date_dir in sorted(year_dir.iterdir()):
            if not date_dir.is_dir():
                continue
            date_str = date_dir.name
            if date_str < start_date or date_str > end_date:
                continue
            parquet_file = date_dir / "factors.parquet"
            if parquet_file.exists():
                df = pd.read_parquet(parquet_file)
                dfs.append(df)

    if not dfs:
        raise FileNotFoundError(f"No factor data found in {factor_dir} for range {start_date}~{end_date}")

    combined = pd.concat(dfs, ignore_index=True)
    logger.info(f"Loaded {len(dfs)} dates, {len(combined)} rows, {combined['symbol'].nunique()} symbols")
    return combined


def load_price_data(cache_dir: str, start_date: str, end_date: str) -> pd.DataFrame:
    """从缓存加载收盘价数据"""
    import glob as _glob

    base = Path(cache_dir) / "market_data" / "daily" / "stock_daily"
    if not base.exists():
        raise FileNotFoundError(f"stock_daily directory not found: {base}")

    dfs = []
    for p in sorted(_glob.glob(str(base / "date=*-*-*" / "data.parquet"))):
        df = pd.read_parquet(p)
        df["date"] = pd.to_datetime(df["date"])
        mask = (df["date"] >= pd.Timestamp(start_date)) & (df["date"] <= pd.Timestamp(end_date))
        df = df[mask]
        if not df.empty:
            dfs.append(df[["symbol", "date", "close"]])

    if not dfs:
        raise FileNotFoundError(f"No price data found in {base} for {start_date}~{end_date}")

    combined = pd.concat(dfs, ignore_index=True)
    pivot = combined.pivot_table(index="date", columns="symbol", values="close")
    pivot = pivot.dropna(axis=1, thresh=int(len(pivot) * 0.3))
    logger.info(f"Loaded price data: {pivot.shape[0]} days x {pivot.shape[1]} symbols")
    return pivot


def evaluate_single_factor(
    factor_name: str,
    factor_panel: pd.DataFrame,
    returns_dict: dict[int, pd.DataFrame],
    config: Optional[dict] = None,
) -> dict:
    """评估单个因子"""
    qg = QualityGate(config)
    try:
        result = qg.validate_factor(factor_panel, returns_dict, factor_name=factor_name)
        scorer = FactorScorer()
        score = scorer.score(result, factor_name=factor_name)
        table = create_summary_table(result)

        row = table.iloc[0].to_dict()
        row["factor_name"] = factor_name
        row["total_score"] = score.total_score
        row["grade"] = score.grade
        row["dimension_scores"] = score.dimension_scores
        row["status"] = result.status
        return row
    except Exception as e:
        logger.warning(f"  ⚠️ {factor_name}: {e}")
        return {"factor_name": factor_name, "error": str(e)}


def main():
    parser = argparse.ArgumentParser(description="Evaluate cached factors")
    parser.add_argument("--cache-dir", default="data_cache",
                        help="Cache directory (default: data_cache)")
    parser.add_argument("--start", default="2026-01-01",
                        help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", default="2026-04-30",
                        help="End date (YYYY-MM-DD)")
    parser.add_argument("--output", default="./evaluation_results",
                        help="Output directory")
    parser.add_argument("--max-factors", type=int, default=None,
                        help="Max number of factors to evaluate")
    parser.add_argument("--workers", type=int, default=4,
                        help="Parallel workers (default: 4)")
    parser.add_argument("--min-stocks", type=int, default=30,
                        help="Minimum stocks for IC calculation (default: 30)")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load data
    logger.info("Loading factor data...")
    factor_df = load_factor_data(args.cache_dir, args.start, args.end)

    logger.info("Loading price data...")
    price = load_price_data(args.cache_dir, args.start, args.end)

    # 2. Build returns panels
    logger.info("Building returns panels...")
    rp_dict = build_returns_panel(price, periods=[1, 5, 10])

    # 3. Discover factor columns
    raw_cols = {"date", "symbol"} | {c for c in factor_df.columns if c.startswith("raw_")}
    factor_cols = sorted(set(factor_df.columns) - raw_cols)
    logger.info(f"Found {len(factor_cols)} factors")

    if args.max_factors:
        factor_cols = factor_cols[:args.max_factors]
        logger.info(f"Limited to {args.max_factors} factors")

    # 4. Build factor panels (one per factor)
    logger.info("Building factor panels...")
    factor_panels: dict = {}
    dates_idx = rp_dict[1].index  # use returns-aligned dates

    for col in factor_cols:
        pivot = factor_df.pivot_table(index="date", columns="symbol", values=col)
        pivot.index = pd.to_datetime(pivot.index)
        shared_dates = pivot.index.intersection(dates_idx)
        shared_syms = pivot.columns.intersection(rp_dict[1].columns)
        if len(shared_dates) < 10 or len(shared_syms) < args.min_stocks:
            continue
        fp = pivot.loc[shared_dates, shared_syms]
        fp = fp.dropna(axis=1, thresh=int(len(fp) * 0.5))
        if fp.shape[1] >= args.min_stocks:
            factor_panels[col] = fp

    logger.info(f"Built {len(factor_panels)} valid factor panels (min {args.min_stocks} stocks)")

    if not factor_panels:
        logger.warning("No factors with sufficient stock coverage. Try a larger date range or different cache.")
        return

    # 5. Evaluate in parallel
    logger.info(f"Evaluating {len(factor_panels)} factors with {args.workers} workers...")
    qg_config = {"min_periods": 10, "groups": 5}
    results = []

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                evaluate_single_factor, name, fp, rp_dict, qg_config
            ): name
            for name, fp in factor_panels.items()
        }

        for i, future in enumerate(as_completed(futures), 1):
            try:
                row = future.result()
                results.append(row)
            except Exception as e:
                logger.error(f"Future failed: {e}")

            if i % 10 == 0:
                logger.info(f"  Progress: {i}/{len(factor_panels)}")

    # 6. Compile results
    results_df = pd.DataFrame(results)
    if "error" in results_df.columns:
        failed = results_df["error"].notna().sum()
        results_df = results_df[results_df["error"].isna()].drop(columns=["error"])
        logger.info(f"{failed} factors failed, {len(results_df)} succeeded")

    # Sort and rank
    if "total_score" in results_df.columns:
        results_df = results_df.sort_values("total_score", ascending=False).reset_index(drop=True)
        results_df.index = results_df.index + 1
        results_df.index.name = "rank"

    # 7. Save results
    output_path = output_dir / "factor_evaluation_results.csv"
    results_df.to_csv(output_path, index=True)
    logger.info(f"Saved {len(results_df)} results to {output_path}")

    # 8. Print top factors
    print("\n" + "=" * 80)
    print(f"TOP FACTORS (evaluated {len(results_df)}  factors)")
    print("=" * 80)
    cols_to_show = ["factor_name", "total_score", "grade", "ic_mean", "ic_ir",
                    "spread_ann", "monotonicity", "turnover", "coverage", "status"]
    available = [c for c in cols_to_show if c in results_df.columns]
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 200)
    print(results_df[available].head(20).to_string())

    # 9. Save summary JSON
    summary_path = output_dir / "factor_evaluation_summary.json"
    summary_info = {
        "cache_dir": args.cache_dir,
        "date_range": f"{args.start}~{args.end}",
        "total_factors_in_cache": len(factor_cols),
        "evaluated_factors": len(results_df),
        "top_scores": results_df["total_score"].head(10).tolist() if "total_score" in results_df.columns else [],
    }
    with open(summary_path, "w") as f:
        json.dump(summary_info, f, indent=2)
    logger.info(f"Summary saved to {summary_path}")

    print(f"\nDone. Results saved to {output_dir}/")
    return results_df


if __name__ == "__main__":
    main()
