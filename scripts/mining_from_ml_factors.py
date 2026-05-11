#!/usr/bin/env python3
"""周级因子遗传算法挖掘脚本

从 data_cache/ml_data/factors_weekly/ 读取因子数据，
通过遗传算法挖掘新因子。

用法:
    python3 scripts/mining_from_ml_factors.py --start 2020-01-01 --end 2025-12-31
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd
import numpy as np

from analysis_v2.core.config import CACHE_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# 路径配置
ML_FACTORS_DIR = CACHE_DIR / "ml_data" / "factors_weekly"


def load_weekly_factors(start_date: str, end_date: str) -> pd.DataFrame:
    """加载周级因子数据并合并为面板。

    Args:
        start_date: 开始日期 YYYY-MM-DD
        end_date: 结束日期 YYYY-MM-DD

    Returns:
        DataFrame with MultiIndex (date, stock_id)
    """
    files = sorted(ML_FACTORS_DIR.glob("factors_*.csv"))
    files = [f for f in files if 1000 < int(f.stem.split("_")[1][:4])]  # year > 1000

    if not files:
        raise FileNotFoundError(f"No CSV files in {ML_FACTORS_DIR}")

    frames = []
    for f in files:
        try:
            df = pd.read_csv(f, low_memory=False)
            # 过滤日期
            df["date"] = pd.to_datetime(df["date"])
            df = df[(df["date"] >= start_date) & (df["date"] <= end_date)]
            if len(df) > 0:
                frames.append(df)
                logger.debug("  Loaded %s: %d rows", f.name, len(df))
        except Exception as e:
            logger.warning("  Failed to load %s: %s", f.name, e)

    if not frames:
        raise ValueError(f"No data found in {start_date} to {end_date}")

    # 合并
    panel = pd.concat(frames, ignore_index=True)
    panel = panel.rename(columns={"stock_id": "instrument"})

    logger.info(
        "Loaded %d rows, %d dates, %d instruments",
        len(panel),
        panel["date"].nunique(),
        panel["instrument"].nunique(),
    )
    return panel


def build_ml_factor_panel(
    panel: pd.DataFrame,
    winsorize: bool = True,
    standardize: bool = True,
) -> pd.DataFrame:
    """将 CSV 面板转换为 GA 所需的 MultiIndex 格式。

    Args:
        panel: 原始 CSV DataFrame
        winsorize: 是否去极值
        standardize: 是否标准化

    Returns:
        MultiIndex DataFrame (date, instrument)
    """
    exclude_cols = {
        "instrument", "stock_name", "date", "pchg", "open", "high",
        "low", "close", "volume", "amount"
    }

    factor_cols = [c for c in panel.columns if c not in exclude_cols]
    logger.info("Factor columns: %d", len(factor_cols))

    # 过滤覆盖率 < 50% 的列
    coverage = panel[factor_cols].notna().mean()
    valid_factors = coverage[coverage >= 0.5].index.tolist()
    logger.info("Valid factors (coverage >= 50%%): %d", len(valid_factors))

    # 选择需要的列
    cols = ["date", "instrument", "pchg"] + valid_factors
    df = panel[cols].copy()

    # 重命名为 returns
    df = df.rename(columns={"pchg": "returns"})

    # 设置 MultiIndex
    df = df.set_index(["date", "instrument"]).sort_index()

    # 去极值 + 标准化
    if winsorize:
        for col in valid_factors:
            if col in df.columns:
                med = df[col].median()
                mad = (df[col] - med).abs().median()
                if mad > 1e-12:
                    upper = med + 3 * mad * 1.4826
                    lower = med - 3 * mad * 1.4826
                    df[col] = df[col].clip(lower, upper)

    if standardize:
        for col in valid_factors:
            if col in df.columns:
                mean = df[col].mean()
                std = df[col].std()
                if std > 1e-12:
                    df[col] = (df[col] - mean) / std

    return df


def run_genetic_mining(
    panel: pd.DataFrame,
    population_size: int = 60,
    n_generations: int = 30,
    top_k: int = 20,
    min_ic: float = 0.02,
) -> list[dict]:
    """运行遗传算法挖掘因子。

    Args:
        panel: MultiIndex DataFrame
        population_size: 种群大小
        n_generations: 迭代代数
        top_k: 保留 top k 个因子
        min_ic: 最小 IC 阈值

    Returns:
        list of best factors
    """
    try:
        from analysis_v2.mining.genetic import GeneticMiner
    except ImportError as e:
        logger.error("Failed to import GeneticMiner: %s", e)
        return []

    factor_cols = [c for c in panel.columns if c != "returns"]
    if not factor_cols:
        logger.error("No factor columns found")
        return []

    logger.info("Starting genetic mining...")
    logger.info("  Factors: %d", len(factor_cols))
    logger.info("  Data shape: %s", panel.shape)
    logger.info("  Generations: %d", n_generations)

    miner = GeneticMiner(
        base_factors=factor_cols,
        data=panel,
        return_column="returns",
        population_size=population_size,
        n_generations=n_generations,
        cx_prob=0.7,
        mut_prob=0.3,
        max_depth=6,
        early_stop_patience=5,
    )

    result = miner.run()

    # 提取 top k
    best_factors = []
    for i, entry in enumerate(result.best_factors[:top_k]):
        ic_mean = entry.get("ic_mean", 0) or 0
        if abs(ic_mean) >= min_ic:
            best_factors.append({
                "rank": i + 1,
                "expression": entry.get("expression", ""),
                "ic_mean": ic_mean,
                "ic_ir": entry.get("ic_ir", 0) or 0,
                "ic_positive_ratio": entry.get("ic_positive_ratio", 0) or 0,
                "complexity": entry.get("complexity", 0) or 0,
                "fitness": entry.get("fitness", 0) or 0,
            })

    return best_factors


def save_results(factors: list[dict], output_dir: str) -> None:
    """保存挖掘结果到文件。

    Args:
        factors: 因子列表
        output_dir: 输出目录
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    if not factors:
        logger.warning("No factors to save")
        return

    # 保存为 CSV
    df = pd.DataFrame(factors)
    csv_path = output_path / "mined_factors.csv"
    df.to_csv(csv_path, index=False)
    logger.info("Saved factors to %s", csv_path)

    # 保存表达式到 txt
    expr_path = output_path / "factor_expressions.txt"
    with open(expr_path, "w") as f:
        for fac in factors:
            f.write(f"{fac['rank']}. {fac['expression']} (IC={fac['ic_mean']:.4f}, IR={fac['ic_ir']:.4f})\n")
    logger.info("Saved expressions to %s", expr_path)

    print("\n" + "=" * 60)
    print("TOP FACTORS:")
    print("=" * 60)
    for fac in factors[:10]:
        print(f"  {fac['rank']}. {fac['expression']}")
        print(f"     IC={fac['ic_mean']:.4f}, IR={fac['ic_ir']:.4f}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="周级因子遗传算法挖掘")
    parser.add_argument("--start", default="2020-01-01", help="开始日期")
    parser.add_argument("--end", default="2025-12-31", help="结束日期")
    parser.add_argument("--population", type=int, default=60, help="种群大小")
    parser.add_argument("--generations", type=int, default=30, help="迭代代数")
    parser.add_argument("--top-k", type=int, default=20, help="保留因子数")
    parser.add_argument("--min-ic", type=float, default=0.02, help="最小 IC")
    parser.add_argument("--output", default="data_cache/temp/mining_results", help="输出目录")

    args = parser.parse_args()

    t0 = time.time()

    # Step 1: 加载数据
    logger.info("Loading weekly factor data...")
    panel_raw = load_weekly_factors(args.start, args.end)

    # Step 2: 构建面板
    logger.info("Building factor panel...")
    panel = build_ml_factor_panel(panel_raw)
    logger.info("Panel shape: %s", panel.shape)

    # Step 3: 遗传算法挖掘
    logger.info("Running genetic mining...")
    factors = run_genetic_mining(
        panel,
        population_size=args.population,
        n_generations=args.generations,
        top_k=args.top_k,
        min_ic=args.min_ic,
    )

    # Step 4: 保存结果
    save_results(factors, args.output)

    elapsed = time.time() - t0
    print(f"\nTotal time: {elapsed:.1f}s")

    return 0 if factors else 1


if __name__ == "__main__":
    sys.exit(main())